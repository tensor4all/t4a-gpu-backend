//! Read-only imported device buffers and their stream-ordered owner release.
//!
//! A [`Buffer`] created by [`Runtime::import_foreign`] belongs to the importing
//! runtime's allocation domain, so the existing domain checks in [`crate::Arg`]
//! and [`crate::RawScope`] apply unchanged. Its pointer is never returned to the
//! runtime's pool or `DeviceAllocator`; dropping its last runtime reference
//! records a completion event on the runtime stream and releases the producer's
//! [`ForeignOwner`] only after the event has completed on a host thread.

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use cudarc::driver::result as drv;
use cudarc::driver::result::DriverError;
use cudarc::driver::sys;

use crate::error::Error;
use crate::memory::{Alloc, AllocInner, Buffer, Domain};

/// The producer-side owner of imported device memory.
///
/// `release` is called exactly once after every admitted runtime use of the
/// imported span has completed, on a host thread inside a runtime observation
/// or drain point (or on the thread dropping the last domain handle during
/// teardown). It is never called from a CUDA driver callback thread. If
/// completion cannot be proved, the owner is quarantined and not released.
pub trait ForeignOwner: Send {
    /// Release the producer allocation or keepalive.
    fn release(self: Box<Self>);
}

/// Why a foreign import was rejected.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ForeignImportError {
    /// A non-empty import was given a null device pointer.
    #[error("foreign device pointer is null")]
    NullPointer,
    /// `cuPointerGetAttribute` did not recognise the pointer as a registered CUDA pointer.
    #[error("pointer is not a registered CUDA pointer")]
    InvalidPointer,
    /// The pointer names memory that is not ordinary device memory.
    #[error("pointer names memory type {memory_type}, not device memory")]
    NotDeviceMemory {
        /// The driver's `CUmemorytype` value.
        memory_type: u32,
    },
    /// The allocation belongs to another device ordinal.
    #[error("foreign allocation is on device {found}, expected device {expected}")]
    DeviceMismatch {
        /// The importing runtime's ordinal.
        expected: usize,
        /// The driver-reported ordinal.
        found: i32,
    },
    /// The pointer or its readiness handle is not proven to be in the same
    /// same-process primary context as the importing runtime.
    #[error("foreign allocation context does not match the importing runtime")]
    ContextMismatch,
    /// The imported span does not lie inside the reported allocation range.
    #[error("span of {bytes} bytes at {ptr:#x} lies outside allocation {base:#x}..+{range_bytes}")]
    OutOfRange {
        /// The imported span start.
        ptr: u64,
        /// The imported span length in bytes.
        bytes: usize,
        /// The reported allocation base.
        base: u64,
        /// The reported allocation range size.
        range_bytes: usize,
    },
    /// The requested alignment is zero or not a power of two.
    #[error("invalid alignment {align}: must be a non-zero power of two")]
    InvalidAlignment {
        /// The rejected alignment.
        align: usize,
    },
    /// The imported span start does not satisfy the requested alignment.
    #[error("foreign pointer {ptr:#x} is not aligned to {align} bytes")]
    Misaligned {
        /// The imported span start.
        ptr: u64,
        /// The requested alignment.
        align: usize,
    },
    /// The runtime has reached its configured pending foreign-record limit.
    ///
    /// This is a soft admission bound, not a hard limit: the capacity check and
    /// the `foreign_pending` increment are separate lock acquisitions, and
    /// `foreign_pending` counts live imports as well as pending retirements.
    /// Concurrent imports can therefore overshoot `max_pending_records`.
    #[error("foreign retirement record limit {limit} is full")]
    Backpressure {
        /// Configured maximum pending foreign records.
        limit: usize,
    },
    /// The runtime has already been closed.
    #[error("the runtime has been closed")]
    Closed,
    /// A previous failure made the runtime unusable.
    #[error("runtime is unusable after an earlier failure: {detail}")]
    Broken {
        /// The original failure.
        detail: String,
    },
    /// A CUDA driver call during validation or readiness failed.
    #[error("{context} failed: {source}")]
    Driver {
        /// The driver entry point that failed.
        context: &'static str,
        /// Original driver error.
        #[source]
        source: DriverError,
    },
}

/// A rejected foreign import, returning the owner unconsumed.
pub struct ForeignImportRejected<O> {
    /// The typed rejection reason.
    pub error: ForeignImportError,
    /// The caller's owner, untouched: neither released nor dropped.
    pub owner: O,
}

impl<O> std::fmt::Debug for ForeignImportRejected<O> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForeignImportRejected")
            .field("error", &self.error)
            .finish_non_exhaustive()
    }
}

/// Ordering between the producer's writes and the importing runtime stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadyOn {
    kind: ReadyKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReadyKind {
    Synchronized,
    Stream(u64),
    Event(u64),
}

impl ReadyOn {
    /// The caller has already synchronized the producer; nothing to wait for.
    /// The caller asserts that producer writes initialized the entire imported
    /// span before the import call.
    pub const fn synchronized() -> Self {
        Self {
            kind: ReadyKind::Synchronized,
        }
    }

    /// Record a completion event on this foreign stream and make the runtime
    /// stream wait on it. Handle `0` denotes the legacy default stream of the
    /// importing runtime's primary context.
    ///
    /// # Safety
    ///
    /// `stream` must be `0` or a valid `CUstream` usable in the importing
    /// runtime's primary context for the duration of the import call, and all
    /// producer writes covering the entire imported span (not a prefix or
    /// partially written span) must be ordered on or completed before `stream`.
    pub unsafe fn from_raw_stream(stream: u64) -> Self {
        Self {
            kind: ReadyKind::Stream(stream),
        }
    }

    /// Make the runtime stream wait on this foreign event (`cuStreamWaitEvent`).
    ///
    /// CUDA exposes no event-context query, so unlike `from_raw_stream` the
    /// caller's `unsafe` contract is the check that the event is usable in the
    /// importing runtime's primary context; a driver rejection of the wait is
    /// reported as [`ForeignImportError::ContextMismatch`].
    ///
    /// # Safety
    ///
    /// `event` must be a valid `CUevent` usable in the importing runtime's
    /// primary context for the duration of the import call, and all producer
    /// writes covering the entire imported span (not a prefix or partially
    /// written span) must have been recorded before `event`.
    pub unsafe fn from_raw_event(event: u64) -> Self {
        Self {
            kind: ReadyKind::Event(event),
        }
    }
}

/// The allocation-wide borrow record shared by every live import whose reported
/// driver range starts at the same `(device, base)`.
#[derive(Debug)]
pub struct ForeignBorrowRecord {
    device: usize,
    base: u64,
    range_bytes: usize,
    outstanding: AtomicUsize,
}

impl ForeignBorrowRecord {
    fn new(device: usize, base: u64, range_bytes: usize) -> Self {
        Self {
            device,
            base,
            range_bytes,
            outstanding: AtomicUsize::new(0),
        }
    }

    pub(crate) fn acquire(&self) {
        self.outstanding.fetch_add(1, Ordering::AcqRel);
    }

    fn release_one(&self) {
        self.outstanding.fetch_sub(1, Ordering::AcqRel);
    }

    /// Device ordinal of this allocation.
    pub fn device_ordinal(&self) -> usize {
        self.device
    }

    /// Driver-reported allocation range start (`CU_POINTER_ATTRIBUTE_RANGE_START_ADDR`),
    /// or `0` for an empty import.
    pub fn base(&self) -> u64 {
        self.base
    }

    /// Driver-reported allocation range size (`CU_POINTER_ATTRIBUTE_RANGE_SIZE`),
    /// or `0` for an empty import.
    pub fn range_bytes(&self) -> usize {
        self.range_bytes
    }

    /// Live individual borrows in this domain (accepted imports that have not
    /// finished owner release, including pending stream work and in-progress
    /// release). A panicking release still returns its borrow accounting; see
    /// [`ForeignAllocation::released`]. The registry is per domain, so this
    /// count does not include imports made by independent runtimes.
    pub fn outstanding(&self) -> usize {
        self.outstanding.load(Ordering::Acquire)
    }
}

/// One accepted foreign import: its individual owner, release signal, and the
/// allocation-wide borrow record it shares with overlapping imports.
pub struct ForeignAllocation {
    base: u64,
    range_bytes: usize,
    owner: Mutex<Option<Box<dyn ForeignOwner>>>,
    released: AtomicBool,
    retired: AtomicBool,
    record: Arc<ForeignBorrowRecord>,
}

impl ForeignAllocation {
    fn new(
        base: u64,
        range_bytes: usize,
        owner: Box<dyn ForeignOwner>,
        record: Arc<ForeignBorrowRecord>,
    ) -> Self {
        Self {
            base,
            range_bytes,
            owner: Mutex::new(Some(owner)),
            released: AtomicBool::new(false),
            retired: AtomicBool::new(false),
            record,
        }
    }

    /// Driver-reported allocation range start, kept separate from the imported
    /// span start on the [`Buffer`]. Zero for an empty import.
    pub fn base(&self) -> u64 {
        self.base
    }

    /// Driver-reported allocation range size. Zero for an empty import.
    pub fn range_bytes(&self) -> usize {
        self.range_bytes
    }

    /// Whether `owner.release` has returned normally for this individual import.
    ///
    /// Post-panic contract: if `owner.release` panicked, the callback was
    /// consumed by the panic, its borrow accounting was still returned
    /// (`outstanding()` was decremented), and this method stays `false`
    /// permanently; a later internal finish is a no-op. The panic is
    /// re-raised only after the retirement batch is consistent.
    pub fn released(&self) -> bool {
        self.released.load(Ordering::Acquire)
    }

    /// Allocation-wide live borrow count in this domain, including overlapping
    /// imports. Imports made by independent runtimes belong to their own
    /// per-domain registries and are not counted here. A panicking release
    /// still decrements this count even though [`released`](Self::released)
    /// stays `false`.
    pub fn outstanding(&self) -> usize {
        self.record.outstanding()
    }

    /// The allocation-wide borrow record shared by overlapping imports.
    pub fn borrow_record(&self) -> &Arc<ForeignBorrowRecord> {
        &self.record
    }

    /// Invoke the owner's release callback and update borrow accounting.
    ///
    /// A panicking callback is caught so borrow accounting is never skipped; the
    /// panic payload is returned so the caller can re-raise it only after the
    /// whole retirement batch is consistent. In that panic case the callback was
    /// already consumed, `retired` is set, borrow accounting is returned, and
    /// `released()` remains `false` permanently; a second call is a no-op.
    pub(crate) fn finish(&self) -> Option<Box<dyn std::any::Any + Send>> {
        if self.retired.swap(true, Ordering::AcqRel) {
            return None;
        }
        let owner = self
            .owner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .take();
        let panic = owner.and_then(|owner| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| owner.release())).err()
        });
        if panic.is_none() {
            self.released.store(true, Ordering::Release);
        }
        self.record.release_one();
        panic
    }
}

impl std::fmt::Debug for ForeignAllocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForeignAllocation")
            .field("base", &self.base)
            .field("range_bytes", &self.range_bytes)
            .field("outstanding", &self.outstanding())
            .field("released", &self.released())
            .finish()
    }
}

/// Pointer attributes queried from the driver (or supplied by a test probe).
#[derive(Debug, Clone)]
pub(crate) struct PointerFacts {
    pub(crate) memory_type: u32,
    pub(crate) device_ordinal: i32,
    /// `None` when `CU_POINTER_ATTRIBUTE_CONTEXT` is the documented null
    /// context of stream-ordered pooled memory.
    pub(crate) context: Option<usize>,
    pub(crate) base: u64,
    pub(crate) range_bytes: usize,
    pub(crate) mempool: Option<usize>,
    pub(crate) pool_access: Option<u32>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ValidatedForeign {
    pub(crate) base: u64,
    pub(crate) range_bytes: usize,
}

const CU_MEMORYTYPE_DEVICE: u32 = 2;
const CU_MEM_ACCESS_PROT_READWRITE: u32 = 3;

pub(crate) fn validate_pointer_facts(
    expected_device: usize,
    runtime_context: usize,
    ptr: u64,
    bytes: usize,
    align: usize,
    facts: &PointerFacts,
) -> Result<ValidatedForeign, ForeignImportError> {
    if facts.memory_type != CU_MEMORYTYPE_DEVICE {
        return Err(ForeignImportError::NotDeviceMemory {
            memory_type: facts.memory_type,
        });
    }
    let expected_device_i32 = i32::try_from(expected_device).unwrap_or(i32::MAX);
    if facts.device_ordinal != expected_device_i32 {
        return Err(ForeignImportError::DeviceMismatch {
            expected: expected_device,
            found: facts.device_ordinal,
        });
    }
    match facts.context {
        Some(context) if context != runtime_context => {
            // Non-null context evidence wins over any pool evidence; a
            // contradictory pool handle cannot make a foreign-context pointer
            // acceptable.
            return Err(ForeignImportError::ContextMismatch);
        }
        Some(_) => {
            // Explicit primary-context match. If pool attributes are also
            // present and contradict the device access, reject the conflict
            // instead of accepting mixed evidence.
            if facts.mempool.is_some() && facts.pool_access != Some(CU_MEM_ACCESS_PROT_READWRITE) {
                return Err(ForeignImportError::ContextMismatch);
            }
        }
        None => {
            // Stream-ordered allocations may report a null pointer context.
            // The approved alternative is non-null MEMPOOL_HANDLE + matching
            // device ordinal (checked above) + PROT_READWRITE for that device.
            if facts.mempool.is_none() || facts.pool_access != Some(CU_MEM_ACCESS_PROT_READWRITE) {
                return Err(ForeignImportError::ContextMismatch);
            }
        }
    }
    let end = ptr
        .checked_add(u64::try_from(bytes).unwrap_or(u64::MAX))
        .ok_or(ForeignImportError::OutOfRange {
            ptr,
            bytes,
            base: facts.base,
            range_bytes: facts.range_bytes,
        })?;
    let range_end = facts
        .base
        .checked_add(u64::try_from(facts.range_bytes).unwrap_or(u64::MAX))
        .ok_or(ForeignImportError::OutOfRange {
            ptr,
            bytes,
            base: facts.base,
            range_bytes: facts.range_bytes,
        })?;
    if ptr < facts.base || end > range_end {
        return Err(ForeignImportError::OutOfRange {
            ptr,
            bytes,
            base: facts.base,
            range_bytes: facts.range_bytes,
        });
    }
    if ptr % align as u64 != 0 {
        return Err(ForeignImportError::Misaligned { ptr, align });
    }
    Ok(ValidatedForeign {
        base: facts.base,
        range_bytes: facts.range_bytes,
    })
}

/// Narrow driver seam so rejection and readiness ordering can be tested on the
/// host without a CUDA device.
pub(crate) trait ForeignProbe {
    fn pointer_facts(
        &self,
        domain: &Arc<Domain>,
        ptr: u64,
    ) -> Result<PointerFacts, ForeignImportError>;
    fn wait_stream(&self, domain: &Arc<Domain>, stream: u64) -> Result<(), ForeignImportError>;
    fn wait_event(&self, domain: &Arc<Domain>, event: u64) -> Result<(), ForeignImportError>;
}

pub(crate) struct DriverProbe;

impl ForeignProbe for DriverProbe {
    fn pointer_facts(
        &self,
        domain: &Arc<Domain>,
        ptr: u64,
    ) -> Result<PointerFacts, ForeignImportError> {
        let _scope = domain.scope().map_err(map_runtime_error)?;
        unsafe {
            let memory_type = query_attr::<u32>(
                ptr,
                sys::CUpointer_attribute::CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                "cuPointerGetAttribute",
            )?;
            let device_ordinal = query_attr::<i32>(
                ptr,
                sys::CUpointer_attribute::CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
                "cuPointerGetAttribute",
            )?;
            let context_ptr = query_attr::<sys::CUcontext>(
                ptr,
                sys::CUpointer_attribute::CU_POINTER_ATTRIBUTE_CONTEXT,
                "cuPointerGetAttribute",
            )?;
            let base = query_attr::<u64>(
                ptr,
                sys::CUpointer_attribute::CU_POINTER_ATTRIBUTE_RANGE_START_ADDR,
                "cuPointerGetAttribute",
            )?;
            let range_bytes = query_attr::<usize>(
                ptr,
                sys::CUpointer_attribute::CU_POINTER_ATTRIBUTE_RANGE_SIZE,
                "cuPointerGetAttribute",
            )?;
            let pool = query_attr::<sys::CUmemoryPool>(
                ptr,
                sys::CUpointer_attribute::CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE,
                "cuPointerGetAttribute",
            )?;
            let mempool = if pool.is_null() {
                None
            } else {
                Some(pool as usize)
            };
            let pool_access = if pool.is_null() {
                None
            } else {
                let mut flags = sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_NONE;
                let mut location = sys::CUmemLocation {
                    type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
                    id: domain.ordinal() as i32,
                };
                let status = sys::cuMemPoolGetAccess(&mut flags, pool, &mut location).result();
                match status {
                    Ok(()) => Some(flags as u32),
                    Err(error) => {
                        return Err(ForeignImportError::Driver {
                            context: "cuMemPoolGetAccess",
                            source: error,
                        })
                    }
                }
            };
            Ok(PointerFacts {
                memory_type,
                device_ordinal,
                context: if context_ptr.is_null() {
                    None
                } else {
                    Some(context_ptr as usize)
                },
                base,
                range_bytes,
                mempool,
                pool_access,
            })
        }
    }

    fn wait_stream(&self, domain: &Arc<Domain>, stream: u64) -> Result<(), ForeignImportError> {
        let _scope = domain.scope().map_err(map_runtime_error)?;
        let raw_stream = stream as usize as sys::CUstream;
        if stream != 0 {
            let mut context = ptr::null_mut();
            let status = unsafe { sys::cuStreamGetCtx(raw_stream, &mut context) }.result();
            match status {
                Ok(()) => {
                    if context != domain.holder().raw() {
                        return Err(ForeignImportError::ContextMismatch);
                    }
                }
                Err(source) => {
                    return Err(ForeignImportError::Driver {
                        context: "cuStreamGetCtx",
                        source,
                    })
                }
            }
        }
        let event = drv::event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).map_err(|source| {
            ForeignImportError::Driver {
                context: "cuEventCreate",
                source,
            }
        })?;
        if let Err(source) = unsafe { drv::event::record(event, raw_stream) } {
            // SAFETY: the event was just created in the active context and was
            // never recorded successfully.
            unsafe {
                let _ = drv::event::destroy(event);
            }
            return Err(ForeignImportError::Driver {
                context: "cuEventRecord",
                source,
            });
        }
        let waited = unsafe {
            drv::stream::wait_event(
                domain.stream(),
                event,
                sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
            )
        };
        // SAFETY: the wait was enqueued (or rejected); CUDA defers destruction of
        // a recorded event until any outstanding wait no longer references it.
        unsafe {
            let _ = drv::event::destroy(event);
        }
        match waited {
            Ok(()) => Ok(()),
            Err(error)
                if error.0 == sys::CUresult::CUDA_ERROR_INVALID_HANDLE
                    || error.0 == sys::CUresult::CUDA_ERROR_INVALID_CONTEXT =>
            {
                Err(ForeignImportError::ContextMismatch)
            }
            Err(source) => Err(ForeignImportError::Driver {
                context: "cuStreamWaitEvent",
                source,
            }),
        }
    }

    fn wait_event(&self, domain: &Arc<Domain>, event: u64) -> Result<(), ForeignImportError> {
        let _scope = domain.scope().map_err(map_runtime_error)?;
        let raw_event = event as usize as sys::CUevent;
        let waited = unsafe {
            drv::stream::wait_event(
                domain.stream(),
                raw_event,
                sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
            )
        };
        match waited {
            Ok(()) => Ok(()),
            Err(error)
                if error.0 == sys::CUresult::CUDA_ERROR_INVALID_HANDLE
                    || error.0 == sys::CUresult::CUDA_ERROR_INVALID_CONTEXT =>
            {
                Err(ForeignImportError::ContextMismatch)
            }
            Err(source) => Err(ForeignImportError::Driver {
                context: "cuStreamWaitEvent",
                source,
            }),
        }
    }
}

unsafe fn query_attr<T>(
    ptr: u64,
    attribute: sys::CUpointer_attribute,
    context: &'static str,
) -> Result<T, ForeignImportError> {
    let mut value = std::mem::MaybeUninit::<T>::zeroed();
    // SAFETY: `value` points to a properly sized, writable object for the
    // requested pointer attribute; `ptr` is the caller's imported pointer.
    let status = unsafe {
        sys::cuPointerGetAttribute(
            value.as_mut_ptr().cast::<c_void>(),
            attribute,
            ptr as sys::CUdeviceptr,
        )
    }
    .result();
    match status {
        Ok(()) => {
            // SAFETY: the driver succeeded and initialised the attribute value.
            Ok(unsafe { value.assume_init() })
        }
        Err(error) if error.0 == sys::CUresult::CUDA_ERROR_INVALID_VALUE => {
            Err(ForeignImportError::InvalidPointer)
        }
        Err(source) => Err(ForeignImportError::Driver { context, source }),
    }
}

pub(crate) fn map_runtime_error(error: Error) -> ForeignImportError {
    match error {
        Error::Closed => ForeignImportError::Closed,
        Error::Broken { detail } => ForeignImportError::Broken { detail },
        Error::Driver { context, source } => ForeignImportError::Driver { context, source },
        other => ForeignImportError::Broken {
            detail: other.to_string(),
        },
    }
}

pub(crate) unsafe fn import_foreign_with<O, P>(
    domain: &Arc<Domain>,
    ptr: u64,
    bytes: usize,
    align: usize,
    ready: ReadyOn,
    owner: O,
    probe: &P,
) -> Result<(Buffer, Arc<ForeignAllocation>), ForeignImportRejected<O>>
where
    O: ForeignOwner + 'static,
    P: ForeignProbe,
{
    if let Some(detail) = domain.broken() {
        return Err(ForeignImportRejected {
            error: ForeignImportError::Broken { detail },
            owner,
        });
    }
    if align == 0 || !align.is_power_of_two() {
        return Err(ForeignImportRejected {
            error: ForeignImportError::InvalidAlignment { align },
            owner,
        });
    }
    let (base, range_bytes) = if bytes == 0 {
        (0, 0)
    } else {
        if ptr == 0 {
            return Err(ForeignImportRejected {
                error: ForeignImportError::NullPointer,
                owner,
            });
        }
        let facts = match probe.pointer_facts(domain, ptr) {
            Ok(facts) => facts,
            Err(error) => {
                return Err(ForeignImportRejected { error, owner });
            }
        };
        let validated = match validate_pointer_facts(
            domain.ordinal(),
            domain.holder().raw() as usize,
            ptr,
            bytes,
            align,
            &facts,
        ) {
            Ok(validated) => validated,
            Err(error) => {
                return Err(ForeignImportRejected { error, owner });
            }
        };
        if !domain.foreign_capacity_available() {
            return Err(ForeignImportRejected {
                error: ForeignImportError::Backpressure {
                    limit: domain.foreign_capacity_limit(),
                },
                owner,
            });
        }
        if let Some(detail) = domain.broken() {
            return Err(ForeignImportRejected {
                error: ForeignImportError::Broken { detail },
                owner,
            });
        }
        match ready.kind {
            ReadyKind::Synchronized => {}
            ReadyKind::Stream(stream) => {
                if let Err(error) = probe.wait_stream(domain, stream) {
                    return Err(ForeignImportRejected { error, owner });
                }
            }
            ReadyKind::Event(event) => {
                if let Err(error) = probe.wait_event(domain, event) {
                    return Err(ForeignImportRejected { error, owner });
                }
            }
        }
        // The readiness wait is the commit point: once it is enqueued, a later
        // state change (for example another thread breaking the domain) must
        // not return the owner. The import commits and later reads fail closed
        // through the normal broken-domain path.
        (validated.base, validated.range_bytes)
    };
    if bytes == 0 {
        if !domain.foreign_capacity_available() {
            return Err(ForeignImportRejected {
                error: ForeignImportError::Backpressure {
                    limit: domain.foreign_capacity_limit(),
                },
                owner,
            });
        }
        if let Some(detail) = domain.broken() {
            return Err(ForeignImportRejected {
                error: ForeignImportError::Broken { detail },
                owner,
            });
        }
    }
    let owner: Box<dyn ForeignOwner> = Box::new(owner);
    Ok(domain.accept_foreign(ptr, bytes, align, owner, base, range_bytes))
}

impl Buffer {
    /// Whether this buffer holds an imported read-only allocation.
    pub fn is_foreign(&self) -> bool {
        self.alloc().is_foreign()
    }

    /// Whether this buffer is read-only to the runtime's checked write paths.
    /// Imported foreign buffers are always read-only.
    pub fn is_read_only(&self) -> bool {
        self.is_foreign()
    }

    /// Whether this is the only holder of the allocation's internal record.
    /// This narrows runtime-internal sharing only (external `Arc<Buffer>`
    /// wrappers do not clone the record); a foreign buffer remains read-only
    /// regardless.
    pub fn is_unique(&self) -> bool {
        self.alloc().is_unique()
    }

    /// The foreign allocation record for an imported buffer, or `None` for an
    /// owned allocation.
    pub fn foreign_allocation(&self) -> Option<&Arc<ForeignAllocation>> {
        self.alloc().foreign_allocation()
    }
}

pub(crate) fn make_foreign_buffer(
    domain: Arc<Domain>,
    ptr: u64,
    bytes: usize,
    align: usize,
    owner: Box<dyn ForeignOwner>,
    range: ValidatedForeign,
    record: Arc<ForeignBorrowRecord>,
) -> (Buffer, Arc<ForeignAllocation>) {
    let allocation = Arc::new(ForeignAllocation::new(
        range.base,
        range.range_bytes,
        owner,
        Arc::clone(&record),
    ));
    let inner = Arc::new(AllocInner::foreign(
        ptr as sys::CUdeviceptr,
        bytes,
        Arc::clone(&allocation),
    ));
    let alloc = Alloc::from_inner(inner, domain);
    (Buffer::from_parts(alloc, bytes, align), allocation)
}

pub(crate) fn new_borrow_record(
    device: usize,
    base: u64,
    range_bytes: usize,
) -> Arc<ForeignBorrowRecord> {
    Arc::new(ForeignBorrowRecord::new(device, base, range_bytes))
}

#[cfg(test)]
pub(crate) mod tests;
