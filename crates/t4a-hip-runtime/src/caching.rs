//! A coalescing caching allocator for HIP on the block policy it shares with
//! `t4a-cuda-runtime::CachingAllocator`.
//!
//! The policy itself (block bookkeeping, best fit, split/coalesce, stream retirement and the
//! release-cache-then-retry-once `malloc` loop) is `t4a-caching-core`, a port of PyTorch's
//! `c10/cuda/CUDACachingAllocator.cpp` at pytorch@0f642aa7b59127879b8ec612467f99f7a4bb91aa
//! (MIT OR Apache-2.0 here; upstream PyTorch notice applies). This module keeps what is
//! HIP's: the driver calls, VMM capability selection, and the two segment models below.
//!
//! With HIP virtual memory management (ROCm 7+), one virtual range per
//! (stream, pool) is reserved and physical memory is mapped on demand in units of
//! `hipMemGetAllocationGranularity`. Free blocks split and coalesce inside their
//! segment. On OOM the allocator drains pending events, unmaps wholly free mapped
//! ranges, and retries once.
//!
//! Without VMM support the allocator falls back to synchronous `hipMalloc`/`hipFree`
//! backing with the same block policy, stream retirement, accounting, and
//! release-idle-then-retry behaviour. Only whole idle backing allocations are freed.
//!
//! A segment whose teardown fails part-way keeps every record a retry needs (mappings,
//! unreleased handles, the reserved range or the `hipMalloc` pointer) and is retried on each
//! cache release and at drop. Dropping the allocator returns every segment to the driver,
//! including those holding outstanding raw allocations from [`CachingAllocator::malloc`]:
//! after the streams that used them are synchronised, those pointers become invalid.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use t4a_caching_core::{Backend, BlockCore, BlockId, SegmentId};

use t4a_hip_sys::{
    HipEvent, HipMemGenericAllocationHandle, HipStream, HipTable, MemAccessDesc, MemAllocationProp,
    HIP_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, HIP_ERROR_NOT_READY,
    HIP_ERROR_NOT_SUPPORTED, HIP_ERROR_OUT_OF_MEMORY, HIP_EVENT_DISABLE_TIMING,
    HIP_MEM_ACCESS_FLAGS_PROT_READ_WRITE, HIP_MEM_ALLOCATION_GRANULARITY_MINIMUM,
};

use crate::device::check;
use crate::error::{Error, Result};

/// All sizes are rounded to at least 512 bytes.
pub const K_MIN_BLOCK_SIZE: usize = t4a_caching_core::K_MIN_BLOCK_SIZE;
/// Largest "small" allocation is 1 MiB.
pub const K_SMALL_SIZE: usize = t4a_caching_core::K_SMALL_SIZE;

/// Counters of one caching allocator.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CachingAllocatorStats {
    /// Bytes in blocks handed out.
    pub allocated_bytes: u64,
    /// Bytes of physical backing mapped or allocated.
    pub reserved_bytes: u64,
    /// Allocated bytes plus freed blocks still waiting on events.
    pub active_bytes: u64,
    /// Live backing segments.
    pub segments: usize,
    /// Number of allocation retries after releasing the cache.
    pub num_alloc_retries: u64,
    /// Number of final out-of-memory reports.
    pub num_ooms: u64,
    /// Number of synchronise-all-streams passes.
    pub num_sync_all_streams: u64,
    /// Physical maps (VMM) or backing allocations (fallback).
    pub num_device_alloc: u64,
    /// Physical unmaps (VMM) or backing frees (fallback).
    pub num_device_free: u64,
}

/// Requested or resolved HIP allocator backing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocatorMode {
    /// Use VMM when the device and runtime export it, else the synchronous fallback.
    Auto,
    /// Require HIP VMM; refuse to open when the device or symbols lack it.
    Vmm,
    /// Force synchronous `hipMalloc`/`hipFree` backing.
    Fallback,
}

/// Which backing an opened allocator uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocatorBacking {
    /// HIP virtual memory management with driver granularity.
    Vmm,
    /// Synchronous `hipMalloc`/`hipFree` fallback.
    Fallback,
}

/// Driver operations the allocator needs. Tests substitute a host model.
pub(crate) trait Driver: Send {
    fn total_global_mem(&self) -> usize;
    /// `Some(granularity)` for VMM backing, `None` for synchronous fallback.
    fn vmm_granularity(&self) -> Option<usize>;
    fn address_reserve(&mut self, bytes: usize) -> Result<u64>;
    fn address_free(&mut self, ptr: u64, bytes: usize) -> Result<()>;
    fn mem_create(&mut self, bytes: usize) -> Result<Option<u64>>;
    fn mem_release(&mut self, handle: u64) -> Result<()>;
    fn mem_map(&mut self, ptr: u64, bytes: usize, handle: u64) -> Result<()>;
    fn mem_unmap(&mut self, ptr: u64, bytes: usize) -> Result<()>;
    fn set_access(&mut self, ptr: u64, bytes: usize) -> Result<()>;
    fn alloc(&mut self, bytes: usize) -> Result<Option<u64>>;
    fn free(&mut self, ptr: u64, bytes: usize) -> Result<()>;
    fn stream_synchronize(&mut self, stream: u64) -> Result<()>;
    fn event_create(&mut self) -> Result<u64>;
    fn event_record(&mut self, event: u64, stream: u64) -> Result<()>;
    fn event_query(&mut self, event: u64) -> Result<bool>;
    fn event_synchronize(&mut self, event: u64) -> Result<()>;
    fn event_destroy(&mut self, event: u64);
}

/// `hipErrorInvalidValue`: what a runtime that predates an attribute returns for it.
const HIP_ERROR_INVALID_VALUE: i32 = 1;

/// Whether `hipDeviceGetAttribute(VMM)` answered that the capability itself is unknown or
/// unsupported, rather than failing.
fn attribute_code_is_unsupported(code: i32) -> bool {
    code == HIP_ERROR_NOT_SUPPORTED || code == HIP_ERROR_INVALID_VALUE
}

/// Whether `hipMemGetAllocationGranularity` answered that VMM is unsupported, rather than
/// failing.
fn granularity_code_is_unsupported(code: i32) -> bool {
    code == HIP_ERROR_NOT_SUPPORTED
}

/// Outcome of one VMM capability query that did not fail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Capability<T> {
    /// The query answered.
    Supported(T),
    /// The runtime or device reports the capability itself as unsupported (why).
    Unsupported(String),
}

/// The capability queries [`select_backing`] runs. Tests substitute a host model.
pub(crate) trait VmmProbe {
    /// Whether the runtime exports every VMM entry point the allocator calls.
    fn has_vmm_symbols(&self) -> bool;
    /// `hipDeviceGetAttribute(hipDeviceAttributeVirtualMemoryManagementSupported)`.
    fn vmm_attribute(&mut self) -> Result<Capability<bool>>;
    /// `hipMemGetAllocationGranularity(MINIMUM)` for pinned device memory.
    fn granularity(&mut self) -> Result<Capability<usize>>;
}

/// Why VMM cannot be used, or its granularity. Real driver errors are returned as `Err`.
fn probe_vmm(probe: &mut dyn VmmProbe) -> Result<std::result::Result<usize, String>> {
    if !probe.has_vmm_symbols() {
        return Ok(Err("the HIP runtime lacks the VMM entry points".to_string()));
    }
    match probe.vmm_attribute()? {
        Capability::Unsupported(why) => return Ok(Err(why)),
        Capability::Supported(false) => {
            return Ok(Err("the device reports no VMM support".to_string()))
        }
        Capability::Supported(true) => {}
    }
    match probe.granularity()? {
        Capability::Unsupported(why) => Ok(Err(why)),
        Capability::Supported(0) => {
            Ok(Err("hipMemGetAllocationGranularity returned 0".to_string()))
        }
        Capability::Supported(granularity) => Ok(Ok(granularity)),
    }
}

/// Resolve `mode` to a backing: `Some(granularity)` for VMM, `None` for the synchronous
/// fallback.
///
/// [`AllocatorMode::Fallback`] runs no query. Otherwise a capability reported as unsupported
/// (missing symbols, the attribute unknown or answered `0`, the granularity query answering
/// `hipErrorNotSupported` or `0`) means "no VMM": [`AllocatorMode::Auto`] falls back and
/// [`AllocatorMode::Vmm`] returns [`Error::Unsupported`]. Any other driver error is returned
/// in both modes: a broken driver is never mistaken for a device without VMM.
pub(crate) fn select_backing(
    mode: AllocatorMode,
    probe: &mut dyn VmmProbe,
    device: &str,
) -> Result<Option<usize>> {
    if mode == AllocatorMode::Fallback {
        return Ok(None);
    }
    match probe_vmm(probe)? {
        Ok(granularity) => Ok(Some(granularity)),
        Err(why) if mode == AllocatorMode::Vmm => Err(Error::Unsupported {
            detail: format!("HIP device {device} cannot use VMM: {why}"),
        }),
        Err(_) => Ok(None),
    }
}

/// [`VmmProbe`] over the loaded HIP runtime, for a device made current by the caller.
struct HipProbe {
    hip: &'static HipTable,
    ordinal: i32,
}

impl VmmProbe for HipProbe {
    fn has_vmm_symbols(&self) -> bool {
        let hip = self.hip;
        hip.mem_address_reserve.is_some()
            && hip.mem_address_free.is_some()
            && hip.mem_create.is_some()
            && hip.mem_release.is_some()
            && hip.mem_map.is_some()
            && hip.mem_unmap.is_some()
            && hip.mem_set_access.is_some()
            && hip.mem_get_allocation_granularity.is_some()
    }

    fn vmm_attribute(&mut self) -> Result<Capability<bool>> {
        let mut supported = 0i32;
        // SAFETY: `device_get_attribute` is `hipDeviceGetAttribute` from the loaded HIP
        // runtime (signature `(int*, hipDeviceAttribute_t, int)`). `&mut supported` is a
        // valid, aligned, writable `i32` that outlives the call and is the only output the
        // runtime writes; the attribute is a plain enum value and `self.ordinal` was
        // validated by `device_info` and made current by `hipSetDevice` before the probe was
        // built.
        let code = unsafe {
            (self.hip.device_get_attribute)(
                &mut supported,
                HIP_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                self.ordinal,
            )
        };
        if attribute_code_is_unsupported(code) {
            let error =
                check(self.hip, "hipDeviceGetAttribute(VMM)", code).expect_err("non-success code");
            return Ok(Capability::Unsupported(error.to_string()));
        }
        check(self.hip, "hipDeviceGetAttribute(VMM)", code)?;
        Ok(Capability::Supported(supported != 0))
    }

    fn granularity(&mut self) -> Result<Capability<usize>> {
        let f = self
            .hip
            .mem_get_allocation_granularity
            .ok_or_else(|| Error::invalid("granularity queried without VMM symbols"))?;
        let prop = MemAllocationProp::device(self.ordinal);
        let mut g: usize = 0;
        // SAFETY: `f` is `hipMemGetAllocationGranularity` resolved from the loaded HIP
        // runtime (`(size_t*, const hipMemAllocationProp*, hipMemAllocationGranularity_flags)`).
        // `&mut g` is a valid, aligned, writable `usize` (= `size_t`) that outlives the call
        // and is the only output. `prop` is a fully initialised `#[repr(C)]`
        // `MemAllocationProp` (layout asserted in t4a-hip-sys) living on this stack frame for
        // the whole call; the runtime only reads it. The device named in `prop` is the
        // validated, current ordinal.
        let code = unsafe {
            f(
                &mut g,
                &prop as *const MemAllocationProp,
                HIP_MEM_ALLOCATION_GRANULARITY_MINIMUM,
            )
        };
        if granularity_code_is_unsupported(code) {
            let error = check(self.hip, "hipMemGetAllocationGranularity", code)
                .expect_err("non-success code");
            return Ok(Capability::Unsupported(error.to_string()));
        }
        check(self.hip, "hipMemGetAllocationGranularity", code)?;
        Ok(Capability::Supported(g))
    }
}

struct HipDriver {
    hip: &'static HipTable,
    ordinal: i32,
    total_global_mem: usize,
    granularity: Option<usize>,
}

impl HipDriver {
    fn open(hip: &'static HipTable, ordinal: usize, mode: AllocatorMode) -> Result<Self> {
        let info = crate::device::device_info(ordinal)?;
        let ordinal_i32 =
            i32::try_from(ordinal).map_err(|_| Error::InvalidDevice { ordinal, count: 0 })?;
        // Make the device current before querying attributes or VMM properties.
        check(hip, "hipSetDevice", unsafe {
            (hip.set_device)(ordinal_i32)
        })?;
        let mut probe = HipProbe {
            hip,
            ordinal: ordinal_i32,
        };
        let granularity = select_backing(
            mode,
            &mut probe,
            &format!("{ordinal} ({})", info.gcn_arch_name),
        )?;
        Ok(Self {
            hip,
            ordinal: ordinal_i32,
            total_global_mem: usize::try_from(info.total_global_mem).unwrap_or(usize::MAX),
            granularity,
        })
    }

    fn activate(&self) -> Result<()> {
        check(self.hip, "hipSetDevice", unsafe {
            (self.hip.set_device)(self.ordinal)
        })
    }
}

fn as_stream(stream: u64) -> HipStream {
    stream as usize as *mut std::ffi::c_void
}

fn as_event(event: u64) -> HipEvent {
    event as usize as *mut std::ffi::c_void
}

impl Driver for HipDriver {
    fn total_global_mem(&self) -> usize {
        self.total_global_mem
    }
    fn vmm_granularity(&self) -> Option<usize> {
        self.granularity
    }
    fn address_reserve(&mut self, bytes: usize) -> Result<u64> {
        self.activate()?;
        let f = self.hip.mem_address_reserve.expect("VMM symbols checked");
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        check(self.hip, "hipMemAddressReserve", unsafe {
            f(&mut ptr, bytes, 0, std::ptr::null_mut(), 0)
        })?;
        Ok(ptr as usize as u64)
    }
    fn address_free(&mut self, ptr: u64, bytes: usize) -> Result<()> {
        self.activate()?;
        let f = self.hip.mem_address_free.expect("VMM symbols checked");
        check(self.hip, "hipMemAddressFree", unsafe {
            f(ptr as usize as *mut std::ffi::c_void, bytes)
        })
    }
    fn mem_create(&mut self, bytes: usize) -> Result<Option<u64>> {
        self.activate()?;
        let f = self.hip.mem_create.expect("VMM symbols checked");
        let prop = MemAllocationProp::device(self.ordinal);
        let mut handle: HipMemGenericAllocationHandle = std::ptr::null_mut();
        let code = unsafe { f(&mut handle, bytes, &prop as *const _, 0) };
        if code == HIP_ERROR_OUT_OF_MEMORY {
            return Ok(None);
        }
        check(self.hip, "hipMemCreate", code)?;
        Ok(Some(handle as usize as u64))
    }
    fn mem_release(&mut self, handle: u64) -> Result<()> {
        self.activate()?;
        let f = self.hip.mem_release.expect("VMM symbols checked");
        check(self.hip, "hipMemRelease", unsafe {
            f(handle as usize as HipMemGenericAllocationHandle)
        })
    }
    fn mem_map(&mut self, ptr: u64, bytes: usize, handle: u64) -> Result<()> {
        self.activate()?;
        let f = self.hip.mem_map.expect("VMM symbols checked");
        check(self.hip, "hipMemMap", unsafe {
            f(
                ptr as usize as *mut std::ffi::c_void,
                bytes,
                0,
                handle as usize as HipMemGenericAllocationHandle,
                0,
            )
        })
    }
    fn mem_unmap(&mut self, ptr: u64, bytes: usize) -> Result<()> {
        self.activate()?;
        let f = self.hip.mem_unmap.expect("VMM symbols checked");
        check(self.hip, "hipMemUnmap", unsafe {
            f(ptr as usize as *mut std::ffi::c_void, bytes)
        })
    }
    fn set_access(&mut self, ptr: u64, bytes: usize) -> Result<()> {
        self.activate()?;
        let f = self.hip.mem_set_access.expect("VMM symbols checked");
        let desc = MemAccessDesc {
            location: t4a_hip_sys::MemLocation {
                kind: t4a_hip_sys::HIP_MEM_LOCATION_TYPE_DEVICE,
                id: self.ordinal,
            },
            flags: HIP_MEM_ACCESS_FLAGS_PROT_READ_WRITE,
        };
        check(self.hip, "hipMemSetAccess", unsafe {
            f(
                ptr as usize as *mut std::ffi::c_void,
                bytes,
                &desc as *const MemAccessDesc,
                1,
            )
        })
    }
    fn alloc(&mut self, bytes: usize) -> Result<Option<u64>> {
        self.activate()?;
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let code = unsafe { (self.hip.malloc)(&mut ptr, bytes) };
        if code == HIP_ERROR_OUT_OF_MEMORY {
            return Ok(None);
        }
        check(self.hip, "hipMalloc", code)?;
        Ok(Some(ptr as usize as u64))
    }
    fn free(&mut self, ptr: u64, _bytes: usize) -> Result<()> {
        self.activate()?;
        check(self.hip, "hipFree", unsafe {
            (self.hip.free)(ptr as usize as *mut std::ffi::c_void)
        })
    }
    fn stream_synchronize(&mut self, stream: u64) -> Result<()> {
        self.activate()?;
        check(self.hip, "hipStreamSynchronize", unsafe {
            (self.hip.stream_synchronize)(as_stream(stream))
        })
    }
    fn event_create(&mut self) -> Result<u64> {
        self.activate()?;
        let mut event: HipEvent = std::ptr::null_mut();
        check(self.hip, "hipEventCreateWithFlags", unsafe {
            (self.hip.event_create_with_flags)(&mut event, HIP_EVENT_DISABLE_TIMING)
        })?;
        Ok(event as usize as u64)
    }
    fn event_record(&mut self, event: u64, stream: u64) -> Result<()> {
        self.activate()?;
        check(self.hip, "hipEventRecord", unsafe {
            (self.hip.event_record)(as_event(event), as_stream(stream))
        })
    }
    fn event_query(&mut self, event: u64) -> Result<bool> {
        self.activate()?;
        let code = unsafe { (self.hip.event_query)(as_event(event)) };
        if code == HIP_ERROR_NOT_READY {
            return Ok(false);
        }
        check(self.hip, "hipEventQuery", code)?;
        Ok(true)
    }
    fn event_synchronize(&mut self, event: u64) -> Result<()> {
        self.activate()?;
        check(self.hip, "hipEventSynchronize", unsafe {
            (self.hip.event_synchronize)(as_event(event))
        })
    }
    fn event_destroy(&mut self, event: u64) {
        if self.activate().is_err() {
            return;
        }
        // SAFETY: the event belongs to the loaded HIP runtime.
        unsafe {
            let _ = (self.hip.event_destroy)(as_event(event));
        }
    }
}

// The event calls go through the shared block policy; the trait is implemented for the trait
// object so `Driver` keeps one method set and the fake driver of the tests stays unchanged.
impl t4a_caching_core::Events for dyn Driver {
    type Error = Error;
    fn event_create(&mut self) -> Result<u64> {
        Driver::event_create(self)
    }
    fn event_record(&mut self, event: u64, stream: u64) -> Result<()> {
        Driver::event_record(self, event, stream)
    }
    fn event_query(&mut self, event: u64) -> Result<bool> {
        Driver::event_query(self, event)
    }
    fn event_synchronize(&mut self, event: u64) -> Result<()> {
        Driver::event_synchronize(self, event)
    }
    fn event_destroy(&mut self, event: u64) {
        Driver::event_destroy(self, event)
    }
}

#[derive(Debug, Clone, Copy)]
struct Mapping {
    size: usize,
    handle: u64,
}

enum Backing {
    Vmm {
        mappings: BTreeMap<u64, Mapping>,
        pending_releases: Vec<u64>,
    },
    Fallback,
}

struct Segment {
    stream: u64,
    ptr: u64,
    size: usize,
    granularity: usize,
    backing: Backing,
    /// The owning stream was synchronised by a teardown attempt. A segment being torn down
    /// has no live block, so no work can reach it afterwards, and a retried teardown does not
    /// need the stream (which may be destroyed by then).
    drained: bool,
}

impl Segment {
    fn new_vmm(driver: &mut dyn Driver, stream: u64, granularity: usize) -> Result<Self> {
        let total = driver.total_global_mem();
        let full_reserve = total + total / 8;
        let size = full_reserve.div_ceil(granularity) * granularity;
        let ptr = driver.address_reserve(size)?;
        Ok(Self {
            stream,
            ptr,
            size,
            granularity,
            backing: Backing::Vmm {
                mappings: BTreeMap::new(),
                pending_releases: Vec::new(),
            },
            drained: false,
        })
    }

    fn new_fallback(driver: &mut dyn Driver, stream: u64, size: usize) -> Result<Option<Self>> {
        let Some(ptr) = driver.alloc(size)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            stream,
            ptr,
            size,
            granularity: K_MIN_BLOCK_SIZE,
            backing: Backing::Fallback,
            drained: false,
        }))
    }

    fn is_fallback(&self) -> bool {
        matches!(self.backing, Backing::Fallback)
    }

    fn retry_releases(&mut self, driver: &mut dyn Driver) -> Result<()> {
        let Backing::Vmm {
            pending_releases, ..
        } = &mut self.backing
        else {
            return Ok(());
        };
        while let Some(&handle) = pending_releases.last() {
            driver.mem_release(handle)?;
            pending_releases.pop();
        }
        Ok(())
    }

    fn mapping_len_at(&self, ptr: u64) -> Option<usize> {
        match &self.backing {
            Backing::Vmm { mappings, .. } => mappings.get(&ptr).map(|m| m.size),
            Backing::Fallback => None,
        }
    }

    /// Bytes currently mapped (VMM) and the number of mappings.
    fn mapped(&self) -> (usize, usize) {
        match &self.backing {
            Backing::Vmm { mappings, .. } => {
                (mappings.values().map(|m| m.size).sum(), mappings.len())
            }
            Backing::Fallback => (0, 0),
        }
    }

    /// Map at least `size` bytes (rounded up to granularity) at `ptr`.
    /// Returns `Ok(0)` when the driver reports out of memory.
    fn map(&mut self, driver: &mut dyn Driver, ptr: u64, size: usize) -> Result<usize> {
        let Backing::Vmm {
            mappings,
            pending_releases,
        } = &mut self.backing
        else {
            return Err(Error::invalid("map called on fallback backing"));
        };
        let g = self.granularity;
        let map_len = size.div_ceil(g) * g;
        debug_assert!(ptr >= self.ptr && ptr + map_len as u64 <= self.ptr + self.size as u64);
        debug_assert!(mappings
            .keys()
            .all(|&p| p + mappings[&p].size as u64 <= ptr || p >= ptr + map_len as u64));
        let Some(handle) = driver.mem_create(map_len)? else {
            return Ok(0);
        };
        if let Err(error) = driver.mem_map(ptr, map_len, handle) {
            if driver.mem_release(handle).is_err() {
                pending_releases.push(handle);
            }
            return Err(error);
        }
        mappings.insert(
            ptr,
            Mapping {
                size: map_len,
                handle,
            },
        );
        // ROCm 7.2.1 can reject hipMemSetAccess on a range adjacent to an existing
        // mapping depending on load order, while accepting the whole contiguous mapped
        // run. Set access over that run (idempotent for earlier mappings).
        let mut span_start = ptr;
        for (&p, m) in mappings.range(..ptr).rev() {
            if p + m.size as u64 == span_start {
                span_start = p;
            } else {
                break;
            }
        }
        let mut span_end = ptr + map_len as u64;
        for (&p, m) in mappings.range((std::ops::Bound::Excluded(ptr), std::ops::Bound::Unbounded))
        {
            if p == span_end {
                span_end = p + m.size as u64;
            } else {
                break;
            }
        }
        if let Err(error) = driver.set_access(span_start, (span_end - span_start) as usize) {
            // Roll back the new mapping and physical handle. If unmap itself fails the
            // mapping record stays so the block is quarantined as mapped and teardown can
            // retry it; no caller sees it as allocatable free memory.
            if driver.mem_unmap(ptr, map_len).is_ok() {
                mappings.remove(&ptr);
                if driver.mem_release(handle).is_err() {
                    pending_releases.push(handle);
                }
            }
            return Err(error);
        }
        Ok(map_len)
    }

    /// Unmap one wholly free mapping starting at `ptr`; the stream is drained first.
    /// Returns the unmapped size and, if the physical handle release failed after the
    /// VA range was already unmapped, that error so the caller can still update its
    /// bookkeeping before reporting it.
    fn unmap_mapping(
        &mut self,
        driver: &mut dyn Driver,
        ptr: u64,
    ) -> Result<(usize, Option<Error>)> {
        let Backing::Vmm {
            mappings,
            pending_releases,
        } = &mut self.backing
        else {
            return Err(Error::invalid("unmap called on fallback backing"));
        };
        let Some(mapping) = mappings.get(&ptr).copied() else {
            return Ok((0, None));
        };
        driver.stream_synchronize(self.stream)?;
        driver.mem_unmap(ptr, mapping.size)?;
        mappings.remove(&ptr);
        let release_error = match driver.mem_release(mapping.handle) {
            Ok(()) => None,
            Err(error) => {
                pending_releases.push(mapping.handle);
                Some(error)
            }
        };
        Ok((mapping.size, release_error))
    }

    fn mappings(&self) -> Vec<(u64, usize)> {
        match &self.backing {
            Backing::Vmm { mappings, .. } => {
                mappings.iter().map(|(&ptr, m)| (ptr, m.size)).collect()
            }
            Backing::Fallback => Vec::new(),
        }
    }

    /// Return the whole segment to the driver. Retryable: each step drops its record only
    /// after the driver call succeeded, so a failed `hipMemUnmap`, `hipMemRelease`,
    /// `hipMemAddressFree` or `hipFree` leaves exactly the state a later attempt needs.
    fn destroy(&mut self, driver: &mut dyn Driver) -> Result<()> {
        if !self.drained {
            driver.stream_synchronize(self.stream)?;
            self.drained = true;
        }
        match &mut self.backing {
            Backing::Vmm {
                mappings,
                pending_releases,
            } => {
                let live: Vec<(u64, Mapping)> = mappings.iter().map(|(&p, &m)| (p, m)).collect();
                for (ptr, m) in live {
                    driver.mem_unmap(ptr, m.size)?;
                    mappings.remove(&ptr);
                    if driver.mem_release(m.handle).is_err() {
                        pending_releases.push(m.handle);
                    }
                }
                while let Some(&handle) = pending_releases.last() {
                    driver.mem_release(handle)?;
                    pending_releases.pop();
                }
                driver.address_free(self.ptr, self.size)
            }
            Backing::Fallback => driver.free(self.ptr, self.size),
        }
    }
}

/// The HIP side of the allocator: the driver, the live segments and the segments whose
/// teardown failed and is retried (`retiring`).
struct Segments {
    driver: Box<dyn Driver>,
    vmm_granularity: Option<usize>,
    segments: HashMap<SegmentId, Segment>,
    next_segment: SegmentId,
    /// Segments without blocks whose teardown failed part-way. They keep every record a
    /// retry needs and are retried on each cache release and at drop; their backing still
    /// counts in `reserved_bytes` and `segments` until it is returned.
    retiring: Vec<Segment>,
}

impl Backend for Segments {
    type Error = Error;
    type Events = dyn Driver;

    fn events(&mut self) -> &mut (dyn Driver + 'static) {
        self.driver.as_mut()
    }

    fn try_allocate(
        &mut self,
        core: &mut BlockCore,
        stream: u64,
        pool: usize,
        size: usize,
    ) -> Result<Option<BlockId>> {
        let Some(mut candidate) = self.find_expandable_block(core, stream, pool, size)? else {
            return Ok(None);
        };
        if !core.b(candidate).mapped {
            let to_map = core.b(candidate).size.min(size);
            let ok = match self.map_block(core, candidate, to_map) {
                Ok(ok) => ok,
                Err(error) => {
                    self.cleanup_fresh_candidate(core, candidate);
                    return Err(error);
                }
            };
            if !ok {
                self.cleanup_fresh_candidate(core, candidate);
                return Ok(None);
            }
        }
        while core.b(candidate).size < size {
            let remaining = size - core.b(candidate).size;
            let new_candidate = core.b(candidate).next.expect("unmapped successor");
            let to_map = remaining.min(core.b(new_candidate).size);
            if !self.map_block(core, new_candidate, to_map)? {
                return Ok(None);
            }
            candidate = new_candidate;
        }
        core.erase_from_blocks(candidate);
        Ok(Some(candidate))
    }

    /// Unmap every wholly free mapping of `pool`'s segments and tear down segments that hold
    /// a single idle block. Retiring segments are retried first.
    fn release_pool(&mut self, core: &mut BlockCore, pool: usize) -> Result<()> {
        let retired = self.retry_retiring(core);
        let segment_ids: Vec<SegmentId> = core
            .blocks
            .values()
            .filter(|b| b.prev.is_none() && b.pool == pool)
            .map(|b| b.segment)
            .collect();
        for seg_id in segment_ids {
            let Some(seg) = self.segments.get_mut(&seg_id) else {
                continue;
            };
            seg.retry_releases(self.driver.as_mut())?;
            for (map_ptr, map_len) in seg.mappings() {
                self.unmap_free_mapping(core, seg_id, map_ptr, map_len)?;
            }
            // Tear down a segment that holds only one idle block covering it wholly.
            let sole = core
                .blocks
                .iter()
                .find(|(_, b)| b.segment == seg_id && b.prev.is_none())
                .filter(|(_, b)| b.next.is_none() && b.is_idle())
                .map(|(&id, _)| id);
            if let Some(block_id) = sole {
                core.erase_from_index(block_id);
                core.remove_block(block_id);
                let seg = self.segments.remove(&seg_id).expect("live segment");
                self.destroy_segment(core, seg)?;
            }
        }
        retired
    }

    fn out_of_memory(bytes: usize) -> Error {
        Error::OutOfMemory { bytes }
    }

    fn segment_base(&self, segment: SegmentId) -> Option<(u64, usize)> {
        self.segments.get(&segment).map(|s| (s.ptr, s.size))
    }
}

impl Segments {
    /// One teardown attempt with its accounting: unmapped bytes leave `reserved_bytes` as
    /// they go, a fallback allocation once `hipFree` succeeded.
    fn try_destroy(&mut self, core: &mut BlockCore, seg: &mut Segment) -> Result<()> {
        let (bytes_before, count_before) = seg.mapped();
        let result = seg.destroy(self.driver.as_mut());
        let (bytes_after, count_after) = seg.mapped();
        core.stats.reserved_bytes -= (bytes_before - bytes_after) as u64;
        core.stats.num_device_free += (count_before - count_after) as u64;
        if result.is_ok() && seg.is_fallback() {
            core.stats.reserved_bytes -= seg.size as u64;
            core.stats.num_device_free += 1;
        }
        result
    }

    /// Tear down a segment that left the live table; on failure keep it in `retiring`.
    fn destroy_segment(&mut self, core: &mut BlockCore, mut seg: Segment) -> Result<()> {
        let result = self.try_destroy(core, &mut seg);
        if result.is_err() {
            self.retiring.push(seg);
        }
        result
    }

    /// Retry every retiring segment once; the first error is returned after all were tried.
    fn retry_retiring(&mut self, core: &mut BlockCore) -> Result<()> {
        let mut first_error = None;
        for mut seg in std::mem::take(&mut self.retiring) {
            if let Err(error) = self.try_destroy(core, &mut seg) {
                self.retiring.push(seg);
                first_error.get_or_insert(error);
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    /// Unmap one wholly free mapping range, splitting surrounding free blocks as needed.
    fn unmap_free_mapping(
        &mut self,
        core: &mut BlockCore,
        seg_id: SegmentId,
        map_ptr: u64,
        map_len: usize,
    ) -> Result<()> {
        // Find the block containing map_ptr and verify its whole mapping is free and mapped.
        let start = core
            .blocks
            .iter()
            .find(|(_, b)| {
                b.segment == seg_id && b.ptr <= map_ptr && b.ptr + b.size as u64 > map_ptr
            })
            .map(|(&id, _)| id);
        let Some(start) = start else {
            return Ok(());
        };
        let map_end = map_ptr + map_len as u64;
        // Verify coverage of the whole mapping by free mapped blocks.
        let mut cursor = Some(start);
        let mut covered = map_ptr;
        while covered < map_end {
            let Some(id) = cursor else {
                return Ok(());
            };
            let b = core.b(id);
            if !b.is_idle() || !b.mapped {
                return Ok(());
            }
            if b.ptr <= covered && covered < b.ptr + b.size as u64 {
                covered = b.ptr + b.size as u64;
            } else {
                return Ok(());
            }
            cursor = b.next;
        }
        // Align boundaries to block boundaries. A quarantined block covers exactly its
        // mapping, so it is never split.
        let target = {
            let b = core.b(start);
            if b.ptr < map_ptr {
                core.split_free_block(start, (map_ptr - b.ptr) as usize)
            } else {
                start
            }
        };
        let target_end = core.b(target).ptr + core.b(target).size as u64;
        if target_end > map_end {
            core.split_free_block(target, (map_end - map_ptr) as usize);
        }
        assert_eq!(core.b(target).ptr, map_ptr);
        assert_eq!(core.b(target).size, map_len);
        // The stream is synchronised inside unmap_mapping before unmapping.
        let (unmapped, release_error) = {
            let seg = self.segments.get_mut(&seg_id).expect("live segment");
            seg.unmap_mapping(self.driver.as_mut(), map_ptr)?
        };
        if unmapped == 0 {
            return Ok(());
        }
        core.erase_from_blocks(target);
        {
            let b = core.bm(target);
            b.size = unmapped;
            b.mapped = false;
            b.quarantined = false;
        }
        let prev = core.b(target).prev;
        core.try_merge_blocks(target, prev);
        let next = core.b(target).next;
        core.try_merge_blocks(target, next);
        core.insert_unmapped(target);
        core.stats.reserved_bytes -= unmapped as u64;
        core.stats.num_device_free += 1;
        if let Some(error) = release_error {
            return Err(error);
        }
        Ok(())
    }

    fn new_segment_id(&mut self) -> SegmentId {
        let id = self.next_segment;
        self.next_segment += 1;
        id
    }

    fn find_expandable_block(
        &mut self,
        core: &mut BlockCore,
        stream: u64,
        pool: usize,
        size: usize,
    ) -> Result<Option<BlockId>> {
        let Some(granularity) = self.vmm_granularity else {
            let Some(seg) = Segment::new_fallback(self.driver.as_mut(), stream, size)? else {
                return Ok(None);
            };
            let seg_id = self.new_segment_id();
            let ptr = seg.ptr;
            self.segments.insert(seg_id, seg);
            let block = core.add_segment_block(stream, size, pool, ptr, seg_id, true);
            core.stats.reserved_bytes += size as u64;
            core.stats.num_device_alloc += 1;
            return Ok(Some(block));
        };
        if let Some(candidate) = core.find_unmapped_candidate(stream, pool, size) {
            return Ok(Some(candidate));
        }
        let seg = Segment::new_vmm(self.driver.as_mut(), stream, granularity)?;
        if seg.size < size {
            self.destroy_segment(core, seg)?;
            return Ok(None);
        }
        let seg_id = self.new_segment_id();
        let (ptr, seg_size) = (seg.ptr, seg.size);
        self.segments.insert(seg_id, seg);
        Ok(Some(core.add_segment_block(
            stream, seg_size, pool, ptr, seg_id, false,
        )))
    }

    /// Record a block whose VA mapping exists after a failed access/rollback as mapped
    /// but quarantined: kept out of every free index until cache release unmaps it.
    fn quarantine_mapped_block(
        &mut self,
        core: &mut BlockCore,
        to_map: BlockId,
        mapped_len: usize,
    ) {
        if core.b(to_map).mapped || core.b(to_map).quarantined {
            return;
        }
        core.erase_unmapped(to_map);
        if mapped_len < core.b(to_map).size {
            core.split_unmapped_tail(to_map, mapped_len);
        }
        let b = core.bm(to_map);
        b.mapped = true;
        b.quarantined = true;
        core.stats.reserved_bytes += mapped_len as u64;
        core.stats.num_device_alloc += 1;
    }

    fn map_block(&mut self, core: &mut BlockCore, to_map: BlockId, size: usize) -> Result<bool> {
        let (ptr, block_size, segment_id, mapped) = {
            let b = core.b(to_map);
            (b.ptr, b.size, b.segment, b.mapped)
        };
        assert!(!mapped && size <= block_size);
        let seg = self.segments.get_mut(&segment_id).expect("live segment");
        let mapped_len = match seg.map(self.driver.as_mut(), ptr, size) {
            Ok(n) => n,
            Err(error) => {
                if let Some(lingering) = seg.mapping_len_at(ptr) {
                    self.quarantine_mapped_block(core, to_map, lingering);
                }
                return Err(error);
            }
        };
        if mapped_len == 0 {
            return Ok(false);
        }
        assert!(mapped_len >= size && mapped_len <= block_size);
        core.commit_mapping(to_map, mapped_len);
        Ok(true)
    }

    /// Remove a fresh segment whose first mapping attempt failed, so it does not leak. A
    /// failed teardown keeps the segment in `retiring`.
    fn cleanup_fresh_candidate(&mut self, core: &mut BlockCore, candidate: BlockId) {
        let Some(block) = core.blocks.get(&candidate) else {
            return;
        };
        if block.is_split() {
            return;
        }
        let seg_id = block.segment;
        core.erase_from_index(candidate);
        core.remove_block(candidate);
        if let Some(seg) = self.segments.remove(&seg_id) {
            let _ = self.destroy_segment(core, seg);
        }
    }

    /// Return every segment to the driver, live blocks included (allocator teardown).
    ///
    /// Foreign streams recorded on blocks that are still allocated or whose retirement event
    /// could not be recorded are synchronised first; a segment with such a block whose
    /// stream cannot be synchronised is left mapped (leaked) rather than freed under running
    /// work. Each segment's own stream is synchronised by its teardown.
    fn teardown(&mut self, core: &mut BlockCore) {
        let mut foreign: Vec<(u64, SegmentId)> = core
            .blocks
            .values()
            .flat_map(|b| b.stream_uses.iter().map(|&stream| (stream, b.segment)))
            .collect();
        // Retirement events that were never synchronised guard foreign work too.
        for (&stream, queue) in &core.events {
            for &(_, block) in queue {
                if let Some(b) = core.blocks.get(&block) {
                    foreign.push((stream, b.segment));
                }
            }
        }
        let mut synced = HashMap::new();
        let mut unsafe_segments = std::collections::HashSet::new();
        for (stream, segment) in foreign {
            let ok = *synced
                .entry(stream)
                .or_insert_with(|| self.driver.stream_synchronize(stream).is_ok());
            if !ok {
                unsafe_segments.insert(segment);
            }
        }
        let ids: Vec<SegmentId> = self.segments.keys().copied().collect();
        for id in ids {
            if unsafe_segments.contains(&id) {
                continue;
            }
            let seg = self.segments.remove(&id).expect("live segment");
            let _ = self.destroy_segment(core, seg);
        }
        // One more attempt for whatever failed, then give up: there is no later.
        let _ = self.retry_retiring(core);
    }
}

/// The allocator state: the shared block policy and the HIP segments behind it.
struct State {
    core: BlockCore,
    backend: Segments,
}

impl State {
    fn new(driver: Box<dyn Driver>) -> Self {
        let vmm_granularity = driver.vmm_granularity();
        Self {
            // A block whose foreign-stream event could not be recorded is retried, so a
            // transient driver error does not strand it.
            core: BlockCore::new(true),
            backend: Segments {
                driver,
                vmm_granularity,
                segments: HashMap::new(),
                next_segment: 1,
                retiring: Vec::new(),
            },
        }
    }

    fn malloc(&mut self, orig_size: usize, stream: u64) -> Result<u64> {
        t4a_caching_core::malloc(&mut self.core, &mut self.backend, orig_size, stream)
    }

    fn release_cached_blocks(&mut self) -> Result<()> {
        t4a_caching_core::release_cached_blocks(&mut self.core, &mut self.backend)
    }

    fn free_locked(&mut self, block: BlockId) -> Result<()> {
        self.core.free_locked(self.backend.driver.as_mut(), block)
    }

    /// Allocator teardown: release the idle cache, then every remaining segment including
    /// those holding outstanding raw allocations (their pointers become invalid), then every
    /// event.
    fn teardown(&mut self) {
        let _ = self.release_cached_blocks();
        self.backend.teardown(&mut self.core);
        self.core.clear_blocks();
        self.core.destroy_events(self.backend.driver.as_mut());
    }

    fn snapshot(&self) -> CachingAllocatorStats {
        let c = self.core.stats;
        CachingAllocatorStats {
            allocated_bytes: c.allocated_bytes,
            reserved_bytes: c.reserved_bytes,
            active_bytes: c.active_bytes,
            segments: self.backend.segments.len() + self.backend.retiring.len(),
            num_alloc_retries: c.num_alloc_retries,
            num_ooms: c.num_ooms,
            num_sync_all_streams: c.num_sync_all_streams,
            num_device_alloc: c.num_device_alloc,
            num_device_free: c.num_device_free,
        }
    }
}

/// A coalescing HIP caching allocator for one device.
pub struct CachingAllocator {
    ordinal: usize,
    backing: AllocatorBacking,
    state: Mutex<State>,
}

impl std::fmt::Debug for CachingAllocator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachingAllocator")
            .field("ordinal", &self.ordinal)
            .field("backing", &self.backing)
            .field("stats", &self.stats())
            .finish()
    }
}

impl CachingAllocator {
    /// Open an allocator for `ordinal` with automatic VMM-or-fallback selection.
    ///
    /// # Errors
    ///
    /// Device discovery, HIP loading, or VMM granularity query failures.
    pub fn new(ordinal: usize) -> Result<Arc<Self>> {
        Self::open(ordinal, AllocatorMode::Auto)
    }

    /// Open an allocator for `ordinal` with an explicit backend mode.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when [`AllocatorMode::Vmm`] is requested without VMM,
    /// and HIP/device errors otherwise.
    pub fn open(ordinal: usize, mode: AllocatorMode) -> Result<Arc<Self>> {
        let hip = HipTable::load()?;
        let driver = HipDriver::open(hip, ordinal, mode)?;
        let backing = if driver.vmm_granularity().is_some() {
            AllocatorBacking::Vmm
        } else {
            AllocatorBacking::Fallback
        };
        Ok(Arc::new(Self {
            ordinal,
            backing,
            state: Mutex::new(State::new(Box::new(driver))),
        }))
    }

    #[cfg(test)]
    pub(crate) fn with_driver(driver: Box<dyn Driver>) -> Self {
        let backing = if driver.vmm_granularity().is_some() {
            AllocatorBacking::Vmm
        } else {
            AllocatorBacking::Fallback
        };
        Self {
            ordinal: 0,
            backing,
            state: Mutex::new(State::new(driver)),
        }
    }

    /// Device ordinal this allocator serves.
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// Effective backing (VMM or synchronous fallback).
    pub fn backing(&self) -> AllocatorBacking {
        self.backing
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Allocate `bytes` for use on `stream` (raw `hipStream_t` as `u64`).
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] after releasing the cache and one retry failed, or a
    /// driver error.
    pub fn malloc(&self, bytes: usize, stream: u64) -> Result<u64> {
        self.lock().malloc(bytes, stream)
    }

    /// Return the block at `ptr` to the cache.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for an unknown pointer, or an event recording error.
    pub fn free_ptr(&self, ptr: u64) -> Result<()> {
        let mut state = self.lock();
        let Some(block) = state.core.allocated_blocks.remove(&ptr) else {
            return Err(Error::invalid("invalid device pointer"));
        };
        state.free_locked(block)
    }

    /// Record that work on `stream` uses the live block at `ptr`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for a pointer that is not live in this allocator.
    pub fn record_stream(&self, ptr: u64, stream: u64) -> Result<()> {
        let mut state = self.lock();
        let Some(&block) = state.core.allocated_blocks.get(&ptr) else {
            return Err(Error::invalid("invalid device pointer"));
        };
        state.core.record_stream(block, stream);
        Ok(())
    }

    /// Release every wholly idle mapped range or backing allocation.
    ///
    /// # Errors
    ///
    /// Driver errors while synchronising events, unmapping, or freeing.
    pub fn empty_cache(&self) -> Result<()> {
        self.lock().release_cached_blocks()
    }

    /// Release cached idle ranges/backing when current reserved memory exceeds `keep_bytes`.
    ///
    /// When reserved bytes are already at or below `keep_bytes` the cache is kept intact;
    /// otherwise idle ranges are released whole (live blocks stay mapped).
    ///
    /// # Errors
    ///
    /// Driver errors while synchronising events, unmapping, or freeing.
    pub fn trim_to(&self, keep_bytes: usize) -> Result<()> {
        let mut state = self.lock();
        if state.core.stats.reserved_bytes <= keep_bytes as u64 {
            return Ok(());
        }
        state.release_cached_blocks()
    }

    /// Counters of this allocator.
    pub fn stats(&self) -> CachingAllocatorStats {
        self.lock().snapshot()
    }

    pub(crate) fn close(&self) {
        let _ = self.empty_cache();
    }
}

/// Dropping the allocator releases the idle cache, then returns every remaining segment to
/// the driver, including segments holding outstanding raw allocations from
/// [`CachingAllocator::malloc`] that were never passed to [`CachingAllocator::free_ptr`].
/// The streams those blocks were allocated on or recorded for are synchronised first, so no
/// queued work still uses them; the pointers are invalid afterwards. A segment whose foreign
/// stream cannot be synchronised is leaked instead of freed, and a teardown step the driver
/// refuses is retried once before the allocator gives up on it. Every event is destroyed.
impl Drop for CachingAllocator {
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(|p| p.into_inner());
        state.teardown();
    }
}

#[cfg(test)]
mod tests;
