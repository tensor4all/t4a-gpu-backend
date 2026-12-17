//! Explicit memory pools, allocation domains, device buffers and statistics.
//!
//! Each [`Domain`] owns one non-default non-blocking stream, one explicitly
//! created `CUmemPool` and one allocation-domain identity. Buffers are
//! allocated from that pool with `cuMemAllocFromPoolAsync` and freed with
//! `cuMemFreeAsync` on the same stream, which is already ordered after every
//! admitted use. No host-side lease or completion event is needed for them.
//!
//! A domain created with a [`DeviceAllocator`] creates no pool: its buffers come from the
//! allocator and go back to it, in the same stream order.

use std::collections::{HashMap, VecDeque};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use cudarc::driver::result as drv;
use cudarc::driver::sys;

use crate::allocator::DeviceAllocator;
use crate::context::{ContextHolder, CtxScope};
use crate::error::{Error, Result};
use crate::foreign::{self, ForeignAllocation, ForeignBorrowRecord, ForeignOwner};
use crate::retirement::{Limits, Retirement, RetirementStats};

static NEXT_DOMAIN_ID: AtomicU64 = AtomicU64::new(1);

/// Runtime configuration.
///
/// The defaults are reviewable starting points, not measured optima. Every
/// limit has a configure/trim/clear/stats path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// Maximum idle pinned staging bytes retained per runtime.
    pub max_idle_pinned_bytes: usize,
    /// Maximum size of one pinned staging chunk.
    pub max_chunk_bytes: usize,
    /// Budget for host/module resources that are held by unfinished work.
    pub pending_host_budget: usize,
    /// Maximum outstanding retirement records and witnesses.
    pub max_pending_records: usize,
    /// Maximum entries in the runtime's artifact cache.
    pub artifact_cache_entries: usize,
    /// Directory that persists compiled kernel images across processes, or `None` for an
    /// in-memory cache only.
    ///
    /// The directory is content-addressed (see [`crate::ArtifactCache::with_dir`]) and bounded
    /// to [`crate::DEFAULT_ARTIFACT_DIR_BYTES`], least recently used images first; change the
    /// bound with [`crate::Runtime::set_artifact_dir_max_bytes`].
    pub artifact_cache_dir: Option<std::path::PathBuf>,
    /// Maximum estimated payload bytes in the artifact cache.
    pub artifact_cache_bytes: usize,
    /// Maximum entries in the runtime's module cache.
    pub module_cache_entries: usize,
    /// Maximum estimated payload bytes in the module cache.
    pub module_cache_bytes: usize,
    /// Pool memory retained above this size is released at the next
    /// synchronisation. This is a hint, not a hard cap.
    pub pool_release_threshold: usize,
    /// Test-only: force the staged cross-device route even when both runtimes
    /// share one ordinal, so the chunked staging protocol can be exercised on a
    /// single-GPU host. Never enable this in production.
    #[doc(hidden)]
    pub force_staged_route: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            max_idle_pinned_bytes: 64 << 20,
            max_chunk_bytes: 8 << 20,
            pending_host_budget: 256 << 20,
            max_pending_records: 1024,
            artifact_cache_entries: 64,
            artifact_cache_dir: None,
            artifact_cache_bytes: 256 << 20,
            module_cache_entries: 64,
            module_cache_bytes: 256 << 20,
            pool_release_threshold: 256 << 20,
            force_staged_route: false,
        }
    }
}

impl Config {
    /// Validate the configuration without touching CUDA.
    pub fn validate(&self) -> Result<()> {
        if self.max_chunk_bytes == 0 {
            return Err(Error::invalid("max_chunk_bytes must be non-zero"));
        }
        if self.max_idle_pinned_bytes < self.max_chunk_bytes {
            return Err(Error::invalid(
                "max_idle_pinned_bytes must be at least max_chunk_bytes",
            ));
        }
        if self.pending_host_budget < self.max_chunk_bytes {
            return Err(Error::invalid(
                "pending_host_budget must be at least max_chunk_bytes",
            ));
        }
        if self.max_pending_records == 0 {
            return Err(Error::invalid("max_pending_records must be non-zero"));
        }
        Ok(())
    }

    pub(crate) fn limits(&self) -> Limits {
        Limits {
            pending_bytes: self.pending_host_budget,
            pending_records: self.max_pending_records,
            idle_pinned_bytes: self.max_idle_pinned_bytes,
            max_chunk_bytes: self.max_chunk_bytes,
        }
    }
}

/// A snapshot of runtime-owned resources.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    /// Device ordinal.
    pub ordinal: usize,
    /// Allocation-domain identity; distinct for every opened runtime.
    pub domain_id: u64,
    /// Identity of this runtime's explicit memory pool, or `0` for a runtime opened with
    /// [`crate::Runtime::open_with_allocator`].
    pub pool_id: u64,
    /// Live device allocations.
    pub live_allocations: usize,
    /// Live device bytes.
    pub live_bytes: usize,
    /// Live imported foreign allocations (excluded from owned accounting).
    pub foreign_live: usize,
    /// Live imported foreign span bytes (excluded from owned accounting).
    pub foreign_live_bytes: usize,
    /// Device memory currently used by the runtime pool.
    pub pool_used_bytes: u64,
    /// Device memory currently reserved by the runtime pool from the driver.
    pub pool_reserved_bytes: u64,
    /// Bytes held for unfinished work (staging, keepalives, witness records).
    pub pending_bytes: usize,
    /// Outstanding retirement records.
    pub pending_records: usize,
    /// Idle pinned staging bytes.
    pub idle_pinned_bytes: usize,
    /// Number of pending retirement detail records.
    pub retirement: RetirementStats,
    /// Artifact-cache entries.
    pub artifact_entries: usize,
    /// Estimated artifact-cache payload bytes.
    pub artifact_bytes: usize,
    /// Module-cache entries.
    pub module_entries: usize,
    /// Estimated module-cache payload bytes.
    pub module_bytes: usize,
}

struct DomainState {
    live_allocations: usize,
    live_bytes: usize,
    foreign_live: usize,
    foreign_live_bytes: usize,
    /// Quarantined owned allocations and their byte length (0 until the last handle drops).
    quarantined_pool: Vec<(sys::CUdeviceptr, usize)>,
    /// Quarantined foreign allocations whose completion could not be proved.
    quarantined_foreign: Vec<Arc<AllocInner>>,
    /// Foreign allocations waiting for their stream completion event.
    foreign_retirements: VecDeque<ForeignRetirement>,
    /// Reserved slots for live imports plus pending foreign retirements.
    foreign_pending: usize,
    /// Allocation-wide borrow records keyed by `(device, base)`.
    foreign_allocations: HashMap<(usize, u64), Weak<ForeignBorrowRecord>>,
    broken: Option<String>,
}

struct ForeignRetirement {
    event: Option<sys::CUevent>,
    inner: Arc<AllocInner>,
}

#[cfg(test)]
#[derive(Default)]
pub(crate) struct StubForeign {
    pub(crate) next_event: u64,
    pub(crate) completed: std::collections::HashSet<u64>,
    pub(crate) fail_record: Option<String>,
    pub(crate) fail_query: Option<String>,
}

/// One execution domain: stream, pool and allocation identity.
///
/// `Domain` is shared by buffers and modules that may outlive the `Runtime` and
/// be dropped on another thread. Every CUDA call activates the owning context
/// first, so the handles are not thread-affine.
pub(crate) struct Domain {
    id: u64,
    holder: Arc<ContextHolder>,
    stream: sys::CUstream,
    /// The explicit pool; null when `allocator` is set.
    pool: sys::CUmemoryPool,
    /// The device-allocator hook that replaces the pool.
    allocator: Option<Arc<dyn DeviceAllocator>>,
    retirement: Option<Retirement>,
    max_pending_records: usize,
    foreign_drain: Mutex<()>,
    state: Mutex<DomainState>,
    #[cfg(test)]
    stub: bool,
    #[cfg(test)]
    stub_foreign: Option<Arc<Mutex<StubForeign>>>,
}

// SAFETY: handles are context-scoped, never thread-affine, and every CUDA call
// activates the owning context on the calling thread. Mutable state is behind a
// `Mutex`.
unsafe impl Send for Domain {}
unsafe impl Sync for Domain {}

impl Domain {
    pub(crate) fn create(
        holder: Arc<ContextHolder>,
        config: &Config,
        allocator: Option<Arc<dyn DeviceAllocator>>,
    ) -> Result<Arc<Self>> {
        let scope = holder.activate()?;
        let stream = drv::stream::create(drv::stream::StreamKind::NonBlocking)
            .map_err(Error::driver("cuStreamCreate"))?;
        if allocator.is_some() {
            drop(scope);
            return Ok(Self::assemble(
                holder,
                config,
                stream,
                ptr::null_mut(),
                allocator,
            ));
        }
        let pool = match unsafe { create_pool(holder.ordinal()) } {
            Ok(pool) => pool,
            Err(error) => {
                // SAFETY: the stream is owned here and nothing was enqueued.
                unsafe {
                    let _ = drv::stream::destroy(stream);
                }
                return Err(error);
            }
        };
        let mut threshold = config.pool_release_threshold as u64;
        // SAFETY: `pool` was just created and the attribute expects a u64.
        if let Err(error) = unsafe {
            drv::mem_pool::set_attribute(
                pool,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                (&mut threshold) as *mut u64 as *mut _,
            )
        } {
            // SAFETY: tearing down a pool that has no allocations.
            unsafe {
                let _ = drv::mem_pool::destroy(pool);
                let _ = drv::stream::destroy(stream);
            }
            return Err(Error::from_driver("cuMemPoolSetAttribute", error));
        }
        drop(scope);
        Ok(Self::assemble(holder, config, stream, pool, None))
    }

    fn assemble(
        holder: Arc<ContextHolder>,
        config: &Config,
        stream: sys::CUstream,
        pool: sys::CUmemoryPool,
        allocator: Option<Arc<dyn DeviceAllocator>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            id: NEXT_DOMAIN_ID.fetch_add(1, Ordering::Relaxed),
            retirement: Some(Retirement::new(config.limits())),
            max_pending_records: config.max_pending_records,
            foreign_drain: Mutex::new(()),
            holder,
            stream,
            pool,
            allocator,
            state: Mutex::new(DomainState {
                live_allocations: 0,
                live_bytes: 0,
                foreign_live: 0,
                foreign_live_bytes: 0,
                quarantined_pool: Vec::new(),
                quarantined_foreign: Vec::new(),
                foreign_retirements: VecDeque::new(),
                foreign_pending: 0,
                foreign_allocations: HashMap::new(),
                broken: None,
            }),
            #[cfg(test)]
            stub: false,
            #[cfg(test)]
            stub_foreign: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn stub_for_test(allocator: Arc<dyn DeviceAllocator>) -> Arc<Self> {
        Arc::new(Self {
            id: NEXT_DOMAIN_ID.fetch_add(1, Ordering::Relaxed),
            retirement: Some(Retirement::new(Config::default().limits())),
            max_pending_records: Config::default().max_pending_records,
            foreign_drain: Mutex::new(()),
            holder: ContextHolder::stub_for_test(),
            stream: ptr::null_mut(),
            pool: ptr::null_mut(),
            allocator: Some(allocator),
            state: Mutex::new(DomainState {
                live_allocations: 0,
                live_bytes: 0,
                foreign_live: 0,
                foreign_live_bytes: 0,
                quarantined_pool: Vec::new(),
                quarantined_foreign: Vec::new(),
                foreign_retirements: VecDeque::new(),
                foreign_pending: 0,
                foreign_allocations: HashMap::new(),
                broken: None,
            }),
            stub: true,
            stub_foreign: Some(Arc::new(Mutex::new(StubForeign::default()))),
        })
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn ordinal(&self) -> usize {
        self.holder.ordinal()
    }

    pub(crate) fn holder(&self) -> &Arc<ContextHolder> {
        &self.holder
    }

    pub(crate) fn stream(&self) -> sys::CUstream {
        self.stream
    }

    /// Parameter bytes one launch on this device may pass.
    pub(crate) fn max_kernel_parameter_bytes(&self) -> usize {
        self.holder.max_kernel_parameter_bytes()
    }

    pub(crate) fn retirement(&self) -> &Retirement {
        self.retirement
            .as_ref()
            .expect("retirement state is only taken during final teardown")
    }

    pub(crate) fn scope(&self) -> Result<CtxScope> {
        self.holder.activate()
    }

    pub(crate) fn broken(&self) -> Option<String> {
        let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.broken.clone().or_else(|| self.retirement().broken())
    }

    pub(crate) fn mark_broken(&self, detail: impl Into<String>) {
        let detail = detail.into();
        self.retirement().mark_broken(detail.clone());
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .broken
            .get_or_insert(detail);
    }

    /// Keep an allocation alive even though its reader is unconfirmed.
    pub(crate) fn quarantine(&self, alloc: &Alloc) {
        let inner = alloc.inner_arc();
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        match alloc.origin() {
            AllocOrigin::Owned => {
                let ptr = inner.ptr();
                if !state.quarantined_pool.iter().any(|&(p, _)| p == ptr) {
                    state.quarantined_pool.push((ptr, 0));
                }
            }
            AllocOrigin::Foreign(_) => {
                if !state
                    .quarantined_foreign
                    .iter()
                    .any(|existing| Arc::ptr_eq(existing, &inner))
                {
                    state.quarantined_foreign.push(inner);
                }
            }
        }
    }

    pub(crate) fn foreign_capacity_available(&self) -> bool {
        let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.foreign_pending < self.max_pending_records
    }

    pub(crate) fn foreign_capacity_limit(&self) -> usize {
        self.max_pending_records
    }

    pub(crate) fn accept_foreign(
        self: &Arc<Self>,
        ptr: u64,
        bytes: usize,
        align: usize,
        owner: Box<dyn ForeignOwner>,
        base: u64,
        range_bytes: usize,
    ) -> (Buffer, Arc<ForeignAllocation>) {
        let ordinal = self.ordinal();
        let record = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let record = if bytes == 0 {
                foreign::new_borrow_record(ordinal, 0, 0)
            } else {
                let key = (ordinal, base);
                let existing = state.foreign_allocations.get(&key).and_then(Weak::upgrade);
                match existing {
                    Some(record) if record.outstanding() > 0 => record,
                    _ => {
                        let record = foreign::new_borrow_record(ordinal, base, range_bytes);
                        state
                            .foreign_allocations
                            .insert(key, Arc::downgrade(&record));
                        record
                    }
                }
            };
            record.acquire();
            state.foreign_pending += 1;
            state.foreign_live += 1;
            state.foreign_live_bytes += bytes;
            record
        };
        foreign::make_foreign_buffer(
            Arc::clone(self),
            ptr,
            bytes,
            align,
            owner,
            foreign::ValidatedForeign { base, range_bytes },
            record,
        )
    }

    fn quarantined_foreign_inner(&self, inner: Arc<AllocInner>) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if !state
            .quarantined_foreign
            .iter()
            .any(|existing| Arc::ptr_eq(existing, &inner))
        {
            state.quarantined_foreign.push(inner);
        }
    }

    /// Record a foreign import's retirement and enqueue it for stream-ordered release.
    pub(crate) fn retire_foreign(&self, inner: Arc<AllocInner>) {
        let bytes = inner.bytes();
        {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            state.foreign_live = state.foreign_live.saturating_sub(1);
            state.foreign_live_bytes = state.foreign_live_bytes.saturating_sub(bytes);
        }
        if self
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .quarantined_foreign
            .iter()
            .any(|existing| Arc::ptr_eq(existing, &inner))
        {
            return;
        }
        if let Some(detail) = self.broken() {
            self.mark_broken(detail);
            self.quarantined_foreign_inner(inner);
            return;
        }
        let event = if bytes == 0 {
            None
        } else {
            match self.record_foreign_event() {
                Ok(event) => Some(event),
                Err(error) => {
                    self.mark_broken(error.to_string());
                    self.quarantined_foreign_inner(inner);
                    return;
                }
            }
        };
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if state
            .quarantined_foreign
            .iter()
            .any(|existing| Arc::ptr_eq(existing, &inner))
        {
            drop(state);
            self.destroy_foreign_event(event);
            return;
        }
        state
            .foreign_retirements
            .push_back(ForeignRetirement { event, inner });
    }

    fn record_foreign_event(&self) -> Result<sys::CUevent> {
        #[cfg(test)]
        if self.stub {
            let mut stub = self
                .stub_foreign
                .as_ref()
                .expect("stub domain has foreign state")
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if let Some(detail) = stub.fail_record.take() {
                return Err(Error::Async { detail });
            }
            let token = stub.next_event.max(1);
            stub.next_event = token + 1;
            return Ok(token as usize as sys::CUevent);
        }
        let _scope = self.scope()?;
        self.retirement().record_completion(self.stream)
    }

    fn query_foreign_event(&self, event: sys::CUevent) -> std::result::Result<bool, String> {
        #[cfg(test)]
        if self.stub {
            let mut stub = self
                .stub_foreign
                .as_ref()
                .expect("stub domain has foreign state")
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if let Some(detail) = stub.fail_query.take() {
                return Err(detail);
            }
            let token = event as usize as u64;
            return Ok(stub.completed.contains(&token));
        }
        let _scope = self.scope().map_err(|error| error.to_string())?;
        // SAFETY: the event was created for this domain's context and is owned
        // by the front retirement entry.
        match unsafe { drv::event::query(event) } {
            Ok(()) => Ok(true),
            Err(error) if error.0 == sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            Err(error) => Err(format!("foreign retirement event: {error}")),
        }
    }

    fn destroy_foreign_event(&self, event: Option<sys::CUevent>) {
        let Some(event) = event else {
            return;
        };
        #[cfg(test)]
        if self.stub {
            let mut stub = self
                .stub_foreign
                .as_ref()
                .expect("stub domain has foreign state")
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            stub.completed.remove(&(event as usize as u64));
            return;
        }
        if let Ok(_scope) = self.scope() {
            // SAFETY: the event belongs to this domain and its wait has completed.
            unsafe {
                let _ = drv::event::destroy(event);
            }
        }
    }

    fn finish_foreign_inner(&self, inner: Arc<AllocInner>) {
        let mut panic = None;
        if let Some(allocation) = inner.foreign_allocation() {
            panic = allocation.finish();
            let record = allocation.borrow_record();
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            state.foreign_pending = state.foreign_pending.saturating_sub(1);
            if allocation.outstanding() == 0 && inner.bytes() > 0 {
                let key = (self.ordinal(), record.base());
                let matches = state
                    .foreign_allocations
                    .get(&key)
                    .and_then(Weak::upgrade)
                    .map(|entry| Arc::ptr_eq(&entry, record))
                    .unwrap_or(false);
                if matches {
                    state.foreign_allocations.remove(&key);
                }
            }
        }
        drop(inner);
        if let Some(payload) = panic {
            std::panic::resume_unwind(payload);
        }
    }

    fn quarantine_pending_foreign(&self) {
        let entries = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            std::mem::take(&mut state.foreign_retirements)
        };
        for entry in entries {
            self.destroy_foreign_event(entry.event);
            self.quarantined_foreign_inner(entry.inner);
        }
    }

    /// Drain completed foreign retirements, releasing owners outside domain locks.
    pub(crate) fn drain_foreign(&self) -> Result<()> {
        let has_work = {
            let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            !state.foreign_retirements.is_empty()
        };
        if !has_work {
            return Ok(());
        }
        let _scope = self.scope()?;
        let (finished, error) = {
            let _drain = self.foreign_drain.lock().unwrap_or_else(|p| p.into_inner());
            let mut finished = Vec::new();
            let mut error = None;
            loop {
                if let Some(detail) = self.broken() {
                    self.quarantine_pending_foreign();
                    error = Some(Error::Broken { detail });
                    break;
                }
                let front_event = {
                    let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                    state.foreign_retirements.front().map(|entry| entry.event)
                };
                let event = match front_event {
                    Some(Some(event)) => event,
                    Some(None) => {
                        let entry = {
                            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                            state.foreign_retirements.pop_front()
                        };
                        if let Some(entry) = entry {
                            finished.push(entry.inner);
                        }
                        continue;
                    }
                    None => break,
                };
                let ready = match self.query_foreign_event(event) {
                    Ok(ready) => ready,
                    Err(detail) => {
                        let entry = {
                            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                            state.foreign_retirements.pop_front()
                        };
                        if let Some(entry) = entry {
                            self.destroy_foreign_event(entry.event);
                            self.quarantined_foreign_inner(entry.inner);
                        }
                        self.mark_broken(detail.clone());
                        error = Some(Error::Async { detail });
                        break;
                    }
                };
                if !ready {
                    break;
                }
                let entry = {
                    let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                    let matches = state.foreign_retirements.front().map(|entry| entry.event)
                        == Some(Some(event));
                    if matches {
                        state.foreign_retirements.pop_front()
                    } else {
                        None
                    }
                };
                let Some(entry) = entry else {
                    continue;
                };
                self.destroy_foreign_event(entry.event);
                finished.push(entry.inner);
            }
            (finished, error)
        };
        let mut panic = None;
        for inner in finished {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.finish_foreign_inner(inner);
            }));
            if let Err(payload) = result {
                if panic.is_none() {
                    panic = Some(payload);
                }
            }
        }
        if let Some(payload) = panic {
            std::panic::resume_unwind(payload);
        }
        match error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    #[cfg(test)]
    pub(crate) fn stub_foreign_state(&self) -> Arc<Mutex<StubForeign>> {
        Arc::clone(
            self.stub_foreign
                .as_ref()
                .expect("stub domain has foreign state"),
        )
    }

    /// Allocate `bytes` from the runtime pool in stream order.
    #[track_caller]
    pub(crate) fn allocate(&self, bytes: usize, alignment: usize) -> Result<sys::CUdeviceptr> {
        if bytes == 0 {
            return Ok(0);
        }
        if let Some(detail) = self.broken() {
            return Err(Error::Broken { detail });
        }
        let _scope = self.scope()?;
        let ptr = match &self.allocator {
            Some(allocator) => allocate_from_hook(
                allocator.as_ref(),
                bytes,
                alignment,
                self.stream as usize as u64,
            )?,
            // SAFETY: pool and stream belong to this domain and are alive.
            None => {
                let ptr = unsafe { drv::mem_pool::alloc_async(self.pool, bytes, self.stream) }
                    .map_err(|e| Error::from_alloc(bytes, "cuMemAllocFromPoolAsync", e))?;
                check_allocated_ptr(ptr, alignment, || {
                    // SAFETY: the allocation was just created on this stream.
                    unsafe {
                        let _ = drv::free_async(ptr, self.stream);
                    }
                })?
            }
        };
        self.retirement().note_allocation();
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.live_allocations += 1;
        state.live_bytes += bytes;
        Ok(ptr)
    }

    /// Enqueue the stream-ordered free for a buffer that is being dropped.
    #[track_caller]
    pub(crate) fn release(&self, ptr: sys::CUdeviceptr, bytes: usize) {
        if ptr == 0 {
            return;
        }
        {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(entry) = state.quarantined_pool.iter_mut().find(|(p, _)| *p == ptr) {
                // An earlier failure could not prove that a foreign read ended.
                entry.1 = bytes;
                return;
            }
            state.live_allocations = state.live_allocations.saturating_sub(1);
            state.live_bytes = state.live_bytes.saturating_sub(bytes);
        }
        if self.broken().is_some() {
            self.quarantine_bytes(ptr, bytes);
            return;
        }
        if let Some(allocator) = &self.allocator {
            match self.scope() {
                // The free is ordered after every admitted use on this stream.
                Ok(_scope) => allocator.free(ptr, bytes, self.stream as usize as u64),
                Err(error) => {
                    self.quarantine_bytes(ptr, bytes);
                    self.mark_broken(error.to_string());
                }
            }
            return;
        }
        let queued = self.scope().and_then(|_scope| {
            // SAFETY: this domain owns the allocation and the stream; the free is
            // ordered after every admitted use on this stream.
            unsafe { drv::free_async(ptr, self.stream) }
                .map_err(|e| Error::from_driver("cuMemFreeAsync", e))
        });
        if let Err(error) = queued {
            self.quarantine_bytes(ptr, bytes);
            self.mark_broken(error.to_string());
        }
    }

    fn quarantine_bytes(&self, ptr: sys::CUdeviceptr, bytes: usize) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        match state.quarantined_pool.iter_mut().find(|(p, _)| *p == ptr) {
            Some(entry) => entry.1 = bytes,
            None => state.quarantined_pool.push((ptr, bytes)),
        }
    }

    /// Retire completed work and report observed asynchronous failures.
    pub(crate) fn observe(&self) -> Result<()> {
        let result = {
            let _scope = self.scope()?;
            self.retirement().observe(self.stream)
        };
        let foreign = self.drain_foreign();
        result.and(foreign)
    }

    /// Observation that only reports readiness once upstream witnesses resolve.
    pub(crate) fn observe_gated(&self) -> Result<bool> {
        let result = {
            let _scope = self.scope()?;
            self.retirement().observe_gated(self.stream)
        };
        let foreign = self.drain_foreign();
        match (result, foreign) {
            (Err(error), _) => Err(error),
            (Ok(_), Err(error)) => Err(error),
            (Ok(ready), Ok(())) => Ok(ready),
        }
    }

    pub(crate) fn synchronize(&self) -> Result<()> {
        let _scope = self.scope()?;
        self.retirement().note_host_wait();
        while !self.retirement().observe_gated(self.stream)? {
            std::thread::yield_now();
        }
        // SAFETY: the stream belongs to this domain.
        let synced = unsafe { drv::stream::synchronize(self.stream) }
            .map_err(Error::driver("cuStreamSynchronize"));
        if synced.is_ok() {
            self.drain_foreign()?;
        }
        synced
    }

    pub(crate) fn trim_pool(&self, keep_bytes: usize) -> Result<()> {
        if self.allocator.is_some() {
            // The allocator owns its cache; there is no pool to trim.
            return Ok(());
        }
        let _scope = self.scope()?;
        // SAFETY: the pool belongs to this domain.
        unsafe { drv::mem_pool::trim_to(self.pool, keep_bytes) }
            .map_err(Error::driver("cuMemPoolTrimTo"))
    }

    pub(crate) fn stats(&self) -> Stats {
        let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let (used, reserved) = self.pool_attribute();
        Stats {
            ordinal: self.ordinal(),
            domain_id: self.id,
            pool_id: self.pool as usize as u64,
            live_allocations: state.live_allocations,
            live_bytes: state.live_bytes,
            foreign_live: state.foreign_live,
            foreign_live_bytes: state.foreign_live_bytes,
            pool_used_bytes: used,
            pool_reserved_bytes: reserved,
            pending_bytes: self.retirement().pending_bytes_hint(),
            pending_records: self.retirement().stats().pending_records,
            idle_pinned_bytes: self.retirement().stats().idle_pinned_bytes,
            retirement: self.retirement().stats(),
            artifact_entries: 0,
            artifact_bytes: 0,
            module_entries: 0,
            module_bytes: 0,
        }
    }

    fn pool_attribute(&self) -> (u64, u64) {
        if let Some(allocator) = &self.allocator {
            return allocator.usage();
        }
        let mut used = 0u64;
        let mut reserved = 0u64;
        let _scope = self.scope();
        if _scope.is_ok() {
            // SAFETY: the pool is alive and each attribute expects a cuuint64_t.
            unsafe {
                let _ = drv::mem_pool::get_attribute(
                    self.pool,
                    sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                    (&mut used) as *mut u64 as *mut _,
                );
                let _ = drv::mem_pool::get_attribute(
                    self.pool,
                    sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
                    (&mut reserved) as *mut u64 as *mut _,
                );
            }
        }
        (used, reserved)
    }
}

impl Drop for Domain {
    fn drop(&mut self) {
        #[cfg(test)]
        if self.stub {
            let broken = {
                let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                state.broken.is_some() || self.retirement().broken().is_some()
            };
            if broken {
                // Completion is not proven: quarantine every pending owner and
                // leak the records rather than calling any release callback.
                self.quarantine_pending_foreign();
                let leaked: Vec<Arc<AllocInner>> = {
                    let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                    let mut leaked = std::mem::take(&mut state.quarantined_foreign);
                    leaked.extend(
                        std::mem::take(&mut state.foreign_retirements)
                            .into_iter()
                            .map(|entry| entry.inner),
                    );
                    leaked
                };
                for inner in leaked {
                    std::mem::forget(inner);
                }
                return;
            }
            let events: Vec<u64> = {
                let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                state
                    .foreign_retirements
                    .iter()
                    .filter_map(|entry| entry.event.map(|event| event as usize as u64))
                    .collect()
            };
            if let Some(stub) = &self.stub_foreign {
                let mut stub = stub.lock().unwrap_or_else(|p| p.into_inner());
                stub.completed.extend(events);
            }
            // A panicking release must not escape Drop: keep the batch
            // accounting complete, then leak whatever is left unproven.
            let drained = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.drain_foreign().is_ok()
            }))
            .unwrap_or(false);
            if !drained {
                self.quarantine_pending_foreign();
                let leaked: Vec<Arc<AllocInner>> = {
                    let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                    let mut leaked = std::mem::take(&mut state.quarantined_foreign);
                    leaked.extend(
                        std::mem::take(&mut state.foreign_retirements)
                            .into_iter()
                            .map(|entry| entry.inner),
                    );
                    leaked
                };
                for inner in leaked {
                    std::mem::forget(inner);
                }
                return;
            }
            let quarantined = {
                let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                std::mem::take(&mut state.quarantined_foreign)
            };
            for inner in quarantined {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.finish_foreign_inner(inner);
                }));
            }
            return;
        }
        // SAFETY: this is the last reference to the domain. All buffers, modules
        // and witnesses are already gone, so a single stream synchronisation
        // completes every queued free.
        let drained = match self.scope() {
            Ok(_scope) => {
                // Prove completion before draining any foreign retirement. A
                // broken domain or a failed stream synchronisation cannot prove
                // completion, so quarantine pending records without releasing.
                if self.broken().is_some() {
                    self.quarantine_pending_foreign();
                    false
                } else {
                    let sync_ok = unsafe { drv::stream::synchronize(self.stream) }
                        .map_err(Error::driver("cuStreamSynchronize"))
                        .is_ok();
                    if !sync_ok || self.broken().is_some() {
                        self.quarantine_pending_foreign();
                        false
                    } else {
                        let foreign_ok =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                self.drain_foreign().is_ok()
                            }))
                            .unwrap_or(false);
                        let drained_retirement = self.retirement().observe(self.stream).is_ok()
                            && self.retirement().is_drained();
                        let (broken, foreign_remaining) = {
                            let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                            (
                                state.broken.is_some() || self.retirement().broken().is_some(),
                                !state.foreign_retirements.is_empty(),
                            )
                        };
                        if sync_ok
                            && !broken
                            && drained_retirement
                            && foreign_ok
                            && !foreign_remaining
                        {
                            let (quarantined_pool, quarantined_foreign) = {
                                let mut state =
                                    self.state.lock().unwrap_or_else(|p| p.into_inner());
                                (
                                    std::mem::take(&mut state.quarantined_pool),
                                    std::mem::take(&mut state.quarantined_foreign),
                                )
                            };
                            for (ptr, bytes) in quarantined_pool {
                                match &self.allocator {
                                    // The stream completed, so nothing can still read it.
                                    Some(allocator) => {
                                        allocator.free(ptr, bytes, self.stream as usize as u64)
                                    }
                                    // SAFETY: the stream completed, so nothing can still read it.
                                    None => unsafe {
                                        let _ = drv::free_sync(ptr);
                                    },
                                }
                            }
                            if let Some(allocator) = &self.allocator {
                                allocator.close();
                            }
                            // Completion is proven and the domain is clean; a
                            // quarantined foreign owner may now be released, but
                            // a panicking release callback must never escape Drop.
                            for inner in quarantined_foreign {
                                let _ =
                                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                        self.finish_foreign_inner(inner);
                                    }));
                            }
                            true
                        } else {
                            false
                        }
                    }
                }
            }
            Err(_) => {
                self.quarantine_pending_foreign();
                false
            }
        };
        let _scope = self.scope();
        if !drained {
            // Completion could not be proved. Retain (leak) the whole resource
            // bundle rather than releasing pinned staging, modules, foreign
            // owners or the context underneath work that may still be running.
            let leaked: Vec<Arc<AllocInner>> = {
                let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                let mut leaked = std::mem::take(&mut state.quarantined_foreign);
                leaked.extend(
                    std::mem::take(&mut state.foreign_retirements)
                        .into_iter()
                        .map(|entry| entry.inner),
                );
                leaked
            };
            for inner in leaked {
                std::mem::forget(inner);
            }
            std::mem::forget(Arc::clone(&self.holder));
            if let Some(retirement) = self.retirement.take() {
                std::mem::forget(retirement);
            }
            return;
        }
        // SAFETY: every allocation was freed (or deliberately quarantined), so
        // the pool and stream can be destroyed exactly once.
        unsafe {
            if !self.pool.is_null() {
                let _ = drv::mem_pool::destroy(self.pool);
            }
            let _ = drv::stream::destroy(self.stream);
        }
    }
}

unsafe fn create_pool(ordinal: usize) -> Result<sys::CUmemoryPool> {
    let props = sys::CUmemPoolProps {
        allocType: sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED,
        handleTypes: sys::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE,
        location: sys::CUmemLocation {
            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: ordinal as i32,
        },
        win32SecurityAttributes: ptr::null_mut(),
        maxSize: 0,
        usage: 0,
        reserved: [0; 54],
    };
    // SAFETY: `props` is fully initialised for the bound CUDA version.
    unsafe { drv::mem_pool::create(&props) }.map_err(Error::driver("cuMemPoolCreate"))
}

#[track_caller]
fn allocate_from_hook(
    allocator: &dyn DeviceAllocator,
    bytes: usize,
    alignment: usize,
    stream: u64,
) -> Result<sys::CUdeviceptr> {
    let ptr = allocator.allocate(bytes, alignment, stream)?;
    check_allocated_ptr(ptr, alignment, || allocator.free(ptr, bytes, stream))
}

fn check_allocated_ptr(
    ptr: sys::CUdeviceptr,
    alignment: usize,
    on_misaligned: impl FnOnce(),
) -> Result<sys::CUdeviceptr> {
    if ptr == 0 {
        return Err(Error::invalid(
            "allocator returned a null device pointer for a non-empty allocation",
        ));
    }
    if alignment > 1 && (ptr as usize) % alignment != 0 {
        // Never expose a misaligned buffer; return the memory where it came from.
        on_misaligned();
        return Err(Error::unsupported(format!(
            "pool allocation is {} but {alignment} alignment was requested",
            ptr % alignment as u64
        )));
    }
    Ok(ptr)
}

pub(crate) enum AllocOrigin {
    Owned,
    Foreign(Arc<ForeignAllocation>),
}

/// The allocation itself, independent of any [`Domain`] so external retirement
/// records can retain it without creating a reference cycle.
pub(crate) struct AllocInner {
    ptr: sys::CUdeviceptr,
    bytes: usize,
    origin: AllocOrigin,
}

impl AllocInner {
    fn owned(ptr: sys::CUdeviceptr, bytes: usize) -> Self {
        Self {
            ptr,
            bytes,
            origin: AllocOrigin::Owned,
        }
    }

    pub(crate) fn foreign(
        ptr: sys::CUdeviceptr,
        bytes: usize,
        allocation: Arc<ForeignAllocation>,
    ) -> Self {
        Self {
            ptr,
            bytes,
            origin: AllocOrigin::Foreign(allocation),
        }
    }

    fn ptr(&self) -> sys::CUdeviceptr {
        self.ptr
    }

    fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn foreign_allocation(&self) -> Option<&Arc<ForeignAllocation>> {
        match &self.origin {
            AllocOrigin::Foreign(allocation) => Some(allocation),
            AllocOrigin::Owned => None,
        }
    }
}

/// The allocation behind a buffer plus its owning domain.
pub(crate) struct Alloc {
    inner: Arc<AllocInner>,
    domain: Arc<Domain>,
}

impl Alloc {
    pub(crate) fn new(ptr: sys::CUdeviceptr, bytes: usize, domain: Arc<Domain>) -> Self {
        Self::from_inner(Arc::new(AllocInner::owned(ptr, bytes)), domain)
    }

    pub(crate) fn from_inner(inner: Arc<AllocInner>, domain: Arc<Domain>) -> Self {
        Self { inner, domain }
    }

    pub(crate) fn ptr(&self) -> sys::CUdeviceptr {
        self.inner.ptr()
    }

    pub(crate) fn domain(&self) -> &Arc<Domain> {
        &self.domain
    }

    pub(crate) fn origin(&self) -> &AllocOrigin {
        &self.inner.origin
    }

    pub(crate) fn inner_arc(&self) -> Arc<AllocInner> {
        Arc::clone(&self.inner)
    }

    /// Another owning handle to the same allocation.
    ///
    /// The allocation is released only when the last handle (whether a
    /// [`Buffer`], [`UninitBuffer`] or retained handle) is dropped.
    pub(crate) fn retained_handle(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            domain: Arc::clone(&self.domain),
        }
    }

    pub(crate) fn is_foreign(&self) -> bool {
        matches!(self.inner.origin, AllocOrigin::Foreign(_))
    }

    pub(crate) fn is_unique(&self) -> bool {
        Arc::strong_count(&self.inner) == 1
    }

    pub(crate) fn foreign_allocation(&self) -> Option<&Arc<ForeignAllocation>> {
        self.inner.foreign_allocation()
    }
}

impl Drop for Alloc {
    fn drop(&mut self) {
        if Arc::strong_count(&self.inner) != 1 {
            return;
        }
        match &self.inner.origin {
            AllocOrigin::Owned => self.domain.release(self.inner.ptr(), self.inner.bytes()),
            AllocOrigin::Foreign(_) => {
                let inner = Arc::clone(&self.inner);
                self.domain.retire_foreign(inner);
            }
        }
    }
}
/// Check `offset + required <= len` with overflow detection.
pub(crate) fn check_span(len: usize, offset: usize, required: usize) -> Result<()> {
    match offset.checked_add(required) {
        Some(end) if end <= len => Ok(()),
        _ => Err(Error::OutOfRange {
            len,
            offset,
            required,
        }),
    }
}

/// A device buffer with initialised contents.
///
/// `Buffer` is `Send + Sync` but not `Clone`: share one allocation through
/// `Arc<Buffer>` instead of duplicating allocation authority.
pub struct Buffer {
    alloc: Alloc,
    len: usize,
    align: usize,
}

// SAFETY: `Buffer` carries no submission authority; every CUDA call on it needs
// `&mut Runtime` or an `unsafe` raw scope. A cross-thread last drop takes only
// the domain's short holder lock to enqueue `cuMemFreeAsync`.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffer")
            .field("len", &self.len)
            .field("alignment", &self.align)
            .field("domain_id", &self.domain_id())
            .finish()
    }
}

impl Buffer {
    pub(crate) fn from_parts(alloc: Alloc, len: usize, align: usize) -> Self {
        Self { alloc, len, align }
    }

    /// Length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Requested alignment in bytes.
    pub fn alignment(&self) -> usize {
        self.align
    }

    /// Allocation-domain identity of the runtime that owns this buffer.
    pub fn domain_id(&self) -> u64 {
        self.alloc.domain().id()
    }

    pub(crate) fn device_ptr(&self) -> sys::CUdeviceptr {
        self.alloc.ptr()
    }

    pub(crate) fn alloc(&self) -> &Alloc {
        &self.alloc
    }
}

/// A device buffer whose contents are not initialised.
///
/// Safe code cannot read it. Convert it with [`UninitBuffer::assume_init`] only
/// after a full overwrite has been admitted on the owning stream.
pub struct UninitBuffer {
    alloc: Alloc,
    len: usize,
    align: usize,
}

// SAFETY: see `Buffer`.
unsafe impl Send for UninitBuffer {}
unsafe impl Sync for UninitBuffer {}

impl std::fmt::Debug for UninitBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UninitBuffer")
            .field("len", &self.len)
            .field("domain_id", &self.domain_id())
            .finish()
    }
}

impl UninitBuffer {
    pub(crate) fn from_parts(alloc: Alloc, len: usize, align: usize) -> Self {
        Self { alloc, len, align }
    }

    /// Length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Allocation-domain identity of the runtime that owns this buffer.
    pub fn domain_id(&self) -> u64 {
        self.alloc.domain().id()
    }

    pub(crate) fn device_ptr(&self) -> sys::CUdeviceptr {
        self.alloc.ptr()
    }

    pub(crate) fn alloc(&self) -> &Alloc {
        &self.alloc
    }

    /// Declare the contents initialised.
    ///
    /// # Safety
    ///
    /// Every byte must have been completely written by work that was admitted on
    /// this buffer's stream, and that work must be ordered before any read.
    pub unsafe fn assume_init(self) -> Buffer {
        let this = std::mem::ManuallyDrop::new(self);
        // SAFETY: `this` is not dropped, so ownership of `alloc` moves exactly once.
        let alloc = unsafe { ptr::read(&this.alloc) };
        Buffer::from_parts(alloc, this.len, this.align)
    }
}

#[cfg(test)]
mod tests;
