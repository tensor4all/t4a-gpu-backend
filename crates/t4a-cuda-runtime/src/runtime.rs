//! The execution owner: one CUDA stream, one explicit pool, one allocation
//! domain, private caches, and the admission rules for numerical work.
//!
//! Submission takes `&mut Runtime` on the calling thread. There is no worker
//! thread, no ambient current-stream dispatch and no process-global registry.

use std::sync::Arc;

use cudarc::driver::result as drv;
use cudarc::driver::sys;

use crate::allocator::DeviceAllocator;
use crate::compile::{Artifact, ArtifactCache, CompileRequest};
use crate::context::ContextHolder;
use crate::error::{Error, Result};
use crate::foreign::{
    import_foreign_with, DriverProbe, ForeignAllocation, ForeignImportError, ForeignImportRejected,
    ForeignOwner, ReadyOn,
};
use crate::kernel::{self, Arg, BoundFunction, LaunchConfig, ModuleCache};
use crate::memory::{Alloc, Buffer, Config, Domain, Stats, UninitBuffer};
use crate::raw::{self, RawResource, RawScope};
use crate::retirement::StagingRelease;
use crate::transfer::{self, Completion, CopyRoute, PendingDownload, PinnedHostBuffer};

/// A CUDA execution owner.
///
/// One runtime owns one real, non-default, non-blocking stream, one explicitly
/// created memory pool and one allocation-domain identity. Opening the same
/// ordinal twice yields two independent runtimes, even when they share the
/// device's primary context.
pub struct Runtime {
    ordinal: usize,
    config: Config,
    domain: Option<Arc<Domain>>,
    artifacts: ArtifactCache,
    modules: ModuleCache,
    // `Runtime` is `Send + !Sync`: numerical work is admitted through `&mut self`
    // on one thread at a time.
    _not_sync: std::marker::PhantomData<std::cell::Cell<()>>,
}

impl Runtime {
    /// Open `ordinal` and create its stream, pool and caches.
    ///
    /// # Errors
    ///
    /// [`Error::DriverUnavailable`] when the driver cannot be loaded,
    /// [`Error::InvalidDevice`] for an unknown ordinal, [`Error::Unsupported`]
    /// when the device lacks memory pools or a required driver symbol, and
    /// [`Error::Driver`] for a failing driver call.
    pub fn open(ordinal: usize, config: Config) -> Result<Self> {
        Self::open_inner(ordinal, config, None)
    }

    /// Open `ordinal` and take every buffer from `allocator` instead of a `CUmemoryPool`.
    ///
    /// The runtime creates its stream and caches as [`Runtime::open`] does, but no pool:
    /// allocations, frees (including the deferred free of quarantined buffers) and
    /// `Stats::pool_used_bytes`/`pool_reserved_bytes` go through `allocator`,
    /// [`Runtime::trim_pool`] does nothing, and [`DeviceAllocator::close`] is called once the
    /// domain's stream drained at teardown. Several runtimes may share one allocator.
    ///
    /// `allocator` must hand out device memory belonging to `ordinal`. The [`DeviceAllocator`]
    /// trait cannot express a device ordinal, so passing an allocator opened for another device
    /// (for example [`crate::CachingAllocator::new`]`(1)` with `open_with_allocator(0, ..)`) is
    /// not checked and would hand memory from the wrong device to this runtime's stream.
    ///
    /// # Errors
    ///
    /// As [`Runtime::open`].
    pub fn open_with_allocator(
        ordinal: usize,
        config: Config,
        allocator: Arc<dyn DeviceAllocator>,
    ) -> Result<Self> {
        Self::open_inner(ordinal, config, Some(allocator))
    }

    fn open_inner(
        ordinal: usize,
        config: Config,
        allocator: Option<Arc<dyn DeviceAllocator>>,
    ) -> Result<Self> {
        config.validate()?;
        let holder = ContextHolder::open(ordinal)?;
        let domain = Domain::create(holder, &config, allocator)?;
        let mut artifacts =
            ArtifactCache::new(config.artifact_cache_entries, config.artifact_cache_bytes);
        if let Some(dir) = &config.artifact_cache_dir {
            artifacts = artifacts.with_dir(dir);
        }
        Ok(Self {
            ordinal,
            artifacts,
            modules: ModuleCache::new(config.module_cache_entries, config.module_cache_bytes),
            config,
            domain: Some(domain),
            _not_sync: std::marker::PhantomData,
        })
    }

    /// Ordinal this runtime was opened for.
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// Allocation-domain identity, distinct for every opened runtime.
    ///
    /// # Errors
    ///
    /// [`Error::Closed`] after [`Runtime::close`].
    pub fn domain_id(&self) -> Result<u64> {
        Ok(self.domain()?.id())
    }

    /// Opaque identity of this runtime's real CUDA stream.
    ///
    /// Two runtimes opened on the same ordinal report different values. The value
    /// is a raw handle and is only meaningful to unsafe consumers.
    ///
    /// # Errors
    ///
    /// [`Error::Closed`] after [`Runtime::close`].
    pub fn stream_id(&self) -> Result<u64> {
        Ok(self.domain()?.stream() as usize as u64)
    }

    /// The configuration this runtime was opened with.
    pub fn config(&self) -> &Config {
        &self.config
    }

    fn domain(&self) -> Result<&Arc<Domain>> {
        self.domain.as_ref().ok_or(Error::Closed)
    }

    /// Import a read-only device allocation owned by another library.
    ///
    /// The returned [`Buffer`] belongs to this runtime's allocation domain and
    /// can be used by reads, transfers and kernel/raw launch paths. It is never
    /// returned to the runtime pool or a `DeviceAllocator`. The producer's
    /// `owner` is retained until every admitted use has completed and is then
    /// released exactly once on a host drain thread. On rejection the owner is
    /// returned unconsumed inside [`ForeignImportRejected`].
    ///
    /// # Safety
    ///
    /// If `bytes > 0`, `ptr..ptr + bytes` must remain valid device memory in
    /// this runtime's device and same-process primary context until
    /// `owner.release` is called. The **entire** span `ptr..ptr + bytes` must be
    /// initialized by producer writes ordered before the selected readiness
    /// point (for [`ReadyOn::synchronized`], completed before the call; for
    /// `ReadyOn::from_raw_stream` / `ReadyOn::from_raw_event`, all producer
    /// writes to the whole span ordered on or before that stream/event): a
    /// prefix or partially written span is not acceptable, because every
    /// runtime read path (launch arguments, download, raw scope) may read the
    /// whole declared span. Writes into the imported span through raw pointers
    /// or kernel arguments are forbidden for the lifetime of the import. For
    /// `ReadyOn::from_raw_stream` or `ReadyOn::from_raw_event`, the raw handle
    /// must also satisfy that constructor's contract.
    ///
    /// # Errors
    ///
    /// Returns [`ForeignImportRejected`] carrying a typed
    /// [`ForeignImportError`] (null/invalid pointer, non-device memory, wrong
    /// device or context, conflicting context evidence, out-of-range span,
    /// invalid/misaligned pointer, or closed/broken runtime) and the unconsumed
    /// owner.
    pub unsafe fn import_foreign<O: ForeignOwner + 'static>(
        &self,
        ptr: u64,
        bytes: usize,
        align: usize,
        ready: ReadyOn,
        owner: O,
    ) -> std::result::Result<(Buffer, Arc<ForeignAllocation>), ForeignImportRejected<O>> {
        let domain = match self.domain() {
            Ok(domain) => domain,
            Err(_) => {
                return Err(ForeignImportRejected {
                    error: ForeignImportError::Closed,
                    owner,
                })
            }
        };
        // Best effort poll before checking state: a drain failure marks the
        // domain broken and is reported by the state check below.
        let _ = domain.drain_foreign();
        // SAFETY: forwarded to the caller's documented contract.
        unsafe { import_foreign_with(domain, ptr, bytes, align, ready, owner, &DriverProbe) }
    }

    /// Allocate device memory whose contents are not initialised.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for a non-power-of-two alignment,
    /// [`Error::OutOfMemory`] when the pool cannot satisfy the request, and
    /// [`Error::Broken`] after an earlier unrecoverable failure.
    pub fn alloc_uninit(&mut self, bytes: usize, alignment: usize) -> Result<UninitBuffer> {
        let domain = self.domain()?.clone();
        domain.drain_foreign()?;
        validate_alignment(alignment)?;
        let ptr = domain.allocate(bytes, alignment)?;
        Ok(UninitBuffer::from_parts(
            Alloc::new(ptr, bytes, domain),
            bytes,
            alignment,
        ))
    }

    /// Allocate device memory and zero it in stream order.
    ///
    /// # Errors
    ///
    /// As [`Runtime::alloc_uninit`], plus [`Error::Driver`] when the zero fill
    /// cannot be enqueued.
    pub fn alloc_zeroed(&mut self, bytes: usize, alignment: usize) -> Result<Buffer> {
        let domain = self.domain()?.clone();
        domain.drain_foreign()?;
        validate_alignment(alignment)?;
        let ptr = domain.allocate(bytes, alignment)?;
        let alloc = Alloc::new(ptr, bytes, domain);
        let buffer = Buffer::from_parts(alloc, bytes, alignment);
        if bytes > 0 {
            let _scope = buffer.alloc().domain().scope()?;
            // SAFETY: `ptr` addresses `bytes` writable bytes in this domain.
            unsafe {
                drv::memset_d8_async(
                    buffer.device_ptr(),
                    0,
                    bytes,
                    buffer.alloc().domain().stream(),
                )
            }
            .map_err(Error::driver("cuMemsetD8Async"))?;
            buffer.alloc().domain().retirement().note_zero_fill();
        }
        Ok(buffer)
    }

    /// Allocate a caller-owned pinned host buffer.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] when pinned memory cannot be allocated, and
    /// [`Error::Driver`] for a failing driver call.
    pub fn alloc_pinned(&mut self, bytes: usize) -> Result<PinnedHostBuffer> {
        let domain = self.domain()?.clone();
        domain.drain_foreign()?;
        PinnedHostBuffer::new(domain.holder(), bytes)
    }

    /// Upload `data` into a new device buffer.
    ///
    /// The bytes are copied into runtime-owned staging before the DMA is queued,
    /// so no queued transfer reads the caller's slice after this returns.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`], [`Error::Driver`], or [`Error::Broken`].
    pub fn upload(&mut self, data: &[u8]) -> Result<Buffer> {
        let domain = self.domain()?.clone();
        domain.drain_foreign()?;
        transfer::upload(&domain, data)
    }

    /// Upload a consumed pinned allocation.
    ///
    /// # Errors
    ///
    /// As [`Runtime::upload`].
    pub fn upload_owned(&mut self, pinned: PinnedHostBuffer) -> Result<Buffer> {
        let domain = self.domain()?.clone();
        domain.drain_foreign()?;
        transfer::upload_owned(&domain, pinned)
    }

    /// Queue a device-to-host download.
    ///
    /// # Errors
    ///
    /// [`Error::ForeignDomain`] when the buffer belongs to another runtime,
    /// [`Error::Driver`], [`Error::OutOfMemory`] or [`Error::Broken`].
    pub fn download(&mut self, buffer: &Buffer) -> Result<PendingDownload> {
        let domain = self.domain()?.clone();
        domain.drain_foreign()?;
        transfer::download(&domain, buffer)
    }

    /// Copy `source` into this runtime from `source_owner`.
    ///
    /// Both runtimes participate in admission. `source` may be dropped as soon as
    /// this returns; its pending read is ordered before any later free.
    ///
    /// # Errors
    ///
    /// [`Error::ForeignDomain`] when `source` belongs to neither endpoint,
    /// [`Error::InvalidArgument`] for identical endpoints, and transfer failures.
    pub fn copy_between(
        &mut self,
        source_owner: &mut Runtime,
        source: &Buffer,
    ) -> Result<(Buffer, Completion, CopyRoute)> {
        let dst = self.domain()?.clone();
        let src = source_owner.domain()?.clone();
        dst.drain_foreign()?;
        src.drain_foreign()?;
        transfer::copy_between(&src, &dst, source, self.config.force_staged_route)
    }

    /// Retire completed work and report observed asynchronous failures.
    ///
    /// # Errors
    ///
    /// [`Error::Async`] or [`Error::Broken`] when submitted work failed.
    pub fn observe(&mut self) -> Result<()> {
        self.domain()?.observe()
    }

    /// Settle completed staging epochs without blocking and free all idle pinned host staging chunks.
    ///
    /// A chunk remains in flight until its local event and all upstream
    /// witnesses have completed. Completed downloads are copied into their
    /// result slots before release. The counts exclude keepalives. If a query
    /// fails, the runtime retains all staging and marks the domain broken.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Closed`] after [`Runtime::close`], [`Error::Broken`] for
    /// an already broken domain, [`Error::Async`] if an event or witness reports
    /// failure, or [`Error::Driver`] if a CUDA context cannot be activated.
    ///
    /// # Examples
    ///
    /// To release all staging, wait for transfers first. Calling this helper
    /// requires a CUDA runtime.
    ///
    /// ```
    /// use t4a_cuda_runtime::{Result, Runtime};
    ///
    /// fn finish_transfers(runtime: &mut Runtime) -> Result<usize> {
    ///     runtime.synchronize()?;
    ///     let release = runtime.free_idle_staging()?;
    ///     assert_eq!(release.remaining_chunks, 0);
    ///     Ok(release.freed_bytes)
    /// }
    /// ```
    pub fn free_idle_staging(&mut self) -> Result<StagingRelease> {
        let domain = self.domain()?;
        if let Some(detail) = domain.broken() {
            return Err(Error::Broken { detail });
        }
        let _scope = domain.scope()?;
        domain.retirement().free_idle_staging()
    }

    /// Record a completion checkpoint on this runtime's stream.
    ///
    /// The returned handle resolves once every operation queued before it has
    /// completed, including work the caller submitted itself (kernels, vendor calls
    /// inside [`Runtime::with_raw`], zero fills and copies). It is the handle a
    /// consumer keeps to wait for its own submission without a host-wide
    /// synchronisation: recording the checkpoint counts one completion event and
    /// does not block.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] when the event cannot be created, recorded or the context
    /// cannot be activated, and [`Error::Broken`] after an earlier unrecoverable
    /// failure.
    pub fn checkpoint(&mut self) -> Result<Completion> {
        let domain = self.domain()?.clone();
        if let Some(detail) = domain.broken() {
            return Err(Error::Broken { detail });
        }
        domain.drain_foreign()?;
        let _scope = domain.scope()?;
        let event = domain.retirement().record_completion(domain.stream())?;
        Ok(Completion::new(domain, event))
    }

    /// Wait for every queued operation on this runtime's stream.
    ///
    /// # Errors
    ///
    /// [`Error::Async`], [`Error::Broken`] or [`Error::Driver`].
    pub fn synchronize(&mut self) -> Result<()> {
        self.domain()?.synchronize()
    }

    /// Drop this runtime's caches and release its hold on the domain.
    ///
    /// Buffers, bound functions and pending records keep the CUDA stream, pool and
    /// context alive until the last of them is dropped; `close` never destroys
    /// resources that are still referenced.
    ///
    /// # Errors
    ///
    /// [`Error::Async`] or [`Error::Broken`] when queued work failed. The runtime
    /// is closed even when an error is reported.
    pub fn close(&mut self) -> Result<()> {
        let Some(domain) = self.domain.clone() else {
            return Ok(());
        };
        let result = domain.synchronize();
        self.artifacts.clear();
        self.modules.clear();
        self.domain = None;
        result
    }

    /// Resource counters for this runtime.
    pub fn stats(&self) -> Stats {
        let mut stats = match &self.domain {
            Some(domain) => domain.stats(),
            None => Stats {
                ordinal: self.ordinal,
                ..Stats::default()
            },
        };
        stats.artifact_entries = self.artifacts.len();
        stats.artifact_bytes = self.artifacts.bytes();
        stats.module_entries = self.modules.entries();
        stats.module_bytes = self.modules.bytes();
        stats
    }

    /// Artifact-cache hit and miss counters.
    pub fn artifact_cache_hits(&self) -> u64 {
        self.artifacts.hits()
    }

    /// Artifact-cache miss counters; each miss attempted a compile.
    pub fn artifact_cache_misses(&self) -> u64 {
        self.artifacts.misses()
    }

    /// Bound this runtime's persistent artifact directory to `max_bytes` of images and trim it
    /// now. Without a directory the bound is recorded and nothing else happens.
    pub fn set_artifact_dir_max_bytes(&mut self, max_bytes: u64) {
        self.artifacts.set_dir_max_bytes(max_bytes);
    }

    /// The bound on this runtime's persistent artifact directory, in bytes.
    pub fn artifact_dir_max_bytes(&self) -> u64 {
        self.artifacts.dir_max_bytes()
    }

    /// Images and bytes in this runtime's persistent artifact directory; empty without one.
    ///
    /// # Errors
    ///
    /// The I/O error from listing a directory that exists but cannot be read.
    pub fn artifact_dir_stats(&self) -> std::io::Result<crate::ArtifactDirStats> {
        self.artifacts.dir_stats()
    }

    /// Remove every image from this runtime's persistent artifact directory.
    ///
    /// # Errors
    ///
    /// The I/O error from listing the directory or removing an entry.
    pub fn clear_artifact_dir(&mut self) -> std::io::Result<crate::ArtifactDirStats> {
        self.artifacts.clear_dir()
    }

    /// Images this runtime evicted from its persistent artifact directory to stay bounded.
    pub fn artifact_dir_evictions(&self) -> u64 {
        self.artifacts.dir_evictions()
    }

    /// Actual NVRTC compilation attempts made for this runtime.
    pub fn compile_attempts(&self) -> u64 {
        self.artifacts.compile_attempts()
    }

    /// Actual NVRTC compilations that succeeded for this runtime.
    pub fn compile_successes(&self) -> u64 {
        self.artifacts.compile_successes()
    }

    /// Number of module loads performed by this runtime.
    pub fn module_loads(&self) -> u64 {
        self.modules.loads()
    }

    /// Release pool memory above `keep_bytes` back to the driver.
    ///
    /// Does nothing for a runtime opened with [`Runtime::open_with_allocator`].
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] or [`Error::Closed`].
    pub fn trim_pool(&mut self, keep_bytes: usize) -> Result<()> {
        self.domain()?.trim_pool(keep_bytes)
    }

    /// Drop every cached module lookup. Bound functions keep their module alive.
    pub fn clear_modules(&mut self) {
        self.modules.clear();
    }

    /// Compile `request` unless an identical artifact is already cached.
    ///
    /// # Errors
    ///
    /// [`Error::NvrtcUnavailable`], [`Error::Compile`], or
    /// [`Error::InvalidArgument`].
    pub fn compile(&mut self, request: &CompileRequest) -> Result<Arc<Artifact>> {
        self.artifacts.get_or_compile(request)
    }

    /// Bind `entry` from `artifact` for this runtime.
    ///
    /// Each runtime loads its own module, even when two runtimes share an ordinal.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownEntryPoint`], [`Error::Driver`], [`Error::Closed`] or
    /// [`Error::Broken`].
    pub fn bind(&mut self, artifact: &Arc<Artifact>, entry: &str) -> Result<BoundFunction> {
        let domain = self.domain()?.clone();
        domain.drain_foreign()?;
        match kernel::bind(&domain, &mut self.modules, artifact, entry) {
            Ok(function) => Ok(function),
            Err(Error::Driver { source, .. }) => {
                // cuModuleGetFunction reports a missing entry point through the
                // driver; keep the original cause but expose the name.
                if source.0 == sys::CUresult::CUDA_ERROR_NOT_FOUND {
                    Err(Error::UnknownEntryPoint {
                        name: entry.to_string(),
                    })
                } else {
                    Err(Error::Driver {
                        context: "cuModuleGetFunction",
                        source,
                    })
                }
            }
            Err(other) => Err(other),
        }
    }

    /// Kernel parameter bytes this device accepts in one launch.
    ///
    /// The driver exposes no attribute for the limit, so it follows the device's
    /// major compute capability: 4 KiB below 7.0 and 32,764 bytes from 7.0 on.
    /// Large parameters also need a compiler and driver that support them, which
    /// this value does not promise; exceeding them fails in `cuLaunchKernel`.
    ///
    /// # Errors
    ///
    /// [`Error::Closed`] after [`Runtime::close`].
    pub fn max_kernel_parameter_bytes(&self) -> Result<usize> {
        Ok(self.domain()?.max_kernel_parameter_bytes())
    }

    /// Enqueue a checked kernel launch.
    ///
    /// # Safety
    ///
    /// The kernel ABI must match `args`, every device pointer must be valid for
    /// the accesses the kernel performs, and outputs the caller later treats as
    /// initialised must be fully overwritten. Writing to an imported read-only
    /// buffer ([`Buffer::is_read_only`]) through kernel arguments is forbidden:
    /// [`Arg::DevicePtr`] and [`Arg::DevicePtrUninit`] validate the domain and
    /// span but do not enforce read-only storage.
    ///
    /// # Errors
    ///
    /// [`Error::ForeignDomain`] for a function or buffer from another runtime,
    /// [`Error::InvalidArgument`] for zero launch dimensions,
    /// [`Error::Driver`] for a failed launch, or [`Error::Broken`].
    pub unsafe fn launch(
        &mut self,
        function: &BoundFunction,
        config: LaunchConfig,
        args: &[Arg<'_>],
    ) -> Result<()> {
        let domain = self.domain()?.clone();
        domain.drain_foreign()?;
        // SAFETY: forwarded to the caller's contract.
        unsafe { kernel::launch(&domain, function, config, args) }
    }

    /// Run `closure` with the runtime's real stream.
    ///
    /// # Safety
    ///
    /// The closure must use this stream, obey each kernel's ABI, read and write
    /// only within registered buffers or pointers it owns, and keep foreign and
    /// vendor resources alive for as long as their queued work runs. Writing to
    /// an imported read-only buffer ([`Buffer::is_read_only`]) through raw
    /// pointers or kernel arguments is forbidden: the checked write helpers
    /// cover only their own registration/pointer calls, not arbitrary raw
    /// pointer or kernel-argument paths. Buffers declared as
    /// [`RawResource::Buffer`] or registered inside the closure are retained by
    /// the runtime through closure exit.
    ///
    /// # Errors
    ///
    /// [`Error::ForeignDomain`] for a buffer from another runtime,
    /// [`Error::Backpressure`] when the declared keepalives cannot be reserved,
    /// or [`Error::Broken`].
    pub unsafe fn with_raw<R>(
        &mut self,
        resources: Vec<RawResource<'_>>,
        closure: impl FnOnce(RawScope<'_>) -> R,
    ) -> Result<R> {
        let domain = self.domain()?.clone();
        domain.drain_foreign()?;
        // SAFETY: forwarded to the caller's contract.
        unsafe { raw::with_raw(&domain, resources, closure) }
    }
}

pub(crate) fn validate_alignment(alignment: usize) -> Result<()> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(Error::invalid("alignment must be a non-zero power of two"));
    }
    if alignment > 1 << 16 {
        return Err(Error::unsupported(
            "alignment above 64 KiB cannot be promised for pool allocations",
        ));
    }
    Ok(())
}

impl Drop for Runtime {
    fn drop(&mut self) {
        // Best effort: retire what completed, then release this runtime's hold.
        // Unfinished work keeps the domain alive through buffers and modules.
        if let Some(domain) = &self.domain {
            let _ = domain.synchronize();
        }
    }
}

#[cfg(test)]
mod tests;
