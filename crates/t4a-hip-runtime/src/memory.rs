//! The allocation domain (one stream, one caching allocator) and its buffers.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use t4a_hip_sys::{HipStream, HipTable, HIP_STREAM_NON_BLOCKING};

use crate::caching::CachingAllocator;
use crate::device::check;
use crate::error::Result;

static NEXT_DOMAIN: AtomicU64 = AtomicU64::new(1);

/// One stream, one caching allocator (possibly shared) and the identity they share.
///
/// Every buffer holds the domain alive, so the stream and allocator outlive every
/// allocation and every queued free. The domain is destroyed only after its last
/// buffer is gone: the stream is synchronised, the allocator's idle cache is closed,
/// then the stream is destroyed.
pub(crate) struct Domain {
    hip: &'static HipTable,
    ordinal: i32,
    stream: HipStream,
    allocator: Arc<CachingAllocator>,
    id: u64,
}

// SAFETY: the HIP runtime API is thread-safe. The stream handle is a plain value whose
// operations are ordered by the stream; every entry point activates the owning device
// first because HIP's current device is per thread.
unsafe impl Send for Domain {}
unsafe impl Sync for Domain {}

impl Domain {
    pub(crate) fn create(
        hip: &'static HipTable,
        ordinal: i32,
        allocator: Arc<CachingAllocator>,
    ) -> Result<Arc<Domain>> {
        // SAFETY: `ordinal` was validated by the caller against the device count.
        check(hip, "hipSetDevice", unsafe { (hip.set_device)(ordinal) })?;
        let mut stream: HipStream = std::ptr::null_mut();
        // SAFETY: `stream` is writable; the flag is a plain integer.
        check(hip, "hipStreamCreateWithFlags", unsafe {
            (hip.stream_create_with_flags)(&mut stream, HIP_STREAM_NON_BLOCKING)
        })?;
        Ok(Arc::new(Domain {
            hip,
            ordinal,
            stream,
            allocator,
            id: NEXT_DOMAIN.fetch_add(1, Ordering::Relaxed),
        }))
    }

    pub(crate) fn hip(&self) -> &'static HipTable {
        self.hip
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn ordinal(&self) -> i32 {
        self.ordinal
    }

    pub(crate) fn stream(&self) -> HipStream {
        self.stream
    }

    /// Make this domain's device current on the calling thread.
    pub(crate) fn activate(&self) -> Result<()> {
        // SAFETY: the ordinal was valid when the domain was created.
        check(self.hip, "hipSetDevice", unsafe {
            (self.hip.set_device)(self.ordinal)
        })
    }

    /// Stream-ordered allocation from the runtime's caching allocator.
    pub(crate) fn allocate(&self, bytes: usize) -> Result<*mut c_void> {
        if bytes == 0 {
            return Ok(std::ptr::null_mut());
        }
        self.activate()?;
        let ptr = self.allocator.malloc(bytes, self.stream as usize as u64)?;
        Ok(ptr as usize as *mut c_void)
    }

    pub(crate) fn synchronize(&self) -> Result<()> {
        self.activate()?;
        // SAFETY: the stream belongs to this domain and is alive.
        check(self.hip, "hipStreamSynchronize", unsafe {
            (self.hip.stream_synchronize)(self.stream)
        })
    }

    pub(crate) fn pool_stats(&self) -> Result<PoolStats> {
        let stats = self.allocator.stats();
        Ok(PoolStats {
            used_bytes: stats.allocated_bytes,
            reserved_bytes: stats.reserved_bytes,
        })
    }

    pub(crate) fn trim(&self, keep_bytes: usize) -> Result<()> {
        self.allocator.trim_to(keep_bytes)
    }
}

impl Drop for Domain {
    fn drop(&mut self) {
        // Best effort: no buffer is left (each holds the domain); drain the stream so
        // every queued use has finished before its cached ranges are released.
        if self.activate().is_err() {
            return;
        }
        // SAFETY: the stream belongs to this domain and nothing else refers to it.
        unsafe {
            (self.hip.stream_synchronize)(self.stream);
        }
        self.allocator.close();
        // SAFETY: the stream belongs to this domain and has drained.
        unsafe {
            (self.hip.stream_destroy)(self.stream);
        }
    }
}

/// Memory accounted by one caching allocator (shared allocators aggregate all runtimes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PoolStats {
    /// Bytes currently allocated to live buffers.
    pub used_bytes: u64,
    /// Bytes of physical backing mapped or allocated, live or cached.
    pub reserved_bytes: u64,
}

struct Allocation {
    pointer: *mut c_void,
    bytes: usize,
    domain: Arc<Domain>,
}

// SAFETY: the allocation is a device address plus its owning domain; the only
// operation on it is the stream-ordered free in `Drop`, which is thread-safe.
unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}

impl Drop for Allocation {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            let _ = self.domain.allocator.free_ptr(self.pointer as usize as u64);
        }
    }
}

/// A device allocation from one runtime's pool.
///
/// Handles carry no submission authority. Clones share the allocation; the last drop
/// returns the block to the runtime's caching allocator on the owning stream (reused in
/// stream order, or deferred after foreign-stream events retire).
#[derive(Clone)]
pub struct Buffer {
    allocation: Arc<Allocation>,
}

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffer")
            .field("bytes", &self.allocation.bytes)
            .field("domain", &self.allocation.domain.id)
            .finish()
    }
}

impl Buffer {
    pub(crate) fn new(pointer: *mut c_void, bytes: usize, domain: Arc<Domain>) -> Buffer {
        Buffer {
            allocation: Arc::new(Allocation {
                pointer,
                bytes,
                domain,
            }),
        }
    }

    /// Size in bytes.
    pub fn len(&self) -> usize {
        self.allocation.bytes
    }

    /// Whether the buffer holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.allocation.bytes == 0
    }

    /// Identity of the runtime this buffer belongs to.
    pub fn domain_id(&self) -> u64 {
        self.allocation.domain.id
    }

    pub(crate) fn pointer(&self) -> *mut c_void {
        self.allocation.pointer
    }

    pub(crate) fn domain(&self) -> &Arc<Domain> {
        &self.allocation.domain
    }
}
