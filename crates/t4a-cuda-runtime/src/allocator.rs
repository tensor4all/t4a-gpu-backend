//! The device-allocator hook: where a [`crate::Runtime`] takes its buffers from.
//!
//! A runtime opened with [`crate::Runtime::open`] allocates from its own `CUmemoryPool`. A runtime
//! opened with [`crate::Runtime::open_with_allocator`] takes every buffer from a
//! [`DeviceAllocator`] instead and creates no pool. [`crate::CachingAllocator`] is this crate's
//! implementation, a port of PyTorch's CUDA caching allocator.

use crate::error::Result;

/// Device memory a Runtime takes its Buffers from, in place of its `CUmemoryPool`.
///
/// Every call runs with the runtime's context current; `stream` is the domain's stream, as a raw
/// `CUstream` value.
///
/// # Safety
///
/// An implementation promises that a pointer returned by [`DeviceAllocator::allocate`] is
/// non-zero, addresses at least `bytes` device bytes on the runtime's device, is aligned to
/// `alignment`, and overlaps no other live allocation. The runtime writes and reads that memory
/// through the driver and hands it to kernels.
///
/// When the runtime calls [`DeviceAllocator::free`], all outstanding uses of the memory are
/// ordered before the point where `free` is called on `stream`; the runtime promises nothing about
/// uses pending on other streams. Same-device [`crate::Runtime::copy_between`] is an in-tree case
/// where the source buffer is read on another domain's stream while the source stream waits on the
/// copy's completion event. Therefore the memory must not be handed to work that is not ordered
/// after that position on `stream` (recycling a block into another stream's free list would be
/// unsound).
///
/// The pointer returned by `allocate` is exclusive to the caller from `allocate` to `free`, and
/// `free` is called exactly once per pointer with the same pointer value (unless teardown cannot
/// prove the stream drained and leaks quarantined buffers).
pub unsafe trait DeviceAllocator: Send + Sync + 'static {
    /// `>= bytes`, non-zero, aligned to `alignment`, usable by work enqueued on `stream` from now
    /// on.
    ///
    /// # Errors
    ///
    /// [`crate::Error::OutOfMemory`] when the request cannot be met, and any other typed error.
    #[track_caller]
    fn allocate(&self, bytes: usize, alignment: usize, stream: u64) -> Result<u64>;

    /// Stream-ordered free: all outstanding uses of `ptr` are ordered before this point on
    /// `stream`.
    #[track_caller]
    fn free(&self, ptr: u64, bytes: usize, stream: u64);

    /// `(used, reserved)` for `Stats::pool_used_bytes` / `Stats::pool_reserved_bytes`.
    fn usage(&self) -> (u64, u64);

    /// Called once per domain during that domain's teardown after its stream drained and before
    /// the stream is destroyed; not called if the drain is unproven.
    ///
    /// Several runtimes (domains) may share one allocator, so `close` is per-domain, not once per
    /// allocator. The allocator must remain usable afterwards and must not free allocations that
    /// are still live. Failures are unobservable because `close` returns `()`.
    fn close(&self);
}
