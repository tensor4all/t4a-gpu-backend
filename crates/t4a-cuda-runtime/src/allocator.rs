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
/// An implementation promises that a pointer returned by [`DeviceAllocator::allocate`] addresses
/// at least `bytes` device bytes, aligned to `alignment`, that no other live allocation overlaps
/// and that no work still pending on any stream other than `stream` uses. The runtime writes and
/// reads that memory through the driver and hands it to kernels.
pub unsafe trait DeviceAllocator: Send + Sync + 'static {
    /// `>= bytes`, aligned to `alignment`, usable by work enqueued on `stream` from now on.
    ///
    /// # Errors
    ///
    /// [`crate::Error::OutOfMemory`] when the request cannot be met, and any other typed error.
    fn allocate(&self, bytes: usize, alignment: usize, stream: u64) -> Result<u64>;

    /// Stream-ordered free: every use is already enqueued on `stream`.
    fn free(&self, ptr: u64, bytes: usize, stream: u64);

    /// `(used, reserved)` for `Stats::pool_used_bytes` / `Stats::pool_reserved_bytes`.
    fn usage(&self) -> (u64, u64);

    /// Called once from the domain's teardown after the stream drained, before the stream is
    /// destroyed; not called if the drain is unproven.
    fn close(&self);
}
