//! A port of PyTorch's CUDA caching allocator (`c10/cuda/CUDACachingAllocator.cpp`,
//! `DeviceCachingAllocator`) with `expandable_segments:True`.
//!
//! The source of truth is pytorch@0f642aa7b59127879b8ec612467f99f7a4bb91aa. Each function below
//! names the torch symbol it ports; the rules are torch's, including their order. Where this port
//! leaves a torch feature out, the comment says so and why (tensor4all/tenferro-rs#3030 records
//! the approval request for every such point).
//!
//! - Allocations belong to a stream. A freed block is reused by the same stream at once; a block
//!   that was also used on other streams ([`CachingAllocator::record_stream`]) is reused only
//!   after events recorded on those streams completed (`insert_events` / `process_events`).
//! - Requests up to `kSmallSize` (1 MiB) come from the small pool, larger ones from the large
//!   pool; sizes are rounded up to `kMinBlockSize` (512 B).
//! - The best fit is the smallest cached block of the same stream that is large enough
//!   (`BlockComparatorSizeCounterAddress`); a larger block is split and the free neighbours of a
//!   freed block are merged back (`try_merge_blocks`).
//! - Memory comes from expandable segments: one virtual range per (stream, pool), backed by
//!   physical pages of 2 MiB (small pool) or 20 MiB (large pool) that are mapped as the segment
//!   grows and unmapped when the cache is released.
//! - When no block fits and no page can be mapped, the allocator releases its cache
//!   (`release_cached_blocks`: synchronise outstanding events, then unmap every free page and
//!   release every empty segment) and retries once before reporting out of memory.
//!
//! The block policy (bookkeeping, best fit, split/coalesce, stream retirement and the
//! release-and-retry `malloc` loop) lives in `t4a-caching-core`, shared with the HIP
//! allocator. This module keeps what is CUDA's: the driver calls and the expandable
//! segments of fixed 2 MiB / 20 MiB pages.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use cudarc::driver::result as drv;
use cudarc::driver::sys;

use crate::allocator::DeviceAllocator;
use crate::context::{ContextHolder, CtxScope};
use crate::error::{Error, Result};

use t4a_caching_core::{AllocParams, Backend, Block, BlockCore, BlockId, SegmentId, LARGE, SMALL};

// c10/core/AllocatorConfig.h
/// "small" allocations are packed in 2 MiB blocks (`kSmallBuffer`).
pub const K_SMALL_BUFFER: usize = 2_097_152;
/// All sizes are rounded to at least 512 bytes (`kMinBlockSize`).
pub const K_MIN_BLOCK_SIZE: usize = t4a_caching_core::K_MIN_BLOCK_SIZE;
/// Largest "small" allocation is 1 MiB (`kSmallSize`).
pub const K_SMALL_SIZE: usize = t4a_caching_core::K_SMALL_SIZE;
/// Allocations between 1 and 10 MiB may use `large_segment_size` (`kMinLargeAlloc`).
pub const K_MIN_LARGE_ALLOC: usize = 10_485_760;
/// Round up large allocations to 2 MiB (`kRoundLarge`).
pub const K_ROUND_LARGE: usize = 2_097_152;
/// `AcceleratorAllocatorConfig::large_segment_size_` default: 20 MiB.
pub const LARGE_SEGMENT_SIZE: usize = 20_971_520;
/// Requests at least this large get a `T4A_CACHING_TRACE=1` record when they miss
/// `get_free_block` and fall back to `alloc_block`.
const TRACE_MIN_REQUEST_BYTES: usize = 8 * 1024 * 1024 * 1024;

/// Counters of one caching allocator (the subset of torch's `DeviceStats` this port keeps).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CachingAllocatorStats {
    /// `allocated_bytes[AGGREGATE].current`: bytes in blocks handed out.
    pub allocated_bytes: u64,
    /// `reserved_bytes[AGGREGATE].current`: bytes of physical pages mapped in segments.
    pub reserved_bytes: u64,
    /// `active_bytes[AGGREGATE].current`: allocated bytes plus freed blocks still waiting on
    /// events.
    pub active_bytes: u64,
    /// Live expandable segments (virtual ranges).
    pub segments: usize,
    /// `num_alloc_retries`.
    pub num_alloc_retries: u64,
    /// `num_ooms`.
    pub num_ooms: u64,
    /// `num_sync_all_streams`.
    pub num_sync_all_streams: u64,
    /// `num_device_alloc`: physical mappings made.
    pub num_device_alloc: u64,
    /// `num_device_free`: physical unmappings made.
    pub num_device_free: u64,
}

/// The driver operations the allocator performs. Every call runs with the allocator's context
/// current. The real implementation is [`CudaDriver`]; tests substitute a host-side model.
pub(crate) trait Driver: Send {
    /// `cudaDeviceProp::totalGlobalMem`.
    fn total_global_mem(&self) -> usize;
    /// `cuMemAddressReserve(&ptr, bytes, 0, 0, 0)`.
    fn address_reserve(&mut self, bytes: usize) -> Result<u64>;
    /// `cuMemAddressFree`.
    fn address_free(&mut self, ptr: u64, bytes: usize) -> Result<()>;
    /// `cuMemCreate`; `Ok(None)` for `CUDA_ERROR_OUT_OF_MEMORY`.
    fn mem_create(&mut self, bytes: usize) -> Result<Option<u64>>;
    /// `cuMemRelease`.
    fn mem_release(&mut self, handle: u64) -> Result<()>;
    /// `cuMemMap(ptr, bytes, 0, handle, 0)`.
    fn mem_map(&mut self, ptr: u64, bytes: usize, handle: u64) -> Result<()>;
    /// `cuMemUnmap`.
    fn mem_unmap(&mut self, ptr: u64, bytes: usize) -> Result<()>;
    /// `cuMemSetAccess` read/write for the owning device.
    fn set_access(&mut self, ptr: u64, bytes: usize) -> Result<()>;
    /// `cudaStreamSynchronize`.
    fn stream_synchronize(&mut self, stream: u64) -> Result<()>;
    /// `cudaEventCreateWithFlags(cudaEventDisableTiming)`.
    fn event_create(&mut self) -> Result<u64>;
    /// `cudaEventRecord`.
    fn event_record(&mut self, event: u64, stream: u64) -> Result<()>;
    /// `cudaEventQuery`: `Ok(true)` complete, `Ok(false)` not ready.
    fn event_query(&mut self, event: u64) -> Result<bool>;
    /// `cudaEventSynchronize`.
    fn event_synchronize(&mut self, event: u64) -> Result<()>;
    /// `cudaEventDestroy`.
    fn event_destroy(&mut self, event: u64);
}

/// Driver entry points the allocator needs beyond the runtime's own.
const VMM_SYMBOLS: &[&[u8]] = &[
    b"cuDeviceTotalMem_v2\0",
    b"cuMemAddressReserve\0",
    b"cuMemAddressFree\0",
    b"cuMemCreate\0",
    b"cuMemRelease\0",
    b"cuMemMap\0",
    b"cuMemUnmap\0",
    b"cuMemSetAccess\0",
    b"cuEventSynchronize\0",
];

/// The CUDA driver behind [`CachingAllocator`].
pub(crate) struct CudaDriver {
    ordinal: i32,
    total_global_mem: usize,
    gpu_direct_rdma: bool,
}

impl CudaDriver {
    fn open(holder: &Arc<ContextHolder>) -> Result<Self> {
        crate::context::probe_symbols(VMM_SYMBOLS)?;
        let device = holder.device();
        // SAFETY: `device` came from cuDeviceGet.
        let vmm = unsafe {
            drv::device::get_attribute(
                device,
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
            )
        }
        .map_err(Error::driver("cuDeviceGetAttribute"))?;
        if vmm == 0 {
            return Err(Error::unsupported(
                "device does not support virtual memory management (expandable segments)",
            ));
        }
        // SAFETY: as above.
        let total_global_mem =
            unsafe { drv::device::total_mem(device) }.map_err(Error::driver("cuDeviceTotalMem"))?;
        // ExpandableSegment::map queries this attribute for every page; it cannot change.
        // SAFETY: as above.
        let rdma = unsafe {
            drv::device::get_attribute(
                device,
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED,
            )
        }
        .map_err(Error::driver("cuDeviceGetAttribute"))?;
        Ok(Self {
            ordinal: holder.ordinal() as i32,
            total_global_mem,
            gpu_direct_rdma: rdma != 0,
        })
    }

    fn location(&self) -> sys::CUmemLocation {
        sys::CUmemLocation {
            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: self.ordinal,
        }
    }
}

fn as_stream(stream: u64) -> sys::CUstream {
    stream as usize as sys::CUstream
}

fn as_event(event: u64) -> sys::CUevent {
    event as usize as sys::CUevent
}

impl Driver for CudaDriver {
    fn total_global_mem(&self) -> usize {
        self.total_global_mem
    }

    fn address_reserve(&mut self, bytes: usize) -> Result<u64> {
        let mut ptr: sys::CUdeviceptr = 0;
        // SAFETY: reserving virtual address space only.
        unsafe { sys::cuMemAddressReserve(&mut ptr, bytes, 0, 0, 0) }
            .result()
            .map_err(Error::driver("cuMemAddressReserve"))?;
        Ok(ptr)
    }

    fn address_free(&mut self, ptr: u64, bytes: usize) -> Result<()> {
        // SAFETY: the range was reserved by `address_reserve` and nothing is mapped in it.
        unsafe { sys::cuMemAddressFree(ptr, bytes) }
            .result()
            .map_err(Error::driver("cuMemAddressFree"))
    }

    fn mem_create(&mut self, bytes: usize) -> Result<Option<u64>> {
        // ExpandableSegment::map: pinned device memory; POSIX file-descriptor handles because
        // `ipcEnabled()` defaults to true outside fbcode and Windows; RDMA when supported.
        let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.requestedHandleTypes = if cfg!(windows) {
            sys::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE
        } else {
            sys::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        };
        if self.gpu_direct_rdma {
            prop.allocFlags.gpuDirectRDMACapable = 1;
        }
        prop.location = self.location();
        let mut handle: sys::CUmemGenericAllocationHandle = 0;
        // SAFETY: `prop` is fully initialised; `handle` receives the new allocation.
        let status = unsafe { sys::cuMemCreate(&mut handle, bytes, &prop, 0) };
        if status == sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY {
            return Ok(None);
        }
        status.result().map_err(Error::driver("cuMemCreate"))?;
        Ok(Some(handle))
    }

    fn mem_release(&mut self, handle: u64) -> Result<()> {
        // SAFETY: `handle` came from cuMemCreate and is no longer mapped.
        unsafe { sys::cuMemRelease(handle) }
            .result()
            .map_err(Error::driver("cuMemRelease"))
    }

    fn mem_map(&mut self, ptr: u64, bytes: usize, handle: u64) -> Result<()> {
        // SAFETY: `ptr..ptr+bytes` lies in a reserved range and is not mapped.
        unsafe { sys::cuMemMap(ptr, bytes, 0, handle, 0) }
            .result()
            .map_err(Error::driver("cuMemMap"))
    }

    fn mem_unmap(&mut self, ptr: u64, bytes: usize) -> Result<()> {
        // SAFETY: the range is mapped and the owning stream was synchronised.
        unsafe { sys::cuMemUnmap(ptr, bytes) }
            .result()
            .map_err(Error::driver("cuMemUnmap"))
    }

    fn set_access(&mut self, ptr: u64, bytes: usize) -> Result<()> {
        let desc = sys::CUmemAccessDesc {
            location: self.location(),
            flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        // SAFETY: the range is mapped; one descriptor is passed.
        unsafe { sys::cuMemSetAccess(ptr, bytes, &desc, 1) }
            .result()
            .map_err(Error::driver("cuMemSetAccess"))
    }

    fn stream_synchronize(&mut self, stream: u64) -> Result<()> {
        // SAFETY: the stream is alive: a domain closes its allocator before destroying it.
        unsafe { drv::stream::synchronize(as_stream(stream)) }
            .map_err(Error::driver("cuStreamSynchronize"))
    }

    fn event_create(&mut self) -> Result<u64> {
        let event = drv::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)
            .map_err(Error::driver("cuEventCreate"))?;
        Ok(event as usize as u64)
    }

    fn event_record(&mut self, event: u64, stream: u64) -> Result<()> {
        // SAFETY: both handles are alive.
        unsafe { drv::event::record(as_event(event), as_stream(stream)) }
            .map_err(Error::driver("cuEventRecord"))
    }

    fn event_query(&mut self, event: u64) -> Result<bool> {
        // SAFETY: the event is alive.
        match unsafe { drv::event::query(as_event(event)) } {
            Ok(()) => Ok(true),
            Err(error) if error.0 == sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            Err(error) => Err(Error::from_driver("cuEventQuery", error)),
        }
    }

    fn event_synchronize(&mut self, event: u64) -> Result<()> {
        // SAFETY: the event is alive.
        unsafe { drv::event::synchronize(as_event(event)) }
            .map_err(Error::driver("cuEventSynchronize"))
    }

    fn event_destroy(&mut self, event: u64) {
        // SAFETY: the event is not recorded on any pending query.
        unsafe {
            let _ = drv::event::destroy(as_event(event));
        }
    }
}
// The event calls go through the shared block policy; the trait is implemented for the trait
// object so `Driver` keeps one method set and its implementations stay unchanged.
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

/// `SegmentRange`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SegmentRange {
    ptr: u64,
    size: usize,
}

#[derive(Debug, Clone, Copy)]
struct Handle {
    handle: u64,
    mapped: bool,
}

/// `ExpandableSegment`.
// Torch also keeps `mapped_size` here for segment reporting; this port does not need it.
struct ExpandableSegment {
    stream: u64,
    ptr: u64,
    segment_size: usize,
    max_handles: usize,
    handles: Vec<Option<Handle>>,
}

impl ExpandableSegment {
    /// `ExpandableSegment::ExpandableSegment`: reserve `growableReserveBytes` (1 1/8 of the
    /// device memory, no reserve class) rounded up to whole pages.
    fn new(driver: &mut dyn Driver, stream: u64, segment_size: usize) -> Result<Self> {
        let total = driver.total_global_mem();
        let full_reserve = total + total / 8;
        let max_handles = full_reserve.div_ceil(segment_size);
        let ptr = driver.address_reserve(segment_size * max_handles)?;
        Ok(Self {
            stream,
            ptr,
            segment_size,
            max_handles,
            handles: Vec::new(),
        })
    }

    fn size(&self) -> usize {
        self.max_handles * self.segment_size
    }

    fn num_segments(&self, size: usize) -> usize {
        size.div_ceil(self.segment_size)
    }

    fn segment_left(&self, p: u64) -> usize {
        (p - self.ptr) as usize / self.segment_size
    }

    fn segment_right(&self, p: u64) -> usize {
        self.num_segments((p - self.ptr) as usize)
    }

    fn range_from_handles(&self, begin: usize, end: usize) -> SegmentRange {
        SegmentRange {
            ptr: self.ptr + (self.segment_size * begin) as u64,
            size: self.segment_size * (end - begin),
        }
    }

    /// `ExpandableSegment::map`: map whole pages covering `range`; size 0 means OOM.
    fn map(&mut self, driver: &mut dyn Driver, range: SegmentRange) -> Result<SegmentRange> {
        let begin = self.segment_left(range.ptr);
        let end = self.segment_right(range.ptr + range.size as u64);
        assert_eq!(self.ptr + (begin * self.segment_size) as u64, range.ptr);
        if begin == end {
            return Ok(self.range_from_handles(begin, end));
        }
        if end > self.handles.len() {
            self.handles.resize(end, None);
        }
        for i in begin..end {
            assert!(self.handles[i].is_none());
            match driver.mem_create(self.segment_size)? {
                Some(handle) => {
                    self.handles[i] = Some(Handle {
                        handle,
                        mapped: false,
                    })
                }
                None => {
                    for slot in self.handles.iter_mut().take(i).skip(begin) {
                        let h = slot.take().expect("created above");
                        driver.mem_release(h.handle)?;
                    }
                    self.trim_handles();
                    return Ok(self.range_from_handles(begin, begin));
                }
            }
        }
        self.map_and_set_access(driver, begin, end)?;
        Ok(self.range_from_handles(begin, end))
    }

    /// `ExpandableSegment::unmap`: unmap the completely empty pages inside `range`.
    fn unmap(&mut self, driver: &mut dyn Driver, range: SegmentRange) -> Result<SegmentRange> {
        let begin = self.segment_right(range.ptr);
        let end = self.segment_left(range.ptr + range.size as u64);
        if begin >= end {
            return Ok(SegmentRange {
                ptr: range.ptr,
                size: 0,
            });
        }
        self.unmap_handles(driver, begin, end)?;
        Ok(self.range_from_handles(begin, end))
    }

    /// `ExpandableSegment::mapAndSetAccess`.
    fn map_and_set_access(
        &mut self,
        driver: &mut dyn Driver,
        begin: usize,
        end: usize,
    ) -> Result<()> {
        for i in begin..end {
            let addr = self.ptr + (i * self.segment_size) as u64;
            let handle = self.handles[i].as_mut().expect("created by map");
            driver.mem_map(addr, self.segment_size, handle.handle)?;
            handle.mapped = true;
        }
        let range = self.range_from_handles(begin, end);
        driver.set_access(range.ptr, range.size)
    }

    /// `ExpandableSegment::unmapHandles`: synchronise the segment's stream, then unmap and
    /// release each page.
    fn unmap_handles(&mut self, driver: &mut dyn Driver, begin: usize, end: usize) -> Result<()> {
        driver.stream_synchronize(self.stream)?;
        for i in begin..end {
            let h = self.handles[i].take().expect("page is allocated");
            if h.mapped {
                driver.mem_unmap(self.ptr + (i * self.segment_size) as u64, self.segment_size)?;
            }
            driver.mem_release(h.handle)?;
        }
        self.trim_handles();
        Ok(())
    }

    /// `ExpandableSegment::trimHandles`.
    fn trim_handles(&mut self) {
        while matches!(self.handles.last(), Some(None)) {
            self.handles.pop();
        }
    }

    /// `ExpandableSegment::forEachAllocatedRange`.
    fn allocated_ranges(&self) -> Vec<(usize, usize)> {
        let mut ranges = Vec::new();
        let mut start = 0;
        for i in 0..self.handles.len() {
            if self.handles[i].is_some() && (i == 0 || self.handles[i - 1].is_none()) {
                start = i;
            }
            if self.handles[i].is_some()
                && (i + 1 == self.handles.len() || self.handles[i + 1].is_none())
            {
                ranges.push((start, i + 1));
            }
        }
        ranges
    }

    /// `ExpandableSegment::~ExpandableSegment`.
    fn destroy(mut self, driver: &mut dyn Driver) -> Result<()> {
        for (begin, end) in self.allocated_ranges() {
            self.unmap_handles(driver, begin, end)?;
        }
        driver.address_free(self.ptr, self.size())
    }
}

/// The CUDA side of one `DeviceCachingAllocator`: the driver and the expandable segments
/// (`expandable_segments_`). The block policy is [`BlockCore`].
struct Segments {
    driver: Box<dyn Driver>,
    segments: HashMap<SegmentId, ExpandableSegment>,
    next_segment: SegmentId,
}

impl Backend for Segments {
    type Error = Error;
    type Events = dyn Driver;

    fn events(&mut self) -> &mut (dyn Driver + 'static) {
        self.driver.as_mut()
    }

    /// `try_allocate_expandable_block`.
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
        // Candidate is now a list of free/unmapped blocks with at least `size` room:
        // unmapped -> null | unmapped -> free -> * | free -> unmapped -> *
        if !core.b(candidate).mapped {
            let to_map = core.b(candidate).size.min(size);
            if !self.map_block(core, candidate, to_map)? {
                return Ok(None);
            }
        }
        assert!(core.b(candidate).mapped);

        while core.b(candidate).size < size {
            // invariant: free -> unmapped -> *
            // map_block will map some of unmapped and merge with free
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

    /// `release_blocks`: every cached block is in an expandable segment.
    fn release_pool(&mut self, core: &mut BlockCore, pool: usize) -> Result<()> {
        let to_unmap: Vec<BlockId> = core.pools[pool].blocks.values().copied().collect();
        for block in to_unmap {
            self.unmap_block(core, block)?;
            let b = core.b(block);
            if b.prev.is_none() && b.next.is_none() {
                self.release_expandable_segment(core, block)?;
            }
        }
        Ok(())
    }

    fn out_of_memory(bytes: usize) -> Error {
        Error::OutOfMemory { bytes }
    }

    fn segment_base(&self, segment: SegmentId) -> Option<(u64, usize)> {
        self.segments.get(&segment).map(|s| (s.ptr, s.size()))
    }

    /// Print one stderr line for a >= 8 GiB request that missed `get_free_block` and is
    /// falling back to `alloc_block`.
    fn trace_alloc_block_fallback(
        &self,
        core: &BlockCore,
        orig_size: usize,
        p: &AllocParams,
        attempt: &str,
    ) {
        if orig_size < TRACE_MIN_REQUEST_BYTES
            || std::env::var("T4A_CACHING_TRACE").ok().as_deref() != Some("1")
        {
            return;
        }
        eprintln!("{}", self.fallback_trace_line(core, orig_size, p, attempt));
    }
}

impl Segments {
    /// The single line `trace_alloc_block_fallback` prints.
    ///
    /// The free blocks are listed for the whole pool, not only for the request's stream: a
    /// fallback with free blocks in the pool usually means they belong to another stream.
    fn fallback_trace_line(
        &self,
        core: &BlockCore,
        orig_size: usize,
        p: &AllocParams,
        attempt: &str,
    ) -> String {
        let pool = &core.pools[p.pool];
        let mut free: Vec<_> = pool.blocks.values().map(|&id| core.b(id)).collect();
        free.sort_unstable_by_key(|b| (b.stream, std::cmp::Reverse(b.size), b.ptr));
        let pool_name = if p.pool == LARGE { "large" } else { "small" };
        // Every block in a pool belongs to a live expandable segment.
        let list: Vec<String> = free
            .iter()
            .map(|block| {
                let segment = &self.segments[&block.segment];
                format!(
                    "(stream={},size={},off={},seg_base={:#x},seg_size={},expandable=yes)",
                    block.stream,
                    block.size,
                    block.ptr - segment.ptr,
                    segment.ptr,
                    segment.size()
                )
            })
            .collect();
        format!(
            "[t4a-caching-trace] alloc_block req={} rounded={} stream={} pool={} attempt={} nfree={} free=[{}]",
            orig_size,
            p.size,
            p.stream,
            pool_name,
            attempt,
            list.len(),
            list.join(", ")
        )
    }

    /// `release_expandable_segment`.
    fn release_expandable_segment(&mut self, core: &mut BlockCore, block: BlockId) -> Result<()> {
        let segment_id = core.b(block).segment;
        assert_eq!(
            core.b(block).size,
            self.segments[&segment_id].size(),
            "block disagrees with segment"
        );
        assert!(!core.b(block).mapped);
        let segment = self.segments.remove(&segment_id).expect("live segment");
        core.erase_unmapped(block);
        core.remove_block(block);
        segment.destroy(self.driver.as_mut())
    }

    /// `unmap_block`.
    fn unmap_block(&mut self, core: &mut BlockCore, block: BlockId) -> Result<()> {
        let (ptr, size, segment_id) = {
            let b = core.b(block);
            (b.ptr, b.size, b.segment)
        };
        let unmapped = {
            let segment = self.segments.get_mut(&segment_id).expect("live segment");
            segment.unmap(self.driver.as_mut(), SegmentRange { ptr, size })?
        };
        if unmapped.size == 0 {
            return Ok(());
        }
        core.erase_from_blocks(block);
        let (stream, pool, registration_counter, prev, next) = {
            let b = core.b(block);
            (b.stream, b.pool, b.registration_counter, b.prev, b.next)
        };

        let before_size = (unmapped.ptr - ptr) as usize;
        if before_size > 0 {
            // prev? -> before_free -> block
            let mut before = Block::new(stream, before_size, pool, ptr, segment_id);
            before.registration_counter = registration_counter;
            let before = core.new_block(before);
            core.splice(before, prev, Some(block));
            core.insert_into_blocks(before);
        }

        let after_size = size - (before_size + unmapped.size);
        if after_size > 0 {
            // block -> after_free -> next?
            let mut after = Block::new(
                stream,
                after_size,
                pool,
                unmapped.ptr + unmapped.size as u64,
                segment_id,
            );
            after.registration_counter = registration_counter;
            let after = core.new_block(after);
            core.splice(after, Some(block), next);
            core.insert_into_blocks(after);
        }

        {
            let b = core.bm(block);
            b.ptr = unmapped.ptr;
            b.size = unmapped.size;
            b.mapped = false;
        }
        let (prev, next) = (core.b(block).prev, core.b(block).next);
        core.try_merge_blocks(block, prev);
        core.try_merge_blocks(block, next);
        core.insert_unmapped(block);

        core.stats.reserved_bytes -= unmapped.size as u64;
        core.stats.num_device_free += 1;
        Ok(())
    }

    /// `find_expandable_block`: the lowest address in a segment of this stream and pool where
    /// free and unmapped blocks together hold `size`, or a new segment.
    fn find_expandable_block(
        &mut self,
        core: &mut BlockCore,
        stream: u64,
        pool: usize,
        size: usize,
    ) -> Result<Option<BlockId>> {
        if let Some(candidate) = core.find_unmapped_candidate(stream, pool, size) {
            return Ok(Some(candidate));
        }
        let segment_size = if pool == SMALL {
            K_SMALL_BUFFER
        } else {
            LARGE_SEGMENT_SIZE
        };
        let segment = ExpandableSegment::new(self.driver.as_mut(), stream, segment_size)?;
        // A single allocation cannot span expandable segments.
        if segment.size() < size {
            segment.destroy(self.driver.as_mut())?;
            return Ok(None);
        }
        let segment_id = self.next_segment;
        self.next_segment += 1;
        let (ptr, seg_size) = (segment.ptr, segment.size());
        self.segments.insert(segment_id, segment);
        Ok(Some(core.add_segment_block(
            stream, seg_size, pool, ptr, segment_id, false,
        )))
    }

    /// `map_block`.
    fn map_block(&mut self, core: &mut BlockCore, to_map: BlockId, size: usize) -> Result<bool> {
        let (ptr, block_size, segment_id, mapped) = {
            let b = core.b(to_map);
            (b.ptr, b.size, b.segment, b.mapped)
        };
        assert!(!mapped && size <= block_size);
        let mapped_range = {
            let segment = self.segments.get_mut(&segment_id).expect("live segment");
            segment.map(self.driver.as_mut(), SegmentRange { ptr, size })?
        };
        // failed to map the memory
        if mapped_range.size == 0 {
            return Ok(false);
        }
        assert!(mapped_range.ptr == ptr && mapped_range.size >= size);
        core.commit_mapping(to_map, mapped_range.size);
        Ok(true)
    }
}

/// The mutable state of one `DeviceCachingAllocator`: the shared block policy and the CUDA
/// segments behind it.
struct State {
    core: BlockCore,
    backend: Segments,
}

impl State {
    fn new(driver: Box<dyn Driver>) -> Self {
        Self {
            // torch's behaviour: a block whose event recording failed stays out of the cache.
            core: BlockCore::new(false),
            backend: Segments {
                driver,
                segments: HashMap::new(),
                next_segment: 1,
            },
        }
    }

    /// `round_size` with the default `roundup_power2_divisions` (none).
    #[cfg(test)]
    fn round_size(size: usize) -> usize {
        BlockCore::round_size(size).expect("representable size")
    }

    /// `get_pool` for the default pools.
    #[cfg(test)]
    fn get_pool(size: usize) -> usize {
        BlockCore::get_pool(size)
    }

    /// `get_allocation_size`. With expandable segments torch only uses it for the unused
    /// `AllocParams::alloc_size`, so it is kept for the constant checks of the tests.
    #[cfg(test)]
    fn get_allocation_size(size: usize) -> usize {
        if size <= K_SMALL_SIZE {
            K_SMALL_BUFFER
        } else if size < K_MIN_LARGE_ALLOC {
            LARGE_SEGMENT_SIZE
        } else {
            K_ROUND_LARGE * size.div_ceil(K_ROUND_LARGE)
        }
    }

    #[cfg(test)]
    fn fallback_trace_line(&self, orig_size: usize, p: &AllocParams, attempt: &str) -> String {
        self.backend
            .fallback_trace_line(&self.core, orig_size, p, attempt)
    }

    /// `DeviceCachingAllocator::malloc`.
    fn malloc(&mut self, orig_size: usize, stream: u64) -> Result<u64> {
        t4a_caching_core::malloc(&mut self.core, &mut self.backend, orig_size, stream)
    }

    /// `release_cached_blocks` for the default pools.
    fn release_cached_blocks(&mut self) -> Result<()> {
        t4a_caching_core::release_cached_blocks(&mut self.core, &mut self.backend)
    }

    /// `free_locked` (after `NativeCachingAllocator::free` looked the block up).
    fn free_locked(&mut self, block: BlockId) -> Result<()> {
        self.core.free_locked(self.backend.driver.as_mut(), block)
    }

    fn snapshot(&self) -> CachingAllocatorStats {
        let c = self.core.stats;
        CachingAllocatorStats {
            allocated_bytes: c.allocated_bytes,
            reserved_bytes: c.reserved_bytes,
            active_bytes: c.active_bytes,
            segments: self.backend.segments.len(),
            num_alloc_retries: c.num_alloc_retries,
            num_ooms: c.num_ooms,
            num_sync_all_streams: c.num_sync_all_streams,
            num_device_alloc: c.num_device_alloc,
            num_device_free: c.num_device_free,
        }
    }
}

/// A port of PyTorch's CUDA caching allocator for one device, with expandable segments.
///
/// Share one instance between the runtimes of a device through
/// [`crate::Runtime::open_with_allocator`]; each runtime's stream gets its own blocks and
/// segments, exactly as each torch stream does.
pub struct CachingAllocator {
    holder: Option<Arc<ContextHolder>>,
    state: Mutex<State>,
}

impl std::fmt::Debug for CachingAllocator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachingAllocator")
            .field("stats", &self.stats())
            .finish()
    }
}

impl CachingAllocator {
    /// Create the caching allocator for device `ordinal`.
    ///
    /// # Errors
    ///
    /// [`Error::DriverUnavailable`], [`Error::InvalidDevice`], [`Error::Unsupported`] when the
    /// device lacks virtual memory management or a driver symbol, and [`Error::Driver`].
    pub fn new(ordinal: usize) -> Result<Arc<Self>> {
        let holder = ContextHolder::open(ordinal)?;
        let driver = {
            let _scope = holder.activate()?;
            CudaDriver::open(&holder)?
        };
        Ok(Arc::new(Self {
            holder: Some(holder),
            state: Mutex::new(State::new(Box::new(driver))),
        }))
    }

    #[cfg(test)]
    pub(crate) fn with_driver(driver: Box<dyn Driver>) -> Self {
        Self {
            holder: None,
            state: Mutex::new(State::new(driver)),
        }
    }

    fn scope(&self) -> Result<Option<CtxScope>> {
        self.holder.as_ref().map(|h| h.activate()).transpose()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Allocate `bytes` for use on `stream` (`DeviceCachingAllocator::malloc`).
    ///
    /// The pointer is a multiple of 512 bytes ([`K_MIN_BLOCK_SIZE`]).
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] after the cache was released and the retry failed, and
    /// [`Error::Driver`] for any other driver failure.
    pub fn malloc(&self, bytes: usize, stream: u64) -> Result<u64> {
        let _scope = self.scope()?;
        self.lock().malloc(bytes, stream)
    }

    /// Return the block at `ptr` to the cache (`NativeCachingAllocator::free` / `free_locked`).
    ///
    /// The block is reusable on its allocation stream at once and, when other streams were
    /// recorded for it, after events recorded on them now have completed.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for a pointer this allocator did not hand out, and
    /// [`Error::Driver`] when an event cannot be recorded; the block then stays out of the cache.
    pub fn free_ptr(&self, ptr: u64) -> Result<()> {
        let _scope = self.scope()?;
        let mut state = self.lock();
        let Some(block) = state.core.allocated_blocks.remove(&ptr) else {
            return Err(Error::invalid("invalid device pointer"));
        };
        state.free_locked(block)
    }

    /// Mark the block at `ptr` as used by work on `stream` (`recordStream`).
    ///
    /// When the block is freed, an event is recorded on `stream` and the block is reused only
    /// after that event completed. Uses on the allocation stream are ignored.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for a pointer that is not a live allocation of this allocator.
    pub fn record_stream(&self, ptr: u64, stream: u64) -> Result<()> {
        let mut state = self.lock();
        let Some(&block) = state.core.allocated_blocks.get(&ptr) else {
            return Err(Error::invalid("invalid device pointer"));
        };
        state.core.record_stream(block, stream);
        Ok(())
    }

    /// Release every cached block to the driver (`emptyCache` / `release_cached_blocks`).
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] when an event, a stream synchronisation or an unmap fails.
    pub fn empty_cache(&self) -> Result<()> {
        let _scope = self.scope()?;
        self.lock().release_cached_blocks()
    }

    /// Counters of this allocator.
    pub fn stats(&self) -> CachingAllocatorStats {
        self.lock().snapshot()
    }
}

// SAFETY: every pointer `allocate` returns lies in a mapped page of a segment owned by this
// allocator, is covered by exactly one allocated block, and is a multiple of 512 bytes; larger
// alignments are refused. A block is handed to `stream` only when it belongs to that stream and
// every recorded use on another stream completed.
unsafe impl DeviceAllocator for CachingAllocator {
    fn allocate(&self, bytes: usize, alignment: usize, stream: u64) -> Result<u64> {
        if alignment > K_MIN_BLOCK_SIZE {
            return Err(Error::unsupported(format!(
                "the caching allocator aligns blocks to {K_MIN_BLOCK_SIZE} bytes; \
                 {alignment} was requested"
            )));
        }
        self.malloc(bytes, stream)
    }

    fn free(&self, ptr: u64, _bytes: usize, _stream: u64) {
        // A failure leaves the block outside the cache: it is never reused, never unmapped.
        let _ = self.free_ptr(ptr);
    }

    fn usage(&self) -> (u64, u64) {
        let stats = self.stats();
        (stats.allocated_bytes, stats.reserved_bytes)
    }

    /// Calls [`CachingAllocator::empty_cache`], unmapping the cached free pages of *every* stream
    /// of a shared allocator and calling `cuStreamSynchronize` on those other runtimes' streams
    /// before unmapping (see `ExpandableSegment::unmap_handles`).
    ///
    /// One runtime's teardown therefore host-blocks the streams of other runtimes sharing this
    /// allocator, while still-live allocations remain mapped. This is intended so no segment
    /// outlives a stream its domain is about to destroy.
    fn close(&self) {
        // The domain destroys its stream next; segments synchronise their stream when they
        // unmap, so none may outlive it.
        let _ = self.empty_cache();
    }
}

impl Drop for CachingAllocator {
    fn drop(&mut self) {
        let _scope = self.scope();
        let state = self.state.get_mut().unwrap_or_else(|p| p.into_inner());
        let _ = state.release_cached_blocks();
        let events = std::mem::take(&mut state.core.event_pool);
        for event in events {
            state.backend.driver.event_destroy(event);
        }
    }
}

#[cfg(test)]
mod tests;
