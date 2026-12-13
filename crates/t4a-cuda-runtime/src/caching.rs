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

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::io::Write;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::result as drv;
use cudarc::driver::sys;

use crate::allocator::DeviceAllocator;
use crate::context::{ContextHolder, CtxScope};
use crate::error::{Error, Result};

// c10/core/AllocatorConfig.h
/// "small" allocations are packed in 2 MiB blocks (`kSmallBuffer`).
pub const K_SMALL_BUFFER: usize = 2_097_152;
/// All sizes are rounded to at least 512 bytes (`kMinBlockSize`).
pub const K_MIN_BLOCK_SIZE: usize = 512;
/// Largest "small" allocation is 1 MiB (`kSmallSize`).
pub const K_SMALL_SIZE: usize = 1_048_576;
/// Allocations between 1 and 10 MiB may use `large_segment_size` (`kMinLargeAlloc`).
pub const K_MIN_LARGE_ALLOC: usize = 10_485_760;
/// Round up large allocations to 2 MiB (`kRoundLarge`).
pub const K_ROUND_LARGE: usize = 2_097_152;
/// `AcceleratorAllocatorConfig::large_segment_size_` default: 20 MiB.
pub const LARGE_SEGMENT_SIZE: usize = 20_971_520;
/// `AcceleratorAllocatorConfig::max_split_size_` default: unlimited.
const MAX_SPLIT_SIZE: usize = usize::MAX;
/// `AcceleratorAllocatorConfig::max_non_split_rounding_size_` default: 20 MiB. Only read when a
/// request is at least `MAX_SPLIT_SIZE`, which the default never is.
const MAX_NON_SPLIT_ROUNDING_SIZE: usize = 20_971_520;
/// Minimum rounded request size traced when `T4A_CACHING_TRACE=1` (8 GiB).
const TRACE_MIN_ROUNDED_BYTES: usize = 8 * 1024 * 1024 * 1024;
/// Preallocated free-block capacity per traced `malloc` call so no heap allocation happens while
/// the allocator mutex is held.
const TRACE_INITIAL_BLOCK_CAP: usize = 1024;

static TRACE_ENABLED: OnceLock<bool> = OnceLock::new();

fn trace_enabled() -> bool {
    *TRACE_ENABLED.get_or_init(|| std::env::var_os("T4A_CACHING_TRACE").is_some_and(|v| v == "1"))
}

#[derive(Clone, Copy)]
struct TraceHeader {
    retry: bool,
    request_bytes: usize,
    rounded_bytes: usize,
    stream: u64,
    pool: usize,
    allocated_bytes: u64,
    reserved_bytes: u64,
    segments: usize,
    live_blocks: usize,
    live_blocks_ge_8gib: usize,
    active_blocks: usize,
    active_blocks_ge_8gib: usize,
    free_blocks: usize,
    block_start: usize,
    block_end: usize,
    truncated_blocks: usize,
}

#[derive(Clone, Copy)]
struct TraceBlock {
    size: usize,
    offset: u64,
    segment_base: u64,
    segment_total_size: usize,
    expandable: bool,
    unmapped_next: usize,
    in_use: bool,
    stream: u64,
}

struct TraceBuffer {
    headers: [Option<TraceHeader>; 2],
    header_count: usize,
    blocks: Vec<TraceBlock>,
}

impl TraceBuffer {
    fn with_capacity(block_cap: usize) -> Self {
        Self {
            headers: [None, None],
            header_count: 0,
            blocks: Vec::with_capacity(block_cap),
        }
    }

    fn is_empty(&self) -> bool {
        self.header_count == 0
    }

    fn write_to<W: Write>(&self, out: &mut W) -> std::io::Result<()> {
        for header in self.headers[..self.header_count].iter().flatten() {
            let pool_name = if header.pool == SMALL {
                "small"
            } else {
                "large"
            };
            writeln!(
                out,
                "[t4a-caching-trace] alloc_block retry={} request_bytes={} rounded_bytes={} \
                 stream={:#x} pool={} allocated_bytes={} reserved_bytes={} segments={} \
                 live_blocks={} live_blocks_ge_8gib={} active_blocks={} \
                 active_blocks_ge_8gib={} free_blocks={}",
                header.retry,
                header.request_bytes,
                header.rounded_bytes,
                header.stream,
                pool_name,
                header.allocated_bytes,
                header.reserved_bytes,
                header.segments,
                header.live_blocks,
                header.live_blocks_ge_8gib,
                header.active_blocks,
                header.active_blocks_ge_8gib,
                header.free_blocks,
            )?;
            for block in &self.blocks[header.block_start..header.block_end] {
                writeln!(
                    out,
                    "  free_block size={} offset={} segment_base={:#x} \
                     segment_total_size={} expandable={} unmapped_next={} in_use={} \
                     stream={:#x}",
                    block.size,
                    block.offset,
                    block.segment_base,
                    block.segment_total_size,
                    block.expandable,
                    block.unmapped_next,
                    block.in_use,
                    block.stream,
                )?;
            }
            if header.truncated_blocks > 0 {
                writeln!(
                    out,
                    "  free_block_truncated count={}",
                    header.truncated_blocks,
                )?;
            }
        }
        Ok(())
    }

    fn write_to_stderr(&self) {
        if self.is_empty() {
            return;
        }
        let mut err = std::io::stderr().lock();
        let _ = self.write_to(&mut err);
    }
}

/// `registration_counter_global` (process-wide, starts at -1).
static REGISTRATION_COUNTER_GLOBAL: AtomicI64 = AtomicI64::new(-1);

fn next_registration_counter() -> i64 {
    REGISTRATION_COUNTER_GLOBAL.fetch_add(1, Ordering::Relaxed) + 1
}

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

type BlockId = u64;
type SegmentId = u64;

/// `BlockPool`: index 0 is `small_blocks`, index 1 is `large_blocks`.
const SMALL: usize = 0;
const LARGE: usize = 1;

/// Key of `BlockComparatorSizeCounterAddress`: (stream, size, registration_counter, ptr).
type SizeKey = (u64, usize, i64, u64);
/// Key of `BlockComparatorAddress`: (stream, ptr).
type AddrKey = (u64, u64);

#[derive(Default)]
struct BlockPool {
    /// `BlockPool::blocks`: free, mapped blocks.
    blocks: BTreeMap<SizeKey, BlockId>,
    /// `BlockPool::unmapped`: virtual ranges of expandable segments without physical pages.
    unmapped: BTreeMap<AddrKey, BlockId>,
}

/// `Block`.
struct Block {
    stream: u64,
    stream_uses: BTreeSet<u64>,
    registration_counter: i64,
    size: usize,
    requested_size: usize,
    pool: usize,
    ptr: u64,
    allocated: bool,
    mapped: bool,
    prev: Option<BlockId>,
    next: Option<BlockId>,
    event_count: usize,
    segment: SegmentId,
}

impl Block {
    fn new(stream: u64, size: usize, pool: usize, ptr: u64, segment: SegmentId) -> Self {
        Self {
            stream,
            stream_uses: BTreeSet::new(),
            registration_counter: -1,
            size,
            requested_size: 0,
            pool,
            ptr,
            allocated: false,
            mapped: true,
            prev: None,
            next: None,
            event_count: 0,
            segment,
        }
    }

    fn is_split(&self) -> bool {
        self.prev.is_some() || self.next.is_some()
    }

    fn size_key(&self) -> SizeKey {
        (self.stream, self.size, self.registration_counter, self.ptr)
    }

    fn addr_key(&self) -> AddrKey {
        (self.stream, self.ptr)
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

/// `AllocParams`.
struct AllocParams {
    stream: u64,
    size: usize,
    pool: usize,
    #[allow(dead_code)]
    alloc_size: usize,
    block: Option<BlockId>,
}

/// The mutable state of one `DeviceCachingAllocator`.
struct State {
    driver: Box<dyn Driver>,
    blocks: HashMap<BlockId, Block>,
    next_block: BlockId,
    pools: [BlockPool; 2],
    /// `expandable_segments_`.
    segments: HashMap<SegmentId, ExpandableSegment>,
    next_segment: SegmentId,
    /// `NativeCachingAllocator::allocated_blocks`.
    allocated_blocks: HashMap<u64, BlockId>,
    /// `active_blocks`.
    active_blocks: HashSet<BlockId>,
    /// `cuda_events`: per stream, the (event, block) pairs in record order.
    cuda_events: BTreeMap<u64, VecDeque<(u64, BlockId)>>,
    /// `EventPool`: idle events for reuse.
    event_pool: Vec<u64>,
    // Torch also keeps `total_allocated_memory` for memory-fraction / GC limits (D2, not ported);
    // `stats.reserved_bytes` tracks the same total.
    stats: CachingAllocatorStats,
}

impl State {
    fn new(driver: Box<dyn Driver>) -> Self {
        Self {
            driver,
            blocks: HashMap::new(),
            next_block: 1,
            pools: [BlockPool::default(), BlockPool::default()],
            segments: HashMap::new(),
            next_segment: 1,
            allocated_blocks: HashMap::new(),
            active_blocks: HashSet::new(),
            cuda_events: BTreeMap::new(),
            event_pool: Vec::new(),
            stats: CachingAllocatorStats::default(),
        }
    }

    fn b(&self, id: BlockId) -> &Block {
        &self.blocks[&id]
    }

    fn bm(&mut self, id: BlockId) -> &mut Block {
        self.blocks.get_mut(&id).expect("live block")
    }

    fn new_block(&mut self, block: Block) -> BlockId {
        let id = self.next_block;
        self.next_block += 1;
        self.blocks.insert(id, block);
        id
    }

    /// `BlockPool::insert_into_blocks`.
    fn insert_into_blocks(&mut self, id: BlockId) {
        let (pool, key) = {
            let b = self.b(id);
            (b.pool, b.size_key())
        };
        let inserted = self.pools[pool].blocks.insert(key, id).is_none();
        assert!(inserted);
    }

    /// `BlockPool::erase_from_blocks`.
    fn erase_from_blocks(&mut self, id: BlockId) -> bool {
        let (pool, key) = {
            let b = self.b(id);
            (b.pool, b.size_key())
        };
        self.pools[pool].blocks.remove(&key).is_some()
    }

    fn insert_unmapped(&mut self, id: BlockId) {
        let (pool, key) = {
            let b = self.b(id);
            (b.pool, b.addr_key())
        };
        self.pools[pool].unmapped.insert(key, id);
    }

    fn erase_unmapped(&mut self, id: BlockId) -> bool {
        let (pool, key) = {
            let b = self.b(id);
            (b.pool, b.addr_key())
        };
        self.pools[pool].unmapped.remove(&key).is_some()
    }

    /// `Block::splice`.
    fn splice(&mut self, id: BlockId, before: Option<BlockId>, after: Option<BlockId>) {
        if let Some(before) = before {
            assert_eq!(self.b(before).next, after);
            self.bm(before).next = Some(id);
        }
        self.bm(id).prev = before;
        if let Some(after) = after {
            assert_eq!(self.b(after).prev, before);
            self.bm(after).prev = Some(id);
        }
        self.bm(id).next = after;
    }

    /// `round_size` with the default `roundup_power2_divisions` (none).
    fn round_size(size: usize) -> usize {
        if size < K_MIN_BLOCK_SIZE {
            K_MIN_BLOCK_SIZE
        } else {
            K_MIN_BLOCK_SIZE * size.div_ceil(K_MIN_BLOCK_SIZE)
        }
    }

    /// `get_pool` for the default pools.
    fn get_pool(size: usize) -> usize {
        if size <= K_SMALL_SIZE {
            SMALL
        } else {
            LARGE
        }
    }

    /// `get_allocation_size`.
    fn get_allocation_size(size: usize) -> usize {
        if size <= K_SMALL_SIZE {
            K_SMALL_BUFFER
        } else if size < K_MIN_LARGE_ALLOC {
            LARGE_SEGMENT_SIZE
        } else {
            K_ROUND_LARGE * size.div_ceil(K_ROUND_LARGE)
        }
    }

    /// `should_split` with expandable segments active.
    fn should_split(&self, block: BlockId, size: usize) -> bool {
        let remaining = self.b(block).size - size;
        remaining >= K_MIN_BLOCK_SIZE
    }

    /// `DeviceCachingAllocator::malloc`.
    fn malloc(
        &mut self,
        orig_size: usize,
        stream: u64,
        mut trace: Option<&mut TraceBuffer>,
    ) -> Result<u64> {
        // prepare_for_malloc (no active captures).
        self.process_events()?;

        let size = Self::round_size(orig_size);
        let pool = Self::get_pool(size);
        let alloc_size = Self::get_allocation_size(size);
        let mut params = AllocParams {
            stream,
            size,
            pool,
            alloc_size,
            block: None,
        };

        // First, try to get a block from the existing pool.
        let mut block_found = self.get_free_block(&mut params);

        // Can't reuse an existing block; try to get a new one.
        if !block_found {
            block_found = self.alloc_block(&mut params, false, orig_size, trace.as_deref_mut())?;
            if !block_found {
                // Free enough available cached blocks to satisfy alloc and retry.
                if self.release_available_cached_blocks(&params) {
                    block_found =
                        self.alloc_block(&mut params, false, orig_size, trace.as_deref_mut())?;
                }
                // Free all non-split cached blocks and retry alloc.
                if !block_found {
                    self.release_cached_blocks()?;
                    block_found = self.alloc_block(&mut params, true, orig_size, trace)?;
                }
            }
        }

        if !block_found {
            self.stats.num_ooms += 1;
            return Err(Error::OutOfMemory { bytes: orig_size });
        }

        let block = params.block.expect("found");
        let split_remainder = self.should_split(block, params.size);
        let block = self.alloc_found_block(&params, orig_size, split_remainder);
        let ptr = self.b(block).ptr;
        self.allocated_blocks.insert(ptr, block);
        Ok(ptr)
    }

    /// `alloc_found_block`.
    fn alloc_found_block(
        &mut self,
        params: &AllocParams,
        orig_size: usize,
        split_remainder: bool,
    ) -> BlockId {
        let size = params.size;
        let mut block = params.block.expect("found");
        if split_remainder {
            let remaining = block;
            let (ptr, segment, registration_counter, prev) = {
                let r = self.b(remaining);
                (r.ptr, r.segment, r.registration_counter, r.prev)
            };
            let mut new = Block::new(params.stream, size, params.pool, ptr, segment);
            new.registration_counter = registration_counter;
            new.prev = prev;
            new.next = Some(remaining);
            block = self.new_block(new);
            if let Some(prev) = prev {
                self.bm(prev).next = Some(block);
            }
            let r = self.bm(remaining);
            r.prev = Some(block);
            r.ptr += size as u64;
            r.size -= size;
            self.insert_into_blocks(remaining);
        }
        let b = self.bm(block);
        b.allocated = true;
        b.requested_size = orig_size;
        let block_size = b.size as u64;
        let inserted = self.active_blocks.insert(block);
        debug_assert!(inserted);
        self.stats.allocated_bytes += block_size;
        self.stats.active_bytes += block_size;
        block
    }

    /// `get_free_block`.
    // torch's `max_split_size` checks are kept verbatim over the default (unlimited) constant.
    #[allow(clippy::absurd_extreme_comparisons)]
    fn get_free_block(&mut self, p: &mut AllocParams) -> bool {
        let search_key: SizeKey = (p.stream, p.size, -1, 0);
        let chosen = {
            let pool = &self.pools[p.pool];
            let mut it = pool.blocks.range(search_key..);
            let Some((&key, &first)) = it.next() else {
                return false;
            };
            if key.0 != p.stream {
                return false;
            }
            // Expandable segments are active: for best fit a block counts with the unmapped
            // range after it, the size it can expand to.
            let expandable_size = |id: BlockId| {
                let b = &self.blocks[&id];
                b.size
                    + match b.next {
                        Some(n) if !self.blocks[&n].mapped => self.blocks[&n].size,
                        _ => 0,
                    }
            };
            let mut cur = first;
            for (&next_key, &next) in it {
                if next_key.0 != p.stream || expandable_size(next) >= expandable_size(cur) {
                    break;
                }
                cur = next;
            }
            cur
        };
        let size = self.b(chosen).size;
        // Do not return an oversized block for a large request.
        if p.size < MAX_SPLIT_SIZE && size >= MAX_SPLIT_SIZE {
            return false;
        }
        // Allow oversized block size to be rounded up but within a limit.
        if p.size >= MAX_SPLIT_SIZE && size >= p.size.saturating_add(MAX_NON_SPLIT_ROUNDING_SIZE) {
            return false;
        }
        p.block = Some(chosen);
        self.erase_from_blocks(chosen);
        true
    }

    fn record_alloc_block_trace(
        &self,
        orig_size: usize,
        p: &AllocParams,
        is_retry: bool,
        trace: &mut TraceBuffer,
    ) {
        if p.size < TRACE_MIN_ROUNDED_BYTES || trace.header_count >= trace.headers.len() {
            return;
        }
        let live_blocks_ge_8gib = self
            .allocated_blocks
            .values()
            .filter(|&&id| self.b(id).size >= TRACE_MIN_ROUNDED_BYTES)
            .count();
        let active_blocks_ge_8gib = self
            .active_blocks
            .iter()
            .filter(|&&id| self.b(id).size >= TRACE_MIN_ROUNDED_BYTES)
            .count();
        let pool = &self.pools[p.pool];
        let block_start = trace.blocks.len();
        let mut truncated_blocks = 0usize;
        for &id in pool.blocks.values() {
            if trace.blocks.len() < trace.blocks.capacity() {
                let b = self.b(id);
                let seg = &self.segments[&b.segment];
                let unmapped_next = match b.next {
                    Some(next_id) if !self.b(next_id).mapped => self.b(next_id).size,
                    _ => 0,
                };
                trace.blocks.push(TraceBlock {
                    size: b.size,
                    offset: b.ptr - seg.ptr,
                    segment_base: seg.ptr,
                    segment_total_size: seg.size(),
                    expandable: true,
                    unmapped_next,
                    in_use: b.allocated,
                    stream: b.stream,
                });
            } else {
                truncated_blocks += 1;
            }
        }
        let block_end = trace.blocks.len();
        trace.headers[trace.header_count] = Some(TraceHeader {
            retry: is_retry,
            request_bytes: orig_size,
            rounded_bytes: p.size,
            stream: p.stream,
            pool: p.pool,
            allocated_bytes: self.stats.allocated_bytes,
            reserved_bytes: self.stats.reserved_bytes,
            segments: self.segments.len(),
            live_blocks: self.allocated_blocks.len(),
            live_blocks_ge_8gib,
            active_blocks: self.active_blocks.len(),
            active_blocks_ge_8gib,
            free_blocks: pool.blocks.len(),
            block_start,
            block_end,
            truncated_blocks,
        });
        trace.header_count += 1;
    }

    /// `alloc_block` with expandable segments active.
    fn alloc_block(
        &mut self,
        p: &mut AllocParams,
        is_retry: bool,
        orig_size: usize,
        trace: Option<&mut TraceBuffer>,
    ) -> Result<bool> {
        if is_retry {
            self.stats.num_alloc_retries += 1;
        }
        if let Some(trace) = trace {
            self.record_alloc_block_trace(orig_size, p, is_retry, trace);
        }
        p.block = self.try_allocate_expandable_block(p.stream, p.pool, p.size)?;
        Ok(p.block.is_some())
    }

    /// `release_available_cached_blocks`. With the default `max_split_size` (unlimited) torch
    /// returns at once; every other branch only releases non-expandable segments.
    fn release_available_cached_blocks(&mut self, _p: &AllocParams) -> bool {
        if MAX_SPLIT_SIZE == usize::MAX {
            return false;
        }
        unreachable!("max_split_size is fixed at its default")
    }

    /// `release_cached_blocks` for the default pools.
    fn release_cached_blocks(&mut self) -> Result<()> {
        // First ensure that all blocks that can't currently be allocated due to outstanding
        // events are returned to the pool.
        self.synchronize_and_free_events()?;
        // Free all non-split cached blocks to system allocator.
        self.release_blocks(LARGE)?;
        self.release_blocks(SMALL)
    }

    /// `release_blocks`: every cached block is in an expandable segment.
    fn release_blocks(&mut self, pool: usize) -> Result<()> {
        let to_unmap: Vec<BlockId> = self.pools[pool].blocks.values().copied().collect();
        for block in to_unmap {
            self.unmap_block(block)?;
            let b = self.b(block);
            if b.prev.is_none() && b.next.is_none() {
                self.release_expandable_segment(block)?;
            }
        }
        Ok(())
    }

    /// `release_expandable_segment`.
    fn release_expandable_segment(&mut self, block: BlockId) -> Result<()> {
        let segment_id = self.b(block).segment;
        assert_eq!(
            self.b(block).size,
            self.segments[&segment_id].size(),
            "block disagrees with segment"
        );
        assert!(!self.b(block).mapped);
        let segment = self.segments.remove(&segment_id).expect("live segment");
        self.erase_unmapped(block);
        self.blocks.remove(&block);
        self.stats.segments = self.segments.len();
        segment.destroy(self.driver.as_mut())
    }

    /// `unmap_block`.
    fn unmap_block(&mut self, block: BlockId) -> Result<()> {
        let (ptr, size, segment_id) = {
            let b = self.b(block);
            (b.ptr, b.size, b.segment)
        };
        let unmapped = {
            let segment = self.segments.get_mut(&segment_id).expect("live segment");
            segment.unmap(self.driver.as_mut(), SegmentRange { ptr, size })?
        };
        if unmapped.size == 0 {
            return Ok(());
        }
        self.erase_from_blocks(block);
        let (stream, pool, registration_counter, prev, next) = {
            let b = self.b(block);
            (b.stream, b.pool, b.registration_counter, b.prev, b.next)
        };

        let before_size = (unmapped.ptr - ptr) as usize;
        if before_size > 0 {
            // prev? -> before_free -> block
            let mut before = Block::new(stream, before_size, pool, ptr, segment_id);
            before.registration_counter = registration_counter;
            let before = self.new_block(before);
            self.splice(before, prev, Some(block));
            self.insert_into_blocks(before);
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
            let after = self.new_block(after);
            self.splice(after, Some(block), next);
            self.insert_into_blocks(after);
        }

        {
            let b = self.bm(block);
            b.ptr = unmapped.ptr;
            b.size = unmapped.size;
            b.mapped = false;
        }
        let (prev, next) = (self.b(block).prev, self.b(block).next);
        self.try_merge_blocks(block, prev);
        self.try_merge_blocks(block, next);
        self.insert_unmapped(block);

        self.stats.reserved_bytes -= unmapped.size as u64;
        self.stats.num_device_free += 1;
        Ok(())
    }

    /// `find_expandable_block`: the lowest address in a segment of this stream and pool where
    /// free and unmapped blocks together hold `size`, or a new segment.
    fn find_expandable_block(
        &mut self,
        stream: u64,
        pool: usize,
        size: usize,
    ) -> Result<Option<BlockId>> {
        let allocatable = |s: &Self, b: Option<BlockId>| match b {
            Some(id) => {
                let b = s.b(id);
                !b.allocated && b.event_count == 0 && b.stream_uses.is_empty()
            }
            None => false,
        };
        let has_available_address_space = |s: &Self, mut b: Option<BlockId>| {
            let mut bytes = 0;
            while bytes < size && allocatable(s, b) {
                let id = b.expect("allocatable");
                bytes += s.b(id).size;
                b = s.b(id).next;
            }
            bytes >= size
        };
        let candidates: Vec<BlockId> = self.pools[pool]
            .unmapped
            .range((stream, 0)..)
            .take_while(|(key, _)| key.0 == stream)
            .map(|(_, &id)| id)
            .collect();
        for c in candidates {
            let mut c = c;
            // We found the lowest address of an unmapped segment, but there might be a free
            // segment we can also use right before it.
            let prev = self.b(c).prev;
            if allocatable(self, prev) {
                c = prev.expect("allocatable");
            }
            if has_available_address_space(self, Some(c)) {
                return Ok(Some(c));
            }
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
        let mut candidate = Block::new(stream, segment.size(), pool, segment.ptr, segment_id);
        candidate.mapped = false;
        candidate.registration_counter = next_registration_counter();
        self.segments.insert(segment_id, segment);
        self.stats.segments = self.segments.len();
        let candidate = self.new_block(candidate);
        self.insert_unmapped(candidate);
        Ok(Some(candidate))
    }

    /// `map_block`.
    fn map_block(&mut self, to_map: BlockId, size: usize) -> Result<bool> {
        let (ptr, block_size, segment_id, mapped) = {
            let b = self.b(to_map);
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

        self.erase_unmapped(to_map);
        self.bm(to_map).mapped = true;

        if mapped_range.size < block_size {
            // to_map -> remaining -> to_map->next(?)
            let (stream, pool, registration_counter, next) = {
                let b = self.b(to_map);
                (b.stream, b.pool, b.registration_counter, b.next)
            };
            let mut remaining = Block::new(
                stream,
                block_size - mapped_range.size,
                pool,
                ptr + mapped_range.size as u64,
                segment_id,
            );
            remaining.mapped = false;
            remaining.registration_counter = registration_counter;
            let remaining = self.new_block(remaining);
            self.splice(remaining, Some(to_map), next);
            self.insert_unmapped(remaining);
            self.bm(to_map).size = mapped_range.size;
        }

        let prev = self.b(to_map).prev;
        self.try_merge_blocks(to_map, prev);
        let next = self.b(to_map).next;
        self.try_merge_blocks(to_map, next);

        self.insert_into_blocks(to_map);

        self.stats.reserved_bytes += mapped_range.size as u64;
        self.stats.num_device_alloc += 1;
        Ok(true)
    }

    /// `try_allocate_expandable_block`.
    fn try_allocate_expandable_block(
        &mut self,
        stream: u64,
        pool: usize,
        size: usize,
    ) -> Result<Option<BlockId>> {
        let Some(mut candidate) = self.find_expandable_block(stream, pool, size)? else {
            return Ok(None);
        };
        // Candidate is now a list of free/unmapped blocks with at least `size` room:
        // unmapped -> null | unmapped -> free -> * | free -> unmapped -> *
        if !self.b(candidate).mapped {
            let to_map = self.b(candidate).size.min(size);
            if !self.map_block(candidate, to_map)? {
                return Ok(None);
            }
        }
        assert!(self.b(candidate).mapped);

        while self.b(candidate).size < size {
            // invariant: free -> unmapped -> *
            // map_block will map some of unmapped and merge with free
            let remaining = size - self.b(candidate).size;
            let new_candidate = self.b(candidate).next.expect("unmapped successor");
            let to_map = remaining.min(self.b(new_candidate).size);
            if !self.map_block(new_candidate, to_map)? {
                return Ok(None);
            }
            candidate = new_candidate;
        }
        self.erase_from_blocks(candidate);
        Ok(Some(candidate))
    }

    /// `free_locked` (after `NativeCachingAllocator::free` looked the block up).
    fn free_locked(&mut self, block: BlockId) -> Result<()> {
        let size = {
            let b = self.bm(block);
            b.allocated = false;
            b.size as u64
        };
        self.stats.allocated_bytes -= size;
        // If the block has been used on more than one stream, handle accordingly.
        if !self.b(block).stream_uses.is_empty() {
            self.insert_events(block)
        } else {
            self.free_block(block);
            Ok(())
        }
    }

    /// `free_block`: move a block into its pool of cached free blocks.
    fn free_block(&mut self, block: BlockId) {
        {
            let b = self.b(block);
            assert!(!b.allocated && b.event_count == 0 && b.stream_uses.is_empty());
        }
        let original_block_size = self.b(block).size as u64;
        for candidate in [self.b(block).prev, self.b(block).next] {
            self.try_merge_blocks(block, candidate);
        }
        self.active_blocks.remove(&block);
        self.insert_into_blocks(block);
        self.stats.active_bytes -= original_block_size;
    }

    /// `try_merge_blocks`: combine previously split blocks; returns the subsumed size or 0.
    fn try_merge_blocks(&mut self, dst: BlockId, src: Option<BlockId>) -> usize {
        let Some(src) = src else {
            return 0;
        };
        {
            let s = self.b(src);
            if s.allocated
                || s.event_count > 0
                || !s.stream_uses.is_empty()
                || self.b(dst).mapped != s.mapped
            {
                return 0;
            }
        }
        assert!(self.b(dst).is_split() && self.b(src).is_split());

        let (src_ptr, src_prev, src_next, subsumed_size, src_mapped) = {
            let s = self.b(src);
            (s.ptr, s.prev, s.next, s.size, s.mapped)
        };
        let erased = if src_mapped {
            self.erase_from_blocks(src)
        } else {
            self.erase_unmapped(src)
        };
        debug_assert!(erased);
        if self.b(dst).prev == Some(src) {
            // [src dst]
            let d = self.bm(dst);
            d.ptr = src_ptr;
            d.prev = src_prev;
            if let Some(prev) = src_prev {
                self.bm(prev).next = Some(dst);
            }
        } else {
            // [dst src]
            self.bm(dst).next = src_next;
            if let Some(next) = src_next {
                self.bm(next).prev = Some(dst);
            }
        }
        self.bm(dst).size += subsumed_size;
        self.blocks.remove(&src);
        subsumed_size
    }

    /// `recordStream`.
    fn record_stream(&mut self, block: BlockId, stream: u64) {
        let b = self.bm(block);
        if stream == b.stream {
            // Ignore uses on the allocation stream, since those don't require any special
            // synchronization.
            return;
        }
        b.stream_uses.insert(stream);
    }

    /// `EventPool::get`.
    fn get_event(&mut self) -> Result<u64> {
        match self.event_pool.pop() {
            Some(event) => Ok(event),
            None => self.driver.event_create(),
        }
    }

    /// `insert_events`: record an event on every stream that used the block.
    fn insert_events(&mut self, block: BlockId) -> Result<()> {
        let streams = std::mem::take(&mut self.bm(block).stream_uses);
        for stream in streams {
            let event = self.get_event()?;
            if let Err(error) = self.driver.event_record(event, stream) {
                self.event_pool.push(event);
                return Err(error);
            }
            self.bm(block).event_count += 1;
            self.cuda_events
                .entry(stream)
                .or_default()
                .push_back((event, block));
        }
        Ok(())
    }

    /// `process_events`: retire completed events, per stream in record order.
    fn process_events(&mut self) -> Result<()> {
        let streams: Vec<u64> = self.cuda_events.keys().copied().collect();
        for stream in streams {
            while let Some(&(event, block)) = self.cuda_events.get(&stream).and_then(|q| q.front())
            {
                if !self.driver.event_query(event)? {
                    break;
                }
                self.retire_event(stream, event, block);
            }
            if self.cuda_events.get(&stream).is_some_and(|q| q.is_empty()) {
                self.cuda_events.remove(&stream);
            }
        }
        Ok(())
    }

    fn retire_event(&mut self, stream: u64, event: u64, block: BlockId) {
        self.cuda_events
            .get_mut(&stream)
            .expect("queue")
            .pop_front();
        self.event_pool.push(event);
        let b = self.bm(block);
        b.event_count -= 1;
        if b.event_count == 0 {
            self.free_block(block);
        }
    }

    /// `synchronize_and_free_events`.
    fn synchronize_and_free_events(&mut self) -> Result<()> {
        self.stats.num_sync_all_streams += 1;
        let streams: Vec<u64> = self.cuda_events.keys().copied().collect();
        for stream in streams {
            while let Some(&(event, block)) = self.cuda_events.get(&stream).and_then(|q| q.front())
            {
                self.driver.event_synchronize(event)?;
                self.retire_event(stream, event, block);
            }
            self.cuda_events.remove(&stream);
        }
        Ok(())
    }

    fn snapshot(&self) -> CachingAllocatorStats {
        let mut stats = self.stats;
        stats.segments = self.segments.len();
        stats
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
        if !trace_enabled() || State::round_size(bytes) < TRACE_MIN_ROUNDED_BYTES {
            return self.lock().malloc(bytes, stream, None);
        }
        let mut trace = TraceBuffer::with_capacity(TRACE_INITIAL_BLOCK_CAP);
        let result = {
            let mut state = self.lock();
            state.malloc(bytes, stream, Some(&mut trace))
        };
        trace.write_to_stderr();
        result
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
        let Some(block) = state.allocated_blocks.remove(&ptr) else {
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
        let Some(&block) = state.allocated_blocks.get(&ptr) else {
            return Err(Error::invalid("invalid device pointer"));
        };
        state.record_stream(block, stream);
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
        let events = std::mem::take(&mut state.event_pool);
        for event in events {
            state.driver.event_destroy(event);
        }
    }
}

#[cfg(test)]
mod tests;
