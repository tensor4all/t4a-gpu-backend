//! A coalescing caching allocator for HIP built on the same block policy as
//! `t4a-cuda-runtime::CachingAllocator`.
//!
//! Provenance: adapted from `crates/t4a-cuda-runtime/src/caching.rs` in this same
//! repository, which is a port of PyTorch's `c10/cuda/CUDACachingAllocator.cpp` at
//! pytorch@0f642aa7b59127879b8ec612467f99f7a4bb91aa; both are distributed under this
//! repository's MIT OR Apache-2.0 license (upstream PyTorch notice applies).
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

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};

use t4a_hip_sys::{
    HipEvent, HipMemGenericAllocationHandle, HipStream, HipTable, MemAccessDesc, MemAllocationProp,
    HIP_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, HIP_ERROR_NOT_READY,
    HIP_ERROR_OUT_OF_MEMORY, HIP_EVENT_DISABLE_TIMING, HIP_MEM_ACCESS_FLAGS_PROT_READ_WRITE,
    HIP_MEM_ALLOCATION_GRANULARITY_MINIMUM,
};

use crate::device::check;
use crate::error::{Error, Result};

/// All sizes are rounded to at least 512 bytes.
pub const K_MIN_BLOCK_SIZE: usize = 512;
/// Largest "small" allocation is 1 MiB.
pub const K_SMALL_SIZE: usize = 1_048_576;

static REGISTRATION_COUNTER_GLOBAL: AtomicI64 = AtomicI64::new(-1);

fn next_registration_counter() -> i64 {
    REGISTRATION_COUNTER_GLOBAL.fetch_add(1, Ordering::Relaxed) + 1
}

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
        let mut supported = 0i32;
        // SAFETY: `device_get_attribute` is `hipDeviceGetAttribute` from the loaded HIP
        // runtime (signature `(int*, hipDeviceAttribute_t, int)`). `&mut supported` is a
        // valid, aligned, writable `i32` that outlives the call and is the only output the
        // runtime writes; the attribute is a plain enum value and `ordinal_i32` was
        // validated by `device_info` above and made current by `hipSetDevice`.
        let attr = check(hip, "hipDeviceGetAttribute", unsafe {
            (hip.device_get_attribute)(
                &mut supported,
                HIP_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                ordinal_i32,
            )
        });
        let symbols = hip.mem_address_reserve.is_some()
            && hip.mem_address_free.is_some()
            && hip.mem_create.is_some()
            && hip.mem_release.is_some()
            && hip.mem_map.is_some()
            && hip.mem_unmap.is_some()
            && hip.mem_set_access.is_some()
            && hip.mem_get_allocation_granularity.is_some();
        let vmm_ok = attr.is_ok() && supported != 0 && symbols;
        let backing = match mode {
            AllocatorMode::Vmm if !vmm_ok => {
                return Err(Error::Unsupported {
                    detail: format!(
                        "HIP device {ordinal} ({}) does not support VMM or lacks VMM symbols",
                        info.gcn_arch_name
                    ),
                });
            }
            AllocatorMode::Vmm => AllocatorBacking::Vmm,
            AllocatorMode::Auto if vmm_ok => AllocatorBacking::Vmm,
            AllocatorMode::Auto | AllocatorMode::Fallback => AllocatorBacking::Fallback,
        };
        let granularity = if backing == AllocatorBacking::Vmm {
            let prop = MemAllocationProp::device(ordinal_i32);
            let mut g: usize = 0;
            let f = hip
                .mem_get_allocation_granularity
                .expect("VMM symbols checked above");
            // SAFETY: `f` is `hipMemGetAllocationGranularity` resolved from the loaded HIP
            // runtime (`(size_t*, const hipMemAllocationProp*, hipMemAllocationGranularity_flags)`).
            // `&mut g` is a valid, aligned, writable `usize` (= `size_t`) that outlives the
            // call and is the only output. `prop` is a fully initialised `#[repr(C)]`
            // `MemAllocationProp` (layout asserted in t4a-hip-sys) living on this stack
            // frame for the whole call; the runtime only reads it. The device named in
            // `prop` is the validated, current ordinal.
            check(hip, "hipMemGetAllocationGranularity", unsafe {
                f(
                    &mut g,
                    &prop as *const MemAllocationProp,
                    HIP_MEM_ALLOCATION_GRANULARITY_MINIMUM,
                )
            })?;
            if g == 0 {
                return Err(Error::Unsupported {
                    detail: "hipMemGetAllocationGranularity returned 0".to_string(),
                });
            }
            Some(g)
        } else {
            None
        };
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

type BlockId = u64;
type SegmentId = u64;
const SMALL: usize = 0;
const LARGE: usize = 1;
type SizeKey = (u64, usize, i64, u64);
type AddrKey = (u64, u64);

#[derive(Default)]
struct BlockPool {
    blocks: BTreeMap<SizeKey, BlockId>,
    unmapped: BTreeMap<AddrKey, BlockId>,
}

struct Block {
    stream: u64,
    stream_uses: BTreeSet<u64>,
    registration_counter: i64,
    size: usize,
    pool: usize,
    ptr: u64,
    allocated: bool,
    mapped: bool,
    quarantined: bool,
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
            pool,
            ptr,
            allocated: false,
            mapped: true,
            quarantined: false,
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
            match driver.mem_release(handle) {
                Ok(()) => {
                    pending_releases.pop();
                }
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    fn mapping_len_at(&self, ptr: u64) -> Option<usize> {
        match &self.backing {
            Backing::Vmm { mappings, .. } => mappings.get(&ptr).map(|m| m.size),
            Backing::Fallback => None,
        }
    }

    /// Map at least `size` bytes (rounded up to granularity, capped by `limit`).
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

    fn destroy(mut self, driver: &mut dyn Driver) -> Result<()> {
        driver.stream_synchronize(self.stream)?;
        match &mut self.backing {
            Backing::Vmm {
                mappings,
                pending_releases,
            } => {
                let entries: Vec<(u64, Mapping)> = mappings.iter().map(|(&p, &m)| (p, m)).collect();
                mappings.clear();
                for (ptr, m) in entries {
                    driver.mem_unmap(ptr, m.size)?;
                    if driver.mem_release(m.handle).is_err() {
                        pending_releases.push(m.handle);
                    }
                }
                while let Some(handle) = pending_releases.pop() {
                    driver.mem_release(handle)?;
                }
                driver.address_free(self.ptr, self.size)
            }
            Backing::Fallback => driver.free(self.ptr, self.size),
        }
    }
}

struct AllocParams {
    stream: u64,
    size: usize,
    pool: usize,
    block: Option<BlockId>,
}

struct State {
    driver: Box<dyn Driver>,
    vmm_granularity: Option<usize>,
    blocks: HashMap<BlockId, Block>,
    next_block: BlockId,
    pools: [BlockPool; 2],
    segments: HashMap<SegmentId, Segment>,
    next_segment: SegmentId,
    allocated_blocks: HashMap<u64, BlockId>,
    events: BTreeMap<u64, VecDeque<(u64, BlockId)>>,
    event_pool: Vec<u64>,
    stats: CachingAllocatorStats,
}

impl State {
    fn new(driver: Box<dyn Driver>) -> Self {
        let vmm_granularity = driver.vmm_granularity();
        Self {
            driver,
            vmm_granularity,
            blocks: HashMap::new(),
            next_block: 1,
            pools: [BlockPool::default(), BlockPool::default()],
            segments: HashMap::new(),
            next_segment: 1,
            allocated_blocks: HashMap::new(),
            events: BTreeMap::new(),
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
    fn insert_into_blocks(&mut self, id: BlockId) {
        let (pool, key) = {
            let b = self.b(id);
            (b.pool, b.size_key())
        };
        assert!(self.pools[pool].blocks.insert(key, id).is_none());
    }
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
    fn round_size(size: usize) -> Option<usize> {
        if size < K_MIN_BLOCK_SIZE {
            Some(K_MIN_BLOCK_SIZE)
        } else {
            size.div_ceil(K_MIN_BLOCK_SIZE)
                .checked_mul(K_MIN_BLOCK_SIZE)
        }
    }
    fn get_pool(size: usize) -> usize {
        if size <= K_SMALL_SIZE {
            SMALL
        } else {
            LARGE
        }
    }
    fn should_split(&self, block: BlockId, size: usize) -> bool {
        self.b(block).size - size >= K_MIN_BLOCK_SIZE
    }

    fn malloc(&mut self, orig_size: usize, stream: u64) -> Result<u64> {
        self.retry_pending_frees()?;
        self.process_events()?;
        let Some(size) = Self::round_size(orig_size) else {
            self.stats.num_ooms += 1;
            return Err(Error::OutOfMemory { bytes: orig_size });
        };
        let pool = Self::get_pool(size);
        let mut params = AllocParams {
            stream,
            size,
            pool,
            block: None,
        };
        let mut found = self.get_free_block(&mut params);
        if !found {
            found = self.alloc_block(&mut params, false)?;
            if !found {
                self.release_cached_blocks()?;
                found = self.alloc_block(&mut params, true)?;
            }
        }
        if !found {
            self.stats.num_ooms += 1;
            return Err(Error::OutOfMemory { bytes: orig_size });
        }
        let block = params.block.expect("found");
        let split = self.should_split(block, params.size);
        let block = self.alloc_found_block(&params, split);
        let ptr = self.b(block).ptr;
        self.allocated_blocks.insert(ptr, block);
        Ok(ptr)
    }

    fn alloc_found_block(&mut self, params: &AllocParams, split_remainder: bool) -> BlockId {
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
        let block_size = b.size as u64;
        self.stats.allocated_bytes += block_size;
        self.stats.active_bytes += block_size;
        block
    }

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
        p.block = Some(chosen);
        self.erase_from_blocks(chosen);
        true
    }

    fn alloc_block(&mut self, p: &mut AllocParams, is_retry: bool) -> Result<bool> {
        if is_retry {
            self.stats.num_alloc_retries += 1;
        }
        p.block = self.try_allocate_expandable_block(p.stream, p.pool, p.size)?;
        Ok(p.block.is_some())
    }

    fn release_cached_blocks(&mut self) -> Result<()> {
        self.synchronize_and_free_events()?;
        self.release_blocks(LARGE)?;
        self.release_blocks(SMALL)
    }

    /// Split a free mapped block at `offset`, returning the new right-hand block id.
    fn split_free_block(&mut self, id: BlockId, offset: usize) -> BlockId {
        let (stream, pool, rc, ptr, size, segment, next) = {
            let b = self.b(id);
            assert!(
                !b.allocated
                    && !b.quarantined
                    && b.mapped
                    && b.event_count == 0
                    && b.stream_uses.is_empty()
            );
            assert!(offset > 0 && offset < b.size);
            (
                b.stream,
                b.pool,
                b.registration_counter,
                b.ptr,
                b.size,
                b.segment,
                b.next,
            )
        };
        self.erase_from_blocks(id);
        let mut right = Block::new(stream, size - offset, pool, ptr + offset as u64, segment);
        right.registration_counter = rc;
        right.next = next;
        right.prev = Some(id);
        let right = self.new_block(right);
        {
            let b = self.bm(id);
            b.size = offset;
            b.next = Some(right);
        }
        if let Some(n) = next {
            self.bm(n).prev = Some(right);
        }
        self.insert_into_blocks(id);
        self.insert_into_blocks(right);
        right
    }

    /// Unmap one wholly free mapping range, splitting surrounding free blocks as needed.
    fn unmap_free_mapping(
        &mut self,
        seg_id: SegmentId,
        map_ptr: u64,
        map_len: usize,
    ) -> Result<()> {
        // Find the block containing map_ptr and verify its whole mapping is free and mapped.
        let start = self
            .blocks
            .iter()
            .find(|(_, b)| {
                b.segment == seg_id && b.ptr <= map_ptr && b.ptr + b.size as u64 > map_ptr
            })
            .map(|(&id, _)| id);
        let Some(start) = start else {
            return Ok(());
        };
        {
            let b = self.b(start);
            if b.allocated || b.event_count > 0 || !b.stream_uses.is_empty() || !b.mapped {
                return Ok(());
            }
        }
        let map_end = map_ptr + map_len as u64;
        // Verify coverage of the whole mapping by free mapped blocks.
        let mut cursor = Some(start);
        let mut covered = map_ptr;
        while covered < map_end {
            let Some(id) = cursor else {
                return Ok(());
            };
            let b = self.b(id);
            if b.allocated || b.event_count > 0 || !b.stream_uses.is_empty() || !b.mapped {
                return Ok(());
            }
            if b.ptr <= covered && covered < b.ptr + b.size as u64 {
                covered = b.ptr + b.size as u64;
            } else {
                return Ok(());
            }
            if covered >= map_end {
                break;
            }
            cursor = b.next;
        }
        if covered < map_end {
            return Ok(());
        }
        // Align boundaries to block boundaries.
        let target = {
            let b = self.b(start);
            if b.ptr < map_ptr {
                self.split_free_block(start, (map_ptr - b.ptr) as usize)
            } else {
                start
            }
        };
        let target_end = self.b(target).ptr + self.b(target).size as u64;
        if target_end > map_end {
            self.split_free_block(target, (map_end - map_ptr) as usize);
        }
        assert_eq!(self.b(target).ptr, map_ptr);
        assert_eq!(self.b(target).size, map_len);
        // The stream is synchronised inside unmap_mapping before unmapping.
        let (unmapped, release_error) = {
            let seg = self.segments.get_mut(&seg_id).expect("live segment");
            seg.unmap_mapping(self.driver.as_mut(), map_ptr)?
        };
        if unmapped == 0 {
            return Ok(());
        }
        self.erase_from_blocks(target);
        {
            let b = self.bm(target);
            b.size = unmapped;
            b.mapped = false;
            b.quarantined = false;
        }
        let prev = self.b(target).prev;
        self.try_merge_blocks(target, prev);
        let next = self.b(target).next;
        self.try_merge_blocks(target, next);
        self.insert_unmapped(target);
        self.stats.reserved_bytes -= unmapped as u64;
        self.stats.num_device_free += 1;
        if let Some(error) = release_error {
            return Err(error);
        }
        Ok(())
    }

    fn release_blocks(&mut self, pool: usize) -> Result<()> {
        let segment_ids: Vec<SegmentId> = self
            .blocks
            .iter()
            .filter(|(_, b)| b.prev.is_none() && b.pool == pool)
            .map(|(_, b)| b.segment)
            .collect();
        for seg_id in segment_ids {
            if !self.segments.contains_key(&seg_id) {
                continue;
            }
            {
                let seg = self.segments.get_mut(&seg_id).expect("live segment");
                seg.retry_releases(self.driver.as_mut())?;
            }
            let mappings = self
                .segments
                .get(&seg_id)
                .map(Segment::mappings)
                .unwrap_or_default();
            for (map_ptr, map_len) in mappings {
                self.unmap_free_mapping(seg_id, map_ptr, map_len)?;
            }
            // Destroy a segment that holds only one idle free block covering it wholly.
            let empty = self
                .blocks
                .iter()
                .find(|(_, b)| b.segment == seg_id && b.prev.is_none())
                .map(|(&id, b)| {
                    (
                        id,
                        b.next.is_none()
                            && !b.allocated
                            && b.event_count == 0
                            && b.stream_uses.is_empty(),
                    )
                })
                .filter(|&(_, only)| only);
            if let Some((block_id, _)) = empty {
                let Some(seg) = self.segments.remove(&seg_id) else {
                    continue;
                };
                let mapped = self.b(block_id).mapped;
                if mapped {
                    self.erase_from_blocks(block_id);
                } else {
                    self.erase_unmapped(block_id);
                }
                self.blocks.remove(&block_id);
                let was_fallback = seg.is_fallback();
                let seg_size = seg.size;
                seg.destroy(self.driver.as_mut())?;
                self.stats.segments = self.segments.len();
                if was_fallback {
                    self.stats.reserved_bytes -= seg_size as u64;
                    self.stats.num_device_free += 1;
                }
            }
        }
        Ok(())
    }

    fn find_expandable_block(
        &mut self,
        stream: u64,
        pool: usize,
        size: usize,
    ) -> Result<Option<BlockId>> {
        let Some(granularity) = self.vmm_granularity else {
            let Some(seg) = Segment::new_fallback(self.driver.as_mut(), stream, size)? else {
                return Ok(None);
            };
            let seg_id = self.next_segment;
            self.next_segment += 1;
            let ptr = seg.ptr;
            let mut block = Block::new(stream, size, pool, ptr, seg_id);
            block.registration_counter = next_registration_counter();
            self.segments.insert(seg_id, seg);
            self.stats.segments = self.segments.len();
            let block = self.new_block(block);
            self.insert_into_blocks(block);
            self.stats.reserved_bytes += size as u64;
            self.stats.num_device_alloc += 1;
            return Ok(Some(block));
        };
        let allocatable = |s: &Self, b: Option<BlockId>| match b {
            Some(id) => {
                let b = s.b(id);
                !b.allocated && !b.quarantined && b.event_count == 0 && b.stream_uses.is_empty()
            }
            None => false,
        };
        let has_room = |s: &Self, mut b: Option<BlockId>| {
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
            let prev = self.b(c).prev;
            if allocatable(self, prev) {
                c = prev.expect("allocatable");
            }
            if has_room(self, Some(c)) {
                return Ok(Some(c));
            }
        }
        let seg = Segment::new_vmm(self.driver.as_mut(), stream, granularity)?;
        if seg.size < size {
            seg.destroy(self.driver.as_mut())?;
            return Ok(None);
        }
        let seg_id = self.next_segment;
        self.next_segment += 1;
        let ptr = seg.ptr;
        let seg_size = seg.size;
        self.segments.insert(seg_id, seg);
        self.stats.segments = self.segments.len();
        let mut candidate = Block::new(stream, seg_size, pool, ptr, seg_id);
        candidate.mapped = false;
        candidate.registration_counter = next_registration_counter();
        let candidate = self.new_block(candidate);
        self.insert_unmapped(candidate);
        Ok(Some(candidate))
    }

    /// Record a block whose VA mapping exists after a failed access/rollback as mapped
    /// but quarantined: kept out of every free index until cache release unmaps it.
    fn quarantine_mapped_block(&mut self, to_map: BlockId, mapped_len: usize) {
        let (block_size, segment_id, ptr, stream, pool, rc, next) = {
            let b = self.b(to_map);
            (
                b.size,
                b.segment,
                b.ptr,
                b.stream,
                b.pool,
                b.registration_counter,
                b.next,
            )
        };
        if self.b(to_map).mapped || self.b(to_map).quarantined {
            return;
        }
        self.erase_unmapped(to_map);
        self.bm(to_map).mapped = true;
        self.bm(to_map).quarantined = true;
        if mapped_len < block_size {
            let mut remaining = Block::new(
                stream,
                block_size - mapped_len,
                pool,
                ptr + mapped_len as u64,
                segment_id,
            );
            remaining.mapped = false;
            remaining.registration_counter = rc;
            let remaining = self.new_block(remaining);
            self.splice(remaining, Some(to_map), next);
            self.insert_unmapped(remaining);
            self.bm(to_map).size = mapped_len;
        }
        self.stats.reserved_bytes += mapped_len as u64;
        self.stats.num_device_alloc += 1;
    }

    fn map_block(&mut self, to_map: BlockId, size: usize) -> Result<bool> {
        let (ptr, block_size, segment_id, mapped) = {
            let b = self.b(to_map);
            (b.ptr, b.size, b.segment, b.mapped)
        };
        assert!(!mapped && size <= block_size);
        let mapped_len = {
            let seg = self.segments.get_mut(&segment_id).expect("live segment");
            match seg.map(self.driver.as_mut(), ptr, size) {
                Ok(n) => n,
                Err(error) => {
                    if let Some(lingering) = self
                        .segments
                        .get(&segment_id)
                        .and_then(|s| s.mapping_len_at(ptr))
                    {
                        self.quarantine_mapped_block(to_map, lingering);
                    }
                    return Err(error);
                }
            }
        };
        if mapped_len == 0 {
            return Ok(false);
        }
        assert!(mapped_len >= size && mapped_len <= block_size);
        self.erase_unmapped(to_map);
        self.bm(to_map).mapped = true;
        if mapped_len < block_size {
            let (stream, pool, registration_counter, next) = {
                let b = self.b(to_map);
                (b.stream, b.pool, b.registration_counter, b.next)
            };
            let mut remaining = Block::new(
                stream,
                block_size - mapped_len,
                pool,
                ptr + mapped_len as u64,
                segment_id,
            );
            remaining.mapped = false;
            remaining.registration_counter = registration_counter;
            let remaining = self.new_block(remaining);
            self.splice(remaining, Some(to_map), next);
            self.insert_unmapped(remaining);
            self.bm(to_map).size = mapped_len;
        }
        let prev = self.b(to_map).prev;
        self.try_merge_blocks(to_map, prev);
        let next = self.b(to_map).next;
        self.try_merge_blocks(to_map, next);
        self.insert_into_blocks(to_map);
        self.stats.reserved_bytes += mapped_len as u64;
        self.stats.num_device_alloc += 1;
        Ok(true)
    }

    /// Remove a fresh segment whose first mapping attempt failed, so it does not leak.
    fn cleanup_fresh_candidate(&mut self, candidate: BlockId) {
        let Some(block) = self.blocks.get(&candidate) else {
            return;
        };
        if block.prev.is_some() || block.next.is_some() {
            return;
        }
        let seg_id = block.segment;
        let _ = self.erase_unmapped(candidate);
        self.blocks.remove(&candidate);
        if let Some(seg) = self.segments.remove(&seg_id) {
            let _ = seg.destroy(self.driver.as_mut());
            self.stats.segments = self.segments.len();
        }
    }

    fn try_allocate_expandable_block(
        &mut self,
        stream: u64,
        pool: usize,
        size: usize,
    ) -> Result<Option<BlockId>> {
        let Some(mut candidate) = self.find_expandable_block(stream, pool, size)? else {
            return Ok(None);
        };
        if !self.b(candidate).mapped {
            let to_map = self.b(candidate).size.min(size);
            let mapped = self.map_block(candidate, to_map);
            let ok = match mapped {
                Ok(ok) => ok,
                Err(error) => {
                    self.cleanup_fresh_candidate(candidate);
                    return Err(error);
                }
            };
            if !ok {
                self.cleanup_fresh_candidate(candidate);
                return Ok(None);
            }
        }
        while self.b(candidate).size < size {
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

    fn free_locked(&mut self, block: BlockId) -> Result<()> {
        let size = {
            let b = self.bm(block);
            b.allocated = false;
            b.size as u64
        };
        self.stats.allocated_bytes -= size;
        if !self.b(block).stream_uses.is_empty() {
            self.insert_events(block)
        } else {
            self.free_block(block);
            Ok(())
        }
    }

    fn free_block(&mut self, block: BlockId) {
        {
            let b = self.b(block);
            assert!(!b.allocated && b.event_count == 0 && b.stream_uses.is_empty());
        }
        let original_block_size = self.b(block).size as u64;
        for candidate in [self.b(block).prev, self.b(block).next] {
            self.try_merge_blocks(block, candidate);
        }
        self.insert_into_blocks(block);
        self.stats.active_bytes -= original_block_size;
    }

    fn try_merge_blocks(&mut self, dst: BlockId, src: Option<BlockId>) -> usize {
        let Some(src) = src else {
            return 0;
        };
        {
            let s = self.b(src);
            if s.allocated
                || s.quarantined
                || self.b(dst).quarantined
                || s.event_count > 0
                || !s.stream_uses.is_empty()
                || self.b(dst).mapped != s.mapped
                || s.segment != self.b(dst).segment
                || s.pool != self.b(dst).pool
                || s.stream != self.b(dst).stream
            {
                return 0;
            }
        }
        if !self.b(dst).is_split() && !self.b(src).is_split() {
            return 0;
        }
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
            let d = self.bm(dst);
            d.ptr = src_ptr;
            d.prev = src_prev;
            if let Some(prev) = src_prev {
                self.bm(prev).next = Some(dst);
            }
        } else {
            self.bm(dst).next = src_next;
            if let Some(next) = src_next {
                self.bm(next).prev = Some(dst);
            }
        }
        self.bm(dst).size += subsumed_size;
        self.blocks.remove(&src);
        subsumed_size
    }

    fn record_stream(&mut self, block: BlockId, stream: u64) {
        let b = self.bm(block);
        if stream == b.stream {
            return;
        }
        b.stream_uses.insert(stream);
    }
    fn get_event(&mut self) -> Result<u64> {
        match self.event_pool.pop() {
            Some(e) => Ok(e),
            None => self.driver.event_create(),
        }
    }
    fn insert_events(&mut self, block: BlockId) -> Result<()> {
        let mut streams = std::mem::take(&mut self.bm(block).stream_uses).into_iter();
        while let Some(stream) = streams.next() {
            let event = match self.get_event() {
                Ok(e) => e,
                Err(error) => {
                    let uses = &mut self.bm(block).stream_uses;
                    uses.insert(stream);
                    uses.extend(streams);
                    return Err(error);
                }
            };
            if let Err(error) = self.driver.event_record(event, stream) {
                self.event_pool.push(event);
                let uses = &mut self.bm(block).stream_uses;
                uses.insert(stream);
                uses.extend(streams);
                return Err(error);
            }
            self.bm(block).event_count += 1;
            self.events
                .entry(stream)
                .or_default()
                .push_back((event, block));
        }
        Ok(())
    }
    /// Retry event recording for blocks whose earlier `free` failed while recording a
    /// foreign-stream event, so a transient driver error does not strand the block.
    fn retry_pending_frees(&mut self) -> Result<()> {
        let pending: Vec<BlockId> = self
            .blocks
            .iter()
            .filter(|(_, b)| !b.allocated && !b.stream_uses.is_empty())
            .map(|(&id, _)| id)
            .collect();
        for id in pending {
            if self
                .blocks
                .get(&id)
                .is_some_and(|b| !b.stream_uses.is_empty())
            {
                self.insert_events(id)?;
            }
        }
        Ok(())
    }

    fn process_events(&mut self) -> Result<()> {
        let streams: Vec<u64> = self.events.keys().copied().collect();
        for stream in streams {
            while let Some(&(event, block)) = self.events.get(&stream).and_then(|q| q.front()) {
                if !self.driver.event_query(event)? {
                    break;
                }
                self.retire_event(stream, event, block);
            }
            if self.events.get(&stream).is_some_and(|q| q.is_empty()) {
                self.events.remove(&stream);
            }
        }
        Ok(())
    }
    fn retire_event(&mut self, stream: u64, event: u64, block: BlockId) {
        self.events.get_mut(&stream).expect("queue").pop_front();
        self.event_pool.push(event);
        let ready = {
            let b = self.bm(block);
            b.event_count -= 1;
            b.event_count == 0 && b.stream_uses.is_empty()
        };
        if ready {
            self.free_block(block);
        }
    }
    fn synchronize_and_free_events(&mut self) -> Result<()> {
        self.stats.num_sync_all_streams += 1;
        loop {
            self.retry_pending_frees()?;
            let streams: Vec<u64> = self.events.keys().copied().collect();
            if streams.is_empty() {
                let still_pending = self
                    .blocks
                    .values()
                    .any(|b| !b.allocated && !b.stream_uses.is_empty());
                if !still_pending {
                    return Ok(());
                }
                continue;
            }
            for stream in streams {
                while let Some(&(event, block)) = self.events.get(&stream).and_then(|q| q.front()) {
                    self.driver.event_synchronize(event)?;
                    self.retire_event(stream, event, block);
                }
                self.events.remove(&stream);
            }
        }
    }
    fn snapshot(&self) -> CachingAllocatorStats {
        let mut stats = self.stats;
        stats.segments = self.segments.len();
        stats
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
        let Some(block) = state.allocated_blocks.remove(&ptr) else {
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
        let Some(&block) = state.allocated_blocks.get(&ptr) else {
            return Err(Error::invalid("invalid device pointer"));
        };
        state.record_stream(block, stream);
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
        if state.stats.reserved_bytes <= keep_bytes as u64 {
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

impl Drop for CachingAllocator {
    fn drop(&mut self) {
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
