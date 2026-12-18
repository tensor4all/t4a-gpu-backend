//! The backend-neutral block policy of the tensor4all GPU caching allocators.
//!
//! Provenance: a port of the block policy of PyTorch's `c10/cuda/CUDACachingAllocator.cpp`
//! (`DeviceCachingAllocator`, `expandable_segments:True`) at
//! pytorch@0f642aa7b59127879b8ec612467f99f7a4bb91aa, distributed under this repository's
//! MIT OR Apache-2.0 license (upstream PyTorch notice applies). Each function names the torch
//! symbol it ports.
//!
//! This crate owns everything that does not touch a driver:
//!
//! - block bookkeeping: the block table, the per-pool size-ordered free index
//!   (`BlockComparatorSizeCounterAddress`) and address-ordered unmapped index, and the
//!   doubly linked neighbour list inside a segment;
//! - best-fit search (`get_free_block`), splitting (`alloc_found_block`) and coalescing of
//!   free neighbours (`try_merge_blocks`);
//! - stream-ordered retirement: `record_stream`, events recorded on every foreign stream at
//!   free (`insert_events`), and their retirement (`process_events`,
//!   `synchronize_and_free_events`);
//! - the `malloc` loop: reuse, then a new block from the backend, then release the cache and
//!   retry once before reporting out of memory (`release_cached_blocks`).
//!
//! A backend crate (`t4a-cuda-runtime`, `t4a-hip-runtime`) implements [`Events`] for its
//! event calls and [`Backend`] for its segment model: how address space is reserved, how
//! physical memory is mapped or allocated, and how free ranges are returned to the driver.

#![warn(missing_docs)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicI64, Ordering};

/// All sizes are rounded to at least 512 bytes (`kMinBlockSize`).
pub const K_MIN_BLOCK_SIZE: usize = 512;
/// Largest "small" allocation is 1 MiB (`kSmallSize`).
pub const K_SMALL_SIZE: usize = 1_048_576;
/// `AcceleratorAllocatorConfig::max_split_size_` default: unlimited.
const MAX_SPLIT_SIZE: usize = usize::MAX;
/// `AcceleratorAllocatorConfig::max_non_split_rounding_size_` default: 20 MiB. Only read when
/// a request is at least `MAX_SPLIT_SIZE`, which the default never is.
const MAX_NON_SPLIT_ROUNDING_SIZE: usize = 20_971_520;

/// Index of the small pool (`small_blocks`).
pub const SMALL: usize = 0;
/// Index of the large pool (`large_blocks`).
pub const LARGE: usize = 1;
/// Environment variable that turns on per-request block tracing (`T4A_CACHING_TRACE_BLOCKS`).
pub const TRACE_BLOCKS_ENV: &str = "T4A_CACHING_TRACE_BLOCKS";

/// Identifier of a block in a [`BlockCore`].
pub type BlockId = u64;
/// Identifier of a backend segment; the core only compares it.
pub type SegmentId = u64;
/// Key of `BlockComparatorSizeCounterAddress`: (stream, size, registration_counter, ptr).
pub type SizeKey = (u64, usize, i64, u64);
/// Key of `BlockComparatorAddress`: (stream, ptr).
pub type AddrKey = (u64, u64);

/// `registration_counter_global` (process-wide, starts at -1).
static REGISTRATION_COUNTER_GLOBAL: AtomicI64 = AtomicI64::new(-1);

/// The next value of the process-wide registration counter.
pub fn next_registration_counter() -> i64 {
    REGISTRATION_COUNTER_GLOBAL.fetch_add(1, Ordering::Relaxed) + 1
}

/// `Block`.
#[derive(Debug, Clone)]
pub struct Block {
    /// Allocation stream.
    pub stream: u64,
    /// Other streams that used the block (`stream_uses`).
    pub stream_uses: BTreeSet<u64>,
    /// Registration counter of the segment the block came from.
    pub registration_counter: i64,
    /// Block size in bytes.
    pub size: usize,
    /// Size the caller asked for (`requested_size`).
    pub requested_size: usize,
    /// [`SMALL`] or [`LARGE`].
    pub pool: usize,
    /// Device address.
    pub ptr: u64,
    /// Handed out to a caller.
    pub allocated: bool,
    /// Backed by physical memory.
    pub mapped: bool,
    /// Mapped but not usable (a failed access/rollback left the mapping behind): kept out of
    /// every free index and never merged until the backend unmaps it.
    pub quarantined: bool,
    /// Lower neighbour inside the segment.
    pub prev: Option<BlockId>,
    /// Upper neighbour inside the segment.
    pub next: Option<BlockId>,
    /// Outstanding retirement events.
    pub event_count: usize,
    /// Owning backend segment.
    pub segment: SegmentId,
}

impl Block {
    /// A free, mapped, unlinked block.
    pub fn new(stream: u64, size: usize, pool: usize, ptr: u64, segment: SegmentId) -> Self {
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
            quarantined: false,
            prev: None,
            next: None,
            event_count: 0,
            segment,
        }
    }

    /// `Block::is_split`.
    pub fn is_split(&self) -> bool {
        self.prev.is_some() || self.next.is_some()
    }

    /// Free, without pending events or foreign uses.
    pub fn is_idle(&self) -> bool {
        !self.allocated && self.event_count == 0 && self.stream_uses.is_empty()
    }

    /// Key in the size-ordered free index.
    pub fn size_key(&self) -> SizeKey {
        (self.stream, self.size, self.registration_counter, self.ptr)
    }

    /// Key in the address-ordered unmapped index.
    pub fn addr_key(&self) -> AddrKey {
        (self.stream, self.ptr)
    }
}

/// `BlockPool`.
#[derive(Debug, Default)]
pub struct BlockPool {
    /// `BlockPool::blocks`: free, mapped blocks.
    pub blocks: BTreeMap<SizeKey, BlockId>,
    /// `BlockPool::unmapped`: address ranges without physical backing.
    pub unmapped: BTreeMap<AddrKey, BlockId>,
}

/// Counters of one caching allocator (the subset of torch's `DeviceStats` the ports keep).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counters {
    /// `allocated_bytes`: bytes in blocks handed out.
    pub allocated_bytes: u64,
    /// `reserved_bytes`: bytes of physical backing.
    pub reserved_bytes: u64,
    /// `active_bytes`: allocated bytes plus freed blocks still waiting on events.
    pub active_bytes: u64,
    /// `num_alloc_retries`.
    pub num_alloc_retries: u64,
    /// `num_ooms`.
    pub num_ooms: u64,
    /// `num_sync_all_streams`.
    pub num_sync_all_streams: u64,
    /// `num_device_alloc`.
    pub num_device_alloc: u64,
    /// `num_device_free`.
    pub num_device_free: u64,
}

/// `AllocParams`.
#[derive(Debug, Clone)]
pub struct AllocParams {
    /// Requesting stream.
    pub stream: u64,
    /// Rounded size.
    pub size: usize,
    /// [`SMALL`] or [`LARGE`].
    pub pool: usize,
    /// The block found, if any.
    pub block: Option<BlockId>,
}

/// The event calls of a backend. Every call runs with the allocator's device current.
pub trait Events {
    /// The backend's error.
    type Error;
    /// Create an event without timing.
    fn event_create(&mut self) -> Result<u64, Self::Error>;
    /// Record `event` on `stream`.
    fn event_record(&mut self, event: u64, stream: u64) -> Result<(), Self::Error>;
    /// `Ok(true)` when complete, `Ok(false)` when not ready.
    fn event_query(&mut self, event: u64) -> Result<bool, Self::Error>;
    /// Block until `event` completed.
    fn event_synchronize(&mut self, event: u64) -> Result<(), Self::Error>;
    /// Destroy `event`; errors are ignored (teardown).
    fn event_destroy(&mut self, event: u64);
}

/// The segment model and driver operations of one backend.
pub trait Backend {
    /// The backend's error.
    type Error;
    /// The backend's event calls.
    type Events: Events<Error = Self::Error> + ?Sized;

    /// The event calls.
    fn events(&mut self) -> &mut Self::Events;

    /// `alloc_block`: produce a free mapped block of at least `size` bytes for `stream` in
    /// `pool`, already removed from the free index, or `Ok(None)` when the device is out of
    /// memory.
    fn try_allocate(
        &mut self,
        core: &mut BlockCore,
        stream: u64,
        pool: usize,
        size: usize,
    ) -> Result<Option<BlockId>, Self::Error>;

    /// `release_blocks`: return every idle range of `pool` to the driver.
    fn release_pool(&mut self, core: &mut BlockCore, pool: usize) -> Result<(), Self::Error>;

    /// The out-of-memory error for a request of `bytes`.
    fn out_of_memory(bytes: usize) -> Self::Error;

    /// The base address of `segment`, for `T4A_CACHING_TRACE_BLOCKS`.
    fn segment_base(&self, _segment: SegmentId) -> Option<u64> {
        None
    }

    /// Emit one `T4A_CACHING_TRACE_BLOCKS` line. The default writes it to standard error.
    fn emit_trace_line(&self, line: &str) {
        use std::io::Write;
        let _ = writeln!(std::io::stderr().lock(), "{line}");
    }

    /// Called before each `alloc_block` attempt after `get_free_block` missed.
    fn trace_alloc_block_fallback(
        &self,
        _core: &BlockCore,
        _orig_size: usize,
        _params: &AllocParams,
        _attempt: &str,
    ) {
    }
}

/// The driver-independent state of one caching allocator.
#[derive(Debug)]
pub struct BlockCore {
    /// Every live block.
    pub blocks: HashMap<BlockId, Block>,
    next_block: BlockId,
    /// [`SMALL`] and [`LARGE`] pools.
    pub pools: [BlockPool; 2],
    /// `NativeCachingAllocator::allocated_blocks`: pointer to block.
    pub allocated_blocks: HashMap<u64, BlockId>,
    /// `active_blocks`.
    pub active_blocks: HashSet<BlockId>,
    /// Per stream, the (event, block) pairs in record order.
    pub events: BTreeMap<u64, VecDeque<(u64, BlockId)>>,
    /// `EventPool`: idle events for reuse.
    pub event_pool: Vec<u64>,
    /// Counters.
    pub stats: Counters,
    retry_failed_records: bool,
}

impl BlockCore {
    /// An empty core.
    ///
    /// With `retry_failed_records`, a block whose `free` failed while recording a
    /// foreign-stream event keeps its unrecorded streams and the recording is retried at the
    /// next `malloc` and cache release. Without it (torch's behaviour) such a block stays out
    /// of the cache for good.
    pub fn new(retry_failed_records: bool) -> Self {
        Self {
            blocks: HashMap::new(),
            next_block: 1,
            pools: [BlockPool::default(), BlockPool::default()],
            allocated_blocks: HashMap::new(),
            active_blocks: HashSet::new(),
            events: BTreeMap::new(),
            event_pool: Vec::new(),
            stats: Counters::default(),
            retry_failed_records,
        }
    }

    /// The block `id`; panics when it is not live.
    pub fn b(&self, id: BlockId) -> &Block {
        &self.blocks[&id]
    }

    /// The block `id`, mutably; panics when it is not live.
    pub fn bm(&mut self, id: BlockId) -> &mut Block {
        self.blocks.get_mut(&id).expect("live block")
    }

    /// Add `block` to the table (in no index).
    pub fn new_block(&mut self, block: Block) -> BlockId {
        let id = self.next_block;
        self.next_block += 1;
        self.blocks.insert(id, block);
        id
    }

    /// Remove `id` from the table (it must be in no index).
    pub fn remove_block(&mut self, id: BlockId) -> Option<Block> {
        self.blocks.remove(&id)
    }

    /// `BlockPool::insert_into_blocks`.
    pub fn insert_into_blocks(&mut self, id: BlockId) {
        let (pool, key) = {
            let b = self.b(id);
            (b.pool, b.size_key())
        };
        let inserted = self.pools[pool].blocks.insert(key, id).is_none();
        assert!(inserted);
    }

    /// `BlockPool::erase_from_blocks`.
    pub fn erase_from_blocks(&mut self, id: BlockId) -> bool {
        let (pool, key) = {
            let b = self.b(id);
            (b.pool, b.size_key())
        };
        self.pools[pool].blocks.remove(&key).is_some()
    }

    /// Insert `id` into its pool's unmapped index.
    pub fn insert_unmapped(&mut self, id: BlockId) {
        let (pool, key) = {
            let b = self.b(id);
            (b.pool, b.addr_key())
        };
        self.pools[pool].unmapped.insert(key, id);
    }

    /// Remove `id` from its pool's unmapped index.
    pub fn erase_unmapped(&mut self, id: BlockId) -> bool {
        let (pool, key) = {
            let b = self.b(id);
            (b.pool, b.addr_key())
        };
        self.pools[pool].unmapped.remove(&key).is_some()
    }

    /// Remove `id` from whichever index holds it (free or unmapped).
    pub fn erase_from_index(&mut self, id: BlockId) -> bool {
        if self.b(id).mapped {
            self.erase_from_blocks(id)
        } else {
            self.erase_unmapped(id)
        }
    }

    /// `Block::splice`: link `id` between `before` and `after`.
    pub fn splice(&mut self, id: BlockId, before: Option<BlockId>, after: Option<BlockId>) {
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

    /// `round_size` with the default `roundup_power2_divisions` (none); `None` when the
    /// rounded size is not representable.
    pub fn round_size(size: usize) -> Option<usize> {
        if size < K_MIN_BLOCK_SIZE {
            Some(K_MIN_BLOCK_SIZE)
        } else {
            size.div_ceil(K_MIN_BLOCK_SIZE)
                .checked_mul(K_MIN_BLOCK_SIZE)
        }
    }

    /// `get_pool` for the default pools.
    pub fn get_pool(size: usize) -> usize {
        if size <= K_SMALL_SIZE {
            SMALL
        } else {
            LARGE
        }
    }

    /// `should_split` with expandable segments active.
    fn should_split(&self, block: BlockId, size: usize) -> bool {
        self.b(block).size - size >= K_MIN_BLOCK_SIZE
    }

    /// Add the first block of a new segment and index it: free in the size index when
    /// `mapped`, else in the unmapped index.
    pub fn add_segment_block(
        &mut self,
        stream: u64,
        size: usize,
        pool: usize,
        ptr: u64,
        segment: SegmentId,
        mapped: bool,
    ) -> BlockId {
        let mut block = Block::new(stream, size, pool, ptr, segment);
        block.mapped = mapped;
        block.registration_counter = next_registration_counter();
        let id = self.new_block(block);
        if mapped {
            self.insert_into_blocks(id);
        } else {
            self.insert_unmapped(id);
        }
        id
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

    /// The first step of `find_expandable_block`: the lowest-addressed unmapped block of
    /// `stream` in `pool` that, together with an idle free block right before it and the idle
    /// blocks after it, holds `size` bytes.
    pub fn find_unmapped_candidate(
        &self,
        stream: u64,
        pool: usize,
        size: usize,
    ) -> Option<BlockId> {
        let allocatable = |b: Option<BlockId>| match b {
            Some(id) => {
                let b = self.b(id);
                b.is_idle() && !b.quarantined
            }
            None => false,
        };
        let has_available_address_space = |mut b: Option<BlockId>| {
            let mut bytes = 0;
            while bytes < size && allocatable(b) {
                let id = b.expect("allocatable");
                bytes += self.b(id).size;
                b = self.b(id).next;
            }
            bytes >= size
        };
        for (_, &c) in self.pools[pool]
            .unmapped
            .range((stream, 0)..)
            .take_while(|(key, _)| key.0 == stream)
        {
            let mut c = c;
            // We found the lowest address of an unmapped range, but there might be a free
            // block we can also use right before it.
            let prev = self.b(c).prev;
            if allocatable(prev) {
                c = prev.expect("allocatable");
            }
            if has_available_address_space(Some(c)) {
                return Some(c);
            }
        }
        None
    }

    /// Shrink `id` to `keep` bytes and link the rest after it as a new unmapped block (indexed).
    pub fn split_unmapped_tail(&mut self, id: BlockId, keep: usize) {
        let (stream, pool, registration_counter, ptr, size, segment, next) = {
            let b = self.b(id);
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
        assert!(keep < size);
        let mut remaining = Block::new(stream, size - keep, pool, ptr + keep as u64, segment);
        remaining.mapped = false;
        remaining.registration_counter = registration_counter;
        let remaining = self.new_block(remaining);
        self.splice(remaining, Some(id), next);
        self.insert_unmapped(remaining);
        self.bm(id).size = keep;
    }

    /// The bookkeeping half of `map_block`: the first `mapped_len` bytes of the unmapped block
    /// `to_map` now have physical backing. The rest stays unmapped after it; the mapped part
    /// merges with free neighbours and enters the free index.
    pub fn commit_mapping(&mut self, to_map: BlockId, mapped_len: usize) {
        let block_size = self.b(to_map).size;
        assert!(!self.b(to_map).mapped && mapped_len <= block_size);
        self.erase_unmapped(to_map);
        self.bm(to_map).mapped = true;
        if mapped_len < block_size {
            // to_map -> remaining -> to_map->next(?)
            self.split_unmapped_tail(to_map, mapped_len);
        }
        let prev = self.b(to_map).prev;
        self.try_merge_blocks(to_map, prev);
        let next = self.b(to_map).next;
        self.try_merge_blocks(to_map, next);
        self.insert_into_blocks(to_map);
        self.stats.reserved_bytes += mapped_len as u64;
        self.stats.num_device_alloc += 1;
    }

    /// Split the free, idle, mapped block `id` at `offset`; returns the new upper block. Both
    /// halves are in the free index afterwards.
    pub fn split_free_block(&mut self, id: BlockId, offset: usize) -> BlockId {
        let (stream, pool, rc, ptr, size, segment, next) = {
            let b = self.b(id);
            assert!(b.is_idle() && !b.quarantined && b.mapped);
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
        let right = self.new_block(right);
        self.bm(id).size = offset;
        self.splice(right, Some(id), next);
        self.insert_into_blocks(id);
        self.insert_into_blocks(right);
        right
    }

    /// `try_merge_blocks`: combine `src` into its neighbour `dst`; returns the subsumed size or
    /// 0. Neither side may be in use, waiting on events or quarantined, and both must agree on
    /// mapping state, segment, pool and stream.
    pub fn try_merge_blocks(&mut self, dst: BlockId, src: Option<BlockId>) -> usize {
        let Some(src) = src else {
            return 0;
        };
        {
            let s = self.b(src);
            let d = self.b(dst);
            if !s.is_idle()
                || s.quarantined
                || d.quarantined
                || d.mapped != s.mapped
                || s.segment != d.segment
                || s.pool != d.pool
                || s.stream != d.stream
            {
                return 0;
            }
            if !d.is_split() && !s.is_split() {
                return 0;
            }
        }
        let (src_ptr, src_prev, src_next, subsumed_size) = {
            let s = self.b(src);
            (s.ptr, s.prev, s.next, s.size)
        };
        let erased = self.erase_from_index(src);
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

    /// `free_locked` (after `NativeCachingAllocator::free` looked the block up and removed it
    /// from [`BlockCore::allocated_blocks`]).
    pub fn free_locked<E: Events + ?Sized>(
        &mut self,
        events: &mut E,
        block: BlockId,
    ) -> Result<(), E::Error> {
        let size = {
            let b = self.bm(block);
            b.allocated = false;
            b.size as u64
        };
        self.stats.allocated_bytes -= size;
        // If the block has been used on more than one stream, handle accordingly.
        if !self.b(block).stream_uses.is_empty() {
            self.insert_events(events, block)
        } else {
            self.free_block(block);
            Ok(())
        }
    }

    /// `free_block`: move a block into its pool of cached free blocks.
    fn free_block(&mut self, block: BlockId) {
        assert!(self.b(block).is_idle());
        let original_block_size = self.b(block).size as u64;
        for candidate in [self.b(block).prev, self.b(block).next] {
            self.try_merge_blocks(block, candidate);
        }
        self.active_blocks.remove(&block);
        self.insert_into_blocks(block);
        self.stats.active_bytes -= original_block_size;
    }

    /// `recordStream`.
    pub fn record_stream(&mut self, block: BlockId, stream: u64) {
        let b = self.bm(block);
        if stream == b.stream {
            // Uses on the allocation stream need no synchronisation.
            return;
        }
        b.stream_uses.insert(stream);
    }

    /// `EventPool::get`.
    fn get_event<E: Events + ?Sized>(&mut self, events: &mut E) -> Result<u64, E::Error> {
        match self.event_pool.pop() {
            Some(event) => Ok(event),
            None => events.event_create(),
        }
    }

    /// `insert_events`: record an event on every stream that used the block. On failure the
    /// streams not yet guarded by an event stay in `stream_uses`, so the block is never
    /// handed out before their work is known to be complete.
    fn insert_events<E: Events + ?Sized>(
        &mut self,
        events: &mut E,
        block: BlockId,
    ) -> Result<(), E::Error> {
        let mut streams = std::mem::take(&mut self.bm(block).stream_uses).into_iter();
        while let Some(stream) = streams.next() {
            let event = match self.get_event(events) {
                Ok(event) => event,
                Err(error) => {
                    let uses = &mut self.bm(block).stream_uses;
                    uses.insert(stream);
                    uses.extend(streams);
                    return Err(error);
                }
            };
            if let Err(error) = events.event_record(event, stream) {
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

    /// Whether a freed block still has foreign streams without a recorded event.
    fn has_unrecorded_frees(&self) -> bool {
        self.blocks
            .values()
            .any(|b| !b.allocated && !b.stream_uses.is_empty())
    }

    /// Retry event recording for blocks whose earlier `free` failed while recording a
    /// foreign-stream event (only with `retry_failed_records`).
    fn retry_pending_frees<E: Events + ?Sized>(&mut self, events: &mut E) -> Result<(), E::Error> {
        if !self.retry_failed_records {
            return Ok(());
        }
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
                self.insert_events(events, id)?;
            }
        }
        Ok(())
    }

    /// `process_events`: retire completed events, per stream in record order.
    fn process_events<E: Events + ?Sized>(&mut self, events: &mut E) -> Result<(), E::Error> {
        let streams: Vec<u64> = self.events.keys().copied().collect();
        for stream in streams {
            while let Some(&(event, block)) = self.events.get(&stream).and_then(|q| q.front()) {
                if !events.event_query(event)? {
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

    /// `synchronize_and_free_events`: wait for every recorded event and retire its block.
    pub fn synchronize_and_free_events<E: Events + ?Sized>(
        &mut self,
        events: &mut E,
    ) -> Result<(), E::Error> {
        self.stats.num_sync_all_streams += 1;
        loop {
            self.retry_pending_frees(events)?;
            let streams: Vec<u64> = self.events.keys().copied().collect();
            for stream in streams {
                while let Some(&(event, block)) = self.events.get(&stream).and_then(|q| q.front()) {
                    events.event_synchronize(event)?;
                    self.retire_event(stream, event, block);
                }
                self.events.remove(&stream);
            }
            if !self.retry_failed_records || !self.has_unrecorded_frees() {
                return Ok(());
            }
        }
    }

    /// Destroy every event the core holds: idle ones and ones still queued for retirement.
    /// For allocator teardown only.
    pub fn destroy_events<E: Events + ?Sized>(&mut self, events: &mut E) {
        for event in std::mem::take(&mut self.event_pool) {
            events.event_destroy(event);
        }
        for (_, queue) in std::mem::take(&mut self.events) {
            for (event, _) in queue {
                events.event_destroy(event);
            }
        }
    }

    /// Forget every block (allocator teardown, after the backend released all segments).
    pub fn clear_blocks(&mut self) {
        self.blocks.clear();
        self.pools = [BlockPool::default(), BlockPool::default()];
        self.allocated_blocks.clear();
        self.active_blocks.clear();
        self.stats.allocated_bytes = 0;
        self.stats.active_bytes = 0;
    }
}

/// One free mapped block of the request's pool in a `T4A_CACHING_TRACE_BLOCKS` line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TraceFreeBlock {
    stream: u64,
    size: usize,
    segment: SegmentId,
    offset: Option<usize>,
}

/// The free mapped blocks of `pool`, sorted by stream and address, with offsets resolved now
/// (before any allocation or cache release can destroy the segment).
fn snapshot_free_blocks(
    core: &BlockCore,
    pool: usize,
    segment_base: impl Fn(SegmentId) -> Option<u64>,
) -> Vec<TraceFreeBlock> {
    let mut free: Vec<_> = core.pools[pool]
        .blocks
        .values()
        .map(|&id| {
            let b = core.b(id);
            TraceFreeBlock {
                stream: b.stream,
                size: b.size,
                segment: b.segment,
                offset: segment_base(b.segment).map(|base| (b.ptr - base) as usize),
            }
        })
        .collect();
    free.sort_unstable_by_key(|b| (b.stream, b.segment, b.offset));
    free
}

/// Format the `T4A_CACHING_TRACE_BLOCKS` line for one allocation request.
fn format_trace_blocks_line(
    orig_size: usize,
    size: usize,
    stream: u64,
    pool: usize,
    path: &str,
    free: &[TraceFreeBlock],
) -> String {
    let pool_name = if pool == LARGE { "large" } else { "small" };
    let list: Vec<String> = free
        .iter()
        .map(|b| {
            let off = match b.offset {
                Some(off) => off.to_string(),
                None => "?".to_string(),
            };
            format!(
                "(stream={},size={},seg={},off={})",
                b.stream, b.size, b.segment, off
            )
        })
        .collect();
    format!(
        "[t4a-caching-trace-blocks] req={} rounded={} stream={} pool={} path={} nfree={} free=[{}]",
        orig_size,
        size,
        stream,
        pool_name,
        path,
        list.len(),
        list.join(", ")
    )
}

/// Whether `T4A_CACHING_TRACE_BLOCKS` is set to a value other than empty or `0`.
fn trace_blocks_enabled() -> bool {
    std::env::var(TRACE_BLOCKS_ENV)
        .ok()
        .is_some_and(|value| !value.is_empty() && value != "0")
}

/// `release_cached_blocks` for the default pools: synchronise every outstanding event so
/// retired blocks return to their pools, then release idle ranges of the large pool and then
/// of the small pool.
pub fn release_cached_blocks<B: Backend + ?Sized>(
    core: &mut BlockCore,
    backend: &mut B,
) -> Result<(), B::Error> {
    core.synchronize_and_free_events(backend.events())?;
    backend.release_pool(core, LARGE)?;
    backend.release_pool(core, SMALL)
}

/// `DeviceCachingAllocator::malloc`: reuse a cached block of the stream, else get a new one
/// from the backend, else release the cache and retry once; then split off the remainder.
pub fn malloc<B: Backend + ?Sized>(
    core: &mut BlockCore,
    backend: &mut B,
    orig_size: usize,
    stream: u64,
) -> Result<u64, B::Error> {
    let trace = trace_blocks_enabled();
    let rounded = BlockCore::round_size(orig_size);
    let trace_free_at = |backend: &B, core: &BlockCore, pool: usize| -> Vec<TraceFreeBlock> {
        if trace {
            snapshot_free_blocks(core, pool, |segment| backend.segment_base(segment))
        } else {
            Vec::new()
        }
    };
    let emit = |backend: &B, size: usize, pool: usize, path: &str, free: &[TraceFreeBlock]| {
        if trace {
            let line = format_trace_blocks_line(orig_size, size, stream, pool, path, free);
            backend.emit_trace_line(&line);
        }
    };
    let early_size = rounded.unwrap_or(orig_size);
    let early_pool = BlockCore::get_pool(early_size);

    // prepare_for_malloc (no active captures).
    if let Err(error) = core.retry_pending_frees(backend.events()) {
        let free = trace_free_at(backend, core, early_pool);
        emit(backend, early_size, early_pool, "error_prepare", &free);
        return Err(error);
    }
    if let Err(error) = core.process_events(backend.events()) {
        let free = trace_free_at(backend, core, early_pool);
        emit(backend, early_size, early_pool, "error_prepare", &free);
        return Err(error);
    }

    let Some(size) = rounded else {
        core.stats.num_ooms += 1;
        let free = trace_free_at(backend, core, early_pool);
        emit(backend, early_size, early_pool, "oom_round_size", &free);
        return Err(B::out_of_memory(orig_size));
    };
    let pool = BlockCore::get_pool(size);
    let trace_free = trace_free_at(backend, core, pool);
    let pre_segments: HashSet<SegmentId> = if trace {
        core.blocks.values().map(|b| b.segment).collect()
    } else {
        HashSet::new()
    };
    let mut params = AllocParams {
        stream,
        size,
        pool,
        block: None,
    };
    let emit_trace = |backend: &B, path: &str| {
        emit(backend, size, pool, path, &trace_free);
    };

    // First, try to get a block from the existing pool.
    let mut block_found = core.get_free_block(&mut params);
    let reused = block_found;
    let mut retried = false;

    // Can't reuse an existing block; try to get a new one.
    if !block_found {
        backend.trace_alloc_block_fallback(core, orig_size, &params, "initial");
        block_found = match alloc_block(core, backend, &mut params, false) {
            Ok(found) => found,
            Err(error) => {
                emit_trace(backend, "error");
                return Err(error);
            }
        };
        // `release_available_cached_blocks` returns at once with the default (unlimited)
        // `max_split_size`, so the next step is releasing the whole cache.
        if !block_found {
            if let Err(error) = release_cached_blocks(core, backend) {
                emit_trace(backend, "error_release");
                return Err(error);
            }
            retried = true;
            backend.trace_alloc_block_fallback(core, orig_size, &params, "after_release_cached");
            block_found = match alloc_block(core, backend, &mut params, true) {
                Ok(found) => found,
                Err(error) => {
                    emit_trace(backend, "error_retry");
                    return Err(error);
                }
            };
        }
    }

    if !block_found {
        core.stats.num_ooms += 1;
        emit_trace(backend, if retried { "oom_after_retry" } else { "oom" });
        return Err(B::out_of_memory(orig_size));
    }

    let block = params.block.expect("found");
    if trace {
        let path = if reused {
            "reuse"
        } else {
            match (retried, pre_segments.contains(&core.b(block).segment)) {
                (false, false) => "new_segment",
                (false, true) => "extend_segment",
                (true, false) => "retry_new_segment",
                (true, true) => "retry_extend_segment",
            }
        };
        emit_trace(backend, path);
    }
    let split_remainder = core.should_split(block, params.size);
    let block = core.alloc_found_block(&params, orig_size, split_remainder);
    let ptr = core.b(block).ptr;
    core.allocated_blocks.insert(ptr, block);
    Ok(ptr)
}

/// `alloc_block` with expandable segments active.
fn alloc_block<B: Backend + ?Sized>(
    core: &mut BlockCore,
    backend: &mut B,
    p: &mut AllocParams,
    is_retry: bool,
) -> Result<bool, B::Error> {
    if is_retry {
        core.stats.num_alloc_retries += 1;
    }
    p.block = backend.try_allocate(core, p.stream, p.pool, p.size)?;
    Ok(p.block.is_some())
}

#[cfg(test)]
mod tests;
