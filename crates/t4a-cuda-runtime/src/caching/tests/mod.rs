//! Host-side tests of the caching allocator over a model of the driver's VMM and event calls.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use super::*;

const MIB: usize = 1 << 20;

#[derive(Default)]
struct Model {
    log: Vec<String>,
    next_va: u64,
    next_handle: u64,
    next_event: u64,
    physical: usize,
    physical_cap: usize,
    handles: HashMap<u64, usize>,
    /// Recorded events that have not completed, with their stream.
    pending: HashMap<u64, u64>,
    live_events: HashSet<u64>,
}

#[derive(Clone)]
struct FakeDriver {
    total: usize,
    model: Arc<Mutex<Model>>,
}

impl FakeDriver {
    fn new(total: usize, physical_cap: usize) -> Self {
        Self {
            total,
            model: Arc::new(Mutex::new(Model {
                next_va: 1 << 40,
                next_handle: 1,
                next_event: 1,
                physical_cap,
                ..Model::default()
            })),
        }
    }

    fn m(&self) -> std::sync::MutexGuard<'_, Model> {
        self.model.lock().unwrap()
    }

    fn complete_all(&self) {
        self.m().pending.clear();
    }

    fn complete_stream(&self, stream: u64) {
        self.m().pending.retain(|_, s| *s != stream);
    }

    fn take_log(&self) -> Vec<String> {
        std::mem::take(&mut self.m().log)
    }
}

impl Driver for FakeDriver {
    fn total_global_mem(&self) -> usize {
        self.total
    }
    fn address_reserve(&mut self, bytes: usize) -> Result<u64> {
        let mut m = self.m();
        let ptr = m.next_va;
        m.next_va += (bytes as u64).next_multiple_of(1 << 30) + (1 << 30);
        m.log.push(format!("reserve {bytes}"));
        Ok(ptr)
    }
    fn address_free(&mut self, ptr: u64, bytes: usize) -> Result<()> {
        self.m().log.push(format!("address_free {ptr:#x} {bytes}"));
        Ok(())
    }
    fn mem_create(&mut self, bytes: usize) -> Result<Option<u64>> {
        let mut m = self.m();
        if m.physical + bytes > m.physical_cap {
            m.log.push(format!("create {bytes} oom"));
            return Ok(None);
        }
        m.physical += bytes;
        let h = m.next_handle;
        m.next_handle += 1;
        m.handles.insert(h, bytes);
        m.log.push(format!("create {bytes}"));
        Ok(Some(h))
    }
    fn mem_release(&mut self, handle: u64) -> Result<()> {
        let mut m = self.m();
        let bytes = m.handles.remove(&handle).expect("live handle");
        m.physical -= bytes;
        m.log.push("release".into());
        Ok(())
    }
    fn mem_map(&mut self, _ptr: u64, _bytes: usize, _handle: u64) -> Result<()> {
        Ok(())
    }
    fn mem_unmap(&mut self, _ptr: u64, bytes: usize) -> Result<()> {
        self.m().log.push(format!("unmap {bytes}"));
        Ok(())
    }
    fn set_access(&mut self, _ptr: u64, _bytes: usize) -> Result<()> {
        Ok(())
    }
    fn stream_synchronize(&mut self, stream: u64) -> Result<()> {
        let mut m = self.m();
        m.pending.retain(|_, s| *s != stream);
        m.log.push(format!("stream_sync {stream}"));
        Ok(())
    }
    fn event_create(&mut self) -> Result<u64> {
        let mut m = self.m();
        let e = m.next_event;
        m.next_event += 1;
        m.live_events.insert(e);
        Ok(e)
    }
    fn event_record(&mut self, event: u64, stream: u64) -> Result<()> {
        let mut m = self.m();
        m.pending.insert(event, stream);
        m.log.push(format!("event_record {stream}"));
        Ok(())
    }
    fn event_query(&mut self, event: u64) -> Result<bool> {
        Ok(!self.m().pending.contains_key(&event))
    }
    fn event_synchronize(&mut self, event: u64) -> Result<()> {
        let mut m = self.m();
        m.pending.remove(&event);
        m.log.push("event_sync".into());
        Ok(())
    }
    fn event_destroy(&mut self, event: u64) {
        self.m().live_events.remove(&event);
    }
}

fn allocator(total: usize, cap: usize) -> (CachingAllocator, FakeDriver) {
    let driver = FakeDriver::new(total, cap);
    (
        CachingAllocator::with_driver(Box::new(driver.clone())),
        driver,
    )
}

fn free_blocks(a: &CachingAllocator, pool: usize) -> Vec<(u64, usize)> {
    let state = a.lock();
    state.pools[pool]
        .blocks
        .values()
        .map(|&id| (state.b(id).ptr, state.b(id).size))
        .collect()
}

#[test]
fn torch_constants_and_rounding() {
    assert_eq!(K_SMALL_BUFFER, 2 * MIB);
    assert_eq!(K_SMALL_SIZE, MIB);
    assert_eq!(K_MIN_LARGE_ALLOC, 10 * MIB);
    assert_eq!(K_ROUND_LARGE, 2 * MIB);
    assert_eq!(LARGE_SEGMENT_SIZE, 20 * MIB);
    assert_eq!(State::round_size(0), 512);
    assert_eq!(State::round_size(1), 512);
    assert_eq!(State::round_size(512), 512);
    assert_eq!(State::round_size(513), 1024);
    assert_eq!(State::get_pool(MIB), SMALL);
    assert_eq!(State::get_pool(MIB + 512), LARGE);
    assert_eq!(State::get_allocation_size(MIB), 2 * MIB);
    assert_eq!(State::get_allocation_size(10 * MIB - 512), 20 * MIB);
    assert_eq!(State::get_allocation_size(10 * MIB + 1), 12 * MIB);
}

#[test]
fn small_requests_split_one_two_mib_page() {
    let (a, d) = allocator(64 * MIB, 64 * MIB);
    let p = a.malloc(100, 1).unwrap();
    let q = a.malloc(100, 1).unwrap();
    assert_eq!(p % 512, 0);
    assert_eq!(q, p + 512);
    let stats = a.stats();
    assert_eq!(stats.allocated_bytes, 1024);
    assert_eq!(stats.reserved_bytes, 2 * MIB as u64);
    assert_eq!(stats.segments, 1);
    // The 2 MiB page is mapped once; the rest of the reservation stays unmapped.
    let log = d.take_log();
    assert_eq!(log.iter().filter(|l| l.starts_with("create")).count(), 1);
    assert_eq!(log[0], format!("reserve {}", 72 * MIB));
}

#[test]
fn best_fit_picks_smallest_sufficient_block_of_the_stream() {
    let (a, _) = allocator(64 * MIB, 64 * MIB);
    let big = a.malloc(4096, 1).unwrap();
    let _sep1 = a.malloc(512, 1).unwrap();
    let small = a.malloc(2048, 1).unwrap();
    let _sep2 = a.malloc(512, 1).unwrap();
    a.free_ptr(big).unwrap();
    a.free_ptr(small).unwrap();
    assert_eq!(a.malloc(2048, 1).unwrap(), small);
    assert_eq!(a.malloc(1024, 1).unwrap(), big);
}

#[test]
fn freed_neighbours_coalesce() {
    let (a, _) = allocator(64 * MIB, 64 * MIB);
    let x = a.malloc(1024, 1).unwrap();
    let y = a.malloc(1024, 1).unwrap();
    let z = a.malloc(1024, 1).unwrap();
    a.free_ptr(x).unwrap();
    a.free_ptr(z).unwrap();
    assert_eq!(free_blocks(&a, SMALL).len(), 2);
    a.free_ptr(y).unwrap();
    assert_eq!(free_blocks(&a, SMALL), vec![(x, 2 * MIB)]);
    assert_eq!(a.stats().allocated_bytes, 0);
    assert_eq!(a.stats().active_bytes, 0);
}

#[test]
fn large_segment_grows_in_place() {
    let (a, _) = allocator(256 * MIB, 256 * MIB);
    let p = a.malloc(3 * MIB, 1).unwrap();
    assert_eq!(a.stats().reserved_bytes, 20 * MIB as u64);
    let q = a.malloc(15 * MIB, 1).unwrap();
    assert_eq!(q, p + 3 * MIB as u64);
    // 2 MiB left mapped; 5 MiB needs one more 20 MiB page appended right after it.
    let r = a.malloc(5 * MIB, 1).unwrap();
    assert_eq!(r, p + 18 * MIB as u64);
    let stats = a.stats();
    assert_eq!(stats.reserved_bytes, 40 * MIB as u64);
    assert_eq!(stats.segments, 1);
}

#[test]
fn blocks_are_reused_only_by_their_stream() {
    let (a, _) = allocator(64 * MIB, 64 * MIB);
    let p = a.malloc(4096, 1).unwrap();
    a.free_ptr(p).unwrap();
    let q = a.malloc(4096, 2).unwrap();
    assert_ne!(q, p);
    assert_eq!(a.stats().segments, 2);
    assert_eq!(a.malloc(4096, 1).unwrap(), p);
}

#[test]
fn recorded_stream_delays_reuse_until_its_event_completes() {
    let (a, d) = allocator(64 * MIB, 64 * MIB);
    let p = a.malloc(4096, 1).unwrap();
    a.record_stream(p, 1).unwrap(); // the allocation stream is ignored
    a.record_stream(p, 7).unwrap();
    a.free_ptr(p).unwrap();
    assert!(d.take_log().contains(&"event_record 7".to_string()));
    assert_eq!(a.stats().active_bytes, 4096);
    // Event pending: the block is not reusable, even by its own stream.
    let q = a.malloc(4096, 1).unwrap();
    assert_ne!(q, p);
    a.free_ptr(q).unwrap();
    d.complete_all();
    // process_events at the start of malloc returns the block to the pool.
    let r = a.malloc(4096, 1).unwrap();
    assert_eq!(r, p);
    assert_eq!(a.stats().active_bytes, 4096);
}

#[test]
fn oom_releases_cache_in_torch_order_then_retries_once() {
    // Physical memory for exactly two large pages.
    let (a, d) = allocator(256 * MIB, 40 * MIB);
    let cached = a.malloc(20 * MIB, 1).unwrap();
    let waiting = a.malloc(2 * MIB, 3).unwrap();
    a.record_stream(waiting, 9).unwrap();
    a.free_ptr(cached).unwrap();
    a.free_ptr(waiting).unwrap();
    d.take_log();
    // Stream 2 needs one 20 MiB page: none is left until the cache is released.
    let p = a.malloc(19 * MIB, 2).unwrap();
    assert_ne!(p, 0);
    let log = d.take_log();
    let first_oom = log.iter().position(|l| l.ends_with("oom")).unwrap();
    let event_sync = log.iter().position(|l| l == "event_sync").unwrap();
    let stream_sync = log
        .iter()
        .position(|l| l.starts_with("stream_sync"))
        .unwrap();
    let unmap = log.iter().position(|l| l.starts_with("unmap")).unwrap();
    let address_free = log
        .iter()
        .position(|l| l.starts_with("address_free"))
        .unwrap();
    let last_create = log
        .iter()
        .rposition(|l| l == &format!("create {}", 20 * MIB))
        .unwrap();
    assert!(first_oom < event_sync, "{log:?}");
    assert!(event_sync < stream_sync, "{log:?}");
    assert!(stream_sync < unmap, "{log:?}");
    assert!(unmap < address_free, "{log:?}");
    assert!(address_free < last_create, "{log:?}");
    let stats = a.stats();
    assert_eq!(stats.num_alloc_retries, 1);
    assert_eq!(stats.num_sync_all_streams, 1);
    assert_eq!(stats.num_ooms, 0);
    assert_eq!(stats.reserved_bytes, 20 * MIB as u64);
    assert_eq!(stats.segments, 1);
}

#[test]
fn oom_after_the_retry_is_reported() {
    let (a, _) = allocator(256 * MIB, 40 * MIB);
    let _held = a.malloc(20 * MIB, 1).unwrap();
    match a.malloc(30 * MIB, 1) {
        Err(Error::OutOfMemory { bytes }) => assert_eq!(bytes, 30 * MIB),
        other => panic!("expected OutOfMemory, got {other:?}"),
    }
    let stats = a.stats();
    assert_eq!(stats.num_ooms, 1);
    assert_eq!(stats.num_alloc_retries, 1);
    assert_eq!(stats.reserved_bytes, 20 * MIB as u64);
}

#[test]
fn request_larger_than_a_segment_reserve_is_out_of_memory() {
    let (a, _) = allocator(16 * MIB, 1 << 40);
    assert!(matches!(
        a.malloc(64 * MIB, 1),
        Err(Error::OutOfMemory { .. })
    ));
}

#[test]
fn empty_cache_returns_every_page_and_segment() {
    let (a, d) = allocator(64 * MIB, 64 * MIB);
    let p = a.malloc(4096, 1).unwrap();
    let q = a.malloc(3 * MIB, 1).unwrap();
    a.free_ptr(p).unwrap();
    a.free_ptr(q).unwrap();
    a.empty_cache().unwrap();
    let stats = a.stats();
    assert_eq!(stats.reserved_bytes, 0);
    assert_eq!(stats.segments, 0);
    assert_eq!(d.m().physical, 0);
}

#[test]
fn empty_cache_keeps_pages_of_live_blocks() {
    let (a, _) = allocator(64 * MIB, 64 * MIB);
    let p = a.malloc(4096, 1).unwrap();
    let q = a.malloc(3 * MIB, 1).unwrap();
    a.free_ptr(q).unwrap();
    a.empty_cache().unwrap();
    let stats = a.stats();
    assert_eq!(stats.reserved_bytes, 2 * MIB as u64);
    assert_eq!(stats.segments, 1);
    a.free_ptr(p).unwrap();
}

#[test]
fn hook_contract() {
    let (a, _) = allocator(64 * MIB, 64 * MIB);
    assert!(matches!(
        DeviceAllocator::allocate(&a, 64, 1024, 1),
        Err(Error::Unsupported { .. })
    ));
    let p = DeviceAllocator::allocate(&a, 64, 512, 1).unwrap();
    assert_eq!(p % 512, 0);
    assert_eq!(a.usage(), (512, 2 * MIB as u64));
    DeviceAllocator::free(&a, p, 64, 1);
    assert_eq!(a.usage(), (0, 2 * MIB as u64));
    DeviceAllocator::close(&a);
    assert_eq!(a.usage(), (0, 0));
    assert!(matches!(a.free_ptr(p), Err(Error::InvalidArgument { .. })));
}

#[test]
fn insert_events_records_one_event_per_stream() {
    let (a, d) = allocator(64 * MIB, 64 * MIB);
    let p = a.malloc(4096, 1).unwrap();
    // Duplicate streams and the allocation stream itself must not record extra events.
    a.record_stream(p, 1).unwrap();
    a.record_stream(p, 9).unwrap();
    a.record_stream(p, 7).unwrap();
    a.record_stream(p, 7).unwrap();
    d.take_log();
    a.free_ptr(p).unwrap();
    assert_eq!(
        d.take_log(),
        vec!["event_record 7".to_string(), "event_record 9".to_string()]
    );
    assert_eq!(d.m().live_events.len(), 2);
    assert_eq!(a.stats().allocated_bytes, 0);
    assert_eq!(a.stats().active_bytes, 4096);

    // Completing only one recorded stream leaves the block active until the other completes too.
    d.complete_stream(7);
    let q = a.malloc(4096, 1).unwrap();
    assert_ne!(q, p);
    assert_eq!(a.stats().active_bytes, 8192);
    a.free_ptr(q).unwrap();

    // Completing the second stream retires the last event and makes `p` reusable.
    d.complete_stream(9);
    let r = a.malloc(4096, 1).unwrap();
    assert_eq!(r, p);
    assert_eq!(a.stats().active_bytes, 4096);
}

#[test]
fn equal_size_tie_break_orders_by_key_and_prefers_non_expandable() {
    // 1. Two equal-sized free blocks in the same segment with no unmapped neighbour:
    //    `SizeKey = (stream, size, registration_counter, ptr)` picks the lower address
    //    regardless of free order.
    let (a, _) = allocator(64 * MIB, 64 * MIB);
    let first = a.malloc(4096, 1).unwrap();
    let _sep1 = a.malloc(512, 1).unwrap();
    let second = a.malloc(4096, 1).unwrap();
    let _sep2 = a.malloc(512, 1).unwrap();
    assert!(first < second);
    a.free_ptr(second).unwrap();
    a.free_ptr(first).unwrap();
    assert_eq!(a.malloc(4096, 1).unwrap(), first);
    assert_eq!(a.malloc(4096, 1).unwrap(), second);

    // 2. Two equal-sized free blocks where the lower-address block borders an unmapped hole:
    //    `get_free_block`'s expandable-size walk prefers the non-expandable block so the
    //    expandable one stays free to grow into the unmapped range.
    let (a, _) = allocator(64 * MIB, 64 * MIB);
    let _p0a = a.malloc(MIB, 1).unwrap();
    let p0b = a.malloc(MIB, 1).unwrap();
    let p1a = a.malloc(MIB, 1).unwrap();
    let p1b = a.malloc(MIB, 1).unwrap();
    let _p2a = a.malloc(512 * 1024, 1).unwrap();
    let p2mid = a.malloc(MIB, 1).unwrap();
    let _p2c = a.malloc(512 * 1024, 1).unwrap();

    // Free [1 MiB..4 MiB] and unmap the middle 2 MiB page [2 MiB..4 MiB].
    a.free_ptr(p0b).unwrap();
    a.free_ptr(p1a).unwrap();
    a.free_ptr(p1b).unwrap();
    a.empty_cache().unwrap();

    // Now free `p2mid` (1 MiB, bounded on both sides by live blocks).
    a.free_ptr(p2mid).unwrap();
    assert!(p0b < p2mid);
    assert_eq!(free_blocks(&a, SMALL), vec![(p0b, MIB), (p2mid, MIB)]);

    // `p0b` has expandable size 3 MiB vs `p2mid`'s 1 MiB, so `p2mid` wins the tie.
    assert_eq!(a.malloc(MIB, 1).unwrap(), p2mid);
    assert_eq!(a.malloc(MIB, 1).unwrap(), p0b);
}

#[test]
fn caching_trace_records_only_ge_8gib_alloc_block_misses() {
    const GIB: usize = 1 << 30;
    let (a, _) = allocator(64 * GIB, 48 * GIB);

    // Hold two live 8 GiB blocks on stream 1 and create a free block on stream 1 plus an 8 GiB
    // free block on stream 2 (which stream 1 cannot reuse).
    let live1 = a.malloc(8 * GIB, 1).unwrap();
    let hole_s1 = a.malloc(4 * GIB, 1).unwrap();
    let live2 = a.malloc(8 * GIB, 1).unwrap();
    a.free_ptr(hole_s1).unwrap();

    let free_s2 = a.malloc(8 * GIB, 2).unwrap();
    a.free_ptr(free_s2).unwrap();

    // Below 8 GiB rounded size: never recorded even when `alloc_block` runs.
    let mut small_trace = TraceBuffer::with_capacity(TRACE_INITIAL_BLOCK_CAP);
    let small_ptr = a
        .lock()
        .malloc(8 * GIB - K_MIN_BLOCK_SIZE, 3, Some(&mut small_trace))
        .unwrap();
    assert!(small_trace.is_empty());
    a.free_ptr(small_ptr).unwrap();

    // Rounded to 8 GiB (raw request is 8 GiB - 100) on stream 1: `get_free_block` misses,
    // so `alloc_block` records one header and every free block in the large pool without
    // reallocating `TraceBuffer::blocks`.
    let raw_req = 8 * GIB - 100;
    let mut miss_trace = TraceBuffer::with_capacity(TRACE_INITIAL_BLOCK_CAP);
    let cap_before = miss_trace.blocks.capacity();
    let ptr3 = a.lock().malloc(raw_req, 1, Some(&mut miss_trace)).unwrap();
    assert_eq!(miss_trace.blocks.capacity(), cap_before);
    assert_eq!(miss_trace.header_count, 1);

    let mut rendered = Vec::new();
    miss_trace.write_to(&mut rendered).unwrap();
    let text = String::from_utf8(rendered).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    // Header + 3 free blocks in the large pool (stream 1 hole, stream 1 tail, stream 2 8 GiB,
    // stream 3 ~8 GiB) => verify exact header fields and free block count match.
    let expected_free_blocks = miss_trace.headers[0].unwrap().free_blocks;
    assert_eq!(lines.len(), 1 + expected_free_blocks);
    assert!(
        lines[0].contains(&format!("request_bytes={raw_req}")),
        "{}",
        lines[0]
    );
    assert!(
        lines[0].contains(&format!("rounded_bytes={}", 8 * GIB)),
        "{}",
        lines[0]
    );
    assert!(lines[0].contains("stream=0x1"), "{}", lines[0]);
    assert!(lines[0].contains("pool=large"), "{}", lines[0]);
    assert!(lines[0].contains("live_blocks=2"), "{}", lines[0]);
    assert!(lines[0].contains("live_blocks_ge_8gib=2"), "{}", lines[0]);
    assert!(lines[0].contains("retry=false"), "{}", lines[0]);
    assert!(
        lines[1..].iter().any(|l| {
            l.contains(&format!("size={}", 4 * GIB))
                && l.contains(&format!("offset={}", 8 * GIB))
                && l.contains("expandable=true")
                && l.contains("in_use=false")
                && l.contains("stream=0x1")
        }),
        "{text}"
    );
    assert!(
        lines[1..]
            .iter()
            .any(|l| l.contains("stream=0x2") && l.contains("in_use=false")),
        "{text}"
    );

    // Freeing `ptr3` and re-requesting 8 GiB on stream 1 hits `get_free_block`, so NO trace is
    // recorded.
    a.free_ptr(ptr3).unwrap();
    let mut hit_trace = TraceBuffer::with_capacity(TRACE_INITIAL_BLOCK_CAP);
    let ptr3_reused = a.lock().malloc(8 * GIB, 1, Some(&mut hit_trace)).unwrap();
    assert_eq!(ptr3_reused, ptr3);
    assert!(hit_trace.is_empty());

    // Keep live blocks alive until the end.
    a.free_ptr(live1).unwrap();
    a.free_ptr(live2).unwrap();
    a.free_ptr(ptr3_reused).unwrap();
}

#[test]
fn caching_trace_records_retry_after_oom_cache_release() {
    const GIB: usize = 1 << 30;
    // Each 8 GiB allocation maps 410 * 20 MiB = 8200 MiB. Cap physical memory to exactly two
    // such mappings (16400 MiB): stream 2 caches 8 GiB, stream 1 holds 8 GiB, and stream 1's
    // second 8 GiB request forces OOM -> release_cached_blocks -> retry.
    let two_8gib_pages = 2 * (8 * GIB).div_ceil(LARGE_SEGMENT_SIZE) * LARGE_SEGMENT_SIZE;
    let (a, _) = allocator(32 * GIB, two_8gib_pages);
    let cached_s2 = a.malloc(8 * GIB, 2).unwrap();
    a.free_ptr(cached_s2).unwrap();
    let live_s1 = a.malloc(8 * GIB, 1).unwrap();

    let mut trace = TraceBuffer::with_capacity(TRACE_INITIAL_BLOCK_CAP);
    let ptr = a.lock().malloc(8 * GIB, 1, Some(&mut trace)).unwrap();
    assert_ne!(ptr, 0);
    assert_eq!(trace.header_count, 2);

    let mut rendered = Vec::new();
    trace.write_to(&mut rendered).unwrap();
    let text = String::from_utf8(rendered).unwrap();
    assert!(text.contains("retry=false"), "{text}");
    assert!(text.contains("retry=true"), "{text}");

    a.free_ptr(live_s1).unwrap();
    a.free_ptr(ptr).unwrap();
}
