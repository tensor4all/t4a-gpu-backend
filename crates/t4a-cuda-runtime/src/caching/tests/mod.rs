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
    /// Optional stream on which `event_record` fails (for mid-set error tests).
    fail_event_record_on: Option<u64>,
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
        if m.fail_event_record_on == Some(stream) {
            m.log.push(format!("event_record_fail {stream}"));
            return Err(Error::invalid("injected event_record failure"));
        }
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
    // The allocator remains usable after `close()`.
    let q = DeviceAllocator::allocate(&a, 64, 512, 1).unwrap();
    assert_eq!(q % 512, 0);
    assert_eq!(a.usage(), (512, 2 * MIB as u64));
    DeviceAllocator::free(&a, q, 64, 1);
    assert_eq!(a.usage(), (0, 2 * MIB as u64));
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
fn mid_set_event_record_failure_keeps_block_out_of_cache() {
    let (a, d) = allocator(64 * MIB, 64 * MIB);
    let p = a.malloc(4096, 1).unwrap();
    let neighbor = a.malloc(4096, 1).unwrap();
    a.record_stream(p, 7).unwrap();
    a.record_stream(p, 9).unwrap();
    d.m().fail_event_record_on = Some(9);
    d.take_log();

    // Stream 7 records an event; stream 9 fails.
    assert!(a.free_ptr(p).is_err());
    assert_eq!(
        d.take_log(),
        vec![
            "event_record 7".to_string(),
            "event_record_fail 9".to_string()
        ]
    );

    // Completing stream 7's event must NOT return `p` to the free pool because stream 9's use
    // was never guarded by an event.
    d.complete_stream(7);
    a.free_ptr(neighbor).unwrap();
    let q = a.malloc(4096, 1).unwrap();
    assert_eq!(q, neighbor);
    let r = a.malloc(4096, 1).unwrap();
    assert_ne!(r, p);
    assert_eq!(a.stats().active_bytes, 3 * 4096);
    a.free_ptr(q).unwrap();
    a.free_ptr(r).unwrap();
}

#[test]
fn large_and_small_pool_boundary_isolation() {
    let (a, d) = allocator(256 * MIB, 256 * MIB);
    // Exact boundary: `K_SMALL_SIZE` (1 MiB) uses the small pool (2 MiB pages);
    // `K_SMALL_SIZE + 1` rounds to `1 MiB + 512 B` and uses the large pool (20 MiB pages).
    let small = a.malloc(K_SMALL_SIZE, 1).unwrap();
    assert_eq!(a.stats().reserved_bytes, K_SMALL_BUFFER as u64);
    assert_eq!(a.stats().segments, 1);

    let large = a.malloc(K_SMALL_SIZE + 1, 1).unwrap();
    assert_eq!(
        a.stats().reserved_bytes,
        (K_SMALL_BUFFER + LARGE_SEGMENT_SIZE) as u64
    );
    assert_eq!(a.stats().segments, 2);
    assert_eq!(
        a.stats().allocated_bytes,
        (K_SMALL_SIZE + K_SMALL_SIZE + K_MIN_BLOCK_SIZE) as u64
    );

    // Freeing the large block cannot satisfy a small request, and freeing the small block cannot
    // satisfy a large request.
    a.free_ptr(large).unwrap();
    let small2 = a.malloc(K_SMALL_SIZE, 1).unwrap();
    assert_eq!(small2, small + K_SMALL_SIZE as u64);
    a.free_ptr(small).unwrap();
    a.free_ptr(small2).unwrap();
    assert_eq!(free_blocks(&a, SMALL), vec![(small, K_SMALL_BUFFER)]);
    assert_eq!(free_blocks(&a, LARGE), vec![(large, LARGE_SEGMENT_SIZE)]);

    let large2 = a.malloc(K_SMALL_SIZE + 512, 1).unwrap();
    assert_eq!(large2, large);
    assert_eq!(
        d.take_log()
            .iter()
            .filter(|l| l.starts_with("create"))
            .count(),
        2
    );
    a.free_ptr(large2).unwrap();
}

#[test]
fn split_and_merge_parity_for_expandable_large_pool() {
    let (a, _) = allocator(256 * MIB, 256 * MIB);
    let base = a.malloc(LARGE_SEGMENT_SIZE, 1).unwrap();
    a.free_ptr(base).unwrap();

    // With expandable segments active, PyTorch's `should_split` splits large-pool blocks down to
    // `K_MIN_BLOCK_SIZE` (512 B), unlike the non-expandable large pool (`remaining > 1 MiB`).
    let almost_page = LARGE_SEGMENT_SIZE - K_MIN_BLOCK_SIZE;
    let first = a.malloc(almost_page, 1).unwrap();
    assert_eq!(first, base);
    assert_eq!(
        free_blocks(&a, LARGE),
        vec![(base + almost_page as u64, K_MIN_BLOCK_SIZE)]
    );

    // Freeing `first` coalesces with the 512 B tail remainder, but never merges with the adjacent
    // unmapped virtual range.
    a.free_ptr(first).unwrap();
    assert_eq!(free_blocks(&a, LARGE), vec![(base, LARGE_SEGMENT_SIZE)]);

    // Exact-size allocation does not split (0-byte remainder).
    let exact = a.malloc(LARGE_SEGMENT_SIZE, 1).unwrap();
    assert_eq!(exact, base);
    assert!(free_blocks(&a, LARGE).is_empty());
    a.free_ptr(exact).unwrap();

    // Three-way merge: [a][b][c] -> free a, free c, free b -> single coalesced 20 MiB block.
    let p1 = a.malloc(4 * MIB, 1).unwrap();
    let p2 = a.malloc(6 * MIB, 1).unwrap();
    let p3 = a.malloc(10 * MIB, 1).unwrap();
    assert_eq!(p1, base);
    assert_eq!(p2, base + 4 * MIB as u64);
    assert_eq!(p3, base + 10 * MIB as u64);
    a.free_ptr(p1).unwrap();
    a.free_ptr(p3).unwrap();
    assert_eq!(free_blocks(&a, LARGE), vec![(p1, 4 * MIB), (p3, 10 * MIB)]);
    a.free_ptr(p2).unwrap();
    assert_eq!(free_blocks(&a, LARGE), vec![(base, LARGE_SEGMENT_SIZE)]);
}

#[test]
fn best_fit_expandable_walk_prefers_bounded_block_over_smaller_tail() {
    let (a, _) = allocator(512 * MIB, 512 * MIB);
    // Lay out one large segment:
    //   [0..20M: live] [20M..48M: 28M bounded free] [48M..68M: live] [68M..80M: 12M tail free]
    // The 12 MiB tail borders the unmapped reserve (~576 MiB), so its `expandable_size` is huge,
    // while the 28 MiB interior block is bounded (`expandable_size = 28 MiB`).
    let _pin0 = a.malloc(20 * MIB, 1).unwrap();
    let bounded = a.malloc(28 * MIB, 1).unwrap();
    let _pin1 = a.malloc(20 * MIB, 1).unwrap();
    let tail_pad = a.malloc(12 * MIB, 1).unwrap();
    assert_eq!(a.stats().reserved_bytes, 80 * MIB as u64);
    a.free_ptr(bounded).unwrap();
    a.free_ptr(tail_pad).unwrap();

    assert_eq!(
        free_blocks(&a, LARGE),
        vec![(tail_pad, 12 * MIB), (bounded, 28 * MIB)]
    );

    // Request 10 MiB: `lower_bound` lands on the 12 MiB tail block first, but PyTorch's
    // `expandable_size` walk advances to the bounded 28 MiB block so the expandable tail stays
    // contiguous for future growth.
    let picked = a.malloc(10 * MIB, 1).unwrap();
    assert_eq!(picked, bounded);
    assert_eq!(a.stats().reserved_bytes, 80 * MIB as u64);

    // The 12 MiB tail is still intact and extends in place for a 30 MiB request (only +20 MiB).
    let grown = a.malloc(30 * MIB, 1).unwrap();
    assert_eq!(grown, tail_pad);
    assert_eq!(a.stats().reserved_bytes, 100 * MIB as u64);
}

#[test]
fn segment_tail_unmap_only_on_cache_release_and_lowest_address_remap() {
    let (a, d) = allocator(512 * MIB, 512 * MIB);
    // Map 4 large pages (80 MiB):
    //   [0..10M: pin0] [10M..50M: hole (spans full page 20M..40M)] [50M..60M: pin1] [60M..80M: tail]
    let pin0 = a.malloc(10 * MIB, 1).unwrap();
    let mid = a.malloc(40 * MIB, 1).unwrap();
    let pin1 = a.malloc(10 * MIB, 1).unwrap();
    let tail = a.malloc(20 * MIB, 1).unwrap();
    assert_eq!(a.stats().reserved_bytes, 80 * MIB as u64);

    // Freeing interior and tail blocks must NOT unmap physical pages (PyTorch parity: `free_block`
    // never unmaps; unmapping runs only in `release_cached_blocks`).
    a.free_ptr(mid).unwrap();
    a.free_ptr(tail).unwrap();
    assert_eq!(a.stats().reserved_bytes, 80 * MIB as u64);
    assert_eq!(a.stats().num_device_free, 0);

    // `empty_cache` unmaps only wholly free 20 MiB pages:
    //   - `mid` [10M..50M] -> keeps before_free [10M..20M] & after_free [40M..50M], unmaps [20M..40M]
    //   - `tail` [60M..80M] -> unmaps [60M..80M]
    d.take_log();
    a.empty_cache().unwrap();
    assert_eq!(a.stats().reserved_bytes, 40 * MIB as u64);
    assert_eq!(a.stats().num_device_free, 2);
    assert_eq!(
        free_blocks(&a, LARGE),
        vec![
            (pin0 + 10 * MIB as u64, 10 * MIB),
            (pin0 + 40 * MIB as u64, 10 * MIB)
        ]
    );

    // Remapping a 35 MiB request uses `find_expandable_block`, which scans `pool.unmapped` from
    // the lowest address, backs up to `prev` (`before_free` [10M..20M]), maps [20M..40M], merges
    // with BOTH `before_free` [10M..20M] and `after_free` [40M..50M] into a 40 MiB block, and
    // satisfies the request inside the interior gap without touching the tail [60M..80M]!
    let remapped = a.malloc(35 * MIB, 1).unwrap();
    assert_eq!(remapped, mid);
    assert_eq!(a.stats().reserved_bytes, 60 * MIB as u64);
    assert_eq!(
        free_blocks(&a, LARGE),
        vec![(mid + 35 * MIB as u64, 5 * MIB)]
    );
    let _ = pin1;
}

#[test]
fn fixed_trace_n30m14_step158_to_159_reproduces_growth_and_ws_first_avoids_it() {
    const GIB: usize = 1 << 30;
    // 8,589,934,592 B (an 8 GiB complex64 tensor).
    const TENSOR_8G: usize = 8 * GIB;
    // Exact `CUTENSOR_PLAN_REQUIRED_WORKSPACE` measured on A100 in tenferro-rs#3030:
    // 8 GiB + 32 KiB = 8,589,967,360 B (32 KiB larger than an 8 GiB tensor).
    const CUTENSOR_WS_8G: usize = 8_589_967_360;
    const SMALL_WS: usize = 32 * MIB;
    const A100_80G: usize = 80 * GIB;

    // 1. Reproduce the exact A100 step 158 -> 159 `+6.11 GiB` jump (25.90 GiB -> 32.01 GiB):
    //    Up to step 158, 26,520 MiB (25.90 GiB, 1,326 x 20 MiB pages) is mapped with the live
    //    8 GiB tensor sitting at [16 GiB .. 24 GiB], leaving:
    //      - [0 .. 16 GiB]           (16.00 GiB bounded free)
    //      - [16 GiB .. 24 GiB]      (8.00 GiB live input tensor)
    //      - [24 GiB .. 26,520 MiB]  (1,944 MiB ~= 1.90 GiB expandable tail)
    {
        let (a, _) = allocator(A100_80G, A100_80G);
        let slot0 = a.malloc(TENSOR_8G, 1).unwrap();
        let slot1 = a.malloc(TENSOR_8G, 1).unwrap();
        let live_in = a.malloc(TENSOR_8G, 1).unwrap();
        let tail_seed = a.malloc(1_944 * MIB, 1).unwrap();
        assert_eq!(a.stats().reserved_bytes, 26_520 * MIB as u64);
        a.free_ptr(slot0).unwrap();
        a.free_ptr(slot1).unwrap();
        a.free_ptr(tail_seed).unwrap();
        assert_eq!(
            free_blocks(&a, LARGE),
            vec![(tail_seed, 1_944 * MIB), (slot0, 16 * GIB)]
        );

        // Step 159 with tenferro-rs's output-before-workspace order:
        //   (a) `alloc(output = 8 GiB)` front-splits [0..16 GiB] into [0..8 GiB] + [8..16 GiB].
        let out = a.malloc(TENSOR_8G, 1).unwrap();
        assert_eq!(out, slot0);
        //   (b) `alloc(ws = 8 GiB + 32 KiB)` misses the 8.00 GiB hole by 32 KiB and extends the
        //       1,944 MiB tail by 313 x 20 MiB = 6,260 MiB (+6.11 GiB) to 32,780 MiB (32.01 GiB).
        let ws = a.malloc(CUTENSOR_WS_8G, 1).unwrap();
        assert_eq!(ws, tail_seed);
        assert_eq!(a.stats().reserved_bytes, 32_780 * MIB as u64);
        a.free_ptr(ws).unwrap();
        a.free_ptr(live_in).unwrap();
        a.free_ptr(out).unwrap();
    }

    // 2. Same layout with torch.einsum-style exact 8.00 GiB scratch (no +32 KiB):
    //    [0..16 GiB] splits into two exact 8.00 GiB blocks with 0 bytes of segment growth.
    {
        let (a, _) = allocator(A100_80G, A100_80G);
        let slot0 = a.malloc(TENSOR_8G, 1).unwrap();
        let slot1 = a.malloc(TENSOR_8G, 1).unwrap();
        let live_in = a.malloc(TENSOR_8G, 1).unwrap();
        let tail_seed = a.malloc(1_944 * MIB, 1).unwrap();
        a.free_ptr(slot0).unwrap();
        a.free_ptr(slot1).unwrap();
        a.free_ptr(tail_seed).unwrap();

        let scratch = a.malloc(TENSOR_8G, 1).unwrap();
        let out = a.malloc(TENSOR_8G, 1).unwrap();
        assert_eq!(scratch, slot0);
        assert_eq!(out, slot1);
        assert_eq!(a.stats().reserved_bytes, 26_520 * MIB as u64);
        a.free_ptr(scratch).unwrap();
        a.free_ptr(live_in).unwrap();
        a.free_ptr(out).unwrap();
    }

    // 3. Multi-step n30m14 allocation sequence (contraction + post-contraction transpose trace)
    //    comparing output-first and workspace-first (with the real 8 GiB + 32 KiB workspace)
    //    against torch's expandable-segment allocator (exact 8.00 GiB scratch):
    //      - Prelude establishes 1,290 MiB of earlier large-pool activity + first 8 GiB tensor.
    //      - Two 8 GiB contractions (steps 118, 121), an intermediate 8 GiB contraction, a
    //        contraction+transpose step (step 142), and the subsequent 8 GiB contraction (step 159).
    //
    //    Acceptance condition (replaces "step 159 is flat"):
    //      Across the whole n30m14 allocation sequence, reserved bytes at every step stay
    //      comparable to what torch's expandable-segment allocator reserves (within 1.05x of
    //      torch at each step) and within the fixed peak baseline.
    //    Fixed baselines (unchanged, tenferro-rs#3030):
    //      - peak <= 29,184 MiB (28.5 GiB)
    //      - steady <= 0.92 s
    //      - within 1.05x of torch
    //      - fidelity match
    //    Failing reference (NOT a passing baseline):
    //      - WORKSPACE_MIN: 27,055 MiB at 1.6 s (tenferro-rs#3030 job 11412; fails steady <= 0.92 s
    //        and within 1.05x of torch).
    const PEAK_BASELINE_BYTES: u64 = 29_184 * MIB as u64;

    let run_contraction_trace = |workspace_first: bool, large_ws_bytes: usize| -> Vec<u64> {
        let (a, _) = allocator(A100_80G, A100_80G);
        let mut reserved_by_step = Vec::with_capacity(6);
        let prelude = a.malloc(1_290 * MIB, 1).unwrap();
        let mut live = a.malloc(TENSOR_8G, 1).unwrap();
        a.free_ptr(prelude).unwrap();
        reserved_by_step.push(a.stats().reserved_bytes);

        let mut step = |live: &mut u64, ws_bytes: usize, transpose: bool| {
            let out = if workspace_first {
                let ws = a.malloc(ws_bytes, 1).unwrap();
                let out = a.malloc(TENSOR_8G, 1).unwrap();
                a.free_ptr(ws).unwrap();
                out
            } else {
                let out = a.malloc(TENSOR_8G, 1).unwrap();
                let ws = a.malloc(ws_bytes, 1).unwrap();
                a.free_ptr(ws).unwrap();
                out
            };
            let next_live = if transpose {
                let tr = a.malloc(TENSOR_8G, 1).unwrap();
                a.free_ptr(out).unwrap();
                tr
            } else {
                out
            };
            a.free_ptr(*live).unwrap();
            *live = next_live;
            reserved_by_step.push(a.stats().reserved_bytes);
        };

        step(&mut live, large_ws_bytes, false); // step 118
        step(&mut live, large_ws_bytes, false); // step 121
        step(&mut live, SMALL_WS, false); // intermediate 8 GiB contraction
        step(&mut live, large_ws_bytes, true); // contraction + transpose_to_labels
        step(&mut live, large_ws_bytes, false); // step 159
        a.free_ptr(live).unwrap();
        reserved_by_step
    };

    let within_torch_expandable_budget = |candidate: &[u64], torch_ref: &[u64]| -> bool {
        assert_eq!(candidate.len(), torch_ref.len());
        candidate.iter().zip(torch_ref).all(|(&reserved, &torch)| {
            reserved <= PEAK_BASELINE_BYTES && u128::from(reserved) * 100 <= u128::from(torch) * 105
        })
    };

    let torch_expandable = run_contraction_trace(true, TENSOR_8G);
    let output_first = run_contraction_trace(false, CUTENSOR_WS_8G);
    let workspace_first = run_contraction_trace(true, CUTENSOR_WS_8G);

    assert!(torch_expandable.iter().all(|&r| r <= PEAK_BASELINE_BYTES));
    assert!(!within_torch_expandable_budget(
        &output_first,
        &torch_expandable
    ));
    assert_eq!(
        output_first.iter().copied().max().unwrap(),
        32_780 * MIB as u64
    );
    assert!(within_torch_expandable_budget(
        &workspace_first,
        &torch_expandable
    ));
}

#[test]
fn fallback_trace_lines_report_the_pool_free_blocks_largest_first() {
    const GIB: usize = 1 << 30;
    let (a, _) = allocator(64 * GIB, 64 * GIB);
    // Cache a 4 GiB block on stream 2 and an 8 GiB block on stream 3. `get_free_block` only
    // considers the request's stream, so a stream-1 request misses and falls back to `alloc_block`
    // even though the pool has blocks.
    let cached4 = a.malloc(4 * GIB, 2).unwrap();
    a.free_ptr(cached4).unwrap();
    let cached8 = a.malloc(8 * GIB, 3).unwrap();
    a.free_ptr(cached8).unwrap();
    let state = a.lock();
    let params = AllocParams {
        stream: 1,
        size: 4 * GIB,
        pool: LARGE,
        alloc_size: 4 * GIB,
        block: None,
    };
    let lines = state.fallback_trace_lines(4 * GIB, &params, "initial", None);
    assert_eq!(
        lines[0],
        "[t4a-caching-trace] alloc_block req=4294967296 rounded=4294967296 stream=1 pool=large attempt=initial nfree=2 shown=2 filtered=false"
    );
    assert_eq!(lines.len(), 3);
    assert!(
        lines[1].starts_with("[t4a-caching-trace] free stream=3 size="),
        "{}",
        lines[1]
    );
    assert!(lines[1].contains(" off=0 seg_base=0x"), "{}", lines[1]);
    assert!(lines[1].contains(" seg_size="), "{}", lines[1]);
    assert!(lines[1].contains(" expandable=true"), "{}", lines[1]);
    // The 8 GiB free block carries alloc/free caller tags; the 4 GiB block does not.
    assert!(lines[1].contains(" alloc_caller="), "{}", lines[1]);
    assert!(lines[1].contains(" free_caller="), "{}", lines[1]);
    assert!(!lines[2].contains(" alloc_caller="), "{}", lines[2]);
    assert!(
        lines[2].starts_with("[t4a-caching-trace] free stream=2 size="),
        "{}",
        lines[2]
    );
    let size = |line: &str| -> usize {
        let start = line.split(" size=").nth(1).unwrap();
        start.split(' ').next().unwrap().parse().unwrap()
    };
    assert!(size(&lines[1]) > size(&lines[2]));
    assert_eq!(TRACE_MIN_BLOCK_BYTES, 8 * GIB);
}

#[test]
fn fallback_trace_lines_filter_an_oversized_free_list_to_eight_gib_blocks() {
    const GIB: usize = 1 << 30;
    let (a, _) = allocator(64 * GIB, 64 * GIB);
    // 65 non-adjacent free 2 MiB blocks exceed TRACE_FREE_LIST_MAX without touching 8 GiB.
    let live: Vec<_> = (0..130).map(|_| a.malloc(2 * MIB, 2).unwrap()).collect();
    for ptr in live.iter().step_by(2) {
        a.free_ptr(*ptr).unwrap();
    }
    let state = a.lock();
    let params = AllocParams {
        stream: 1,
        size: 4 * MIB,
        pool: LARGE,
        alloc_size: 4 * MIB,
        block: None,
    };
    let lines = state.fallback_trace_lines(4 * MIB, &params, "initial", None);
    assert_eq!(lines.len(), 1);
    assert!(
        lines[0].ends_with(" nfree=65 shown=0 filtered=true"),
        "{}",
        lines[0]
    );
}

#[test]
fn fallback_trace_lines_emit_caller_tags_for_eight_gib_blocks() {
    const GIB: usize = 1 << 30;
    let (a, _) = allocator(64 * GIB, 64 * GIB);
    let cached = a.malloc(8 * GIB, 2).unwrap();
    a.free_ptr(cached).unwrap();
    let state = a.lock();
    let params = AllocParams {
        stream: 1,
        size: 8 * GIB,
        pool: LARGE,
        alloc_size: 8 * GIB,
        block: None,
    };
    let caller = std::panic::Location::caller();
    let lines = state.fallback_trace_lines(8 * GIB, &params, "initial", Some(caller));
    assert_eq!(lines.len(), 2);
    assert!(
        lines[0].contains(" alloc_caller=crates/t4a-cuda-runtime/src/caching/tests/mod.rs:"),
        "{}",
        lines[0]
    );
    assert!(
        lines[1].contains(" alloc_caller=crates/t4a-cuda-runtime/src/caching/tests/mod.rs:"),
        "{}",
        lines[1]
    );
    assert!(
        lines[1].contains(" free_caller=crates/t4a-cuda-runtime/src/caching/tests/mod.rs:"),
        "{}",
        lines[1]
    );
}
