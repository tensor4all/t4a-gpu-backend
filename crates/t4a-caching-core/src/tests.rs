//! Tests of the block policy over a host model backend: every segment is one mapped range of
//! exactly the requested size, with a byte cap standing in for device memory.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use super::*;

#[derive(Debug, PartialEq, Eq)]
enum TestError {
    Oom(usize),
    Event,
}

#[derive(Default)]
struct Model {
    next_event: u64,
    live_events: HashSet<u64>,
    pending: HashMap<u64, u64>,
    fail_record_on: Option<u64>,
}

impl Events for Model {
    type Error = TestError;
    fn event_create(&mut self) -> Result<u64, TestError> {
        self.next_event += 1;
        self.live_events.insert(self.next_event);
        Ok(self.next_event)
    }
    fn event_record(&mut self, event: u64, stream: u64) -> Result<(), TestError> {
        if self.fail_record_on == Some(stream) {
            return Err(TestError::Event);
        }
        self.pending.insert(event, stream);
        Ok(())
    }
    fn event_query(&mut self, event: u64) -> Result<bool, TestError> {
        Ok(!self.pending.contains_key(&event))
    }
    fn event_synchronize(&mut self, event: u64) -> Result<(), TestError> {
        self.pending.remove(&event);
        Ok(())
    }
    fn event_destroy(&mut self, event: u64) {
        self.live_events.remove(&event);
    }
}

struct TestBackend {
    events: Model,
    cap: usize,
    used: usize,
    next_ptr: u64,
    next_segment: SegmentId,
    segments: HashMap<SegmentId, (u64, usize)>,
    log: Vec<&'static str>,
    trace_lines: RefCell<Vec<String>>,
}

impl TestBackend {
    fn new(cap: usize) -> Self {
        Self {
            events: Model::default(),
            cap,
            used: 0,
            next_ptr: 1 << 32,
            next_segment: 1,
            segments: HashMap::new(),
            log: Vec::new(),
            trace_lines: RefCell::new(Vec::new()),
        }
    }
}

impl Backend for TestBackend {
    type Error = TestError;
    type Events = Model;
    fn events(&mut self) -> &mut Model {
        &mut self.events
    }
    fn try_allocate(
        &mut self,
        core: &mut BlockCore,
        stream: u64,
        pool: usize,
        size: usize,
    ) -> Result<Option<BlockId>, TestError> {
        if self.used + size > self.cap {
            self.log.push("oom");
            return Ok(None);
        }
        self.log.push("alloc");
        self.used += size;
        let ptr = self.next_ptr;
        self.next_ptr += size as u64 + (1 << 20);
        let seg = self.next_segment;
        self.next_segment += 1;
        self.segments.insert(seg, (ptr, size));
        let id = core.add_segment_block(stream, size, pool, ptr, seg, true);
        core.stats.reserved_bytes += size as u64;
        core.erase_from_blocks(id);
        Ok(Some(id))
    }
    fn release_pool(&mut self, core: &mut BlockCore, pool: usize) -> Result<(), TestError> {
        let idle: Vec<BlockId> = core.pools[pool]
            .blocks
            .values()
            .copied()
            .filter(|&id| !core.b(id).is_split())
            .collect();
        for id in idle {
            core.erase_from_blocks(id);
            let block = core.remove_block(id).expect("live");
            let (_, size) = self.segments.remove(&block.segment).expect("segment");
            self.used -= size;
            core.stats.reserved_bytes -= size as u64;
            self.log.push("release");
        }
        Ok(())
    }
    fn out_of_memory(bytes: usize) -> TestError {
        TestError::Oom(bytes)
    }
    fn segment_base(&self, segment: SegmentId) -> Option<u64> {
        self.segments.get(&segment).map(|&(base, _)| base)
    }
    fn emit_trace_line(&self, line: &str) {
        self.trace_lines.borrow_mut().push(line.to_string());
    }
}

fn free(core: &mut BlockCore, backend: &mut TestBackend, ptr: u64) -> Result<(), TestError> {
    let block = core.allocated_blocks.remove(&ptr).expect("live pointer");
    core.free_locked(&mut backend.events, block)
}

#[test]
fn rounding_and_pools() {
    assert_eq!(BlockCore::round_size(0), Some(512));
    assert_eq!(BlockCore::round_size(513), Some(1024));
    assert_eq!(BlockCore::round_size(usize::MAX), None);
    assert_eq!(BlockCore::get_pool(K_SMALL_SIZE), SMALL);
    assert_eq!(BlockCore::get_pool(K_SMALL_SIZE + 512), LARGE);
}

#[test]
fn split_then_coalesce_back_into_one_block() {
    let mut core = BlockCore::new(false);
    let mut be = TestBackend::new(1 << 30);
    let base = malloc(&mut core, &mut be, 8192, 1).unwrap();
    free(&mut core, &mut be, base).unwrap();
    let x = malloc(&mut core, &mut be, 2048, 1).unwrap();
    let y = malloc(&mut core, &mut be, 2048, 1).unwrap();
    assert_eq!((x, y), (base, base + 2048));
    free(&mut core, &mut be, x).unwrap();
    free(&mut core, &mut be, y).unwrap();
    let free_blocks: Vec<_> = core.pools[SMALL]
        .blocks
        .values()
        .map(|&id| (core.b(id).ptr, core.b(id).size))
        .collect();
    assert_eq!(free_blocks, vec![(base, 8192)]);
    assert_eq!(core.stats.allocated_bytes, 0);
    assert_eq!(core.stats.active_bytes, 0);
}

#[test]
fn foreign_stream_use_delays_reuse_until_event_completes() {
    let mut core = BlockCore::new(false);
    let mut be = TestBackend::new(1 << 30);
    let p = malloc(&mut core, &mut be, 4096, 1).unwrap();
    core.record_stream(core.allocated_blocks[&p], 1); // allocation stream: ignored
    core.record_stream(core.allocated_blocks[&p], 5);
    free(&mut core, &mut be, p).unwrap();
    assert_eq!(core.stats.active_bytes, 4096);
    let q = malloc(&mut core, &mut be, 4096, 1).unwrap();
    assert_ne!(q, p);
    be.events.pending.clear();
    free(&mut core, &mut be, q).unwrap();
    let r = malloc(&mut core, &mut be, 4096, 1).unwrap();
    assert!(r == p || r == q);
}

#[test]
fn oom_releases_cache_and_retries_once() {
    let mut core = BlockCore::new(false);
    let mut be = TestBackend::new(8192);
    let idle = malloc(&mut core, &mut be, 8192, 1).unwrap();
    free(&mut core, &mut be, idle).unwrap();
    be.log.clear();
    // Stream 2 cannot reuse stream 1's block: first attempt OOMs, the cache is released and
    // the retry succeeds.
    malloc(&mut core, &mut be, 8192, 2).unwrap();
    assert_eq!(be.log, vec!["oom", "release", "alloc"]);
    assert_eq!(core.stats.num_alloc_retries, 1);
    assert_eq!(core.stats.num_ooms, 0);
    // A request that cannot fit even after the release is reported once.
    assert_eq!(
        malloc(&mut core, &mut be, 16384, 2),
        Err(TestError::Oom(16384))
    );
    assert_eq!(core.stats.num_alloc_retries, 2);
    assert_eq!(core.stats.num_ooms, 1);
}

#[test]
fn failed_event_record_is_retried_only_when_enabled() {
    for retry in [false, true] {
        let mut core = BlockCore::new(retry);
        let mut be = TestBackend::new(1 << 30);
        let p = malloc(&mut core, &mut be, 4096, 1).unwrap();
        core.record_stream(core.allocated_blocks[&p], 9);
        be.events.fail_record_on = Some(9);
        assert_eq!(free(&mut core, &mut be, p), Err(TestError::Event));
        be.events.fail_record_on = None;
        release_cached_blocks(&mut core, &mut be).unwrap();
        if retry {
            // The retried record was synchronised and the block released with its segment.
            assert_eq!(core.stats.active_bytes, 0);
            assert_eq!(core.stats.reserved_bytes, 0);
        } else {
            // torch's behaviour: the block stays out of the cache for good.
            assert_eq!(core.stats.active_bytes, 4096);
            assert_eq!(core.stats.reserved_bytes, 4096);
        }
    }
}

struct TraceEnvGuard;

impl TraceEnvGuard {
    fn set(value: &str) -> Self {
        std::env::set_var(TRACE_BLOCKS_ENV, value);
        Self
    }
}

impl Drop for TraceEnvGuard {
    fn drop(&mut self) {
        std::env::remove_var(TRACE_BLOCKS_ENV);
    }
}

#[test]
fn trace_blocks_prints_request_path_and_free_blocks_only_when_set() {
    let mut core = BlockCore::new(false);
    let mut be = TestBackend::new(1 << 30);
    let p = malloc(&mut core, &mut be, 4096, 1).unwrap();
    free(&mut core, &mut be, p).unwrap();
    be.trace_lines.borrow_mut().clear();

    let guard = TraceEnvGuard::set("1");
    let q = malloc(&mut core, &mut be, 4096, 1).unwrap();
    assert_eq!(q, p);
    let lines = be.trace_lines.borrow().clone();
    assert_eq!(lines.len(), 1);
    let line = &lines[0];
    assert!(line.contains("req=4096"), "{line}");
    assert!(line.contains("rounded=4096"), "{line}");
    assert!(line.contains("stream=1"), "{line}");
    assert!(line.contains("pool=small"), "{line}");
    assert!(line.contains("path=reuse"), "{line}");
    assert!(line.contains("nfree=1"), "{line}");
    assert!(
        line.contains(&format!(
            "(stream=1,size=4096,seg=1,off={})",
            p - be.segments[&1].0
        )),
        "{line}"
    );

    be.trace_lines.borrow_mut().clear();
    malloc(&mut core, &mut be, 8192, 2).unwrap();
    let lines = be.trace_lines.borrow().clone();
    assert_eq!(lines.len(), 1);
    assert!(lines[0].contains("path=new_segment"), "{}", lines[0]);

    be.trace_lines.borrow_mut().clear();
    assert_eq!(
        malloc(&mut core, &mut be, 1 << 40, 3),
        Err(TestError::Oom(1 << 40))
    );
    let lines = be.trace_lines.borrow().clone();
    assert_eq!(lines.len(), 1);
    assert!(lines[0].contains("path=oom_after_retry"), "{}", lines[0]);

    drop(guard);
    be.trace_lines.borrow_mut().clear();
    malloc(&mut core, &mut be, 4096, 1).unwrap();
    assert!(be.trace_lines.borrow().is_empty());
}

#[test]
fn destroy_events_destroys_idle_and_queued_events() {
    let mut core = BlockCore::new(false);
    let mut be = TestBackend::new(1 << 30);
    let a = malloc(&mut core, &mut be, 4096, 1).unwrap();
    let b = malloc(&mut core, &mut be, 4096, 1).unwrap();
    core.record_stream(core.allocated_blocks[&a], 3);
    core.record_stream(core.allocated_blocks[&b], 4);
    free(&mut core, &mut be, a).unwrap();
    be.events.pending.clear();
    malloc(&mut core, &mut be, 512, 1).unwrap(); // retires a's event into the pool
    free(&mut core, &mut be, b).unwrap(); // reuses it, queued on stream 4
    core.destroy_events(&mut be.events);
    assert!(be.events.live_events.is_empty());
    assert!(core.events.is_empty() && core.event_pool.is_empty());
}
