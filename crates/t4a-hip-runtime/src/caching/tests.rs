//! Host-side tests of the HIP caching allocator over a model of HIP VMM, events and
//! synchronous allocation.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use super::*;
use t4a_caching_core::SMALL;

const KIB: usize = 1024;
const MIB: usize = 1024 * 1024;

#[derive(Default)]
struct Model {
    log: Vec<String>,
    next_va: u64,
    next_handle: u64,
    next_event: u64,
    physical: usize,
    handles: HashMap<u64, usize>,
    live_events: HashSet<u64>,
    pending: HashMap<u64, u64>,
    fail_map: bool,
    fail_access: bool,
    fail_release: bool,
    fail_unmap: bool,
    fail_event_on: Option<u64>,
    /// Number of `hipFree` calls still to fail.
    fail_free: usize,
    /// Number of `hipMemAddressFree` calls still to fail.
    fail_address_free: usize,
    /// Stream whose synchronisation fails.
    fail_sync_on: Option<u64>,
    /// Live virtual reservations.
    reserved: HashSet<u64>,
}

#[derive(Clone)]
struct FakeDriver {
    total: usize,
    granularity: Option<usize>,
    physical_cap: usize,
    model: Arc<Mutex<Model>>,
}

impl FakeDriver {
    fn new(granularity: Option<usize>, total: usize, physical_cap: usize) -> Self {
        Self {
            total,
            granularity,
            physical_cap,
            model: Arc::new(Mutex::new(Model {
                next_va: 1 << 40,
                next_handle: 1,
                next_event: 1,
                ..Model::default()
            })),
        }
    }
    fn m(&self) -> std::sync::MutexGuard<'_, Model> {
        self.model.lock().unwrap()
    }
    fn logs(&self) -> Vec<String> {
        std::mem::take(&mut self.m().log)
    }
    fn complete_stream(&self, stream: u64) {
        self.m().pending.retain(|_, s| *s != stream);
    }
}

impl Driver for FakeDriver {
    fn total_global_mem(&self) -> usize {
        self.total
    }
    fn vmm_granularity(&self) -> Option<usize> {
        self.granularity
    }
    fn address_reserve(&mut self, bytes: usize) -> Result<u64> {
        let mut m = self.m();
        let ptr = m.next_va;
        m.next_va += (bytes as u64).next_multiple_of(1 << 30) + (1 << 30);
        m.log.push(format!("reserve {bytes}"));
        m.reserved.insert(ptr);
        Ok(ptr)
    }
    fn address_free(&mut self, ptr: u64, bytes: usize) -> Result<()> {
        let mut m = self.m();
        if m.fail_address_free > 0 {
            m.fail_address_free -= 1;
            m.log.push("address_free_fail".into());
            return Err(Error::invalid("injected address free failure"));
        }
        assert!(
            m.reserved.remove(&ptr),
            "address_free of an unreserved range"
        );
        m.log.push(format!("address_free {ptr:#x} {bytes}"));
        Ok(())
    }
    fn mem_create(&mut self, bytes: usize) -> Result<Option<u64>> {
        let mut m = self.m();
        if m.physical + bytes > self.physical_cap {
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
        if m.fail_release {
            m.fail_release = false;
            m.log.push("release_fail".into());
            return Err(Error::invalid("injected release failure"));
        }
        let bytes = m.handles.remove(&handle).expect("live handle");
        m.physical -= bytes;
        m.log.push("release".into());
        Ok(())
    }
    fn mem_map(&mut self, _ptr: u64, bytes: usize, handle: u64) -> Result<()> {
        let mut m = self.m();
        if m.fail_map {
            m.fail_map = false;
            m.log.push(format!("map_fail {bytes}"));
            return Err(Error::invalid("injected map failure"));
        }
        assert!(m.handles.contains_key(&handle));
        m.log.push(format!("map {bytes}"));
        Ok(())
    }
    fn mem_unmap(&mut self, _ptr: u64, bytes: usize) -> Result<()> {
        let mut m = self.m();
        if m.fail_unmap {
            m.fail_unmap = false;
            m.log.push(format!("unmap_fail {bytes}"));
            return Err(Error::invalid("injected unmap failure"));
        }
        m.log.push(format!("unmap {bytes}"));
        Ok(())
    }
    fn set_access(&mut self, _ptr: u64, bytes: usize) -> Result<()> {
        let mut m = self.m();
        if m.fail_access {
            m.fail_access = false;
            m.log.push(format!("access_fail {bytes}"));
            return Err(Error::invalid("injected access failure"));
        }
        m.log.push(format!("access {bytes}"));
        Ok(())
    }
    fn alloc(&mut self, bytes: usize) -> Result<Option<u64>> {
        let mut m = self.m();
        if m.physical + bytes > self.physical_cap {
            m.log.push(format!("malloc {bytes} oom"));
            return Ok(None);
        }
        m.physical += bytes;
        let ptr = m.next_va;
        // Give fallback allocations non-contiguous addresses so segment boundaries are
        // visible in pointer checks.
        m.next_va += (bytes as u64) + (1 << 20);
        m.log.push(format!("malloc {bytes}"));
        Ok(Some(ptr))
    }
    fn free(&mut self, _ptr: u64, bytes: usize) -> Result<()> {
        let mut m = self.m();
        if m.fail_free > 0 {
            m.fail_free -= 1;
            m.log.push("free_fail".into());
            return Err(Error::invalid("injected free failure"));
        }
        m.physical -= bytes;
        m.log.push(format!("free {bytes}"));
        Ok(())
    }
    fn stream_synchronize(&mut self, stream: u64) -> Result<()> {
        let mut m = self.m();
        if m.fail_sync_on == Some(stream) {
            m.log.push(format!("stream_sync_fail {stream}"));
            return Err(Error::invalid("injected stream sync failure"));
        }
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
        if m.fail_event_on == Some(stream) {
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

fn vmm(total: usize, cap: usize) -> (CachingAllocator, FakeDriver) {
    let d = FakeDriver::new(Some(4 * KIB), total, cap);
    (CachingAllocator::with_driver(Box::new(d.clone())), d)
}
fn fallback(total: usize, cap: usize) -> (CachingAllocator, FakeDriver) {
    let d = FakeDriver::new(None, total, cap);
    (CachingAllocator::with_driver(Box::new(d.clone())), d)
}

fn free_blocks(a: &CachingAllocator, pool: usize) -> Vec<(u64, usize)> {
    let state = a.lock();
    let mut v: Vec<_> = state.core.pools[pool]
        .blocks
        .values()
        .map(|&id| (state.core.b(id).ptr, state.core.b(id).size))
        .collect();
    v.sort_unstable();
    v
}

#[test]
fn vmm_maps_driver_granularity_and_reuses_exact_block() {
    let (a, d) = vmm(64 * MIB, 64 * MIB);
    assert_eq!(a.backing(), AllocatorBacking::Vmm);
    let p = a.malloc(100, 1).unwrap();
    // One 4 KiB granularity unit is mapped, not a hard-coded 2 MiB page.
    assert_eq!(a.stats().reserved_bytes, 4 * KIB as u64);
    assert_eq!(free_blocks(&a, SMALL), vec![(p + 512, 4 * KIB - 512)]);
    a.free_ptr(p).unwrap();
    assert_eq!(a.malloc(100, 1).unwrap(), p);
    let log = d.logs();
    assert_eq!(log.iter().filter(|l| l.starts_with("create ")).count(), 1);
    assert_eq!(a.stats().allocated_bytes, 512);
}

#[test]
fn split_two_sided_coalesce_and_live_gap_boundary() {
    let (a, _) = vmm(64 * MIB, 64 * MIB);
    let x = a.malloc(4096, 1).unwrap();
    let y = a.malloc(2048, 1).unwrap();
    let z = a.malloc(1024, 1).unwrap();
    assert_eq!(y, x + 4096);
    assert_eq!(z, x + 4096 + 2048);
    a.free_ptr(x).unwrap();
    a.free_ptr(z).unwrap();
    assert_eq!(free_blocks(&a, SMALL).len(), 2);
    a.free_ptr(y).unwrap();
    // Free neighbours coalesce across adjacent mapped units within the segment.
    assert_eq!(free_blocks(&a, SMALL), vec![(x, 8 * KIB)]);
    a.empty_cache().unwrap();
    assert_eq!(a.stats().reserved_bytes, 0);
    assert_eq!(a.stats().allocated_bytes, 0);
    assert_eq!(a.stats().active_bytes, 0);
    // The freed mapping is gone, so a new allocation maps physically again.
    let before = a.stats().num_device_alloc;
    let _ = a.malloc(4096, 1).unwrap();
    assert_eq!(a.stats().num_device_alloc, before + 1);
}

#[test]
fn foreign_stream_retirement_delays_reuse_until_events_complete() {
    let (a, d) = vmm(64 * MIB, 64 * MIB);
    let p = a.malloc(4096, 1).unwrap();
    a.record_stream(p, 1).unwrap(); // allocation stream: ignored
    a.record_stream(p, 7).unwrap();
    a.record_stream(p, 9).unwrap();
    a.free_ptr(p).unwrap();
    assert_eq!(a.stats().allocated_bytes, 0);
    assert_eq!(a.stats().active_bytes, 4096);
    let q = a.malloc(4096, 1).unwrap();
    assert_ne!(q, p);
    a.free_ptr(q).unwrap();
    d.complete_stream(7);
    let r = a.malloc(4096, 1).unwrap();
    assert_ne!(r, p);
    a.free_ptr(r).unwrap();
    d.complete_stream(9);
    let s = a.malloc(4096, 1).unwrap();
    assert_eq!(s, p);
    assert_eq!(a.stats().active_bytes, 4096);
}

#[test]
fn map_and_access_failures_roll_back_and_leave_allocator_usable() {
    // Map failure on a fresh segment releases the created handle and leaves no block leak.
    let (a, d) = vmm(64 * MIB, 64 * MIB);
    d.m().fail_map = true;
    match a.malloc(4096, 1) {
        Err(Error::InvalidArgument { .. }) => {}
        other => panic!("expected injected map error, got {other:?}"),
    }
    let log = d.logs();
    assert!(log.iter().any(|l| l == "map_fail 4096"));
    assert!(log.iter().any(|l| l == "release"));
    assert_eq!(d.m().physical, 0);
    assert_eq!(a.stats().segments, 0);
    assert_eq!(a.stats().reserved_bytes, 0);

    // Access failure unmaps and releases the new handle too.
    d.m().fail_access = true;
    match a.malloc(4096, 1) {
        Err(Error::InvalidArgument { .. }) => {}
        other => panic!("expected injected access error, got {other:?}"),
    }
    let log = d.logs();
    assert!(log.iter().any(|l| l.starts_with("access_fail")));
    assert!(log.iter().any(|l| l.starts_with("unmap")));
    assert!(log.iter().any(|l| l == "release"));
    assert_eq!(d.m().physical, 0);

    // Still usable afterwards.
    let p = a.malloc(4096, 1).unwrap();
    assert_ne!(p, 0);
    a.free_ptr(p).unwrap();
    a.empty_cache().unwrap();
    assert_eq!(d.m().physical, 0);
}

#[test]
fn fallback_reuses_splits_coalesces_and_accounts() {
    let (a, d) = fallback(64 * MIB, 2 * MIB);
    assert_eq!(a.backing(), AllocatorBacking::Fallback);
    let p = a.malloc(4096, 1).unwrap();
    assert_eq!(a.stats().reserved_bytes, 4096);
    a.free_ptr(p).unwrap();
    assert_eq!(a.malloc(4096, 1).unwrap(), p);
    a.free_ptr(p).unwrap();
    // Split inside the same backing allocation.
    let x = a.malloc(1024, 1).unwrap();
    let y = a.malloc(1024, 1).unwrap();
    assert_eq!(y, x + 1024);
    a.free_ptr(x).unwrap();
    a.free_ptr(y).unwrap();
    assert_eq!(free_blocks(&a, SMALL), vec![(p, 4096)]);
    // Different stream cannot use stream 1's backing.
    let other = a.malloc(4096, 2).unwrap();
    assert_ne!(other, p);
    assert_eq!(a.stats().reserved_bytes, 8192);
    // Releasing idle allocations frees whole fallback segments only.
    a.free_ptr(other).unwrap();
    a.empty_cache().unwrap();
    assert_eq!(d.m().physical, 0);
    assert_eq!(a.stats().reserved_bytes, 0);
    assert_eq!(a.stats().segments, 0);
}

#[test]
fn oom_releases_idle_cache_then_retries_once_for_vmm_and_fallback() {
    for fallback_mode in [false, true] {
        let (a, d) = if fallback_mode {
            fallback(64 * MIB, 2 * MIB)
        } else {
            vmm(64 * MIB, 2 * MIB)
        };
        let cached = a.malloc(MIB, 1).unwrap();
        let waiting = a.malloc(MIB, 3).unwrap();
        a.record_stream(waiting, 9).unwrap();
        a.free_ptr(cached).unwrap();
        a.free_ptr(waiting).unwrap();
        d.logs();
        // Only stream 1's idle backing is releasable; the waiting block is retired by
        // the synchronise pass, then stream 2 gets a fresh allocation.
        let p = a.malloc(MIB, 2).unwrap();
        assert_ne!(p, 0);
        let log = d.logs();
        let oom = log
            .iter()
            .position(|l| l.ends_with("oom"))
            .expect("first attempt must report OOM");
        let sync = log
            .iter()
            .position(|l| l == "event_sync" || l.starts_with("stream_sync"))
            .expect("event drain");
        assert!(oom < sync, "{log:?}");
        let stats = a.stats();
        assert_eq!(stats.num_alloc_retries, 1, "{log:?}");
        assert_eq!(stats.num_ooms, 0);
        assert_eq!(stats.allocated_bytes, MIB as u64);
    }
}

#[test]
fn final_oom_after_retry_is_reported() {
    for fallback_mode in [false, true] {
        let (a, _) = if fallback_mode {
            fallback(64 * MIB, 2 * MIB)
        } else {
            vmm(64 * MIB, 2 * MIB)
        };
        let _held = a.malloc(MIB, 1).unwrap();
        match a.malloc(2 * MIB, 1) {
            Err(Error::OutOfMemory { bytes }) => assert_eq!(bytes, 2 * MIB),
            other => panic!("expected OutOfMemory, got {other:?}"),
        }
        assert_eq!(a.stats().num_alloc_retries, 1);
        assert_eq!(a.stats().num_ooms, 1);
    }
}

#[test]
fn trim_releases_idle_but_keeps_live_mappings() {
    let (a, d) = vmm(64 * MIB, 64 * MIB);
    let live = a.malloc(4096, 1).unwrap();
    let idle = a.malloc(3 * MIB, 1).unwrap();
    a.free_ptr(idle).unwrap();
    a.empty_cache().unwrap();
    let stats = a.stats();
    // Live 4 KiB mapping remains; the 3 MiB large-pool segment is gone.
    assert_eq!(stats.reserved_bytes, 4 * KIB as u64);
    assert_eq!(stats.segments, 1);
    assert_eq!(d.m().physical, 4 * KIB);
    a.free_ptr(live).unwrap();
    a.empty_cache().unwrap();
    assert_eq!(a.stats().reserved_bytes, 0);
    assert_eq!(d.m().physical, 0);
}

#[test]
fn foreign_stream_event_record_failure_keeps_block_out_of_cache() {
    let (a, d) = vmm(64 * MIB, 64 * MIB);
    let p = a.malloc(4096, 1).unwrap();
    let neighbor = a.malloc(4096, 1).unwrap();
    a.record_stream(p, 7).unwrap();
    a.record_stream(p, 9).unwrap();
    d.m().fail_event_on = Some(9);
    assert!(a.free_ptr(p).is_err());
    d.complete_stream(7);
    d.m().fail_event_on = None;
    a.free_ptr(neighbor).unwrap();
    let q = a.malloc(4096, 1).unwrap();
    assert_eq!(q, neighbor);
    let r = a.malloc(4096, 1).unwrap();
    assert_ne!(r, p);
}

#[test]
fn unrepresentable_rounded_size_is_out_of_memory_not_overflow() {
    let (a, _) = vmm(64 * MIB, 64 * MIB);
    let _warm = a.malloc(4096, 1).unwrap();
    match a.malloc(usize::MAX, 1) {
        Err(Error::OutOfMemory { bytes }) => assert_eq!(bytes, usize::MAX),
        other => panic!("expected OutOfMemory, got {other:?}"),
    }
    assert_eq!(a.stats().num_ooms, 1);
    // The warmed allocator remains coherent.
    a.free_ptr(_warm).unwrap();
    let _ = a.malloc(4096, 1).unwrap();
}

#[test]
fn release_failure_after_unmap_leaves_state_coherent_for_remap() {
    let (a, d) = vmm(64 * MIB, 64 * MIB);
    let p = a.malloc(4096, 1).unwrap();
    a.free_ptr(p).unwrap();
    d.m().fail_release = true;
    assert!(a.empty_cache().is_err());
    // The mapping was unmapped and the block is tracked as unmapped, not as reusable
    // mapped free memory.
    assert_eq!(a.stats().reserved_bytes, 0);
    let q = a.malloc(4096, 1).unwrap();
    assert_eq!(q, p);
    a.free_ptr(q).unwrap();
    a.empty_cache().unwrap();
    assert_eq!(a.stats().reserved_bytes, 0);
    assert_eq!(d.m().physical, 0, "failed handle release is retried");
}

#[test]
fn failed_event_record_recovers_after_driver_accepts_events_again() {
    let (a, d) = vmm(64 * MIB, 64 * MIB);
    let p = a.malloc(4096, 1).unwrap();
    a.record_stream(p, 9).unwrap();
    d.m().fail_event_on = Some(9);
    assert!(a.free_ptr(p).is_err());
    assert_eq!(a.stats().active_bytes, 4096);
    d.m().fail_event_on = None;
    // A later malloc retries the pending retirement event; the block returns only once
    // that event completes.
    let q = a.malloc(4096, 1).unwrap();
    assert_ne!(q, p);
    a.free_ptr(q).unwrap();
    d.complete_stream(9);
    let r = a.malloc(4096, 1).unwrap();
    assert_eq!(r, p);
}

#[test]
fn trim_to_keeps_cache_below_threshold_and_releases_above() {
    let (a, _) = vmm(64 * MIB, 64 * MIB);
    let p = a.malloc(4096, 1).unwrap();
    a.free_ptr(p).unwrap();
    let reserved = a.stats().reserved_bytes;
    a.trim_to((reserved + 4096) as usize).unwrap();
    assert_eq!(a.stats().reserved_bytes, reserved);
    a.trim_to((reserved - 1) as usize).unwrap();
    assert_eq!(a.stats().reserved_bytes, 0);
}

#[test]
fn failed_access_and_failed_unmap_rollback_quarantines_mapping() {
    let (a, d) = vmm(64 * MIB, 64 * MIB);
    let live = a.malloc(4096, 1).unwrap();
    d.m().fail_access = true;
    d.m().fail_unmap = true;
    match a.malloc(4096, 1) {
        Err(Error::InvalidArgument { .. }) => {}
        other => panic!("expected injected access failure, got {other:?}"),
    }
    let log = d.logs();
    assert!(log.iter().any(|l| l.starts_with("access_fail ")));
    assert!(log.iter().any(|l| l.starts_with("unmap_fail ")));
    let reserved = a.stats().reserved_bytes;
    assert!(reserved >= 8192);
    // The quarantined block is not handed out as free; a new allocation maps a fresh
    // unit rather than reusing the inaccessible mapping.
    let other = a.malloc(4096, 1).unwrap();
    assert_ne!(other, live + 4096);
    a.free_ptr(other).unwrap();
    a.free_ptr(live).unwrap();
    // Cache release can still unmap the quarantined mapping and return it to the pool.
    a.empty_cache().unwrap();
    assert_eq!(a.stats().reserved_bytes, 0);
    assert_eq!(d.m().physical, 0);
}

#[test]
fn partial_event_record_failure_is_retried_during_cache_release() {
    let (a, d) = vmm(64 * MIB, 64 * MIB);
    let p = a.malloc(4096, 1).unwrap();
    a.record_stream(p, 7).unwrap();
    a.record_stream(p, 9).unwrap();
    d.m().fail_event_on = Some(9);
    assert!(a.free_ptr(p).is_err());
    // Stream 7's event was recorded before stream 9 failed.
    assert_eq!(a.stats().active_bytes, 4096);
    d.m().fail_event_on = None;
    a.empty_cache().unwrap();
    assert_eq!(a.stats().active_bytes, 0);
    assert_eq!(a.stats().reserved_bytes, 0);
}

#[test]
fn failed_hipfree_keeps_the_segment_and_is_retried() {
    let (a, d) = fallback(64 * MIB, 64 * MIB);
    let p = a.malloc(4096, 1).unwrap();
    a.free_ptr(p).unwrap();
    d.m().fail_free = 1;
    assert!(a.empty_cache().is_err());
    // The backing is still allocated, accounted and recorded for the retry.
    assert_eq!(d.m().physical, 4096);
    assert_eq!(a.stats().segments, 1);
    assert_eq!(a.stats().reserved_bytes, 4096);
    // It is no longer handed out: a new request gets fresh backing.
    let q = a.malloc(4096, 1).unwrap();
    assert_ne!(q, p);
    a.free_ptr(q).unwrap();
    d.logs();
    a.empty_cache().unwrap();
    let log = d.logs();
    assert_eq!(
        log.iter().filter(|l| *l == "free 4096").count(),
        2,
        "{log:?}"
    );
    assert_eq!(d.m().physical, 0);
    assert_eq!(a.stats().segments, 0);
    assert_eq!(a.stats().reserved_bytes, 0);
}

#[test]
fn failed_address_free_keeps_the_reservation_and_is_retried() {
    let (a, d) = vmm(64 * MIB, 64 * MIB);
    let p = a.malloc(4096, 1).unwrap();
    a.free_ptr(p).unwrap();
    d.m().fail_address_free = 1;
    assert!(a.empty_cache().is_err());
    // Physical memory went back; the virtual range is still reserved and recorded.
    assert_eq!(d.m().physical, 0);
    assert_eq!(d.m().reserved.len(), 1);
    assert_eq!(a.stats().reserved_bytes, 0);
    assert_eq!(a.stats().segments, 1);
    a.empty_cache().unwrap();
    assert!(d.m().reserved.is_empty());
    assert_eq!(a.stats().segments, 0);
}

#[test]
fn quarantined_mapping_of_a_fresh_segment_is_released_by_cache_release() {
    let (a, d) = vmm(64 * MIB, 64 * MIB);
    d.m().fail_access = true;
    d.m().fail_unmap = true;
    assert!(a.malloc(4096, 1).is_err());
    // The lingering mapping keeps its segment and its accounting.
    assert_eq!(d.m().physical, 4096);
    assert_eq!(a.stats().segments, 1);
    assert_eq!(a.stats().reserved_bytes, 4096);
    a.empty_cache().unwrap();
    assert_eq!(d.m().physical, 0);
    assert!(d.m().handles.is_empty());
    assert!(d.m().reserved.is_empty());
    assert_eq!(a.stats().reserved_bytes, 0);
    assert_eq!(a.stats().segments, 0);
}

#[test]
fn drop_returns_outstanding_raw_allocations_for_vmm_and_fallback() {
    for fallback_mode in [false, true] {
        let (a, d) = if fallback_mode {
            fallback(64 * MIB, 64 * MIB)
        } else {
            vmm(64 * MIB, 64 * MIB)
        };
        let live = a.malloc(4096, 1).unwrap();
        let _live_large = a.malloc(3 * MIB, 1).unwrap();
        let _live_other_stream = a.malloc(8192, 2).unwrap();
        a.record_stream(live, 7).unwrap();
        let idle = a.malloc(4096, 1).unwrap();
        a.free_ptr(idle).unwrap();
        // A retirement event still queued at drop.
        let retiring = a.malloc(4096, 1).unwrap();
        a.record_stream(retiring, 8).unwrap();
        a.free_ptr(retiring).unwrap();
        assert!(d.m().physical > 0);
        d.logs();
        drop(a);
        let log = d.logs();
        assert!(log.iter().any(|l| l == "stream_sync 7"), "{log:?}");
        assert!(log.iter().any(|l| l == "stream_sync 1"), "{log:?}");
        assert!(log.iter().any(|l| l == "stream_sync 2"), "{log:?}");
        let m = d.m();
        assert_eq!(m.physical, 0, "fallback={fallback_mode} {log:?}");
        assert!(m.handles.is_empty());
        assert!(m.reserved.is_empty());
        assert!(m.live_events.is_empty(), "every event is destroyed");
    }
}

#[test]
fn drop_retries_a_failed_teardown_once() {
    let (a, d) = fallback(64 * MIB, 64 * MIB);
    let _live = a.malloc(4096, 1).unwrap();
    d.m().fail_free = 1;
    drop(a);
    assert_eq!(d.m().physical, 0);
}

#[test]
fn drop_leaks_a_segment_whose_foreign_stream_cannot_be_synchronised() {
    let (a, d) = fallback(64 * MIB, 64 * MIB);
    let live = a.malloc(4096, 1).unwrap();
    a.record_stream(live, 7).unwrap();
    let _other = a.malloc(8192, 2).unwrap();
    d.m().fail_sync_on = Some(7);
    drop(a);
    let log = d.logs();
    // Stream 7 may still use `live`: its segment is not freed; the other one is.
    assert!(log.iter().any(|l| l == "stream_sync_fail 7"), "{log:?}");
    assert_eq!(d.m().physical, 4096, "{log:?}");
}

/// A host model of the VMM capability queries.
struct FakeProbe {
    symbols: bool,
    attribute: Result<Capability<bool>>,
    granularity: Result<Capability<usize>>,
    queries: Vec<&'static str>,
}

impl FakeProbe {
    fn vmm(granularity: usize) -> Self {
        Self {
            symbols: true,
            attribute: Ok(Capability::Supported(true)),
            granularity: Ok(Capability::Supported(granularity)),
            queries: Vec::new(),
        }
    }
}

impl VmmProbe for FakeProbe {
    fn has_vmm_symbols(&self) -> bool {
        self.symbols
    }
    fn vmm_attribute(&mut self) -> Result<Capability<bool>> {
        self.queries.push("attribute");
        self.attribute.clone()
    }
    fn granularity(&mut self) -> Result<Capability<usize>> {
        self.queries.push("granularity");
        self.granularity.clone()
    }
}

fn hip_error(call: &'static str) -> Error {
    Error::Hip {
        call,
        code: 999,
        name: "hipErrorUnknown".into(),
    }
}

/// Open an allocator over the fake driver the way `HipDriver::open` does: select the
/// backing from the probe, then build the driver with the selected granularity.
fn open_fake(mode: AllocatorMode, probe: &mut FakeProbe) -> Result<(CachingAllocator, FakeDriver)> {
    let granularity = select_backing(mode, probe, "0 (fake)")?;
    let d = FakeDriver::new(granularity, 64 * MIB, 64 * MIB);
    Ok((CachingAllocator::with_driver(Box::new(d.clone())), d))
}

fn backing_of(opened: Result<(CachingAllocator, FakeDriver)>) -> Result<AllocatorBacking> {
    opened.map(|(a, _)| a.backing())
}

#[test]
fn auto_selects_vmm_when_every_query_answers() {
    let mut probe = FakeProbe::vmm(64 * KIB);
    let (a, d) = open_fake(AllocatorMode::Auto, &mut probe).unwrap();
    assert_eq!(a.backing(), AllocatorBacking::Vmm);
    assert_eq!(probe.queries, vec!["attribute", "granularity"]);
    let _p = a.malloc(100, 1).unwrap();
    assert_eq!(a.stats().reserved_bytes, 64 * KIB as u64);
    assert!(d.logs().iter().any(|l| l == "create 65536"));
}

#[test]
fn auto_falls_back_when_the_attribute_reports_unsupported() {
    for attribute in [
        Capability::Unsupported("hipErrorNotSupported".into()),
        Capability::Supported(false),
    ] {
        let mut probe = FakeProbe::vmm(4096);
        probe.attribute = Ok(attribute);
        let (a, d) = open_fake(AllocatorMode::Auto, &mut probe).unwrap();
        assert_eq!(a.backing(), AllocatorBacking::Fallback);
        assert_eq!(probe.queries, vec!["attribute"]);
        let _p = a.malloc(4096, 1).unwrap();
        assert!(d.logs().iter().any(|l| l == "malloc 4096"));
        match backing_of(open_fake(AllocatorMode::Vmm, &mut probe)) {
            Err(Error::Unsupported { .. }) => {}
            other => panic!("forced VMM must refuse: {other:?}"),
        }
    }
}

#[test]
fn auto_falls_back_when_the_granularity_query_reports_unsupported() {
    for granularity in [
        Capability::Unsupported("hipErrorNotSupported".into()),
        Capability::Supported(0),
    ] {
        let mut probe = FakeProbe::vmm(4096);
        probe.granularity = Ok(granularity);
        let (a, _) = open_fake(AllocatorMode::Auto, &mut probe).unwrap();
        assert_eq!(a.backing(), AllocatorBacking::Fallback);
        assert_eq!(probe.queries, vec!["attribute", "granularity"]);
        match backing_of(open_fake(AllocatorMode::Vmm, &mut probe)) {
            Err(Error::Unsupported { .. }) => {}
            other => panic!("forced VMM must refuse: {other:?}"),
        }
    }
}

#[test]
fn auto_and_vmm_propagate_real_driver_errors_from_either_query() {
    for mode in [AllocatorMode::Auto, AllocatorMode::Vmm] {
        let mut probe = FakeProbe::vmm(4096);
        probe.attribute = Err(hip_error("hipDeviceGetAttribute(VMM)"));
        match backing_of(open_fake(mode, &mut probe)) {
            Err(Error::Hip { call, .. }) => assert_eq!(call, "hipDeviceGetAttribute(VMM)"),
            other => panic!("{mode:?}: {other:?}"),
        }
        let mut probe = FakeProbe::vmm(4096);
        probe.granularity = Err(hip_error("hipMemGetAllocationGranularity"));
        match backing_of(open_fake(mode, &mut probe)) {
            Err(Error::Hip { call, .. }) => assert_eq!(call, "hipMemGetAllocationGranularity"),
            other => panic!("{mode:?}: {other:?}"),
        }
    }
}

#[test]
fn missing_vmm_symbols_mean_no_vmm_without_querying() {
    let mut probe = FakeProbe::vmm(4096);
    probe.symbols = false;
    let (a, _) = open_fake(AllocatorMode::Auto, &mut probe).unwrap();
    assert_eq!(a.backing(), AllocatorBacking::Fallback);
    assert!(probe.queries.is_empty());
    match backing_of(open_fake(AllocatorMode::Vmm, &mut probe)) {
        Err(Error::Unsupported { .. }) => {}
        other => panic!("forced VMM must refuse: {other:?}"),
    }
}

#[test]
fn forced_fallback_runs_no_capability_query() {
    let mut probe = FakeProbe::vmm(4096);
    probe.attribute = Err(hip_error("hipDeviceGetAttribute(VMM)"));
    let (a, _) = open_fake(AllocatorMode::Fallback, &mut probe).unwrap();
    assert_eq!(a.backing(), AllocatorBacking::Fallback);
    assert!(probe.queries.is_empty());
}

#[test]
fn hip_codes_that_mean_unsupported_are_told_apart_from_failures() {
    assert!(attribute_code_is_unsupported(HIP_ERROR_NOT_SUPPORTED));
    assert!(attribute_code_is_unsupported(HIP_ERROR_INVALID_VALUE));
    assert!(granularity_code_is_unsupported(HIP_ERROR_NOT_SUPPORTED));
    for code in [0, HIP_ERROR_OUT_OF_MEMORY, 100, 999] {
        assert!(!attribute_code_is_unsupported(code), "{code}");
        assert!(!granularity_code_is_unsupported(code), "{code}");
    }
    assert!(!granularity_code_is_unsupported(HIP_ERROR_INVALID_VALUE));
}

#[test]
fn trace_blocks_line_reports_segment_id_and_offset() {
    let (a, _) = vmm(64 * MIB, 64 * MIB);
    let p = a.malloc(3 * MIB, 1).unwrap();
    a.free_ptr(p).unwrap();
    let state = a.lock();
    let free = t4a_caching_core::snapshot_free_blocks(&state.core, t4a_caching_core::LARGE);
    let params = t4a_caching_core::AllocParams {
        stream: 1,
        size: 2 * MIB,
        pool: t4a_caching_core::LARGE,
        block: None,
    };
    let line =
        t4a_caching_core::format_trace_blocks_line(2 * MIB, &params, "reuse", &free, |seg| {
            state.backend.segment_base(seg)
        });
    assert!(line.contains("pool=large"), "{line}");
    assert!(line.contains("path=reuse"), "{line}");
    assert!(
        line.contains(&format!("(stream=1,size={},seg=1,off=0)", 3 * MIB)),
        "{line}"
    );
}
