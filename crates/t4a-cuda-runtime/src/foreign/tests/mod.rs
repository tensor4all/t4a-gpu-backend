use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::*;
use crate::allocator::DeviceAllocator;
use crate::error::{Error, Result};
use crate::memory::{Buffer, Domain};
use crate::RawResource;

struct RecordingAllocator {
    next: u64,
    freed: Mutex<Vec<(u64, usize, u64)>>,
}

impl RecordingAllocator {
    fn new(next: u64) -> Self {
        Self {
            next,
            freed: Mutex::new(Vec::new()),
        }
    }
}

// SAFETY: stub domain test double; addresses are synthetic and never dereferenced.
unsafe impl DeviceAllocator for RecordingAllocator {
    fn allocate(&self, bytes: usize, alignment: usize, _stream: u64) -> Result<u64> {
        let align = alignment.max(1) as u64;
        let aligned = (self.next + align - 1) & !(align - 1);
        let _ = bytes;
        Ok(aligned)
    }

    fn free(&self, ptr: u64, bytes: usize, stream: u64) {
        self.freed.lock().unwrap().push((ptr, bytes, stream));
    }

    fn usage(&self) -> (u64, u64) {
        (0, 0)
    }

    fn close(&self) {}
}

#[derive(Default)]
struct Counters {
    releases: AtomicUsize,
    drops: AtomicUsize,
    released_ids: Mutex<Vec<u64>>,
}

struct TestOwner {
    id: u64,
    counters: Arc<Counters>,
}

impl TestOwner {
    fn new(id: u64, counters: &Arc<Counters>) -> Self {
        Self {
            id,
            counters: Arc::clone(counters),
        }
    }
}

impl Drop for TestOwner {
    fn drop(&mut self) {
        self.counters.drops.fetch_add(1, Ordering::SeqCst);
    }
}

impl ForeignOwner for TestOwner {
    fn release(self: Box<Self>) {
        self.counters.releases.fetch_add(1, Ordering::SeqCst);
        self.counters.released_ids.lock().unwrap().push(self.id);
    }
}

struct MockProbe {
    facts: PointerFacts,
    invalid_pointer: bool,
    pointer_calls: AtomicUsize,
    stream_calls: AtomicUsize,
    event_calls: AtomicUsize,
    fail_stream: bool,
    fail_event: bool,
    break_on_wait_stream: bool,
    break_on_wait_event: bool,
}

impl MockProbe {
    fn new(facts: PointerFacts) -> Self {
        Self {
            facts,
            invalid_pointer: false,
            pointer_calls: AtomicUsize::new(0),
            stream_calls: AtomicUsize::new(0),
            event_calls: AtomicUsize::new(0),
            fail_stream: false,
            fail_event: false,
            break_on_wait_stream: false,
            break_on_wait_event: false,
        }
    }
}

impl ForeignProbe for MockProbe {
    fn pointer_facts(
        &self,
        _domain: &Arc<Domain>,
        _ptr: u64,
    ) -> std::result::Result<PointerFacts, ForeignImportError> {
        self.pointer_calls.fetch_add(1, Ordering::SeqCst);
        if self.invalid_pointer {
            return Err(ForeignImportError::InvalidPointer);
        }
        Ok(self.facts.clone())
    }

    fn wait_stream(
        &self,
        domain: &Arc<Domain>,
        _stream: u64,
    ) -> std::result::Result<(), ForeignImportError> {
        self.stream_calls.fetch_add(1, Ordering::SeqCst);
        if self.break_on_wait_stream {
            domain.mark_broken("domain broke at readiness wait enqueue");
        }
        if self.fail_stream {
            return Err(ForeignImportError::ContextMismatch);
        }
        Ok(())
    }

    fn wait_event(
        &self,
        domain: &Arc<Domain>,
        _event: u64,
    ) -> std::result::Result<(), ForeignImportError> {
        self.event_calls.fetch_add(1, Ordering::SeqCst);
        if self.break_on_wait_event {
            domain.mark_broken("domain broke at readiness wait enqueue");
        }
        if self.fail_event {
            return Err(ForeignImportError::ContextMismatch);
        }
        Ok(())
    }
}

fn stub_domain() -> Arc<Domain> {
    Domain::stub_for_test(Arc::new(RecordingAllocator::new(0x3000)))
}

fn valid_facts(base: u64, range_bytes: usize) -> PointerFacts {
    PointerFacts {
        memory_type: 2,
        device_ordinal: 0,
        context: Some(0),
        base,
        range_bytes,
        mempool: None,
        pool_access: None,
    }
}

fn import_with<O: ForeignOwner + 'static>(
    domain: &Arc<Domain>,
    probe: &MockProbe,
    ptr: u64,
    bytes: usize,
    align: usize,
    ready: ReadyOn,
    owner: O,
) -> std::result::Result<(Buffer, Arc<ForeignAllocation>), ForeignImportRejected<O>> {
    // SAFETY: stub domain issues no CUDA calls and the mock probe supplies all
    // pointer/readiness facts; test owners are never backed by real memory.
    unsafe { import_foreign_with(domain, ptr, bytes, align, ready, owner, probe) }
}

fn complete_foreign_events(domain: &Domain) {
    let stub = domain.stub_foreign_state();
    let mut stub = stub.lock().unwrap();
    let next = stub.next_event;
    for token in 1..next {
        stub.completed.insert(token);
    }
}

#[test]
fn every_rejection_returns_the_owner_unconsumed_and_skips_readiness() {
    struct Case {
        name: &'static str,
        facts: PointerFacts,
        invalid_pointer: bool,
        ptr: u64,
        bytes: usize,
        align: usize,
    }
    let mut cases = vec![
        Case {
            name: "bad span",
            facts: valid_facts(0x10000, 0x100),
            invalid_pointer: false,
            ptr: 0x100f0,
            bytes: 64,
            align: 16,
        },
        Case {
            name: "misaligned",
            facts: valid_facts(0x10000, 0x100),
            invalid_pointer: false,
            ptr: 0x10004,
            bytes: 16,
            align: 16,
        },
        Case {
            name: "wrong device",
            facts: {
                let mut f = valid_facts(0x10000, 0x100);
                f.device_ordinal = 1;
                f
            },
            invalid_pointer: false,
            ptr: 0x10000,
            bytes: 16,
            align: 16,
        },
        Case {
            name: "wrong context",
            facts: {
                let mut f = valid_facts(0x10000, 0x100);
                f.context = Some(0xdead);
                f
            },
            invalid_pointer: false,
            ptr: 0x10000,
            bytes: 16,
            align: 16,
        },
        Case {
            name: "missing context evidence",
            facts: {
                let mut f = valid_facts(0x10000, 0x100);
                f.context = None;
                f
            },
            invalid_pointer: false,
            ptr: 0x10000,
            bytes: 16,
            align: 16,
        },
        Case {
            name: "conflicting context evidence",
            facts: {
                let mut f = valid_facts(0x10000, 0x100);
                f.context = Some(0);
                f.mempool = Some(0x55);
                f.pool_access = Some(0);
                f
            },
            invalid_pointer: false,
            ptr: 0x10000,
            bytes: 16,
            align: 16,
        },
        Case {
            name: "not device memory",
            facts: {
                let mut f = valid_facts(0x10000, 0x100);
                f.memory_type = 1;
                f
            },
            invalid_pointer: false,
            ptr: 0x10000,
            bytes: 16,
            align: 16,
        },
        Case {
            name: "invalid pointer",
            facts: valid_facts(0x10000, 0x100),
            invalid_pointer: true,
            ptr: 0x10000,
            bytes: 16,
            align: 16,
        },
    ];
    // Pooled-pointer valid evidence with a null context is accepted separately;
    // a pool with the wrong access flag is a context rejection.
    let pool_wrong_access = Case {
        name: "pool without readwrite access",
        facts: {
            let mut f = valid_facts(0x10000, 0x100);
            f.context = None;
            f.mempool = Some(0x55);
            f.pool_access = Some(1);
            f
        },
        invalid_pointer: false,
        ptr: 0x10000,
        bytes: 16,
        align: 16,
    };
    cases.push(pool_wrong_access);

    for case in cases {
        let domain = stub_domain();
        let counters = Arc::new(Counters::default());
        let mut probe = MockProbe::new(case.facts);
        probe.invalid_pointer = case.invalid_pointer;
        let rejected = import_with(
            &domain,
            &probe,
            case.ptr,
            case.bytes,
            case.align,
            // SAFETY: mock probe never touches the raw handle.
            unsafe { ReadyOn::from_raw_stream(7) },
            TestOwner::new(1, &counters),
        )
        .expect_err(case.name);
        assert_eq!(
            probe.stream_calls.load(Ordering::SeqCst),
            0,
            "{}",
            case.name
        );
        assert_eq!(probe.event_calls.load(Ordering::SeqCst), 0, "{}", case.name);
        assert_eq!(counters.releases.load(Ordering::SeqCst), 0, "{}", case.name);
        assert_eq!(counters.drops.load(Ordering::SeqCst), 0, "{}", case.name);
        assert_eq!(rejected.owner.id, 1, "{}", case.name);
        match (case.name, &rejected.error) {
            ("bad span", ForeignImportError::OutOfRange { .. }) => {}
            ("misaligned", ForeignImportError::Misaligned { align: 16, .. }) => {}
            (
                "wrong device",
                ForeignImportError::DeviceMismatch {
                    expected: 0,
                    found: 1,
                },
            ) => {}
            (
                "wrong context"
                | "missing context evidence"
                | "conflicting context evidence"
                | "pool without readwrite access",
                ForeignImportError::ContextMismatch,
            ) => {}
            ("not device memory", ForeignImportError::NotDeviceMemory { memory_type: 1 }) => {}
            ("invalid pointer", ForeignImportError::InvalidPointer) => {}
            other => panic!("unexpected rejection for {}: {:?}", case.name, other.1),
        }
        drop(rejected);
        assert_eq!(counters.releases.load(Ordering::SeqCst), 0);
        assert_eq!(counters.drops.load(Ordering::SeqCst), 1);
        assert_eq!(domain.stats().foreign_live, 0);
    }
}

#[test]
fn alignment_null_pointer_and_readiness_rejections_keep_owner() {
    let domain = stub_domain();
    let counters = Arc::new(Counters::default());
    let probe = MockProbe::new(valid_facts(0x1000, 0x100));

    for align in [0usize, 3] {
        let rejected = import_with(
            &domain,
            &probe,
            0x1000,
            16,
            align,
            ReadyOn::synchronized(),
            TestOwner::new(1, &counters),
        )
        .expect_err("invalid alignment");
        assert!(matches!(
            rejected.error,
            ForeignImportError::InvalidAlignment { .. }
        ));
        assert_eq!(counters.releases.load(Ordering::SeqCst), 0);
        let drops_before = counters.drops.load(Ordering::SeqCst);
        drop(rejected);
        assert_eq!(counters.drops.load(Ordering::SeqCst), drops_before + 1);
    }
    assert_eq!(probe.pointer_calls.load(Ordering::SeqCst), 0);

    let null = import_with(
        &domain,
        &probe,
        0,
        16,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(2, &counters),
    )
    .expect_err("null pointer");
    assert!(matches!(null.error, ForeignImportError::NullPointer));
    assert_eq!(probe.pointer_calls.load(Ordering::SeqCst), 0);
    drop(null);

    let mut failing = MockProbe::new(valid_facts(0x1000, 0x100));
    failing.fail_stream = true;
    let drops_before = counters.drops.load(Ordering::SeqCst);
    let rejected = import_with(
        &domain,
        &failing,
        0x1000,
        16,
        16,
        // SAFETY: mock probe never dereferences the stream handle.
        unsafe { ReadyOn::from_raw_stream(9) },
        TestOwner::new(3, &counters),
    )
    .expect_err("stream readiness");
    assert!(matches!(
        rejected.error,
        ForeignImportError::ContextMismatch
    ));
    assert_eq!(failing.stream_calls.load(Ordering::SeqCst), 1);
    assert_eq!(counters.releases.load(Ordering::SeqCst), 0);
    assert_eq!(counters.drops.load(Ordering::SeqCst), drops_before);
    drop(rejected);

    let mut failing = MockProbe::new(valid_facts(0x1000, 0x100));
    failing.fail_event = true;
    let rejected = import_with(
        &domain,
        &failing,
        0x1000,
        16,
        16,
        // SAFETY: mock probe never dereferences the event handle.
        unsafe { ReadyOn::from_raw_event(11) },
        TestOwner::new(4, &counters),
    )
    .expect_err("event readiness");
    assert!(matches!(
        rejected.error,
        ForeignImportError::ContextMismatch
    ));
    assert_eq!(failing.event_calls.load(Ordering::SeqCst), 1);
    assert_eq!(counters.releases.load(Ordering::SeqCst), 0);
    drop(rejected);
    assert_eq!(domain.stats().foreign_live, 0);
}

#[test]
fn pooled_pointer_without_context_requires_mempool_readwrite_evidence() {
    let domain = stub_domain();
    let counters = Arc::new(Counters::default());
    let mut facts = valid_facts(0x20000, 0x100);
    facts.context = None;
    facts.mempool = Some(0x77);
    facts.pool_access = Some(3);
    let probe = MockProbe::new(facts);
    let (buffer, allocation) = import_with(
        &domain,
        &probe,
        0x20020,
        32,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(1, &counters),
    )
    .expect("approved pooled-pointer evidence");
    assert_eq!(allocation.base(), 0x20000);
    assert_eq!(allocation.range_bytes(), 0x100);
    assert_eq!(buffer.len(), 32);
    assert_eq!(domain.stats().foreign_live, 1);
    assert_eq!(domain.stats().foreign_live_bytes, 32);
    drop(buffer);
    complete_foreign_events(&domain);
    domain.drain_foreign().unwrap();
    assert_eq!(counters.releases.load(Ordering::SeqCst), 1);
    assert_eq!(allocation.outstanding(), 0);
    assert!(allocation.released());
}

#[test]
fn empty_import_skips_probe_and_readiness_but_releases_owner() {
    let domain = stub_domain();
    let counters = Arc::new(Counters::default());
    let probe = MockProbe::new(valid_facts(0x1000, 0x100));
    let (buffer, allocation) = import_with(
        &domain,
        &probe,
        0,
        0,
        16,
        // SAFETY: mock probe never touches the raw handle; readiness must be
        // skipped for empty imports anyway.
        unsafe { ReadyOn::from_raw_stream(7) },
        TestOwner::new(7, &counters),
    )
    .expect("empty import");
    assert_eq!(probe.pointer_calls.load(Ordering::SeqCst), 0);
    assert_eq!(probe.stream_calls.load(Ordering::SeqCst), 0);
    assert_eq!(allocation.base(), 0);
    assert_eq!(allocation.range_bytes(), 0);
    assert_eq!(buffer.len(), 0);
    drop(buffer);
    assert_eq!(counters.releases.load(Ordering::SeqCst), 0);
    domain.drain_foreign().unwrap();
    assert_eq!(counters.releases.load(Ordering::SeqCst), 1);
    assert!(allocation.released());
    assert_eq!(allocation.outstanding(), 0);
    // A second drain is a no-op: release happened exactly once.
    domain.drain_foreign().unwrap();
    assert_eq!(counters.releases.load(Ordering::SeqCst), 1);
}

#[test]
fn owners_of_interior_spans_share_the_allocation_borrow_record() {
    let domain = stub_domain();
    let shared = Arc::new(Counters::default());
    let probe = MockProbe::new(valid_facts(0x100000, 0x1000));
    let (first, first_alloc) = import_with(
        &domain,
        &probe,
        0x100100,
        64,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(1, &shared),
    )
    .unwrap();
    let (second, second_alloc) = import_with(
        &domain,
        &probe,
        0x100200,
        64,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(2, &shared),
    )
    .unwrap();
    assert_eq!(first.alloc().ptr(), 0x100100);
    assert_eq!(second.alloc().ptr(), 0x100200);
    assert_eq!(first_alloc.base(), 0x100000);
    assert_eq!(second_alloc.base(), 0x100000);
    assert!(Arc::ptr_eq(
        first_alloc.borrow_record(),
        second_alloc.borrow_record()
    ));
    assert_eq!(first_alloc.outstanding(), 2);
    // Reverse-order drop releases each owner independently, once.
    drop(second);
    complete_foreign_events(&domain);
    domain.drain_foreign().unwrap();
    assert_eq!(*shared.released_ids.lock().unwrap(), vec![2]);
    assert_eq!(first_alloc.outstanding(), 1);
    assert!(second_alloc.released());
    assert!(!first_alloc.released());
    drop(first);
    complete_foreign_events(&domain);
    domain.drain_foreign().unwrap();
    assert_eq!(*shared.released_ids.lock().unwrap(), vec![2, 1]);
    assert_eq!(shared.releases.load(Ordering::SeqCst), 2);
    assert_eq!(first_alloc.outstanding(), 0);
    assert!(first_alloc.released());
    assert!(second_alloc.released());
    domain.drain_foreign().unwrap();
    assert_eq!(shared.releases.load(Ordering::SeqCst), 2);
}

#[test]
fn address_reuse_after_release_gets_a_fresh_borrow_record() {
    let domain = stub_domain();
    let old_counters = Arc::new(Counters::default());
    let new_counters = Arc::new(Counters::default());
    let probe = MockProbe::new(valid_facts(0x300000, 0x100));
    let (old_buffer, old_alloc) = import_with(
        &domain,
        &probe,
        0x300000,
        64,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(1, &old_counters),
    )
    .unwrap();
    drop(old_buffer);
    complete_foreign_events(&domain);
    domain.drain_foreign().unwrap();
    assert!(old_alloc.released());
    assert_eq!(old_alloc.outstanding(), 0);
    // Keep the old handle alive; a fresh import at the reused address must not
    // inherit its stale identity or outstanding count.
    let (new_buffer, new_alloc) = import_with(
        &domain,
        &probe,
        0x300000,
        64,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(2, &new_counters),
    )
    .unwrap();
    assert!(!Arc::ptr_eq(
        old_alloc.borrow_record(),
        new_alloc.borrow_record()
    ));
    assert_eq!(new_alloc.outstanding(), 1);
    assert!(!new_alloc.released());
    drop(new_buffer);
    complete_foreign_events(&domain);
    domain.drain_foreign().unwrap();
    assert_eq!(new_counters.releases.load(Ordering::SeqCst), 1);
    assert_eq!(old_counters.releases.load(Ordering::SeqCst), 1);
}

#[test]
fn owned_allocator_path_and_accounting_are_untouched_by_foreign_imports() {
    let allocator = Arc::new(RecordingAllocator::new(0x4000));
    let domain = Domain::stub_for_test(allocator.clone());
    let counters = Arc::new(Counters::default());
    let probe = MockProbe::new(valid_facts(0x9000, 0x100));
    let (foreign, allocation) = import_with(
        &domain,
        &probe,
        0x9000,
        64,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(1, &counters),
    )
    .unwrap();
    let stats = domain.stats();
    assert_eq!(stats.live_allocations, 0);
    assert_eq!(stats.live_bytes, 0);
    assert_eq!(stats.foreign_live, 1);
    assert_eq!(stats.foreign_live_bytes, 64);
    assert!(allocator.freed.lock().unwrap().is_empty());

    drop(foreign);
    complete_foreign_events(&domain);
    domain.drain_foreign().unwrap();
    assert_eq!(counters.releases.load(Ordering::SeqCst), 1);
    assert!(allocation.released());
    let stats = domain.stats();
    assert_eq!(stats.foreign_live, 0);
    assert_eq!(stats.foreign_live_bytes, 0);
    assert!(allocator.freed.lock().unwrap().is_empty());

    // Owned allocations still use the hook and owned stats.
    let ptr = domain.allocate(96, 16).unwrap();
    assert_eq!(ptr, 0x4000);
    assert_eq!(domain.stats().live_allocations, 1);
    assert_eq!(domain.stats().live_bytes, 96);
    let owned = Alloc::new(ptr, 96, Arc::clone(&domain));
    drop(owned);
    assert_eq!(*allocator.freed.lock().unwrap(), vec![(0x4000, 96, 0)]);
    assert_eq!(domain.stats().live_allocations, 0);
    assert_eq!(domain.stats().live_bytes, 0);
}

#[test]
fn writes_to_imported_storage_are_refused_before_submission() {
    let domain = stub_domain();
    let counters = Arc::new(Counters::default());
    let probe = MockProbe::new(valid_facts(0x5000, 0x100));
    let (foreign, _) = import_with(
        &domain,
        &probe,
        0x5000,
        64,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(1, &counters),
    )
    .unwrap();
    assert!(foreign.is_foreign());
    assert!(foreign.is_read_only());
    let owned_ptr = domain.allocate(64, 16).unwrap();
    let owned =
        crate::memory::Buffer::from_parts(Alloc::new(owned_ptr, 64, Arc::clone(&domain)), 64, 16);
    assert!(!owned.is_read_only());

    // SAFETY: the stub domain issues no CUDA calls; the closure only checks
    // registration gates and enqueues no device work.
    let outcome = unsafe {
        crate::raw::with_raw(&domain, vec![RawResource::Buffer(&foreign)], |raw| {
            let read = raw.device_ptr(&foreign)?;
            let rejected = raw.device_ptr_write(&foreign);
            let rejected_register = raw.register_write(&foreign);
            let write_ok = raw.register_write(&owned)?;
            Ok::<_, Error>((read, rejected, rejected_register, write_ok))
        })
    }
    .unwrap()
    .unwrap();
    assert_eq!(outcome.0, 0x5000);
    assert!(matches!(
        outcome.1,
        Err(Error::ReadOnlyStorage {
            op: "RawScope::device_ptr_write"
        })
    ));
    assert!(matches!(
        outcome.2,
        Err(Error::ReadOnlyStorage {
            op: "RawScope::register_write"
        })
    ));
    assert_eq!(outcome.3, owned_ptr);
}

#[test]
fn event_failure_quarantines_the_owner_without_release_or_drop() {
    let domain = stub_domain();
    let counters = Arc::new(Counters::default());
    let probe = MockProbe::new(valid_facts(0x6000, 0x100));
    let (buffer, allocation) = import_with(
        &domain,
        &probe,
        0x6000,
        64,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(1, &counters),
    )
    .unwrap();
    domain.stub_foreign_state().lock().unwrap().fail_record =
        Some("injected foreign event failure".into());
    drop(buffer);
    assert!(matches!(domain.observe(), Err(Error::Broken { .. })));
    assert_eq!(counters.releases.load(Ordering::SeqCst), 0);
    assert_eq!(counters.drops.load(Ordering::SeqCst), 0);
    assert!(!allocation.released());
    assert_eq!(domain.stats().foreign_live, 0);
    drop(domain);
    // Broken teardown leaks the quarantined owner rather than releasing/dropping it.
    assert_eq!(counters.releases.load(Ordering::SeqCst), 0);
    assert_eq!(counters.drops.load(Ordering::SeqCst), 0);
    assert!(!allocation.released());
}

#[test]
fn event_query_failure_quarantines_the_owner() {
    let domain = stub_domain();
    let counters = Arc::new(Counters::default());
    let probe = MockProbe::new(valid_facts(0x6500, 0x100));
    let (buffer, allocation) = import_with(
        &domain,
        &probe,
        0x6500,
        64,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(1, &counters),
    )
    .unwrap();
    drop(buffer);
    domain.stub_foreign_state().lock().unwrap().fail_query = Some("query failed".into());
    assert!(matches!(domain.drain_foreign(), Err(Error::Async { .. })));
    assert_eq!(counters.releases.load(Ordering::SeqCst), 0);
    assert_eq!(counters.drops.load(Ordering::SeqCst), 0);
    assert!(!allocation.released());
    drop(domain);
    assert_eq!(counters.releases.load(Ordering::SeqCst), 0);
    assert_eq!(counters.drops.load(Ordering::SeqCst), 0);
}

#[test]
fn broken_domain_quarantines_on_drop_and_leaks_at_shutdown() {
    let domain = stub_domain();
    let counters = Arc::new(Counters::default());
    let probe = MockProbe::new(valid_facts(0x7000, 0x100));
    let (buffer, allocation) = import_with(
        &domain,
        &probe,
        0x7000,
        64,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(1, &counters),
    )
    .unwrap();
    domain.mark_broken("earlier failure");
    drop(buffer);
    assert_eq!(counters.releases.load(Ordering::SeqCst), 0);
    assert_eq!(counters.drops.load(Ordering::SeqCst), 0);
    assert!(!allocation.released());
    drop(domain);
    assert_eq!(counters.releases.load(Ordering::SeqCst), 0);
    assert_eq!(counters.drops.load(Ordering::SeqCst), 0);
}

#[test]
fn shutdown_releases_pending_owner_once_completion_is_proven() {
    let domain = stub_domain();
    let counters = Arc::new(Counters::default());
    let probe = MockProbe::new(valid_facts(0x8000, 0x100));
    let (buffer, allocation) = import_with(
        &domain,
        &probe,
        0x8000,
        64,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(1, &counters),
    )
    .unwrap();
    drop(buffer);
    assert_eq!(counters.releases.load(Ordering::SeqCst), 0);
    // Clean domain teardown models cuStreamSynchronize completing the queued read.
    drop(domain);
    assert_eq!(counters.releases.load(Ordering::SeqCst), 1);
    assert_eq!(counters.drops.load(Ordering::SeqCst), 1);
    assert!(allocation.released());
    assert_eq!(allocation.outstanding(), 0);
}

#[test]
fn concurrent_drains_release_only_completed_entries() {
    let domain = stub_domain();
    let empty_counters = Arc::new(Counters::default());
    let busy_counters = Arc::new(Counters::default());
    let probe = MockProbe::new(valid_facts(0xb000, 0x100));
    let (empty, _) = import_with(
        &domain,
        &probe,
        0,
        0,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(1, &empty_counters),
    )
    .unwrap();
    let (busy, busy_alloc) = import_with(
        &domain,
        &probe,
        0xb000,
        64,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(2, &busy_counters),
    )
    .unwrap();
    drop(empty);
    drop(busy);
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let mut handles = Vec::new();
    for _ in 0..2 {
        let domain = Arc::clone(&domain);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            domain.drain_foreign()
        }));
    }
    for handle in handles {
        handle.join().unwrap().unwrap();
    }
    assert_eq!(empty_counters.releases.load(Ordering::SeqCst), 1);
    assert_eq!(busy_counters.releases.load(Ordering::SeqCst), 0);
    assert!(!busy_alloc.released());
    assert_eq!(busy_alloc.outstanding(), 1);
    complete_foreign_events(&domain);
    domain.drain_foreign().unwrap();
    assert_eq!(busy_counters.releases.load(Ordering::SeqCst), 1);
    assert!(busy_alloc.released());
}

#[test]
fn foreign_pending_records_are_bounded_by_the_configured_limit() {
    let domain = stub_domain();
    let probe = MockProbe::new(valid_facts(0xc000, 0x100));
    let limit = domain.foreign_capacity_limit();
    let counters = Arc::new(Counters::default());
    let mut buffers = Vec::with_capacity(limit);
    for _ in 0..limit {
        let (buffer, _) = import_with(
            &domain,
            &probe,
            0,
            0,
            16,
            ReadyOn::synchronized(),
            TestOwner::new(1, &counters),
        )
        .unwrap();
        buffers.push(buffer);
    }
    let rejected = import_with(
        &domain,
        &probe,
        0,
        0,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(2, &counters),
    )
    .expect_err("pending foreign record limit");
    assert!(matches!(
        rejected.error,
        ForeignImportError::Backpressure { limit: got } if got == limit
    ));
    assert_eq!(counters.releases.load(Ordering::SeqCst), 0);
    drop(rejected);
    drop(buffers);
    domain.drain_foreign().unwrap();
    assert_eq!(counters.releases.load(Ordering::SeqCst), limit);
    let (buffer, _) = import_with(
        &domain,
        &probe,
        0,
        0,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(3, &counters),
    )
    .expect("capacity is released after drain");
    drop(buffer);
    domain.drain_foreign().unwrap();
    assert_eq!(counters.releases.load(Ordering::SeqCst), limit + 1);
}

#[test]
fn last_drop_from_another_thread_retires_on_host_drain() {
    let domain = stub_domain();
    let counters = Arc::new(Counters::default());
    let probe = MockProbe::new(valid_facts(0xa000, 0x100));
    let (buffer, allocation) = import_with(
        &domain,
        &probe,
        0xa000,
        64,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(1, &counters),
    )
    .unwrap();
    let handle = std::thread::spawn(move || drop(buffer));
    handle.join().unwrap();
    assert_eq!(counters.releases.load(Ordering::SeqCst), 0);
    assert!(!allocation.released());
    complete_foreign_events(&domain);
    domain.observe().unwrap();
    assert_eq!(counters.releases.load(Ordering::SeqCst), 1);
    assert_eq!(counters.drops.load(Ordering::SeqCst), 1);
    assert!(allocation.released());
    domain.observe().unwrap();
    assert_eq!(counters.releases.load(Ordering::SeqCst), 1);
}

struct PanickingOwner {
    releases: Arc<AtomicUsize>,
}

impl ForeignOwner for PanickingOwner {
    fn release(self: Box<Self>) {
        self.releases.fetch_add(1, Ordering::SeqCst);
        panic!("owner release callback panicked");
    }
}

#[test]
fn panicking_owner_callback_does_not_strand_the_rest_of_the_batch() {
    let domain = stub_domain();
    let panic_releases = Arc::new(AtomicUsize::new(0));
    let normal = Arc::new(Counters::default());
    let probe = MockProbe::new(valid_facts(0xd000, 0x200));
    let (first, first_alloc) = import_with(
        &domain,
        &probe,
        0xd000,
        64,
        16,
        ReadyOn::synchronized(),
        PanickingOwner {
            releases: Arc::clone(&panic_releases),
        },
    )
    .unwrap();
    let (second, second_alloc) = import_with(
        &domain,
        &probe,
        0xd080,
        64,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(2, &normal),
    )
    .unwrap();
    assert_eq!(first_alloc.outstanding(), 2);
    drop(first);
    drop(second);
    complete_foreign_events(&domain);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| domain.drain_foreign()));
    assert!(outcome.is_err(), "the owner panic must be re-raised");
    assert_eq!(panic_releases.load(Ordering::SeqCst), 1);
    assert_eq!(normal.releases.load(Ordering::SeqCst), 1);
    assert_eq!(normal.drops.load(Ordering::SeqCst), 1);
    assert!(second_alloc.released());
    // Post-panic contract: the panicking import stays `released() == false`
    // permanently even though its borrow accounting was returned.
    assert!(!first_alloc.released());
    assert_eq!(first_alloc.outstanding(), 0);
    assert_eq!(second_alloc.outstanding(), 0);
    assert_eq!(domain.stats().foreign_live, 0);

    // Both pending slots are returned: the whole configured capacity can be
    // imported again without Backpressure.
    let limit = domain.foreign_capacity_limit();
    let filler = Arc::new(Counters::default());
    let mut buffers = Vec::with_capacity(limit);
    for _ in 0..limit {
        let (buffer, _) = import_with(
            &domain,
            &probe,
            0,
            0,
            16,
            ReadyOn::synchronized(),
            TestOwner::new(3, &filler),
        )
        .expect("slot returned after panicking release");
        buffers.push(buffer);
    }
    let rejected = import_with(
        &domain,
        &probe,
        0,
        0,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(4, &filler),
    )
    .expect_err("capacity bound still applies");
    assert!(matches!(
        rejected.error,
        ForeignImportError::Backpressure { limit: got } if got == limit
    ));
    drop(rejected);
    drop(buffers);
    domain.drain_foreign().unwrap();
    assert_eq!(filler.releases.load(Ordering::SeqCst), limit);
}

#[test]
fn readiness_enqueue_is_the_commit_point_for_a_broken_domain() {
    let domain = stub_domain();
    let counters = Arc::new(Counters::default());
    let mut probe = MockProbe::new(valid_facts(0xe000, 0x100));
    probe.break_on_wait_stream = true;
    let outcome = import_with(
        &domain,
        &probe,
        0xe000,
        64,
        16,
        // SAFETY: mock probe never dereferences the stream handle.
        unsafe { ReadyOn::from_raw_stream(13) },
        TestOwner::new(1, &counters),
    );
    match outcome {
        Ok((buffer, allocation)) => {
            assert_eq!(probe.stream_calls.load(Ordering::SeqCst), 1);
            assert_eq!(counters.releases.load(Ordering::SeqCst), 0);
            assert_eq!(domain.stats().foreign_live, 1);
            assert_eq!(allocation.outstanding(), 1);
            drop(buffer);
            complete_foreign_events(&domain);
            // The domain is broken, so completion cannot be proved and the
            // owner is quarantined rather than returned or released early.
            assert!(domain.observe().is_err());
            assert_eq!(counters.releases.load(Ordering::SeqCst), 0);
        }
        Err(rejected) => panic!(
            "owner returned after the readiness wait was enqueued: {:?}",
            rejected.error
        ),
    }

    // A domain already broken before admission rejects before any wait.
    let domain = stub_domain();
    domain.mark_broken("already broken");
    let probe = MockProbe::new(valid_facts(0xf000, 0x100));
    let rejected = import_with(
        &domain,
        &probe,
        0xf000,
        64,
        16,
        // SAFETY: mock probe never dereferences the stream handle.
        unsafe { ReadyOn::from_raw_stream(17) },
        TestOwner::new(2, &counters),
    )
    .expect_err("broken before wait");
    assert!(matches!(rejected.error, ForeignImportError::Broken { .. }));
    assert_eq!(probe.stream_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn domain_drop_contains_panicking_release_and_returns_remaining_accounting() {
    let domain = stub_domain();
    let panic_releases = Arc::new(AtomicUsize::new(0));
    let normal = Arc::new(Counters::default());
    let probe = MockProbe::new(valid_facts(0xd800, 0x200));
    let (first, first_alloc) = import_with(
        &domain,
        &probe,
        0xd800,
        64,
        16,
        ReadyOn::synchronized(),
        PanickingOwner {
            releases: Arc::clone(&panic_releases),
        },
    )
    .unwrap();
    let (second, second_alloc) = import_with(
        &domain,
        &probe,
        0xd880,
        64,
        16,
        ReadyOn::synchronized(),
        TestOwner::new(2, &normal),
    )
    .unwrap();
    drop(first);
    drop(second);
    // Dropping the domain drains completed entries and must not let the
    // panicking release escape; the rest of the batch still releases.
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(domain)));
    assert!(
        outcome.is_ok(),
        "Domain::drop must not propagate a release panic"
    );
    assert_eq!(panic_releases.load(Ordering::SeqCst), 1);
    assert_eq!(normal.releases.load(Ordering::SeqCst), 1);
    assert_eq!(normal.drops.load(Ordering::SeqCst), 1);
    assert!(!first_alloc.released());
    assert_eq!(first_alloc.outstanding(), 0);
    assert!(second_alloc.released());
    assert_eq!(second_alloc.outstanding(), 0);
}
