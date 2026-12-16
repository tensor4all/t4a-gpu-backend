use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use crate::allocator::DeviceAllocator;

#[allow(unused_imports)]
use super::*;

struct BumpAllocator {
    next: AtomicU64,
    freed: Mutex<Vec<(u64, usize, u64)>>,
}

impl BumpAllocator {
    fn new(base: u64) -> Self {
        Self {
            next: AtomicU64::new(base),
            freed: Mutex::new(Vec::new()),
        }
    }
}

// SAFETY: host unit test double; returned addresses are synthetic and never dereferenced on a GPU.
unsafe impl DeviceAllocator for BumpAllocator {
    fn allocate(&self, bytes: usize, alignment: usize, _stream: u64) -> Result<u64> {
        let align = alignment.max(1) as u64;
        let current = self.next.load(Ordering::Relaxed);
        let aligned = (current + align - 1) & !(align - 1);
        let end = aligned + (bytes.max(1) as u64);
        self.next.store(end, Ordering::Relaxed);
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

#[test]
fn registering_another_domains_uninit_buffer_is_refused() {
    let first = Domain::stub_for_test(Arc::new(BumpAllocator::new(0x1000)));
    let second = Domain::stub_for_test(Arc::new(BumpAllocator::new(0x2000)));
    // SAFETY: stub domains use the synthetic allocator and issue no CUDA calls.
    let foreign = unsafe {
        with_raw(&second, Vec::new(), |raw| {
            raw.alloc_uninit(64, 256).unwrap()
        })
        .unwrap()
    };
    // SAFETY: the closure issues no CUDA call; it only asks to register another domain's buffer.
    let outcome = unsafe { with_raw(&first, Vec::new(), |raw| raw.register_uninit(&foreign)) };
    assert!(
        matches!(outcome, Ok(Err(Error::ForeignDomain))),
        "expected a foreign-domain refusal, got {outcome:?}"
    );
}

#[test]
fn raw_scope_alloc_uninit_and_register_uninit_account_without_zero_fill() {
    let allocator = Arc::new(BumpAllocator::new(0x4000));
    let domain = Domain::stub_for_test(allocator.clone());
    // SAFETY: stub domain uses the synthetic allocator and issues no CUDA calls.
    let (ptr, buffer) = unsafe {
        with_raw(&domain, Vec::new(), |raw| {
            assert!(matches!(
                raw.alloc_uninit(64, 0),
                Err(Error::InvalidArgument { .. })
            ));
            assert!(matches!(
                raw.alloc_uninit(64, 3),
                Err(Error::InvalidArgument { .. })
            ));
            assert!(matches!(
                raw.alloc_uninit(64, 1 << 20),
                Err(Error::Unsupported { .. })
            ));

            let empty = raw.alloc_uninit(0, 256).unwrap();
            assert!(empty.is_empty());
            assert_eq!(raw.register_uninit(&empty).unwrap(), 0);

            let uninit = raw.alloc_uninit(128, 256).unwrap();
            assert_eq!(uninit.len(), 128);
            assert_eq!(uninit.domain_id(), domain.id());
            let ptr = raw.register_uninit(&uninit).unwrap();
            assert_eq!(ptr, 0x4000);
            // Registration is idempotent.
            assert_eq!(raw.register_uninit(&uninit).unwrap(), ptr);

            // Converting to `Buffer` preserves the registered pointer.
            let init = uninit.assume_init();
            assert_eq!(init.alignment(), 256);
            assert_eq!(raw.device_ptr(&init).unwrap(), ptr);
            (ptr, init)
        })
        .unwrap()
    };

    let stats = domain.stats();
    assert_eq!(stats.live_allocations, 1);
    assert_eq!(stats.live_bytes, 128);
    assert_eq!(stats.retirement.allocations, 1);
    assert_eq!(stats.retirement.zero_fills, 0);

    drop(buffer);
    let after_drop = domain.stats();
    assert_eq!(after_drop.live_allocations, 0);
    assert_eq!(after_drop.live_bytes, 0);
    assert_eq!(*allocator.freed.lock().unwrap(), vec![(ptr, 128, 0)]);
}

#[cfg(feature = "gpu-tests")]
#[test]
fn raw_scope_exposes_the_runtime_stream_and_registered_buffers() {
    let mut runtime = crate::Runtime::open(0, crate::Config::default()).unwrap();
    let buffer = runtime.alloc_zeroed(64, 256).unwrap();
    let resource = RawResource::Buffer(&buffer);
    let keepalive = RawResource::Keepalive {
        value: Box::new(7u32),
        bytes: 4,
    };
    // SAFETY: only a memset within the registered buffer is issued, on this
    // runtime's own stream.
    let value = unsafe {
        runtime
            .with_raw(vec![resource, keepalive], |raw| {
                let ptr = raw.device_ptr(&buffer).unwrap();
                assert_eq!(raw.stream(), raw.stream());
                assert_ne!(ptr, 0);
                raw.domain_id()
            })
            .unwrap()
    };
    assert_eq!(value, runtime.domain_id().unwrap());
    runtime.synchronize().unwrap();
}

#[cfg(feature = "gpu-tests")]
#[test]
fn panicking_raw_closure_poisons_later_admission() {
    let mut runtime = crate::Runtime::open(0, crate::Config::default()).unwrap();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: the closure panics before issuing any CUDA call.
        unsafe {
            let _: () = runtime.with_raw(Vec::new(), |_raw| panic!("boom")).unwrap();
        }
    }));
    assert!(result.is_err());
    assert!(matches!(runtime.observe(), Err(Error::Broken { .. })));
}

#[cfg(feature = "gpu-tests")]
#[test]
fn unregistered_buffers_are_refused_inside_a_raw_scope() {
    let mut runtime = crate::Runtime::open(0, crate::Config::default()).unwrap();
    let outside = runtime.alloc_zeroed(16, 256).unwrap();
    // SAFETY: the closure only inspects pointers and issues no CUDA call.
    let outcome = unsafe { runtime.with_raw(Vec::new(), |raw| raw.device_ptr(&outside)) };
    match outcome {
        Ok(Err(Error::InvalidArgument { .. })) => {}
        other => panic!("expected an invalid-argument refusal, got {other:?}"),
    }
}

#[cfg(feature = "gpu-tests")]
#[test]
fn a_buffer_can_be_registered_after_the_scope_opens() {
    let mut runtime = crate::Runtime::open(0, crate::Config::default()).unwrap();
    let declared = runtime.alloc_zeroed(64, 256).unwrap();
    let late = runtime.alloc_zeroed(128, 256).unwrap();
    // SAFETY: the closure only reads addresses; the late buffer is registered before its address
    // is used, and both allocations outlive the scope.
    let (late_ptr, declared_ptr) = unsafe {
        runtime
            .with_raw(vec![RawResource::Buffer(&declared)], |raw| {
                let late_ptr = raw.register(&late).unwrap();
                // Registration is idempotent and makes the buffer readable through the scope.
                assert_eq!(raw.register(&late).unwrap(), late_ptr);
                assert_eq!(raw.device_ptr(&late).unwrap(), late_ptr);
                (late_ptr, raw.device_ptr(&declared).unwrap())
            })
            .unwrap()
    };
    assert_ne!(late_ptr, 0);
    assert_ne!(late_ptr, declared_ptr);
    runtime.synchronize().unwrap();
}

#[cfg(feature = "gpu-tests")]
#[test]
fn registering_another_runtimes_buffer_is_refused() {
    let mut first = crate::Runtime::open(0, crate::Config::default()).unwrap();
    let mut second = crate::Runtime::open(0, crate::Config::default()).unwrap();
    let foreign = second.alloc_zeroed(64, 256).unwrap();
    // SAFETY: the closure issues no CUDA call; it only asks to register another runtime's buffer.
    let outcome = unsafe { first.with_raw(Vec::new(), |raw| raw.register(&foreign)) };
    assert!(
        matches!(outcome, Ok(Err(crate::Error::ForeignDomain))),
        "expected a foreign-domain refusal, got {outcome:?}"
    );
    first.synchronize().unwrap();
    second.synchronize().unwrap();
}

#[cfg(feature = "gpu-tests")]
#[test]
fn registering_another_runtimes_uninit_buffer_is_refused() {
    let mut first = crate::Runtime::open(0, crate::Config::default()).unwrap();
    let mut second = crate::Runtime::open(0, crate::Config::default()).unwrap();
    let foreign = second.alloc_uninit(64, 256).unwrap();
    // SAFETY: the closure issues no CUDA call; it only asks to register another runtime's buffer.
    let outcome = unsafe { first.with_raw(Vec::new(), |raw| raw.register_uninit(&foreign)) };
    assert!(
        matches!(outcome, Ok(Err(crate::Error::ForeignDomain))),
        "expected a foreign-domain refusal, got {outcome:?}"
    );
    first.synchronize().unwrap();
    second.synchronize().unwrap();
}

#[cfg(feature = "gpu-tests")]
#[test]
fn a_scope_can_allocate_without_taking_the_runtime_back() {
    let mut runtime = crate::Runtime::open(0, crate::Config::default()).unwrap();
    // SAFETY: the closure allocates on this scope's stream and reads the pointer back.
    let allocated = unsafe {
        runtime
            .with_raw(Vec::new(), |raw| {
                let allocated = raw.alloc_zeroed(256, 256).unwrap();
                // A fresh allocation becomes addressable by registering it, exactly like one the
                // caller declared up front.
                assert_eq!(
                    raw.register(&allocated).unwrap(),
                    raw.device_ptr(&allocated).unwrap()
                );
                raw.device_ptr(&allocated).unwrap()
            })
            .unwrap()
    };
    assert_ne!(allocated, 0);
    runtime.synchronize().unwrap();
}

struct RawTestOwner {
    releases: Arc<std::sync::atomic::AtomicUsize>,
}

impl crate::foreign::ForeignOwner for RawTestOwner {
    fn release(self: Box<Self>) {
        self.releases
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

struct RawTestProbe {
    facts: crate::foreign::PointerFacts,
}

impl crate::foreign::ForeignProbe for RawTestProbe {
    fn pointer_facts(
        &self,
        _domain: &Arc<Domain>,
        _ptr: u64,
    ) -> std::result::Result<crate::foreign::PointerFacts, crate::foreign::ForeignImportError> {
        Ok(self.facts.clone())
    }

    fn wait_stream(
        &self,
        _domain: &Arc<Domain>,
        _stream: u64,
    ) -> std::result::Result<(), crate::foreign::ForeignImportError> {
        Ok(())
    }

    fn wait_event(
        &self,
        _domain: &Arc<Domain>,
        _event: u64,
    ) -> std::result::Result<(), crate::foreign::ForeignImportError> {
        Ok(())
    }
}

#[test]
fn dynamically_registered_foreign_buffer_is_retained_through_closure_exit() {
    let allocator = Arc::new(BumpAllocator::new(0x5000));
    let domain = Domain::stub_for_test(allocator);
    let releases = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let probe = RawTestProbe {
        facts: crate::foreign::PointerFacts {
            memory_type: 2,
            device_ordinal: 0,
            context: Some(0),
            base: 0x8000,
            range_bytes: 0x100,
            mempool: None,
            pool_access: None,
        },
    };
    // SAFETY: stub domain issues no CUDA calls; the probe supplies all facts.
    let (buffer, allocation) = unsafe {
        crate::foreign::import_foreign_with(
            &domain,
            0x8000,
            64,
            16,
            crate::foreign::ReadyOn::synchronized(),
            RawTestOwner {
                releases: Arc::clone(&releases),
            },
            &probe,
        )
    }
    .expect("import");
    // SAFETY: stub domain issues no CUDA calls; the closure only registers the
    // imported buffer, drops its handle and models enqueuing a read on the
    // scope stream after the drop.
    let ptr = unsafe {
        with_raw(&domain, Vec::new(), |raw| {
            let ptr = raw.register(&buffer).unwrap();
            assert_eq!(ptr, 0x8000);
            drop(buffer);
            // The retained handle keeps the allocation alive, so dropping the
            // caller's last handle did not record a retirement event before the
            // read that would be enqueued after it.
            assert_eq!(domain.stub_foreign_state().lock().unwrap().next_event, 0);
            assert_eq!(allocation.outstanding(), 1);
            assert!(!allocation.released());
            ptr
        })
        .unwrap()
    };
    assert_eq!(ptr, 0x8000);
    // Leaving the closure released the retained handle and recorded the
    // retirement event (token 1; the stub stores the next token) after the
    // scope's stream work.
    assert_eq!(domain.stub_foreign_state().lock().unwrap().next_event, 2);
    assert_eq!(allocation.outstanding(), 1);
    domain.drain_foreign().unwrap();
    assert_eq!(
        releases.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "owner must not release before the read event completes"
    );
    assert!(!allocation.released());
    domain
        .stub_foreign_state()
        .lock()
        .unwrap()
        .completed
        .insert(1);
    domain.drain_foreign().unwrap();
    assert_eq!(releases.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert!(allocation.released());
    assert_eq!(allocation.outstanding(), 0);
}

#[test]
fn dynamically_registered_foreign_buffer_is_retained_through_closure_unwind() {
    let allocator = Arc::new(BumpAllocator::new(0x5000));
    let domain = Domain::stub_for_test(allocator);
    let releases = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let probe = RawTestProbe {
        facts: crate::foreign::PointerFacts {
            memory_type: 2,
            device_ordinal: 0,
            context: Some(0),
            base: 0x8000,
            range_bytes: 0x100,
            mempool: None,
            pool_access: None,
        },
    };
    // SAFETY: stub domain issues no CUDA calls; the probe supplies all facts.
    let (buffer, allocation) = unsafe {
        crate::foreign::import_foreign_with(
            &domain,
            0x8000,
            64,
            16,
            crate::foreign::ReadyOn::synchronized(),
            RawTestOwner {
                releases: Arc::clone(&releases),
            },
            &probe,
        )
    }
    .expect("import");
    // SAFETY: stub domain issues no CUDA calls; the closure only registers the
    // imported buffer, drops its handle and then unwinds.
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        with_raw(&domain, Vec::new(), |raw| {
            let ptr = raw.register(&buffer).unwrap();
            assert_eq!(ptr, 0x8000);
            drop(buffer);
            // The retained handle must keep the allocation alive until unwind
            // leaves the scope, so no retirement event is recorded yet.
            assert_eq!(domain.stub_foreign_state().lock().unwrap().next_event, 0);
            assert_eq!(allocation.outstanding(), 1);
            assert!(!allocation.released());
            panic!("closure unwind");
        })
    }));
    assert!(outcome.is_err());
    // Unwind drops the panic guard (poisoning and sealing the scope) before the
    // retained handles, so the import is quarantined rather than released early.
    assert_eq!(domain.stub_foreign_state().lock().unwrap().next_event, 0);
    assert_eq!(allocation.outstanding(), 1);
    assert!(!allocation.released());
    assert!(domain.broken().is_some());
    drop(domain);
    assert_eq!(releases.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert_eq!(allocation.outstanding(), 1);
    assert!(!allocation.released());
}
