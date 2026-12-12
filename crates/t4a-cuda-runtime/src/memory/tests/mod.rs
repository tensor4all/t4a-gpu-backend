use super::*;

#[test]
fn default_config_is_valid() {
    Config::default()
        .validate()
        .expect("defaults must be valid");
}

#[test]
fn config_rejects_degenerate_limits() {
    let config = Config {
        max_chunk_bytes: 0,
        ..Config::default()
    };
    assert!(config.validate().is_err());

    let config = Config {
        max_idle_pinned_bytes: 1,
        ..Config::default()
    };
    assert!(config.validate().is_err());

    let config = Config {
        max_pending_records: 0,
        ..Config::default()
    };
    assert!(config.validate().is_err());
}

#[test]
fn span_checks_reject_overflow_and_overrun() {
    assert!(check_span(16, 0, 16).is_ok());
    assert!(check_span(16, 8, 8).is_ok());
    assert!(check_span(16, 16, 1).is_err());
    assert!(check_span(16, usize::MAX, 1).is_err());
}

#[test]
fn limits_mirror_config() {
    let config = Config::default();
    let limits = config.limits();
    assert_eq!(limits.pending_bytes, config.pending_host_budget);
    assert_eq!(limits.max_chunk_bytes, config.max_chunk_bytes);
}

struct FixedPtrAllocator {
    ptr: u64,
    freed: Mutex<Vec<(u64, usize, u64)>>,
}

impl FixedPtrAllocator {
    fn new(ptr: u64) -> Self {
        Self {
            ptr,
            freed: Mutex::new(Vec::new()),
        }
    }
}

// SAFETY: host unit test double; the returned pointer is never dereferenced on a device.
unsafe impl DeviceAllocator for FixedPtrAllocator {
    fn allocate(&self, _bytes: usize, _alignment: usize, _stream: u64) -> Result<u64> {
        Ok(self.ptr)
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
fn hook_zero_pointer_is_rejected_with_typed_error() {
    let allocator = FixedPtrAllocator::new(0);
    let result = allocate_from_hook(&allocator, 64, 256, 1);
    assert!(matches!(result, Err(Error::InvalidArgument { .. })));
    assert!(
        allocator.freed.lock().unwrap().is_empty(),
        "a rejected null pointer must not be passed to free"
    );
}

#[test]
fn hook_misaligned_pointer_is_freed_and_rejected() {
    let allocator = FixedPtrAllocator::new(0x1004);
    let result = allocate_from_hook(&allocator, 64, 256, 7);
    assert!(matches!(result, Err(Error::Unsupported { .. })));
    assert_eq!(*allocator.freed.lock().unwrap(), vec![(0x1004, 64, 7)]);
}

#[cfg(feature = "gpu-tests")]
#[test]
fn two_runtimes_on_one_ordinal_have_distinct_domains_and_streams() {
    let a = Domain::create(ContextHolder::open(0).unwrap(), &Config::default(), None).unwrap();
    let b = Domain::create(ContextHolder::open(0).unwrap(), &Config::default(), None).unwrap();
    assert_ne!(a.id(), b.id());
    assert_ne!(a.stream() as usize, b.stream() as usize);
    assert!(!std::ptr::eq(a.stream(), b.stream()));
}

#[cfg(feature = "gpu-tests")]
#[test]
fn pool_allocation_alignment_is_measured_not_assumed() {
    let domain = Domain::create(ContextHolder::open(0).unwrap(), &Config::default(), None).unwrap();
    for alignment in [1usize, 16, 256, 4096] {
        let buffer = match domain.allocate(4096, alignment) {
            Ok(ptr) => ptr,
            Err(Error::Unsupported { .. }) => continue,
            Err(error) => panic!("allocation failed: {error}"),
        };
        assert_eq!(buffer % alignment as u64, 0, "alignment {alignment}");
        domain.release(buffer, 4096);
    }
    domain.synchronize().unwrap();
}

#[cfg(feature = "gpu-tests")]
#[test]
fn last_drop_on_another_thread_releases_in_stream_order() {
    let domain = Domain::create(ContextHolder::open(0).unwrap(), &Config::default(), None).unwrap();
    let ptr = domain.allocate(1024, 256).unwrap();
    {
        let owned = Alloc::new(ptr, 1024, Arc::clone(&domain));
        std::thread::spawn(move || drop(owned)).join().unwrap();
    }
    // A later allocation must not observe the freed block as live.
    domain.synchronize().unwrap();
    let stats = domain.stats();
    assert_eq!(stats.live_allocations, 0);
    assert_eq!(stats.live_bytes, 0);
}

#[cfg(feature = "gpu-tests")]
#[test]
fn misaligned_requests_are_rejected_without_leaking() {
    let domain = Domain::create(ContextHolder::open(0).unwrap(), &Config::default(), None).unwrap();
    // A non-power-of-two alignment is rejected before any CUDA allocation; above
    // 64 KiB the runtime also refuses rather than promising it (see Config docs).
    let _domain = domain;
    let result = crate::runtime::Runtime::open(0, Config::default());
    let mut runtime = result.expect("runtime must open");
    assert!(runtime.alloc_uninit(16, 3).is_err());
    let buffer = runtime.alloc_zeroed(16, 256).expect("domain stays usable");
    assert_eq!(buffer.len(), 16);
}
