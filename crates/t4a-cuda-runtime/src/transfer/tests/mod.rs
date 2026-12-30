#[allow(unused_imports)]
use super::*;

#[cfg(feature = "gpu-tests")]
#[test]
fn upload_roundtrip_is_byte_exact() {
    let mut runtime = crate::Runtime::open(0, crate::Config::default()).unwrap();
    let payload: Vec<u8> = (0..2048u32).map(|value| value as u8).collect();
    let buffer = runtime.upload(&payload).unwrap();
    let mut pending = runtime.download(&buffer).unwrap();
    assert_eq!(pending.wait().unwrap(), payload);
}

#[cfg(feature = "gpu-tests")]
#[test]
fn small_pending_budget_still_moves_a_large_transfer() {
    let config = crate::Config {
        max_chunk_bytes: 4096,
        max_idle_pinned_bytes: 4096,
        pending_host_budget: 8192,
        ..crate::Config::default()
    };
    let mut runtime = crate::Runtime::open(0, config).unwrap();
    let payload: Vec<u8> = (0..40_960u32).map(|value| value as u8).collect();
    let buffer = runtime.upload(&payload).unwrap();
    assert_eq!(buffer.len(), payload.len());
    let mut pending = runtime.download(&buffer).unwrap();
    assert_eq!(pending.wait().unwrap(), payload);
}

#[cfg(feature = "gpu-tests")]
#[test]
fn dropped_and_forgotten_downloads_do_not_free_staging_early() {
    let mut runtime = crate::Runtime::open(0, crate::Config::default()).unwrap();
    let payload: Vec<u8> = (0..8192u32).map(|value| value as u8).collect();
    let buffer = runtime.upload(&payload).unwrap();

    drop(runtime.download(&buffer).unwrap());
    // Deliberately forget an observation handle: the runtime must still own the
    // in-flight staging and never write into freed host memory.
    std::mem::forget(runtime.download(&buffer).unwrap());

    // Later admissions still succeed and are ordered after the dropped downloads.
    let again = runtime.upload(&payload).unwrap();
    let mut pending = runtime.download(&again).unwrap();
    assert_eq!(pending.wait().unwrap(), payload);
}

#[cfg(feature = "gpu-tests")]
#[test]
fn source_may_be_dropped_right_after_same_device_copy_admission() {
    let config = crate::Config::default();
    let mut source_runtime = crate::Runtime::open(0, config.clone()).unwrap();
    let mut destination = crate::Runtime::open(0, config).unwrap();
    let payload: Vec<u8> = (0..4096u32).map(|value| value as u8).collect();
    let source = source_runtime.upload(&payload).unwrap();
    let (copy, _completion, route) = destination
        .copy_between(&mut source_runtime, &source)
        .unwrap();
    assert_eq!(route, CopyRoute::SameDevice);
    drop(source);
    let mut pending = destination.download(&copy).unwrap();
    assert_eq!(pending.wait().unwrap(), payload);
}

#[cfg(feature = "gpu-tests")]
#[test]
fn injected_post_enqueue_failure_quarantines_the_source() {
    use crate::retirement::{arm_fault, disarm_fault, FaultPoint};

    let config = crate::Config::default();
    let mut source_runtime = crate::Runtime::open(0, config.clone()).unwrap();
    let mut destination = crate::Runtime::open(0, config).unwrap();
    let payload: Vec<u8> = (0..2048u32).map(|value| value as u8).collect();
    let source = source_runtime.upload(&payload).unwrap();

    arm_fault(FaultPoint::BeforeEventRecord);
    let outcome = destination.copy_between(&mut source_runtime, &source);
    disarm_fault();
    assert!(outcome.is_err(), "the injected fault must be reported");

    // The source allocation must not be released while a foreign read may still
    // be queued, and further admission on the source is refused.
    drop(source);
    assert!(matches!(
        source_runtime.upload(&payload),
        Err(crate::Error::Broken { .. })
    ));
    // The destination owns a copy it never published; observation reports the
    // failure instead of claiming readiness.
    // The destination must not report the unpublished copy as ready.
    match destination.observe() {
        Err(_) => {}
        Ok(()) => assert_eq!(destination.stats().pending_records, 0),
    }
}

#[cfg(feature = "gpu-tests")]
#[test]
fn injected_chunk_commit_failure_poisons_the_owner() {
    use crate::retirement::{arm_fault, disarm_fault, FaultPoint};

    let mut runtime = crate::Runtime::open(0, crate::Config::default()).unwrap();
    arm_fault(FaultPoint::AfterChunkEnqueue);
    let upload = runtime.upload(&[1u8; 64]);
    disarm_fault();
    assert!(upload.is_err(), "the injected fault must be reported");
    assert!(matches!(
        runtime.upload(&[1u8; 64]),
        Err(crate::Error::Broken { .. })
    ));
}

#[cfg(feature = "gpu-tests")]
#[test]
fn injected_source_back_wait_failure_quarantines_the_source() {
    use crate::retirement::{arm_fault, disarm_fault, FaultPoint};

    let config = crate::Config::default();
    let mut source_runtime = crate::Runtime::open(0, config.clone()).unwrap();
    let mut destination = crate::Runtime::open(0, config).unwrap();
    let payload: Vec<u8> = (0..1024u32).map(|value| value as u8).collect();
    let source = source_runtime.upload(&payload).unwrap();

    arm_fault(FaultPoint::BeforeSourceBackWait);
    let outcome = destination.copy_between(&mut source_runtime, &source);
    disarm_fault();
    assert!(
        outcome.is_err(),
        "the injected back-wait fault must be reported"
    );
    drop(source);
    assert!(matches!(
        source_runtime.upload(&payload),
        Err(crate::Error::Broken { .. })
    ));
}

#[cfg(feature = "gpu-tests")]
struct StreamGateState {
    open: std::sync::Mutex<bool>,
    condvar: std::sync::Condvar,
}

#[cfg(feature = "gpu-tests")]
unsafe extern "C" fn wait_for_stream_gate(data: *mut std::ffi::c_void) {
    // SAFETY: `data` was produced by `Arc::into_raw` on a cloned `Arc<StreamGateState>`
    // owned by this callback invocation. Reclaiming it here guarantees the state
    // outlives the callback even if the guard drops first. No CUDA calls are made.
    let state = unsafe { std::sync::Arc::from_raw(data as *const StreamGateState) };
    let mut open = state.open.lock().unwrap_or_else(|p| p.into_inner());
    while !*open {
        open = state.condvar.wait(open).unwrap_or_else(|p| p.into_inner());
    }
}

#[cfg(feature = "gpu-tests")]
struct StreamGateGuard {
    state: std::sync::Arc<StreamGateState>,
}

#[cfg(feature = "gpu-tests")]
impl StreamGateGuard {
    /// Block `stream` with a host callback until [`Self::open`] or [`Drop`] runs.
    fn block_stream(stream: u64) -> Self {
        let state = std::sync::Arc::new(StreamGateState {
            open: std::sync::Mutex::new(false),
            condvar: std::sync::Condvar::new(),
        });
        let raw = std::sync::Arc::into_raw(std::sync::Arc::clone(&state)) as *mut std::ffi::c_void;
        let holder = crate::context::ContextHolder::open(0).unwrap();
        let _scope = holder.activate().unwrap();
        // SAFETY: `stream` belongs to the activated primary context of device 0,
        // `wait_for_stream_gate` makes no CUDA calls, and `raw` transfers one `Arc`
        // reference that the callback reclaims when it runs.
        let launched = unsafe {
            cudarc::driver::result::stream::launch_host_function(
                stream as usize as cudarc::driver::sys::CUstream,
                wait_for_stream_gate,
                raw,
            )
        };
        if let Err(error) = launched {
            // SAFETY: the launch failed so CUDA will never run the callback; reclaim the Arc.
            unsafe {
                drop(std::sync::Arc::from_raw(raw as *const StreamGateState));
            }
            panic!("failed to launch host gate function on destination stream: {error}");
        }
        Self { state }
    }

    fn open(&self) {
        let mut open = self.state.open.lock().unwrap_or_else(|p| p.into_inner());
        *open = true;
        self.state.condvar.notify_all();
    }
}

#[cfg(feature = "gpu-tests")]
impl Drop for StreamGateGuard {
    fn drop(&mut self) {
        self.open();
    }
}

#[cfg(feature = "gpu-tests")]
fn query_stream_status(stream: u64) -> cudarc::driver::sys::CUresult {
    let holder = crate::context::ContextHolder::open(0).unwrap();
    let _scope = holder.activate().unwrap();
    // SAFETY: `stream` belongs to the activated primary context of device 0.
    unsafe { cudarc::driver::sys::cuStreamQuery(stream as usize as cudarc::driver::sys::CUstream) }
}

#[cfg(feature = "gpu-tests")]
fn held_destination_read_keeps_source_allocation(
    mut source_runtime: crate::Runtime,
    mut destination: crate::Runtime,
    allocator: Option<&std::sync::Arc<crate::CachingAllocator>>,
) {
    use crate::retirement::{arm_fault, disarm_fault, FaultPoint};
    use cudarc::driver::sys::CUresult;

    let payload: Vec<u8> = (0..1024u32).map(|value| value as u8).collect();
    let source = source_runtime.upload(&payload).unwrap();
    let source_ptr: u64 = source.device_ptr();
    let source_stream = source_runtime.stream_id().unwrap();
    let destination_stream = destination.stream_id().unwrap();
    let used_before = source_runtime.stats().pool_used_bytes;
    assert!(
        used_before > 0,
        "the source allocation must be accounted for"
    );

    // Hold the destination stream before queueing the copy so the destination
    // read stays genuinely pending across all assertions below. Because `gate`
    // is a local variable and both runtimes are parameters, Rust drops `gate`
    // (opening it) before either runtime's `Drop` synchronizes its stream, even
    // on panic.
    let gate = StreamGateGuard::block_stream(destination_stream);

    // The fault is injected after the destination copy is enqueued behind the
    // host gate and before the source stream waits on it: the destination read
    // is held pending and the source runtime becomes broken.
    arm_fault(FaultPoint::BeforeSourceBackWait);
    let outcome = destination.copy_between(&mut source_runtime, &source);
    disarm_fault();
    assert!(outcome.is_err(), "the injected fault must be reported");
    // In pool mode `pool_used_bytes` is the source runtime's own pool; in VMM
    // mode it covers both runtimes through the shared allocator, whose temporary
    // destination buffer was released when `copy_between` returned `Err`,
    // leaving only the source allocation accounted for.
    assert_eq!(
        source_runtime.stats().pool_used_bytes,
        used_before,
        "only the source allocation should remain accounted for right after the injected fault"
    );

    let mut dst_done = destination.checkpoint().unwrap();
    assert_eq!(
        dst_done.poll().unwrap(),
        None,
        "destination checkpoint must be pending while the stream gate is closed"
    );
    assert_eq!(
        query_stream_status(destination_stream),
        CUresult::CUDA_ERROR_NOT_READY,
        "destination stream must report not ready while the stream gate is closed"
    );

    // Drop the source buffer and synchronize only the source stream while the
    // destination read is held pending; the quarantined allocation must stay
    // live and unreusable.
    drop(source);
    {
        let holder = crate::context::ContextHolder::open(0).unwrap();
        let _scope = holder.activate().unwrap();
        // SAFETY: the stream belongs to the activated primary context of device 0.
        unsafe {
            cudarc::driver::result::stream::synchronize(
                source_stream as usize as cudarc::driver::sys::CUstream,
            )
        }
        .expect("synchronizing the source stream alone must succeed");
    }
    assert_eq!(
        dst_done.poll().unwrap(),
        None,
        "destination checkpoint must still be pending after synchronizing the source alone"
    );
    assert_eq!(
        query_stream_status(destination_stream),
        CUresult::CUDA_ERROR_NOT_READY,
        "destination stream must still be not ready after synchronizing the source alone"
    );
    assert_eq!(
        source_runtime.stats().pool_used_bytes,
        used_before,
        "the quarantined source allocation must not be freed by synchronizing the source alone"
    );

    if let Some(allocator) = allocator {
        // A same-size allocation on the source stream must not hand the
        // quarantined block out again.
        let probe = allocator.malloc(payload.len(), source_stream).unwrap();
        assert_ne!(
            probe, source_ptr,
            "the quarantined source block must not be handed out again"
        );
        allocator.free_ptr(probe).unwrap();
    }

    assert_eq!(
        dst_done.poll().unwrap(),
        None,
        "destination checkpoint must remain pending after all allocator assertions"
    );
    assert_eq!(
        query_stream_status(destination_stream),
        CUresult::CUDA_ERROR_NOT_READY,
        "destination stream must remain not ready after all allocator assertions"
    );

    // Open the gate and verify that the held destination copy completes cleanly.
    gate.open();
    destination.synchronize().unwrap();
    assert_eq!(
        dst_done.poll().unwrap(),
        Some(()),
        "destination checkpoint must complete once the gate opens"
    );
    assert_eq!(
        query_stream_status(destination_stream),
        CUresult::CUDA_SUCCESS,
        "destination stream must be ready once synchronized after opening the gate"
    );
}

#[cfg(feature = "gpu-tests")]
#[test]
fn held_destination_read_keeps_quarantined_source_allocation_pool() {
    let config = crate::Config::default();
    let source_runtime = crate::Runtime::open(0, config.clone()).unwrap();
    let destination = crate::Runtime::open(0, config).unwrap();
    held_destination_read_keeps_source_allocation(source_runtime, destination, None);
}

#[cfg(feature = "gpu-tests")]
#[test]
fn held_destination_read_keeps_quarantined_source_allocation_vmm() {
    let allocator = crate::CachingAllocator::new(0).unwrap();
    let hook: std::sync::Arc<dyn crate::DeviceAllocator> = allocator.clone();
    let config = crate::Config::default();
    let source_runtime =
        crate::Runtime::open_with_allocator(0, config.clone(), hook.clone()).unwrap();
    let destination = crate::Runtime::open_with_allocator(0, config, hook).unwrap();
    held_destination_read_keeps_source_allocation(source_runtime, destination, Some(&allocator));
}

#[cfg(feature = "gpu-tests")]
#[test]
fn source_mutation_after_upload_does_not_reach_the_device() {
    let mut runtime = crate::Runtime::open(0, crate::Config::default()).unwrap();
    let mut caller = vec![7u8; 4096];
    let buffer = runtime.upload(&caller).unwrap();
    // The runtime copied into its own staging before returning.
    caller.fill(9);
    let mut pending = runtime.download(&buffer).unwrap();
    assert_eq!(pending.wait().unwrap(), vec![7u8; 4096]);
}

#[cfg(feature = "gpu-tests")]
#[test]
fn owned_pinned_upload_uses_direct_and_staged_routes() {
    let config = crate::Config {
        max_chunk_bytes: 1024,
        max_idle_pinned_bytes: 2048,
        pending_host_budget: 2048,
        ..crate::Config::default()
    };
    let mut runtime = crate::Runtime::open(0, config).unwrap();

    // Fits the budget: direct DMA from the consumed pinned allocation.
    let mut small = runtime.alloc_pinned(512).unwrap();
    small.as_mut_slice().fill(3);
    let direct = runtime.upload_owned(small).unwrap();
    let mut pending = runtime.download(&direct).unwrap();
    assert_eq!(pending.wait().unwrap(), vec![3u8; 512]);

    // Larger than the budget: staged through bounded chunks.
    let mut large = runtime.alloc_pinned(8192).unwrap();
    large.as_mut_slice().fill(5);
    let staged = runtime.upload_owned(large).unwrap();
    let mut pending = runtime.download(&staged).unwrap();
    assert_eq!(pending.wait().unwrap(), vec![5u8; 8192]);
}
