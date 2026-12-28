//! Foreign read-only imports on one real GPU.
//!
//! Run with `--features gpu-tests`; a missing device fails rather than skipping.

#![cfg(feature = "gpu-tests")]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use cudarc::driver::sys;
use t4a_cuda_runtime::{
    Arg, Buffer, CompileRequest, Config, ForeignOwner, LaunchConfig, RawResource, ReadyOn, Runtime,
    UninitBuffer,
};

const SCALE2: &str = r#"
extern "C" __global__ void scale2(const unsigned char* input, unsigned char* output, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        output[i] = (unsigned char)(input[i] * 2u);
    }
}
"#;

fn open() -> Runtime {
    Runtime::open(0, Config::default()).expect("a usable CUDA device is required")
}

fn bind_scale2(runtime: &mut Runtime) -> t4a_cuda_runtime::BoundFunction {
    let artifact = runtime
        .compile(&CompileRequest::new("scale2-foreign", SCALE2))
        .expect("kernel must compile");
    runtime
        .bind(&artifact, "scale2")
        .expect("entry point must bind")
}

fn launch_scale2(
    runtime: &mut Runtime,
    function: &t4a_cuda_runtime::BoundFunction,
    input: &Buffer,
) -> Buffer {
    let out: UninitBuffer = runtime.alloc_uninit(input.len(), 256).expect("allocation");
    let threads = 128u32;
    let blocks = (input.len() as u32).div_ceil(threads);
    // SAFETY: `scale2` reads `input.len()` bytes and fully overwrites the same
    // number of bytes in `out`; dimensions cover the whole domain.
    unsafe {
        runtime
            .launch(
                function,
                LaunchConfig::new(blocks, threads),
                &[
                    Arg::DevicePtr(input),
                    Arg::DevicePtrUninit(&out),
                    Arg::U64(input.len() as u64),
                ],
            )
            .expect("launch must be admitted");
    }
    // SAFETY: the launch fully overwrites every byte of `out`.
    unsafe { out.assume_init() }
}

#[derive(Clone, Copy)]
enum FreeKind {
    Sync,
    Async(u64),
}

struct TrackingOwner {
    ptr: u64,
    free: FreeKind,
    releases: Arc<AtomicUsize>,
    errors: Arc<Mutex<Vec<String>>>,
}

impl TrackingOwner {
    fn new(ptr: u64, free: FreeKind) -> (Self, Arc<AtomicUsize>, Arc<Mutex<Vec<String>>>) {
        let releases = Arc::new(AtomicUsize::new(0));
        let errors = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                ptr,
                free,
                releases: Arc::clone(&releases),
                errors: Arc::clone(&errors),
            },
            releases,
            errors,
        )
    }
}

impl ForeignOwner for TrackingOwner {
    fn release(self: Box<Self>) {
        // If the runtime had freed the imported pointer behind the owner, this
        // query would fail before the owner itself frees it.
        let mut memory_type = 0u32;
        let status = unsafe {
            sys::cuPointerGetAttribute(
                (&mut memory_type) as *mut u32 as *mut std::ffi::c_void,
                sys::CUpointer_attribute::CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                self.ptr as sys::CUdeviceptr,
            )
        };
        if status != sys::CUresult::CUDA_SUCCESS {
            self.errors.lock().unwrap().push(format!(
                "pointer was no longer registered before owner release: {status:?}"
            ));
        }
        let status = match self.free {
            FreeKind::Sync => unsafe { sys::cuMemFree_v2(self.ptr as sys::CUdeviceptr) },
            FreeKind::Async(stream) => unsafe {
                sys::cuMemFreeAsync(
                    self.ptr as sys::CUdeviceptr,
                    stream as usize as sys::CUstream,
                )
            },
        };
        if status != sys::CUresult::CUDA_SUCCESS {
            self.errors
                .lock()
                .unwrap()
                .push(format!("owner free failed: {status:?}"));
        }
        self.releases.fetch_add(1, Ordering::SeqCst);
    }
}

fn alloc_ordinary(runtime: &mut Runtime, bytes: usize, fill: u8) -> u64 {
    // SAFETY: raw driver allocation inside the runtime's active primary context.
    unsafe {
        runtime
            .with_raw(Vec::new(), |raw| {
                let mut ptr = 0u64;
                assert_eq!(
                    sys::cuMemAlloc_v2(&mut ptr, bytes),
                    sys::CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    sys::cuMemsetD8Async(ptr, fill, bytes, raw.stream() as usize as sys::CUstream),
                    sys::CUresult::CUDA_SUCCESS
                );
                ptr
            })
            .expect("raw allocation context")
    }
}

fn create_producer_stream(runtime: &mut Runtime) -> u64 {
    // SAFETY: creates a stream in the runtime's active primary context.
    unsafe {
        runtime
            .with_raw(Vec::new(), |_| {
                let mut stream = std::ptr::null_mut();
                assert_eq!(
                    sys::cuStreamCreate(
                        &mut stream,
                        sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32
                    ),
                    sys::CUresult::CUDA_SUCCESS
                );
                stream as usize as u64
            })
            .expect("stream creation context")
    }
}

fn alloc_pooled_on(runtime: &mut Runtime, producer_stream: u64, bytes: usize, fill: u8) -> u64 {
    // SAFETY: stream-ordered allocation on a producer stream in the runtime's
    // primary context.
    unsafe {
        runtime
            .with_raw(Vec::new(), |_| {
                let mut ptr = 0u64;
                assert_eq!(
                    sys::cuMemAllocAsync(
                        &mut ptr,
                        bytes,
                        producer_stream as usize as sys::CUstream
                    ),
                    sys::CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    sys::cuMemsetD8Async(
                        ptr,
                        fill,
                        bytes,
                        producer_stream as usize as sys::CUstream
                    ),
                    sys::CUresult::CUDA_SUCCESS
                );
                ptr
            })
            .expect("pooled allocation context")
    }
}

fn finish_producer_stream(runtime: &mut Runtime, producer_stream: u64, event: Option<u64>) {
    // SAFETY: synchronizes/destroys producer-side handles after every consumer
    // use and owner release have completed.
    unsafe {
        runtime
            .with_raw(Vec::new(), |_| {
                if let Some(event) = event {
                    assert_eq!(
                        sys::cuEventSynchronize(event as usize as sys::CUevent),
                        sys::CUresult::CUDA_SUCCESS
                    );
                    assert_eq!(
                        sys::cuEventDestroy_v2(event as usize as sys::CUevent),
                        sys::CUresult::CUDA_SUCCESS
                    );
                }
                assert_eq!(
                    sys::cuStreamSynchronize(producer_stream as usize as sys::CUstream),
                    sys::CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    sys::cuStreamDestroy_v2(producer_stream as usize as sys::CUstream),
                    sys::CUresult::CUDA_SUCCESS
                );
            })
            .expect("producer teardown context")
    }
}

#[test]
fn ordinary_foreign_memory_reads_through_launch_and_raw_paths() {
    let mut runtime = open();
    let bytes = 512usize;
    let ptr = alloc_ordinary(&mut runtime, bytes, 3);
    let before = runtime.stats();
    let (owner, releases, errors) = TrackingOwner::new(ptr, FreeKind::Sync);
    // SAFETY: `ptr` is a live device allocation and the producer write was
    // enqueued on this same runtime stream before import.
    let (foreign, allocation) = unsafe {
        runtime
            .import_foreign(ptr, bytes, 16, ReadyOn::synchronized(), owner)
            .expect("ordinary foreign import")
    };
    let after = runtime.stats();
    assert_eq!(after.live_allocations, before.live_allocations);
    assert_eq!(after.live_bytes, before.live_bytes);
    assert_eq!(after.retirement.allocations, before.retirement.allocations);
    assert_eq!(after.pool_used_bytes, before.pool_used_bytes);
    assert_eq!(after.foreign_live, before.foreign_live + 1);
    assert_eq!(after.foreign_live_bytes, before.foreign_live_bytes + bytes);
    assert!(foreign.is_read_only());
    assert!(foreign.is_foreign());
    assert_eq!(allocation.base(), ptr);
    assert!(allocation.range_bytes() >= bytes);

    let function = bind_scale2(&mut runtime);
    // Existing checked launch path.
    let out = launch_scale2(&mut runtime, &function, &foreign);
    // Raw launch path using the same imported buffer.
    let raw_out: UninitBuffer = runtime.alloc_uninit(bytes, 256).unwrap();
    // SAFETY: raw path reads the registered foreign buffer and fully overwrites
    // `raw_out` on this runtime's stream.
    unsafe {
        runtime
            .with_raw(vec![RawResource::Buffer(&foreign)], |raw| {
                let pointer = raw.device_ptr(&foreign)?;
                raw.launch(
                    &function,
                    LaunchConfig::new((bytes as u32).div_ceil(128), 128),
                    &[
                        Arg::U64(pointer),
                        Arg::DevicePtrUninit(&raw_out),
                        Arg::U64(bytes as u64),
                    ],
                )
            })
            .expect("raw admission")
            .expect("raw launch");
    }
    // SAFETY: the raw launch fully overwrote `raw_out`.
    let raw_out = unsafe { raw_out.assume_init() };

    // Early drop after queued device reads: the owner must stay unconsumed.
    drop(foreign);
    assert_eq!(releases.load(Ordering::SeqCst), 0);
    assert!(!allocation.released());
    let mut pending = runtime.download(&out).unwrap();
    assert_eq!(pending.wait().unwrap(), vec![6u8; bytes]);
    let mut pending = runtime.download(&raw_out).unwrap();
    assert_eq!(pending.wait().unwrap(), vec![6u8; bytes]);
    runtime.synchronize().unwrap();
    runtime.observe().unwrap();
    assert_eq!(releases.load(Ordering::SeqCst), 1);
    assert!(allocation.released());
    assert_eq!(allocation.outstanding(), 0);
    assert!(errors.lock().unwrap().is_empty(), "{:?}", errors);
    let stats = runtime.stats();
    assert_eq!(stats.foreign_live, 0);
    assert_eq!(stats.foreign_live_bytes, 0);
}

#[test]
fn pooled_foreign_memory_with_stream_and_event_producer_ordering() {
    let mut runtime = open();
    let producer_stream = create_producer_stream(&mut runtime);
    let bytes = 1024usize;

    // Producer stream ordering: memset on `producer_stream`, import waits via
    // ReadyOn::from_raw_stream, consumer reads immediately on the runtime stream.
    let ptr = alloc_pooled_on(&mut runtime, producer_stream, bytes, 5);
    let before = runtime.stats();
    let (owner, releases, errors) = TrackingOwner::new(ptr, FreeKind::Async(producer_stream));
    // SAFETY: pooled device allocation on a producer stream in the runtime's
    // primary context with all writes ordered before that stream.
    let (foreign, allocation) = unsafe {
        runtime
            .import_foreign(
                ptr,
                bytes,
                16,
                ReadyOn::from_raw_stream(producer_stream),
                owner,
            )
            .expect("pooled stream import")
    };
    let after = runtime.stats();
    assert_eq!(after.live_allocations, before.live_allocations);
    assert_eq!(after.retirement.allocations, before.retirement.allocations);
    assert_eq!(after.foreign_live, before.foreign_live + 1);
    assert_eq!(after.foreign_live_bytes, before.foreign_live_bytes + bytes);
    assert_eq!(allocation.base(), ptr);
    assert!(allocation.range_bytes() >= bytes);
    let function = bind_scale2(&mut runtime);
    let out = launch_scale2(&mut runtime, &function, &foreign);
    drop(foreign);
    assert_eq!(releases.load(Ordering::SeqCst), 0);
    let mut pending = runtime.download(&out).unwrap();
    assert_eq!(pending.wait().unwrap(), vec![10u8; bytes]);
    runtime.synchronize().unwrap();
    runtime.observe().unwrap();
    assert_eq!(releases.load(Ordering::SeqCst), 1);
    assert!(allocation.released());
    assert!(errors.lock().unwrap().is_empty(), "{:?}", errors);

    // Event ordering on a second pooled allocation.
    let ptr2 = alloc_pooled_on(&mut runtime, producer_stream, bytes, 7);
    // SAFETY: the producer stream belongs to the primary context activated
    // by with_raw. Only the event handle escapes, until finish_producer_stream.
    let event = unsafe {
        runtime
            .with_raw(Vec::new(), |_| {
                let mut event = std::ptr::null_mut();
                assert_eq!(
                    sys::cuEventCreate(&mut event, sys::CUevent_flags::CU_EVENT_DEFAULT as u32),
                    sys::CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    sys::cuEventRecord(event, producer_stream as usize as sys::CUstream),
                    sys::CUresult::CUDA_SUCCESS
                );
                event as usize as u64
            })
            .unwrap()
    };
    let (owner2, releases2, errors2) = TrackingOwner::new(ptr2, FreeKind::Async(producer_stream));
    // SAFETY: `ptr2` is live pooled memory in the primary context and `event`
    // was recorded after the producer write on `producer_stream`.
    let (foreign2, allocation2) = unsafe {
        runtime
            .import_foreign(ptr2, bytes, 16, ReadyOn::from_raw_event(event), owner2)
            .expect("pooled event import")
    };
    let out2 = launch_scale2(&mut runtime, &function, &foreign2);
    drop(foreign2);
    let mut pending = runtime.download(&out2).unwrap();
    assert_eq!(pending.wait().unwrap(), vec![14u8; bytes]);
    runtime.synchronize().unwrap();
    runtime.observe().unwrap();
    assert_eq!(releases2.load(Ordering::SeqCst), 1);
    assert!(allocation2.released());
    assert!(errors2.lock().unwrap().is_empty(), "{:?}", errors2);
    finish_producer_stream(&mut runtime, producer_stream, Some(event));
    assert_eq!(runtime.stats().foreign_live, 0);
}

#[test]
fn invalid_span_and_context_are_rejected_without_consuming_owner() {
    let mut runtime = open();
    let ptr = alloc_ordinary(&mut runtime, 128, 1);
    let (owner, releases, _errors) = TrackingOwner::new(ptr, FreeKind::Sync);
    // SAFETY: `ptr` is valid, but the requested span extends beyond the
    // driver-reported allocation range; pointer queries are safe.
    let rejected = unsafe { runtime.import_foreign(ptr, 144, 16, ReadyOn::synchronized(), owner) }
        .expect_err("span outside allocation must be rejected");
    assert!(matches!(
        rejected.error,
        t4a_cuda_runtime::ForeignImportError::OutOfRange { .. }
    ));
    assert_eq!(releases.load(Ordering::SeqCst), 0);
    assert_eq!(rejected.owner.ptr, ptr);
    assert_eq!(runtime.stats().foreign_live, 0);
    drop(rejected);
    // Free the ordinary allocation manually since the rejected owner never
    // received a release call.
    unsafe {
        runtime
            .with_raw(Vec::new(), |_| {
                assert_eq!(
                    sys::cuMemFree_v2(ptr as sys::CUdeviceptr),
                    sys::CUresult::CUDA_SUCCESS
                );
            })
            .unwrap();
    }

    // A pointer allocated in a separate non-primary context must be rejected.
    let (custom_ctx, custom_ptr) = unsafe {
        let mut ctx = std::ptr::null_mut();
        assert_eq!(
            sys::cuCtxCreate_v2(&mut ctx, 0, 0),
            sys::CUresult::CUDA_SUCCESS
        );
        let mut custom_ptr = 0u64;
        assert_eq!(
            sys::cuMemAlloc_v2(&mut custom_ptr, 64),
            sys::CUresult::CUDA_SUCCESS
        );
        (ctx, custom_ptr)
    };
    let (owner, releases, _errors) = TrackingOwner::new(custom_ptr, FreeKind::Sync);
    // SAFETY: `custom_ptr` is live device memory, but in a different context.
    let outcome =
        unsafe { runtime.import_foreign(custom_ptr, 64, 16, ReadyOn::synchronized(), owner) };
    match outcome {
        Err(rejected) => {
            assert!(matches!(
                rejected.error,
                t4a_cuda_runtime::ForeignImportError::ContextMismatch
            ));
            assert_eq!(releases.load(Ordering::SeqCst), 0);
            assert_eq!(rejected.owner.ptr, custom_ptr);
            drop(rejected);
        }
        Ok(_) => panic!("a pointer from a non-primary context must be rejected"),
    }
    unsafe {
        assert_eq!(
            sys::cuMemFree_v2(custom_ptr as sys::CUdeviceptr),
            sys::CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            sys::cuCtxDestroy_v2(custom_ctx),
            sys::CUresult::CUDA_SUCCESS
        );
    }
    assert_eq!(runtime.stats().foreign_live, 0);
}
