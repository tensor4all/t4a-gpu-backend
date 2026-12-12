//! The device-allocator hook and the caching allocator on one real GPU.
//!
//! These run only with `--features gpu-tests`. A missing or unusable device fails the test
//! instead of being reported as a pass.

#![cfg(feature = "gpu-tests")]

use std::sync::Arc;

use t4a_cuda_runtime::{CachingAllocator, Config, DeviceAllocator, RawResource, Runtime};

fn open(allocator: &Arc<CachingAllocator>) -> Runtime {
    let hook: Arc<dyn DeviceAllocator> = allocator.clone();
    Runtime::open_with_allocator(0, Config::default(), hook)
        .expect("a usable CUDA device with VMM support is required")
}

fn device_ptr(runtime: &mut Runtime, buffer: &t4a_cuda_runtime::Buffer) -> u64 {
    // SAFETY: the closure only reads the registered buffer's pointer.
    unsafe {
        runtime
            .with_raw(vec![RawResource::Buffer(buffer)], |scope| {
                scope.device_ptr(buffer).unwrap()
            })
            .unwrap()
    }
}

#[test]
fn buffers_round_trip_through_the_caching_allocator() {
    let allocator = CachingAllocator::new(0).expect("allocator");
    let mut runtime = open(&allocator);
    let data: Vec<u8> = (0..3 << 20).map(|i| (i % 251) as u8).collect();
    let buffer = runtime.upload(&data).unwrap();
    let zeros = runtime.alloc_zeroed(4096, 256).unwrap();
    assert_eq!(runtime.download(&buffer).unwrap().wait().unwrap(), data);
    assert_eq!(
        runtime.download(&zeros).unwrap().wait().unwrap(),
        vec![0u8; 4096]
    );
    let stats = runtime.stats();
    assert!(stats.pool_used_bytes >= (3 << 20) + 4096);
    assert!(stats.pool_reserved_bytes >= stats.pool_used_bytes);
    assert_eq!(stats.pool_id, 0);
    runtime.trim_pool(0).unwrap();
    assert_eq!(
        runtime.stats().pool_reserved_bytes,
        stats.pool_reserved_bytes
    );
    drop(buffer);
    drop(zeros);
    assert_eq!(allocator.stats().allocated_bytes, 0);
    runtime.close().unwrap();
    drop(runtime);
    // DeviceAllocator::close ran from the domain's teardown and emptied the cache.
    assert_eq!(allocator.stats().reserved_bytes, 0);
    assert_eq!(allocator.stats().segments, 0);
}

#[test]
fn a_freed_block_is_reused_by_its_stream_without_new_pages() {
    let allocator = CachingAllocator::new(0).unwrap();
    let mut runtime = open(&allocator);
    let a = runtime.alloc_zeroed(5 << 20, 512).unwrap();
    let pa = device_ptr(&mut runtime, &a);
    let mapped = allocator.stats().num_device_alloc;
    drop(a);
    let b = runtime.alloc_zeroed(5 << 20, 512).unwrap();
    assert_eq!(device_ptr(&mut runtime, &b), pa);
    assert_eq!(allocator.stats().num_device_alloc, mapped);
    runtime.synchronize().unwrap();
}

#[test]
fn alignment_above_the_block_size_is_refused() {
    let allocator = CachingAllocator::new(0).unwrap();
    let mut runtime = open(&allocator);
    assert!(matches!(
        runtime.alloc_uninit(4096, 1024),
        Err(t4a_cuda_runtime::Error::Unsupported { .. })
    ));
}

#[test]
fn runtimes_sharing_an_allocator_get_separate_segments() {
    let allocator = CachingAllocator::new(0).unwrap();
    let mut one = open(&allocator);
    let mut two = open(&allocator);
    let a = one.alloc_zeroed(4096, 256).unwrap();
    let b = two.alloc_zeroed(4096, 256).unwrap();
    assert_eq!(allocator.stats().segments, 2);
    let pa = device_ptr(&mut one, &a);
    // A use recorded on the second runtime's stream delays reuse until its event completed.
    allocator
        .record_stream(pa, two.stream_id().unwrap())
        .unwrap();
    drop(a);
    assert!(allocator.stats().active_bytes >= 2 * 4096);
    two.synchronize().unwrap();
    let c = one.alloc_zeroed(4096, 256).unwrap();
    assert_eq!(device_ptr(&mut one, &c), pa);
    drop((b, c));
    one.close().unwrap();
    two.close().unwrap();
}
