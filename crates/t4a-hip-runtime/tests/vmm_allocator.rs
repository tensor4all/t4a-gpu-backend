//! Hardware tests of the HIP caching allocator: VMM, fallback, reuse, split/coalesce,
//! cross-stream retirement and contents across reuse.
//!
//! Without a HIP device each test prints the typed reason and returns, unless
//! `T4A_REQUIRE_HIP=1` makes that a failure. A forced-VMM test on a device without VMM
//! is skipped the same way: only when the same device opens with the fallback backing (so
//! the device works and only VMM is missing), and never under `T4A_REQUIRE_HIP=1`. Every
//! other error fails the test.

mod support;

use std::ffi::c_void;
use t4a_hip_runtime::sys::HipStream;
use t4a_hip_runtime::{AllocatorBacking, AllocatorMode, CachingAllocator, Error, Runtime};

fn require_runtime(mode: AllocatorMode) -> Option<Runtime> {
    match Runtime::open_with_mode(0, mode) {
        Ok(rt) => Some(rt),
        Err(error @ (Error::Unavailable { .. } | Error::InvalidDevice { .. })) => {
            assert!(
                !support::hip_required(),
                "T4A_REQUIRE_HIP=1 but no HIP device is usable: {error}"
            );
            eprintln!("skipped: {error}");
            None
        }
        Err(error @ Error::Unsupported { .. }) if mode == AllocatorMode::Vmm => {
            // Unsupported from a forced-VMM open is a skip only if the device itself is
            // usable: a fallback open must succeed, otherwise the error is real.
            if let Err(other) = Runtime::open_with_mode(0, AllocatorMode::Fallback) {
                panic!("forced VMM refused ({error}) and the fallback open failed too: {other}");
            }
            assert!(
                !support::hip_required(),
                "T4A_REQUIRE_HIP=1 but HIP device 0 has no usable VMM: {error}"
            );
            eprintln!("skipped: {error}");
            None
        }
        Err(other) => panic!("opening HIP device 0 with {mode:?} failed: {other}"),
    }
}

fn buffer_ptr(rt: &mut Runtime, buffer: &t4a_hip_runtime::Buffer) -> u64 {
    // SAFETY: the closure only reads the registered device pointer, no work is queued.
    unsafe {
        rt.with_raw(&[buffer], |raw| {
            raw.device_ptr(buffer).expect("registered") as usize as u64
        })
    }
    .expect("raw scope")
}

#[test]
fn vmm_reuses_block_and_zeroes_contents() {
    let Some(seed) = require_runtime(AllocatorMode::Vmm) else {
        return;
    };
    drop(seed);
    let alloc = CachingAllocator::open(0, AllocatorMode::Vmm).expect("allocator");
    assert_eq!(alloc.backing(), AllocatorBacking::Vmm);
    let mut rt = Runtime::open_with_allocator(0, alloc.clone()).expect("runtime");
    let stream = rt.stream_id();
    let a = rt.alloc_zeroed(4096).expect("a");
    let pa = buffer_ptr(&mut rt, &a);
    let hip = t4a_hip_runtime::sys::HipTable::load().expect("hip");
    let stream_raw = stream as usize as HipStream;
    // SAFETY: `pa` is registered for 4096 bytes and the fill is on the runtime stream.
    unsafe {
        rt.with_raw(&[&a], |_| {
            (hip.memset_async)(pa as usize as *mut c_void, 0xAB, 4096, stream_raw)
        })
    }
    .expect("raw");
    rt.synchronize().expect("sync");
    let before = alloc.stats().reserved_bytes;
    drop(a);
    let b = rt.alloc_zeroed(4096).expect("b");
    let pb = buffer_ptr(&mut rt, &b);
    assert_eq!(pa, pb, "same-stream freed block must be reused");
    assert_eq!(
        alloc.stats().reserved_bytes,
        before,
        "reuse must not map more"
    );
    let bytes = rt.download(&b).expect("download");
    assert!(
        bytes.iter().all(|&x| x == 0),
        "alloc_zeroed must clear reused bytes"
    );
    drop(b);
}

#[test]
fn vmm_splits_and_coalesces_inside_a_mapping() {
    let Some(rt) = require_runtime(AllocatorMode::Vmm) else {
        return;
    };
    let alloc = CachingAllocator::open(0, AllocatorMode::Vmm).expect("allocator");
    let stream = rt.stream_id();
    // Reserve a 1 MiB block so later small requests split one mapped handle.
    let base = alloc.malloc(1024 * 1024, stream).expect("base");
    alloc.free_ptr(base).expect("free base");
    let x = alloc.malloc(64 * 1024, stream).expect("x");
    let y = alloc.malloc(64 * 1024, stream).expect("y");
    let z = alloc.malloc(64 * 1024, stream).expect("z");
    assert_eq!(x, base);
    assert_eq!(y, x + 64 * 1024);
    assert_eq!(z, y + 64 * 1024);
    let reserved = alloc.stats().reserved_bytes;
    alloc.free_ptr(x).expect("free x");
    alloc.free_ptr(z).expect("free z");
    assert_eq!(alloc.stats().allocated_bytes, 64 * 1024);
    alloc.free_ptr(y).expect("free y");
    assert_eq!(alloc.stats().allocated_bytes, 0);
    // The three blocks coalesced back into the original 1 MiB block.
    let again = alloc.malloc(1024 * 1024, stream).expect("again");
    assert_eq!(again, base);
    assert_eq!(alloc.stats().reserved_bytes, reserved);
    alloc.free_ptr(again).expect("free again");
    alloc.empty_cache().expect("trim");
    assert_eq!(alloc.stats().reserved_bytes, 0);
    drop(rt);
}

#[test]
fn cross_stream_record_and_retire_keeps_contents_valid() {
    let Some(seed) = require_runtime(AllocatorMode::Vmm) else {
        return;
    };
    drop(seed);
    let alloc = CachingAllocator::open(0, AllocatorMode::Vmm).expect("allocator");
    let mut rt1 = Runtime::open_with_allocator(0, alloc.clone()).expect("rt1");
    let mut rt2 = Runtime::open_with_allocator(0, alloc.clone()).expect("rt2");
    assert_ne!(rt1.stream_id(), rt2.stream_id());
    let a = rt1.upload(&[7u8; 4096]).expect("upload");
    let pa = buffer_ptr(&mut rt1, &a);
    // Real foreign-stream work on stream 2 before retiring the block.
    let hip = t4a_hip_runtime::sys::HipTable::load().expect("hip");
    let stream2 = rt2.stream_id() as usize as HipStream;
    alloc.record_stream(pa, rt2.stream_id()).expect("record");
    // SAFETY: stream 2 uses the buffer only until synchronize below, and the
    // record_stream above keeps the block retired past that work.
    unsafe {
        assert_eq!(
            (hip.memset_async)(pa as usize as *mut c_void, 0x5A, 4096, stream2),
            0
        );
    }
    drop(a);
    rt2.synchronize().expect("sync rt2");
    let b = rt1.upload(&[9u8; 4096]).expect("upload b");
    let pb = buffer_ptr(&mut rt1, &b);
    assert_eq!(
        pa, pb,
        "block returns to its owner stream after foreign event"
    );
    assert_eq!(rt1.download(&b).expect("download"), vec![9u8; 4096]);
    drop(b);
    drop(rt1);
    drop(rt2);
}

#[test]
fn fallback_allocates_reuses_and_clears() {
    let Some(seed) = require_runtime(AllocatorMode::Fallback) else {
        return;
    };
    drop(seed);
    let alloc = CachingAllocator::open(0, AllocatorMode::Fallback).expect("allocator");
    assert_eq!(alloc.backing(), AllocatorBacking::Fallback);
    let mut rt = Runtime::open_with_allocator(0, alloc.clone()).expect("runtime");
    let a = rt.upload(&[3u8; 8192]).expect("upload");
    let pa = buffer_ptr(&mut rt, &a);
    let held = alloc.stats().reserved_bytes;
    assert!(held >= 8192);
    drop(a);
    let b = rt.alloc_zeroed(8192).expect("allocate");
    let pb = buffer_ptr(&mut rt, &b);
    assert_eq!(pa, pb, "fallback reuses idle backing");
    assert_eq!(alloc.stats().reserved_bytes, held);
    assert!(rt.download(&b).expect("download").iter().all(|&x| x == 0));
    drop(b);
    alloc.empty_cache().expect("release idle");
    assert_eq!(alloc.stats().reserved_bytes, 0);
}

#[test]
fn vmm_impossible_request_reports_oom() {
    let Some(rt) = require_runtime(AllocatorMode::Vmm) else {
        return;
    };
    let alloc = CachingAllocator::open(0, AllocatorMode::Vmm).expect("allocator");
    let too_large = (rt.device().total_global_mem as usize).saturating_mul(2);
    match alloc.malloc(too_large, rt.stream_id()) {
        Err(Error::OutOfMemory { bytes }) => assert_eq!(bytes, too_large),
        other => panic!("expected OutOfMemory, got {other:?}"),
    }
}

#[test]
fn unmapping_a_live_neighbour_hole_remaps_it_without_disturbing_others() {
    let Some(seed) = require_runtime(AllocatorMode::Vmm) else {
        return;
    };
    drop(seed);
    let alloc = CachingAllocator::open(0, AllocatorMode::Vmm).expect("allocator");
    let mut rt = Runtime::open_with_allocator(0, alloc.clone()).expect("runtime");
    // Multi-megabyte sizes are whole multiples of any common driver granularity
    // (4 KiB..2 MiB), so each buffer gets its own mapping on any supported device.
    let a = rt.upload(&vec![1u8; 2 * 1024 * 1024]).expect("a");
    let b = rt.upload(&vec![2u8; 4 * 1024 * 1024]).expect("b");
    let c = rt.upload(&vec![3u8; 2 * 1024 * 1024]).expect("c");
    let pa = buffer_ptr(&mut rt, &a);
    let pb = buffer_ptr(&mut rt, &b);
    let pc = buffer_ptr(&mut rt, &c);
    let reserved_three = alloc.stats().reserved_bytes;
    drop(b);
    rt.synchronize().expect("sync");
    alloc.empty_cache().expect("unmap the idle middle mapping");
    assert!(alloc.stats().reserved_bytes < reserved_three);
    let d = rt.alloc_zeroed(4 * 1024 * 1024).expect("remap hole");
    let pd = buffer_ptr(&mut rt, &d);
    assert_eq!(
        pd, pb,
        "lowest idle hole is remapped for the new allocation"
    );
    assert_eq!(
        rt.download(&a).expect("a bytes"),
        vec![1u8; 2 * 1024 * 1024]
    );
    assert_eq!(
        rt.download(&c).expect("c bytes"),
        vec![3u8; 2 * 1024 * 1024]
    );
    assert!(rt.download(&d).expect("d bytes").iter().all(|&x| x == 0));
    let _ = (pa, pc);
}
