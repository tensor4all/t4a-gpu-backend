//! Two-device staged copies, runtime isolation and opposing transfers.
//!
//! This target requires two physical GPUs. Run it only on such a host; on a
//! one-GPU host it fails with an explicit message instead of passing silently.

#![cfg(feature = "multi-gpu-tests")]

use t4a_cuda_runtime::{device_count, device_name, Config, CopyRoute, Runtime, StagingRelease};

#[test]
fn staged_copy_between_two_physical_gpus() {
    let count = device_count().expect("driver must be available");
    assert!(
        count >= 2,
        "NOT RUN: this target requires two physical GPUs, host reports {count}"
    );
    let names = (
        device_name(0).unwrap_or_default(),
        device_name(1).unwrap_or_default(),
    );
    println!("devices: 0={} 1={}", names.0, names.1);

    let mut source_runtime = Runtime::open(0, Config::default()).expect("device 0");
    let mut destination = Runtime::open(1, Config::default()).expect("device 1");
    let payload: Vec<u8> = (0..50_000u32).map(|value| (value % 241) as u8).collect();

    let source = source_runtime.upload(&payload).expect("upload");
    let (copy, mut completion, route) = destination
        .copy_between(&mut source_runtime, &source)
        .expect("staged copy must be admitted");
    assert_eq!(route, CopyRoute::Staged);

    // The source allocation must be releasable right after admission; its D2H is
    // ordered on the source stream.
    drop(source);

    completion.wait().expect("staged copy must complete");
    let mut pending = destination.download(&copy).expect("download");
    assert_eq!(pending.wait().unwrap(), payload);
}

#[test]
fn three_runtimes_keep_dependencies_across_devices() {
    let count = device_count().expect("driver must be available");
    assert!(
        count >= 2,
        "NOT RUN: this target requires two physical GPUs, host reports {count}"
    );
    let mut a = Runtime::open(0, Config::default()).expect("device 0");
    let mut b = Runtime::open(1, Config::default()).expect("device 1");
    let mut c = Runtime::open(0, Config::default()).expect("device 0");
    let payload: Vec<u8> = (0..12_288u32).map(|value| (value % 233) as u8).collect();

    let first = a.upload(&payload).unwrap();
    let (second, ab, _) = b.copy_between(&mut a, &first).unwrap();
    // Admit the next hop without waiting for the first, so the chain exercises
    // ordering rather than a caller-side barrier.
    let (third, mut bc, _) = c.copy_between(&mut b, &second).unwrap();
    drop(ab);
    drop(second);
    bc.wait().unwrap();
    let mut pending = c.download(&third).unwrap();
    assert_eq!(pending.wait().unwrap(), payload);
}

// Include the high offset bits so swapping whole chunks changes the data.
fn pattern(word: usize, seed: u64) -> [u8; 8] {
    ((word as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ seed).to_le_bytes()
}

fn upload_pattern(runtime: &mut Runtime, bytes: usize, seed: u64) -> t4a_cuda_runtime::Buffer {
    let mut data = vec![0; bytes];
    for (i, part) in data.chunks_mut(8).enumerate() {
        part.copy_from_slice(&pattern(i, seed)[..part.len()]);
    }
    runtime.upload(&data).unwrap()
}

fn check_pattern(
    runtime: &mut Runtime,
    buffer: &t4a_cuda_runtime::Buffer,
    bytes: usize,
    seed: u64,
) {
    let data = runtime.download(buffer).unwrap().wait().unwrap();
    assert_eq!(data.len(), bytes);
    for (i, part) in data.chunks(8).enumerate() {
        assert_eq!(part, &pattern(i, seed)[..part.len()], "word {i}");
    }
}

#[test]
fn free_idle_staging_releases_after_two_gpu_copy() {
    let config = Config {
        max_chunk_bytes: 4096,
        pending_host_budget: 8192,
        ..Config::default()
    };
    let mut src = Runtime::open(0, config.clone()).expect("device 0");
    let mut dst = Runtime::open(1, config).expect("device 1");
    let bytes = 32781;
    let source = upload_pattern(&mut src, bytes, 42);
    let (_first, mut completion, route) = dst.copy_between(&mut src, &source).unwrap();
    assert_eq!(route, CopyRoute::Staged);
    completion.wait().unwrap();

    let before = dst.stats();
    assert!(before.idle_pinned_bytes > 0 && before.retirement.idle_chunks > 0);
    let release = dst.free_idle_staging().unwrap();
    assert!(release.freed_bytes >= before.idle_pinned_bytes);
    assert!(release.freed_chunks >= before.retirement.idle_chunks);
    assert_eq!((release.remaining_bytes, release.remaining_chunks), (0, 0));
    let after = dst.stats();
    assert_eq!(
        (after.idle_pinned_bytes, after.retirement.idle_chunks),
        (0, 0)
    );
    assert_eq!(dst.free_idle_staging().unwrap(), StagingRelease::default());

    let (second, mut completion, route) = dst.copy_between(&mut src, &source).unwrap();
    assert_eq!(route, CopyRoute::Staged);
    completion.wait().unwrap();
    check_pattern(&mut dst, &second, bytes, 42);
}

fn opposing_copies(chunk: usize, bytes: usize) {
    let config = Config {
        max_chunk_bytes: chunk,
        pending_host_budget: 4 * chunk,
        max_idle_pinned_bytes: 4 * chunk,
        ..Config::default()
    };
    let mut a = Runtime::open(0, config.clone()).unwrap();
    let mut b = Runtime::open(1, config.clone()).unwrap();
    let x = upload_pattern(&mut a, bytes, 0);
    let y = upload_pattern(&mut b, bytes, u64::MAX);
    a.synchronize().unwrap();
    b.synchronize().unwrap();
    let before = [a.stats(), b.stats()];
    let start = std::time::Instant::now();
    let (at_b, mut ab, route_ab) = b.copy_between(&mut a, &x).unwrap();
    drop(x);
    let (at_a, mut ba, route_ba) = a.copy_between(&mut b, &y).unwrap();
    drop(y);
    assert_eq!((route_ab, route_ba), (CopyRoute::Staged, CopyRoute::Staged));
    ba.wait().unwrap();
    ab.wait().unwrap();
    println!(
        "{bytes} bytes each way, both completions in {:?}",
        start.elapsed()
    );
    for (runtime, prior) in [&a, &b].into_iter().zip(before) {
        let stats = runtime.stats();
        let fresh = stats.retirement.chunk_allocs - prior.retirement.chunk_allocs;
        let reclaimed = stats.retirement.reclaimed_epochs - prior.retirement.reclaimed_epochs;
        println!(
            "GPU {}: {fresh} new chunks, {reclaimed} reclaimed epochs",
            stats.ordinal
        );
        assert!(stats.pending_bytes <= config.pending_host_budget);
        assert!(stats.idle_pinned_bytes <= config.max_idle_pinned_bytes);
        assert!(
            fresh <= 5,
            "four in-flight chunks plus one acquired before retirement"
        );
        assert!(reclaimed >= (bytes / chunk - 4) as u64);
    }
    check_pattern(&mut a, &at_a, bytes, u64::MAX);
    check_pattern(&mut b, &at_b, bytes, 0);
}

#[test]
fn opposing_staged_copies_recycle_chunks() {
    opposing_copies(64 << 10, (2 << 20) + 13);
}

#[test]
#[ignore = "heavy: requires over 4 GiB free on each GPU and over 2 GiB host memory"]
fn opposing_staged_copies_2gib() {
    opposing_copies(8 << 20, (2usize << 30) + 13);
}

fn current_context(runtime: &mut Runtime) -> usize {
    // SAFETY: only inspect the active context, without submitting work.
    unsafe {
        runtime
            .with_raw(vec![], |_| {
                cudarc::driver::result::ctx::get_current().unwrap().unwrap() as usize
            })
            .unwrap()
    }
}

#[test]
fn distinct_devices_keep_resources_independent() {
    use t4a_cuda_runtime::{Arg, CompileRequest, LaunchConfig};

    let mut a = Runtime::open(0, Config::default()).unwrap();
    let mut b = Runtime::open(1, Config::default()).unwrap();
    assert_ne!(current_context(&mut a), current_context(&mut b));
    assert_ne!(a.stream_id().unwrap(), b.stream_id().unwrap());
    assert_ne!(a.domain_id().unwrap(), b.domain_id().unwrap());
    assert_ne!(a.stats().pool_id, b.stats().pool_id);

    let request = CompileRequest::new(
        "stamp",
        r#"
        extern "C" __global__ void stamp(unsigned char* p) { p[0] = 123; }
    "#,
    );
    let prepare = |owner: &mut Runtime, other: &Runtime| {
        let before = other.stats();
        let buffer = owner.alloc_zeroed(1, 256).unwrap();
        let artifact = owner.compile(&request).unwrap();
        let function = owner.bind(&artifact, "stamp").unwrap();
        assert_eq!(owner.stats().live_allocations, 1);
        assert_eq!(owner.stats().module_entries, 1);
        assert_eq!(other.stats().live_allocations, before.live_allocations);
        assert_eq!(other.stats().module_entries, before.module_entries);
        (buffer, function)
    };
    let first = prepare(&mut a, &b);
    let (buffer, function) = prepare(&mut b, &a);
    drop(first);
    drop(a);
    // SAFETY: one thread writes the single byte in the surviving buffer.
    unsafe {
        b.launch(
            &function,
            LaunchConfig::new(1, 1),
            &[Arg::DevicePtr(&buffer)],
        )
        .unwrap();
    }
    assert_eq!(b.download(&buffer).unwrap().wait().unwrap(), [123]);
}

#[test]
fn kernels_consume_staged_results_across_devices() {
    use t4a_cuda_runtime::{Arg, CompileRequest, LaunchConfig};

    const N: u32 = 65_549;
    let mut a = Runtime::open(0, Config::default()).unwrap();
    let mut b = Runtime::open(1, Config::default()).unwrap();
    let request = CompileRequest::new(
        "chain",
        r#"
        extern "C" __global__ void produce(unsigned *p, unsigned n) {
            unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) p[i] = 3 * i + 7;
        }
        extern "C" __global__ void consume(unsigned *p, unsigned n) {
            unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) p[i] = 5 * p[i] - i;
        }
    "#,
    );
    let module = a.compile(&request).unwrap();
    let produce = a.bind(&module, "produce").unwrap();
    let module = b.compile(&request).unwrap();
    let consume = b.bind(&module, "consume").unwrap();
    let data = a.alloc_zeroed(N as usize * 4, 256).unwrap();
    let grid = LaunchConfig::new(N.div_ceil(256), 256);
    // SAFETY: each guarded thread writes one distinct aligned u32 in the N-word allocation.
    unsafe {
        a.launch(&produce, grid, &[Arg::DevicePtr(&data), Arg::U32(N)])
            .unwrap();
    }
    let (middle, ab, forward) = b.copy_between(&mut a, &data).unwrap();
    drop((data, ab, produce));
    // SAFETY: the same bounds hold for the staged copy. B's stream orders
    // each in-place read and update after the incoming copy.
    unsafe {
        b.launch(&consume, grid, &[Arg::DevicePtr(&middle), Arg::U32(N)])
            .unwrap();
    }
    let (out, ba, reverse) = a.copy_between(&mut b, &middle).unwrap();
    drop((middle, ba, consume));
    assert_eq!((forward, reverse), (CopyRoute::Staged, CopyRoute::Staged));

    let bytes = a.download(&out).unwrap().wait().unwrap();
    assert_eq!(bytes.len(), N as usize * 4);
    // Independent closed form, exact in u32 throughout this range.
    for (i, word) in bytes.chunks_exact(4).enumerate() {
        assert_eq!(
            u32::from_le_bytes(word.try_into().unwrap()),
            14 * i as u32 + 35,
            "element {i}"
        );
    }
}
