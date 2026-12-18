//! HIP VMM caching-allocator workload: records device/runtime, peak memory and repeat
//! timings for both VMM and synchronous-fallback backing.
//!
//! ```text
//! cargo run --release -p t4a-hip-runtime --example hip_vmm_bench
//! ```

use std::time::Instant;

use t4a_hip_runtime::{AllocatorBacking, AllocatorMode, CachingAllocator, Runtime};

const MIB: usize = 1024 * 1024;
const REPEATS: usize = 5;

/// One workload pass: allocate 64 x 4 MiB, free half, allocate 32 x 2 MiB, free the rest,
/// allocate 32 x 4 MiB again (reuses cached/split memory), then drop everything and trim.
fn pass(rt: &mut Runtime, alloc: &CachingAllocator) -> (u64, u64) {
    let mut peak_used = 0u64;
    let mut peak_reserved = 0u64;
    let mut watch = |alloc: &CachingAllocator| {
        let s = alloc.stats();
        peak_used = peak_used.max(s.allocated_bytes);
        peak_reserved = peak_reserved.max(s.reserved_bytes);
    };
    let mut a: Vec<Option<t4a_hip_runtime::Buffer>> = Vec::new();
    for _ in 0..64 {
        a.push(Some(rt.alloc_zeroed(4 * MIB).expect("4 MiB allocation")));
        watch(alloc);
    }
    for slot in a.iter_mut().step_by(2) {
        *slot = None;
    }
    rt.synchronize().expect("drain");
    let mut b = Vec::new();
    for _ in 0..32 {
        b.push(rt.alloc_zeroed(2 * MIB).expect("2 MiB allocation"));
        watch(alloc);
    }
    for slot in &mut a {
        *slot = None;
    }
    rt.synchronize().expect("drain");
    for _ in 0..32 {
        b.push(rt.alloc_zeroed(4 * MIB).expect("4 MiB allocation"));
        watch(alloc);
    }
    drop(a);
    drop(b);
    rt.synchronize().expect("drain");
    alloc.empty_cache().expect("trim");
    (peak_used, peak_reserved)
}

fn main() {
    let device = t4a_hip_runtime::device_info(0).expect("HIP device 0");
    println!(
        "gpu={:?} gfx={} warp={} integrated={} total_global_mem={}",
        device.name,
        device.gcn_arch_name,
        device.warp_size,
        device.integrated,
        device.total_global_mem
    );
    println!(
        "runtime_version={} driver_version={} library={}",
        device.runtime_version,
        device.driver_version,
        device.library.display()
    );
    for mode in [AllocatorMode::Vmm, AllocatorMode::Fallback] {
        let alloc = CachingAllocator::open(0, mode).expect("allocator");
        let backing = match alloc.backing() {
            AllocatorBacking::Vmm => "vmm",
            AllocatorBacking::Fallback => "fallback",
        };
        let mut rt = Runtime::open_with_allocator(0, alloc.clone()).expect("runtime");
        // One warm-up pass.
        let _ = pass(&mut rt, &alloc);
        let mut times = Vec::new();
        let mut peak_used = 0;
        let mut peak_reserved = 0;
        for _ in 0..REPEATS {
            let start = Instant::now();
            let (u, r) = pass(&mut rt, &alloc);
            rt.synchronize().expect("final sync");
            times.push(start.elapsed().as_secs_f64() * 1000.0);
            peak_used = peak_used.max(u);
            peak_reserved = peak_reserved.max(r);
        }
        let stats = alloc.stats();
        let min = times.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = times.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        println!(
            "workload=mixed_512mib_reuse backing={backing} repeats={REPEATS} \
             peak_used_bytes={peak_used} peak_reserved_bytes={peak_reserved} \
             min_ms={min:.3} mean_ms={mean:.3} max_ms={max:.3} \
             segments_end={} mapped_at_end={} num_alloc={} num_free={} num_retries={} num_ooms={} \
             timings_ms={times:?}",
            stats.segments,
            stats.reserved_bytes,
            stats.num_device_alloc,
            stats.num_device_free,
            stats.num_alloc_retries,
            stats.num_ooms,
        );
    }
}
