//! Local two-device comparison for #41. See docs/worklogs/2026-12-28-cuda-two-gpu.md.
use std::time::Instant;
use t4a_cuda_runtime::{Buffer, Config, CopyRoute, Runtime};

struct Case {
    src: Runtime,
    dst: Runtime,
    input: Buffer,
    chunk: usize,
}

impl Case {
    fn new(from: usize, chunk: usize, data: &[u8]) -> Self {
        let config = Config {
            max_chunk_bytes: chunk,
            pending_host_budget: 16 << 20,
            max_idle_pinned_bytes: 16 << 20,
            ..Config::default()
        };
        let mut src = Runtime::open(from, config.clone()).unwrap();
        let dst = Runtime::open(1 - from, config).unwrap();
        let input = src.upload(data).unwrap();
        Self {
            src,
            dst,
            input,
            chunk,
        }
    }

    fn sample(&mut self, data: &[u8]) -> (u128, u128) {
        self.src.synchronize().unwrap();
        self.dst.synchronize().unwrap();
        let before = self.dst.stats().retirement;

        let start = Instant::now();
        let (out, mut done, route) = self.dst.copy_between(&mut self.src, &self.input).unwrap();
        let submitted = start.elapsed();
        done.wait().unwrap();
        let elapsed = start.elapsed();

        assert_eq!(route, CopyRoute::Staged);
        let fresh = self.dst.stats().retirement.chunk_allocs - before.chunk_allocs;
        if data.len() > 16 << 20 {
            assert!(
                fresh < (data.len() / self.chunk) as u64,
                "expected staging reuse"
            );
        }
        let actual = self.dst.download(&out).unwrap().wait().unwrap();
        assert!(actual == data, "staged payload mismatch");
        (submitted.as_nanos(), elapsed.as_nanos())
    }
}

fn main() {
    println!("from,bytes,pair,first_mib,submit8_ns,total8_ns,submit2_ns,total2_ns");
    for from in 0..=1 {
        for bytes in [4096, 64 << 20] {
            let data: Vec<_> = (0..bytes as u64)
                .map(|i| (i.wrapping_mul(0x9e3779b97f4a7c15) >> 56) as u8)
                .collect();
            let mut base = Case::new(from, 8 << 20, &data);
            let mut small = Case::new(from, 2 << 20, &data);
            for pair in 0..24 {
                let (first, a, b) = if pair % 2 == 0 {
                    (8, base.sample(&data), small.sample(&data))
                } else {
                    let b = small.sample(&data);
                    (2, base.sample(&data), b)
                };
                if pair >= 4 {
                    println!(
                        "{from},{bytes},{},{first},{},{},{},{}",
                        pair - 3,
                        a.0,
                        a.1,
                        b.0,
                        b.1
                    );
                }
            }
        }
    }
}
