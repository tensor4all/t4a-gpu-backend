# CUDA two-device checks for #4

Local working tree based on `36539eddfd8abf5df2f86760ed86e07f87c35dbe` with the
#36–#38 test changes. Two GeForce RTX 3060 cards (12 GiB each), PCIe PHB topology,
driver 580.196.07, Rust 1.99.1. Both P2P read and write probes reported CNS
(chipset unsupported). Both directions used host staging. NVRTC came from
`nvidia-cuda-nvrtc-cu12==12.8.93` via `LD_LIBRARY_PATH`. No system `nvcc` was on PATH.

## Results

- **#36**. Context, stream, pool and domain identities differed. Allocating and
  binding on either device preserved the other device's live allocation and module
  counts. A kernel on device 1 wrote the expected byte after device 0's runtime dropped.
- **#37**. All five integration tests passed, including both opposing copy sizes.
  Each direction used a distinct position-dependent pattern and every byte matched.
  The large case transferred 2,147,483,661 bytes per direction (2 GiB plus a 13-byte
  tail). Each runtime reclaimed 257 epochs and allocated one new staging chunk
  after upload with 8 MiB chunks and a 32 MiB pending budget. The smaller case
  used 64 KiB chunks and reclaimed 33 epochs per runtime. Both submissions preceded
  the first explicit completion wait. Admission can poll for capacity, so these
  results establish progress and correctness without establishing simultaneous DMA.
  A preliminary 4 GiB plus 13 bytes per direction also matched. The retained test
  uses 2 GiB to leave room for other GPU workloads.
- **#38**. The multi-device unit test passed. Test-only probes checked the active
  context at source queries during staging pressure and identified the last source
  event. Forcing that witness to remain pending kept the transfer incomplete and
  staging live. Releasing it allowed real driver queries to complete and restored
  the destination context. Inspection of the copy and retirement paths found event
  queries only, with no blocking event synchronization. This check does not trace
  driver calls outside those paths.

The results cover successful execution and a pending witness. Cross-device failures
(#39), the numerical chain (#40) and paired measurements (#41) are covered below.

## Reproduction on a two-device host

Expose NVRTC and its builtins on the loader path. Allow more than 4 GiB free on
each GPU and more than 2 GiB of host memory for the large case. Use an external
deadline to catch stalls. The `multi-gpu-tests` feature includes `gpu-tests` and adds the
event unit test and the two-device integration target. Only the 2 GiB case needs
explicit selection within that target.

With one device visible the single-device suite passed and explicitly selecting
the two-device copy test failed with the expected device-count message. Both
normal suites passed on this host after correcting three single-device fixtures.
The driver rejected the invalid memset pointer synchronously, so a device trap
now exercises asynchronous failure in the child process. The foreign import
checks record events under the producer context and pass an oversized span
starting at a valid allocation address.

```sh
timeout 120s cargo test --locked --release -p t4a-cuda-runtime --features multi-gpu-tests --test gpu_multi -- --include-ignored --nocapture --test-threads=1
CUDA_VISIBLE_DEVICES=0 timeout 180s cargo test --locked -p t4a-cuda-runtime --features gpu-tests --no-fail-fast
CUDA_VISIBLE_DEVICES=0,1 timeout 180s cargo test --locked -p t4a-cuda-runtime --features multi-gpu-tests --no-fail-fast
```

## Follow-up for #39–#41 (2027-01-01)

Test and benchmark revision `06d444b0bd86d5d7a08b654068e6ae9e8ce344b8`.
Same two RTX 3060 cards, PHB, P2P read/write CNS and driver 580.196.07.
This run used Rust 1.99.1 and CUDA NVRTC 12.9.86 from the Python package
`nvidia-cuda-nvrtc-cu12`, with no system nvcc on PATH.

- **#39**. Each case runs in a separate child with a 60 s deadline and a
  dedicated success code. At a two-chunk budget the third admission forces
  observation. A one-shot test override of the second source event query
  returned CUDA_ERROR_LAUNCH_FAILED. No partial buffer escaped, B reported
  the cached failure again and retained the unconfirmed staging. In A → B → C,
  targeting A's event after dropping intermediate handles isolated the
  inherited error from device-local faults (A and C share GPU 0).
  A separate real trap on A left the previously confirmed witness and B
  completion successful. Bytes were verified before the trap. A preliminary
  new download on B after the trap failed with CUDA_ERROR_LAUNCH_FAILED,
  so this result does not imply continued CUDA service after sticky errors.
- **#40**. GPU 0 produced 3i + 7, GPU 1 applied 5x − i, and GPU 0 read
  back all 65,549 unsigned words. Both copies were staged. Only final
  readback waited explicitly. All words matched 14i + 35 exactly. Changing
  subtraction to addition in the second kernel failed at index 1 (51 vs 49).

### Paired protocol for #41

Both arms use the revision above and the same release binary. Compare the
default 8 MiB chunk limit against 2 MiB with both pending and idle budgets
fixed at 16 MiB. One host thread pinned to CPU 4 on a Xeon E5-2699 v3 runs
each direction separately, 4 KiB then 64 MiB. Alternate AB/BA for four
warmup and twenty measured pairs per case. Synchronize both runtimes
before each sample. Measure from entry to copy return (including allocation
and pressure) and from the same start through completion wait. Check route,
large-case chunk reuse and every output byte outside timing. Report median
submission and total time, effective GB/s (payload bytes / median total ns)
and median paired total ratio (2 / 8) with the 6th and 15th sorted ratios
as a distribution-free 95.9% median interval assuming independent pairs.
Record load, CPU pressure and GPU utilization at both boundaries. Shared
host, descriptive only, no noise exclusions or promotion threshold. Any
validation failure invalidates the run.

```sh
export LD_LIBRARY_PATH="$HOME/.local/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES=0,1
timeout 180s cargo test --locked -p t4a-cuda-runtime --features multi-gpu-tests --no-fail-fast -- --test-threads=1
timeout 180s cargo test --locked --release -p t4a-cuda-runtime --features multi-gpu-tests --test gpu_multi -- --include-ignored --nocapture --test-threads=1
cargo build --locked --release -p t4a-cuda-runtime --example paired_staged
taskset -c 4 timeout 180s target/release/examples/paired_staged > paired-staged.csv
```

The serial suite passed 164 tests with the heavy test ignored. All six
release integration tests passed including the 2 GiB + 13 B case. Default
parallel execution stalled in the library suite on this host. The new fault
children passed before the run was stopped after 60 s. A separate parallel
`--lib` check at base `f509d7a` also timed out (55 s including build).
The cause remains unresolved.

### Results

[All 80 pairs](paired-staged.csv) use nanoseconds. The table shows medians in
µs and decimal GB/s, with paired total time ratios and intervals.

| Route | Payload | 8 MiB submit / total | GB/s | 2 MiB submit / total | GB/s | Ratio [interval] |
|---|---:|---:|---:|---:|---:|---:|
| 0 → 1 | 4 KiB | 30.57 / 37.03 | 0.111 | 30.37 / 36.95 | 0.111 | 1.006 [0.922, 1.071] |
| 0 → 1 | 64 MiB | 10953.59 / 15805.35 | 4.246 | 5819.17 / 8314.64 | 8.071 | 0.530 [0.503, 0.604] |
| 1 → 0 | 4 KiB | 30.16 / 36.54 | 0.112 | 30.37 / 36.54 | 0.112 | 0.990 [0.947, 1.019] |
| 1 → 0 | 64 MiB | 11059.52 / 15990.48 | 4.197 | 5827.24 / 8252.92 | 8.132 | 0.518 [0.495, 0.548] |

One-minute host load went from 17.06 to 16.75 on 36 logical CPUs.
Linux CPU pressure (some, avg10) was 0.00% at both boundaries. GPU 0/1
utilization went from 0/0% to 12/2%. Snapshots cannot rule out transient
contention or correlation between pairs. With this budget, smaller chunks
roughly halved the large payload time in both directions. Both limits fit
4 KiB in one chunk and the data show no clear difference there. This
comparison does not establish a general default or predict P2P performance.
