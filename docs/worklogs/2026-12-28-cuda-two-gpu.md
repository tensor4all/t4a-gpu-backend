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
- **#38**. The separate device test passed. Test-only probes checked the active
  context at source queries during staging pressure and identified the last source
  event. Forcing that witness to remain pending kept the transfer incomplete and
  staging live. Releasing it allowed real driver queries to complete and restored
  the destination context. Inspection of the copy and retirement paths found event
  queries only, with no blocking event synchronization. This check does not trace
  driver calls outside those paths.

The results cover successful execution and a pending witness. Cross-device failures
(#39), the numerical chain (#40) and paired measurements (#41) remain separate.

## Reproduction on a two-device host

Expose NVRTC and its builtins on the loader path. Allow more than 4 GiB free on
each GPU and more than 2 GiB of host memory for the large case. Use an external
deadline to catch stalls. The unit test is opt-in so single-device unit suites
can still run.

```sh
timeout 120s cargo test --locked --release -p t4a-cuda-runtime --features gpu-tests --test gpu_multi -- --include-ignored --nocapture --test-threads=1
timeout 60s cargo test --locked -p t4a-cuda-runtime --features gpu-tests --lib foreign_witness_under_pressure -- --ignored --nocapture
```
