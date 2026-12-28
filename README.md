# t4a-gpu-backend

Independent GPU runtimes for tensor4all.

This repository is being developed separately from tenferro so that execution, memory ownership, transfers and kernel interfaces can be validated before a consumer changes its backend.

## Status

The first milestone is **[t4a-cuda-runtime](https://github.com/tensor4all/t4a-gpu-backend/issues/1)**: a standalone
Rust CUDA execution foundation built on cudarc and CUDA APIs. Its design issue is the source of truth for scope,
ownership contracts and acceptance criteria; the [detailed design](docs/design/cuda-runtime.md) records the
mechanisms as implemented.

`crates/t4a-cuda-runtime/` currently implements the standalone runtime: one real stream and explicit memory pool
per runtime, stream-ordered device allocation, bounded pinned staging, explicit ordered transfers, cross-runtime
copies, completion/witness observation, NVRTC artifacts, per-runtime modules, checked kernel launches (scalar,
device-pointer and by-value parameter blocks) and a raw consumer seam that can launch through the same launcher
and register external resources.

Validation status:

- `cargo fmt`, `cargo clippy -D warnings`, `cargo test` (CPU-only), doctests and `cargo doc` pass.
- The `gpu-tests` suite passes on one physical A100 80GB (driver 580.126.09, CUDA 12.6 toolkit, NVRTC from it).
- Two RTX 3060 GPUs passed runtime isolation, staged copies in both directions (about 2 GiB each)
  and source-context event checks. The [two-GPU work log](docs/worklogs/2026-12-28-cuda-two-gpu.md)
  includes commands for the opt-in large transfer and the regular two-device event test. Cross-device fault propagation
  and a numerical kernel chain remain open under [#4](https://github.com/tensor4all/t4a-gpu-backend/issues/4).
- `examples/warm_chain.rs` reports warm-chain counters (launches, completion events, pending records) and a
  direct-cudarc submission comparison measured over the same window. Completion events are amortised (one per
  seal, not per launch); the numbers are shared-host indicative, not a paired benchmark.

`crates/t4a-metal-runtime/` implements the Metal side: one device and one command queue per runtime, shared-mode
buffers with no transfer surface, MSL compiled at run time with bounded per-runtime artifact and pipeline caches,
checked launches with by-value parameters, submission through one shared event per command buffer, and a raw
consumer seam. Validation status for it:

- `cargo fmt`, `cargo clippy -D warnings`, `cargo test` (no device needed), doctests and `cargo doc` pass on macOS.
- The `metal-tests` suite (23 hardware tests) passes on an Apple M5 Max (macOS 26.7.2, Metal 4); `otool -L` on that test binary shows
  no Metal, MetalPerformanceShaders or Accelerate entry, which is how "no build-time link" is checked.
- Off Apple the crates compile with the loader returning a typed `Unavailable`; no macOS CI job exists yet, so the
  evidence is local.

tenferro's CUDA backend runs on this runtime since tenferro 0.8 ([tenferro-rs#2208](https://github.com/tensor4all/tenferro-rs/issues/2208)).
CUDA Graph, NCCL and P2P work is not part of this milestone.

## Running CUDA tests locally

Choose the feature according to the number of visible devices. The default suite needs no GPU.
Both hardware suites need CUDA and NVRTC. A selected suite fails if it has too few devices.

```sh
# One GPU
cargo test -p t4a-cuda-runtime --features gpu-tests

# Two GPUs, including the one-GPU suite and cross-device event checks
cargo test -p t4a-cuda-runtime --features multi-gpu-tests

# Large transfer only, with over 4 GiB free per GPU and over 2 GiB free on the host
cargo test --release -p t4a-cuda-runtime --features multi-gpu-tests --test gpu_multi opposing_staged_copies_2gib -- --ignored
```

`--all-features` also selects the two-GPU suite.

## Boundaries

The CUDA runtime provides:

- one explicitly owned real CUDA stream and allocation domain per runtime;
- independent memory pools and caches, including when two runtimes open the same GPU;
- owned device/pinned memory and explicit ordered transfers;
- asynchronous lifetime, completion and retirement management;
- CUDA module loading, compilation and kernel launch interfaces.

The foundational runtime does not depend on tenferro Tensor, graph, CPU-provider or AD crates, or on CubeCL/CubeK. Tensor semantics, graph placement and differentiation stay in consumers. Reusable native CUDA kernels live in the separate [t4a-cuda-kernels repository](https://github.com/tensor4all/t4a-cuda-kernels), with its [migration design](https://github.com/tensor4all/t4a-cuda-kernels/blob/main/docs/design/cubecl-kernel-port.md). That kernel crate does not depend on t4a-cuda-runtime; consumers can combine either project with their own CUDA infrastructure. Vendor adapters can be developed separately without moving Tensor semantics into the runtime.

The Apple GPU runtime lives here too: [`crates/t4a-metal-sys`](crates/t4a-metal-sys/README.md) and
[`crates/t4a-metal-runtime`](crates/t4a-metal-runtime/README.md) are the runtime layer of
[tenferro-rs#2402](https://github.com/tensor4all/tenferro-rs/issues/2402), with the mechanisms and the measured
capability dump in the [detailed design](docs/design/metal-runtime.md).

The AMD GPU runtime has started: [`crates/t4a-hip-sys`](crates/t4a-hip-sys/README.md) and
[`crates/t4a-hip-runtime`](crates/t4a-hip-runtime/README.md) are stage 1 of
[tenferro-rs#2489](https://github.com/tensor4all/tenferro-rs/issues/2489): one stream and one explicit memory pool per
runtime, run-time loaded HIP/rocBLAS/rocSOLVER, and a rocBLAS GEMM seam validated on gfx1151, with the record in
[`docs/design/hip-runtime.md`](docs/design/hip-runtime.md). Kernel compilation (hiprtc) and the tenferro engine are
later stages. Intel GPU implementations are a future direction. Each runtime can use its native execution model.
Shared numerical specifications and tests should grow from concrete implementations; a universal runtime
abstraction or kernel language is not a prerequisite.

## Layout and releases

The workspace members are `crates/t4a-cuda-runtime/` (published on crates.io as [`t4a-cuda-runtime`](https://crates.io/crates/t4a-cuda-runtime)) and, for the Apple GPU runtime, [crates/t4a-metal-sys](crates/t4a-metal-sys/README.md) and [crates/t4a-metal-runtime](crates/t4a-metal-runtime/README.md), and, for the AMD GPU runtime, [crates/t4a-hip-sys](crates/t4a-hip-sys/README.md) and [crates/t4a-hip-runtime](crates/t4a-hip-runtime/README.md); none of these four is published. [crates/t4a-caching-core](crates/t4a-caching-core/README.md) holds the caching-allocator block policy shared by the CUDA and HIP runtimes (published on crates.io as [`t4a-caching-core`](https://crates.io/crates/t4a-caching-core)). Placeholder crates for future platforms are unnecessary.

## Validation and adoption

Standalone correctness tests will cover two independent runtimes on one physical GPU, real multi-GPU copies, allocation reuse, raw kernels, errors and teardown. Performance measurements distinguish submission, synchronization and transfer costs.

The [tenferro adoption tracker](https://github.com/tensor4all/tenferro-rs/issues/2208) records the evaluation and the adoption decision.

Development follows the applicable [tensor4all agent rules](https://github.com/tensor4all/tensor4all-agent-rules/blob/main/rules/index.md). Implementation should add the focused design, API documentation and tests described in the milestone issue.
