# t4a-gpu-backend

Before acting, read the latest shared tensor4all agent rules, starting from:

```bash
gh api repos/tensor4all/tensor4all-agent-rules/contents/rules/index.md -H 'Accept: application/vnd.github.raw'
```

If the command fails, stop and say so. Use the sibling checkout
`../tensor4all-agent-rules/rules/index.md` only for work without network access.
Load only the rule files relevant to the task.

For the CUDA runtime, [issue #1](https://github.com/tensor4all/t4a-gpu-backend/issues/1) defines scope and acceptance. [`docs/design/cuda-runtime.md`](docs/design/cuda-runtime.md) is a draft design, not an implementation or API approval.

For the Apple GPU runtime (`crates/t4a-metal-sys`, `crates/t4a-metal-runtime`), [tenferro-rs#2402](https://github.com/tensor4all/tenferro-rs/issues/2402) is the tracking issue and [tensor4all-meta `docs/design/metal-backend.md`](https://github.com/tensor4all/tensor4all-meta/blob/main/docs/design/metal-backend.md) is the approved design; [`docs/design/metal-runtime.md`](docs/design/metal-runtime.md) records what U2 implemented.

For the AMD GPU runtime (`crates/t4a-hip-sys`, `crates/t4a-hip-runtime`), [tenferro-rs#2489](https://github.com/tensor4all/tenferro-rs/issues/2489) is the tracking issue (its staged plan defines stage 1); [`docs/design/hip-runtime.md`](docs/design/hip-runtime.md) records what stage 1 implemented and measured. Never export `HSA_OVERRIDE_GFX_VERSION` empty when running the HIP tests.
