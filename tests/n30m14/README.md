# n30m14 allocator acceptance (owner run)

From this repository, with the job's Python environment (CUDA PyTorch, NumPy,
and artensor `d18f3253e6e8` with its tenferro extension built against the
allocator candidate), run on an exclusive GPU:

The extension must be built against tenferro-rs
`c5e08e62a30f35f6a58e945234183e33ad2ef9a6` or a later `main`, which contain the
tenferro-rs#3085 fix. The run record must carry the tenferro-rs commit sha
(`git rev-parse HEAD` in the checkout used for the build). Job 15193 built
against `50438e5d97d6`, which predates the fix, and failed the memory gates.

artensor `d18f3253e6e8` requires tenferro `0.13`. Change the `tenferro-*`
requirements in its `tenferro_backend/Cargo.toml` to the checkout's version
(`0.15` at `c5e08e62`): Cargo otherwise ignores the `[patch.crates-io]` paths
with only a warning and builds the crates.io release. Before measuring, check
that `cargo tree --features cuda -i tenferro-gpu` shows the checkout's path.

```sh
python3 tests/n30m14/run.py "$ARTENSOR_DIR" "$N30M14_DATA_DIR" --gpu "$GPU_UUID"
```

`N30M14_DATA_DIR` is the 1000-bitstring n30m14 case (`network.json`,
`tensors.bin`); `GPU_UUID` is the physical device's nvidia-smi UUID. The
runner selects complex64 and runs each arm in its own process: tenferro VMM,
PyTorch native, PyTorch native with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
It measures the mean of runs 2 and 3 and samples device memory every 50 ms
with nvidia-smi. A separate fresh process per arm captures reservations so
trace overhead does not enter the timing gate.

JSON Lines on stdout:

- Every step: `step`, `ours_reserved_bytes`, `torch_native_reserved_bytes`,
  `torch_expandable_reserved_bytes`. The local indices count cuTENSOR calls
  for ours and scheme steps for torch. They are displayed side by side but do
  not imply equivalent operations. `null` means that arm already ended.
- Summary: `max_reserved_bytes`, `final_reserved_bytes`, `peak_mib`,
  `steady_s`, `steady_vs_torch_native`, `min_fidelity`, `verdict`, `failures`.
  The per-arm maps use `ours`, `torch_native`, and `torch_expandable`.

The entire reserved series must stay under both the fixed 29,184 MiB bound
and 1.05× the measured expandable reserved maximum. The judge also rejects
a nondecreasing series ending more than 0.5% above the expandable maximum,
even within the 5% allowance. Ordinary cache warm-up to the torch level is not
a failure.

The 0.5% margin replaces an earlier rule that rejected any nondecreasing
staircase ending above the expandable maximum. In job 15198
(`job-15198.jsonl`) that rule failed our series at +18,874,368 bytes (0.07%),
flat from step 118 of 205, and also matched the torch native series of the same
run at +16,777,216 bytes (0.06%). It therefore did not separate allocator
growth from ordinary warm-up. The pre-fix series of jobs 11416 and 15193 ended
about 23% above the torch level and still fails.

The device peak must be at most
29,184 MiB, and steady time at most 0.92 s and 1.05× torch native. All arms
must match the input reference (minimum amplitude fidelity ≥ 0.99999).
Incomplete traces or measurement errors exit nonzero, as does a failed verdict.

Job 11416's recorded VMM rows are a failing regression reference, not a full
trace. WORKSPACE_MIN (job 11412) is also a failing reference: 27,055 MiB fits,
but 1.60 s fails the time gates. The Rust mock replay is not an acceptance run.
