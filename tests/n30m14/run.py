"""Run the three n30m14 arms serially on the owner's exclusive CUDA device."""

import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import re
import runpy
import statistics
import subprocess
import sys
from tempfile import TemporaryFile

from judge import ARMS, judge


def trace_torch(benchmark, data):
    # Sample after each scheme step, including any batching/concatenation.
    sys.path.insert(0, str(benchmark.parents[1]))
    artensor = import_module("artensor")
    import torch

    execute = artensor.tensor_contraction_sparse
    reserved = []

    def traced(tensors, scheme, **kwargs):
        def sample_steps():
            for step in scheme:
                yield step
                reserved.append(torch.cuda.memory_reserved())

        return execute(tensors, sample_steps(), **kwargs)

    artensor.tensor_contraction_sparse = traced
    sys.argv = [str(benchmark), str(data), "--device", "cuda", "--repeats", "1",
                "--backends", "torch"]
    runpy.run_path(str(benchmark), run_name="__main__")
    print(json.dumps({"torch_reserved_bytes": reserved}))


def records(text):
    return [json.loads(line) for line in text.splitlines() if line.startswith("{")]


def trace_ours(stderr):
    rows = [(int(step), int(value)) for step, value in
            re.findall(r"^step (\d+) reserved_bytes (\d+) ", stderr, re.M)]
    summaries = [r for r in records(stderr) if r.get("schema") == "tenferro.cuda-pool-trace.v1"]
    if len(summaries) != 1:
        raise ValueError("expected exactly one CUDA pool trace")
    summary = summaries[0]
    values = [value for _, value in rows]
    if (not values or [step for step, _ in rows] != list(range(summary["samples"]))
            or summary["recorded"] != len(values) or max(values) != summary["peak_reserved_bytes"]
            or values[-1] != summary["last_reserved_bytes"]):
        raise ValueError("CUDA pool trace is incomplete or inconsistent")
    return values


def bench(command, env, repeats, gpu=None):
    with TemporaryFile(mode="w+t") as samples:
        monitor = None if gpu is None else subprocess.Popen([
            "stdbuf", "-oL", "nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits",
            "-lms", "50",
        ], stdout=samples)
        try:
            result = subprocess.run(command, env=env, text=True, capture_output=True)
        finally:
            if monitor:
                monitor.terminate()
                monitor.wait()
        if result.returncode:
            raise ValueError(f"benchmark exited {result.returncode}:\n{result.stdout}{result.stderr}")
        if "expandable_segments not supported" in result.stderr.lower():
            raise ValueError("this PyTorch build/device does not support expandable segments")
        if not re.search(r"scheme \d+ steps, 1000 bitstrings;", result.stdout):
            raise ValueError("expected the 1000-bitstring n30m14 input")
        rows = records(result.stdout)
        runs = [r for r in rows if "run" in r]
        if [r["run"] for r in runs] != list(range(1, repeats + 1)) or any("error" in r for r in runs):
            raise ValueError(f"missing or failed benchmark runs: {runs}")
        samples.seek(0)
        peak = max(map(int, samples.read().splitlines())) if monitor else None
        return rows, runs, result.stderr, peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artensor", type=Path, help="artensor checkout at d18f3253e6e8")
    parser.add_argument("data", type=Path, help="n30m14 directory with network.json and tensors.bin")
    parser.add_argument("--gpu", required=True, help="exclusive GPU (nvidia-smi UUID)")
    args = parser.parse_args()
    benchmark = args.artensor.resolve() / "tenferro_backend/bench_backends.py"
    data = args.data.resolve()
    series, peaks, steady, fidelity = {}, {}, {}, {}
    for arm in ARMS:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, TENFERRO_CUDA_ALLOCATOR="vmm")
        env.pop("PYTORCH_ALLOC_CONF", None)  # avoid a conflicting alias
        env.pop("TENFERRO_CUDA_POOL_TRACE", None)
        flag = "True" if arm == "torch_expandable" else "False"
        env["PYTORCH_CUDA_ALLOC_CONF"] = f"expandable_segments:{flag}"
        backend = "tenferro" if arm == "ours" else "torch"
        command = [sys.executable, str(benchmark), str(data), "--device", "cuda",
                   "--dtype", "complex64", "--backends", backend]
        _, runs, _, peaks[arm] = bench(command + ["--repeats", "3"], env, 3, args.gpu)
        steady[arm] = statistics.mean(r["seconds"] for r in runs[1:])
        fidelity[arm] = min(r["fidelity"] for r in runs)
        if arm == "ours":
            env["TENFERRO_CUDA_POOL_TRACE"] = "1"
            _, _, stderr, _ = bench(command + ["--repeats", "1"], env, 1)
            series[arm] = trace_ours(stderr)
        else:
            rows, _, _, _ = bench([sys.executable, __file__, "_trace_torch", str(benchmark),
                                   str(data)], env, 1)
            series[arm], = [r["torch_reserved_bytes"] for r in rows if "torch_reserved_bytes" in r]
            if not series[arm]:
                raise ValueError("empty torch reserved trace")

    # These are ordinal contraction indices local to each arm, not a claim
    # that the backends make the same requests at a particular index.
    fields = [f"{arm}_reserved_bytes" for arm in ARMS]
    for step in range(max(map(len, series.values()))):
        print(json.dumps({"step": step, **{
            field: series[arm][step] if step < len(series[arm]) else None
            for arm, field in zip(ARMS, fields)
        }}))
    summary = judge(series, peaks, steady, fidelity)
    print(json.dumps(summary))
    return int(summary["verdict"] != "pass")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "_trace_torch":
        trace_torch(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        sys.exit(main())
