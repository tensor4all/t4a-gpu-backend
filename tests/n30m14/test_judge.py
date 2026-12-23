import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from judge import ARMS, judge, reserved_failures
from run import records, trace_ours

# Stand-in for artensor's bench_backends.py: valid runs and a one-sample pool
# trace, broken as FAKE_FAULT asks. It waits for the fake memory monitor.
FAKE_BENCHMARK = """
import json, os, sys, time
while not os.path.exists(os.environ["FAKE_MONITOR_READY"]):
    time.sleep(0.01)
print("scheme 1 steps, 1000 bitstrings;")
for run in range(1, int(sys.argv[sys.argv.index("--repeats") + 1]) + 1):
    print(json.dumps({"run": run, "seconds": 0.5, "fidelity": 1.0}))
if os.environ["FAKE_FAULT"] == "measurement_error":
    sys.exit("fake measurement error")
if "TENFERRO_CUDA_POOL_TRACE" in os.environ:
    print("step 0 reserved_bytes 10 used_bytes 5", file=sys.stderr)
    print(json.dumps({"schema": "tenferro.cuda-pool-trace.v1", "samples": 2,
                      "recorded": 2, "peak_reserved_bytes": 10,
                      "last_reserved_bytes": 10}), file=sys.stderr)
"""


class AcceptanceTest(unittest.TestCase):
    def test_job_11416_is_not_a_pass(self):
        # Owner's Slurm job 11416: rounded decimal GB at the listed steps;
        # the final reserved byte count is exact. This is not a full trace.
        recorded_gb = {67: 1.89, 112: 9.69, 113: 18.27, 114: 26.87, 128: 34.37}
        final_bytes = 34_376_515_584
        values = [round(gb * 10**9) for gb in recorded_gb.values()] + [final_bytes]
        self.assertEqual(reserved_failures(values, 27_000_000_000),
                         ["reserved_max", "reserved_monotonic_growth"])

    def test_full_sequence_catches_an_earlier_peak_even_if_the_last_step_is_flat(self):
        self.assertEqual(reserved_failures([10, 106, 90, 90], 100), ["reserved_max"])

    def test_monotonic_creep_fails_below_the_max_limit(self):
        self.assertEqual(reserved_failures([90, 100, 103, 103], 100),
                         ["reserved_monotonic_growth"])
        self.assertEqual(reserved_failures([90, 99, 100, 100], 100), [])

    def test_monotonic_growth_tolerance_is_half_a_percent(self):
        self.assertEqual(reserved_failures([900, 1005], 1000), [])
        self.assertEqual(reserved_failures([900, 1006], 1000),
                         ["reserved_monotonic_growth"])

    def test_flat_series_above_the_tolerance_fails(self):
        self.assertEqual(reserved_failures([1005, 1005], 1000), [])
        values = [1006, 1006]
        self.assertEqual(reserved_failures(values, 1000),
                         ["reserved_monotonic_growth"])
        # The earlier rule also required two increases (three distinct values),
        # so it could not catch a constant series.
        self.assertLess(len(set(values)), 3)

    def test_job_15193_fails(self):
        # Result JSON of Slurm job 15193 (tenferro-rs 50438e5d), as recorded on
        # PR #27. Its per-step rows are not recorded here, so each series is
        # only the final value (equal to the maximum in every arm).
        final = {"ours": 34_376_515_584, "torch_native": 27_829_207_040,
                 "torch_expandable": 27_812_429_824}
        result = judge(
            {arm: [final[arm]] for arm in ARMS},
            dict(ours=33_315, torch_native=27_065, torch_expandable=27_047),
            dict(ours=0.7985, torch_native=0.8714999999999999, torch_expandable=1.4425),
            dict(ours=0.9999999997747333, torch_native=0.999999999777379,
                 torch_expandable=0.999999999777379))
        self.assertEqual(result["verdict"], "fail")
        self.assertEqual(result["failures"],
                         ["reserved_max", "reserved_monotonic_growth", "device_peak"])

    def test_job_15198_warm_up_passes(self):
        # Recorded output of Slurm job 15198 (tenferro-rs c5e08e62), verbatim.
        # Its last line is the verdict of the earlier rule.
        path = Path(__file__).with_name("job-15198.jsonl")
        *steps, summary = records(path.read_text())
        series = {arm: [row[f"{arm}_reserved_bytes"] for row in steps
                        if row[f"{arm}_reserved_bytes"] is not None] for arm in ARMS}
        expandable = max(series["torch_expandable"])
        for arm in ARMS:
            self.assertEqual(reserved_failures(series[arm], expandable), [], arm)
        result = judge(series, summary["peak_mib"], summary["steady_s"],
                       summary["min_fidelity"])
        self.assertEqual(result["failures"], [])

    def test_workspace_min_is_only_a_failing_reference(self):
        # Job 11412: memory and fidelity are fine, speed is not.
        series = {arm: [27_000_000_000] for arm in ("ours", "torch_native", "torch_expandable")}
        peaks = dict(ours=27_055, torch_native=27_065, torch_expandable=27_049)
        steady = dict(ours=1.60, torch_native=0.871, torch_expandable=1.45)
        fidelity = dict.fromkeys(series, 1.0)
        self.assertEqual(judge(series, peaks, steady, fidelity)["failures"],
                         ["steady_time", "steady_vs_torch_native"])
        steady["ours"] = 0.798
        self.assertEqual(judge(series, peaks, steady, fidelity)["verdict"], "pass")
        fidelity["ours"] = 0.0
        self.assertEqual(judge(series, peaks, steady, fidelity)["failures"], ["fidelity"])

    def test_missing_step_cannot_be_judged(self):
        trace = ('step 0 reserved_bytes 10 used_bytes 5\n'
                 'step 1 reserved_bytes 20 used_bytes 5\n'
                 '{"schema":"tenferro.cuda-pool-trace.v1","samples":2,"recorded":2,'
                 '"peak_reserved_bytes":20,"last_reserved_bytes":20}\n')
        self.assertEqual(trace_ours(trace), [10, 20])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            trace_ours(trace.replace("step 1", "step 2"))

    def test_launcher_exits_nonzero_on_incomplete_trace_or_measurement_error(self):
        cases = {"incomplete_trace": "CUDA pool trace is incomplete or inconsistent",
                 "measurement_error": "benchmark exited 1"}
        for fault, message in cases.items():
            with self.subTest(fault), TemporaryDirectory() as tmp:
                root = Path(tmp)
                benchmark = root / "artensor/tenferro_backend/bench_backends.py"
                benchmark.parent.mkdir(parents=True)
                benchmark.write_text(FAKE_BENCHMARK)
                # run.py starts nvidia-smi through stdbuf; fake that monitor.
                monitor = root / "stdbuf"
                monitor.write_text('#!/bin/sh\necho 100\n: > "$FAKE_MONITOR_READY"\n')
                monitor.chmod(0o755)
                env = dict(os.environ, PATH=f"{root}{os.pathsep}{os.environ['PATH']}",
                           FAKE_FAULT=fault, FAKE_MONITOR_READY=str(root / "ready"))
                result = subprocess.run(
                    [sys.executable, "-B", str(Path(__file__).with_name("run.py")),
                     str(root / "artensor"), str(root), "--gpu", "fake"],
                    env=env, text=True, capture_output=True, timeout=60)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertNotIn('"verdict"', result.stdout)


if __name__ == "__main__":
    unittest.main()
