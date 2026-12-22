from pathlib import Path
import unittest

from judge import ARMS, judge, reserved_failures
from run import records, trace_ours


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


if __name__ == "__main__":
    unittest.main()
