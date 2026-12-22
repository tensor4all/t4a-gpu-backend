"""Acceptance policy for the owner-run n30m14 benchmark (no CUDA dependency)."""

ARMS = ("ours", "torch_native", "torch_expandable")
PEAK_MIB = 29_184
STEADY_S = 0.92
FIDELITY_MIN = 0.99999


def reserved_failures(values, expandable_peak):
    peak = max(values)
    failures = []
    if peak > PEAK_MIB * 2**20 or peak * 100 > expandable_peak * 105:
        failures.append("reserved_max")
    # Normal cache warm-up is monotonic and can end slightly above the torch
    # plateau. Reject a nondecreasing series ending more than 0.5% above it,
    # even if it is still inside the 5% allowance.
    if values[-1] * 1000 > expandable_peak * 1005 and values == sorted(values):
        failures.append("reserved_monotonic_growth")
    return failures


def judge(series, peaks, steady, fidelity):
    ratio = steady["ours"] / steady["torch_native"]
    maxima = {arm: max(series[arm]) for arm in ARMS}
    failures = reserved_failures(series["ours"], maxima["torch_expandable"])
    if peaks["ours"] > PEAK_MIB:
        failures.append("device_peak")
    if steady["ours"] > STEADY_S:
        failures.append("steady_time")
    if ratio > 1.05:
        failures.append("steady_vs_torch_native")
    if not all(value >= FIDELITY_MIN for value in fidelity.values()):
        failures.append("fidelity")
    return {
        "max_reserved_bytes": maxima,
        "final_reserved_bytes": {arm: series[arm][-1] for arm in ARMS},
        "peak_mib": peaks,
        "steady_s": steady,
        "steady_vs_torch_native": ratio,
        "min_fidelity": fidelity,
        "verdict": "fail" if failures else "pass",
        "failures": failures,
    }
