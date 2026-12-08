"""5.7.11 report: McNemar, Holm and the pre-registered verdict rule. 0 tokens."""
import importlib.util
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
for p in (BENCH, BENCH.parent, BENCH.parent.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
_spec = importlib.util.spec_from_file_location("halluc_report", BENCH / "halluc_report.py")
hr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hr)


def test_mcnemar_and_holm_match_hand_values():
    assert hr.mcnemar_exact(0, 0) == 1.0 and hr.mcnemar_exact(2, 0) == 0.5
    assert abs(hr.mcnemar_exact(7, 2) - 0.1797) < 1e-3
    assert hr.holm([0.01, 0.04]) == [0.02, 0.04]


def test_paired_counts_and_verdict_rule():
    off = {f"s{i}": 1.0 if i < 12 else 0.0 for i in range(100)}
    on = {f"s{i}": 1.0 if i < 3 else 0.0 for i in range(100)}
    row = hr.paired(off, on)
    assert row["off"][:2] == [12, 100] and row["on"][:2] == [3, 100] and row["only_off"] == 9 and row["only_on"] == 0
    assert row["delta"] == -0.09 and row["ci"][1] < 0
    assert hr.verdict(row, 0.004) == "graph lowers it"
    assert hr.verdict(row, 0.2).startswith("not detected")       # significance is required as well as a CI below 0
    assert hr.verdict({"n": 1}, 0.0) == "no data"
