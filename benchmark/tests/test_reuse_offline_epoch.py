import importlib.util
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
for p in (BENCH, BENCH.parent, BENCH.parent.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
# a plain `from benchmark.reuse_offline import` resolves `benchmark` to this test tree's sibling module when the whole tree runs
_spec = importlib.util.spec_from_file_location("reuse_offline", BENCH / "reuse_offline.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
epoch_analytic, zipf_epoch = _mod.epoch_analytic, _mod.zipf_epoch


def test_shared_no_bumps_reproduces_zipf_grid():
    # one learner, same total rate == the single stream behind reports/manual/reuse-offline.json
    assert abs(zipf_epoch(10_000, 1.0, 100, 0, "shared", learners=1) - 0.299) <= 0.01
    assert abs(zipf_epoch(10_000, 1.0, 1000, 0, "shared", learners=1) - 0.526) <= 0.01


def test_huge_bump_rate_kills_hits():
    assert zipf_epoch(10_000, 1.0, 100, 1000, "per_user", learners=1, n_requests=3000) < 0.02


def test_single_learner_per_user_equals_shared():
    for beta in (0, 2):
        a = zipf_epoch(1000, 1.0, 100, beta, "per_user", learners=1, n_requests=5000)
        assert a == zipf_epoch(1000, 1.0, 100, beta, "shared", learners=1, n_requests=5000)


def test_bumps_monotonically_lower_h_and_match_analytic():
    hs = [zipf_epoch(1000, 1.0, 30, b, "per_user", learners=20) for b in (0, 2, 10)]
    assert hs[0] > hs[1] > hs[2]
    assert abs(hs[1] - epoch_analytic(1000, 1.0, 30, 2, "per_user", 20)) <= 0.02
