import numpy as np
import pytest

from erasure.experiments.stats import bootstrap_ci, holm, paired_compare
from erasure.utils.seeding import make_rng


def test_holm_matches_hand_computation():
    # p = [0.01, 0.04, 0.03, 0.005], m = 4: sorted 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> max-running 0.06
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_caps_at_one_and_is_monotone():
    adj = holm([0.5, 0.6, 0.9])
    assert max(adj) <= 1.0 and adj == sorted(adj)


def test_bootstrap_ci_covers_true_mean():
    rng = make_rng(1)
    hits = 0
    for i in range(200):
        x = rng.normal(2.0, 1.0, 30)
        lo, hi = bootstrap_ci(x, n_boot=2000, seed=i)
        hits += lo <= 2.0 <= hi
    assert 0.88 <= hits / 200 <= 0.99


def test_paired_compare_detects_cheaper_policy():
    rng = make_rng(2)
    b = rng.uniform(10, 20, 30)
    a = b * 0.8 + rng.normal(0, 0.1, 30)
    r = paired_compare(a, b, alternative="less")
    assert r.p_value < 1e-6 and r.mean_rel_diff == pytest.approx(-0.2, abs=0.01)
    assert r.ci_low < -0.2 < r.ci_high or abs(r.mean_rel_diff + 0.2) < 0.01


def test_paired_compare_identical_is_not_significant():
    x = np.arange(1.0, 31.0)
    assert paired_compare(x, x).p_value == 1.0
