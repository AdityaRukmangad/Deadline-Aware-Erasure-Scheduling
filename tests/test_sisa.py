"""M9 erasure correctness on the SISA ensemble (spec: rebuilt shards identical to retrain-from-scratch, fixed seed)."""

import numpy as np
import pytest

from erasure.models.sisa import ShardedEnsemble, make_learner, shard_of
from erasure.utils.seeding import make_rng


def _data(n=600, d=6, seed=0):
    rng = make_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.5, size=n) > 0).astype(np.int8)
    return X, y


def _params(model):
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    if hasattr(est, "coef_"):
        return np.concatenate([est.coef_.ravel(), est.intercept_.ravel()])
    return None


def test_shard_assignment_deterministic_and_roughly_uniform():
    ids = np.arange(10_000)
    a, b = shard_of(ids, 10, 7), shard_of(ids, 10, 7)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, shard_of(ids, 10, 8))
    assert np.allclose(np.bincount(a, minlength=10) / 10_000, 0.1, atol=0.015)


@pytest.mark.parametrize("learner", ["lr", "hgb", "rf"])
def test_m9_rebuilt_shard_equals_fresh_retrain(learner):
    X, y = _data()
    ids = np.arange(len(y))
    ens = ShardedEnsemble(S=4, learner=make_learner(learner), seed=3)
    ens.fit_all(ids, X, y)
    deleted = [5, 17, 300]
    touched = ens.erase(deleted, X, y)
    assert touched  # at least one shard rebuilt
    remaining = np.setdiff1d(ids, deleted)
    fresh = ShardedEnsemble(S=4, learner=make_learner(learner), seed=3)
    fresh.fit_all(remaining, X, y)
    for s in range(4):
        assert np.array_equal(ens.members[s], fresh.members[s])
        p1, p2 = _params(ens.models[s]), _params(fresh.models[s])
        if p1 is not None:
            assert np.array_equal(p1, p2)
    assert np.array_equal(ens.predict_proba(X), fresh.predict_proba(X))  # bit-identical predictions
    assert not any(ens.contains(r) for r in deleted)


def test_erase_rebuilds_only_affected_shards():
    X, y = _data()
    ids = np.arange(len(y))
    ens = ShardedEnsemble(S=5, learner=make_learner("lr"), seed=1)
    ens.fit_all(ids, X, y)
    n_before = len(ens.fits)
    target = 42
    expected = int(shard_of(np.array([target]), 5, 1)[0])
    assert ens.erase([target], X, y) == [expected]
    assert len(ens.fits) == n_before + 1


def test_cost_meter_records_sample_passes_and_cpu():
    X, y = _data()
    ens = ShardedEnsemble(S=3, learner=make_learner("rf"), seed=0)
    ens.fit_all(np.arange(len(y)), X, y)
    assert all(f.sample_passes == f.n_rows * 50 for f in ens.fits)  # RF: 50 trees
    assert all(f.cpu_seconds >= 0 for f in ens.fits)
