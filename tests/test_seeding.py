import numpy as np
import pytest

from erasure.utils.seeding import child_rng, child_rngs, derive_seeds, make_rng, split_seeds


def test_same_seed_same_draws():
    assert np.array_equal(make_rng(7).random(5), make_rng(7).random(5))


def test_different_seeds_differ():
    assert not np.array_equal(make_rng(7).random(5), make_rng(8).random(5))


def test_named_streams_are_distinct_and_reproducible():
    a = child_rng(1, "requests").random(5)
    b = child_rng(1, "refreshes").random(5)
    assert not np.array_equal(a, b)
    assert np.array_equal(a, child_rng(1, "requests").random(5))


def test_adding_a_stream_does_not_shift_existing_ones():
    before = child_rngs(3, ["requests"])["requests"].random(4)
    after = child_rngs(3, ["targets", "requests", "refreshes"])["requests"].random(4)
    assert np.array_equal(before, after)


def test_duplicate_stream_names_rejected():
    with pytest.raises(ValueError):
        child_rngs(1, ["a", "a"])


@pytest.mark.parametrize("bad", [-1, 1.5, "3", True])
def test_bad_seed_rejected(bad):
    with pytest.raises((TypeError, ValueError)):
        make_rng(bad)


def test_split_seeds_deterministic_and_disjoint():
    t1, e1 = split_seeds(42, 5, 30)
    t2, e2 = split_seeds(42, 5, 30)
    assert (t1, e1) == (t2, e2)
    assert len(t1) == 5 and len(e1) == 30
    assert not set(t1) & set(e1)
    assert len(set(e1)) == 30


def test_derive_seeds_prefix_stable():
    # growing the seed count keeps earlier seeds, so 10-seed pilots are a subset of 30-seed runs
    assert derive_seeds(42, 30, "eval")[:10] == derive_seeds(42, 10, "eval")
