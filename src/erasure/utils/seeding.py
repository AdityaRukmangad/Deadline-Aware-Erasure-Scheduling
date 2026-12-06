"""Deterministic RNG construction. No global state: every consumer receives its own Generator.

Rules (CLAUDE.md): use numpy.random.Generator only; never call np.random.* module functions.
Named child streams are keyed by a stable hash of the name, so adding a new component
does not change the random numbers seen by existing components.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np


def _check_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    return int(seed)


def _name_key(name: str) -> int:
    """Stable 64-bit integer for a stream name (independent of Python's hash randomisation)."""
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "big")


def make_rng(seed: int) -> np.random.Generator:
    """Generator for a single seed."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(_check_seed(seed))))


def child_rng(seed: int, name: str) -> np.random.Generator:
    """Independent named stream derived from `seed` (e.g. 'requests', 'refreshes', 'targets')."""
    ss = np.random.SeedSequence(entropy=_check_seed(seed), spawn_key=(_name_key(name),))
    return np.random.Generator(np.random.PCG64(ss))


def child_rngs(seed: int, names: Sequence[str]) -> dict[str, np.random.Generator]:
    """Named streams for several components at once."""
    if len(set(names)) != len(names):
        raise ValueError("stream names must be unique")
    return {n: child_rng(seed, n) for n in names}


def derive_seeds(base_seed: int, n: int, purpose: str) -> list[int]:
    """n reproducible integer seeds for a purpose ('tune' or 'eval')."""
    if n < 0:
        raise ValueError("n must be non-negative")
    ss = np.random.SeedSequence(entropy=_check_seed(base_seed), spawn_key=(_name_key(purpose),))
    return [int(x) for x in ss.generate_state(n, dtype=np.uint64)] if n else []


def split_seeds(base_seed: int, n_tune: int, n_eval: int) -> tuple[list[int], list[int]]:
    """Disjoint tuning and evaluation seed sets (spec section 8: never tune on evaluation seeds)."""
    tune = derive_seeds(base_seed, n_tune, "tune")
    evals = derive_seeds(base_seed, n_eval, "eval")
    if set(tune) & set(evals):  # astronomically unlikely with 64-bit seeds; fail loudly if it happens
        raise RuntimeError("tuning and evaluation seeds overlap; choose another base_seed")
    return tune, evals
