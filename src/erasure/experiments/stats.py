"""Statistics for paired policy comparisons (spec section 8): bootstrap CIs, Wilcoxon signed-rank, Holm.

All comparisons are paired by seed (every policy runs on the same trace per seed).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from erasure.utils.seeding import make_rng


@dataclass(frozen=True)
class PairedResult:
    n: int
    mean_rel_diff: float  # mean over seeds of a/b - 1 (negative = a cheaper than b)
    ci_low: float
    ci_high: float
    p_value: float  # Wilcoxon signed-rank on a - b, alternative as requested
    p_holm: float = float("nan")


def bootstrap_ci(x: np.ndarray, n_boot: int = 10_000, level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = make_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def paired_compare(a: np.ndarray, b: np.ndarray, alternative: str = "two-sided", seed: int = 0) -> PairedResult:
    """Compare policy a with b on paired seeds. alternative='less' tests a < b (a cheaper)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired samples must have equal length")
    rel = a / b - 1
    lo, hi = bootstrap_ci(rel, seed=seed)
    diff = a - b
    if np.all(diff == 0):
        p = 1.0
    else:
        p = float(stats.wilcoxon(a, b, alternative=alternative, zero_method="wilcox").pvalue)
    return PairedResult(len(a), float(rel.mean()), lo, hi, p)


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1), in the input order."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()
