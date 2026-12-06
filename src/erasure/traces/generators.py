"""Synthetic request and refresh traces (spec section 7). Time in days.

Each random component draws from its own named stream (utils.seeding), so e.g. switching the
target distribution does not change arrival times for the same seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from erasure.stream.events import Request, Trace
from erasure.utils.seeding import child_rngs

STREAMS = ("arrivals", "targets", "tiers", "lateness", "refreshes")


@dataclass(frozen=True)
class TraceConfig:
    S: int
    horizon: float  # scoring window [0, horizon]
    lam: float  # long-run mean request rate (requests/day); MMPP is normalised to the same mean
    arrival: str = "poisson"  # "poisson" | "mmpp"
    burst_factor: float = 5.0  # MMPP: burst-state rate / calm-state rate (spec: 5x, 20x)
    mean_calm: float = 10.0  # MMPP: mean calm-period length (days)
    mean_burst: float = 1.0  # MMPP: mean burst-period length (days)
    targets: str = "uniform"  # "uniform" | "zipf"
    zipf_s: float = 1.1
    deadline_tiers: tuple[tuple[float, float], ...] = ((7.0, 1.0),)  # (Δ days, probability)
    late_prob: float = 0.0  # probability a request is delivered late
    late_mean: float = 0.0  # mean extra delivery delay for late requests (days, exponential)
    refresh_rate: float = 0.0  # μ: Poisson drift-refresh rate per day (0 = none)
    refresh_until: float | None = None  # refreshes generated on [0, refresh_until]; default horizon
    arrivals_until: float | None = None  # requests generated on [0, arrivals_until]; default horizon (cool-down)

    def __post_init__(self) -> None:
        if self.S < 1 or self.horizon <= 0 or self.lam <= 0:
            raise ValueError("need S >= 1, horizon > 0, lam > 0")
        if self.arrivals_until is not None and self.arrivals_until < self.horizon:
            raise ValueError("arrivals_until must be >= horizon")
        if self.arrival not in ("poisson", "mmpp"):
            raise ValueError(f"unknown arrival {self.arrival!r}")
        if self.targets not in ("uniform", "zipf"):
            raise ValueError(f"unknown targets {self.targets!r}")
        if self.arrival == "mmpp" and (self.burst_factor < 1 or self.mean_calm <= 0 or self.mean_burst <= 0):
            raise ValueError("MMPP needs burst_factor >= 1 and positive mean period lengths")
        probs = [p for _, p in self.deadline_tiers]
        if not self.deadline_tiers or any(d <= 0 for d, _ in self.deadline_tiers) or abs(sum(probs) - 1) > 1e-9:
            raise ValueError("deadline_tiers need positive Δ and probabilities summing to 1")
        if not 0 <= self.late_prob <= 1 or self.late_mean < 0 or self.refresh_rate < 0:
            raise ValueError("invalid lateness or refresh parameters")
        if self.late_prob > 0 and self.late_mean <= 0:
            raise ValueError("late_mean must be > 0 when late_prob > 0")

    @property
    def max_delta(self) -> float:
        return max(d for d, _ in self.deadline_tiers)


def poisson_times(rng: np.random.Generator, rate: float, t0: float, t1: float) -> np.ndarray:
    n = rng.poisson(rate * (t1 - t0))
    return np.sort(rng.uniform(t0, t1, n))


def mmpp_times(rng: np.random.Generator, cfg: TraceConfig, until: float) -> np.ndarray:
    """Two-state MMPP with stationary mean rate cfg.lam."""
    pi_burst = cfg.mean_burst / (cfg.mean_burst + cfg.mean_calm)
    calm_rate = cfg.lam / ((1 - pi_burst) + cfg.burst_factor * pi_burst)
    rates = (calm_rate, cfg.burst_factor * calm_rate)
    means = (cfg.mean_calm, cfg.mean_burst)
    state = int(rng.random() < pi_burst)  # start in stationary distribution
    t, chunks = 0.0, []
    while t < until:
        end = min(until, t + rng.exponential(means[state]))
        chunks.append(poisson_times(rng, rates[state], t, end))
        t, state = end, 1 - state
    return np.concatenate(chunks) if chunks else np.empty(0)


def target_probs(cfg: TraceConfig) -> np.ndarray:
    if cfg.targets == "uniform":
        return np.full(cfg.S, 1.0 / cfg.S)
    w = 1.0 / np.arange(1, cfg.S + 1) ** cfg.zipf_s
    return w / w.sum()


def generate_trace(cfg: TraceConfig, seed: int) -> Trace:
    rng = child_rngs(seed, STREAMS)
    a_until = cfg.horizon if cfg.arrivals_until is None else cfg.arrivals_until
    times = poisson_times(rng["arrivals"], cfg.lam, 0.0, a_until) if cfg.arrival == "poisson" else mmpp_times(rng["arrivals"], cfg, a_until)
    n = len(times)
    shards = rng["targets"].choice(cfg.S, size=n, p=target_probs(cfg))
    deltas_opts = np.array([d for d, _ in cfg.deadline_tiers])
    deltas = deltas_opts[rng["tiers"].choice(len(deltas_opts), size=n, p=[p for _, p in cfg.deadline_tiers])]
    late = rng["lateness"].random(n) < cfg.late_prob
    extra = np.where(late, rng["lateness"].exponential(cfg.late_mean or 1.0, n), 0.0)
    reqs = tuple(
        Request(req_id=i, t_event=float(times[i]), t_seen=float(times[i] + extra[i]), shard=int(shards[i]), delta=float(deltas[i]))
        for i in range(n)
    )
    until = cfg.horizon if cfg.refresh_until is None else cfg.refresh_until
    refreshes = tuple(float(x) for x in poisson_times(rng["refreshes"], cfg.refresh_rate, 0.0, until)) if cfg.refresh_rate > 0 else ()
    return Trace(requests=reqs, refresh_starts=refreshes, horizon=cfg.horizon, S=cfg.S, meta={"seed": seed})
