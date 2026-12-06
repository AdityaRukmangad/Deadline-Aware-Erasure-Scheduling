"""Online rate estimators (live outside policies; spec section 5).

Sliding-window estimate with a prior pseudo-observation for warm-up:
    rate_hat(now) = bias * (count in (now - W, now] + prior_rate * w0) / (min(now, W) + w0)
`bias` injects a multiplicative estimation error for the robustness study M12 (e.g. 0.5 or 1.5).
Updates use seen time: the controller cannot know about a request before it sees it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


class WindowRate:
    def __init__(self, window: float, prior_rate: float, prior_weight: float = 1.0, bias: float = 1.0) -> None:
        if window <= 0 or prior_rate < 0 or prior_weight <= 0 or bias <= 0:
            raise ValueError("window, prior_weight, bias must be > 0 and prior_rate >= 0")
        self.window, self.prior_rate, self.prior_weight, self.bias = window, prior_rate, prior_weight, bias
        self._times: deque[float] = deque()

    def observe(self, t: float) -> None:
        if self._times and t < self._times[-1]:
            raise ValueError("observations must arrive in non-decreasing time")
        self._times.append(t)

    def rate(self, now: float) -> float:
        lo = now - self.window
        while self._times and self._times[0] <= lo:
            self._times.popleft()
        span = min(max(now, 0.0), self.window)
        return self.bias * (len(self._times) + self.prior_rate * self.prior_weight) / (span + self.prior_weight)


@dataclass(frozen=True)
class EstimatorConfig:
    lam_window: float = 1.0  # days (D15: 1 d tracks bursts; chosen on pilot seeds, to be re-tuned on tuning seeds in Phase 4)
    mu_window: float = 60.0  # days; refreshes are rarer, so a longer window
    lam_prior: float | None = None  # None -> use the trace's nominal rate (operator's planning estimate)
    mu_prior: float = 0.0
    prior_weight: float = 1.0  # days of pseudo-observation
    lam_bias: float = 1.0  # M12: multiplicative error on lambda_hat


class Estimators:
    """λ̂ for requests and μ̂ for drift refreshes, updated by the engine."""

    def __init__(self, cfg: EstimatorConfig, nominal_lam: float) -> None:
        lam_prior = nominal_lam if cfg.lam_prior is None else cfg.lam_prior
        self.lam = WindowRate(cfg.lam_window, lam_prior, cfg.prior_weight, cfg.lam_bias)
        self.mu = WindowRate(cfg.mu_window, cfg.mu_prior, cfg.prior_weight)

    def on_request(self, t_seen: float) -> None:
        self.lam.observe(t_seen)

    def on_refresh(self, t: float) -> None:
        self.mu.observe(t)
