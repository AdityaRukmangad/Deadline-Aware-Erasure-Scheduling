"""Schema for `params` in a simulation config (strict: unknown keys are errors)."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

from erasure.policies.baselines import Immediate, LazyDeadline, Periodic, PiggybackOnly, SizeThreshold
from erasure.policies.mla import MLAOnlTree
from erasure.policies.proposed import FixedKGuard, GreedyD, ProposedA, ProposedB
from erasure.stream.engine import EngineParams
from erasure.stream.estimators import EstimatorConfig, Estimators
from erasure.traces.generators import TraceConfig

POLICIES = {"P0": Immediate, "P1": Periodic, "P2": SizeThreshold, "P3": LazyDeadline, "P4": PiggybackOnly,
            "P5": ProposedA, "P6": ProposedB, "P7": GreedyD, "P9": MLAOnlTree, "FK": FixedKGuard}
COST_AWARE = {"P5", "P6", "P7", "P9"}  # receive h, c_a, c_s from params.cost
ORACLES = {"P8"}  # best fixed k (FixedKGuard) chosen in hindsight per trace; kwargs: k_max or k_values


@dataclass(frozen=True)
class OracleSpec:
    pid: str
    k_values: tuple[int, ...]


@dataclass(frozen=True)
class SimSpec:
    trace: TraceConfig
    rho: float
    rho_refresh: float
    c_a: float
    c_s: float
    h: float
    policies: tuple[tuple[str, tuple[tuple[str, Any], ...], tuple[tuple[str, tuple], ...]], ...]  # (id, kwargs, tune grid)
    estimator: EstimatorConfig = EstimatorConfig()
    m7: dict | None = None  # {"relax": bool, "time_limit": seconds}; None = M7 not computed

    def m7_trace_config(self) -> TraceConfig:
        """M7 compares full schedules, so no cool-down traffic: arrivals stop at the horizon."""
        return replace(self.trace, refresh_until=self.run_until, arrivals_until=None)

    @property
    def run_until(self) -> float:
        return self.trace.horizon + self.trace.max_delta + 2 * self.rho + self.rho_refresh

    def engine_params(self) -> EngineParams:
        return EngineParams(rho=self.rho, rho_refresh=self.rho_refresh, c_a=self.c_a, c_s=self.c_s, run_until=self.run_until)

    def trace_config(self) -> TraceConfig:
        """Arrivals and refreshes continue to run_until (cool-down) so requests near the horizon are not
        starved; metrics score only requests with t_event <= horizon."""
        return replace(self.trace, refresh_until=self.run_until, arrivals_until=self.run_until)

    def _make(self, pid: str, kw: dict):
        if pid in ORACLES:
            if "k_values" in kw:
                ks = tuple(sorted({int(k) for k in kw["k_values"]}))
                if not ks or ks[0] < 1:
                    raise ValueError("P8 k_values must be positive integers")
                return OracleSpec(pid, ks)
            return OracleSpec(pid, tuple(range(1, int(kw.get("k_max", 50)) + 1)))
        if pid in COST_AWARE:
            kw = {"h": self.h, "c_a": self.c_a, "c_s": self.c_s, **kw}
        return POLICIES[pid](**kw)

    def make_policy(self, pid: str, kw: dict):
        return self._make(pid, dict(kw))

    def build_policies(self) -> list:
        """Policy objects with untuned kwargs, plus OracleSpec placeholders (handled by the runner)."""
        return [self._make(pid, dict(kw)) for pid, kw, _ in self.policies]

    def tune_combos(self, index: int) -> list[dict]:
        """All kwargs combinations for policy `index` (just the base kwargs if it has no tune grid)."""
        import itertools

        pid, kw, grid = self.policies[index]
        if not grid:
            return [dict(kw)]
        names = [g[0] for g in grid]
        return [dict(kw) | dict(zip(names, vals)) for vals in itertools.product(*[g[1] for g in grid])]

    def make_estimators(self) -> Estimators:
        """Fresh estimators for one run (they hold the observation window)."""
        return Estimators(self.estimator, nominal_lam=self.trace.lam)


def _strict(raw: dict, allowed: set[str], where: str) -> None:
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be a mapping")
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"unknown keys in {where}: {sorted(unknown)}")


def parse_sim_spec(params: dict) -> SimSpec:
    _strict(params, {"S", "cost", "rho", "rho_refresh", "trace", "policies", "estimator", "m7"}, "params")
    m7 = params.get("m7")
    if m7 is not None:
        _strict(m7, {"relax", "time_limit"}, "params.m7")
    for key in ("S", "cost", "rho", "trace", "policies"):
        if key not in params:
            raise ValueError(f"params.{key} is required")
    cost = params["cost"]
    _strict(cost, {"c_a", "c_s", "h"}, "params.cost")
    tr = dict(params["trace"])
    _strict(tr, {f.name for f in fields(TraceConfig)} - {"S", "refresh_until", "arrivals_until"}, "params.trace")
    if "deadline_tiers" in tr:
        tr["deadline_tiers"] = tuple(tuple(map(float, x)) for x in tr["deadline_tiers"])
    trace = TraceConfig(S=int(params["S"]), **tr)
    est = dict(params.get("estimator", {}))
    _strict(est, {f.name for f in fields(EstimatorConfig)}, "params.estimator")
    pols = []
    for p in params["policies"]:
        p = dict(p)
        pid = p.pop("id", None)
        if pid not in POLICIES and pid not in ORACLES:
            raise ValueError(f"unknown policy id {pid!r}; choose from {sorted(POLICIES) + sorted(ORACLES)}")
        tune = p.pop("tune", None) or {}
        if pid in ORACLES:
            _strict(p, {"k_max", "k_values"}, f"policy {pid}")
            if tune:
                raise ValueError("oracles cannot be tuned")
        if not isinstance(tune, dict) or any(not isinstance(v, list) or not v for v in tune.values()):
            raise ValueError(f"policy {pid}: tune must map parameter names to non-empty lists")
        grid = tuple((k, tuple(v)) for k, v in sorted(tune.items()))
        pols.append((pid, tuple(sorted(p.items())), grid))
    spec = SimSpec(
        trace=trace, rho=float(params["rho"]), rho_refresh=float(params.get("rho_refresh", 0.0)),
        c_a=float(cost["c_a"]), c_s=float(cost["c_s"]), h=float(cost["h"]), policies=tuple(pols),
        estimator=EstimatorConfig(**est), m7=None if m7 is None else dict(m7),
    )
    spec.engine_params()  # validate
    for i, (pid, _, _) in enumerate(spec.policies):  # validate every kwargs combination now
        for kw in spec.tune_combos(i):
            spec.make_policy(pid, kw)
    return spec
