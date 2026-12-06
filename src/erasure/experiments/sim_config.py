"""Schema for `params` in a simulation config (strict: unknown keys are errors)."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

from erasure.policies.baselines import Immediate, LazyDeadline, Periodic, PiggybackOnly, SizeThreshold
from erasure.stream.engine import EngineParams
from erasure.traces.generators import TraceConfig

POLICIES = {"P0": Immediate, "P1": Periodic, "P2": SizeThreshold, "P3": LazyDeadline, "P4": PiggybackOnly}


@dataclass(frozen=True)
class SimSpec:
    trace: TraceConfig
    rho: float
    rho_refresh: float
    c_a: float
    c_s: float
    h: float
    policies: tuple[tuple[str, tuple[tuple[str, Any], ...]], ...]  # (id, kwargs)

    @property
    def run_until(self) -> float:
        return self.trace.horizon + self.trace.max_delta + 2 * self.rho + self.rho_refresh

    def engine_params(self) -> EngineParams:
        return EngineParams(rho=self.rho, rho_refresh=self.rho_refresh, c_a=self.c_a, c_s=self.c_s, run_until=self.run_until)

    def trace_config(self) -> TraceConfig:
        """Arrivals and refreshes continue to run_until (cool-down) so requests near the horizon are not
        starved; metrics score only requests with t_event <= horizon."""
        return replace(self.trace, refresh_until=self.run_until, arrivals_until=self.run_until)

    def build_policies(self) -> list:
        return [POLICIES[pid](**dict(kw)) for pid, kw in self.policies]


def _strict(raw: dict, allowed: set[str], where: str) -> None:
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be a mapping")
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"unknown keys in {where}: {sorted(unknown)}")


def parse_sim_spec(params: dict) -> SimSpec:
    _strict(params, {"S", "cost", "rho", "rho_refresh", "trace", "policies"}, "params")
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
    pols = []
    for p in params["policies"]:
        p = dict(p)
        pid = p.pop("id", None)
        if pid not in POLICIES:
            raise ValueError(f"unknown policy id {pid!r}; choose from {sorted(POLICIES)}")
        POLICIES[pid](**p)  # validate kwargs now
        pols.append((pid, tuple(sorted(p.items()))))
    spec = SimSpec(
        trace=trace, rho=float(params["rho"]), rho_refresh=float(params.get("rho_refresh", 0.0)),
        c_a=float(cost["c_a"]), c_s=float(cost["c_s"]), h=float(cost["h"]), policies=tuple(pols),
    )
    spec.engine_params()  # validate
    return spec
