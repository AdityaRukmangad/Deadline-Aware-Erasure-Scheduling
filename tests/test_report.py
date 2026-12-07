"""E1-E4 compliance report."""

import pytest

from erasure.ledger.report import build_report, energy_block, to_markdown
from erasure.metrics.core import compute_metrics
from erasure.policies.baselines import Immediate, LazyDeadline
from erasure.stream.engine import EngineParams, simulate
from erasure.traces.generators import TraceConfig, generate_trace


def _run(pol):
    tr = generate_trace(TraceConfig(S=5, horizon=30, lam=3.0, refresh_rate=0.2, refresh_until=40, arrivals_until=40), 2)
    res = simulate(tr, pol, EngineParams(0.05, 0.2, 5, 1, 40.0))
    return res, compute_metrics(res, 0.5)


def test_report_fields_and_markdown():
    res, m = _run(LazyDeadline())
    rep = build_report(res, m, 0.5, energy_block(12.0, 80, 48.0))
    assert rep["E1_sla_compliance"] == 1.0 and rep["E2_audit"]["chain_verified"] is True
    assert set(rep["E3_reason_codes"]) <= {"deadline-guard", "drift-piggyback"}
    assert rep["E4_energy"]["saving_vs_P0"] == pytest.approx(0.75)
    md = to_markdown(rep)
    assert "VERIFIED" in md and "Limits" in md and "75.0% less" in md


def test_report_flags_broken_chain():
    import dataclasses
    res, m = _run(Immediate())
    res.ledger._entries[3] = dataclasses.replace(res.ledger._entries[3], detail="x")
    rep = build_report(res, m, 0.5)
    assert rep["E2_audit"]["chain_verified"] is False and "BROKEN at entry 3" in to_markdown(rep)


def test_energy_needs_supplied_factors_for_kwh():
    assert "kwh" not in energy_block(10.0, 5)
    e = energy_block(3600.0, 10, None, watts_per_core=10.0, grid_g_co2_per_kwh=100.0)
    assert e["kwh"] == pytest.approx(0.01) and e["g_co2e"] == pytest.approx(1.0)


def test_erased_count_uses_scoring_window():
    res, m = _run(LazyDeadline())
    rep = build_report(res, m, 0.5)
    assert rep["erased_requests"] <= rep["requests"]


def test_reason_codes_match_retrain_count():
    res, m = _run(LazyDeadline())
    rep = build_report(res, m, 0.5)
    erasure_codes = sum(v for k, v in rep["E3_reason_codes"].items() if k != "drift-piggyback")
    assert erasure_codes == rep["erasure_retrains"]
