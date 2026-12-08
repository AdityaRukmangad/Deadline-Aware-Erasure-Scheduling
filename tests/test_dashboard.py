"""Dashboard logic (erasure.dashboard) and a headless run of every tab of the redesigned app."""

import math

import pytest

from erasure import dashboard as D


@pytest.fixture(scope="module")
def runs():
    return {n: D.run_preset(n) for n in D.PRESETS}


def test_presets_run_and_guard_holds(runs):
    for name, out in runs.items():
        by = {D.short_name(k): v for k, v in out["results"].items()}
        assert set(by) == {"P0", "P5"}, name
        assert by["P5"][1]["M3_sla_violation_rate"] == 0.0, name
        assert by["P5"][1]["M1_compute"] < by["P0"][1]["M1_compute"], name
    by = {D.short_name(k): v for k, v in runs["Urgent deadlines"]["results"].items()}
    assert by["P0"][1]["M3_sla_violation_rate"] > 0  # the scenario shows why the guard matters


def test_timeline_and_counters_consistent(runs):
    res = {D.short_name(k): v for k, v in runs["Drift refresh arrives"]["results"].items()}["P5"][0]
    tl = D.timeline(res, 0.0, 21.0)
    assert set(tl) == {"pending", "arrivals", "retrains", "refreshes", "missed"}
    assert len(tl["refreshes"]) > 0 and tl["pending"]["waiting requests"].min() >= 0
    end = D.counters(res, res.params.run_until)
    assert end["retrains"] == len(D.erasure_retrains(res))
    assert math.isclose(end["compute spent"], sum(b.cost for b in D.erasure_retrains(res)))
    assert end["erased free by refresh"] > 0 and end["deadlines missed"] == 0
    assert D.counters(res, 0.0)["requests erased"] == 0


def test_explanations_cover_every_reason(runs):
    seen = set()
    for out in runs.values():
        for k, (res, _) in out["results"].items():
            for b in D.erasure_retrains(res)[:50]:
                txt = D.explain_retrain(res, b)
                assert txt.startswith("Day ") and len(txt) > 60
                seen.add(b.reason)
    assert {"immediate", "size-threshold", "deadline-guard"} <= seen


def test_plain_summary_numbers_match_metrics(runs):
    out = runs["Burst of requests"]
    by = {D.short_name(k): v for k, v in out["results"].items()}
    save = 1 - by["P5"][1]["M1_compute"] / by["P0"][1]["M1_compute"]
    assert f"{100 * save:.0f}% less compute" in D.plain_summary(out["results"])[0]


def test_late_delivery_demo():
    out = D.late_delivery_demo()
    by = {D.short_name(k): m for k, (r, m) in out["results"].items()}
    assert (out["delays"]["delay (days)"] > 0).mean() > 0.05
    assert by["P5"]["M3_sla_violation_rate"] == 0.0


def test_cost_curve_reproduces_worked_example():
    bk = D.best_k(D.cost_curve(20, 2.0, 0.5, 5.0, 1.0, 1e6, 0.0, 0.0)).set_index("model")
    assert int(bk.loc["no deadline, no refreshes", "batch size k"]) == 7
    assert round(bk.loc["no deadline, no refreshes", "cost per day"], 3) == 4.652
    bk = D.best_k(D.cost_curve(20, 2.0, 0.5, 5.0, 1.0, 7.0, 0.14, 0.3)).set_index("model")
    assert int(bk.loc["with deadline + refreshes", "batch size k"]) == 13


def test_ledger_blocks_mark_tampering(runs):
    res = {D.short_name(k): v for k, v in runs["Calm day"]["results"].items()}["P5"][0]
    assert all(b["state"] == "ok" for b in D.ledger_blocks(res.ledger, 0, 8))
    t = D.tampered_copy(res.ledger, 3)
    states = [b["state"] for b in D.ledger_blocks(t, 0, 6)]
    assert states == ["ok", "ok", "ok", "altered", "after break", "after break"]
    assert t.verify() == (False, 3) and res.ledger.verify()[0]


def test_archive_views_and_evidence():
    assert len(D.mdp_gaps()) == 36 and len(D.adversarial_worst()) > 0
    assert len(D.pareto_points()) > 0 and len(D.robustness_curve()) == 5
    assert set(D.ratio_distribution()["policy"]) >= {D.POLICY_NAMES["P5"], D.POLICY_NAMES["P7"]}
    assert len(D.load_throughput()) > 0 and len(D.energy_rows()) > 0
    ce = D.claims_evidence()
    assert len(ce) >= 8 and ce["status"].str.startswith("not").any()  # negative results are shown, not hidden


def test_novelty_table_shape():
    nt = D.novelty_table()
    assert list(nt.columns) == ["work", "evidence", *D.NOVELTY_FEATURES]
    assert (nt.iloc[:-1]["Drift refresh = free erasure"] != "✓").all()  # no prior row has it
    assert nt.iloc[-1]["work"] == "Ours"


def test_streamlit_dashboard_all_tabs():
    pytest.importorskip("streamlit")
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    app = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app), default_timeout=300).run()
    assert not at.exception
    assert len(at.tabs) == 6 and len(at.metric) >= 15 and len(at.dataframe) >= 6
    for name in D.PRESETS:
        at.segmented_control(key="preset").set_value(name).run()
        assert not at.exception, name
        assert at.success  # the "why did it retrain" explanation
    at.button(key="led_btn").click().run()
    assert not at.exception and any("breaks at entry" in e.value for e in at.error)
    at.button(key="play").click().run()
    assert not at.exception
