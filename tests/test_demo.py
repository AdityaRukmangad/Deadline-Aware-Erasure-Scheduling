import pytest

from erasure.demo import make_spec, pending_timeline, report_markdown, run_demo, tamper


def test_demo_runs_and_reports():
    spec = make_spec(20, 7.0, "mmpp5", 0.3, 5.0, 0.5, 10, "two", ["P0", "P3", "P5"])
    out = run_demo(spec, 1)
    assert {r["policy"] for r in out["rows"]} == {"P0-immediate", "P3-lazy-deadline", "P5-proposed-A"}
    res, m = out["results"]["P5-proposed-A"]
    ts, pend = pending_timeline(res)
    assert len(ts) == len(pend) and pend.min() >= 0
    assert "compliance report" in report_markdown(res, m, 0.5)
    assert res.ledger.verify()[0] and tamper(res, 5).verify() == (False, 5)


def test_replay_sample_log_and_downloads():
    import json
    from erasure.demo import SAMPLE_LOG, ledger_jsonl, report_json, run_on_trace, trace_from_bytes
    assert SAMPLE_LOG.exists()
    tr = trace_from_bytes(SAMPLE_LOG.read_bytes())
    out = run_on_trace(tr, ["P0", "P5"], 5.0, 1.0, 0.5, 0.14, 0.5)
    res, m = out["results"]["P5-proposed-A"]
    assert m["M3_sla_violation_rate"] == 0.0
    lines = ledger_jsonl(res).strip().splitlines()
    assert len(lines) == len(res.ledger) and json.loads(lines[0])["prev_hash"] == "0" * 64
    assert json.loads(report_json(res, m, 0.5))["E2_audit"]["chain_verified"] is True


def test_archived_result_loaders():
    from erasure.demo import load_hypotheses, load_real_summary
    assert load_hypotheses() and load_real_summary()


def test_streamlit_app_all_tabs():
    pytest.importorskip("streamlit")
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    app = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app), default_timeout=180).run()
    assert not at.exception
    assert len(at.tabs) == 5
    assert len(at.dataframe) >= 3  # simulate, replay (sample log), real training
