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


def test_streamlit_app_smoke():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    app = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app), default_timeout=120).run()
    assert not at.exception
    assert len(at.dataframe) == 1
