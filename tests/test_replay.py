from erasure.metrics.core import compute_metrics
from erasure.policies.baselines import LazyDeadline, SizeThreshold
from erasure.stream.engine import EngineParams, simulate
from erasure.stream.replay import read_trace, write_trace
from erasure.traces.generators import TraceConfig, generate_trace


def test_replay_round_trip_reproduces_results(tmp_path):
    cfg = TraceConfig(S=10, horizon=30, lam=4.0, arrival="mmpp", targets="zipf", late_prob=0.2, late_mean=0.5,
                      deadline_tiers=((1.0, 0.5), (7.0, 0.5)), refresh_rate=0.3, refresh_until=40, arrivals_until=40)
    tr = generate_trace(cfg, 7)
    path = tmp_path / "trace.jsonl"
    write_trace(tr, path)
    back = read_trace(path)
    assert back == tr
    params = EngineParams(rho=0.1, rho_refresh=0.3, c_a=5, c_s=1, run_until=40.0)
    for pol in (SizeThreshold(k=5), LazyDeadline()):
        assert compute_metrics(simulate(back, pol, params), 0.5) == compute_metrics(simulate(tr, pol, params), 0.5)


def test_log_is_in_seen_time_order(tmp_path):
    import json
    tr = generate_trace(TraceConfig(S=5, horizon=20, lam=3.0, late_prob=0.5, late_mean=2.0), 1)
    path = tmp_path / "t.jsonl"
    write_trace(tr, path)
    seen = [json.loads(l)["t_seen"] for l in path.read_text().splitlines()[1:]]
    assert seen == sorted(seen)
    events = [json.loads(l)["t_event"] for l in path.read_text().splitlines()[1:]]
    assert events != sorted(events)  # out-of-order in event time, as intended
