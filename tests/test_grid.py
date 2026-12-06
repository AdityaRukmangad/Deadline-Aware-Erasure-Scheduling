import csv

import pytest

from erasure.config import RunConfig
from erasure.experiments.grid import cell_params, expand_cells, run_grid_config
from erasure.experiments.sim_config import parse_sim_spec


def test_expand_factorial_plus_sensitivity_dedup():
    g = {"base": {"lam_delta": 50}, "axes": {"lam_delta": [5, 50], "arrival": ["poisson", "mmpp5"]},
         "sensitivity": [{"S": 5}, {"lam_delta": 50}]}  # second override equals base, which is in the factorial
    cells = expand_cells(g)
    assert len(cells) == 4 + 1


def test_cell_params_derive_rates_and_parse():
    p = cell_params({"lam_delta": 50, "delta": 7.0, "refresh_per_delta": 2.0, "arrival": "mmpp20"}, True, [], 50)
    assert p["trace"]["lam"] == pytest.approx(50 / 7) and p["trace"]["refresh_rate"] == pytest.approx(2 / 7)
    assert p["rho"] == pytest.approx(0.14) and "m7" in p
    spec = parse_sim_spec(p)
    assert len(spec.policies) == 8


def test_unknown_factor_rejected():
    with pytest.raises(ValueError, match="unknown cell factors"):
        cell_params({"lamda": 3}, True, [], None)


def test_small_grid_runs_end_to_end(tmp_path):
    cfg = RunConfig(name="g", seed=1, n_eval_seeds=2, n_tune_seeds=1, params={
        "base": {"lam_delta": 5, "target_requests": 60}, "axes": {"arrival": ["poisson", "mmpp5"]},
        "standard_policies": False, "extra_policies": [{"id": "P3"}, {"id": "P5"}]})
    top = run_grid_config(cfg, str(tmp_path), workers=2)
    rows = list(csv.DictReader(open(top / "grid_metrics.csv")))
    assert len(rows) == 2 * 2 * 2  # cells x seeds x policies
    assert {r["cell_arrival"] for r in rows} == {"poisson", "mmpp5"}
