import json
from pathlib import Path

import pytest
import yaml

from erasure.config import RunConfig, config_from_dict, load_config, save_run

ROOT = Path(__file__).resolve().parents[1]


def test_example_config_loads():
    cfg = load_config(ROOT / "configs" / "example.yaml")
    assert cfg.name == "example" and cfg.n_eval_seeds == 30
    assert cfg.params["S"] == 20


def test_unknown_key_rejected():
    with pytest.raises(ValueError, match="unknown config keys"):
        config_from_dict({"name": "x", "seed": 1, "seeds": 3})


def test_missing_seed_rejected():
    with pytest.raises(ValueError, match="missing"):
        config_from_dict({"name": "x"})


@pytest.mark.parametrize("bad", [{"name": "", "seed": 1}, {"name": "a/b", "seed": 1},
                                 {"name": "x", "seed": -1}, {"name": "x", "seed": 1.0}])
def test_invalid_values_rejected(bad):
    with pytest.raises(ValueError):
        config_from_dict(bad)


def test_save_run_round_trip(tmp_path):
    cfg = RunConfig(name="rt", seed=5, params={"lam": 2.0})
    run_dir = save_run(cfg, tmp_path)
    assert config_from_dict(yaml.safe_load((run_dir / "config.yaml").read_text())) == cfg
    meta = json.loads((run_dir / "meta.json").read_text())
    assert {"git_commit", "git_dirty", "timestamp_utc", "python", "packages"} <= set(meta)
