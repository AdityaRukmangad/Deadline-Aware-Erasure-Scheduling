import json
from pathlib import Path

from erasure.experiments.run_grid import main

ROOT = Path(__file__).resolve().parents[1]


def test_smoke_run_writes_provenance(tmp_path, capsys):
    assert main(["--config", str(ROOT / "configs" / "example.yaml"), "--output-dir", str(tmp_path)]) == 0
    run_dir = Path(capsys.readouterr().out.strip())
    assert (run_dir / "config.yaml").exists() and (run_dir / "meta.json").exists()
    seeds = json.loads((run_dir / "seeds.json").read_text())
    assert len(seeds["eval"]) == 30 and len(seeds["tune"]) == 5
