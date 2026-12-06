"""Experiment configuration: one YAML file per experiment (configs/*.yaml).

Strict by design: unknown keys are errors, so a typo cannot silently fall back to a default.
Experiment-specific settings live under `params` until their schema is fixed in later phases.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from erasure.utils.provenance import run_metadata


@dataclass(frozen=True)
class RunConfig:
    name: str
    seed: int  # base seed; tuning/evaluation seeds are derived from it (utils.seeding.split_seeds)
    n_eval_seeds: int = 30
    n_tune_seeds: int = 5
    output_dir: str = "results"
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if any(c in self.name for c in "/\\"):
            raise ValueError("name must not contain path separators")
        for f in ("seed", "n_eval_seeds", "n_tune_seeds"):
            v = getattr(self, f)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"{f} must be a non-negative int, got {v!r}")
        if not isinstance(self.params, dict):
            raise ValueError("params must be a mapping")


def config_from_dict(raw: dict[str, Any]) -> RunConfig:
    if not isinstance(raw, dict):
        raise ValueError("config root must be a mapping")
    allowed = {f.name for f in fields(RunConfig)}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}; allowed: {sorted(allowed)}")
    missing = {"name", "seed"} - set(raw)
    if missing:
        raise ValueError(f"missing required config keys: {sorted(missing)}")
    return RunConfig(**raw)


def load_config(path: str | Path) -> RunConfig:
    with open(path, encoding="utf-8") as fh:
        return config_from_dict(yaml.safe_load(fh))


def save_run(config: RunConfig, root: str | Path | None = None) -> Path:
    """Create a run directory and write the resolved config and provenance into it.

    Layout: <root or config.output_dir>/<name>/<UTC timestamp>-<commit[:8]>/{config.yaml, meta.json}
    """
    meta = run_metadata()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path(root or config.output_dir) / config.name / f"{stamp}-{meta['git_commit'][:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(asdict(config), fh, sort_keys=False)
    with open(run_dir / "meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return run_dir
