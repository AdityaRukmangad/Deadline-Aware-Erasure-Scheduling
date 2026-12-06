"""Entry point: python -m erasure.experiments.run_grid --config configs/<name>.yaml

Phase 0: resolves the config, derives seeds, and records provenance. The simulator is wired in Phase 1.
"""

from __future__ import annotations

import argparse
import json

from erasure.config import load_config, save_run
from erasure.utils.seeding import split_seeds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="path to configs/<name>.yaml")
    parser.add_argument("--output-dir", default=None, help="override config.output_dir")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    tune, evals = split_seeds(cfg.seed, cfg.n_tune_seeds, cfg.n_eval_seeds)
    run_dir = save_run(cfg, args.output_dir)
    with open(run_dir / "seeds.json", "w", encoding="utf-8") as fh:
        json.dump({"tune": tune, "eval": evals}, fh, indent=2)
    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
