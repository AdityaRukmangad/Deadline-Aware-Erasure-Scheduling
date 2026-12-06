"""Pipeline diagram for the paper (paper/figures/pipeline.{pdf,png}). python -m erasure.viz.pipeline"""

from __future__ import annotations

from pathlib import Path

from erasure.viz.style import TEXT, TEXT_2, apply_rc

BOXES = [  # (x, y, w, h, title, subtitle)
    (0.0, 1.2, 2.5, 0.95, "Event log", "replayable; event and\nseen times; data stream"),
    (3.0, 2.3, 2.5, 0.95, "Estimators", r"$\hat\lambda$ requests, $\hat\mu$ refreshes"),
    (3.0, 0.1, 2.5, 0.95, "Drift detector", "ADWIN on prequential error"),
    (6.0, 1.2, 2.7, 0.95, "Controller", "deadline guard, renewal $k^*$,\nexposure trigger; per shard"),
    (9.2, 2.3, 2.6, 0.95, "Erasure executor", "rebuild shards (SISA)\ncapacity 1, duration $\\rho$"),
    (9.2, 0.1, 2.6, 0.95, "Refresh pipeline", "rebuild all shards on\nrecent data minus requests"),
    (12.3, 1.2, 2.5, 0.95, "Ledger + metrics", "hash chain, reason\ncodes, compliance report"),
]
ARROWS = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (2, 5), (4, 6), (5, 6), (0, 3)]


def draw(out_dir: str | Path = "paper/figures") -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    apply_rc()
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    ax.set_xlim(-0.2, 15.0); ax.set_ylim(-0.1, 3.4); ax.axis("off")
    centers = []
    for x, y, w, h, t, s in BOXES:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                                    fc="#f4f7fb", ec="#257de0", lw=1.0))
        ax.text(x + w / 2, y + h * 0.68, t, ha="center", va="center", fontsize=7, color=TEXT, weight="bold")
        ax.text(x + w / 2, y + h * 0.3, s, ha="center", va="center", fontsize=5.5, color=TEXT_2)
        centers.append((x, y, w, h))
    for a, b in ARROWS:
        xa, ya, wa, ha = centers[a]; xb, yb, wb, hb = centers[b]
        start = (xa + wa, ya + ha / 2); end = (xb, yb + hb / 2)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8, color=TEXT_2, lw=0.8,
                                     shrinkA=2, shrinkB=2))
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "pipeline.pdf"); fig.savefig(out / "pipeline.png"); plt.close(fig)


if __name__ == "__main__":
    draw()
