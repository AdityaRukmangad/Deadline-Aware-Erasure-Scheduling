"""Figure style: fixed colour + marker per policy (colour follows the entity, never its rank).

Palette = dataviz reference categorical slots (validated: adjacent CVD ΔE ≥ 11.8, normal ΔE ≥ 20.5; contrast WARN
for 4 slots ⇒ every series also has a distinct marker and a legend, and all numbers are in tables).
"""

from __future__ import annotations

POLICY_STYLE = {
    "P5-proposed-A": ("P5 (proposed)", "#257de0", "o"),
    "P7-greedy-D": ("P7 Greedy-D", "#f47230", "s"),
    "P9-MLA-OnlTree": ("P9 MLAP", "#00b894", "^"),
    "P8-best-fixed-k": ("P8 oracle k", "#f2a600", "D"),
    "P2-size-threshold": ("P2 tuned", "#ee7fac", "v"),
    "P1-periodic": ("P1 tuned", "#008a17", "P"),
    "P3-lazy-deadline": ("P3 lazy", "#6a4ce2", "X"),
    "P0-immediate": ("P0 immediate", "#ec4647", "*"),
}
ABLATION_STYLE = {
    "P5-count": ("P5 count-only", "#257de0", "o"),
    "P5-static-k": ("P5 static k*", "#257de0", "o"),
    "P6-proposed-B": ("P6 hold", "#257de0", "o"),
}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def apply_rc() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5, "lines.markersize": 5,
        "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def style(policy: str) -> tuple[str, str, str]:
    return POLICY_STYLE.get(policy) or ABLATION_STYLE.get(policy) or (policy, TEXT_2, ".")
