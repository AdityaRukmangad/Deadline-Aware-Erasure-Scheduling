"""Write a copy of the bibliography with internal VERIFY notes removed (for the IEEE submission build).

python -m erasure.viz.bib_submission paper/refs.bib paper/refs_submission.bib
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def strip_verify(bib: str) -> str:
    bib = re.sub(r",?\s*note\s*=\s*\{[^{}]*VERIFY[^{}]*\}", "", bib)
    bib = re.sub(r"^%.*VERIFY.*\n", "", bib, flags=re.M)
    return "% GENERATED from refs.bib by erasure.viz.bib_submission (VERIFY notes stripped). Do not edit.\n" + bib


def main(argv: list[str] | None = None) -> int:
    src, dst = (argv or sys.argv[1:])[:2]
    Path(dst).write_text(strip_verify(Path(src).read_text(encoding="utf-8")), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
