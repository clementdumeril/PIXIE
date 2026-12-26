"""How solid is the scene AUROC? Interval, clutter split and per-model values from the committed CSV.

Usage: python scripts/scene_stats.py [docs/defect_scenes.csv]     (no dataset or GPU needed)
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pixie.metrics import auroc, bootstrap_ci  # noqa: E402


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "defect_scenes.csv"
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    s = np.array([float(r["score"]) for r in rows])
    y = np.array([r["kind"].startswith("assembly_mistake") for r in rows])
    clutter = np.array(["clutter" in r["kind"] for r in rows])
    model = np.array([r["scene"].split("/")[0] for r in rows])

    def show(name: str, sel: np.ndarray) -> None:
        a, b = s[sel], y[sel]
        lo, hi = bootstrap_ci(lambda i: auroc(a[i], b[i]), np.arange(len(a)), b)
        print(f"{name:20s} {b.sum():3d} defective / {(~b).sum():2d} correct   AUROC {auroc(a, b):.3f}   "
              f"95 % interval {lo:.3f}-{hi:.3f}")

    show("all", np.ones(len(s), bool))
    show("no clutter", ~clutter)
    show("clutter", clutter)
    for m in np.unique(model):
        sel = model == m
        print(f"{m:20s} {(y & sel).sum():3d} defective / {(~y & sel).sum():2d} correct   AUROC {auroc(s[sel], y[sel]):.3f}   "
              f"without this model {auroc(s[~sel], y[~sel]):.3f}")
    print("An interval of 1.000-1.000 only says the classes do not overlap here: a bootstrap cannot see beyond the sample.")


if __name__ == "__main__":
    main()
