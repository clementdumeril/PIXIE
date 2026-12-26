"""Summarise run_eval CSVs per scenario type, in the paper's metrics (mean and median ADD, share
< 0.5, 1 and 5 cm), with 95 % intervals from a bootstrap over scenes.

An image without a pose counts as a failure in the medians and shares. It has no ADD, so the mean
leaves it out; the "no pose" column says how many. With several CSVs of the same images (repeat
runs, run_eval.py --seed), the spread between runs is printed last.

Usage: python scripts/report.py out/full_both.csv [out/full_normal.csv ...]
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pixie.metrics import bootstrap_ci  # noqa: E402

KINDS = ("color", "clutter", "assembly_mistake", "assembly_mistake_with_clutter")
# Table III of the paper, PIXIE with the target model: mean and median ADD (cm), % < 0.5, 1, 5 cm
PAPER = (1.1172, 0.3578, 61.01, 73.53, 92.95)


def adds(rows: list[dict]) -> np.ndarray:
    """ADD in cm, inf where there is no pose."""
    return np.nan_to_num(np.array([float(r["add_cm"]) for r in rows]), nan=np.inf)


def line(name: str, rows: list[dict]) -> str:
    ok = adds(rows)
    posed = np.isfinite(ok)
    rot = np.array([float(r["rot_deg"]) for r in rows])
    sec = np.array([float(r["seconds"]) for r in rows])
    share = "  ".join(f"{100 * np.mean(ok < c):6.1f}" for c in (0.5, 1, 2, 5))
    mean = ok[posed].mean() if posed.any() else np.nan
    return (f"  {name:30s} {len(rows):4d}  {mean:8.3f}  {np.median(ok):7.3f}  {share}  "
            f"{np.nanmedian(rot):6.2f}  {100 * np.mean(np.nan_to_num(rot, nan=180) > 90):5.1f}  "
            f"{(~posed).sum():7d}  {np.mean(sec):5.1f}")


def intervals(rows: list[dict]) -> str:
    ok = adds(rows)
    scene = [f"{r['model']}/{r['scene']}" for r in rows]
    med = bootstrap_ci(lambda i: np.median(ok[i]), scene)
    one = bootstrap_ci(lambda i: 100 * np.mean(ok[i] < 1), scene)
    return (f"  95 % interval over {len(set(scene))} scenes: median ADD {med[0]:.3f}-{med[1]:.3f} cm, "
            f"ADD < 1 cm {one[0]:.1f}-{one[1]:.1f} %")


def main() -> None:
    runs = []
    for path in sys.argv[1:]:
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        runs.append(rows)
        print(f"\n{path}")
        print(f"  {'':30s} {'n':>4s}  {'ADD mean':>8s}  {'ADD med':>7s}  {'<0.5cm':>6s}  {'<1cm %':>6s}  {'<2cm %':>6s}  "
              f"{'<5cm %':>6s}  {'rot med':>6s}  {'>90°%':>5s}  {'no pose':>7s}  {'s/img':>5s}")
        print(line("all", rows))
        print(f"  {'paper (target model)':30s} {'':4s}  {PAPER[0]:8.3f}  {PAPER[1]:7.3f}  {PAPER[2]:6.1f}  {PAPER[3]:6.1f}  "
              f"{'':6s}  {PAPER[4]:6.1f}")
        for key in (KINDS, sorted({r["model"] for r in rows})):
            for k in key:
                sel = [r for r in rows if k in (r["kind"], r["model"])]
                if sel:
                    print(line(k, sel))
        print(intervals(rows))
    if len(runs) > 1:
        images = [{(r["model"], r["image"]) for r in rows} for rows in runs]
        if any(i != images[0] for i in images):
            print("\nThe runs do not cover the same images: no spread between runs.")
            return
        med = [np.median(adds(rows)) for rows in runs]
        one = [100 * np.mean(adds(rows) < 1) for rows in runs]
        print(f"\n{len(runs)} runs (mean, sample sd): median ADD {np.mean(med):.3f} +- {np.std(med, ddof=1):.3f} cm, "
              f"ADD < 1 cm {np.mean(one):.1f} +- {np.std(one, ddof=1):.1f} %")


if __name__ == "__main__":
    main()
