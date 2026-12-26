"""Ranking metrics for defect scores (higher score = more likely defective), and their uncertainty."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def auroc(scores, labels) -> float:
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    npos, nneg = y.sum(), (~y).sum()
    if not npos or not nneg:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def average_precision(scores, labels) -> float:
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if not y.any():
        return float("nan")
    y = y[np.argsort(-s, kind="stable")]
    hits = np.cumsum(y)
    return float((hits[y] / (np.flatnonzero(y) + 1)).mean())


def bootstrap_ci(stat, clusters, strata=None, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % percentile interval of `stat(indices)`, resampling whole clusters with replacement.

    Photos of one scene show the same assembly, so they are not independent: pass the scene as the
    cluster. `strata` (one value per item, constant within a cluster) keeps the number of clusters
    of each stratum fixed, e.g. defective and correct scenes.
    """
    clusters = np.asarray(clusters)
    strata = np.zeros(len(clusters), int) if strata is None else np.asarray(strata)
    groups = {}
    for c in np.unique(clusters):
        idx = np.flatnonzero(clusters == c)
        assert len(np.unique(strata[idx])) == 1, f"cluster {c} spans several strata"
        groups.setdefault(strata[idx[0]], []).append(idx)
    rng = np.random.default_rng(seed)
    vals = [stat(np.concatenate([g[i] for g in groups.values() for i in rng.integers(len(g), size=len(g))]))
            for _ in range(n)]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5], method="nearest")   # no interpolation: values may be inf
    return float(lo), float(hi)
