"""CPU tests on synthetic data: no dataset, weights or GPU needed. Run: python -m pytest tests"""

import csv
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import trimesh

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pixie import defects  # noqa: E402
from pixie.metrics import auroc, average_precision, bootstrap_ci  # noqa: E402
from pixie.parts import missing, parts  # noqa: E402
from pixie.pose import Crop, Estimator, crop  # noqa: E402
from pixie.references import Reference  # noqa: E402
from pixie.render import Rasterizer, look_at  # noqa: E402

K = np.array([[800.0, 0, 255.5], [0, 800.0, 255.5], [0, 0, 1]])


def test_ranking_metrics():
    assert auroc([1, 2, 3, 4], [0, 0, 1, 1]) == 1
    assert auroc([1, 1], [0, 1]) == 0.5
    assert auroc([1, np.nan, 2], [0, 0, 1]) == 1
    assert np.isnan(auroc([1, 2], [1, 1]))
    assert average_precision([3, 2, 1], [1, 0, 1]) == pytest.approx((1 + 2 / 3) / 2)


def test_bootstrap_resamples_clusters():
    # 4 scenes of 50 identical photos: the interval must be as wide as with 4 photos
    x = np.array([0.0, 1.0, 2.0, 3.0])
    one = bootstrap_ci(lambda i: x[i].mean(), np.arange(4))
    big = np.repeat(x, 50)
    assert bootstrap_ci(lambda i: big[i].mean(), np.repeat(np.arange(4), 50)) == pytest.approx(one)
    with pytest.raises(AssertionError):
        bootstrap_ci(len, [0, 0], strata=[0, 1])


def scene(boxes):
    return trimesh.util.concatenate([trimesh.creation.box((0.02, 0.02, 0.02), trimesh.transformations.translation_matrix(c))
                                     for c in boxes])


def test_rasteriser_matches_projection():
    mesh = scene([(0, 0, 0), (0.03, 0, 0.01)])
    R = look_at(np.array([0.5, 0.6, 0.62]), 0.3)
    t = np.array([0.004, -0.003, 0.3])
    r = Rasterizer(mesh.vertices, mesh.faces, np.array(mesh.face_normals), "cpu").render(R, t, K, 512, 512)
    v, u = np.nonzero(r.mask.numpy())
    assert len(u) > 1000
    p, _ = cv2.projectPoints(r.xyz.numpy()[v, u].astype(float), cv2.Rodrigues(R)[0], t, K, None)
    assert np.abs(p.reshape(-1, 2) - np.column_stack([u, v])).max() < 0.05


@pytest.mark.parametrize("seed", [None, 0, 1])
def test_pnp_recovers_pose_with_outliers(seed):
    rng = np.random.default_rng(3)
    xyz = rng.uniform(-0.04, 0.04, (200, 3))
    R, t = look_at(np.array([0.3, 0.5, 0.8]), 0.2), np.array([0.01, 0.0, 0.4])
    dist = np.array([0.05, -0.02, 0.0, 0.0, 0.0])
    full, _ = cv2.projectPoints(xyz, cv2.Rodrigues(R)[0], t, K, dist)
    c = Crop(None, np.array([100.0, 80.0]), 1.5)
    kp = (full.reshape(-1, 2) - c.origin) * c.scale
    kp[:80] = rng.uniform(0, 512, (80, 2))
    ref = Reference(R, "normal", {}, torch.as_tensor(xyz))
    est = Estimator(None, None, [ref], K, dist, np.zeros(3), "cpu", seed)
    m = np.column_stack([np.arange(200)] * 2)
    Re, te, n = est._pnp(c, kp, m, ref)
    assert n >= 118
    assert np.linalg.norm((xyz @ Re.T + te) - (xyz @ R.T + t), axis=1).mean() < 1e-3


@pytest.mark.parametrize("box", [(300, 200, 500, 400), (20, 20, 780, 580)])   # crop enlarged, crop reduced
def test_crop_coordinates(box):
    img = np.zeros((600, 800, 3), np.uint8)
    cv2.circle(img, (420, 310), 6, (255, 255, 255), -1)
    c = crop(img, box)
    w = c.image[..., 0].astype(float)
    v, u = np.mgrid[:w.shape[0], :w.shape[1]]
    centre = np.array([(w * u).sum(), (w * v).sum()]) / w.sum()
    assert np.abs(c.to_full(centre) - [420, 310]).max() < 0.1


def test_check_flags_the_missing_part():
    boxes = [(-0.03, 0, 0), (0.0, 0, 0), (0.03, 0, 0)]
    target, built = scene(boxes), scene(boxes[:2])
    prt = parts(target)
    gone = missing(prt, parts(built))
    assert gone.sum() == 1
    R, t = look_at(np.array([0.3, 0.6, 0.74]), 0.0), np.array([0.0, 0.0, 0.3])
    render = lambda m: Rasterizer(m.vertices, m.faces, np.array(m.face_normals), "cpu")
    r = render(built).render(R, t, K, defects.S, defects.S)
    photo = np.where(r.mask[..., None], (r.normal + 1) * 100, torch.tensor(255.0)).astype(np.uint8)
    owner, theta = defects.render_edges(render(target), prt, R, t, K)
    p = defects.Params()
    ev = defects.evidence(photo, owner, theta, len(prt), p)
    s = defects.part_scores(ev.n_edge, ev.support, defects.neighbours(prt, p.region_mm), p)
    assert s[gone].min() > s[~gone].max() + 0.3


def test_report_counts_missing_poses_as_failures(tmp_path):
    f = tmp_path / "run.csv"
    with open(f, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "scene", "kind", "image", "add_cm", "rot_deg", "seconds"])
        w.writerows([["model1", "color1", "color", "a", 0.4, 1, 1], ["model1", "color2", "color", "b", 0.6, 1, 1],
                     ["model1", "clutter1", "clutter", "c", "nan", "nan", 1], ["model1", "clutter1", "clutter", "d", 8, 170, 1]])
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "report.py"), str(f), str(f)],
                         capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert out.returncode == 0, out.stderr
    row = next(l for l in out.stdout.splitlines() if l.strip().startswith("all")).split()
    # n, mean of the 3 poses, median with inf, shares < 0.5 / 1 / 2 / 5 cm
    assert row[1:8] == ["4", "3.000", "4.300", "25.0", "50.0", "50.0", "50.0"]
    assert "2 runs" in out.stdout
