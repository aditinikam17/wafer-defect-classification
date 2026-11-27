"""Hand-made clues ("features") about each wafer, based on how defects form.

Each feature turns a physical idea into a number:
  * Radial rings (dartboard)   -> Center / Donut / Edge-Ring
  * Edge pizza slices          -> Edge-Loc (one spot on the edge)
  * Clumps (connected blobs)   -> Loc / Random / Near-full
  * Line detector (Radon)      -> Scratch

All features are rotation-invariant on purpose: a wafer is round, so a pattern
rotated by 90 degrees is still the same pattern.
"""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from scipy import ndimage
from skimage.transform import radon

from .config import FAIL, NO_DIE

N_RINGS = 5
N_SECTORS = 8
RADON_ANGLES = np.linspace(0.0, 180.0, 36, endpoint=False)

_EIGHT_CONNECTED = np.ones((3, 3), dtype=int)


def _geometry(m: np.ndarray):
    """Normalized radius (0 = center, 1 = edge) and angle for every cell."""
    valid = m != NO_DIE
    ys, xs = np.nonzero(valid)
    cy, cx = ys.mean(), xs.mean()
    yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]]
    dist = np.hypot(yy - cy, xx - cx)
    radius = dist[valid].max() + 1e-6
    return valid, dist / radius, np.arctan2(yy - cy, xx - cx), (cy, cx, radius)


def feature_names() -> list[str]:
    names = ["fail_density"]
    names += [f"ring{i}_density" for i in range(N_RINGS)]
    names += [f"edge_sector_sorted{i}" for i in range(N_SECTORS)]
    names += ["edge_sector_std", "edge_sector_max_minus_mean"]
    names += ["n_clusters", "largest_cluster_frac_of_fails", "largest_cluster_frac_of_wafer",
              "largest_cluster_radius", "largest_cluster_elongation", "mean_cluster_size"]
    names += ["radon_max", "radon_std", "radon_peak_ratio"]
    return names


def extract_features(m: np.ndarray) -> np.ndarray:
    """All features for one wafer map (2D array of 0/1/2)."""
    m = np.asarray(m)
    if not (m != NO_DIE).any():          # empty map: nothing to measure
        return np.zeros(len(feature_names()), dtype=np.float32)
    valid, r, theta, (cy, cx, radius) = _geometry(m)
    fail = (m == FAIL)
    n_valid = max(valid.sum(), 1)
    n_fail = fail.sum()
    feats = [n_fail / n_valid]

    # --- Dartboard rings ---------------------------------------------------
    edges = np.linspace(0, 1.0001, N_RINGS + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        zone = valid & (r >= lo) & (r < hi)
        feats.append(fail[zone].mean() if zone.any() else 0.0)

    # --- Pizza slices of the outer edge (sorted -> rotation-invariant) ------
    outer = valid & (r > 0.7)
    sector = ((theta + np.pi) / (2 * np.pi) * N_SECTORS).astype(int) % N_SECTORS
    sec = np.array([fail[outer & (sector == s)].mean() if (outer & (sector == s)).any() else 0.0
                    for s in range(N_SECTORS)])
    feats += sorted(sec, reverse=True)
    feats += [sec.std(), sec.max() - sec.mean()]

    # --- Clumps ------------------------------------------------------------
    labels, n_clusters = ndimage.label(fail, structure=_EIGHT_CONNECTED)
    if n_clusters > 0:
        sizes = np.bincount(labels.ravel())[1:]
        big = sizes.argmax() + 1
        ys, xs = np.nonzero(labels == big)
        big_r = np.hypot(ys.mean() - cy, xs.mean() - cx) / radius
        if len(ys) > 2:
            ev = np.linalg.eigvalsh(np.cov(np.vstack([ys, xs])))
            elong = np.sqrt((ev[-1] + 1e-6) / (ev[0] + 1e-6))
        else:
            elong = 1.0
        feats += [n_clusters, sizes.max() / n_fail, sizes.max() / n_valid,
                  big_r, min(elong, 50.0), sizes.mean()]
    else:
        feats += [0, 0.0, 0.0, 0.0, 1.0, 0.0]

    # --- Line detector (Radon transform) -----------------------------------
    # Remove the "background" failure rate so only line-like excess remains.
    img = fail.astype(float) - (n_fail / n_valid) * valid
    sino = radon(img, theta=RADON_ANGLES, circle=False)
    per_angle_max = sino.max(axis=0)
    feats += [sino.max(), sino.std(), per_angle_max.max() / (np.median(per_angle_max) + 1e-6)]

    return np.asarray(feats, dtype=np.float32)


def extract_all(X: np.ndarray, n_jobs: int = -1, batch_size: int = 256) -> np.ndarray:
    """Features for many wafers, using all CPU cores."""
    rows = Parallel(n_jobs=n_jobs, batch_size=batch_size)(delayed(extract_features)(m) for m in X)
    return np.vstack(rows)
