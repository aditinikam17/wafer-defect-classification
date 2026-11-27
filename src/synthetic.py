"""Fake wafer maps for practice and testing.

These are NOT real data. They let you run every notebook end-to-end before
you've downloaded WM-811K (set USE_FAKE_DATA = True in a notebook), and they
power the automated smoke test in tests/.

make_fake_lswmd() returns a DataFrame shaped like the real LSWMD.pkl
(same column names, same nested-label format), so the real loading code
is exercised too.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CLASSES, FAIL, GOOD, NO_DIE


def _polar(size: int):
    c = (size - 1) / 2
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(yy - c, xx - c) / (size / 2)  # 0 at center, ~1 at edge
    theta = np.arctan2(yy - c, xx - c)          # -pi..pi
    return r, theta, yy, xx


def fake_wafer(pattern: str, size: int = 40, rng: np.random.Generator | None = None) -> np.ndarray:
    """Draw one fake wafer map with the given pattern name."""
    rng = rng or np.random.default_rng()
    r, theta, yy, xx = _polar(size)
    inside = r <= 0.98
    p = np.full((size, size), 0.03)  # background failure probability

    if pattern == "Center":
        p[r < rng.uniform(0.2, 0.35)] = 0.85
    elif pattern == "Donut":
        r0 = rng.uniform(0.35, 0.55)
        p[(r > r0) & (r < r0 + 0.2)] = 0.8
    elif pattern == "Edge-Ring":
        p[r > rng.uniform(0.8, 0.88)] = 0.85
    elif pattern == "Edge-Loc":
        a0 = rng.uniform(-np.pi, np.pi)
        d = np.angle(np.exp(1j * (theta - a0)))
        p[(r > 0.7) & (np.abs(d) < rng.uniform(0.3, 0.6))] = 0.85
    elif pattern == "Loc":
        rad, ang = rng.uniform(0.1, 0.55), rng.uniform(-np.pi, np.pi)
        cy = (size - 1) / 2 + rad * np.sin(ang) * size / 2
        cx = (size - 1) / 2 + rad * np.cos(ang) * size / 2
        blob = np.hypot(yy - cy, xx - cx) < rng.uniform(0.08, 0.15) * size
        p[blob] = 0.85
    elif pattern == "Random":
        p[:] = rng.uniform(0.2, 0.4)
    elif pattern == "Scratch":
        ang = rng.uniform(0, np.pi)
        off = rng.uniform(-0.3, 0.3) * size / 2
        c = (size - 1) / 2
        dist = np.abs((xx - c) * np.sin(ang) - (yy - c) * np.cos(ang) - off)
        along = (xx - c) * np.cos(ang) + (yy - c) * np.sin(ang)
        half_len = rng.uniform(0.3, 0.7) * size / 2
        p[(dist < 0.9) & (np.abs(along) < half_len)] = 0.9
    elif pattern == "Near-full":
        p[:] = rng.uniform(0.8, 0.95)
    elif pattern != "none":
        raise ValueError(f"Unknown pattern {pattern!r}")

    fails = rng.random((size, size)) < p
    m = np.where(fails, FAIL, GOOD).astype(np.uint8)
    m[~inside] = NO_DIE
    return m


def make_fake_lswmd(n_per_class: int = 60, n_unlabeled: int = 50, seed: int = 0,
                    none_multiplier: int = 5) -> pd.DataFrame:
    """A small DataFrame that mimics LSWMD.pkl's layout, including class imbalance
    (more 'none'), different map sizes, lots, and unlabeled rows."""
    rng = np.random.default_rng(seed)
    rows = []
    lot_counter = 0
    for cls in CLASSES:
        n = n_per_class * (none_multiplier if cls == "none" else 1)
        for i in range(n):
            if i % 5 == 0:
                lot_counter += 1
            size = int(rng.choice([26, 32, 40, 52]))
            m = fake_wafer(cls, size, rng)
            rows.append(dict(waferMap=m, dieSize=float((m > 0).sum()),
                             lotName=f"lot{lot_counter}", waferIndex=float(i % 25 + 1),
                             trianTestLabel=np.array([["Training"]]),
                             failureType=np.array([[cls]])))
    for i in range(n_unlabeled):
        m = fake_wafer("none", 32, rng)
        rows.append(dict(waferMap=m, dieSize=float((m > 0).sum()), lotName=f"lotU{i // 25}",
                         waferIndex=float(i % 25 + 1), trianTestLabel=np.array([]),
                         failureType=np.array([])))
    return pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
