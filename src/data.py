"""Loading, cleaning, resizing and splitting the WM-811K wafer maps.

Run from the repo root:
    python -m src.data --pkl data/raw/LSWMD.pkl --out data/processed

This writes data/processed/wafers_64.npz, which every later step reuses,
so you only pay the slow loading cost once.
"""
from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .config import CLASSES, CLASS_TO_IDX, IMG_SIZE, SEED


# --------------------------------------------------------------------------
# 1. Opening the "old jar": loading LSWMD.pkl with a modern pandas
# --------------------------------------------------------------------------
def _install_old_pandas_aliases() -> None:
    """LSWMD.pkl was saved with a very old pandas that kept index classes in a
    module called `pandas.indexes`. Modern pandas moved them. We register
    stand-in modules under the old names so the pickle can find what it needs."""
    import pandas.core.indexes as new_indexes
    import pandas.core.indexes.base as new_base

    sys.modules.setdefault("pandas.indexes", new_indexes)
    sys.modules.setdefault("pandas.indexes.base", new_base)

    # Old numeric index classes (Int64Index etc.) no longer exist in pandas 2+.
    # A plain pd.Index does the same job for our purposes.
    numeric = types.ModuleType("pandas.indexes.numeric")
    for name in ("Int64Index", "UInt64Index", "Float64Index"):
        setattr(numeric, name, pd.Index)
    sys.modules.setdefault("pandas.indexes.numeric", numeric)
    sys.modules.setdefault("pandas.core.indexes.numeric", numeric)

    range_mod = types.ModuleType("pandas.indexes.range")
    range_mod.RangeIndex = pd.RangeIndex
    sys.modules.setdefault("pandas.indexes.range", range_mod)


def load_raw(pkl_path: str | Path) -> pd.DataFrame:
    """Read LSWMD.pkl into a DataFrame, applying the compatibility fix if needed."""
    pkl_path = Path(pkl_path)
    if not pkl_path.exists():
        raise FileNotFoundError(
            f"Could not find {pkl_path}. Download LSWMD.pkl (see GUIDE.md, Step 3) "
            "and point --pkl at it."
        )
    try:
        return pd.read_pickle(pkl_path)
    except (ModuleNotFoundError, ImportError, AttributeError, TypeError):
        _install_old_pandas_aliases()
        return pd.read_pickle(pkl_path)


# --------------------------------------------------------------------------
# 2. Unwrapping the labels ("present inside a box inside a box")
# --------------------------------------------------------------------------
def _unwrap(value) -> str | None:
    """Labels look like [['Center']] or [] (unlabeled). Return 'Center' or None."""
    arr = np.asarray(value, dtype=object).ravel()
    if arr.size == 0:
        return None
    label = str(arr[0]).strip()
    return label if label in CLASS_TO_IDX else None


def clean(df: pd.DataFrame, min_side: int = 5) -> pd.DataFrame:
    """Keep only labeled wafers with a sensible map, and add helper columns."""
    df = df.copy()
    # The original dataset has a typo: 'trianTestLabel'. We keep it but it is unused.
    df["label"] = df["failureType"].map(_unwrap)
    df = df[df["label"].notna()].copy()
    df["label_idx"] = df["label"].map(CLASS_TO_IDX).astype(int)

    shapes = df["waferMap"].map(lambda m: np.asarray(m).shape)
    df["rows"] = shapes.map(lambda s: s[0])
    df["cols"] = shapes.map(lambda s: s[1])
    df = df[(df["rows"] >= min_side) & (df["cols"] >= min_side)].copy()

    # lotName is used for a "no cheating" split (see split_indices).
    df["lot"] = df["lotName"].astype(str) if "lotName" in df else np.arange(len(df)).astype(str)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# 3. Resizing: nearest-neighbor so values stay exactly 0, 1 or 2
# --------------------------------------------------------------------------
def resize_nearest(wafer_map: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Resize a 2D map to size x size by copying the nearest original cell.
    No blending, so a die can never become 'half broken' (e.g. 1.5)."""
    m = np.asarray(wafer_map)
    h, w = m.shape
    rows = (np.arange(size) * h / size).astype(int)
    cols = (np.arange(size) * w / size).astype(int)
    return m[rows[:, None], cols[None, :]].astype(np.uint8)


def to_arrays(df: pd.DataFrame, size: int = IMG_SIZE):
    """Turn the cleaned DataFrame into numpy arrays the models can use."""
    X = np.stack([resize_nearest(m, size) for m in df["waferMap"]])
    y = df["label_idx"].to_numpy(dtype=np.int64)
    lots = df["lot"].to_numpy()
    return X, y, lots


# --------------------------------------------------------------------------
# 4. Splitting into homework / practice quiz / final exam
# --------------------------------------------------------------------------
def split_indices(y: np.ndarray, groups: np.ndarray | None = None,
                  test_frac: float = 0.15, val_frac: float = 0.15, seed: int = SEED):
    """Return (train_idx, val_idx, test_idx).

    Stratified: every class shows up in every pile in fair proportion.
    Grouped by lot (if groups given): all wafers from one production lot land in
    the same pile. Wafers in a lot are made together and look alike, so letting
    a lot appear in both training and test would be a sneaky form of cheating.
    """
    idx = np.arange(len(y))
    if groups is None:
        trainval, test = train_test_split(idx, test_size=test_frac, stratify=y, random_state=seed)
        val_rel = val_frac / (1 - test_frac)
        train, val = train_test_split(trainval, test_size=val_rel, stratify=y[trainval],
                                      random_state=seed)
        return train, val, test

    n_test = max(2, round(1 / test_frac))
    sgkf = StratifiedGroupKFold(n_splits=n_test, shuffle=True, random_state=seed)
    trainval, test = next(sgkf.split(idx, y, groups))
    n_val = max(2, round((1 - test_frac) / val_frac))
    sgkf2 = StratifiedGroupKFold(n_splits=n_val, shuffle=True, random_state=seed)
    tr_rel, va_rel = next(sgkf2.split(trainval, y[trainval], groups[trainval]))
    return trainval[tr_rel], trainval[va_rel], test


# --------------------------------------------------------------------------
# 5. Saving / loading the processed dataset
# --------------------------------------------------------------------------
def build_and_save(pkl_path, out_dir, size: int = IMG_SIZE, group_by_lot: bool = True,
                   raw_df: pd.DataFrame | None = None, filename: str | None = None) -> Path:
    """Full pipeline: load -> clean -> resize -> split -> save one .npz file."""
    df = raw_df if raw_df is not None else load_raw(pkl_path)
    print(f"Loaded {len(df):,} wafer maps")
    df = clean(df)
    print(f"Kept {len(df):,} labeled wafer maps")
    X, y, lots = to_arrays(df, size)
    train, val, test = split_indices(y, lots if group_by_lot else None)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (filename or f"wafers_{size}.npz")
    np.savez_compressed(out, X=X, y=y, lots=lots, train_idx=train, val_idx=val,
                        test_idx=test, classes=np.array(CLASSES))
    print(f"Saved {out}  (train {len(train):,} / val {len(val):,} / test {len(test):,})")
    return out


def load_processed(npz_path):
    """Load the .npz made by build_and_save. Returns a dict of arrays."""
    d = np.load(npz_path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pkl", default="data/raw/LSWMD.pkl")
    p.add_argument("--out", default="data/processed")
    p.add_argument("--size", type=int, default=IMG_SIZE)
    p.add_argument("--no-group", action="store_true", help="split randomly instead of by lot")
    args = p.parse_args()
    build_and_save(args.pkl, args.out, args.size, group_by_lot=not args.no_group)


if __name__ == "__main__":
    main()
