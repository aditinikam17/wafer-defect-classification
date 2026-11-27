"""The simple method first: hand-made features + Random Forest.

Run from the repo root (after src.data):
    python -m src.baseline --data data/processed/wafers_64.npz --out results
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .config import NONE_IDX, SEED
from .data import load_processed
from .evaluate import plot_confusion, print_report, save_json
from .features import extract_all, feature_names


def downsample_none(idx: np.ndarray, y: np.ndarray, max_none: int | None, seed: int = SEED):
    """Use at most max_none 'none' wafers for training (fixes the 1,000 apples / 1 banana problem)."""
    if max_none is None:
        return idx
    rng = np.random.default_rng(seed)
    none = idx[y[idx] == NONE_IDX]
    other = idx[y[idx] != NONE_IDX]
    if len(none) > max_none:
        none = rng.choice(none, max_none, replace=False)
    return np.sort(np.concatenate([none, other]))


def get_features(data: dict, cache_path: str | Path | None = None) -> np.ndarray:
    """Compute features for every wafer, or load them from cache if already done."""
    if cache_path and Path(cache_path).exists():
        print(f"Loading cached features from {cache_path}")
        return np.load(cache_path)
    print(f"Computing features for {len(data['X']):,} wafers (this can take ~10-20 min on the full data)...")
    F = extract_all(data["X"])
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, F)
    return F


def train_baseline(F, y, train_idx, max_none: int | None = 20000, n_estimators: int = 300):
    tr = downsample_none(train_idx, y, max_none)
    model = RandomForestClassifier(n_estimators=n_estimators, class_weight="balanced_subsample",
                                   min_samples_leaf=2, n_jobs=-1, random_state=SEED)
    model.fit(F[tr], y[tr])
    return model


def plot_importance(model, save_path=None, top: int = 15):
    imp = model.feature_importances_
    order = np.argsort(imp)[::-1][:top]
    names = np.array(feature_names())[order]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(range(len(order))[::-1], imp[order], color="#3b6ea8")
    ax.set_yticks(range(len(order))[::-1], names)
    ax.set_xlabel("Importance (how much the forest relied on it)")
    ax.set_title("Which hand-made clues mattered most")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed/wafers_64.npz")
    p.add_argument("--out", default="results")
    p.add_argument("--models", default="models")
    p.add_argument("--max-none", type=int, default=20000)
    args = p.parse_args()

    out, models = Path(args.out), Path(args.models)
    out.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    d = load_processed(args.data)
    F = get_features(d, Path(args.data).with_name("features.npy"))
    model = train_baseline(F, d["y"], d["train_idx"], args.max_none)

    te = d["test_idx"]
    pred = model.predict(F[te])
    r = print_report(d["y"][te], pred, "Random Forest baseline (test set)")
    save_json(r, out / "baseline_metrics.json")
    np.save(out / "baseline_test_pred.npy", pred)
    plot_confusion(d["y"][te], pred, "Random Forest baseline", save_path=out / "baseline_confusion.png")
    plot_importance(model, out / "baseline_feature_importance.png")
    joblib.dump(model, models / "baseline_rf.joblib")
    print(f"Saved results to {out}/ and model to {models}/")


if __name__ == "__main__":
    main()
