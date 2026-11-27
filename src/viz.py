"""Plotting helpers for wafer maps."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from .config import CLASSES, NO_DIE

# white = no die, light blue-gray = good die, red = failed die
WAFER_CMAP = ListedColormap(["#ffffff", "#c9d6e3", "#c0392b"])


def plot_wafer(m, ax=None, title: str | None = None):
    ax = ax or plt.gca()
    ax.imshow(m, cmap=WAFER_CMAP, vmin=0, vmax=2, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)
    return ax


def plot_examples_grid(X, y, n_per_class: int = 5, seed: int = 0, save_path=None):
    """One row per class, n_per_class random examples each."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(CLASSES), n_per_class,
                             figsize=(1.6 * n_per_class, 1.6 * len(CLASSES)))
    for r, cls in enumerate(CLASSES):
        idx = np.flatnonzero(y == r)
        pick = rng.choice(idx, min(n_per_class, len(idx)), replace=False) if len(idx) else []
        for c in range(n_per_class):
            ax = axes[r, c]
            if c < len(pick):
                plot_wafer(X[pick[c]], ax)
            else:
                ax.axis("off")
            if c == 0:
                ax.set_ylabel(cls, rotation=0, ha="right", va="center", fontsize=10)
    fig.suptitle("Example wafer maps per pattern (red = failed die)", y=1.0)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_class_counts(y, save_path=None, log: bool = True):
    counts = np.bincount(y, minlength=len(CLASSES))
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(CLASSES, counts, color=["#3b6ea8"] * (len(CLASSES) - 1) + ["#9aa5b1"])
    if log:
        ax.set_yscale("log")
    ax.set_ylabel("Number of wafers" + (" (log scale)" if log else ""))
    ax.set_title("How many wafers of each pattern? (very imbalanced!)")
    ax.tick_params(axis="x", rotation=45)
    for b, n in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, n, f"{n:,}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_gradcam(m, cam, ax=None, title: str | None = None, alpha: float = 0.55):
    """Wafer map in gray with the Grad-CAM heat map on top."""
    ax = ax or plt.gca()
    gray = ListedColormap(["#ffffff", "#e3e3e3", "#555555"])
    ax.imshow(m, cmap=gray, vmin=0, vmax=2, interpolation="nearest")
    heat = np.ma.masked_where(np.asarray(m) == NO_DIE, cam)
    ax.imshow(heat, cmap="jet", alpha=alpha, vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)
    return ax
