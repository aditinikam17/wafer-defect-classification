"""Grading the models fairly: per-class precision/recall/F1 and confusion matrices.

Why not plain accuracy? About 85% of wafers are 'none', so a lazy model that
always says 'none' scores ~85% accuracy while catching zero problems.
Macro-F1 averages F1 over all 9 classes equally, so rare classes count.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)

from .config import CLASSES


def report(y_true, y_pred) -> dict:
    """Everything worth knowing about a set of predictions, as a dict."""
    labels = list(range(len(CLASSES)))
    rep = classification_report(y_true, y_pred, labels=labels, target_names=CLASSES,
                                output_dict=True, zero_division=0)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1_defects_only": float(f1_score(y_true, y_pred, labels=labels[:-1],
                                                average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class": {c: {k: float(v) for k, v in rep[c].items()} for c in CLASSES},
    }


def print_report(y_true, y_pred, title: str = "") -> dict:
    r = report(y_true, y_pred)
    if title:
        print(f"=== {title} ===")
    print(classification_report(y_true, y_pred, labels=list(range(len(CLASSES))),
                                target_names=CLASSES, digits=3, zero_division=0))
    print(f"Macro-F1 (all 9 classes): {r['macro_f1']:.3f}")
    print(f"Macro-F1 (8 defect classes): {r['macro_f1_defects_only']:.3f}")
    return r


def plot_confusion(y_true, y_pred, title: str = "Confusion matrix", normalize: bool = True,
                   save_path: str | Path | None = None, ax=None):
    """Rows = true class, columns = predicted class. Diagonal = correct.
    normalize=True shows each row as fractions (recall per class), which is much
    easier to read when classes have very different sizes."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    shown = cm / cm.sum(axis=1, keepdims=True).clip(min=1) if normalize else cm
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 7))
    else:
        fig = ax.figure
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            val = shown[i, j]
            txt = f"{val:.2f}" if normalize else str(val)
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if (val > 0.5 if normalize else val > shown.max() / 2) else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def top_confusions(y_true, y_pred, k: int = 5):
    """The k most common mix-ups, e.g. ('Loc', 'Edge-Loc', 0.17)."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))).astype(float)
    cm /= cm.sum(axis=1, keepdims=True).clip(min=1)
    np.fill_diagonal(cm, 0)
    flat = np.argsort(cm.ravel())[::-1][:k]
    return [(CLASSES[i // len(CLASSES)], CLASSES[i % len(CLASSES)], float(cm.ravel()[i]))
            for i in flat if cm.ravel()[i] > 0]


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))
