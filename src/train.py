"""Training the CNN, with three fixes for class imbalance:

  1. Downsample 'none'   - use at most MAX_NONE of the ~147k 'none' wafers.
  2. Oversample + augment rare classes - repeat rare wafers, and each time show
     a random rotation/flip. A wafer is round, so a rotated Edge-Loc is still an
     Edge-Loc: these are physically valid new examples.
  3. Class-weighted (or focal) loss - mistakes on rare classes cost more.

Run from the repo root (after src.data):
    python -m src.train --data data/processed/wafers_64.npz
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import CLASSES, NONE_IDX, SEED
from .data import load_processed
from .evaluate import report
from .model import WaferCNN, count_parameters


@dataclass
class TrainConfig:
    epochs: int = 25
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_none: int = 20000        # fix 1
    min_per_class: int = 1500    # fix 2: rare classes are repeated up to this many
    weight_power: float = 0.5    # fix 3: weight = (1/frequency)^power. 0 = off, 1 = full inverse
    loss: str = "ce"             # "ce" (cross-entropy) or "focal"
    focal_gamma: float = 2.0
    width: int = 32
    dropout: float = 0.3
    patience: int = 6            # stop if val macro-F1 hasn't improved for this many epochs
    num_workers: int = 2
    seed: int = SEED


# --------------------------------------------------------------------------
# Augmentation: the 8 symmetries of a square (4 rotations x optional flip)
# --------------------------------------------------------------------------
def d4_transform(m: np.ndarray, k: int, flip: bool) -> np.ndarray:
    m = np.rot90(m, k)
    return np.fliplr(m) if flip else m


class WaferDataset(Dataset):
    def __init__(self, X, y, idx, augment: bool = False):
        self.X, self.y, self.idx, self.augment = X, y, np.asarray(idx), augment

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        m = self.X[j]
        if self.augment:
            # torch's random numbers are seeded differently in each DataLoader worker,
            # so every worker produces different rotations.
            m = d4_transform(m, int(torch.randint(4, (1,))), bool(torch.randint(2, (1,))))
        return torch.from_numpy(np.ascontiguousarray(m)), int(self.y[j])


def balance_indices(idx, y, max_none, min_per_class, seed=SEED):
    """Fix 1 + fix 2: cap 'none', repeat rare classes."""
    rng = np.random.default_rng(seed)
    out = []
    for c in range(len(CLASSES)):
        ci = idx[y[idx] == c]
        if len(ci) == 0:
            continue
        if c == NONE_IDX and max_none and len(ci) > max_none:
            ci = rng.choice(ci, max_none, replace=False)
        elif min_per_class and len(ci) < min_per_class:
            extra = rng.choice(ci, min_per_class - len(ci), replace=True)
            ci = np.concatenate([ci, extra])
        out.append(ci)
    return rng.permutation(np.concatenate(out))


def class_weights(y_train, power: float) -> torch.Tensor:
    """Fix 3: rarer class -> bigger weight. Normalized so the average weight is 1."""
    counts = np.bincount(y_train, minlength=len(CLASSES)).astype(float).clip(min=1)
    w = (counts.sum() / counts) ** power
    return torch.tensor(w / w.mean(), dtype=torch.float32)


class FocalLoss(nn.Module):
    """Cross-entropy that down-weights easy examples and focuses on hard ones."""
    def __init__(self, weight=None, gamma: float = 2.0):
        super().__init__()
        self.weight, self.gamma = weight, gamma

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction="none")
        pt = torch.exp(-F.cross_entropy(logits, target, reduction="none"))
        return ((1 - pt) ** self.gamma * ce).mean()


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------
# Prediction (optionally with test-time augmentation over all 8 symmetries)
# --------------------------------------------------------------------------
@torch.no_grad()
def predict_proba(model, X, idx=None, batch_size: int = 512, tta: bool = False,
                  device: torch.device | None = None) -> np.ndarray:
    device = device or next(model.parameters()).device
    model.eval()
    X = X if idx is None else X[idx]
    out = []
    for s in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[s:s + batch_size])).to(device)
        if tta:
            probs = 0
            for k in range(4):
                for flip in (False, True):
                    t = torch.rot90(xb, k, dims=(1, 2))
                    t = torch.flip(t, dims=(2,)) if flip else t
                    probs = probs + F.softmax(model(t), dim=1)
            probs = probs / 8
        else:
            probs = F.softmax(model(xb), dim=1)
        out.append(probs.float().cpu().numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------
# Training loop
# --------------------------------------------------------------------------
def train(data: dict, cfg: TrainConfig, save_dir: str | Path = "models", verbose: bool = True):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = get_device()
    X, y = data["X"], data["y"]
    tr_idx = balance_indices(data["train_idx"], y, cfg.max_none, cfg.min_per_class, cfg.seed)
    va_idx = data["val_idx"]

    train_dl = DataLoader(WaferDataset(X, y, tr_idx, augment=True),
                          batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                          pin_memory=device.type == "cuda", drop_last=len(tr_idx) > cfg.batch_size)

    model = WaferCNN(width=cfg.width, dropout=cfg.dropout).to(device)
    w = class_weights(y[tr_idx], cfg.weight_power).to(device) if cfg.weight_power > 0 else None
    criterion = FocalLoss(w, cfg.focal_gamma) if cfg.loss == "focal" else nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, epochs=cfg.epochs,
                                                steps_per_epoch=max(1, len(train_dl)))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if verbose:
        print(f"Device: {device} | params: {count_parameters(model):,} | "
              f"training wafers per epoch: {len(tr_idx):,}")

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / "cnn_best.pt"
    history, best_f1, bad_epochs = [], -1.0, 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for xb, yb in train_dl:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(yb)
            n += len(yb)

        val_pred = predict_proba(model, X, va_idx, device=device).argmax(1)
        r = report(y[va_idx], val_pred)
        history.append(dict(epoch=epoch, train_loss=total / max(n, 1), val_macro_f1=r["macro_f1"],
                            val_accuracy=r["accuracy"], seconds=time.time() - t0))
        improved = r["macro_f1"] > best_f1
        if improved:
            best_f1, bad_epochs = r["macro_f1"], 0
            torch.save({"state_dict": model.state_dict(), "config": asdict(cfg),
                        "classes": CLASSES, "epoch": epoch, "val_macro_f1": best_f1}, ckpt_path)
        else:
            bad_epochs += 1
        if verbose:
            print(f"epoch {epoch:2d} | loss {history[-1]['train_loss']:.4f} | "
                  f"val macro-F1 {r['macro_f1']:.3f} | val acc {r['accuracy']:.3f} | "
                  f"{history[-1]['seconds']:.0f}s {'  <- best, saved' if improved else ''}")
        if bad_epochs >= cfg.patience:
            if verbose:
                print(f"No improvement for {cfg.patience} epochs, stopping early.")
            break

    (save_dir / "cnn_history.json").write_text(json.dumps(history, indent=2))
    model = load_model(ckpt_path, device)
    return model, history


def load_model(ckpt_path, device: torch.device | None = None) -> WaferCNN:
    device = device or get_device()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = WaferCNN(width=cfg.get("width", 32), dropout=cfg.get("dropout", 0.3)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def plot_history(history, save_path=None):
    ep = [h["epoch"] for h in history]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.plot(ep, [h["train_loss"] for h in history], marker="o")
    a.set(title="Training loss (lower = fewer mistakes)", xlabel="epoch", ylabel="loss")
    b.plot(ep, [h["val_macro_f1"] for h in history], marker="o", color="#2a9d8f")
    b.set(title="Validation macro-F1 (higher = better)", xlabel="epoch", ylabel="macro-F1")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed/wafers_64.npz")
    p.add_argument("--models", default="models")
    p.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    p.add_argument("--loss", choices=["ce", "focal"], default="ce")
    args = p.parse_args()
    cfg = TrainConfig(epochs=args.epochs, loss=args.loss)
    train(load_processed(args.data), cfg, args.models)


if __name__ == "__main__":
    main()
