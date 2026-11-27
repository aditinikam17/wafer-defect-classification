"""Grad-CAM: a heat map of where the CNN was 'looking' when it made a decision.

If the model says Edge-Ring and the heat glows around the edge, it learned
something real. If it glows in a random corner, be suspicious.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .config import NO_DIE


class GradCAM:
    def __init__(self, model, layer=None):
        self.model = model
        self.layer = layer or model.gradcam_layer
        self._acts = None
        self._grads = None
        self._handle = self.layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self._acts = output
        if output.requires_grad:  # skip during normal no-grad predictions
            output.register_hook(lambda g: setattr(self, "_grads", g))

    def remove(self):
        self._handle.remove()

    def __call__(self, wafer_map: np.ndarray, class_idx: int | None = None):
        """Return (heatmap in [0,1] same size as the map, class probabilities, class used)."""
        self.model.eval()
        device = next(self.model.parameters()).device
        x = torch.from_numpy(np.ascontiguousarray(wafer_map))[None].to(device)
        with torch.enable_grad():
            logits = self.model(x)
            probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy()
            c = int(probs.argmax()) if class_idx is None else int(class_idx)
            self.model.zero_grad(set_to_none=True)
            logits[0, c].backward()

        A, G = self._acts[0], self._grads[0]            # (channels, h, w)
        weights = G.mean(dim=(1, 2))                    # how important each channel is
        cam = F.relu((weights[:, None, None] * A).sum(0))
        cam = F.interpolate(cam[None, None], size=wafer_map.shape, mode="bilinear",
                            align_corners=False)[0, 0].detach().cpu().numpy()
        cam[np.asarray(wafer_map) == NO_DIE] = 0        # nothing to see outside the wafer
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam, probs, c
