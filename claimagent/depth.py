"""Monocular depth (Apple Depth Pro via transformers), used only for room geometry.

Depth Pro returns per-pixel depth in metres and a focal-length estimate. Its absolute scale is a learned estimate, so
the room stage never trusts it alone: it is rescaled with a marker or with books of known height when either is seen
(see claimagent.stages.room). First use downloads ~1.9 GB of weights from Hugging Face.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np

MODEL_ID = "apple/DepthPro-hf"


@dataclass
class DepthResult:
    depth: np.ndarray      # HxW metres (model scale)
    focal_px: float


@functools.lru_cache(maxsize=1)
def _model():
    import torch
    from transformers import DepthProForDepthEstimation, DepthProImageProcessor
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    proc = DepthProImageProcessor.from_pretrained(MODEL_ID)
    # float16 on GPU: fp32 on a 16 GB Mac was killed for memory (exit 137) after a few frames
    dtype = torch.float16 if dev != "cpu" else torch.float32
    model = DepthProForDepthEstimation.from_pretrained(MODEL_ID, dtype=dtype).to(dev).eval()
    return proc, model, dev


def estimate(bgr: np.ndarray) -> DepthResult:
    import torch
    from PIL import Image
    proc, model, dev = _model()
    h, w = bgr.shape[:2]
    img = Image.fromarray(bgr[:, :, ::-1])
    with torch.no_grad():
        inputs = proc(images=img, return_tensors="pt").to(dev)
        inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
        out = model(**inputs)
        post = proc.post_process_depth_estimation(out, target_sizes=[(h, w)])[0]
        focal = post.get("focal_length")
        result = DepthResult(post["predicted_depth"].float().cpu().numpy(),
                             float(focal) if focal is not None else w / (2 * np.tan(np.radians(30))))
    del out, inputs, post
    if dev == "mps":
        torch.mps.empty_cache()  # release activations between frames; memory otherwise grows per call
    return result
