"""Monocular depth for room geometry (transformers). Default: Depth Anything V2 Metric Indoor (Large).

Chosen by eval/depth_check.py against laser-mesh depth on ARKitScenes (30 frames, 3 homes): Depth Anything V2 Indoor
Large was 1.15x too far with a 1.59x frame-to-frame spread and 0.149 shape error; Depth Pro was 3.09x too far, 3.17x
spread, with gross outliers on blank walls. DEPTH_MODEL=depthpro switches back. The room stage still rescales with a
marker when one is in view (see claimagent.stages.room). First use downloads the weights from Hugging Face.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass

import numpy as np

MODEL_ID = "apple/DepthPro-hf"
# Depth sources that can be compared with eval/depth_check.py (DEPTH_MODEL env var picks the room stage's default).
MODELS = {
    "depthpro": "apple/DepthPro-hf",
    "dav2-indoor-large": "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf",
    "dav2-indoor-base": "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf",
    "dav2-indoor-small": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
}


@dataclass
class DepthResult:
    depth: np.ndarray      # HxW metres (model scale)
    focal_px: float | None  # the focal length the model assumed (Depth Pro estimates one); None if it has no estimate


def default_model() -> str:
    return os.getenv("DEPTH_MODEL", "dav2-indoor-large")


@functools.lru_cache(maxsize=2)
def _model(name: str = "depthpro"):
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation, DepthProForDepthEstimation, \
        DepthProImageProcessor
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    # float16 on GPU: fp32 on a 16 GB Mac was killed for memory (exit 137) after a few frames
    dtype = torch.float16 if dev != "cpu" else torch.float32
    if name == "depthpro":
        proc = DepthProImageProcessor.from_pretrained(MODELS[name])
        model = DepthProForDepthEstimation.from_pretrained(MODELS[name], dtype=dtype).to(dev).eval()
    else:
        proc = AutoImageProcessor.from_pretrained(MODELS[name])
        model = AutoModelForDepthEstimation.from_pretrained(MODELS[name], dtype=dtype).to(dev).eval()
    return proc, model, dev


def estimate(bgr: np.ndarray, model: str | None = None) -> DepthResult:
    import torch
    from PIL import Image
    name = model or default_model()
    proc, net, dev = _model(name)
    h, w = bgr.shape[:2]
    img = Image.fromarray(bgr[:, :, ::-1])
    with torch.no_grad():
        inputs = proc(images=img, return_tensors="pt").to(dev)
        inputs["pixel_values"] = inputs["pixel_values"].to(net.dtype)
        out = net(**inputs)
        post = proc.post_process_depth_estimation(out, target_sizes=[(h, w)])[0]
        focal = post.get("focal_length") if name == "depthpro" else None
        result = DepthResult(post["predicted_depth"].float().cpu().numpy(),
                             float(focal) if focal is not None else None)
    del out, inputs, post
    if dev == "mps":
        torch.mps.empty_cache()  # release activations between frames; memory otherwise grows per call
    return result
