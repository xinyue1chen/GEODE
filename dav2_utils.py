"""Depth Anything V2 feature extraction, mirroring the da3_utils API.

DAv2 (HF transformers) exposes ViT-L hidden states; layer 17 at 518px matches
the motivation-study encoder_zoo.DAv2Extractor recipe, so pipeline runs are
directly comparable with the lightweight-decoder ablation.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


_DAV2_MODEL_CACHE = {}

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_dav2_model(model_id="depth-anything/Depth-Anything-V2-Large-hf", device="cuda"):
    key = (model_id, device)
    if key not in _DAV2_MODEL_CACHE:
        from transformers import AutoModelForDepthEstimation

        model = AutoModelForDepthEstimation.from_pretrained(model_id).to(torch.device(device))
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        _DAV2_MODEL_CACHE[key] = model
    return _DAV2_MODEL_CACHE[key]


def _to_unit_tensor(images):
    """Accept [-1,1] BCHW tensors (da3_utils convention) or uint8 BHWC arrays;
    return float [B,3,H,W] in [0,1]."""
    if torch.is_tensor(images):
        x = images.detach().float()
        if x.dim() == 3:
            x = x.unsqueeze(0)
        if x.dim() != 4:
            raise ValueError(f"Expected tensor image batch BxCxHxW, got {tuple(x.shape)}")
        return ((x + 1.0) / 2.0).clamp(0.0, 1.0)
    x = np.asarray(images)
    if x.ndim == 3:
        x = x[None, ...]
    if x.ndim != 4:
        raise ValueError(f"Expected numpy image batch BxHxWxC, got {x.shape}")
    return torch.from_numpy(np.ascontiguousarray(x)).float().permute(0, 3, 1, 2) / 255.0


@torch.no_grad()
def extract_dav2_feature_batch(
        images,
        model=None,
        model_id="depth-anything/Depth-Anything-V2-Large-hf",
        device="cuda",
        feat_layer=17,
        input_res=518,
        patch=14,
        batch_size=1,
    ):
    """ViT hidden-state feature maps for a batch of images.

    Returns [B, C, g, g] float32 on CPU, g = input_res // patch (37 at 518).
    """
    if model is None:
        model = load_dav2_model(model_id=model_id, device=device)
    r = int(round(input_res / patch)) * patch
    g = r // patch
    x = _to_unit_tensor(images)
    batch_size = max(1, int(batch_size))
    outputs = []
    for start in range(0, x.shape[0], batch_size):
        chunk = x[start:start + batch_size].to(torch.device(device))
        chunk = F.interpolate(chunk, size=(r, r), mode="bilinear", align_corners=False)
        chunk = (chunk - _IMAGENET_MEAN.to(chunk)) / _IMAGENET_STD.to(chunk)
        out = model(pixel_values=chunk, output_hidden_states=True)
        idx = min(int(feat_layer), len(out.hidden_states) - 1)
        hs = out.hidden_states[idx]  # [b, 1+N, C], cls token first
        b, _, c = hs.shape
        feat = hs[:, 1:, :].reshape(b, g, g, c).permute(0, 3, 1, 2)
        outputs.append(feat.float().cpu())
    return torch.cat(outputs, dim=0).contiguous()
