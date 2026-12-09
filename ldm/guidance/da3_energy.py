"""
da3_energy.py — Depth Anything 3 depth wrapper + energy functions for geometric guidance.

Pre-computed once on the input before sampling (compute_da3_kwargs), then
applied differentiably at each DDIM step via combined_energy.

Energy terms:
    E_vis   = ((1 − σ̂) · p_modal).pow(2).mean()
    E_order = (σ̂ · M_far_bg).pow(2).mean()
    E_sym   = (σ̂ − flip(σ̂, axis_x)).pow(2).mean()   # skipped if axis_x is None
    E       = λ_v·E_vis + λ_o·E_order + λ_s·E_sym

Gradient isolation guarantee:
    All terms depend only on sigma_hat = sigmoid(upsample(z0_hat[:,4:5])).
    When eps_hat is computed in torch.no_grad(), z0_hat[:,4:5] depends only
    on z_t[:,4:5].  Therefore grad_E[:, :4] == 0 exactly.

Shape convention:
    sigma_hat  [B, 1, H, W]   float, values in (0, 1)
    p_modal    [B, 1, H, W]   float, values in (0, 1)  — normalised visible mask
    M_far_bg   [B, 1, H, W]   float, values in {0, 1}  — depth-order gate

DA3 depth integration:
    Uses Depth Anything 3 via da3_utils (same loader as geo).
    Source expected at create_upload/Depth-Anything-3/src (or DA3_SRC env var).
    Gracefully degrades: if DA3 is not installed, depth is None and
    depth-order energy is skipped (λ_o term becomes 0).
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# DA3 depth estimation (optional dependency)
# ---------------------------------------------------------------------------

def da3_depth(
    image_rgb: np.ndarray,   # [H, W, 3] uint8
    device,
    model_dir: str = "depth-anything/DA3MONO-LARGE",
    process_res: int = 256,
) -> Optional[np.ndarray]:
    """
    Run Depth Anything 3 on a uint8 RGB image.

    Returns:
        depth  [H, W] float32  (relative depth, larger = farther)
        or None if DA3 is not installed.

    Shape trace:
        image_rgb [H, W, 3] uint8
        → DA3 → depth [H, W] float32  (no batch dimension)
    """
    try:
        from da3_utils import extract_da3_depth_map
        device_str = device if isinstance(device, str) else str(device)
        depth = extract_da3_depth_map(
            image=image_rgb,
            model_dir=model_dir,
            device=device_str,
            process_res=process_res,
        )
        return depth
    except ImportError:
        warnings.warn(
            "Depth Anything 3 is not available (da3_utils not found or DA3 src missing). "
            "Depth-order energy will be disabled.",
            stacklevel=2,
        )
        return None
    except Exception as exc:
        warnings.warn(
            f"DA3 depth estimation failed ({exc}). "
            "Depth-order energy will be disabled.",
            stacklevel=2,
        )
        return None


# ---------------------------------------------------------------------------
# Far-background mask from depth
# ---------------------------------------------------------------------------

def compute_far_bg_mask(
    depth_occ: np.ndarray,    # [H, W] float32
    visible_mask: np.ndarray, # [H, W] uint8  (nonzero = visible)
    tau: float = 0.05,
    device=None,
) -> torch.Tensor:
    """
    Build M_far_bg: pixels that are clearly behind the visible target region.

    SPEC formula:
        d_visible_target = median depth inside visible_mask
        M_far_bg = (d_occ > d_visible_target + τ)

    Shape trace:
        depth_occ      [H, W] float32
        visible_mask   [H, W] uint8
        → M_far_bg     [1, 1, H, W] float32 in {0, 1}
    """
    # Median depth of visible-region pixels
    vis_pixels = depth_occ[visible_mask > 0]
    if vis_pixels.size == 0:
        d_ref = float(depth_occ.mean())
    else:
        d_ref = float(np.median(vis_pixels))

    M = (depth_occ > d_ref + tau).astype(np.float32)   # [H, W]
    t = torch.from_numpy(M).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    if device is not None:
        t = t.to(device)
    return t


# ---------------------------------------------------------------------------
# Symmetry axis detection (optional)
# ---------------------------------------------------------------------------

def detect_symmetry_axis(visible_mask: np.ndarray) -> Optional[int]:
    """
    Estimate a vertical symmetry axis from the visible-mask centroid.

    Returns:
        axis_x  int    pixel x-coordinate (column) of the symmetry axis
        or None if no usable pixels found

    Shape trace:
        visible_mask [H, W] uint8
        → axis_x scalar int  (or None)
    """
    cols = np.where(visible_mask > 0)[1]
    if cols.size == 0:
        return None
    return int(cols.mean())


# ---------------------------------------------------------------------------
# Individual energy terms (differentiable — sigma_hat in grad graph)
# ---------------------------------------------------------------------------

def visibility_energy(
    sigma_hat: torch.Tensor,  # [B, 1, H, W]
    p_modal: torch.Tensor,    # [B, 1, H, W]
) -> torch.Tensor:
    """
    Penalise predicted-occluded pixels that are inside the known visible region.

    E_vis = ((1 − σ̂) · p_modal)²  mean

    Shape trace:
        sigma_hat  [B, 1, H, W]
        p_modal    [B, 1, H, W]
        → scalar
    """
    return ((1.0 - sigma_hat) * p_modal).pow(2).mean()


def depth_order_energy(
    sigma_hat: torch.Tensor,  # [B, 1, H, W]
    M_far_bg: torch.Tensor,   # [B, 1, H, W]  or [1, 1, H, W] (broadcast)
) -> torch.Tensor:
    """
    Penalise the amodal mask extending into depth-ordered far-background pixels.

    E_order = (σ̂ · M_far_bg)²  mean

    Shape trace:
        sigma_hat  [B, 1, H, W]
        M_far_bg   [B, 1, H, W]  (or broadcastable)
        → scalar
    """
    return (sigma_hat * M_far_bg).pow(2).mean()


def symmetry_energy(
    sigma_hat: torch.Tensor,   # [B, 1, H, W]
    axis_x: Optional[int] = None,
) -> torch.Tensor:
    """
    Encourage left–right symmetry of the amodal mask about axis_x.

    If axis_x is None or approximately the image centre, a simple horizontal
    flip is used.  For an off-centre axis the image is cropped symmetrically
    around axis_x before flipping; the shorter side is padded with the sigma
    boundary value so gradients remain well-behaved at the border.

    E_sym = (σ̂ − flip(σ̂, axis_x))²  mean

    Shape trace:
        sigma_hat  [B, 1, H, W]
        → scalar
    """
    W = sigma_hat.shape[-1]
    if axis_x is None:
        axis_x = W // 2

    # Distance from each edge to the axis; flip only the shared overlap
    left_dist  = axis_x
    right_dist = W - axis_x

    if left_dist <= 0 or right_dist <= 0:
        return sigma_hat.new_zeros(())

    overlap = min(left_dist, right_dist)

    # Crop symmetric window around axis
    col_start = axis_x - overlap
    col_end   = axis_x + overlap

    crop          = sigma_hat[..., col_start:col_end]   # [B, 1, H, 2*overlap]
    crop_flipped  = crop.flip(dims=[-1])                # [B, 1, H, 2*overlap]

    return (crop - crop_flipped).pow(2).mean()


# ---------------------------------------------------------------------------
# Combined energy (single call site from the DDIM loop)
# ---------------------------------------------------------------------------

def combined_energy(
    sigma_hat: torch.Tensor,             # [B, 1, H, W]
    p_modal: torch.Tensor,               # [B, 1, H, W]
    M_far_bg: Optional[torch.Tensor],    # [1, 1, H, W] or None
    axis_x: Optional[int],               # symmetry axis column or None
    lambda_v: float = 1.0,
    lambda_o: float = 1.0,
    lambda_s: float = 0.5,
) -> torch.Tensor:
    """
    E = λ_v·E_vis + λ_o·E_order + λ_s·E_sym

    Keyword-argument form so compute_da3_kwargs can return a plain dict that
    is unpacked directly: `combined_energy(sigma_hat, **da3_kw)`.

    Shape trace:
        sigma_hat  [B, 1, H, W]  — in grad graph (z_t requires_grad)
        p_modal    [B, 1, H, W]  — constant (pre-encoded)
        M_far_bg   [1, 1, H, W]  — constant (pre-computed, or None)
        → E         scalar        — grad flows only to sigma_hat[:,0,:,:]
                                    i.e. only to z_t[:,4:5]
    """
    E = sigma_hat.new_zeros(())

    # ── Visibility term ────────────────────────────────────────────────────
    if lambda_v != 0.0:
        E = E + lambda_v * visibility_energy(sigma_hat, p_modal)

    # ── Depth-order term ──────────────────────────────────────────────────
    if lambda_o != 0.0 and M_far_bg is not None:
        # Resize M_far_bg to match sigma_hat's spatial resolution if needed
        H, W = sigma_hat.shape[-2:]
        if M_far_bg.shape[-2:] != (H, W):
            M_far_bg = F.interpolate(M_far_bg, size=(H, W), mode="nearest")
        E = E + lambda_o * depth_order_energy(sigma_hat, M_far_bg)

    # ── Symmetry term ─────────────────────────────────────────────────────
    if lambda_s != 0.0 and axis_x is not None:
        E = E + lambda_s * symmetry_energy(sigma_hat, axis_x)

    return E


# ---------------------------------------------------------------------------
# Pre-computation helper (called once before the DDIM loop)
# ---------------------------------------------------------------------------

def compute_da3_kwargs(
    input_image: np.ndarray,   # [H, W, 3] uint8
    visible_mask: np.ndarray,  # [H, W]    uint8
    tau: float = 0.05,
    device=None,
    lambda_v: float = 1.0,
    lambda_o: float = 1.0,
    lambda_s: float = 0.5,
    model_dir: str = "depth-anything/DA3MONO-LARGE",
    process_res: int = 256,
    use_symmetry: bool = True,
) -> dict:
    """
    Pre-compute all guidance tensors once before the DDIM sampling loop.

    Returns a dict that can be unpacked directly into combined_energy:
        combined_energy(sigma_hat, **compute_da3_kwargs(...))

    Shape trace:
        input_image   [H, W, 3] uint8
        visible_mask  [H, W]    uint8

        p_modal       [1, 1, H, W] float  — normalised visible mask
        depth_occ     [H, W] float32      — DA3 depth map (or None)
        M_far_bg      [1, 1, H, W] float  — binary far-bg gate (or None)
        axis_x        int | None          — symmetry axis column
    """
    H, W = input_image.shape[:2]

    # ── Visible-mask tensor ───────────────────────────────────────────────
    p_modal_np = (visible_mask > 0).astype(np.float32)             # [H, W]
    p_modal    = torch.from_numpy(p_modal_np).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    if device is not None:
        p_modal = p_modal.to(device)

    # ── DA3 depth (optional) ──────────────────────────────────────────────
    depth_occ = da3_depth(input_image, device=device, model_dir=model_dir, process_res=process_res)

    M_far_bg = None
    if depth_occ is not None:
        # Resize depth to match image resolution if needed
        if depth_occ.shape != (H, W):
            from PIL import Image as PILImage
            depth_pil = PILImage.fromarray(depth_occ).resize((W, H), PILImage.BILINEAR)
            depth_occ = np.array(depth_pil, dtype=np.float32)
        M_far_bg = compute_far_bg_mask(depth_occ, visible_mask, tau=tau, device=device)

    # ── Symmetry axis (optional) ──────────────────────────────────────────
    axis_x = detect_symmetry_axis(visible_mask) if use_symmetry else None

    return {
        "p_modal":   p_modal,
        "M_far_bg":  M_far_bg,
        "axis_x":    axis_x,
        "lambda_v":  lambda_v,
        "lambda_o":  lambda_o,
        "lambda_s":  lambda_s,
    }
