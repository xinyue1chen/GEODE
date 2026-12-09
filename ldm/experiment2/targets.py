"""Targets and boundary metrics for the controlled geometry experiment.

All morphology is defined here so the baseline, explicit-depth and DA3-feature
conditions use exactly the same supervision and evaluation protocol.
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt


def _disk(radius: int) -> np.ndarray:
    radius = max(0, int(radius))
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    return (xx * xx + yy * yy <= radius * radius)


def binary_boundary(mask: np.ndarray) -> np.ndarray:
    """One-pixel inner contour, stable for objects touching the image border."""
    mask = np.asarray(mask) > 0
    if not mask.any():
        return np.zeros_like(mask)
    return mask & ~binary_erosion(mask, structure=_disk(1), border_value=0)


def build_experiment2_targets(
    visible_mask: np.ndarray,
    amodal_mask: np.ndarray,
    *,
    bplus_band_radius: int = 3,
    bplus_tau: float = 2.5,
    sdf_delta_scale: float = 0.5,
    far_support_radius_frac: float = 0.12,
    far_visible_exclusion: int = 2,
) -> Dict[str, np.ndarray]:
    """Build the two frozen Experiment-2 targets for one instance.

    ``bplus_hard`` follows the repository's existing convention: the first
    invisible ring immediately outside Mv.  ``bplus_soft`` is an exponential
    distance ridge, but its loss domain is only a 3-pixel dilation of ∂Mv.

    The far SDF is positive inside Mo and normalized by
    ``delta = sdf_delta_scale * sqrt(|Mv|)``.  Its L1 support is the
    area-adaptive outer band ``Dilate(Mv, rho) \\ Mv``.
    """
    mv = np.asarray(visible_mask) > 0.5
    mo = np.asarray(amodal_mask) > 0.5
    # COCOA annotations should satisfy Mv subset Mo.  Enforce it so target
    # generation remains well-defined for occasional rasterization mismatch.
    mo = mo | mv

    mv_boundary = binary_boundary(mv)
    first_outer_ring = binary_dilation(mv, structure=_disk(1)) & ~mv
    bplus_hard = first_outer_ring & mo

    bplus_band = binary_dilation(mv_boundary, structure=_disk(bplus_band_radius))
    if bplus_hard.any():
        distance = distance_transform_edt(~bplus_hard).astype(np.float32)
        bplus_soft = np.exp(-distance / max(float(bplus_tau), 1e-6))
        bplus_soft *= bplus_band
    else:
        bplus_soft = np.zeros_like(mv, dtype=np.float32)

    area = max(float(mv.sum()), 1.0)
    object_scale = max(float(np.sqrt(area)), 1.0)
    delta = max(float(sdf_delta_scale) * object_scale, 1.0)
    sdf = distance_transform_edt(mo).astype(np.float32)
    sdf -= distance_transform_edt(~mo).astype(np.float32)
    far_sdf = np.clip(sdf / delta, -1.0, 1.0)

    rho = max(1, int(round(float(far_support_radius_frac) * object_scale)))
    far_support = binary_dilation(mv, structure=_disk(rho)) & ~mv

    mo_boundary = binary_boundary(mo)
    visible_neighbourhood = binary_dilation(
        mv_boundary, structure=_disk(far_visible_exclusion)
    )
    # This is the evaluation-only b^far target.  Removing the visible contour
    # neighbourhood prevents accurate b+ pixels from inflating b^far scores.
    bfar_hard = mo_boundary & ~visible_neighbourhood

    return {
        "bplus_hard": bplus_hard.astype(np.float32),
        "bplus_soft": bplus_soft.astype(np.float32),
        "bplus_band": bplus_band.astype(np.float32),
        "far_sdf": far_sdf.astype(np.float32),
        "far_support": far_support.astype(np.float32),
        "bfar_hard": bfar_hard.astype(np.float32),
        "object_scale": np.asarray(object_scale, dtype=np.float32),
    }


def tolerance_f1(
    prediction: np.ndarray,
    target: np.ndarray,
    tolerance: int = 2,
) -> float:
    """Symmetric tolerance-matched F1 for one boundary instance."""
    pred = np.asarray(prediction) > 0
    gt = np.asarray(target) > 0
    if not gt.any():
        return float("nan")
    if not pred.any():
        return 0.0
    pred_hit = pred & binary_dilation(gt, structure=_disk(tolerance))
    gt_hit = gt & binary_dilation(pred, structure=_disk(tolerance))
    precision = float(pred_hit.sum()) / max(float(pred.sum()), 1.0)
    recall = float(gt_hit.sum()) / max(float(gt.sum()), 1.0)
    return 2.0 * precision * recall / max(precision + recall, 1e-8)


def symmetric_boundary_distance(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    normalizer: float = 1.0,
) -> float:
    """Average symmetric contour distance; empty predictions receive diagonal penalty."""
    pred = np.asarray(prediction) > 0
    gt = np.asarray(target) > 0
    if not gt.any():
        return float("nan")
    norm = max(float(normalizer), 1e-6)
    if not pred.any():
        return float(np.hypot(*gt.shape)) / norm
    d_to_gt = distance_transform_edt(~gt)
    d_to_pred = distance_transform_edt(~pred)
    return 0.5 * (float(d_to_gt[pred].mean()) + float(d_to_pred[gt].mean())) / norm


def zero_level_boundary(sdf: np.ndarray) -> np.ndarray:
    """Extract the zero level set as the inner contour of ``sdf > 0``."""
    return binary_boundary(np.asarray(sdf) > 0.0)


def remove_visible_boundary(
    boundary: np.ndarray,
    visible_mask: np.ndarray,
    tolerance: int = 2,
) -> np.ndarray:
    visible_boundary = binary_boundary(visible_mask)
    overlap = binary_dilation(visible_boundary, structure=_disk(tolerance))
    return (np.asarray(boundary) > 0) & ~overlap


def occlusion_iou(
    predicted_sdf: np.ndarray,
    amodal: np.ndarray,
    visible: np.ndarray,
    epsilon: float = 0.05,
) -> float:
    """Soft-binarized IoU on the occluded region Mo \\ Mv."""
    sdf = np.asarray(predicted_sdf, dtype=np.float32)
    scaled = np.clip(sdf / max(float(epsilon), 1e-6), -30.0, 30.0)
    pred_occ = (1.0 / (1.0 + np.exp(-scaled))) * ~(np.asarray(visible) > 0.5)
    gt_occ = ((np.asarray(amodal) > 0.5) & ~(np.asarray(visible) > 0.5)).astype(np.float32)
    intersection = float((pred_occ * gt_occ).sum())
    union = float((pred_occ + gt_occ - pred_occ * gt_occ).sum())
    if union <= 0.0:
        return 1.0
    return intersection / union


def best_f1_threshold(
    probabilities: Iterable[np.ndarray],
    targets: Iterable[np.ndarray],
    bands: Iterable[np.ndarray],
    thresholds: Iterable[float],
    tolerance: int = 2,
) -> Tuple[float, Dict[float, float]]:
    """Select one validation threshold using macro per-instance F1."""
    probs = list(probabilities)
    gts = list(targets)
    domains = list(bands)
    scores: Dict[float, float] = {}
    for threshold in thresholds:
        values = [
            tolerance_f1((p >= threshold) & (band > 0), gt, tolerance=tolerance)
            for p, gt, band in zip(probs, gts, domains)
        ]
        finite = [value for value in values if np.isfinite(value)]
        scores[float(threshold)] = float(np.mean(finite)) if finite else float("nan")
    valid = [(score, -threshold, threshold) for threshold, score in scores.items() if np.isfinite(score)]
    if not valid:
        return 0.5, scores
    # On ties prefer the smaller threshold deterministically.
    return max(valid)[2], scores
