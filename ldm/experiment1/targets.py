"""GT oracle encodings and completion metrics for Experiment 1."""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
from scipy.ndimage import distance_transform_edt, zoom

from ldm.experiment2.targets import binary_boundary, build_experiment2_targets


# Paper-wide definition at the 256 x 256 analysis/evaluation resolution.
POSITIVE_BOUNDARY_RADIUS_PX = 4.0


def _coarsen(field: np.ndarray, factor: int) -> np.ndarray:
    """Bilinear down/up sampling used to remove pixel-accurate oracle contours."""
    field = np.asarray(field, dtype=np.float32)
    factor = max(1, int(factor))
    if factor == 1:
        return field
    height, width = field.shape
    coarse_h, coarse_w = max(1, round(height / factor)), max(1, round(width / factor))
    coarse = zoom(field, (coarse_h / height, coarse_w / width), order=1, prefilter=False)
    restored = zoom(coarse, (height / coarse.shape[0], width / coarse.shape[1]), order=1, prefilter=False)
    # scipy rounding can differ by one pixel for unusual input sizes.
    output = np.zeros_like(field)
    copy_h, copy_w = min(height, restored.shape[0]), min(width, restored.shape[1])
    output[:copy_h, :copy_w] = restored[:copy_h, :copy_w]
    if copy_h < height:
        output[copy_h:] = output[copy_h - 1 : copy_h]
    if copy_w < width:
        output[:, copy_w:] = output[:, copy_w - 1 : copy_w]
    return np.clip(output, 0.0, 1.0)


def build_experiment1_targets(
    visible_mask: np.ndarray,
    amodal_mask: np.ndarray,
    *,
    bplus_band_radius: int = 3,
    bplus_tau: float = 2.5,
    bfar_truncation_px: float = 8.0,
    bfar_coarsen_factor: int = 8,
    far_visible_exclusion: int = 2,
) -> Dict[str, np.ndarray]:
    """Build completion target and the two deliberately restricted GT oracles.

    ``oracle_bplus`` is the soft local boundary target from Experiment 2.
    ``oracle_bfar`` is an unsigned, truncated boundary-proximity field.  It is
    spatially coarsened before use, so it cannot be thresholded into the exact
    amodal target as a signed SDF could.  It remains a *far-boundary oracle*,
    not a claim of information-theoretically direction-free range.
    """
    mv = np.asarray(visible_mask) > 0.5
    mo = (np.asarray(amodal_mask) > 0.5) | mv
    shared = build_experiment2_targets(
        mv,
        mo,
        bplus_band_radius=bplus_band_radius,
        bplus_tau=bplus_tau,
        far_visible_exclusion=far_visible_exclusion,
    )
    bfar = shared["bfar_hard"] > 0.5
    if bfar.any():
        distance = distance_transform_edt(~bfar).astype(np.float32)
        oracle_bfar = 1.0 - np.clip(distance / max(float(bfar_truncation_px), 1e-6), 0.0, 1.0)
        oracle_bfar = _coarsen(oracle_bfar, bfar_coarsen_factor)
    else:
        oracle_bfar = np.zeros_like(mv, dtype=np.float32)
    hidden = mo & ~mv
    return {
        "amodal_mask": mo.astype(np.float32),
        "hidden_mask": hidden.astype(np.float32),
        "oracle_bplus": shared["bplus_soft"].astype(np.float32),
        "oracle_bfar": oracle_bfar.astype(np.float32),
    }


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator > 0 else float("nan")


def _directional_false_expansion_support(
    visible: np.ndarray, amodal: np.ndarray
) -> np.ndarray:
    """Mark pixels whose nearest visible-contour pixel belongs to b-.

    The paper defines b+ as visible-contour pixels within four pixels of the
    hidden region (at 256 x 256), and b- as the remainder of the visible
    contour.  The returned map assigns every image pixel to its nearest
    visible-contour pixel and is True exactly when that contour pixel is in
    b-.  SciPy resolves equidistant ties deterministically through its EDT
    implementation.
    """
    mv = np.asarray(visible) > 0.5
    mo = (np.asarray(amodal) > 0.5) | mv
    visible_contour = binary_boundary(mv)
    if not visible_contour.any():
        return np.zeros_like(mv, dtype=bool)
    hidden = mo & ~mv
    touches_hidden = (
        distance_transform_edt(~hidden) <= POSITIVE_BOUNDARY_RADIUS_PX
        if hidden.any()
        else np.zeros_like(mv)
    )
    bplus = visible_contour & touches_hidden
    bminus = visible_contour & ~bplus
    if not bminus.any():
        return np.zeros_like(mv, dtype=bool)
    _, indices = distance_transform_edt(~visible_contour, return_indices=True)
    return bminus[indices[0], indices[1]]


def _directional_false_expansion_counts(
    prediction: np.ndarray,
    amodal: np.ndarray,
    nearest_bminus: np.ndarray,
) -> tuple[int, int]:
    """Return (false pixels attributed to b-, all false-expansion pixels)."""
    pred = np.asarray(prediction) > 0.5
    mo = np.asarray(amodal) > 0.5
    false_expansion = pred & ~mo
    return int((false_expansion & nearest_bminus).sum()), int(false_expansion.sum())


def completion_metrics(
    prediction: np.ndarray,
    amodal: np.ndarray,
    visible: np.ndarray,
    *,
    fer_radius: int = 8,
    fer_delta: float = 1.0,
) -> Dict[str, float]:
    """Per-instance metrics matching the repository's COCOA definitions.

    ``ferneg`` is the legacy NB-FER occupancy rate on ``Rneg``.
    ``ferneg_direction`` implements the paper definition: among all predicted
    false-expansion pixels, the fraction whose nearest visible-contour pixel
    lies in b-.  OccRecall and OccIoU operate on the hidden region;
    AmodalIoU operates on the full mask.  Raw counts are returned so callers
    can report both macro and micro aggregation.
    """
    mv = np.asarray(visible) > 0.5
    mo = (np.asarray(amodal) > 0.5) | mv
    pred = (np.asarray(prediction) > 0.5) | mv
    gt_hidden = mo & ~mv
    pred_hidden = pred & ~mv

    occ_inter = int((pred_hidden & gt_hidden).sum())
    occ_union = int((pred_hidden | gt_hidden).sum())
    gt_hidden_px = int(gt_hidden.sum())
    amodal_inter = int((pred & mo).sum())
    amodal_union = int((pred | mo).sum())

    # Same NB-FER region as scripts/eval_coco_amodal.py, using exact EDT.
    dt_neg = distance_transform_edt(~mo)
    dt_pos = distance_transform_edt(~mv)
    rneg = (~mo) & (dt_neg <= int(fer_radius)) & ((dt_neg + float(fer_delta)) < dt_pos)
    rneg_px = int(rneg.sum())
    pred_in_rneg_px = int((pred & rneg).sum())
    nearest_bminus = _directional_false_expansion_support(mv, mo)
    false_nearest_bminus_px, false_expansion_px = _directional_false_expansion_counts(
        pred, mo, nearest_bminus
    )
    return {
        "occ_recall": _safe_ratio(occ_inter, gt_hidden_px),
        "occ_iou": _safe_ratio(occ_inter, occ_union),
        "amodal_iou": _safe_ratio(amodal_inter, amodal_union),
        "ferneg": _safe_ratio(pred_in_rneg_px, rneg_px),
        "ferneg_direction": (
            float(false_nearest_bminus_px) / false_expansion_px
            if false_expansion_px > 0 else 0.0
        ),
        "occ_inter": float(occ_inter),
        "occ_union": float(occ_union),
        "gt_hidden_px": float(gt_hidden_px),
        "amodal_inter": float(amodal_inter),
        "amodal_union": float(amodal_union),
        "pred_in_rneg_px": float(pred_in_rneg_px),
        "rneg_px": float(rneg_px),
        "false_nearest_bminus_px": float(false_nearest_bminus_px),
        "false_expansion_px": float(false_expansion_px),
    }


def completion_metrics_sweep(
    probability: np.ndarray,
    thresholds: Iterable[float],
    amodal: np.ndarray,
    visible: np.ndarray,
    *,
    fer_radius: int = 8,
    fer_delta: float = 1.0,
) -> Dict[float, Dict[str, float]]:
    """Evaluate many thresholds while computing the GT geometry only once."""
    mv = np.asarray(visible) > 0.5
    mo = (np.asarray(amodal) > 0.5) | mv
    prob = np.asarray(probability, dtype=np.float32)
    gt_hidden = mo & ~mv
    gt_hidden_px = int(gt_hidden.sum())
    dt_neg = distance_transform_edt(~mo)
    dt_pos = distance_transform_edt(~mv)
    rneg = (~mo) & (dt_neg <= int(fer_radius)) & ((dt_neg + float(fer_delta)) < dt_pos)
    rneg_px = int(rneg.sum())
    nearest_bminus = _directional_false_expansion_support(mv, mo)

    output: Dict[float, Dict[str, float]] = {}
    for threshold in thresholds:
        threshold = float(threshold)
        pred = (prob >= threshold) | mv
        pred_hidden = pred & ~mv
        occ_inter = int((pred_hidden & gt_hidden).sum())
        occ_union = int((pred_hidden | gt_hidden).sum())
        amodal_inter = int((pred & mo).sum())
        amodal_union = int((pred | mo).sum())
        pred_in_rneg_px = int((pred & rneg).sum())
        false_nearest_bminus_px, false_expansion_px = _directional_false_expansion_counts(
            pred, mo, nearest_bminus
        )
        output[threshold] = {
            "occ_recall": _safe_ratio(occ_inter, gt_hidden_px),
            "occ_iou": _safe_ratio(occ_inter, occ_union),
            "amodal_iou": _safe_ratio(amodal_inter, amodal_union),
            "ferneg": _safe_ratio(pred_in_rneg_px, rneg_px),
            "ferneg_direction": (
                float(false_nearest_bminus_px) / false_expansion_px
                if false_expansion_px > 0 else 0.0
            ),
            "occ_inter": float(occ_inter),
            "occ_union": float(occ_union),
            "gt_hidden_px": float(gt_hidden_px),
            "amodal_inter": float(amodal_inter),
            "amodal_union": float(amodal_union),
            "pred_in_rneg_px": float(pred_in_rneg_px),
            "rneg_px": float(rneg_px),
            "false_nearest_bminus_px": float(false_nearest_bminus_px),
            "false_expansion_px": float(false_expansion_px),
        }
    return output
