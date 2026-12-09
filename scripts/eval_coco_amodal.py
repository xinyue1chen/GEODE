#!/usr/bin/env python3
"""
Evaluate DisentangledLatentDiffusion on COCO-A (COCOA) amodal segmentation.

The model outputs sigma_hat (amodal mask) directly from the z_sigma channel —
no RGB thresholding needed.

Metrics reported (micro = sum_i(inter_i)/sum_i(union_i), macro = mean per-instance IoU):
  amodal_miou_micro / _macro    : prediction vs full amodal GT mask
  invisible_miou_micro / _macro : prediction vs invisible region only (amodal & ~visible)
                                  ← this is the key metric; same as training monitor
  visible_miou_micro / _macro   : prediction vs visible region (sanity check)

Usage (single GPU):
    python scripts/eval_coco_amodal.py \\
        --annotation_json /path/to/COCO_amodal_test2014.json \\
        --image_root      /path/to/coco/images/test2014 \\
        --ckpt            /path/to/last.ckpt \\
        --config          configs/disentangled.yaml

Usage (multi-GPU):
    python scripts/eval_coco_amodal.py ... --gpus 0,1,2,3

COCOA annotation format:
    One annotation dict per image; instances in ann["regions"].
    regions[i]["segmentation"]  : amodal mask (polygon or RLE)
    regions[i]["visible_mask"]  : visible mask RLE (absent = fully visible)
    regions[i]["invisible_mask"]: invisible mask RLE (optional; fallback = amodal & ~visible)
"""

import argparse
import csv
import json
import os
import queue
import sys
import traceback
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.multiprocessing as mp
from omegaconf import OmegaConf

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_CODE_ROOT = os.path.dirname(_SCRIPT_DIR)
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)

from scripts.sample_disentangled import (
    infer_with_model, infer_with_model_pix2gestalt, load_model_from_config,
)

try:
    from pycocotools import mask as mask_utils
except ImportError as exc:
    raise ImportError("pip install pycocotools") from exc


# ---------------------------------------------------------------------------
# COCOA mask helpers
# ---------------------------------------------------------------------------

def polygons_to_mask(segmentation, height: int, width: int) -> Optional[np.ndarray]:
    if segmentation is None:
        return None
    if isinstance(segmentation, dict):
        m = mask_utils.decode(segmentation)
    elif isinstance(segmentation, list):
        if len(segmentation) == 0:
            return None
        if all(isinstance(x, (int, float)) for x in segmentation):
            segmentation = [segmentation]
        rles = mask_utils.frPyObjects(segmentation, height, width)
        m = mask_utils.decode(mask_utils.merge(rles))
    else:
        return None
    if m.ndim == 3:
        m = m[:, :, 0]
    return m.astype(np.uint8)


def get_visible_mask(region: dict, height: int, width: int) -> Optional[np.ndarray]:
    """Visible mask; falls back to amodal segmentation when fully visible."""
    if "visible_mask" in region and region["visible_mask"] is not None:
        return polygons_to_mask(region["visible_mask"], height, width)
    return polygons_to_mask(region.get("segmentation"), height, width)


def get_invisible_mask(
    region: dict,
    height: int,
    width: int,
    amodal_mask: np.ndarray,
    visible_mask: np.ndarray,
) -> np.ndarray:
    """Invisible mask = amodal & ~visible. Uses stored field when available."""
    if "invisible_mask" in region and region["invisible_mask"] is not None:
        inv = polygons_to_mask(region["invisible_mask"], height, width)
        if inv is not None:
            return inv.astype(np.uint8)
    if amodal_mask is None or visible_mask is None:
        return np.zeros((height, width), dtype=np.uint8)
    return np.logical_and(amodal_mask.astype(bool), ~visible_mask.astype(bool)).astype(np.uint8)


def load_cocoa(annotation_json: str) -> Tuple[Dict[int, dict], List[dict]]:
    with open(annotation_json) as f:
        data = json.load(f)
    images_by_id = {img["id"]: img for img in data.get("images", [])}
    return images_by_id, data.get("annotations", [])


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def majority_vote(masks: List[np.ndarray]) -> np.ndarray:
    return (np.stack(masks, 0).astype(np.float32).mean(0) >= 0.5).astype(np.uint8)


def mask_from_rgb_completion(
    rgb: np.ndarray,
    visible_mask: np.ndarray,
    threshold: int = 250,
) -> np.ndarray:
    """Extract amodal mask from generated RGB by thresholding non-white pixels."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, pred_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    return (pred_mask > 0) | visible_mask.astype(bool)


def crf_refine(
    prob: np.ndarray,
    image_rgb: np.ndarray,
    iters: int = 5,
    gaussian_sxy: float = 3.0,
    gaussian_compat: float = 3.0,
    bilateral_sxy: float = 60.0,
    bilateral_srgb: float = 5.0,
    bilateral_compat: float = 10.0,
) -> np.ndarray:
    """Refine a foreground-probability map with a fully-connected DenseCRF.

    prob:      [H, W] float32 in [0,1], model foreground probability.
    image_rgb: [H, W, 3] uint8, same resolution as prob (used for the
               bilateral/appearance term so mask edges snap to image edges).
    Returns a refined [H, W] float32 probability map in [0,1].
    """
    import pydensecrf.densecrf as dcrf
    from pydensecrf.utils import unary_from_softmax

    h, w = prob.shape
    prob = np.clip(prob.astype(np.float32), 1e-4, 1.0 - 1e-4)
    softmax = np.stack([1.0 - prob, prob], axis=0)  # [2, H, W]
    unary = unary_from_softmax(softmax)

    d = dcrf.DenseCRF2D(w, h, 2)
    d.setUnaryEnergy(unary)
    d.addPairwiseGaussian(sxy=gaussian_sxy, compat=gaussian_compat)
    d.addPairwiseBilateral(
        sxy=bilateral_sxy,
        srgb=bilateral_srgb,
        rgbim=np.ascontiguousarray(image_rgb),
        compat=bilateral_compat,
    )
    q = np.array(d.inference(iters)).reshape(2, h, w)
    return q[1].astype(np.float32)


def _iou(pred: np.ndarray, gt: np.ndarray) -> Tuple[int, int, float]:
    inter = int(np.logical_and(pred.astype(bool), gt.astype(bool)).sum())
    union = int(np.logical_or(pred.astype(bool),  gt.astype(bool)).sum())
    iou   = float(inter) / float(union) if union > 0 else float("nan")
    return inter, union, iou


BND_BAND_KS = (3, 5, 10)  # boundary band radii to report simultaneously
BOUNDARY_F_TOL = 2


def _dice(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)
    denom = int(pred_b.sum()) + int(gt_b.sum())
    if denom == 0:
        return float("nan")
    return 2.0 * int(np.logical_and(pred_b, gt_b).sum()) / float(denom)


def _mask_boundary(mask: np.ndarray) -> np.ndarray:
    mask_u8 = (mask > 0).astype(np.uint8)
    if mask_u8.sum() == 0:
        return np.zeros_like(mask_u8, dtype=bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    eroded = cv2.erode(mask_u8, kernel, iterations=1)
    return (mask_u8.astype(bool) & ~eroded.astype(bool))


def _boundary_f1(pred: np.ndarray, gt: np.ndarray, tolerance_px: int = BOUNDARY_F_TOL) -> float:
    pred_bnd = _mask_boundary(pred)
    gt_bnd = _mask_boundary(gt)
    pred_count = int(pred_bnd.sum())
    gt_count = int(gt_bnd.sum())
    if pred_count == 0 and gt_count == 0:
        return float("nan")
    if pred_count == 0 or gt_count == 0:
        return 0.0
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * tolerance_px + 1, 2 * tolerance_px + 1)
    )
    pred_dil = cv2.dilate(pred_bnd.astype(np.uint8), kernel).astype(bool)
    gt_dil = cv2.dilate(gt_bnd.astype(np.uint8), kernel).astype(bool)
    precision = int((pred_bnd & gt_dil).sum()) / float(pred_count)
    recall = int((gt_bnd & pred_dil).sum()) / float(gt_count)
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _ssim_map(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    kernel = (11, 11)
    sigma = 1.5
    mu_x = cv2.GaussianBlur(x, kernel, sigma)
    mu_y = cv2.GaussianBlur(y, kernel, sigma)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sig_x2 = cv2.GaussianBlur(x * x, kernel, sigma) - mu_x2
    sig_y2 = cv2.GaussianBlur(y * y, kernel, sigma) - mu_y2
    sig_xy = cv2.GaussianBlur(x * y, kernel, sigma) - mu_xy
    return ((2 * mu_xy + c1) * (2 * sig_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    )


def _ssim_metric(pred: np.ndarray, gt: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    vals = []
    for c in range(pred.shape[2]):
        smap = _ssim_map(pred[:, :, c], gt[:, :, c])
        if mask is not None:
            m = mask.astype(bool)
            if m.sum() == 0:
                return float("nan")
            vals.append(float(smap[m].mean()))
        else:
            vals.append(float(smap.mean()))
    return float(np.mean(vals))


def _rgb_metrics(pred_rgb: np.ndarray, gt_rgb: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    pred = pred_rgb.astype(np.float32) / 255.0
    gt = gt_rgb.astype(np.float32) / 255.0
    if mask is not None:
        m = mask.astype(bool)
        if m.sum() == 0:
            return {"l1": float("nan"), "psnr": float("nan"), "ssim": float("nan")}
        diff = pred[m] - gt[m]
    else:
        diff = pred - gt
    l1 = float(np.abs(diff).mean())
    mse = float(np.mean(diff ** 2))
    psnr = float(-10.0 * np.log10(max(mse, 1e-12)))
    ssim = _ssim_metric(pred, gt, mask=mask)
    return {"l1": l1, "psnr": psnr, "ssim": ssim}


def _empty_rgb_acc() -> Dict[str, Any]:
    return {
        "visible_l1_sum": 0.0, "visible_psnr_sum": 0.0, "visible_ssim_sum": 0.0,
        "visible_count": 0,
        "l1_sum": 0.0, "psnr_sum": 0.0, "ssim_sum": 0.0, "lpips_sum": 0.0,
        "target_count": 0, "lpips_count": 0,
    }


def _rgb_acc_update(acc: Dict[str, Any], metrics: Dict[str, float], prefix: str = "") -> None:
    l1 = metrics.get("l1", float("nan"))
    psnr = metrics.get("psnr", float("nan"))
    ssim = metrics.get("ssim", float("nan"))
    lp = metrics.get("lpips", float("nan"))
    if np.isfinite(l1) and np.isfinite(psnr) and np.isfinite(ssim):
        if prefix == "visible_":
            acc["visible_l1_sum"] += l1
            acc["visible_psnr_sum"] += psnr
            acc["visible_ssim_sum"] += ssim
            acc["visible_count"] += 1
        else:
            acc["l1_sum"] += l1
            acc["psnr_sum"] += psnr
            acc["ssim_sum"] += ssim
            acc["target_count"] += 1
    if prefix == "" and np.isfinite(lp):
        acc["lpips_sum"] += lp
        acc["lpips_count"] += 1


def _rgb_acc_mean(acc: Dict[str, Any], key: str) -> float:
    if key.startswith("visible_"):
        count = acc.get("visible_count", 0)
        total = acc.get(f"{key}_sum", 0.0)
    elif key == "lpips":
        count = acc.get("lpips_count", 0)
        total = acc.get("lpips_sum", 0.0)
    else:
        count = acc.get("target_count", 0)
        total = acc.get(f"{key}_sum", 0.0)
    return total / count if count > 0 else float("nan")


def _write_image_metric_pair(
    root: str,
    mode: str,
    name: str,
    pred_rgb: np.ndarray,
    gt_rgb: np.ndarray,
) -> None:
    gen_dir = os.path.join(root, mode, "generated")
    ref_dir = os.path.join(root, mode, "reference")
    os.makedirs(gen_dir, exist_ok=True)
    os.makedirs(ref_dir, exist_ok=True)
    cv2.imwrite(os.path.join(gen_dir, name), cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(ref_dir, name), cv2.cvtColor(gt_rgb, cv2.COLOR_RGB2BGR))


def _resolve_rgb_target(rgb_target_root: str, file_name: str) -> Optional[str]:
    if not rgb_target_root:
        return None
    candidates = [
        os.path.join(rgb_target_root, file_name),
        os.path.join(rgb_target_root, os.path.basename(file_name)),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _lpips_metric(lpips_model, pred_rgb: np.ndarray, gt_rgb: np.ndarray, device: torch.device) -> float:
    if lpips_model is None:
        return float("nan")
    pred = torch.from_numpy(pred_rgb).float().permute(2, 0, 1).unsqueeze(0) / 127.5 - 1.0
    gt = torch.from_numpy(gt_rgb).float().permute(2, 0, 1).unsqueeze(0) / 127.5 - 1.0
    with torch.no_grad():
        return float(lpips_model(pred.to(device), gt.to(device)).item())


def _boundary_analysis_multi(
    visible_mask: np.ndarray,    # [H, W] uint8/bool
    amodal_mask: np.ndarray,     # [H, W] uint8/bool
    invisible_mask: np.ndarray,  # [H, W] uint8/bool
    pred_mask: np.ndarray,       # [H, W] uint8/bool
) -> dict:
    """
    Compute boundary-localized expansion metrics for all k in BND_BAND_KS.

    For each k, dilate the visible mask by k pixels; the resulting ring
    (outside visible) is the boundary band, split into:
      B_pos = band ∩ invisible_mask   — correct-expansion zone (occluded side)
      B_neg = band ∩ ~amodal_mask     — false-expansion zone  (background side)

    Reuses the bool masks across k values; only the kernel varies.
    Returns flat dict with keys like band_pos_px_k3, band_neg_fp_px_k5, etc.
    """
    vis_u8 = visible_mask.astype(np.uint8)
    vis_b  = vis_u8.astype(bool)
    pred_b = pred_mask.astype(bool)
    inv_b  = invisible_mask.astype(bool)
    amod_b = amodal_mask.astype(bool)

    result = {}
    for k in BND_BAND_KS:
        kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        dilated = cv2.dilate(vis_u8, kernel).astype(bool)
        band    = dilated & ~vis_b
        band_pos = band & inv_b
        band_neg = band & ~amod_b
        result[f"band_pos_px_k{k}"]     = int(band_pos.sum())
        result[f"band_neg_px_k{k}"]     = int(band_neg.sum())
        result[f"band_pos_hit_px_k{k}"] = int((pred_b & band_pos).sum())
        result[f"band_neg_fp_px_k{k}"]  = int((pred_b & band_neg).sum())
    return result


def _nbfer_key(r: int, delta: float) -> str:
    d_str = f"{delta:g}".replace(".", "p")
    return f"r{r}_d{d_str}"


def _nb_fer_sweep(
    pred_mask: np.ndarray,
    amodal_mask: np.ndarray,
    visible_mask: np.ndarray,
    r_values,
    delta_values,
) -> Dict:
    """
    Rneg_r_δ = {p | p ∉ Ma,  d(p,Bneg) ≤ r,  d(p,Bneg)+δ < d(p,Bpos)}
      Bneg: nearest-amodal-boundary direction  (d = dist to nearest Ma pixel)
      Bpos: nearest-visible-boundary direction  (d = dist to nearest Mv pixel)
    Returns {(r, delta): {"rneg_px": int, "pred_in_rneg_px": int}}
    NB-FER = pred_in_rneg_px / (rneg_px + ε)
    """
    ma = (amodal_mask > 0).astype(np.uint8)
    mv = (visible_mask > 0).astype(np.uint8)
    dt_neg = cv2.distanceTransform(1 - ma, cv2.DIST_L2, 5)
    dt_pos = cv2.distanceTransform(1 - mv, cv2.DIST_L2, 5)
    outside_ma = ~ma.astype(bool)
    pred_b = (pred_mask > 0)
    result = {}
    for delta in delta_values:
        separated = (dt_neg + delta) < dt_pos
        for r in r_values:
            rneg_r = outside_ma & (dt_neg <= r) & separated
            result[(r, delta)] = {
                "rneg_px":         int(rneg_r.sum()),
                "pred_in_rneg_px": int((pred_b & rneg_r).sum()),
            }
    return result


def _empty_acc() -> Dict[str, Any]:
    acc = dict(
        inter=0, union=0, iou_sum=0.0, dice_sum=0.0, boundary_f_sum=0.0, count=0,
        # FP-outside: predicted hidden pixels falling outside GT invisible
        fp_outside_px=0, pred_hidden_px=0,
        fp_outside_rate_sum=0.0, fp_outside_count=0,
        # Under-prediction: GT invisible pixels missed by the model
        fn_hidden_px=0, gt_inv_px=0,
        underpred_rate_sum=0.0, underpred_count=0,
    )
    # Boundary analysis for each k in BND_BAND_KS
    for k in BND_BAND_KS:
        acc[f"band_pos_px_k{k}"]     = 0
        acc[f"band_neg_px_k{k}"]     = 0
        acc[f"band_pos_hit_px_k{k}"] = 0
        acc[f"band_neg_fp_px_k{k}"]  = 0
    return acc


def _acc_update(acc: Dict[str, Any], inter: int, union: int, dice: float = float("nan"), boundary_f: float = float("nan")) -> None:
    if union == 0:
        return
    acc["inter"]   += inter
    acc["union"]   += union
    acc["iou_sum"] += float(inter) / float(union)
    if np.isfinite(dice):
        acc["dice_sum"] += float(dice)
    if np.isfinite(boundary_f):
        acc["boundary_f_sum"] += float(boundary_f)
    acc["count"]   += 1


def _acc_micro(acc: Dict[str, Any]) -> float:
    return acc["inter"] / acc["union"] if acc["union"] > 0 else 0.0


def _acc_macro(acc: Dict[str, Any]) -> float:
    return acc["iou_sum"] / acc["count"] if acc["count"] > 0 else 0.0


def _acc_dice(acc: Dict[str, Any]) -> float:
    return acc["dice_sum"] / acc["count"] if acc["count"] > 0 else 0.0


def _acc_boundary_f(acc: Dict[str, Any]) -> float:
    return acc["boundary_f_sum"] / acc["count"] if acc["count"] > 0 else 0.0


# ── Occlusion-ratio binning ────────────────────────────────────────────────
# ratio = GT invisible area / GT amodal area; edges split [0,1] into len+1 bins.

def _parse_occ_edges(spec: str) -> List[float]:
    edges = sorted(float(x) for x in spec.split(",") if x.strip())
    if any(e <= 0.0 or e >= 1.0 for e in edges):
        raise ValueError(f"--occ_bins edges must be in (0,1), got {edges}")
    return edges


def _occ_bin_labels(edges: List[float]) -> List[str]:
    bounds = [0.0] + list(edges) + [1.0]
    return [f"[{lo:.2f},{hi:.2f})" if hi < 1.0 else f"[{lo:.2f},1.00]"
            for lo, hi in zip(bounds[:-1], bounds[1:])]


def _occ_bin_index(ratio: float, edges: List[float]) -> int:
    return int(np.digitize(ratio, edges))


def _empty_occ_accs(n_bins: int) -> List[Dict[str, Any]]:
    return [{"amodal": _empty_acc(), "invisible": _empty_acc()} for _ in range(n_bins)]


def _aggregate_masks(
    masks_orig: List[np.ndarray],
    aggregation: str,
    amodal_mask: np.ndarray,
) -> np.ndarray:
    """vote/best/first aggregation over per-sample binary masks at original res."""
    if aggregation == "vote" and len(masks_orig) > 1:
        return majority_vote(masks_orig)
    if aggregation == "best":
        scores = [_iou(pm, amodal_mask)[2] for pm in masks_orig]
        return masks_orig[int(np.nanargmax(scores))]
    return masks_orig[0]


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_eval_worker(
    rank: int,
    world_size: int,
    gpu_ids: List[int],
    args: argparse.Namespace,
    result_queue: mp.Queue,
) -> None:
    eval_modes = ["no_ema", "ema"] if args.eval_mode == "both" else [args.eval_mode]
    nb_fer_rs     = tuple(int(x.strip())   for x in args.nbfer_r_list.split(",")     if x.strip())
    nb_fer_deltas = tuple(float(x.strip()) for x in args.nbfer_delta_list.split(",") if x.strip())
    occ_edges  = _parse_occ_edges(args.occ_bins)
    n_occ_bins = len(occ_edges) + 1
    report_sigma = bool(args.report_sigma_mask) and args.seg_unet_input_mode != "seg-first"
    # RGB-threshold side report: white-background threshold mask read off the
    # same completions the main mask comes from (no extra sampling). Pointless
    # when --mask_from_rgb already IS that mask, and impossible in seg-first
    # (no completion is sampled) or for pix2gestalt (main mask already RGB).
    report_rgbthr = (
        bool(args.report_rgb_mask)
        and args.model_type != "pix2gestalt"
        and not args.mask_from_rgb
        and args.seg_unet_input_mode != "seg-first"
    )
    rgbthr_sweep_thresholds: List[float] = list(args.rgb_mask_thresholds) if report_rgbthr else []
    # Union-with-visible side report: pred ∪ Mv (Mv is a model input, so the
    # union is a legitimate post-process). invisible IoU is invariant to it and
    # visible IoU becomes trivially 1.0, so only amodal is accumulated.
    report_orvis = bool(args.report_or_visible)

    # Per-mode metric accumulators
    mode_accs: Dict[str, Dict[str, Any]] = {
        m: {"amodal": _empty_acc(), "invisible": _empty_acc(), "visible": _empty_acc(),
            "rgb": _empty_rgb_acc(),
            "processed": 0, "skipped": 0, "skipped_no_visible": 0}
        for m in eval_modes
    }

    # Occlusion-ratio-binned accumulators (main mask) and sigma-latent-mask
    # accumulators (overall + binned) for the completion-first justification.
    occ_accs:       Dict[str, List[Dict[str, Any]]] = {m: _empty_occ_accs(n_occ_bins) for m in eval_modes}
    sigma_accs:     Dict[str, Dict[str, Any]] = {
        m: {"amodal": _empty_acc(), "invisible": _empty_acc(), "visible": _empty_acc()}
        for m in eval_modes
    }
    sigma_occ_accs: Dict[str, List[Dict[str, Any]]] = {m: _empty_occ_accs(n_occ_bins) for m in eval_modes}

    # RGB-threshold mask accumulators (overall + occ-binned + threshold sweep)
    rgbthr_accs: Dict[str, Dict[str, Any]] = {
        m: {"amodal": _empty_acc(), "invisible": _empty_acc(), "visible": _empty_acc()}
        for m in eval_modes
    }
    rgbthr_occ_accs: Dict[str, List[Dict[str, Any]]] = {m: _empty_occ_accs(n_occ_bins) for m in eval_modes}
    rgbthr_thr_accs: Dict[str, Dict[float, Dict[str, Any]]] = {
        m: {
            thr: {"amodal": _empty_acc(), "invisible": _empty_acc(), "visible": _empty_acc()}
            for thr in rgbthr_sweep_thresholds
        }
        for m in eval_modes
    }

    # Union-with-visible accumulators (amodal only; see report_orvis above)
    orvis_accs: Dict[str, Dict[str, Any]] = {
        m: {"amodal": _empty_acc()} for m in eval_modes
    }
    sigma_orvis_accs: Dict[str, Dict[str, Any]] = {
        m: {"amodal": _empty_acc()} for m in eval_modes
    }

    # Per-threshold accumulators for sweep (only amodal/invisible/visible IoU)
    if args.mask_from_rgb:
        sweep_thresholds: List[float] = list(args.rgb_mask_thresholds)
    else:
        # rgb_mask_thresholds belong to the rgbthr side report when
        # --report_rgb_mask is set; don't reuse them as probability thresholds.
        sweep_thresholds = list(
            args.model_mask_thresholds
            or ([] if args.report_rgb_mask else args.rgb_mask_thresholds)
        )
    thr_accs: Dict[str, Dict[int, Dict[str, Any]]] = {
        m: {
            thr: {"amodal": _empty_acc(), "invisible": _empty_acc(), "visible": _empty_acc()}
            for thr in sweep_thresholds
        }
        for m in eval_modes
    }

    result: Dict[str, Any] = {
        "rank": rank,
        "mode_accs": mode_accs,
        "thr_accs": thr_accs,
        "occ_accs": occ_accs,
        "sigma_accs": sigma_accs,
        "sigma_occ_accs": sigma_occ_accs,
        "rgbthr_accs": rgbthr_accs,
        "rgbthr_occ_accs": rgbthr_occ_accs,
        "rgbthr_thr_accs": rgbthr_thr_accs,
        "orvis_accs": orvis_accs,
        "sigma_orvis_accs": sigma_orvis_accs,
        "status": "ok",
        "error": "",
        "traceback": "",
    }

    csv_file = None
    try:
        device = None
        model = None
        lpips_model = None
        if not args.debug_alignment_only:
            device = (
                torch.device(f"cuda:{gpu_ids[rank]}")
                if args.device.startswith("cuda")
                else torch.device(args.device)
            )
            if args.device.startswith("cuda"):
                torch.cuda.set_device(device)

            config = OmegaConf.load(args.config)
            if getattr(args, "config_overrides", None):
                config = OmegaConf.merge(config, OmegaConf.from_dotlist(args.config_overrides))
            if args.da3_zero_uncond_geom:
                config.model.params.da3_zero_uncond_geom = True
            model = load_model_from_config(config, args.ckpt, device=device, verbose=True)
            model.eval()
            if args.seg_unet_input_mode == "ddim-latent":
                # The eval completion is sampled by sample_disentangled using the
                # CLI --ddim_steps / --guidance_scale / --ddim_eta, NOT the
                # model's segmentation_unet_ddim_* (those drive training only).
                # ddim-latent's whole premise is train==infer, so these three
                # MUST equal SEG_UNET_DDIM_STEPS / _GUIDANCE_SCALE / _ETA used at
                # training time.
                print(
                    f"[eval] ddim-latent completion sampler (from CLI): "
                    f"ddim_steps={args.ddim_steps} guidance={args.guidance_scale} "
                    f"eta={args.ddim_eta} — these MUST match training's "
                    f"SEG_UNET_DDIM_STEPS/_GUIDANCE_SCALE/_ETA."
                )
            if args.compute_lpips:
                try:
                    import lpips
                    lpips_model = lpips.LPIPS(net=args.lpips_net).to(device).eval()
                except Exception as exc:
                    if rank == 0:
                        print(f"[warn] LPIPS unavailable; continuing without LPIPS: {exc}")

        images_by_id, annotations = load_cocoa(args.annotation_json)

        all_indices = list(range(args.start_index, len(annotations)))
        if args.limit > 0:
            all_indices = all_indices[: args.limit]
        my_indices = all_indices[rank::world_size]

        # Per-instance CSV writer (rank-sharded, primary mode only)
        csv_writer = None
        if args.sample_metrics_csv:
            csv_path = _shard_csv_path(args.sample_metrics_csv, rank)
            os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
            csv_file = open(csv_path, "w", newline="")
            csv_writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "eval_mode", "image_id", "file_name", "region_idx",
                    "amodal_iou", "amodal_dice", "amodal_boundary_f",
                    "invisible_iou", "invisible_dice", "invisible_boundary_f",
                    "visible_iou", "visible_dice", "visible_boundary_f",
                    "rgb_visible_l1", "rgb_visible_psnr", "rgb_visible_ssim",
                    "rgb_l1", "rgb_psnr", "rgb_ssim", "rgb_lpips",
                    "invisible_area", "amodal_area", "occlusion_ratio",
                    "sigma_amodal_iou", "sigma_invisible_iou", "sigma_visible_iou",
                    "rgbthr_amodal_iou", "rgbthr_invisible_iou", "rgbthr_visible_iou",
                    "orvis_amodal_iou",
                    "fp_outside_px", "pred_hidden_px", "fp_outside_rate",
                    "fn_hidden_px", "gt_inv_px", "underpred_rate",
                ] + [f"{f}_k{k}" for k in BND_BAND_KS
                     for f in ("band_pos_px", "band_neg_px", "band_pos_hit_px", "band_neg_fp_px")]
                  + [f"nbfer_{_nbfer_key(r, d)}"          for d in nb_fer_deltas for r in nb_fer_rs]
                  + [f"nbfer_rneg_px_{_nbfer_key(r, d)}"  for d in nb_fer_deltas for r in nb_fer_rs],
            )
            csv_writer.writeheader()

        if args.vis_dir:
            os.makedirs(args.vis_dir, exist_ok=True)
        if args.debug_alignment_dir:
            os.makedirs(args.debug_alignment_dir, exist_ok=True)

        debug_saved = 0
        debug_done = False
        for ann_idx in my_indices:
            if debug_done:
                break
            ann = annotations[ann_idx]
            image_id   = ann.get("image_id")
            image_info = images_by_id.get(image_id)
            if image_info is None:
                for m in eval_modes: mode_accs[m]["skipped"] += 1
                continue

            file_name = image_info.get("file_name", "")
            image_path = os.path.join(args.image_root, file_name)
            if not os.path.exists(image_path):
                alt = os.path.join(args.image_root, os.path.basename(file_name))
                image_path = alt if os.path.exists(alt) else None
            if image_path is None:
                for m in eval_modes: mode_accs[m]["skipped"] += 1
                continue

            height = image_info.get("height")
            width  = image_info.get("width")
            if height is None or width is None:
                for m in eval_modes: mode_accs[m]["skipped"] += 1
                continue

            regions = ann.get("regions", [])
            if not regions:
                for m in eval_modes: mode_accs[m]["skipped"] += 1
                continue

            image_bgr = cv2.imread(image_path)
            if image_bgr is None:
                for m in eval_modes: mode_accs[m]["skipped"] += 1
                continue
            image_rgb     = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            image_resized = cv2.resize(image_rgb, (args.size, args.size), interpolation=cv2.INTER_AREA)
            target_rgb = None
            target_path = _resolve_rgb_target(args.rgb_target_root, file_name)
            if target_path is not None:
                target_bgr = cv2.imread(target_path)
                if target_bgr is not None:
                    target_rgb = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2RGB)
                    if target_rgb.shape[:2] != image_rgb.shape[:2]:
                        target_rgb = cv2.resize(target_rgb, (width, height), interpolation=cv2.INTER_AREA)

            for region_idx, region in enumerate(regions):
                if args.ignore_stuff and region.get("isStuff", 0) == 1:
                    continue

                amodal_mask = polygons_to_mask(region.get("segmentation"), height, width)
                if amodal_mask is None or amodal_mask.sum() == 0:
                    for m in eval_modes: mode_accs[m]["skipped"] += 1
                    continue

                visible_mask = get_visible_mask(region, height, width)
                if visible_mask is None or visible_mask.sum() == 0:
                    for m in eval_modes:
                        mode_accs[m]["skipped"] += 1
                        mode_accs[m]["skipped_no_visible"] += 1
                    continue

                invisible_mask = get_invisible_mask(region, height, width, amodal_mask, visible_mask)

                visible_resized = cv2.resize(
                    (visible_mask * 255).astype(np.uint8),
                    (args.size, args.size),
                    interpolation=cv2.INTER_NEAREST,
                )

                if (
                    args.debug_alignment_dir
                    and rank == 0
                    and (args.debug_alignment_count <= 0 or debug_saved < args.debug_alignment_count)
                ):
                    _save_alignment_debug(
                        debug_dir=args.debug_alignment_dir,
                        tag=f"{os.path.splitext(os.path.basename(file_name))[0]}"
                            f"_{region_idx:03d}",
                        image_rgb=image_rgb,
                        visible_mask=visible_mask,
                        amodal_mask=amodal_mask,
                        invisible_mask=invisible_mask,
                    )
                    debug_saved += 1
                    if (
                        args.debug_alignment_only
                        and args.debug_alignment_count > 0
                        and debug_saved >= args.debug_alignment_count
                    ):
                        debug_done = True

                if args.debug_alignment_only:
                    for m in eval_modes:
                        mode_accs[m]["processed"] += 1
                    if debug_done:
                        break
                    continue

                # ── Inference (once per eval mode) ────────────────────────
                vis_saved_this_region = False
                for mode in eval_modes:
                    use_ema = (mode == "ema")
                    accs = mode_accs[mode]

                    if args.model_type == "pix2gestalt":
                        rgb_outputs, mask_outputs = infer_with_model_pix2gestalt(
                            model=model,
                            input_image=image_resized,
                            visible_mask=visible_resized,
                            device=device,
                            scale=args.guidance_scale,
                            n_samples=args.n_samples,
                            ddim_steps=args.ddim_steps,
                            ddim_eta=args.ddim_eta,
                            h=args.size,
                            w=args.size,
                            use_ema=use_ema,
                        )
                        mask_prob_outputs = None
                        sigma_prob_outputs = None
                    else:
                        infer_result = infer_with_model(
                            model=model,
                            input_image=image_resized,
                            visible_mask=visible_resized,
                            device=device,
                            scale=args.guidance_scale,
                            n_samples=args.n_samples,
                            ddim_steps=args.ddim_steps,
                            ddim_eta=args.ddim_eta,
                            h=args.size,
                            w=args.size,
                            use_ema=use_ema,
                            da3_guidance=args.da3_guidance,
                            tau=args.da3_tau,
                            da3_scale=args.da3_scale,
                            use_segmentation_unet_mask=args.use_segmentation_unet_mask,
                            seg_unet_on_input=args.seg_unet_on_input,
                            seg_unet_input_mode=args.seg_unet_input_mode,
                            mask_threshold=args.model_mask_threshold,
                            return_mask_probs=True,
                            return_sigma_probs=report_sigma,
                        )
                        if report_sigma:
                            rgb_outputs, mask_outputs, mask_prob_outputs, sigma_prob_outputs = infer_result
                        else:
                            rgb_outputs, mask_outputs, mask_prob_outputs = infer_result
                            sigma_prob_outputs = None

                    if not mask_outputs:
                        accs["skipped"] += 1
                        continue

                    if args.crf_refine and mask_prob_outputs is not None and not args.mask_from_rgb:
                        mask_prob_outputs = [
                            crf_refine(
                                prob,
                                image_resized,
                                iters=args.crf_iters,
                                gaussian_sxy=args.crf_gaussian_sxy,
                                gaussian_compat=args.crf_gaussian_compat,
                                bilateral_sxy=args.crf_bilateral_sxy,
                                bilateral_srgb=args.crf_bilateral_srgb,
                                bilateral_compat=args.crf_bilateral_compat,
                            )
                            for prob in mask_prob_outputs
                        ]
                        mask_outputs = [
                            prob > args.model_mask_threshold for prob in mask_prob_outputs
                        ]

                    if args.mask_from_rgb:
                        mask_outputs = [
                            mask_from_rgb_completion(
                                rgb,
                                visible_resized,
                                threshold=args.rgb_mask_threshold,
                            )
                            for rgb in rgb_outputs
                        ]

                    # ── Threshold sweep (one inference pass, multiple thresholds) ──
                    if sweep_thresholds:
                        for thr in sweep_thresholds:
                            if args.mask_from_rgb:
                                thr_masks = [
                                    mask_from_rgb_completion(rgb, visible_resized, threshold=thr)
                                    for rgb in rgb_outputs
                                ]
                            else:
                                if mask_prob_outputs is None:
                                    continue
                                thr_masks = [(prob > float(thr)) for prob in mask_prob_outputs]
                            thr_masks_orig = [
                                cv2.resize(m.astype(np.uint8), (width, height),
                                           interpolation=cv2.INTER_NEAREST)
                                for m in thr_masks
                            ]
                            if args.aggregation == "vote" and len(thr_masks_orig) > 1:
                                thr_final = majority_vote(thr_masks_orig)
                            elif args.aggregation == "best":
                                scores = [_iou(pm, amodal_mask)[2] for pm in thr_masks_orig]
                                thr_final = thr_masks_orig[int(np.nanargmax(scores))]
                            else:
                                thr_final = thr_masks_orig[0]

                            t_a = thr_accs[mode][thr]
                            a_i, a_u, _ = _iou(thr_final, amodal_mask)
                            thr_inv = thr_final.astype(bool) & ~visible_mask.astype(bool)
                            i_i, i_u, _ = _iou(thr_inv, invisible_mask)
                            thr_vis = thr_final.astype(bool) & ~invisible_mask.astype(bool)
                            v_i, v_u, _ = _iou(thr_vis, visible_mask)
                            _acc_update(t_a["amodal"], a_i, a_u)
                            if invisible_mask.sum() > 0:
                                _acc_update(t_a["invisible"], i_i, i_u)
                            _acc_update(t_a["visible"], v_i, v_u)

                    # Resize predictions back to original resolution
                    pred_masks_orig = [
                        cv2.resize(m.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
                        for m in mask_outputs
                    ]

                    selected_idx = 0
                    if args.aggregation == "vote" and len(pred_masks_orig) > 1:
                        final_pred = majority_vote(pred_masks_orig)
                        final_rgb = np.mean(np.stack(rgb_outputs, axis=0).astype(np.float32), axis=0).astype(np.uint8)
                    elif args.aggregation == "best":
                        scores = [_iou(pm, amodal_mask)[2] for pm in pred_masks_orig]
                        selected_idx = int(np.nanargmax(scores))
                        final_pred = pred_masks_orig[selected_idx]
                        final_rgb = rgb_outputs[selected_idx]
                    else:
                        final_pred = pred_masks_orig[0]
                        final_rgb = rgb_outputs[0]
                    final_rgb_orig = cv2.resize(final_rgb, (width, height), interpolation=cv2.INTER_AREA)

                    # ── Metrics ────────────────────────────────────────────
                    # Model predicts the full amodal mask (visible + invisible).
                    # Project onto each region before comparing to its GT so
                    # the model is not penalised for correctly predicting the
                    # complementary region.
                    #   amodal   IoU: full prediction vs full GT  (no change)
                    #   visible  IoU: pred ∩ visible  vs visible GT
                    #   invisible IoU: pred ∩ ~visible vs invisible GT
                    pred_invisible = final_pred.astype(bool) & ~visible_mask.astype(bool)
                    pred_visible   = final_pred.astype(bool) &  visible_mask.astype(bool)

                    a_inter, a_union, a_iou = _iou(final_pred,    amodal_mask)
                    i_inter, i_union, i_iou = _iou(pred_invisible, invisible_mask)
                    v_inter, v_union, v_iou = _iou(pred_visible,   visible_mask)

                    a_dice = _dice(final_pred, amodal_mask)
                    i_dice = _dice(pred_invisible, invisible_mask)
                    v_dice = _dice(pred_visible, visible_mask)
                    a_bf = _boundary_f1(final_pred, amodal_mask)
                    i_bf = _boundary_f1(pred_invisible, invisible_mask)
                    v_bf = _boundary_f1(pred_visible, visible_mask)

                    _acc_update(accs["amodal"],  a_inter, a_union, a_dice, a_bf)
                    if invisible_mask.sum() > 0:
                        _acc_update(accs["invisible"], i_inter, i_union, i_dice, i_bf)
                    _acc_update(accs["visible"], v_inter, v_union, v_dice, v_bf)
                    accs["processed"] += 1

                    # ── Union-with-visible variant of the main mask ────────
                    o_a_iou = float("nan")
                    if report_orvis:
                        pred_orvis = final_pred.astype(bool) | visible_mask.astype(bool)
                        o_a_i, o_a_u, o_a_iou = _iou(pred_orvis, amodal_mask)
                        _acc_update(
                            orvis_accs[mode]["amodal"], o_a_i, o_a_u,
                            _dice(pred_orvis, amodal_mask),
                        )

                    # ── Occlusion-ratio binning (GT invisible / GT amodal) ─
                    amodal_area_px = int(amodal_mask.sum())
                    occ_ratio = (
                        float(invisible_mask.sum()) / float(amodal_area_px)
                        if amodal_area_px > 0 else 0.0
                    )
                    occ_bin = _occ_bin_index(occ_ratio, occ_edges)
                    _acc_update(occ_accs[mode][occ_bin]["amodal"], a_inter, a_union, a_dice)
                    if invisible_mask.sum() > 0:
                        _acc_update(occ_accs[mode][occ_bin]["invisible"], i_inter, i_union, i_dice)

                    # ── Sigma-latent mask (diffusion UNet's own amodal pred) ─
                    s_a_iou = s_i_iou = s_v_iou = float("nan")
                    if sigma_prob_outputs is not None and all(
                        p is not None for p in sigma_prob_outputs
                    ):
                        sigma_masks_orig = [
                            cv2.resize(
                                (p > args.model_mask_threshold).astype(np.uint8),
                                (width, height), interpolation=cv2.INTER_NEAREST,
                            )
                            for p in sigma_prob_outputs
                        ]
                        sigma_final = _aggregate_masks(sigma_masks_orig, args.aggregation, amodal_mask)
                        sig_inv = sigma_final.astype(bool) & ~visible_mask.astype(bool)
                        sig_vis = sigma_final.astype(bool) &  visible_mask.astype(bool)
                        s_a_i, s_a_u, s_a_iou = _iou(sigma_final, amodal_mask)
                        s_i_i, s_i_u, s_i_iou = _iou(sig_inv, invisible_mask)
                        s_v_i, s_v_u, s_v_iou = _iou(sig_vis, visible_mask)
                        sacc = sigma_accs[mode]
                        _acc_update(sacc["amodal"], s_a_i, s_a_u, _dice(sigma_final, amodal_mask))
                        if invisible_mask.sum() > 0:
                            _acc_update(sacc["invisible"], s_i_i, s_i_u, _dice(sig_inv, invisible_mask))
                        _acc_update(sacc["visible"], s_v_i, s_v_u, _dice(sig_vis, visible_mask))
                        _acc_update(sigma_occ_accs[mode][occ_bin]["amodal"], s_a_i, s_a_u)
                        if invisible_mask.sum() > 0:
                            _acc_update(sigma_occ_accs[mode][occ_bin]["invisible"], s_i_i, s_i_u)
                        if report_orvis:
                            sigma_orvis = sigma_final.astype(bool) | visible_mask.astype(bool)
                            so_i, so_u, _ = _iou(sigma_orvis, amodal_mask)
                            _acc_update(
                                sigma_orvis_accs[mode]["amodal"], so_i, so_u,
                                _dice(sigma_orvis, amodal_mask),
                            )

                    # ── RGB-threshold mask (white-bg readout of the same completions) ─
                    r_a_iou = r_i_iou = r_v_iou = float("nan")
                    if report_rgbthr and rgb_outputs:
                        rgbthr_masks_orig = [
                            cv2.resize(
                                mask_from_rgb_completion(
                                    rgb, visible_resized, threshold=args.rgb_mask_threshold
                                ).astype(np.uint8),
                                (width, height), interpolation=cv2.INTER_NEAREST,
                            )
                            for rgb in rgb_outputs
                        ]
                        rgbthr_final = _aggregate_masks(rgbthr_masks_orig, args.aggregation, amodal_mask)
                        rt_inv = rgbthr_final.astype(bool) & ~visible_mask.astype(bool)
                        rt_vis = rgbthr_final.astype(bool) &  visible_mask.astype(bool)
                        r_a_i, r_a_u, r_a_iou = _iou(rgbthr_final, amodal_mask)
                        r_i_i, r_i_u, r_i_iou = _iou(rt_inv, invisible_mask)
                        r_v_i, r_v_u, r_v_iou = _iou(rt_vis, visible_mask)
                        racc = rgbthr_accs[mode]
                        _acc_update(racc["amodal"], r_a_i, r_a_u, _dice(rgbthr_final, amodal_mask))
                        if invisible_mask.sum() > 0:
                            _acc_update(racc["invisible"], r_i_i, r_i_u, _dice(rt_inv, invisible_mask))
                        _acc_update(racc["visible"], r_v_i, r_v_u, _dice(rt_vis, visible_mask))
                        _acc_update(rgbthr_occ_accs[mode][occ_bin]["amodal"], r_a_i, r_a_u)
                        if invisible_mask.sum() > 0:
                            _acc_update(rgbthr_occ_accs[mode][occ_bin]["invisible"], r_i_i, r_i_u)

                        for thr in rgbthr_sweep_thresholds:
                            rthr_masks_orig = [
                                cv2.resize(
                                    mask_from_rgb_completion(
                                        rgb, visible_resized, threshold=thr
                                    ).astype(np.uint8),
                                    (width, height), interpolation=cv2.INTER_NEAREST,
                                )
                                for rgb in rgb_outputs
                            ]
                            rthr_final = _aggregate_masks(rthr_masks_orig, args.aggregation, amodal_mask)
                            rthr_inv = rthr_final.astype(bool) & ~visible_mask.astype(bool)
                            rthr_vis = rthr_final.astype(bool) &  visible_mask.astype(bool)
                            t_acc = rgbthr_thr_accs[mode][thr]
                            t_a_i, t_a_u, _ = _iou(rthr_final, amodal_mask)
                            _acc_update(t_acc["amodal"], t_a_i, t_a_u)
                            t_i_i, t_i_u, _ = _iou(rthr_inv, invisible_mask)
                            if invisible_mask.sum() > 0:
                                _acc_update(t_acc["invisible"], t_i_i, t_i_u)
                            t_v_i, t_v_u, _ = _iou(rthr_vis, visible_mask)
                            _acc_update(t_acc["visible"], t_v_i, t_v_u)

                    rgb_visible = _rgb_metrics(final_rgb_orig, image_rgb, visible_mask)
                    _rgb_acc_update(accs["rgb"], rgb_visible, prefix="visible_")
                    rgb_target = {
                        "l1": float("nan"), "psnr": float("nan"),
                        "ssim": float("nan"), "lpips": float("nan"),
                    }
                    if target_rgb is not None:
                        rgb_target = _rgb_metrics(final_rgb_orig, target_rgb)
                        rgb_target["lpips"] = _lpips_metric(lpips_model, final_rgb_orig, target_rgb, device)
                        _rgb_acc_update(accs["rgb"], rgb_target)
                        if args.image_metrics_dir:
                            pair_name = f"ann{ann_idx:08d}_img{image_id}_reg{region_idx:03d}_{mode}.png"
                            _write_image_metric_pair(
                                args.image_metrics_dir, mode, pair_name, final_rgb_orig, target_rgb
                            )

                    # ── FP-outside & Under-prediction ──────────────────────
                    pred_h   = pred_invisible   # already computed above
                    gt_inv_b = invisible_mask.astype(bool)

                    fp_out_px   = int((pred_h & ~gt_inv_b).sum())
                    pred_hid_px = int(pred_h.sum())
                    fn_hid_px   = int((gt_inv_b & ~final_pred.astype(bool)).sum())
                    gt_inv_px   = int(gt_inv_b.sum())

                    inv_acc = accs["invisible"]
                    inv_acc["fp_outside_px"]  += fp_out_px
                    inv_acc["pred_hidden_px"] += pred_hid_px
                    inv_acc["fn_hidden_px"]   += fn_hid_px
                    inv_acc["gt_inv_px"]      += gt_inv_px
                    if pred_hid_px > 0:
                        inv_acc["fp_outside_rate_sum"] += fp_out_px / pred_hid_px
                        inv_acc["fp_outside_count"]    += 1
                    if gt_inv_px > 0:
                        inv_acc["underpred_rate_sum"] += fn_hid_px / gt_inv_px
                        inv_acc["underpred_count"]    += 1

                    inst_fp_rate     = fp_out_px / pred_hid_px if pred_hid_px > 0 else float("nan")
                    inst_underpred   = fn_hid_px / gt_inv_px   if gt_inv_px   > 0 else float("nan")

                    # ── Boundary analysis (k=3,5,10 simultaneously) ──────
                    bnd = _boundary_analysis_multi(
                        visible_mask, amodal_mask, invisible_mask, final_pred,
                    )
                    for _k in BND_BAND_KS:
                        for _f in ("band_pos_px", "band_neg_px", "band_pos_hit_px", "band_neg_fp_px"):
                            inv_acc[f"{_f}_k{_k}"] += bnd[f"{_f}_k{_k}"]

                    # ── NB-FER sweep ──────────────────────────────────────
                    nbfer_stats = _nb_fer_sweep(
                        final_pred, amodal_mask, visible_mask, nb_fer_rs, nb_fer_deltas
                    )
                    amod_acc = accs["amodal"]
                    for (r, delta), stats in nbfer_stats.items():
                        k = _nbfer_key(r, delta)
                        amod_acc[f"nbfer_rneg_px_{k}"] = amod_acc.get(f"nbfer_rneg_px_{k}", 0) + stats["rneg_px"]
                        amod_acc[f"nbfer_pred_in_rneg_px_{k}"] = amod_acc.get(f"nbfer_pred_in_rneg_px_{k}", 0) + stats["pred_in_rneg_px"]
                        if stats["rneg_px"] > 0:
                            amod_acc[f"nbfer_sum_{k}"]   = amod_acc.get(f"nbfer_sum_{k}", 0.0) + stats["pred_in_rneg_px"] / stats["rneg_px"]
                            amod_acc[f"nbfer_count_{k}"] = amod_acc.get(f"nbfer_count_{k}", 0) + 1

                    if csv_writer is not None:
                        csv_writer.writerow({
                            "eval_mode":     mode,
                            "image_id":      image_id,
                            "file_name":     file_name,
                            "region_idx":    region_idx,
                            "amodal_iou":    f"{a_iou:.4f}" if not np.isnan(a_iou) else "nan",
                            "amodal_dice":   f"{a_dice:.4f}" if not np.isnan(a_dice) else "nan",
                            "amodal_boundary_f": f"{a_bf:.4f}" if not np.isnan(a_bf) else "nan",
                            "invisible_iou": f"{i_iou:.4f}" if not np.isnan(i_iou) else "nan",
                            "invisible_dice": f"{i_dice:.4f}" if not np.isnan(i_dice) else "nan",
                            "invisible_boundary_f": f"{i_bf:.4f}" if not np.isnan(i_bf) else "nan",
                            "visible_iou":   f"{v_iou:.4f}" if not np.isnan(v_iou) else "nan",
                            "visible_dice":  f"{v_dice:.4f}" if not np.isnan(v_dice) else "nan",
                            "visible_boundary_f": f"{v_bf:.4f}" if not np.isnan(v_bf) else "nan",
                            "rgb_visible_l1": f"{rgb_visible['l1']:.6f}" if np.isfinite(rgb_visible["l1"]) else "nan",
                            "rgb_visible_psnr": f"{rgb_visible['psnr']:.4f}" if np.isfinite(rgb_visible["psnr"]) else "nan",
                            "rgb_visible_ssim": f"{rgb_visible['ssim']:.6f}" if np.isfinite(rgb_visible["ssim"]) else "nan",
                            "rgb_l1": f"{rgb_target['l1']:.6f}" if np.isfinite(rgb_target["l1"]) else "nan",
                            "rgb_psnr": f"{rgb_target['psnr']:.4f}" if np.isfinite(rgb_target["psnr"]) else "nan",
                            "rgb_ssim": f"{rgb_target['ssim']:.6f}" if np.isfinite(rgb_target["ssim"]) else "nan",
                            "rgb_lpips": f"{rgb_target['lpips']:.6f}" if np.isfinite(rgb_target["lpips"]) else "nan",
                            "invisible_area":    int(invisible_mask.sum()),
                            "amodal_area":       int(amodal_mask.sum()),
                            "occlusion_ratio":   f"{occ_ratio:.4f}",
                            "sigma_amodal_iou":    f"{s_a_iou:.4f}" if not np.isnan(s_a_iou) else "nan",
                            "sigma_invisible_iou": f"{s_i_iou:.4f}" if not np.isnan(s_i_iou) else "nan",
                            "sigma_visible_iou":   f"{s_v_iou:.4f}" if not np.isnan(s_v_iou) else "nan",
                            "rgbthr_amodal_iou":    f"{r_a_iou:.4f}" if not np.isnan(r_a_iou) else "nan",
                            "rgbthr_invisible_iou": f"{r_i_iou:.4f}" if not np.isnan(r_i_iou) else "nan",
                            "rgbthr_visible_iou":   f"{r_v_iou:.4f}" if not np.isnan(r_v_iou) else "nan",
                            "orvis_amodal_iou":     f"{o_a_iou:.4f}" if not np.isnan(o_a_iou) else "nan",
                            "fp_outside_px":     fp_out_px,
                            "pred_hidden_px":    pred_hid_px,
                            "fp_outside_rate":   f"{inst_fp_rate:.4f}"   if not np.isnan(inst_fp_rate)   else "nan",
                            "fn_hidden_px":      fn_hid_px,
                            "gt_inv_px":         gt_inv_px,
                            "underpred_rate":    f"{inst_underpred:.4f}" if not np.isnan(inst_underpred) else "nan",
                            **{f"{f}_k{k}": bnd[f"{f}_k{k}"]
                               for k in BND_BAND_KS
                               for f in ("band_pos_px", "band_neg_px", "band_pos_hit_px", "band_neg_fp_px")},
                            **{f"nbfer_{_nbfer_key(r, d)}": (
                                   f"{nbfer_stats[(r, d)]['pred_in_rneg_px'] / nbfer_stats[(r, d)]['rneg_px']:.6f}"
                                   if nbfer_stats[(r, d)]["rneg_px"] > 0 else "nan")
                               for d in nb_fer_deltas for r in nb_fer_rs},
                            **{f"nbfer_rneg_px_{_nbfer_key(r, d)}": nbfer_stats[(r, d)]["rneg_px"]
                               for d in nb_fer_deltas for r in nb_fer_rs},
                        })

                    # ── Visualization (all ranks, primary mode, first N per rank) ──
                    if (args.vis_dir and not vis_saved_this_region
                            and mode == eval_modes[0]
                            and accs["processed"] <= args.vis_count):
                        _save_vis(
                            vis_dir=args.vis_dir,
                            tag=f"{os.path.splitext(os.path.basename(file_name))[0]}"
                                f"_{region_idx:03d}",
                            image_rgb=image_rgb,
                            visible_mask=visible_mask,
                            amodal_mask=amodal_mask,
                            invisible_mask=invisible_mask,
                            pred_mask=final_pred,
                            pred_rgb=final_rgb_orig,
                        )
                        vis_saved_this_region = True

                    if (args.log_every > 0 and accs["processed"] % args.log_every == 0
                            and rank == 0 and mode == eval_modes[-1]):
                        for _m in eval_modes:
                            _a = mode_accs[_m]
                            print(
                                f"[rank0 {_m}] processed={_a['processed']}"
                                f"  inv_micro={_acc_micro(_a['invisible']):.4f}"
                                f"  amodal_micro={_acc_micro(_a['amodal']):.4f}"
                            )

    except Exception as e:
        result["status"] = "error"
        result["error"] = repr(e)
        result["traceback"] = traceback.format_exc()
    finally:
        if csv_file is not None:
            csv_file.close()
        result_queue.put(result)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _shard_csv_path(base_csv: str, rank: int) -> str:
    root, ext = os.path.splitext(base_csv)
    return f"{root}.rank{rank}{ext or '.csv'}"


def _save_vis(
    vis_dir: str,
    tag: str,
    image_rgb: np.ndarray,
    visible_mask: np.ndarray,
    amodal_mask: np.ndarray,
    invisible_mask: np.ndarray,
    pred_mask: np.ndarray,
    pred_rgb: Optional[np.ndarray] = None,
) -> None:
    h, w = image_rgb.shape[:2]

    def _resize_mask(m):
        return cv2.resize((m > 0).astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)

    cv2.imwrite(os.path.join(vis_dir, f"{tag}_gt_modal.png"),    _resize_mask(visible_mask))
    cv2.imwrite(os.path.join(vis_dir, f"{tag}_gt_amodal.png"),   _resize_mask(amodal_mask))
    cv2.imwrite(os.path.join(vis_dir, f"{tag}_pred_amodal.png"), _resize_mask(pred_mask))
    if pred_rgb is not None:
        rgb_h, rgb_w = pred_rgb.shape[:2]
        rgb_save = cv2.resize(pred_rgb, (w, h), interpolation=cv2.INTER_AREA) if (rgb_h, rgb_w) != (h, w) else pred_rgb
        cv2.imwrite(os.path.join(vis_dir, f"{tag}_rgb.png"), cv2.cvtColor(rgb_save, cv2.COLOR_RGB2BGR))


def _save_alignment_debug(
    debug_dir: str,
    tag: str,
    image_rgb: np.ndarray,
    visible_mask: np.ndarray,
    amodal_mask: np.ndarray,
    invisible_mask: np.ndarray,
) -> None:
    os.makedirs(debug_dir, exist_ok=True)
    image = image_rgb.copy()
    overlay = image.astype(np.float32)

    amodal = amodal_mask.astype(bool)
    visible = visible_mask.astype(bool)
    invisible = invisible_mask.astype(bool)

    # RGB colors: amodal red, visible green, invisible blue.
    for mask, color, alpha in (
        (amodal, np.array([255, 0, 0], dtype=np.float32), 0.20),
        (visible, np.array([0, 255, 0], dtype=np.float32), 0.45),
        (invisible, np.array([0, 128, 255], dtype=np.float32), 0.45),
    ):
        if mask.any():
            overlay[mask] = (1.0 - alpha) * overlay[mask] + alpha * color

    amodal_boundary = _mask_boundary(amodal.astype(np.uint8))
    visible_boundary = _mask_boundary(visible.astype(np.uint8))
    invisible_boundary = _mask_boundary(invisible.astype(np.uint8))
    overlay[amodal_boundary] = np.array([255, 0, 0], dtype=np.float32)
    overlay[visible_boundary] = np.array([0, 255, 0], dtype=np.float32)
    overlay[invisible_boundary] = np.array([0, 128, 255], dtype=np.float32)

    mask_rgb = np.zeros_like(image_rgb, dtype=np.uint8)
    mask_rgb[amodal] = np.array([80, 0, 0], dtype=np.uint8)
    mask_rgb[invisible] = np.array([0, 128, 255], dtype=np.uint8)
    mask_rgb[visible] = np.array([0, 255, 0], dtype=np.uint8)

    cv2.imwrite(os.path.join(debug_dir, f"{tag}_input.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    cv2.imwrite(
        os.path.join(debug_dir, f"{tag}_alignment_overlay.png"),
        cv2.cvtColor(np.clip(overlay, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
    )
    cv2.imwrite(os.path.join(debug_dir, f"{tag}_mask_rgb.png"), cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2BGR))


# ---------------------------------------------------------------------------
# Merge per-shard CSVs
# ---------------------------------------------------------------------------

def _merge_csv(base_csv: str, world_size: int) -> None:
    shard_paths = [_shard_csv_path(base_csv, r) for r in range(world_size)]
    existing = [p for p in shard_paths if os.path.exists(p)]
    if not existing:
        return
    with open(base_csv, "w", newline="") as out_f:
        writer = None
        for path in existing:
            with open(path, newline="") as in_f:
                reader = csv.DictReader(in_f)
                if writer is None:
                    writer = csv.DictWriter(out_f, fieldnames=reader.fieldnames)
                    writer.writeheader()
                for row in reader:
                    writer.writerow(row)
    for path in existing:
        os.remove(path)
    print(f"[csv] merged {len(existing)} shards → {base_csv}")


def _compute_distribution_metrics(
    image_metrics_dir: str,
    mode: str,
    device: str,
    compute_fid: bool,
    compute_kid: bool,
) -> Dict[str, float]:
    out = {"fid": float("nan"), "kid_mean": float("nan"), "kid_std": float("nan")}
    if not image_metrics_dir or (not compute_fid and not compute_kid):
        return out
    gen_dir = os.path.join(image_metrics_dir, mode, "generated")
    ref_dir = os.path.join(image_metrics_dir, mode, "reference")
    if not os.path.isdir(gen_dir) or not os.path.isdir(ref_dir):
        return out
    if len(os.listdir(gen_dir)) < 2 or len(os.listdir(ref_dir)) < 2:
        print(f"[warn] not enough image pairs for FID/KID in {image_metrics_dir}/{mode}")
        return out
    try:
        from torch_fidelity import calculate_metrics
        metrics = calculate_metrics(
            input1=gen_dir,
            input2=ref_dir,
            cuda=device.startswith("cuda") and torch.cuda.is_available(),
            isc=False,
            fid=compute_fid,
            kid=compute_kid,
            verbose=False,
        )
    except Exception as exc:
        print(f"[warn] torch-fidelity metrics unavailable for {mode}: {exc}")
        return out
    if "frechet_inception_distance" in metrics:
        out["fid"] = float(metrics["frechet_inception_distance"])
    if "kernel_inception_distance_mean" in metrics:
        out["kid_mean"] = float(metrics["kernel_inception_distance_mean"])
    if "kernel_inception_distance_std" in metrics:
        out["kid_std"] = float(metrics["kernel_inception_distance_std"])
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate DisentangledLatentDiffusion on COCO-A amodal segmentation."
    )
    p.add_argument("--annotation_json", required=True)
    p.add_argument("--image_root", required=True)
    p.add_argument("--config", default="configs/disentangled.yaml")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--gpus", default="0",
                   help="Comma-separated CUDA device ids for multi-GPU eval")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--guidance_scale", type=float, default=3.0)
    p.add_argument("--model_type", choices=["disentangled", "pix2gestalt"], default="disentangled",
                   help="Model architecture: disentangled (5-ch latent+mask) or pix2gestalt (4-ch RGB only)")
    p.add_argument("--mask_from_rgb", action="store_true",
                   help="Derive the amodal mask by thresholding generated RGB non-white pixels")
    p.add_argument("--rgb_mask_threshold", type=float, default=250,
                   help="Grayscale threshold for --mask_from_rgb; pixels below it are object")
    p.add_argument("--rgb_mask_thresholds", type=float, nargs="+", default=[],
                   help="Threshold sweep: evaluate --mask_from_rgb at each value in one inference pass "
                        "(e.g. --rgb_mask_thresholds 200 220 240 250 255). "
                        "Reports a summary table and optionally writes --thr_sweep_csv.")
    p.add_argument("--use_segmentation_unet_mask", action="store_true",
                   help="For disentangled models with segmentation_unet_enabled, evaluate the "
                        "segmentation UNet probability mask instead of the sigma latent mask.")
    p.add_argument("--seg_unet_on_input", action="store_true",
                   help="Deprecated alias for --seg_unet_input_mode seg-first.")
    p.add_argument("--seg_unet_input_mode", default=None,
                   choices=["completion-first", "seg-first", "latent-first", "ddim-latent"],
                   help="What the segmentation UNet segments: the decoded completion "
                        "(completion-first, default), the occluded input RGB (seg-first), "
                        "the sampled z_0 RGB latent without VAE decode (latent-first), or "
                        "the same latent from a frozen-teacher DDIM trajectory (ddim-latent). "
                        "Must match the mode the checkpoint was trained with "
                        "(latent-first/ddim-latent change seg UNet in_channels). Defaults to "
                        "the model config's segmentation_unet_input_mode. For "
                        "ddim-latent the completion sampler is controlled by "
                        "--ddim_steps / --guidance_scale / --ddim_eta, which MUST "
                        "match training's SEG_UNET_DDIM_* to keep train==infer.")
    p.add_argument("--report_sigma_mask", action="store_true",
                   help="Additionally evaluate the sigma-latent mask (the diffusion UNet's "
                        "own amodal prediction) from the same z_0 samples, reported "
                        "side-by-side with the main mask. No extra sampling cost. "
                        "Ignored in seg-first mode (no sampling happens).")
    p.add_argument("--report_or_visible", action="store_true",
                   help="Additionally evaluate the main mask (and the sigma side mask "
                        "when --report_sigma_mask is set) unioned with the GT visible "
                        "mask: pred ∪ Mv. Mv is a model input, so the union is a "
                        "legitimate post-process; invisible IoU is invariant and "
                        "visible IoU becomes trivially 1, so only amodal is reported.")
    p.add_argument("--report_rgb_mask", action="store_true",
                   help="Additionally evaluate the white-background RGB-threshold mask "
                        "(mask_from_rgb_completion at --rgb_mask_threshold) from the same "
                        "completions as the main mask — a zero-parameter readout that "
                        "isolates the completion's explicit pixel content from the "
                        "segmentation UNet's learned prior. If --rgb_mask_thresholds is "
                        "also given, those values are swept for this side report instead "
                        "of being used as probability thresholds. No extra sampling cost. "
                        "Ignored in seg-first mode and with --mask_from_rgb.")
    p.add_argument("--occ_bins", default="0.1,0.3,0.5,0.7",
                   help="Comma-separated occlusion-ratio bin edges in (0,1). Ratio = "
                        "GT invisible area / GT amodal area. Default 0.1,0.3,0.5,0.7 "
                        "gives 5 bins from light to heavy occlusion.")
    p.add_argument("--model_mask_threshold", type=float, default=0.5,
                   help="Probability threshold for model-mask evaluation when --mask_from_rgb is off.")
    p.add_argument("--model_mask_thresholds", type=float, nargs="+", default=[],
                   help="Probability thresholds for model-mask sweep, e.g. 0.1 0.2 0.3 0.4 0.5.")
    p.add_argument("--thr_sweep_csv", default="",
                   help="Path to write the threshold-sweep summary CSV (one row per threshold).")
    p.add_argument("--crf_refine", action="store_true",
                   help="Refine the model probability mask with a fully-connected DenseCRF "
                        "(bilateral term uses the generated RGB) before thresholding. "
                        "Requires `pip install pydensecrf`. Ignored when --mask_from_rgb is set.")
    p.add_argument("--crf_iters", type=int, default=5,
                   help="Mean-field inference iterations for --crf_refine.")
    p.add_argument("--crf_gaussian_sxy", type=float, default=3.0,
                   help="Spatial std-dev for the CRF's smoothness (Gaussian) kernel.")
    p.add_argument("--crf_gaussian_compat", type=float, default=3.0,
                   help="Compatibility weight for the CRF's smoothness (Gaussian) kernel.")
    p.add_argument("--crf_bilateral_sxy", type=float, default=60.0,
                   help="Spatial std-dev for the CRF's appearance (bilateral) kernel.")
    p.add_argument("--crf_bilateral_srgb", type=float, default=5.0,
                   help="Color std-dev for the CRF's appearance (bilateral) kernel.")
    p.add_argument("--crf_bilateral_compat", type=float, default=10.0,
                   help="Compatibility weight for the CRF's appearance (bilateral) kernel.")
    p.add_argument("--da3_guidance", action="store_true",
                   help="Enable DA3 geometric energy guidance at inference time")
    p.add_argument("--da3_zero_uncond_geom", action="store_true",
                   help="Deprecated: geom_concat is now always zeroed in the CFG unconditional pass.")
    p.add_argument("--da3_tau", type=float, default=0.05,
                   help="Depth threshold tau for far-background mask (default 0.05)")
    p.add_argument("--da3_scale", type=float, default=300.0,
                   help="Gradient scale for DA3 energy guidance (default 300)")
    p.add_argument("--n_samples", type=int, default=4,
                   help="Diffusion samples per instance")
    p.add_argument("--ddim_steps", type=int, default=200)
    p.add_argument("--ddim_eta", type=float, default=1.0)
    p.add_argument("--aggregation", choices=["vote", "best", "first"], default="vote")
    p.add_argument("--eval_mode", choices=["ema", "no_ema", "both"], default="ema")
    p.add_argument("--ignore_stuff", action="store_true")
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--start_index", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="0 = all")
    p.add_argument("--sample_metrics_csv", default="",
                   help="Path to write per-instance metrics CSV")
    p.add_argument("--resume_state_dir", default="",
                   help="Compatibility option accepted by launcher scripts; resume state is not used here.")
    p.add_argument("--rgb_target_root", default="",
                   help="Optional root with full RGB completion GT using the same file_name layout")
    p.add_argument("--compute_lpips", action="store_true",
                   help="Compute LPIPS when --rgb_target_root is provided and the lpips package is installed")
    p.add_argument("--lpips_net", default="alex", choices=["alex", "vgg", "squeeze"],
                   help="LPIPS backbone")
    p.add_argument("--image_metrics_dir", default="",
                   help="Directory to save generated/reference RGB pairs for FID/KID")
    p.add_argument("--compute_fid", action="store_true",
                   help="Compute FID over saved generated/reference RGB pairs with torch-fidelity")
    p.add_argument("--compute_kid", action="store_true",
                   help="Compute KID over saved generated/reference RGB pairs with torch-fidelity")
    p.add_argument("--metrics_summary_json", default="",
                   help="Path to write the merged metrics summary JSON")
    p.add_argument("--vis_dir", default="",
                   help="Directory to save visualization images (rank 0 only)")
    p.add_argument("--vis_count", type=int, default=100,
                   help="Max instances to visualize")
    p.add_argument("--debug_alignment_dir", default="",
                   help="Optional directory for RGB/GT-mask alignment overlays before model inference")
    p.add_argument("--debug_alignment_count", type=int, default=20,
                   help="Max alignment debug overlays to save on rank 0")
    p.add_argument("--debug_alignment_only", action="store_true",
                   help="Save alignment overlays and skip model inference")
    p.add_argument("--nbfer_r_list", default="2,4,6,8,10,12,14,16,18,20",
                   help="Comma-separated list of band radii r (pixels) for NB-FER sweep")
    p.add_argument("--nbfer_delta_list", default="1,2,3",
                   help="Comma-separated δ values for NB-FER: d(p,Bneg)+δ < d(p,Bpos)")
    args, unknown = p.parse_known_args()
    args.config_overrides = [
        item for item in unknown
        if item != "--" and "=" in item and not item.startswith("--")
    ]
    unexpected = [
        item for item in unknown
        if item != "--" and item not in args.config_overrides
    ]
    if unexpected:
        p.error(f"unrecognized arguments: {' '.join(unexpected)}")
    if args.seg_unet_input_mode is None:
        args.seg_unet_input_mode = "seg-first" if args.seg_unet_on_input else "completion-first"
    args.seg_unet_on_input = args.seg_unet_input_mode == "seg-first"
    return args


def main() -> None:
    args = parse_args()
    if (args.compute_fid or args.compute_kid) and not args.image_metrics_dir:
        args.image_metrics_dir = os.path.join(
            os.path.dirname(os.path.abspath(args.sample_metrics_csv or ".")),
            "image_metric_pairs",
        )

    if args.device.startswith("cuda"):
        gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
        if not gpu_ids:
            raise ValueError("No GPU ids provided via --gpus")
        world_size = len(gpu_ids)
    else:
        gpu_ids = []
        world_size = 1

    mp.set_start_method("spawn", force=True)
    q: mp.Queue = mp.Queue()

    if world_size == 1:
        run_eval_worker(0, 1, gpu_ids or [0], args, q)
    else:
        try:
            import clip
            clip.load("ViT-L/14", device="cpu", jit=False)
        except Exception:
            pass
        procs = [
            mp.Process(target=run_eval_worker, args=(r, world_size, gpu_ids, args, q))
            for r in range(world_size)
        ]
        for p in procs: p.start()
        results = []
        while len(results) < world_size:
            try:
                results.append(q.get(timeout=30))
                continue
            except queue.Empty:
                failed = [(i, p.exitcode) for i, p in enumerate(procs)
                          if p.exitcode not in (None, 0)]
                if failed:
                    for p in procs:
                        if p.is_alive():
                            p.terminate()
                    for p in procs:
                        p.join(timeout=5)
                    raise RuntimeError(
                        "evaluation worker exited before reporting result: "
                        + ", ".join(f"rank{i} exitcode={code}" for i, code in failed)
                    )
                if all(p.exitcode is not None for p in procs):
                    break
        for p in procs: p.join()

    if world_size == 1:
        results = [q.get()]
    if len(results) != world_size:
        exitcodes = ", ".join(
            f"rank{i} exitcode={p.exitcode}" for i, p in enumerate(procs)
        ) if world_size > 1 else "single-worker result missing"
        raise RuntimeError(
            f"received {len(results)} / {world_size} worker results; {exitcodes}"
        )

    results = sorted(results, key=lambda r: r["rank"])

    for r in results:
        if r["status"] != "ok":
            print(f"[worker-{r['rank']}] ERROR: {r['error']}\n{r['traceback']}")

    ok = [r for r in results if r["status"] == "ok"]
    if len(ok) != world_size:
        raise RuntimeError(f"{world_size - len(ok)} / {world_size} evaluation workers failed")
    if args.debug_alignment_only:
        print(f"[debug] alignment overlays written to: {args.debug_alignment_dir}")
        return

    eval_modes = ["no_ema", "ema"] if args.eval_mode == "both" else [args.eval_mode]
    nb_fer_rs     = tuple(int(x.strip())   for x in args.nbfer_r_list.split(",")     if x.strip())
    nb_fer_deltas = tuple(float(x.strip()) for x in args.nbfer_delta_list.split(",") if x.strip())

    def _merge_mode(mode: str, key: str):
        total = _empty_acc()
        for r in ok:
            accs = r["mode_accs"].get(mode, {})
            sub  = accs.get(key, _empty_acc())
            total["inter"]   += sub["inter"]
            total["union"]   += sub["union"]
            total["iou_sum"] += sub["iou_sum"]
            total["dice_sum"] += sub.get("dice_sum", 0.0)
            total["boundary_f_sum"] += sub.get("boundary_f_sum", 0.0)
            total["count"]   += sub["count"]
            total["fp_outside_px"]       += sub.get("fp_outside_px", 0)
            total["pred_hidden_px"]      += sub.get("pred_hidden_px", 0)
            total["fp_outside_rate_sum"] += sub.get("fp_outside_rate_sum", 0.0)
            total["fp_outside_count"]    += sub.get("fp_outside_count", 0)
            total["fn_hidden_px"]        += sub.get("fn_hidden_px", 0)
            total["gt_inv_px"]           += sub.get("gt_inv_px", 0)
            total["underpred_rate_sum"]  += sub.get("underpred_rate_sum", 0.0)
            total["underpred_count"]     += sub.get("underpred_count", 0)
            for _k in BND_BAND_KS:
                for _f in ("band_pos_px", "band_neg_px", "band_pos_hit_px", "band_neg_fp_px"):
                    _key = f"{_f}_k{_k}"
                    total[_key] += sub.get(_key, 0)
            for _d in nb_fer_deltas:
                for _r in nb_fer_rs:
                    _k = _nbfer_key(_r, _d)
                    for _fld in (f"nbfer_rneg_px_{_k}", f"nbfer_pred_in_rneg_px_{_k}", f"nbfer_count_{_k}"):
                        total[_fld] = total.get(_fld, 0) + sub.get(_fld, 0)
                    _fs = f"nbfer_sum_{_k}"
                    total[_fs] = total.get(_fs, 0.0) + sub.get(_fs, 0.0)
        return total

    def _merge_rgb(mode: str) -> Dict[str, Any]:
        total = _empty_rgb_acc()
        for r in ok:
            sub = r["mode_accs"].get(mode, {}).get("rgb", _empty_rgb_acc())
            for key in total:
                total[key] += sub.get(key, 0)
        return total

    occ_edges  = _parse_occ_edges(args.occ_bins)
    n_occ_bins = len(occ_edges) + 1
    occ_labels = _occ_bin_labels(occ_edges)
    _MERGE_FIELDS = ("inter", "union", "iou_sum", "dice_sum", "count")

    def _merge_side(result_key: str, mode: str, seg: str) -> Dict[str, Any]:
        """Merge a side-report accumulator (sigma_accs / rgbthr_accs) across workers."""
        total = _empty_acc()
        for r in ok:
            sub = r.get(result_key, {}).get(mode, {}).get(seg, _empty_acc())
            for f in _MERGE_FIELDS:
                total[f] += sub.get(f, 0)
        return total

    def _merge_occ(result_key: str, mode: str) -> List[Dict[str, Any]]:
        merged = _empty_occ_accs(n_occ_bins)
        for r in ok:
            bins = r.get(result_key, {}).get(mode, [])
            for i, b in enumerate(bins[:n_occ_bins]):
                for seg in ("amodal", "invisible"):
                    sub = b.get(seg, _empty_acc())
                    for f in _MERGE_FIELDS:
                        merged[i][seg][f] += sub.get(f, 0)
        return merged

    if args.sample_metrics_csv:
        _merge_csv(args.sample_metrics_csv, world_size)

    mask_source = (
        "generated_rgb" if args.mask_from_rgb
        else f"segmentation_unet[{args.seg_unet_input_mode}]" if args.use_segmentation_unet_mask
        else "latent_sigma"
    )

    # ── Threshold sweep summary ───────────────────────────────────────────────
    sweep_thresholds = (
        list(args.rgb_mask_thresholds)
        if args.mask_from_rgb
        else list(args.model_mask_thresholds
                  or ([] if args.report_rgb_mask else args.rgb_mask_thresholds))
    )
    if sweep_thresholds:
        eval_modes_sweep = ["no_ema", "ema"] if args.eval_mode == "both" else [args.eval_mode]

        print()
        print("=" * 70)
        print("  THRESHOLD SWEEP RESULTS")
        print(f"  source            : {mask_source}")
        print(f"  thresholds tested : {sweep_thresholds}")

        for mode in eval_modes_sweep:
            print(f"\n  [{mode}]")
            header = (f"  {'thr':>5}  {'inv_mIoU_micro':>16}  {'inv_mIoU_macro':>16}"
                      f"  {'amodal_micro':>14}  {'amodal_macro':>14}")
            print(header)
            print("  " + "-" * (len(header) - 2))

            sweep_rows = []
            for thr in sweep_thresholds:
                merged_thr: Dict[str, Any] = {k: _empty_acc() for k in ("amodal", "invisible", "visible")}
                for r in ok:
                    r_thr = r.get("thr_accs", {}).get(mode, {}).get(thr, {})
                    for seg in ("amodal", "invisible", "visible"):
                        sub = r_thr.get(seg, _empty_acc())
                        merged_thr[seg]["inter"]    += sub["inter"]
                        merged_thr[seg]["union"]    += sub["union"]
                        merged_thr[seg]["iou_sum"]  += sub["iou_sum"]
                        merged_thr[seg]["count"]    += sub["count"]

                inv_micro  = _acc_micro(merged_thr["invisible"])
                inv_macro  = _acc_macro(merged_thr["invisible"])
                a_micro    = _acc_micro(merged_thr["amodal"])
                a_macro    = _acc_macro(merged_thr["amodal"])
                print(f"  {thr:>5}  {inv_micro:>16.4f}  {inv_macro:>16.4f}"
                      f"  {a_micro:>14.4f}  {a_macro:>14.4f}")
                sweep_rows.append({
                    "eval_mode": mode, "threshold": thr,
                    "invisible_miou_micro": inv_micro, "invisible_miou_macro": inv_macro,
                    "amodal_miou_micro": a_micro, "amodal_miou_macro": a_macro,
                })

        if args.thr_sweep_csv:
            os.makedirs(os.path.dirname(os.path.abspath(args.thr_sweep_csv)), exist_ok=True)
            with open(args.thr_sweep_csv, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=[
                    "eval_mode", "threshold",
                    "invisible_miou_micro", "invisible_miou_macro",
                    "amodal_miou_micro", "amodal_miou_macro",
                ])
                writer.writeheader()
                writer.writerows(sweep_rows)
            print(f"\n  [csv] threshold sweep written to {args.thr_sweep_csv}")

        print("=" * 70)

    print()
    print("=" * 70)
    print(f"  ckpt        : {args.ckpt}")
    print(f"  model_type  : {args.model_type}")
    print(f"  mask_source : {mask_source}")
    if args.mask_from_rgb:
        print(f"  rgb_mask_threshold: {args.rgb_mask_threshold}")
    else:
        print(f"  model_mask_threshold: {args.model_mask_threshold}")
    print(f"  eval_mode   : {args.eval_mode}")
    print(f"  n_samples   : {args.n_samples}  aggregation={args.aggregation}")
    print(f"  ddim_steps  : {args.ddim_steps}  scale={args.guidance_scale}")
    print(f"  da3_guidance: {args.da3_guidance}" + (f"  tau={args.da3_tau}  da3_scale={args.da3_scale}" if args.da3_guidance else ""))

    summary: Dict[str, Any] = {
        "ckpt": args.ckpt,
        "model_type": args.model_type,
        "mask_source": mask_source,
        "model_mask_threshold": args.model_mask_threshold,
        "seg_unet_on_input": bool(args.seg_unet_on_input),
        "seg_unet_input_mode": args.seg_unet_input_mode,
        "report_sigma_mask": bool(args.report_sigma_mask),
        "report_rgb_mask": bool(args.report_rgb_mask),
        "report_or_visible": bool(args.report_or_visible),
        "rgb_mask_threshold": args.rgb_mask_threshold,
        "occ_bin_edges": occ_edges,
        "occ_bin_labels": occ_labels,
        "eval_mode": args.eval_mode,
        "n_samples": args.n_samples,
        "aggregation": args.aggregation,
        "ddim_steps": args.ddim_steps,
        "guidance_scale": args.guidance_scale,
        "rgb_target_root": args.rgb_target_root,
        "modes": {},
    }

    all_occ_rows: List[Dict[str, Any]] = []
    for mode in eval_modes:
        amodal    = _merge_mode(mode, "amodal")
        invisible = _merge_mode(mode, "invisible")
        visible   = _merge_mode(mode, "visible")
        rgb       = _merge_rgb(mode)
        processed = sum(r["mode_accs"].get(mode, {}).get("processed", 0) for r in ok)
        skipped   = sum(r["mode_accs"].get(mode, {}).get("skipped",   0) for r in ok)
        skipped_nv = sum(r["mode_accs"].get(mode, {}).get("skipped_no_visible", 0) for r in ok)

        fp_micro = (invisible["fp_outside_px"] / invisible["pred_hidden_px"]
                    if invisible["pred_hidden_px"] > 0 else float("nan"))
        fp_macro = (invisible["fp_outside_rate_sum"] / invisible["fp_outside_count"]
                    if invisible["fp_outside_count"] > 0 else float("nan"))
        up_micro = (invisible["fn_hidden_px"] / invisible["gt_inv_px"]
                    if invisible["gt_inv_px"] > 0 else float("nan"))
        up_macro = (invisible["underpred_rate_sum"] / invisible["underpred_count"]
                    if invisible["underpred_count"] > 0 else float("nan"))
        dist_metrics = _compute_distribution_metrics(
            args.image_metrics_dir, mode, args.device, args.compute_fid, args.compute_kid
        )

        summary["modes"][mode] = {
            "processed": processed,
            "skipped": skipped,
            "skipped_no_visible": skipped_nv,
            "invisible_miou_micro": _acc_micro(invisible),
            "invisible_miou_macro": _acc_macro(invisible),
            "invisible_dice": _acc_dice(invisible),
            "invisible_boundary_f": _acc_boundary_f(invisible),
            "amodal_miou_micro": _acc_micro(amodal),
            "amodal_miou_macro": _acc_macro(amodal),
            "amodal_dice": _acc_dice(amodal),
            "amodal_boundary_f": _acc_boundary_f(amodal),
            "visible_miou_micro": _acc_micro(visible),
            "visible_miou_macro": _acc_macro(visible),
            "visible_dice": _acc_dice(visible),
            "visible_boundary_f": _acc_boundary_f(visible),
            "rgb_visible_l1": _rgb_acc_mean(rgb, "visible_l1"),
            "rgb_visible_psnr": _rgb_acc_mean(rgb, "visible_psnr"),
            "rgb_visible_ssim": _rgb_acc_mean(rgb, "visible_ssim"),
            "rgb_l1": _rgb_acc_mean(rgb, "l1"),
            "rgb_psnr": _rgb_acc_mean(rgb, "psnr"),
            "rgb_ssim": _rgb_acc_mean(rgb, "ssim"),
            "rgb_lpips": _rgb_acc_mean(rgb, "lpips"),
            "rgb_fid": dist_metrics["fid"],
            "rgb_kid_mean": dist_metrics["kid_mean"],
            "rgb_kid_std": dist_metrics["kid_std"],
            "fp_outside_rate_micro": fp_micro,
            "fp_outside_rate_macro": fp_macro,
            "underpred_rate_micro": up_micro,
            "underpred_rate_macro": up_macro,
        }

        print(f"\n  [{mode}]")
        print(f"  processed              : {processed}")
        print(f"  skipped                : {skipped}  (no_visible={skipped_nv})")
        print(f"  invisible_mIoU_micro   : {_acc_micro(invisible):.4f}   ← main metric")
        print(f"  invisible_mIoU_macro   : {_acc_macro(invisible):.4f}")
        print(f"  invisible_Dice         : {_acc_dice(invisible):.4f}")
        print(f"  invisible_boundary_F   : {_acc_boundary_f(invisible):.4f}   (tol={BOUNDARY_F_TOL}px)")
        print(f"  amodal_mIoU_micro      : {_acc_micro(amodal):.4f}")
        print(f"  amodal_mIoU_macro      : {_acc_macro(amodal):.4f}")
        print(f"  amodal_Dice            : {_acc_dice(amodal):.4f}")
        print(f"  amodal_boundary_F      : {_acc_boundary_f(amodal):.4f}   (tol={BOUNDARY_F_TOL}px)")
        print(f"  visible_mIoU_micro     : {_acc_micro(visible):.4f}")
        print(f"  visible_mIoU_macro     : {_acc_macro(visible):.4f}")
        print(f"  visible_Dice           : {_acc_dice(visible):.4f}")
        print(f"  visible_boundary_F     : {_acc_boundary_f(visible):.4f}   (tol={BOUNDARY_F_TOL}px)")
        print(f"  rgb_visible_l1         : {_rgb_acc_mean(rgb, 'visible_l1'):.6f}   (prediction vs input visible region)")
        print(f"  rgb_visible_psnr       : {_rgb_acc_mean(rgb, 'visible_psnr'):.4f}")
        print(f"  rgb_visible_ssim       : {_rgb_acc_mean(rgb, 'visible_ssim'):.6f}")
        print(f"  rgb_l1                 : {_rgb_acc_mean(rgb, 'l1'):.6f}   (requires --rgb_target_root)")
        print(f"  rgb_psnr               : {_rgb_acc_mean(rgb, 'psnr'):.4f}   (requires --rgb_target_root)")
        print(f"  rgb_ssim               : {_rgb_acc_mean(rgb, 'ssim'):.6f}   (requires --rgb_target_root)")
        print(f"  rgb_lpips              : {_rgb_acc_mean(rgb, 'lpips'):.6f}   (requires --rgb_target_root --compute_lpips)")
        print(f"  rgb_fid                : {dist_metrics['fid']:.4f}   (requires --rgb_target_root --compute_fid)")
        print(f"  rgb_kid_mean           : {dist_metrics['kid_mean']:.6f}   (requires --rgb_target_root --compute_kid)")
        print(f"  rgb_kid_std            : {dist_metrics['kid_std']:.6f}   (requires --rgb_target_root --compute_kid)")
        print(f"  fp_outside_rate_micro  : {fp_micro:.4f}   (pred_hidden outside GT inv / pred_hidden)")
        print(f"  fp_outside_rate_macro  : {fp_macro:.4f}")
        print(f"  underpred_rate_micro   : {up_micro:.4f}   (GT inv missed / GT inv)")
        print(f"  underpred_rate_macro   : {up_macro:.4f}")
        for _k in BND_BAND_KS:
            _pos = invisible.get(f"band_pos_px_k{_k}", 0)
            _neg = invisible.get(f"band_neg_px_k{_k}", 0)
            _hit = invisible.get(f"band_pos_hit_px_k{_k}", 0)
            _fp  = invisible.get(f"band_neg_fp_px_k{_k}", 0)
            pos_recall = _hit / _pos if _pos > 0 else float("nan")
            neg_fpr    = _fp  / _neg if _neg > 0 else float("nan")
            print(f"  pos_bnd_recall  k={_k:2d}   : {pos_recall:.4f}   (expansion hit rate at positive boundary)")
            print(f"  neg_bnd_fpr     k={_k:2d}   : {neg_fpr:.4f}   (false expansion rate at negative boundary)")

        # ── NB-FER curve ──────────────────────────────────────────────���───
        print(f"  NB-FER curve  (δ values: {list(nb_fer_deltas)})")
        for _d in nb_fer_deltas:
            print(f"    δ={_d:g}   {'r':>4}   {'NB-FER_micro':>14}   {'NB-FER_macro':>14}   {'Rneg_px':>10}")
            for _r in nb_fer_rs:
                _k       = _nbfer_key(_r, _d)
                _rneg    = amodal.get(f"nbfer_rneg_px_{_k}", 0)
                _pred_in = amodal.get(f"nbfer_pred_in_rneg_px_{_k}", 0)
                _cnt     = amodal.get(f"nbfer_count_{_k}", 0)
                _micro   = _pred_in / _rneg if _rneg > 0 else float("nan")
                _macro   = amodal.get(f"nbfer_sum_{_k}", 0.0) / _cnt if _cnt > 0 else float("nan")
                _micro_s = f"{_micro:.4f}" if np.isfinite(_micro) else "  nan"
                _macro_s = f"{_macro:.4f}" if np.isfinite(_macro) else "  nan"
                print(f"              {_r:>4}   {_micro_s:>14}   {_macro_s:>14}   {_rneg:>10d}")

        # ── Sigma-latent mask (diffusion UNet's direct amodal prediction) ──
        sigma_amodal    = _merge_side("sigma_accs", mode, "amodal")
        sigma_invisible = _merge_side("sigma_accs", mode, "invisible")
        sigma_visible   = _merge_side("sigma_accs", mode, "visible")
        if sigma_amodal["count"] > 0:
            summary["modes"][mode].update({
                "sigma_amodal_miou_micro":    _acc_micro(sigma_amodal),
                "sigma_amodal_miou_macro":    _acc_macro(sigma_amodal),
                "sigma_amodal_dice":          _acc_dice(sigma_amodal),
                "sigma_invisible_miou_micro": _acc_micro(sigma_invisible),
                "sigma_invisible_miou_macro": _acc_macro(sigma_invisible),
                "sigma_invisible_dice":       _acc_dice(sigma_invisible),
                "sigma_visible_miou_micro":   _acc_micro(sigma_visible),
                "sigma_visible_miou_macro":   _acc_macro(sigma_visible),
            })
            print(f"  ── sigma-latent mask (diffusion direct, same z_0 samples) ──")
            print(f"  sigma_invisible_mIoU_micro : {_acc_micro(sigma_invisible):.4f}")
            print(f"  sigma_invisible_mIoU_macro : {_acc_macro(sigma_invisible):.4f}")
            print(f"  sigma_amodal_mIoU_micro    : {_acc_micro(sigma_amodal):.4f}")
            print(f"  sigma_amodal_mIoU_macro    : {_acc_macro(sigma_amodal):.4f}")
            print(f"  sigma_visible_mIoU_micro   : {_acc_micro(sigma_visible):.4f}")

        # ── Union-with-visible variant (pred ∪ Mv; invisible is invariant) ──
        orvis_amodal = _merge_side("orvis_accs", mode, "amodal")
        if orvis_amodal["count"] > 0:
            summary["modes"][mode].update({
                "orvis_amodal_miou_micro": _acc_micro(orvis_amodal),
                "orvis_amodal_miou_macro": _acc_macro(orvis_amodal),
                "orvis_amodal_dice":       _acc_dice(orvis_amodal),
            })
            print(f"  ── main mask ∪ GT visible (invisible unchanged, visible ≡ 1) ──")
            print(f"  orvis_amodal_mIoU_micro : {_acc_micro(orvis_amodal):.4f}")
            print(f"  orvis_amodal_mIoU_macro : {_acc_macro(orvis_amodal):.4f}")
        sigma_orvis_amodal = _merge_side("sigma_orvis_accs", mode, "amodal")
        if sigma_orvis_amodal["count"] > 0:
            summary["modes"][mode].update({
                "sigma_orvis_amodal_miou_micro": _acc_micro(sigma_orvis_amodal),
                "sigma_orvis_amodal_miou_macro": _acc_macro(sigma_orvis_amodal),
            })
            print(f"  sigma_orvis_amodal_mIoU_micro : {_acc_micro(sigma_orvis_amodal):.4f}")
            print(f"  sigma_orvis_amodal_mIoU_macro : {_acc_macro(sigma_orvis_amodal):.4f}")

        # ── RGB-threshold mask (white-bg readout of the same completions) ──
        rgbthr_amodal    = _merge_side("rgbthr_accs", mode, "amodal")
        rgbthr_invisible = _merge_side("rgbthr_accs", mode, "invisible")
        rgbthr_visible   = _merge_side("rgbthr_accs", mode, "visible")
        if rgbthr_amodal["count"] > 0:
            summary["modes"][mode].update({
                "rgbthr_amodal_miou_micro":    _acc_micro(rgbthr_amodal),
                "rgbthr_amodal_miou_macro":    _acc_macro(rgbthr_amodal),
                "rgbthr_invisible_miou_micro": _acc_micro(rgbthr_invisible),
                "rgbthr_invisible_miou_macro": _acc_macro(rgbthr_invisible),
                "rgbthr_visible_miou_micro":   _acc_micro(rgbthr_visible),
            })
            print(f"  ── rgb-threshold mask (white-bg thr={args.rgb_mask_threshold:g}, same completions) ──")
            print(f"  rgbthr_invisible_mIoU_micro : {_acc_micro(rgbthr_invisible):.4f}")
            print(f"  rgbthr_invisible_mIoU_macro : {_acc_macro(rgbthr_invisible):.4f}")
            print(f"  rgbthr_amodal_mIoU_micro    : {_acc_micro(rgbthr_amodal):.4f}")
            print(f"  rgbthr_amodal_mIoU_macro    : {_acc_macro(rgbthr_amodal):.4f}")
            print(f"  rgbthr_visible_mIoU_micro   : {_acc_micro(rgbthr_visible):.4f}")

            if args.rgb_mask_thresholds:
                print(f"  ── rgb-threshold sweep (same completions) ──")
                print(f"  {'thr':>5}  {'inv_mIoU_micro':>15}  {'inv_mIoU_macro':>15}"
                      f"  {'amodal_micro':>13}  {'amodal_macro':>13}")
                rgbthr_sweep_rows = []
                for thr in args.rgb_mask_thresholds:
                    merged_thr: Dict[str, Any] = {
                        k: _empty_acc() for k in ("amodal", "invisible", "visible")
                    }
                    for r in ok:
                        r_thr = r.get("rgbthr_thr_accs", {}).get(mode, {}).get(thr, {})
                        for seg in ("amodal", "invisible", "visible"):
                            sub = r_thr.get(seg, _empty_acc())
                            for f in _MERGE_FIELDS:
                                merged_thr[seg][f] += sub.get(f, 0)
                    row = {
                        "eval_mode": mode, "threshold": thr,
                        "invisible_miou_micro": _acc_micro(merged_thr["invisible"]),
                        "invisible_miou_macro": _acc_macro(merged_thr["invisible"]),
                        "amodal_miou_micro": _acc_micro(merged_thr["amodal"]),
                        "amodal_miou_macro": _acc_macro(merged_thr["amodal"]),
                    }
                    rgbthr_sweep_rows.append(row)
                    print(f"  {thr:>5g}  {row['invisible_miou_micro']:>15.4f}"
                          f"  {row['invisible_miou_macro']:>15.4f}"
                          f"  {row['amodal_miou_micro']:>13.4f}"
                          f"  {row['amodal_miou_macro']:>13.4f}")
                summary["modes"][mode]["rgbthr_sweep"] = rgbthr_sweep_rows

        # ── Occlusion-ratio-binned metrics ────────────────────────────────
        occ_merged        = _merge_occ("occ_accs", mode)
        sigma_occ_merged  = _merge_occ("sigma_occ_accs", mode)
        rgbthr_occ_merged = _merge_occ("rgbthr_occ_accs", mode)
        has_sigma_occ  = any(b["amodal"]["count"] > 0 for b in sigma_occ_merged)
        has_rgbthr_occ = any(b["amodal"]["count"] > 0 for b in rgbthr_occ_merged)
        occ_rows = []
        print(f"  ── metrics by occlusion ratio (GT invisible / GT amodal) ──")
        header = (f"  {'occ_bin':>13}  {'n':>6}  {'amodal_micro':>13}  {'amodal_macro':>13}"
                  f"  {'inv_micro':>10}  {'inv_macro':>10}")
        if has_sigma_occ:
            header += f"  {'sig_amod_micro':>15}  {'sig_inv_micro':>14}"
        if has_rgbthr_occ:
            header += f"  {'rgbthr_amod_micro':>18}  {'rgbthr_inv_micro':>17}"
        print(header)
        print("  " + "-" * (len(header) - 2))
        for i, label in enumerate(occ_labels):
            b  = occ_merged[i]
            sb = sigma_occ_merged[i]
            rb = rgbthr_occ_merged[i]
            row = {
                "eval_mode": mode,
                "occ_bin": label,
                "n": b["amodal"]["count"],
                "amodal_miou_micro": _acc_micro(b["amodal"]),
                "amodal_miou_macro": _acc_macro(b["amodal"]),
                "invisible_miou_micro": _acc_micro(b["invisible"]),
                "invisible_miou_macro": _acc_macro(b["invisible"]),
                "sigma_amodal_miou_micro": _acc_micro(sb["amodal"]) if has_sigma_occ else float("nan"),
                "sigma_invisible_miou_micro": _acc_micro(sb["invisible"]) if has_sigma_occ else float("nan"),
                "rgbthr_amodal_miou_micro": _acc_micro(rb["amodal"]) if has_rgbthr_occ else float("nan"),
                "rgbthr_invisible_miou_micro": _acc_micro(rb["invisible"]) if has_rgbthr_occ else float("nan"),
            }
            occ_rows.append(row)
            line = (f"  {label:>13}  {row['n']:>6d}  {row['amodal_miou_micro']:>13.4f}"
                    f"  {row['amodal_miou_macro']:>13.4f}  {row['invisible_miou_micro']:>10.4f}"
                    f"  {row['invisible_miou_macro']:>10.4f}")
            if has_sigma_occ:
                line += (f"  {row['sigma_amodal_miou_micro']:>15.4f}"
                         f"  {row['sigma_invisible_miou_micro']:>14.4f}")
            if has_rgbthr_occ:
                line += (f"  {row['rgbthr_amodal_miou_micro']:>18.4f}"
                         f"  {row['rgbthr_invisible_miou_micro']:>17.4f}")
            print(line)
        summary["modes"][mode]["occlusion_bins"] = occ_rows
        all_occ_rows.extend(occ_rows)

    # ── Occlusion-ratio bin CSV ────────────────────────────────────────────
    if args.sample_metrics_csv and all_occ_rows:
        _base, _ext = os.path.splitext(args.sample_metrics_csv)
        _occ_csv = f"{_base}_occlusion_bins.csv"
        with open(_occ_csv, "w", newline="") as _f:
            _w = csv.DictWriter(_f, fieldnames=[
                "eval_mode", "occ_bin", "n",
                "amodal_miou_micro", "amodal_miou_macro",
                "invisible_miou_micro", "invisible_miou_macro",
                "sigma_amodal_miou_micro", "sigma_invisible_miou_micro",
                "rgbthr_amodal_miou_micro", "rgbthr_invisible_miou_micro",
            ])
            _w.writeheader()
            for _row in all_occ_rows:
                _w.writerow({
                    k: (f"{v:.6f}" if isinstance(v, float) else v)
                    for k, v in _row.items()
                })
        print(f"\n  [occ] occlusion-bin CSV saved to {_occ_csv}")

    # ── NB-FER curve CSV (for all modes, easy Excel import) ───────────────
    if args.sample_metrics_csv and nb_fer_rs:
        _base, _ext = os.path.splitext(args.sample_metrics_csv)
        _nb_fer_csv = f"{_base}_nb_fer_curve.csv"
        with open(_nb_fer_csv, "w", newline="") as _f:
            _w = csv.DictWriter(_f, fieldnames=[
                "eval_mode", "delta", "r",
                "nb_fer_micro", "nb_fer_macro",
                "rneg_px_total", "pred_in_rneg_px_total", "n_instances",
            ])
            _w.writeheader()
            for _mode in eval_modes:
                _amodal = _merge_mode(_mode, "amodal")
                for _d in nb_fer_deltas:
                    for _r in nb_fer_rs:
                        _k       = _nbfer_key(_r, _d)
                        _rneg    = _amodal.get(f"nbfer_rneg_px_{_k}", 0)
                        _pred_in = _amodal.get(f"nbfer_pred_in_rneg_px_{_k}", 0)
                        _cnt     = _amodal.get(f"nbfer_count_{_k}", 0)
                        _micro   = _pred_in / _rneg if _rneg > 0 else float("nan")
                        _macro   = _amodal.get(f"nbfer_sum_{_k}", 0.0) / _cnt if _cnt > 0 else float("nan")
                        _w.writerow({
                            "eval_mode":             _mode,
                            "delta":                 _d,
                            "r":                     _r,
                            "nb_fer_micro":          f"{_micro:.6f}" if np.isfinite(_micro) else "nan",
                            "nb_fer_macro":          f"{_macro:.6f}" if np.isfinite(_macro) else "nan",
                            "rneg_px_total":         _rneg,
                            "pred_in_rneg_px_total": _pred_in,
                            "n_instances":           _cnt,
                        })
        print(f"\n  [nb_fer] curve CSV saved to {_nb_fer_csv}")

    if args.metrics_summary_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.metrics_summary_json)), exist_ok=True)
        with open(args.metrics_summary_json, "w") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
        print(f"\n  [json] metrics summary written to {args.metrics_summary_json}")

    print("=" * 70)


if __name__ == "__main__":
    main()
