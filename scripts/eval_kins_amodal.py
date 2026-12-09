#!/usr/bin/env python3
"""Evaluate pix2gestalt/disentangled models on KINS amodal segmentation.

KINS fields:
  update_test_2020.json:
    a_segm = amodal mask
    i_segm = inmodal/visible mask

Metrics:
  amodal_mIoU_micro / macro
  visible_mIoU_micro / macro
  invisible_mIoU_micro / macro
"""

import argparse
import csv
import json
import os
import sys
import traceback
from collections import defaultdict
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

from scripts.sample_disentangled import infer_with_model, infer_with_model_pix2gestalt, load_model_from_config

try:
    from pycocotools import mask as mask_utils
except ImportError as exc:
    raise ImportError("pycocotools is required for KINS evaluation") from exc


def segmentation_to_mask(segmentation: Any, height: int, width: int) -> Optional[np.ndarray]:
    if segmentation is None:
        return None
    if isinstance(segmentation, dict):
        mask = mask_utils.decode(segmentation)
    elif isinstance(segmentation, list):
        if not segmentation:
            return None
        if all(isinstance(x, (int, float)) for x in segmentation):
            segmentation = [segmentation]
        rles = mask_utils.frPyObjects(segmentation, height, width)
        mask = mask_utils.decode(mask_utils.merge(rles))
    else:
        return None
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return (mask > 0).astype(np.uint8)


def mask_from_rgb_completion(
    rgb: np.ndarray,
    visible_mask: np.ndarray,
    threshold: float = 250,
) -> np.ndarray:
    """Extract an amodal mask from generated RGB by thresholding non-white pixels."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, pred_mask = cv2.threshold(gray, float(threshold), 255, cv2.THRESH_BINARY_INV)
    return (pred_mask > 0) | visible_mask.astype(bool)


def load_kins(annotation_json: str) -> Tuple[Dict[int, dict], List[dict]]:
    with open(annotation_json, "r") as handle:
        data = json.load(handle)
    images_by_id = {img["id"]: img for img in data.get("images", [])}
    return images_by_id, data.get("annotations", [])


def assert_original_pix2gestalt_config(config: OmegaConf, model: torch.nn.Module) -> None:
    """Fail fast if a disentangled or geometry-guided model is passed by accident."""
    params = config.model.params
    unet_params = params.unet_config.params

    target = str(config.model.target)
    channels = int(params.get("channels", -1))
    in_channels = int(unet_params.get("in_channels", -1))
    out_channels = int(unet_params.get("out_channels", -1))

    if not target.endswith("LatentDiffusion"):
        raise ValueError(f"Expected original LatentDiffusion target, got {target}")
    if channels != 4 or in_channels != 12 or out_channels != 4:
        raise ValueError(
            "Expected original Pix2Gestalt dimensions "
            f"(channels=4, unet in_channels=12, out_channels=4), got "
            f"channels={channels}, in_channels={in_channels}, out_channels={out_channels}"
        )

    forbidden_config_keys = (
        "sigma_repr",
        "sigma_scale",
        "use_da3_concat",
        "use_da3_sigma_head",
        "geom_stage_config",
    )
    present = [key for key in forbidden_config_keys if key in params]
    if present:
        raise ValueError(f"Config contains non-baseline Pix2Gestalt keys: {present}")

    if bool(getattr(model, "use_da3_concat", False)) or bool(getattr(model, "use_da3_sigma_head", False)):
        raise ValueError("Loaded model has DA3 geometry flags enabled")
    if getattr(model.model.diffusion_model, "use_disentangled_head", False):
        raise ValueError("Loaded UNet uses disentangled head; expected original Pix2Gestalt head")


def _iou(pred: np.ndarray, gt: np.ndarray) -> Tuple[int, int, float]:
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)
    inter = int(np.logical_and(pred_b, gt_b).sum())
    union = int(np.logical_or(pred_b, gt_b).sum())
    return inter, union, (float(inter) / float(union) if union > 0 else float("nan"))


BND_F_TOL = 2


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
    return mask_u8.astype(bool) & ~eroded.astype(bool)


def _boundary_f1(pred: np.ndarray, gt: np.ndarray, tolerance_px: int = BND_F_TOL) -> float:
    pred_bnd = _mask_boundary(pred)
    gt_bnd = _mask_boundary(gt)
    pred_count = int(pred_bnd.sum())
    gt_count = int(gt_bnd.sum())
    if pred_count == 0 and gt_count == 0:
        return float("nan")
    if pred_count == 0 or gt_count == 0:
        return 0.0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance_px + 1, 2 * tolerance_px + 1))
    pred_dil = cv2.dilate(pred_bnd.astype(np.uint8), kernel).astype(bool)
    gt_dil = cv2.dilate(gt_bnd.astype(np.uint8), kernel).astype(bool)
    precision = int((pred_bnd & gt_dil).sum()) / float(pred_count)
    recall = int((gt_bnd & pred_dil).sum()) / float(gt_count)
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _rgb_metrics(pred_rgb: np.ndarray, gt_rgb: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    pred = pred_rgb.astype(np.float32) / 255.0
    gt = gt_rgb.astype(np.float32) / 255.0
    if mask is not None:
        m = mask.astype(bool)
        if m.sum() == 0:
            return {"l1": float("nan"), "psnr": float("nan")}
        diff = pred[m] - gt[m]
    else:
        diff = pred - gt
    l1 = float(np.abs(diff).mean())
    mse = float(np.mean(diff ** 2))
    psnr = float(-10.0 * np.log10(max(mse, 1e-12)))
    return {"l1": l1, "psnr": psnr}


def _empty_rgb_acc() -> Dict[str, Any]:
    return {
        "visible_l1_sum": 0.0, "visible_psnr_sum": 0.0, "visible_count": 0,
        "l1_sum": 0.0, "psnr_sum": 0.0, "lpips_sum": 0.0, "target_count": 0, "lpips_count": 0,
    }


def _rgb_acc_update(acc: Dict[str, Any], metrics: Dict[str, float], prefix: str = "") -> None:
    l1 = metrics.get("l1", float("nan"))
    psnr = metrics.get("psnr", float("nan"))
    lp = metrics.get("lpips", float("nan"))
    if np.isfinite(l1) and np.isfinite(psnr):
        if prefix == "visible_":
            acc["visible_l1_sum"] += l1
            acc["visible_psnr_sum"] += psnr
            acc["visible_count"] += 1
        else:
            acc["l1_sum"] += l1
            acc["psnr_sum"] += psnr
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


def _resolve_rgb_target(rgb_target_root: str, file_name: str) -> Optional[str]:
    if not rgb_target_root:
        return None
    for path in (
        os.path.join(rgb_target_root, file_name),
        os.path.join(rgb_target_root, os.path.basename(file_name)),
    ):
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


def majority_vote(masks: List[np.ndarray]) -> np.ndarray:
    return (np.stack(masks, 0).astype(np.float32).mean(0) >= 0.5).astype(np.uint8)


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
    return {"inter": 0, "union": 0, "iou_sum": 0.0, "dice_sum": 0.0, "boundary_f_sum": 0.0, "count": 0}


def _acc_update(acc: Dict[str, Any], inter: int, union: int, dice: float = float("nan"), boundary_f: float = float("nan")) -> None:
    if union == 0:
        return
    acc["inter"] += inter
    acc["union"] += union
    acc["iou_sum"] += float(inter) / float(union)
    if np.isfinite(dice):
        acc["dice_sum"] += float(dice)
    if np.isfinite(boundary_f):
        acc["boundary_f_sum"] += float(boundary_f)
    acc["count"] += 1


def _acc_micro(acc: Dict[str, Any]) -> float:
    return acc["inter"] / acc["union"] if acc["union"] > 0 else 0.0


def _acc_macro(acc: Dict[str, Any]) -> float:
    return acc["iou_sum"] / acc["count"] if acc["count"] > 0 else 0.0


def _acc_dice(acc: Dict[str, Any]) -> float:
    return acc["dice_sum"] / acc["count"] if acc["count"] > 0 else 0.0


def _acc_boundary_f(acc: Dict[str, Any]) -> float:
    return acc["boundary_f_sum"] / acc["count"] if acc["count"] > 0 else 0.0


def _shard_csv_path(base_csv: str, rank: int) -> str:
    root, ext = os.path.splitext(base_csv)
    return f"{root}.rank{rank}{ext or '.csv'}"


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
    print(f"[csv] merged {len(existing)} shards -> {base_csv}")


def _state_path(state_dir: str, rank: int) -> str:
    return os.path.join(state_dir, f"rank{rank}.json")


def _load_resume_state(state_dir: str, rank: int) -> Tuple[Optional[int], Optional[Dict[str, Any]]]:
    if not state_dir:
        return None, None
    path = _state_path(state_dir, rank)
    if not os.path.exists(path):
        return None, None
    with open(path, "r") as handle:
        state = json.load(handle)
    return state.get("last_completed_ann_idx"), state.get("mode_accs")


def _ensure_metric_schema(mode_accs: Dict[str, Any]) -> Dict[str, Any]:
    for mode, accs in mode_accs.items():
        accs.setdefault("rgb", _empty_rgb_acc())
        for key in ("amodal", "visible", "invisible"):
            metric_acc = accs.setdefault(key, _empty_acc())
            metric_acc.setdefault("dice_sum", 0.0)
            metric_acc.setdefault("boundary_f_sum", 0.0)
        accs.setdefault("processed", 0)
        accs.setdefault("skipped", 0)
    return mode_accs


def _save_resume_state(
    state_dir: str,
    rank: int,
    last_completed_ann_idx: int,
    mode_accs: Dict[str, Any],
) -> None:
    if not state_dir:
        return
    os.makedirs(state_dir, exist_ok=True)
    path = _state_path(state_dir, rank)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as handle:
        json.dump(
            {
                "rank": rank,
                "last_completed_ann_idx": last_completed_ann_idx,
                "mode_accs": mode_accs,
            },
            handle,
            indent=2,
        )
    os.replace(tmp_path, path)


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


def _save_sample_pred_masks(out_dir: str, tag: str, pred_masks: List[np.ndarray]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for sample_idx, pred_mask in enumerate(pred_masks):
        mask_u8 = (pred_mask > 0).astype(np.uint8) * 255
        out_path = os.path.join(out_dir, f"{tag}_sample{sample_idx:02d}_pred_amodal.png")
        cv2.imwrite(out_path, mask_u8)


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
    mode_accs = {
        mode: {
            "amodal": _empty_acc(),
            "orvis_amodal": _empty_acc(),
            "visible": _empty_acc(),
            "invisible": _empty_acc(),
            "rgb": _empty_rgb_acc(),
            "processed": 0,
            "skipped": 0,
        }
        for mode in eval_modes
    }
    result = {"rank": rank, "mode_accs": mode_accs, "status": "ok", "error": "", "traceback": ""}

    csv_file = None
    try:
        if args.device.startswith("cuda"):
            device = torch.device(f"cuda:{gpu_ids[rank]}")
            torch.cuda.set_device(device)
        else:
            device = torch.device(args.device)

        config = OmegaConf.load(args.config)
        if getattr(args, "config_overrides", None):
            config = OmegaConf.merge(config, OmegaConf.from_dotlist(args.config_overrides))
        if args.da3_zero_uncond_geom:
            config.model.params.da3_zero_uncond_geom = True
        model = load_model_from_config(config, args.ckpt, device=device)
        if args.model_type == "pix2gestalt":
            assert_original_pix2gestalt_config(config, model)
        model.eval()
        lpips_model = None
        if args.compute_lpips:
            try:
                import lpips
                lpips_model = lpips.LPIPS(net=args.lpips_net).to(device).eval()
            except Exception as exc:
                if rank == 0:
                    print(f"[warn] LPIPS unavailable; continuing without LPIPS: {exc}", flush=True)

        images_by_id, annotations = load_kins(args.annotation_json)
        all_indices = list(range(args.start_index, len(annotations)))
        if args.limit > 0:
            all_indices = all_indices[: args.limit]
        my_indices = all_indices[rank::world_size]
        resume_ann_idx, resume_accs = _load_resume_state(args.resume_state_dir, rank)
        if resume_accs is not None:
            mode_accs = _ensure_metric_schema(resume_accs)
        if resume_ann_idx is not None:
            my_indices = [idx for idx in my_indices if idx > int(resume_ann_idx)]
            print(f"[rank{rank}] resume from ann_idx>{resume_ann_idx}; remaining={len(my_indices)}", flush=True)

        csv_writer = None
        if args.sample_metrics_csv:
            csv_path = _shard_csv_path(args.sample_metrics_csv, rank)
            os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
            append_csv = bool(args.resume_state_dir and os.path.exists(csv_path) and os.path.getsize(csv_path) > 0)
            csv_file = open(csv_path, "a" if append_csv else "w", newline="", buffering=1)
            csv_writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "eval_mode", "ann_idx", "image_id", "file_name", "ann_id", "category_id",
                    "amodal_iou", "amodal_dice", "amodal_boundary_f",
                    "visible_iou", "visible_dice", "visible_boundary_f",
                    "invisible_iou", "invisible_dice", "invisible_boundary_f",
                    "rgb_visible_l1", "rgb_visible_psnr", "rgb_l1", "rgb_psnr", "rgb_lpips",
                    "amodal_inter", "amodal_union",
                    "visible_inter", "visible_union",
                    "invisible_inter", "invisible_union",
                    "amodal_area", "visible_area", "invisible_area",
                ] + [f"nbfer_{_nbfer_key(r, d)}"         for d in nb_fer_deltas for r in nb_fer_rs]
                  + [f"nbfer_rneg_px_{_nbfer_key(r, d)}" for d in nb_fer_deltas for r in nb_fer_rs],
            )
            if not append_csv:
                csv_writer.writeheader()

        if args.vis_dir:
            os.makedirs(args.vis_dir, exist_ok=True)

        image_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        vis_saved = defaultdict(int)

        for ann_idx in my_indices:
            ann = annotations[ann_idx]
            image_info = images_by_id.get(ann.get("image_id"))
            if image_info is None:
                for mode in eval_modes:
                    mode_accs[mode]["skipped"] += 1
                continue

            file_name = image_info.get("file_name", "")
            image_path = os.path.join(args.image_root, file_name)
            if not os.path.exists(image_path):
                alt = os.path.join(args.image_root, os.path.basename(file_name))
                image_path = alt if os.path.exists(alt) else ""
            if not image_path:
                for mode in eval_modes:
                    mode_accs[mode]["skipped"] += 1
                continue

            height = int(image_info.get("height", 0))
            width = int(image_info.get("width", 0))
            if height <= 0 or width <= 0:
                for mode in eval_modes:
                    mode_accs[mode]["skipped"] += 1
                continue

            amodal_seg = ann.get("a_segm", ann.get("segmentation"))
            visible_seg = ann.get("i_segm", ann.get("inmodal_seg"))
            amodal_mask = segmentation_to_mask(amodal_seg, height, width)
            visible_mask = segmentation_to_mask(visible_seg, height, width)
            if amodal_mask is None or visible_mask is None or amodal_mask.sum() == 0 or visible_mask.sum() == 0:
                for mode in eval_modes:
                    mode_accs[mode]["skipped"] += 1
                continue

            invisible_mask = np.logical_and(amodal_mask.astype(bool), ~visible_mask.astype(bool)).astype(np.uint8)
            if args.skip_fully_visible and invisible_mask.sum() == 0:
                for mode in eval_modes:
                    mode_accs[mode]["skipped"] += 1
                continue

            if ann.get("image_id") not in image_cache:
                image_bgr = cv2.imread(image_path)
                if image_bgr is None:
                    for mode in eval_modes:
                        mode_accs[mode]["skipped"] += 1
                    continue
                image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                image_resized = cv2.resize(image_rgb, (args.size, args.size), interpolation=cv2.INTER_AREA)
                image_cache[ann.get("image_id")] = (image_rgb, image_resized)
                if len(image_cache) > args.image_cache_size:
                    image_cache.pop(next(iter(image_cache)))
            else:
                image_rgb, image_resized = image_cache[ann.get("image_id")]

            visible_resized = cv2.resize(
                (visible_mask * 255).astype(np.uint8),
                (args.size, args.size),
                interpolation=cv2.INTER_NEAREST,
            )
            target_rgb = None
            target_path = _resolve_rgb_target(args.rgb_target_root, file_name)
            if target_path is not None:
                target_bgr = cv2.imread(target_path)
                if target_bgr is not None:
                    target_rgb = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2RGB)
                    if target_rgb.shape[:2] != image_rgb.shape[:2]:
                        target_rgb = cv2.resize(target_rgb, (width, height), interpolation=cv2.INTER_AREA)

            for mode in eval_modes:
                use_ema = mode == "ema"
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
                else:
                    rgb_outputs, mask_outputs, _ = infer_with_model(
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
                        seg_unet_input_mode=args.seg_unet_input_mode,
                        mask_threshold=args.model_mask_threshold,
                        return_mask_probs=True,
                    )
                if not mask_outputs:
                    accs["skipped"] += 1
                    continue

                if args.mask_from_rgb:
                    mask_outputs = [
                        mask_from_rgb_completion(rgb, visible_resized, threshold=args.rgb_mask_threshold)
                        for rgb in rgb_outputs
                    ]

                pred_masks = [
                    cv2.resize(m.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
                    for m in mask_outputs
                ]
                if args.save_sample_pred_masks and args.sample_pred_mask_dir:
                    _save_sample_pred_masks(
                        args.sample_pred_mask_dir,
                        f"{os.path.splitext(os.path.basename(file_name))[0]}_ann{ann.get('id'):06d}_{mode}",
                        pred_masks,
                    )

                selected_idx = 0
                if args.aggregation == "vote" and len(pred_masks) > 1:
                    final_pred = majority_vote(pred_masks)
                    final_rgb = np.mean(np.stack(rgb_outputs, axis=0).astype(np.float32), axis=0).astype(np.uint8)
                elif args.aggregation == "best":
                    scores = [_iou(pm, amodal_mask)[2] for pm in pred_masks]
                    selected_idx = int(np.nanargmax(scores))
                    final_pred = pred_masks[selected_idx]
                    final_rgb = rgb_outputs[selected_idx]
                else:
                    final_pred = pred_masks[0]
                    final_rgb = rgb_outputs[0]
                final_pred = (final_pred > 0).astype(np.uint8)
                final_rgb_orig = cv2.resize(final_rgb, (width, height), interpolation=cv2.INTER_AREA)

                pred_invisible = (final_pred.astype(bool) & ~visible_mask.astype(bool)).astype(np.uint8)
                pred_visible   = (final_pred.astype(bool) &  visible_mask.astype(bool)).astype(np.uint8)

                a_inter, a_union, a_iou = _iou(final_pred, amodal_mask)
                v_inter, v_union, v_iou = _iou(pred_visible, visible_mask)
                i_inter, i_union, i_iou = _iou(pred_invisible, invisible_mask)

                a_dice = _dice(final_pred, amodal_mask)
                v_dice = _dice(pred_visible, visible_mask)
                i_dice = _dice(pred_invisible, invisible_mask)
                a_bf = _boundary_f1(final_pred, amodal_mask)
                v_bf = _boundary_f1(pred_visible, visible_mask)
                i_bf = _boundary_f1(pred_invisible, invisible_mask)

                _acc_update(accs["amodal"], a_inter, a_union, a_dice, a_bf)
                _acc_update(accs["visible"], v_inter, v_union, v_dice, v_bf)
                if invisible_mask.sum() > 0:
                    _acc_update(accs["invisible"], i_inter, i_union, i_dice, i_bf)
                if args.report_or_visible:
                    orvis_pred = (final_pred.astype(bool) | visible_mask.astype(bool)).astype(np.uint8)
                    oa_inter, oa_union, _ = _iou(orvis_pred, amodal_mask)
                    _acc_update(
                        accs.setdefault("orvis_amodal", _empty_acc()),
                        oa_inter, oa_union,
                        _dice(orvis_pred, amodal_mask),
                        _boundary_f1(orvis_pred, amodal_mask),
                    )
                accs["processed"] += 1

                rgb_visible = _rgb_metrics(final_rgb_orig, image_rgb, visible_mask)
                _rgb_acc_update(accs["rgb"], rgb_visible, prefix="visible_")
                rgb_target = {"l1": float("nan"), "psnr": float("nan"), "lpips": float("nan")}
                if target_rgb is not None:
                    rgb_target = _rgb_metrics(final_rgb_orig, target_rgb)
                    rgb_target["lpips"] = _lpips_metric(lpips_model, final_rgb_orig, target_rgb, device)
                    _rgb_acc_update(accs["rgb"], rgb_target)

                # ── NB-FER sweep ──────────────────────────────────────────
                nbfer_stats = _nb_fer_sweep(
                    final_pred, amodal_mask, visible_mask, nb_fer_rs, nb_fer_deltas
                )
                amod_acc = accs["amodal"]
                for (r, delta), stats in nbfer_stats.items():
                    _k = _nbfer_key(r, delta)
                    amod_acc[f"nbfer_rneg_px_{_k}"] = amod_acc.get(f"nbfer_rneg_px_{_k}", 0) + stats["rneg_px"]
                    amod_acc[f"nbfer_pred_in_rneg_px_{_k}"] = amod_acc.get(f"nbfer_pred_in_rneg_px_{_k}", 0) + stats["pred_in_rneg_px"]
                    if stats["rneg_px"] > 0:
                        amod_acc[f"nbfer_sum_{_k}"]   = amod_acc.get(f"nbfer_sum_{_k}", 0.0) + stats["pred_in_rneg_px"] / stats["rneg_px"]
                        amod_acc[f"nbfer_count_{_k}"] = amod_acc.get(f"nbfer_count_{_k}", 0) + 1

                if csv_writer is not None:
                    csv_writer.writerow({
                        "eval_mode": mode,
                        "ann_idx": ann_idx,
                        "image_id": ann.get("image_id"),
                        "file_name": file_name,
                        "ann_id": ann.get("id"),
                        "category_id": ann.get("category_id"),
                        "amodal_iou": f"{a_iou:.4f}" if not np.isnan(a_iou) else "nan",
                        "amodal_dice": f"{a_dice:.4f}" if not np.isnan(a_dice) else "nan",
                        "amodal_boundary_f": f"{a_bf:.4f}" if not np.isnan(a_bf) else "nan",
                        "visible_iou": f"{v_iou:.4f}" if not np.isnan(v_iou) else "nan",
                        "visible_dice": f"{v_dice:.4f}" if not np.isnan(v_dice) else "nan",
                        "visible_boundary_f": f"{v_bf:.4f}" if not np.isnan(v_bf) else "nan",
                        "invisible_iou": f"{i_iou:.4f}" if not np.isnan(i_iou) else "nan",
                        "invisible_dice": f"{i_dice:.4f}" if not np.isnan(i_dice) else "nan",
                        "invisible_boundary_f": f"{i_bf:.4f}" if not np.isnan(i_bf) else "nan",
                        "rgb_visible_l1": f"{rgb_visible['l1']:.6f}" if np.isfinite(rgb_visible["l1"]) else "nan",
                        "rgb_visible_psnr": f"{rgb_visible['psnr']:.4f}" if np.isfinite(rgb_visible["psnr"]) else "nan",
                        "rgb_l1": f"{rgb_target['l1']:.6f}" if np.isfinite(rgb_target["l1"]) else "nan",
                        "rgb_psnr": f"{rgb_target['psnr']:.4f}" if np.isfinite(rgb_target["psnr"]) else "nan",
                        "rgb_lpips": f"{rgb_target['lpips']:.6f}" if np.isfinite(rgb_target["lpips"]) else "nan",
                        "amodal_inter": a_inter,
                        "amodal_union": a_union,
                        "visible_inter": v_inter,
                        "visible_union": v_union,
                        "invisible_inter": i_inter,
                        "invisible_union": i_union,
                        "amodal_area": int(amodal_mask.sum()),
                        "visible_area": int(visible_mask.sum()),
                        "invisible_area": int(invisible_mask.sum()),
                        **{f"nbfer_{_nbfer_key(r, d)}": (
                               f"{nbfer_stats[(r, d)]['pred_in_rneg_px'] / nbfer_stats[(r, d)]['rneg_px']:.6f}"
                               if nbfer_stats[(r, d)]["rneg_px"] > 0 else "nan")
                           for d in nb_fer_deltas for r in nb_fer_rs},
                        **{f"nbfer_rneg_px_{_nbfer_key(r, d)}": nbfer_stats[(r, d)]["rneg_px"]
                           for d in nb_fer_deltas for r in nb_fer_rs},
                    })

                if (
                    args.vis_dir
                    and mode == eval_modes[0]
                    and vis_saved[mode] < args.vis_count
                ):
                    _save_vis(
                        args.vis_dir,
                        f"{os.path.splitext(os.path.basename(file_name))[0]}_ann{ann.get('id'):06d}",
                        image_rgb,
                        visible_mask,
                        amodal_mask,
                        invisible_mask,
                        final_pred,
                        pred_rgb=final_rgb_orig,
                    )
                    vis_saved[mode] += 1

                if args.log_every > 0 and rank == 0 and accs["processed"] % args.log_every == 0:
                    print(
                        f"[rank0 {mode}] processed={accs['processed']} "
                        f"amodal_micro={_acc_micro(accs['amodal']):.4f} "
                        f"visible_micro={_acc_micro(accs['visible']):.4f} "
                        f"invisible_micro={_acc_micro(accs['invisible']):.4f}",
                        flush=True,
                    )

            _save_resume_state(args.resume_state_dir, rank, ann_idx, mode_accs)

    except Exception as exc:
        result["status"] = "error"
        result["error"] = repr(exc)
        result["traceback"] = traceback.format_exc()
    finally:
        if csv_file is not None:
            csv_file.close()
        result_queue.put(result)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate pix2gestalt/disentangled models on KINS amodal segmentation.")
    parser.add_argument("--annotation_json", required=True)
    parser.add_argument("--image_root", required=True)
    parser.add_argument("--config", default="configs/sd-finetune-pix2gestalt-c_concat-256.yaml")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--guidance_scale", type=float, default=2.0)
    parser.add_argument("--model_type", choices=["disentangled", "pix2gestalt"], default="pix2gestalt",
                        help="Model architecture: disentangled or original pix2gestalt baseline")
    parser.add_argument("--mask_from_rgb", action="store_true",
                        help="Derive the amodal mask by thresholding generated RGB non-white pixels")
    parser.add_argument("--rgb_mask_threshold", type=float, default=250,
                        help="Grayscale threshold for --mask_from_rgb; pixels below it are object")
    parser.add_argument("--use_segmentation_unet_mask", action="store_true",
                        help="For disentangled models with segmentation_unet_enabled, evaluate that probability mask")
    parser.add_argument(
        "--seg_unet_input_mode",
        default=None,
        choices=["completion-first", "seg-first", "latent-first", "ddim-latent"],
        help=(
            "Segmentation-UNet input mode. Must match checkpoint training; "
            "ddim-latent also requires matching ddim_steps, guidance_scale and ddim_eta. "
            "Defaults to the loaded model configuration."
        ),
    )
    parser.add_argument("--model_mask_threshold", type=float, default=0.5,
                        help="Probability threshold for disentangled model-mask evaluation")
    parser.add_argument("--da3_guidance", action="store_true",
                        help="Enable DA3 geometric energy guidance at inference time")
    parser.add_argument("--da3_zero_uncond_geom", action="store_true",
                        help="Set da3_zero_uncond_geom in the loaded config before model construction")
    parser.add_argument("--da3_tau", type=float, default=0.05,
                        help="Depth threshold tau for far-background mask")
    parser.add_argument("--da3_scale", type=float, default=300.0,
                        help="Gradient scale for DA3 energy guidance")
    parser.add_argument("--n_samples", type=int, default=3)
    parser.add_argument("--ddim_steps", type=int, default=200)
    parser.add_argument("--ddim_eta", type=float, default=1.0)
    parser.add_argument("--aggregation", choices=["vote", "best", "first"], default="vote")
    parser.add_argument("--eval_mode", choices=["ema", "no_ema", "both"], default="ema")
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--sample_metrics_csv", default="")
    parser.add_argument("--rgb_target_root", default="",
                        help="Optional root with full RGB completion GT using the same file_name layout")
    parser.add_argument("--compute_lpips", action="store_true",
                        help="Compute LPIPS when --rgb_target_root is provided and the lpips package is installed")
    parser.add_argument("--lpips_net", default="alex", choices=["alex", "vgg", "squeeze"])
    parser.add_argument("--vis_dir", default="")
    parser.add_argument("--vis_count", type=int, default=100)
    parser.add_argument("--save_sample_pred_masks", action="store_true",
                        help="Save each per-sample predicted amodal mask before aggregation")
    parser.add_argument("--sample_pred_mask_dir", default="",
                        help="Directory for --save_sample_pred_masks outputs")
    parser.add_argument("--skip_fully_visible", action="store_true")
    parser.add_argument("--report_or_visible", dest="report_or_visible", action="store_true", default=True,
                        help="Report amodal IoU after union with the GT visible mask (orvis); ON by default")
    parser.add_argument("--no_report_or_visible", dest="report_or_visible", action="store_false",
                        help="Disable orvis reporting")
    parser.add_argument("--image_cache_size", type=int, default=8)
    parser.add_argument("--resume_state_dir", default="")
    parser.add_argument("--nbfer_r_list", default="2,4,6,8,10,12,14,16,18,20",
                        help="Comma-separated list of band radii r (pixels) for NB-FER sweep")
    parser.add_argument("--nbfer_delta_list", default="1,2,3",
                        help="Comma-separated δ values for NB-FER: d(p,Bneg)+δ < d(p,Bpos)")
    args, unknown = parser.parse_known_args()
    args.config_overrides = [
        item for item in unknown
        if item != "--" and "=" in item and not item.startswith("--")
    ]
    unexpected = [
        item for item in unknown
        if item != "--" and item not in args.config_overrides
    ]
    if unexpected:
        parser.error(f"unrecognized arguments: {' '.join(unexpected)}")
    return args


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda"):
        gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
        if not gpu_ids:
            raise ValueError("No GPU ids provided via --gpus")
        world_size = len(gpu_ids)
    else:
        gpu_ids = []
        world_size = 1

    mp.set_start_method("spawn", force=True)
    queue: mp.Queue = mp.Queue()

    if world_size == 1:
        run_eval_worker(0, 1, gpu_ids or [0], args, queue)
    else:
        try:
            import clip
            clip.load("ViT-L/14", device="cpu", jit=False)
        except Exception:
            pass
        procs = [
            mp.Process(target=run_eval_worker, args=(rank, world_size, gpu_ids, args, queue))
            for rank in range(world_size)
        ]
        for proc in procs:
            proc.start()
        for proc in procs:
            proc.join()

    results = sorted([queue.get() for _ in range(world_size)], key=lambda item: item["rank"])
    for result in results:
        if result["status"] != "ok":
            print(f"[worker-{result['rank']}] ERROR: {result['error']}")
            print(result["traceback"])

    ok = [result for result in results if result["status"] == "ok"]
    eval_modes = ["no_ema", "ema"] if args.eval_mode == "both" else [args.eval_mode]

    if args.sample_metrics_csv:
        _merge_csv(args.sample_metrics_csv, world_size)

    nb_fer_rs     = tuple(int(x.strip())   for x in args.nbfer_r_list.split(",")     if x.strip())
    nb_fer_deltas = tuple(float(x.strip()) for x in args.nbfer_delta_list.split(",") if x.strip())

    def merge_acc(mode: str, key: str) -> Dict[str, Any]:
        total = _empty_acc()
        for result in ok:
            acc = result["mode_accs"].get(mode, {}).get(key, _empty_acc())
            total["inter"] += acc["inter"]
            total["union"] += acc["union"]
            total["iou_sum"] += acc["iou_sum"]
            total["dice_sum"] += acc.get("dice_sum", 0.0)
            total["boundary_f_sum"] += acc.get("boundary_f_sum", 0.0)
            total["count"] += acc["count"]
            for _d in nb_fer_deltas:
                for _r in nb_fer_rs:
                    _k = _nbfer_key(_r, _d)
                    for _fld in (f"nbfer_rneg_px_{_k}", f"nbfer_pred_in_rneg_px_{_k}", f"nbfer_count_{_k}"):
                        total[_fld] = total.get(_fld, 0) + acc.get(_fld, 0)
                    _fs = f"nbfer_sum_{_k}"
                    total[_fs] = total.get(_fs, 0.0) + acc.get(_fs, 0.0)
        return total

    def merge_rgb(mode: str) -> Dict[str, Any]:
        total = _empty_rgb_acc()
        for result in ok:
            acc = result["mode_accs"].get(mode, {}).get("rgb", _empty_rgb_acc())
            for key in total:
                total[key] += acc.get(key, 0)
        return total

    print()
    print("=" * 70)
    print("  KINS pix2gestalt evaluation")
    print(f"  ckpt        : {args.ckpt}")
    print(f"  annotation  : {args.annotation_json}")
    print(f"  image_root  : {args.image_root}")
    print(f"  n_samples   : {args.n_samples}  aggregation={args.aggregation}")
    print(f"  ddim_steps  : {args.ddim_steps}  scale={args.guidance_scale}")
    print(f"  seg mode    : {args.seg_unet_input_mode or 'model-config'}")

    for mode in eval_modes:
        amodal = merge_acc(mode, "amodal")
        visible = merge_acc(mode, "visible")
        invisible = merge_acc(mode, "invisible")
        orvis_amodal = merge_acc(mode, "orvis_amodal")
        rgb = merge_rgb(mode)
        processed = sum(result["mode_accs"].get(mode, {}).get("processed", 0) for result in ok)
        skipped = sum(result["mode_accs"].get(mode, {}).get("skipped", 0) for result in ok)

        print(f"\n  [{mode}]")
        print(f"  processed              : {processed}")
        print(f"  skipped                : {skipped}")
        print(f"  amodal_mIoU_micro      : {_acc_micro(amodal):.4f}")
        print(f"  amodal_mIoU_macro      : {_acc_macro(amodal):.4f}")
        print(f"  amodal_Dice            : {_acc_dice(amodal):.4f}")
        print(f"  amodal_boundary_F      : {_acc_boundary_f(amodal):.4f}   (tol={BND_F_TOL}px)")
        if args.report_or_visible:
            print(f"  orvis_amodal_mIoU_micro: {_acc_micro(orvis_amodal):.4f}   (pred amodal unioned with GT visible)")
            print(f"  orvis_amodal_mIoU_macro: {_acc_macro(orvis_amodal):.4f}")
        print(f"  visible_mIoU_micro     : {_acc_micro(visible):.4f}")
        print(f"  visible_mIoU_macro     : {_acc_macro(visible):.4f}")
        print(f"  visible_Dice           : {_acc_dice(visible):.4f}")
        print(f"  visible_boundary_F     : {_acc_boundary_f(visible):.4f}   (tol={BND_F_TOL}px)")
        print(f"  invisible_mIoU_micro   : {_acc_micro(invisible):.4f}")
        print(f"  invisible_mIoU_macro   : {_acc_macro(invisible):.4f}")
        print(f"  invisible_Dice         : {_acc_dice(invisible):.4f}")
        print(f"  invisible_boundary_F   : {_acc_boundary_f(invisible):.4f}   (tol={BND_F_TOL}px)")
        print(f"  rgb_visible_l1         : {_rgb_acc_mean(rgb, 'visible_l1'):.6f}   (prediction vs input visible region)")
        print(f"  rgb_visible_psnr       : {_rgb_acc_mean(rgb, 'visible_psnr'):.4f}")
        print(f"  rgb_l1                 : {_rgb_acc_mean(rgb, 'l1'):.6f}   (requires --rgb_target_root)")
        print(f"  rgb_psnr               : {_rgb_acc_mean(rgb, 'psnr'):.4f}   (requires --rgb_target_root)")
        print(f"  rgb_lpips              : {_rgb_acc_mean(rgb, 'lpips'):.6f}   (requires --rgb_target_root --compute_lpips)")

        # ── NB-FER curve ──────────────────────────────────────────────────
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
                _amodal = merge_acc(_mode, "amodal")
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

    print("=" * 70)


if __name__ == "__main__":
    main()
