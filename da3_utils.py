from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parent


def _da3_src_candidates():
    candidates = []
    env_src = os.getenv("DA3_SRC")
    if env_src:
        candidates.append(Path(env_src))
    project_root = os.getenv("PROJECT_ROOT")
    if project_root:
        candidates.append(Path(project_root) / "Depth-Anything-3" / "src")
    candidates.append(REPO_ROOT.parent / "Depth-Anything-3" / "src")
    seen = set()
    ordered = []
    for path in candidates:
        key = str(path)
        if key not in seen:
            seen.add(key)
            ordered.append(path)
    return ordered


DA3_SRC_CANDIDATES = _da3_src_candidates()
DA3_SRC = next((path for path in DA3_SRC_CANDIDATES if path.is_dir()), DA3_SRC_CANDIDATES[0])
if str(DA3_SRC) not in sys.path and DA3_SRC.is_dir():
    sys.path.insert(0, str(DA3_SRC))

os.environ.setdefault("DA3_LOG_LEVEL", "WARN")

try:
    from depth_anything_3.api import DepthAnything3
except ImportError:
    DepthAnything3 = None


_DA3_MODEL_CACHE = {}


def _require_da3():
    if DepthAnything3 is None:
        raise ImportError(
            "Depth Anything 3 is not available. Install Depth Anything 3 or set DA3_SRC to its src directory. "
            f"Checked: {[str(path) for path in DA3_SRC_CANDIDATES]}"
        )


def load_da3_model(model_dir="depth-anything/DA3MONO-LARGE", device="cuda"):
    _require_da3()
    model_dir = os.getenv("GEODE_DA3_MODEL", model_dir)
    key = (model_dir, device)
    if key not in _DA3_MODEL_CACHE:
        model = DepthAnything3.from_pretrained(model_dir).to(device=torch.device(device))
        model.eval()
        _DA3_MODEL_CACHE[key] = model
    return _DA3_MODEL_CACHE[key]


@torch.no_grad()
def run_da3_prediction(
        image,
        model=None,
        model_dir="depth-anything/DA3MONO-LARGE",
        device="cuda",
        export_feat_layers=None,
        process_res=256,
        process_res_method="upper_bound_resize",
    ):
    if model is None:
        model = load_da3_model(model_dir=model_dir, device=device)
    if export_feat_layers is None:
        export_feat_layers = []
    prediction = model.inference(
        [image],
        process_res=process_res,
        process_res_method=process_res_method,
        export_dir=None,
        export_feat_layers=list(export_feat_layers),
    )
    return prediction


def _prediction_depth_to_array(prediction):
    if not hasattr(prediction, "depth") or prediction.depth is None:
        raise KeyError("DA3 prediction did not contain a depth map.")
    depth = np.asarray(prediction.depth, dtype=np.float32)
    if depth.ndim == 3:
        depth = depth[0]
    depth = np.squeeze(depth)
    if depth.ndim != 2:
        raise ValueError(f"Expected DA3 depth map HxW, got {depth.shape}")
    return depth


def _prediction_depth_to_batch_array(prediction, expected_batch=None):
    if not hasattr(prediction, "depth") or prediction.depth is None:
        raise KeyError("DA3 prediction did not contain a depth map.")
    depth = np.asarray(prediction.depth, dtype=np.float32)
    if depth.ndim == 2:
        depth = depth[None, ...]
    elif depth.ndim == 3:
        if expected_batch is not None and depth.shape[0] != expected_batch and depth.shape[-1] == 1:
            depth = depth[..., 0][None, ...]
    elif depth.ndim == 4:
        if depth.shape[1] == 1:
            depth = depth[:, 0]
        elif depth.shape[-1] == 1:
            depth = depth[..., 0]
        else:
            raise ValueError(f"Expected singleton channel in DA3 depth batch, got {depth.shape}")
    else:
        raise ValueError(f"Expected DA3 depth batch with shape BxHxW, got {depth.shape}")
    if depth.ndim != 3:
        raise ValueError(f"Expected DA3 depth batch with shape BxHxW, got {depth.shape}")
    if expected_batch is not None and depth.shape[0] != expected_batch:
        raise ValueError(f"Expected DA3 depth batch size {expected_batch}, got {depth.shape[0]}")
    return depth.astype(np.float32)


@torch.no_grad()
def extract_da3_feature_map(
        image,
        model=None,
        model_dir="depth-anything/DA3MONO-LARGE",
        device="cuda",
        feat_layer=17,
        process_res=256,
        process_res_method="upper_bound_resize",
    ):
    prediction = run_da3_prediction(
        image=image,
        model=model,
        model_dir=model_dir,
        device=device,
        export_feat_layers=[feat_layer],
        process_res=process_res,
        process_res_method=process_res_method,
    )
    key = f"feat_layer_{feat_layer}"
    if key not in prediction.aux:
        raise KeyError(f"Missing DA3 feature '{key}' in prediction aux: {list(prediction.aux.keys())}")
    feat = prediction.aux[key]
    if feat.ndim == 4:
        feat = feat[0]
    if feat.ndim != 3:
        raise ValueError(f"Expected DA3 feature map with shape HxWxC, got {feat.shape}")
    return np.asarray(feat, dtype=np.float32)


@torch.no_grad()
def extract_da3_depth_map(
        image,
        model=None,
        model_dir="depth-anything/DA3MONO-LARGE",
        device="cuda",
        process_res=256,
        process_res_method="upper_bound_resize",
    ):
    prediction = run_da3_prediction(
        image=image,
        model=model,
        model_dir=model_dir,
        device=device,
        export_feat_layers=[],
        process_res=process_res,
        process_res_method=process_res_method,
    )
    return _prediction_depth_to_array(prediction)


@torch.no_grad()
def extract_da3_feature_and_depth(
        image,
        model=None,
        model_dir="depth-anything/DA3MONO-LARGE",
        device="cuda",
        feat_layer=17,
        process_res=256,
        process_res_method="upper_bound_resize",
    ):
    prediction = run_da3_prediction(
        image=image,
        model=model,
        model_dir=model_dir,
        device=device,
        export_feat_layers=[feat_layer],
        process_res=process_res,
        process_res_method=process_res_method,
    )
    key = f"feat_layer_{feat_layer}"
    if key not in prediction.aux:
        raise KeyError(f"Missing DA3 feature '{key}' in prediction aux: {list(prediction.aux.keys())}")
    feat = prediction.aux[key]
    if feat.ndim == 4:
        feat = feat[0]
    if feat.ndim != 3:
        raise ValueError(f"Expected DA3 feature map with shape HxWxC, got {feat.shape}")
    return np.asarray(feat, dtype=np.float32), _prediction_depth_to_array(prediction)


def _to_numpy_image_list(images):
    if torch.is_tensor(images):
        images = images.detach().float().cpu()
        if images.dim() == 3:
            images = images.unsqueeze(0)
        if images.dim() != 4:
            raise ValueError(f"Expected tensor image batch with shape BxCxHxW, got {tuple(images.shape)}")
        images = ((images.permute(0, 2, 3, 1) + 1.0) * 127.5).clamp(0, 255).byte().numpy()
        return [image for image in images]

    images = np.asarray(images)
    if images.ndim == 3:
        images = images[None, ...]
    if images.ndim != 4:
        raise ValueError(f"Expected numpy image batch with shape BxHxWxC, got {images.shape}")
    return [np.asarray(image, dtype=np.uint8) for image in images]


@torch.no_grad()
def extract_da3_feature_batch(
        images,
        model=None,
        model_dir="depth-anything/DA3MONO-LARGE",
        device="cuda",
        feat_layer=17,
        process_res=256,
        process_res_method="upper_bound_resize",
        batch_size=1,
    ):
    if model is None:
        model = load_da3_model(model_dir=model_dir, device=device)

    image_list = _to_numpy_image_list(images)
    batch_size = max(1, int(batch_size))
    outputs = []
    key = f"feat_layer_{feat_layer}"
    for start in range(0, len(image_list), batch_size):
        chunk = image_list[start:start + batch_size]
        prediction = model.inference(
            chunk,
            process_res=process_res,
            process_res_method=process_res_method,
            export_dir=None,
            export_feat_layers=[feat_layer],
        )
        if key not in prediction.aux:
            raise KeyError(f"Missing DA3 feature '{key}' in prediction aux: {list(prediction.aux.keys())}")
        feat = prediction.aux[key]
        if feat.ndim == 3:
            feat = feat[None, ...]
        if feat.ndim != 4:
            raise ValueError(f"Expected DA3 feature batch with shape BxHxWxC, got {feat.shape}")
        outputs.append(np.asarray(feat, dtype=np.float32))

    features = np.concatenate(outputs, axis=0)
    return torch.from_numpy(features).permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def extract_da3_depth_batch(
        images,
        model=None,
        model_dir="depth-anything/DA3MONO-LARGE",
        device="cuda",
        process_res=256,
        process_res_method="upper_bound_resize",
        batch_size=1,
    ):
    if model is None:
        model = load_da3_model(model_dir=model_dir, device=device)

    image_list = _to_numpy_image_list(images)
    batch_size = max(1, int(batch_size))
    outputs = []
    for start in range(0, len(image_list), batch_size):
        chunk = image_list[start:start + batch_size]
        prediction = model.inference(
            chunk,
            process_res=process_res,
            process_res_method=process_res_method,
            export_dir=None,
            export_feat_layers=[],
        )
        outputs.append(_prediction_depth_to_batch_array(prediction, expected_batch=len(chunk)))

    depths = np.concatenate(outputs, axis=0)
    return torch.from_numpy(depths).unsqueeze(1).contiguous()


@torch.no_grad()
def extract_da3_feature_and_depth_batch(
        images,
        model=None,
        model_dir="depth-anything/DA3MONO-LARGE",
        device="cuda",
        feat_layer=17,
        process_res=256,
        process_res_method="upper_bound_resize",
        batch_size=1,
    ):
    if model is None:
        model = load_da3_model(model_dir=model_dir, device=device)

    image_list = _to_numpy_image_list(images)
    batch_size = max(1, int(batch_size))
    feat_outputs = []
    depth_outputs = []
    key = f"feat_layer_{feat_layer}"
    for start in range(0, len(image_list), batch_size):
        chunk = image_list[start:start + batch_size]
        prediction = model.inference(
            chunk,
            process_res=process_res,
            process_res_method=process_res_method,
            export_dir=None,
            export_feat_layers=[feat_layer],
        )
        if key not in prediction.aux:
            raise KeyError(f"Missing DA3 feature '{key}' in prediction aux: {list(prediction.aux.keys())}")
        feat = prediction.aux[key]
        if feat.ndim == 3:
            feat = feat[None, ...]
        if feat.ndim != 4:
            raise ValueError(f"Expected DA3 feature batch with shape BxHxWxC, got {feat.shape}")
        feat_outputs.append(np.asarray(feat, dtype=np.float32))
        depth_outputs.append(_prediction_depth_to_batch_array(prediction, expected_batch=len(chunk)))

    features = np.concatenate(feat_outputs, axis=0)
    depths = np.concatenate(depth_outputs, axis=0)
    return (
        torch.from_numpy(features).permute(0, 3, 1, 2).contiguous(),
        torch.from_numpy(depths).unsqueeze(1).contiguous(),
    )
