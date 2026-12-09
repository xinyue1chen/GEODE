"""Experiment 2: controlled geometry inputs with frozen dual-task heads."""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pytorch_lightning as pl
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from da3_utils import (
    extract_da3_depth_batch,
    extract_da3_feature_and_depth_batch,
    extract_da3_feature_batch,
    load_da3_model,
)
from ldm.experiment2.targets import (
    occlusion_iou,
    remove_visible_boundary,
    symmetric_boundary_distance,
    tolerance_f1,
    zero_level_boundary,
)


def _groups(channels: int) -> int:
    for groups in (32, 16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(),
        )
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x) + self.skip(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.down = nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1)
        self.block = ResidualBlock(out_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(self.down(x))


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = ResidualBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class GeometryFuse(nn.Module):
    """The same additive injection operator for depth descriptors and DA3 features."""

    def __init__(self, geometry_channels: int, feature_channels: int) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(geometry_channels, feature_channels, 1),
            nn.GroupNorm(_groups(feature_channels), feature_channels),
            nn.SiLU(),
            nn.Conv2d(feature_channels, feature_channels, 3, padding=1),
        )

    def forward(self, feature: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        # Project while geometry is still on the native low-resolution grid;
        # upsampling 1024 DA3 channels to 256x256 first is prohibitively large.
        geometry = self.projection(geometry)
        geometry = F.interpolate(geometry, size=feature.shape[-2:], mode="bilinear", align_corners=False)
        return feature + geometry


class PredictionHead(nn.Module):
    """Frozen head protocol: two 3x3 layers (64->32->32), then one 1x1 output."""

    def __init__(self, in_channels: int = 64, hidden_channels: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Experiment2DualUNet(nn.Module):
    """One shared light U-Net with b+ and b^far heads on the final decoder map."""

    def __init__(self, base_channels: int = 64, geometry_channels: int = 0) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.stem = ResidualBlock(4, c1)  # RGB image + Mv
        self.down1 = DownBlock(c1, c2)
        self.down2 = DownBlock(c2, c3)
        self.down3 = DownBlock(c3, c4)
        self.mid = ResidualBlock(c4, c4)
        self.up3 = UpBlock(c4, c3, c3)
        self.up2 = UpBlock(c3, c2, c2)
        self.up1 = UpBlock(c2, c1, c1)
        self.geometry_channels = int(geometry_channels)
        if self.geometry_channels > 0:
            self.geom_stem = GeometryFuse(self.geometry_channels, c1)
            self.geom_mid = GeometryFuse(self.geometry_channels, c4)
            self.geom_up3 = GeometryFuse(self.geometry_channels, c3)
        else:
            self.geom_stem = self.geom_mid = self.geom_up3 = None
        self.bplus_head = PredictionHead(c1, 32)
        self.far_head = PredictionHead(c1, 32)

    def forward(
        self, image: torch.Tensor, visible: torch.Tensor, geometry: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        e1 = self.stem(torch.cat([image, visible], dim=1))
        if self.geom_stem is not None:
            if geometry is None:
                raise RuntimeError("geometry-conditioned model received no geometry")
            e1 = self.geom_stem(e1, geometry)
        e2 = self.down1(e1)
        e3 = self.down2(e2)
        e4 = self.down3(e3)
        mid = self.mid(e4)
        if self.geom_mid is not None:
            mid = self.geom_mid(mid, geometry)
        d3 = self.up3(mid, e3)
        if self.geom_up3 is not None:
            d3 = self.geom_up3(d3, geometry)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)
        return self.bplus_head(d1), torch.tanh(self.far_head(d1))


class Experiment2GeometryModule(pl.LightningModule):
    """Lightning module implementing the exact two-task Experiment-2 protocol."""

    MODES = {"baseline", "depth", "da3", "depth_da3"}

    def __init__(
        self,
        geometry_mode: str = "baseline",
        base_channels: int = 64,
        da3_feature_channels: int = 1024,
        da3_model_dir: str = "depth-anything/DA3MONO-LARGE",
        da3_feature_layer: int = 17,
        da3_process_res: int = 504,
        geometry_batch_size: int = 1,
        learning_rate: float = 1.0e-4,
        weight_decay: float = 0.01,
        bplus_dice_weight: float = 1.0,
        bplus_bce_weight: float = 1.0,
        bplus_pos_weight_max: float = 20.0,
        far_dice_weight: float = 0.5,
        far_sigmoid_epsilon: float = 0.05,
        bplus_threshold: float = 0.5,
        bplus_thresholds: Iterable[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
        bplus_f1_tolerance: int = 2,
        far_visible_exclusion: int = 2,
    ) -> None:
        super().__init__()
        geometry_mode = str(geometry_mode).lower()
        if geometry_mode not in self.MODES:
            raise ValueError(f"geometry_mode must be one of {sorted(self.MODES)}, got {geometry_mode}")
        bplus_threshold = float(bplus_threshold)
        threshold_set = {float(value) for value in bplus_thresholds}
        threshold_set.add(bplus_threshold)
        bplus_thresholds = tuple(sorted(threshold_set))
        self.save_hyperparameters()
        self.geometry_mode = geometry_mode
        # Keep the *entire trainable architecture and parameter count* fixed.
        # Baseline injects zeros; depth occupies the first six channels and is
        # zero-padded; DA3 uses all channels.  Only input information changes.
        geometry_channels = int(da3_feature_channels)
        self.network = Experiment2DualUNet(base_channels=base_channels, geometry_channels=geometry_channels)
        self._metric_state: Dict[str, torch.Tensor] = {}

    def _load_geometry_model(self):
        if self.geometry_mode == "baseline":
            return None
        # da3_utils owns the process-global cache.  Do not attach the frozen
        # encoder as a child module or every experiment checkpoint would save it.
        return load_da3_model(model_dir=self.hparams.da3_model_dir, device=str(self.device))

    @staticmethod
    def _depth_descriptor(depth: torch.Tensor, out_hw: Tuple[int, int]) -> torch.Tensor:
        depth = F.interpolate(depth, size=out_hw, mode="bilinear", align_corners=False)
        flat = depth.flatten(2)
        median = flat.median(dim=2, keepdim=True).values.unsqueeze(-1)
        mad = (flat - median.flatten(2)).abs().median(dim=2, keepdim=True).values.unsqueeze(-1)
        depth = ((depth - median) / mad.clamp(min=1e-4)).clamp(-5.0, 5.0) / 5.0
        sobel_x = depth.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3) / 8.0
        sobel_y = sobel_x.transpose(-1, -2)
        dx = F.conv2d(depth, sobel_x, padding=1)
        dy = F.conv2d(depth, sobel_y, padding=1)
        normals = torch.cat([-dx, -dy, torch.ones_like(depth)], dim=1)
        normals = F.normalize(normals, dim=1, eps=1e-6)
        return torch.cat([depth, dx, dy, normals], dim=1)

    @torch.no_grad()
    def _geometry(self, image: torch.Tensor) -> Optional[torch.Tensor]:
        grid = max(1, int(round(float(self.hparams.da3_process_res) / 14.0)))
        expected = int(self.hparams.da3_feature_channels)
        if self.geometry_mode == "baseline":
            return image.new_zeros(image.shape[0], expected, grid, grid)
        model = self._load_geometry_model()
        kwargs = dict(
            images=image,
            model=model,
            model_dir=self.hparams.da3_model_dir,
            device=str(self.device),
            process_res=int(self.hparams.da3_process_res),
            batch_size=int(self.hparams.geometry_batch_size),
        )
        if self.geometry_mode == "depth":
            depth = extract_da3_depth_batch(**kwargs).to(device=self.device, dtype=image.dtype)
            descriptor = self._depth_descriptor(depth, image.shape[-2:])
            descriptor = F.interpolate(
                descriptor, size=(grid, grid), mode="bilinear", align_corners=False
            )
            if descriptor.shape[1] > expected:
                raise RuntimeError(f"depth descriptor has {descriptor.shape[1]} channels, configured {expected}")
            padding = descriptor.new_zeros(
                descriptor.shape[0],
                expected - descriptor.shape[1],
                descriptor.shape[2],
                descriptor.shape[3],
            )
            return torch.cat([descriptor, padding], dim=1)
        if self.geometry_mode == "depth_da3":
            # One DA3 forward pass yields both the raw feature map and the
            # depth map, so this costs the same as plain "da3", not double.
            da3_feature, depth = extract_da3_feature_and_depth_batch(
                **kwargs, feat_layer=int(self.hparams.da3_feature_layer)
            )
            da3_feature = da3_feature.to(device=self.device, dtype=image.dtype)
            depth = depth.to(device=self.device, dtype=image.dtype)
            descriptor = self._depth_descriptor(depth, image.shape[-2:])
            descriptor = F.interpolate(
                descriptor, size=(grid, grid), mode="bilinear", align_corners=False
            )
            remaining = expected - descriptor.shape[1]
            if remaining < 0:
                raise RuntimeError(f"depth descriptor has {descriptor.shape[1]} channels, configured {expected}")
            if da3_feature.shape[1] < remaining:
                raise RuntimeError(
                    f"DA3 feature layer returned {da3_feature.shape[1]} channels; "
                    f"need at least {remaining} to fill the remaining geometry slots"
                )
            # First 6 channels: explicit depth/gradient/normal descriptor.
            # Remaining channels: raw DA3 features, truncated to fit the
            # fixed geometry_channels budget so parameter count matches
            # every other condition exactly.
            return torch.cat([descriptor, da3_feature[:, :remaining]], dim=1)
        geometry = extract_da3_feature_batch(
            **kwargs, feat_layer=int(self.hparams.da3_feature_layer)
        ).to(device=self.device, dtype=image.dtype)
        if geometry.shape[1] != expected:
            raise RuntimeError(
                f"DA3 feature layer returned {geometry.shape[1]} channels; configured {expected}"
            )
        return geometry

    @staticmethod
    def _channel(batch: Dict[str, torch.Tensor], key: str, device: torch.device) -> torch.Tensor:
        value = batch[key].to(device=device, dtype=torch.float32)
        if value.ndim == 3:
            value = value.unsqueeze(1)
        return value

    def forward(self, image: torch.Tensor, visible: torch.Tensor):
        return self.network(image, visible, self._geometry(image))

    def _losses(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        image = batch["image_cond"].permute(0, 3, 1, 2).to(self.device, dtype=torch.float32)
        visible = self._channel(batch, "visible_mask", self.device)
        amodal = self._channel(batch, "amodal_mask", self.device)
        bplus_target = self._channel(batch, "bplus_soft", self.device)
        bplus_band = self._channel(batch, "bplus_band", self.device)
        far_target = self._channel(batch, "far_sdf", self.device)
        far_support = self._channel(batch, "far_support", self.device)
        bplus_logits, far_prediction = self(image, visible)

        bce = F.binary_cross_entropy_with_logits(bplus_logits, bplus_target, reduction="none")
        positive = (bplus_target * bplus_band).sum(dim=(1, 2, 3), keepdim=True)
        domain = bplus_band.sum(dim=(1, 2, 3), keepdim=True)
        negative = (domain - positive).clamp(min=0.0)
        pos_weight = (negative / positive.clamp(min=1.0)).clamp(
            min=1.0, max=float(self.hparams.bplus_pos_weight_max)
        )
        weight = 1.0 + (pos_weight - 1.0) * bplus_target
        bplus_bce = (bce * weight * bplus_band).sum(dim=(1, 2, 3)) / domain.flatten().clamp(min=1.0)
        bplus_probability = torch.sigmoid(bplus_logits) * bplus_band
        intersection = (bplus_probability * bplus_target).sum(dim=(1, 2, 3))
        denominator = bplus_probability.sum(dim=(1, 2, 3)) + bplus_target.sum(dim=(1, 2, 3))
        bplus_dice = 1.0 - (2.0 * intersection + 1e-6) / (denominator + 1e-6)
        bplus_loss = (
            float(self.hparams.bplus_bce_weight) * bplus_bce.mean()
            + float(self.hparams.bplus_dice_weight) * bplus_dice.mean()
        )

        support_count = far_support.sum(dim=(1, 2, 3)).clamp(min=1.0)
        far_l1 = ((far_prediction - far_target).abs() * far_support).sum(dim=(1, 2, 3))
        far_l1 = (far_l1 / support_count).mean()
        occupancy = torch.sigmoid(far_prediction / max(float(self.hparams.far_sigmoid_epsilon), 1e-6))
        occ_intersection = (occupancy * amodal).sum(dim=(1, 2, 3))
        occ_denominator = occupancy.sum(dim=(1, 2, 3)) + amodal.sum(dim=(1, 2, 3))
        far_dice = 1.0 - (2.0 * occ_intersection + 1e-6) / (occ_denominator + 1e-6)
        far_loss = far_l1 + float(self.hparams.far_dice_weight) * far_dice.mean()

        return {
            "loss": bplus_loss + far_loss,
            "loss_bplus": bplus_loss,
            "loss_bplus_bce": bplus_bce.mean(),
            "loss_bplus_dice": bplus_dice.mean(),
            "bplus_pos_weight": pos_weight.mean(),
            "loss_far": far_loss,
            "loss_far_l1": far_l1,
            "loss_far_dice": far_dice.mean(),
            "bplus_logits": bplus_logits,
            "far_prediction": far_prediction,
        }

    def training_step(self, batch, batch_idx):
        outputs = self._losses(batch)
        self.log_dict(
            {f"train/{key}": value for key, value in outputs.items() if key.startswith("loss")},
            on_step=True,
            on_epoch=True,
            prog_bar=False,
            sync_dist=True,
        )
        return outputs["loss"]

    def _reset_metrics(self) -> None:
        n = len(self.hparams.bplus_thresholds)
        self._metric_state = {
            "f1_sum": torch.zeros(n, device=self.device, dtype=torch.float64),
            "f1_count": torch.zeros(n, device=self.device, dtype=torch.float64),
            "bplus_distance_sum": torch.zeros((), device=self.device, dtype=torch.float64),
            "bplus_distance_count": torch.zeros((), device=self.device, dtype=torch.float64),
            "bfar_distance_sum": torch.zeros((), device=self.device, dtype=torch.float64),
            "bfar_distance_count": torch.zeros((), device=self.device, dtype=torch.float64),
            "occ_iou_sum": torch.zeros((), device=self.device, dtype=torch.float64),
            "occ_iou_count": torch.zeros((), device=self.device, dtype=torch.float64),
        }

    def on_validation_epoch_start(self) -> None:
        self._reset_metrics()

    def on_test_epoch_start(self) -> None:
        self._reset_metrics()

    @torch.no_grad()
    def _update_metrics(self, batch, outputs) -> None:
        probabilities = torch.sigmoid(outputs["bplus_logits"]).detach().cpu().numpy()[:, 0]
        far_predictions = outputs["far_prediction"].detach().cpu().numpy()[:, 0]
        hard_targets = batch["bplus_hard"].detach().cpu().numpy()
        bands = batch["bplus_band"].detach().cpu().numpy()
        bfar_targets = batch["bfar_hard"].detach().cpu().numpy()
        visible = batch["visible_mask"].detach().cpu().numpy()
        amodal = batch["amodal_mask"].detach().cpu().numpy()
        scales = batch["object_scale"].detach().cpu().numpy()
        thresholds = list(float(value) for value in self.hparams.bplus_thresholds)
        fixed = float(self.hparams.bplus_threshold)
        for index in range(probabilities.shape[0]):
            for threshold_index, threshold in enumerate(thresholds):
                prediction = (probabilities[index] >= threshold) & (bands[index] > 0)
                value = tolerance_f1(
                    prediction, hard_targets[index], tolerance=int(self.hparams.bplus_f1_tolerance)
                )
                if np.isfinite(value):
                    self._metric_state["f1_sum"][threshold_index] += value
                    self._metric_state["f1_count"][threshold_index] += 1.0
            fixed_prediction = (probabilities[index] >= fixed) & (bands[index] > 0)
            distance = symmetric_boundary_distance(fixed_prediction, hard_targets[index])
            if np.isfinite(distance):
                self._metric_state["bplus_distance_sum"] += distance
                self._metric_state["bplus_distance_count"] += 1.0

            predicted_far = remove_visible_boundary(
                zero_level_boundary(far_predictions[index]),
                visible[index],
                tolerance=int(self.hparams.far_visible_exclusion),
            )
            distance = symmetric_boundary_distance(
                predicted_far, bfar_targets[index], normalizer=float(scales[index])
            )
            if np.isfinite(distance):
                self._metric_state["bfar_distance_sum"] += distance
                self._metric_state["bfar_distance_count"] += 1.0
            # occlusion_iou is a SOFT IoU: pred_occ = sigmoid(sdf / epsilon), so
            # epsilon sets how binary the prediction looks and therefore moves
            # the score on its own. Scoring each model at its own training
            # epsilon makes runs with different epsilon incomparable (a softer
            # sigmoid dilutes both intersection and union). occ_iou_eval_epsilon
            # pins the metric to one value across runs; None keeps the previous
            # behaviour of following the checkpoint.
            _occ_eps = getattr(self, "occ_iou_eval_epsilon", None)
            if _occ_eps is None:
                _occ_eps = float(self.hparams.far_sigmoid_epsilon)
            value = occlusion_iou(
                far_predictions[index],
                amodal[index],
                visible[index],
                epsilon=float(_occ_eps),
            )
            self._metric_state["occ_iou_sum"] += value
            self._metric_state["occ_iou_count"] += 1.0

    def validation_step(self, batch, batch_idx):
        outputs = self._losses(batch)
        self.log_dict(
            {f"val/{key}": value for key, value in outputs.items() if key.startswith("loss")},
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self._update_metrics(batch, outputs)
        return outputs["loss"]

    def test_step(self, batch, batch_idx):
        outputs = self._losses(batch)
        self.log_dict(
            {f"test/{key}": value for key, value in outputs.items() if key.startswith("loss")},
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self._update_metrics(batch, outputs)

    def _reduce_metrics(self) -> None:
        if dist.is_available() and dist.is_initialized():
            for value in self._metric_state.values():
                dist.all_reduce(value, op=dist.ReduceOp.SUM)

    def _log_metric_summary(self, prefix: str) -> None:
        self._reduce_metrics()
        f1 = self._metric_state["f1_sum"] / self._metric_state["f1_count"].clamp(min=1.0)
        thresholds = torch.as_tensor(
            list(self.hparams.bplus_thresholds), device=f1.device, dtype=f1.dtype
        )
        best_index = int(torch.argmax(f1).item())
        fixed_threshold = float(self.hparams.bplus_threshold)
        fixed_index = int(torch.argmin((thresholds - fixed_threshold).abs()).item())
        metrics = {
            f"{prefix}/bplus_f1": f1[fixed_index].float(),
            f"{prefix}/bplus_f1_best": f1[best_index].float(),
            f"{prefix}/bplus_best_threshold": thresholds[best_index].float(),
            f"{prefix}/bplus_boundary_distance_px": (
                self._metric_state["bplus_distance_sum"]
                / self._metric_state["bplus_distance_count"].clamp(min=1.0)
            ).float(),
            f"{prefix}/bfar_symmetric_distance_norm": (
                self._metric_state["bfar_distance_sum"]
                / self._metric_state["bfar_distance_count"].clamp(min=1.0)
            ).float(),
            f"{prefix}/occ_iou": (
                self._metric_state["occ_iou_sum"]
                / self._metric_state["occ_iou_count"].clamp(min=1.0)
            ).float(),
        }
        self.log_dict(metrics, on_step=False, on_epoch=True, sync_dist=False)

    def on_validation_epoch_end(self) -> None:
        self._log_metric_summary("val")

    def on_test_epoch_end(self) -> None:
        self._log_metric_summary("test")

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.network.parameters(),
            lr=float(self.hparams.learning_rate),
            weight_decay=float(self.hparams.weight_decay),
        )
