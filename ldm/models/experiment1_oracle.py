"""Experiment 1: GT-oracle factorial with a controlled amodal U-Net."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pytorch_lightning as pl
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from da3_utils import extract_da3_feature_batch, load_da3_model
from ldm.experiment1.targets import build_experiment1_targets, completion_metrics_sweep
from ldm.models.experiment2_geometry import (
    DownBlock,
    Experiment2GeometryModule,
    GeometryFuse,
    PredictionHead,
    ResidualBlock,
    UpBlock,
)

# Process-global cache for the frozen exp2 "da3" checkpoint used by the
# pred_both condition. Keyed like da3_utils' DA3 model cache; NOT stored as
# an attribute on Experiment1OracleModule, or every exp1 checkpoint would
# serialize exp2's entire frozen weights alongside it (see the same warning
# on Experiment2GeometryModule._load_geometry_model).
_PRED_ORACLE_CACHE: Dict[Tuple[str, str], Experiment2GeometryModule] = {}


def _load_pred_oracle_model(ckpt_path: str, device: str) -> Experiment2GeometryModule:
    key = (ckpt_path, device)
    if key not in _PRED_ORACLE_CACHE:
        model = Experiment2GeometryModule.load_from_checkpoint(ckpt_path, map_location="cpu")
        model = model.to(device=torch.device(device)).eval()
        for param in model.parameters():
            param.requires_grad_(False)
        _PRED_ORACLE_CACHE[key] = model
    return _PRED_ORACLE_CACHE[key]


# Process-global cache for the frozen (mu, A) LEACE extractor used by the
# da3_leace condition (fit_da3_leace_extractor.py). Plain tensors, not an
# nn.Module, so no risk of it leaking into a checkpoint's state_dict even if
# it were stored on self — cached here anyway for consistency with the other
# frozen-artifact caches in this file.
_LEACE_EXTRACTOR_CACHE: Dict[Tuple[str, str], Tuple[torch.Tensor, torch.Tensor]] = {}


def _load_leace_extractor(path: str, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (path, device)
    if key not in _LEACE_EXTRACTOR_CACHE:
        data = np.load(path)
        mu = torch.from_numpy(data["mu"].astype(np.float32)).to(device=torch.device(device))
        a = torch.from_numpy(data["A"].astype(np.float32)).to(device=torch.device(device))
        _LEACE_EXTRACTOR_CACHE[key] = (mu, a)
    return _LEACE_EXTRACTOR_CACHE[key]


class Experiment1CompletionUNet(nn.Module):
    """Experiment-2 U-Net capacity with fixed oracle slots and one mask head."""

    def __init__(self, base_channels: int = 64, geometry_channels: int = 1024) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        # RGB + Mv + b+ slot + bfar slot. Missing conditions supply zeros.
        self.stem = ResidualBlock(6, c1)
        self.down1 = DownBlock(c1, c2)
        self.down2 = DownBlock(c2, c3)
        self.down3 = DownBlock(c3, c4)
        self.mid = ResidualBlock(c4, c4)
        self.up3 = UpBlock(c4, c3, c3)
        self.up2 = UpBlock(c3, c2, c2)
        self.up1 = UpBlock(c2, c1, c1)
        self.geom_stem = GeometryFuse(geometry_channels, c1)
        self.geom_mid = GeometryFuse(geometry_channels, c4)
        self.geom_up3 = GeometryFuse(geometry_channels, c3)
        self.mask_head = PredictionHead(c1, 32)

    def forward(
        self,
        image: torch.Tensor,
        visible: torch.Tensor,
        oracle_bplus: torch.Tensor,
        oracle_bfar: torch.Tensor,
        geometry: torch.Tensor,
    ) -> torch.Tensor:
        e1 = self.stem(torch.cat([image, visible, oracle_bplus, oracle_bfar], dim=1))
        e1 = self.geom_stem(e1, geometry)
        e2 = self.down1(e1)
        e3 = self.down2(e2)
        e4 = self.down3(e3)
        mid = self.geom_mid(self.mid(e4), geometry)
        d3 = self.geom_up3(self.up3(mid, e3), geometry)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)
        return self.mask_head(d1)


class Experiment1OracleModule(pl.LightningModule):
    """Full DA3 x GT-b+ x GT-bfar factorial under one frozen protocol."""

    CONDITIONS = {
        "base": (False, False, False),
        "bplus": (False, True, False),
        "bfar": (False, False, True),
        "both": (False, True, True),
        "da3": (True, False, False),
        "da3_bplus": (True, True, False),
        "da3_bfar": (True, False, True),
        "da3_both": (True, True, True),
        # Same (bplus, bfar) slots as "both", but filled from a frozen exp2
        # "da3" checkpoint's own predictions instead of GT: tests whether
        # da3's benefit in exp2 routes entirely through boundary information
        # a compact predictor can already recover, vs. information the raw
        # 1024-d feature carries beyond that. use_da3=False: this condition
        # does not inject raw DA3 features into its own GeometryFuse layers.
        "pred_both": (False, True, True),
        # Same predicted-oracle source as pred_both, but only the predicted
        # b+ slot is filled and the bfar slot is zeroed. exp2's far head is
        # weak (its occupancy-derived OccIoU is only 0.276, versus b+ F1
        # 0.878), so pred_both conflates a good predicted b+ with a noisy
        # predicted extent; this condition isolates the former.
        "pred_bplus": (False, True, False),
        # Same slots as plain "da3", but the geometry fed to GeometryFuse is
        # DA3's raw 1024-d feature projected onto its LEACE-extracted
        # b+/bfar-relevant whitened subspace (fit_da3_leace_extractor.py,
        # rank<=2), zero-padded back to da3_feature_channels — same trick
        # "depth" uses for its 6-channel hand-crafted descriptor. Tests
        # whether da3's raw feature carries information beyond what this
        # linear subspace captures (da3_nonlinear_probe_35879989.out already
        # showed an MLP probe recovers ~no more than a linear one on the
        # direction task, motivating a linear rather than learned extractor).
        "da3_leace": (True, False, False),
    }
    PRED_ORACLE_CONDITIONS = {"pred_both", "pred_bplus"}
    LEACE_CONDITIONS = {"da3_leace"}

    def __init__(
        self,
        condition: str = "base",
        base_channels: int = 64,
        da3_feature_channels: int = 1024,
        da3_model_dir: str = "depth-anything/DA3MONO-LARGE",
        da3_feature_layer: int = 17,
        da3_process_res: int = 504,
        geometry_batch_size: int = 1,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        pos_weight_max: float = 20.0,
        mask_threshold: float = 0.5,
        mask_thresholds: Tuple[float, ...] = tuple(i / 10 for i in range(1, 10)),
        fer_radius: int = 8,
        fer_delta: float = 1.0,
        log_full_threshold_sweep: bool = False,
        # pred_both only: frozen exp2 "da3" checkpoint used to synthesize
        # predicted oracle_bplus/oracle_bfar in place of the GT versions.
        # pred_oracle_threshold should match the frozen threshold exp2's own
        # test evaluation was calibrated to (0.6 for the da3 condition), so
        # the predicted amodal mask this derives bfar from matches what that
        # checkpoint is actually evaluated at elsewhere.
        pred_oracle_ckpt: str = "",
        pred_oracle_threshold: float = 0.6,
        # da3_leace only: path to the .npz saved by fit_da3_leace_extractor.py
        # (keys "mu" [1024], "A" [k, 1024]).
        da3_leace_extractor_path: str = "",
    ) -> None:
        super().__init__()
        condition = str(condition).lower()
        if condition not in self.CONDITIONS:
            raise ValueError(f"condition must be one of {sorted(self.CONDITIONS)}, got {condition}")
        if condition in self.PRED_ORACLE_CONDITIONS and not pred_oracle_ckpt:
            raise ValueError(f"condition={condition!r} requires pred_oracle_ckpt")
        if condition in self.LEACE_CONDITIONS and not da3_leace_extractor_path:
            raise ValueError(f"condition={condition!r} requires da3_leace_extractor_path")
        threshold_set = {float(value) for value in mask_thresholds}
        threshold_set.add(float(mask_threshold))
        mask_thresholds = tuple(sorted(threshold_set))
        self.save_hyperparameters()
        self.condition = condition
        self.use_da3, self.use_bplus, self.use_bfar = self.CONDITIONS[condition]
        self.use_pred_oracle = condition in self.PRED_ORACLE_CONDITIONS
        self.use_da3_leace = condition in self.LEACE_CONDITIONS
        self.network = Experiment1CompletionUNet(
            base_channels=int(base_channels), geometry_channels=int(da3_feature_channels)
        )
        self._metric_state: Dict[str, torch.Tensor] = {}

    def _load_geometry_model(self):
        if not self.use_da3:
            return None
        return load_da3_model(model_dir=self.hparams.da3_model_dir, device=str(self.device))

    @torch.no_grad()
    def _geometry(self, image: torch.Tensor) -> torch.Tensor:
        grid = max(1, int(round(float(self.hparams.da3_process_res) / 14.0)))
        expected = int(self.hparams.da3_feature_channels)
        if not self.use_da3:
            return image.new_zeros(image.shape[0], expected, grid, grid)
        geometry = extract_da3_feature_batch(
            images=image,
            model=self._load_geometry_model(),
            model_dir=self.hparams.da3_model_dir,
            device=str(self.device),
            process_res=int(self.hparams.da3_process_res),
            batch_size=int(self.hparams.geometry_batch_size),
            feat_layer=int(self.hparams.da3_feature_layer),
        ).to(device=self.device, dtype=image.dtype)
        if geometry.shape[1] != expected:
            raise RuntimeError(
                f"DA3 feature layer returned {geometry.shape[1]} channels; configured {expected}"
            )
        if self.use_da3_leace:
            mu, a = _load_leace_extractor(self.hparams.da3_leace_extractor_path, str(self.device))
            mu = mu.to(dtype=geometry.dtype).view(1, -1, 1, 1)
            a = a.to(dtype=geometry.dtype)  # [k, 1024]
            z = torch.einsum("kc,bchw->bkhw", a, geometry - mu)  # [B, k, h, w]
            if z.shape[1] > expected:
                raise RuntimeError(f"LEACE extractor rank {z.shape[1]} exceeds configured {expected}")
            padding = z.new_zeros(z.shape[0], expected - z.shape[1], z.shape[2], z.shape[3])
            return torch.cat([z, padding], dim=1)
        return geometry

    @staticmethod
    def _channel(batch: Dict[str, torch.Tensor], key: str, device: torch.device) -> torch.Tensor:
        value = batch[key].to(device=device, dtype=torch.float32)
        return value.unsqueeze(1) if value.ndim == 3 else value

    @torch.no_grad()
    def _predicted_oracle(
        self, image: torch.Tensor, visible: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Synthesize (oracle_bplus, oracle_bfar) from a frozen exp2 "da3"
        checkpoint's own predictions instead of GT.

        bplus reuses exp2's bplus_logits directly: exp2 was trained against
        the identical bplus_soft target this module's GT oracle_bplus reads
        from disk, so sigmoid(bplus_logits) is already in the same units.

        bfar has no matching exp2 head — exp2's far task predicts a full
        signed occupancy field, not the unsigned/truncated/coarsened
        near-far-boundary band build_experiment1_targets restricts oracle_bfar
        to. So bfar is re-derived with that exact same restriction recipe,
        applied to exp2's *predicted* amodal mask instead of the GT mask, to
        keep the two conditions differing only in mask source, not in how
        much the oracle itself is allowed to reveal.
        """
        predictor = _load_pred_oracle_model(self.hparams.pred_oracle_ckpt, str(self.device))
        bplus_logits, far_prediction = predictor(image, visible)
        pred_bplus = torch.sigmoid(bplus_logits)

        if not self.use_bfar:
            # pred_bplus: the bfar slot is zeroed downstream anyway, so skip
            # deriving it (a per-sample scipy distance transform).
            return pred_bplus, torch.zeros_like(pred_bplus)

        epsilon = max(float(predictor.hparams.far_sigmoid_epsilon), 1e-6)
        occupancy = torch.sigmoid(far_prediction / epsilon)
        predicted_amodal = (occupancy > float(self.hparams.pred_oracle_threshold)).to(occupancy.dtype)
        predicted_amodal = torch.maximum(predicted_amodal, (visible > 0.5).to(occupancy.dtype))

        visible_np = visible.detach().cpu().numpy()[:, 0]
        amodal_np = predicted_amodal.detach().cpu().numpy()[:, 0]
        bfar_list = []
        for i in range(amodal_np.shape[0]):
            # Must match data.params in configs/experiment1_oracle.yaml so
            # pred_both's bfar restriction recipe matches the GT bfar/both
            # conditions exactly.
            targets = build_experiment1_targets(
                visible_np[i], amodal_np[i],
                bplus_band_radius=3, bplus_tau=2.5,
                bfar_truncation_px=8.0, bfar_coarsen_factor=8,
                far_visible_exclusion=2,
            )
            bfar_list.append(targets["oracle_bfar"])
        pred_bfar = torch.from_numpy(np.stack(bfar_list, axis=0)).to(
            device=self.device, dtype=image.dtype
        ).unsqueeze(1)
        return pred_bplus, pred_bfar

    def _inputs(self, batch: Dict[str, torch.Tensor]):
        image = batch["image_cond"].permute(0, 3, 1, 2).to(self.device, dtype=torch.float32)
        visible = self._channel(batch, "visible_mask", self.device)
        if self.use_pred_oracle:
            bplus, bfar = self._predicted_oracle(image, visible)
        else:
            bplus = self._channel(batch, "oracle_bplus", self.device)
            bfar = self._channel(batch, "oracle_bfar", self.device)
        if not self.use_bplus:
            bplus = torch.zeros_like(bplus)
        if not self.use_bfar:
            bfar = torch.zeros_like(bfar)
        return image, visible, bplus, bfar

    def forward(
        self,
        image: torch.Tensor,
        visible: torch.Tensor,
        oracle_bplus: torch.Tensor,
        oracle_bfar: torch.Tensor,
    ) -> torch.Tensor:
        return self.network(image, visible, oracle_bplus, oracle_bfar, self._geometry(image))

    def _losses(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        image, visible, bplus, bfar = self._inputs(batch)
        hidden_target = self._channel(batch, "hidden_mask", self.device)
        logits = self(image, visible, bplus, bfar)
        outside = 1.0 - visible
        positive = hidden_target.sum(dim=(1, 2, 3), keepdim=True)
        domain = outside.sum(dim=(1, 2, 3), keepdim=True)
        negative = (domain - positive).clamp(min=0.0)
        pos_weight = (negative / positive.clamp(min=1.0)).clamp(
            min=1.0, max=float(self.hparams.pos_weight_max)
        )
        bce_raw = F.binary_cross_entropy_with_logits(logits, hidden_target, reduction="none")
        weights = 1.0 + (pos_weight - 1.0) * hidden_target
        bce = ((bce_raw * weights * outside).sum(dim=(1, 2, 3)) / domain.flatten().clamp(min=1.0)).mean()
        hidden_probability = torch.sigmoid(logits) * outside
        intersection = (hidden_probability * hidden_target).sum(dim=(1, 2, 3))
        denominator = hidden_probability.sum(dim=(1, 2, 3)) + hidden_target.sum(dim=(1, 2, 3))
        dice = (1.0 - (2.0 * intersection + 1e-6) / (denominator + 1e-6)).mean()
        loss = float(self.hparams.bce_weight) * bce + float(self.hparams.dice_weight) * dice
        return {"loss": loss, "loss_bce": bce, "loss_dice": dice, "logits": logits}

    def training_step(self, batch, batch_idx):
        outputs = self._losses(batch)
        self.log_dict(
            {f"train/{key}": value for key, value in outputs.items() if key.startswith("loss")},
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        return outputs["loss"]

    def _reset_metrics(self) -> None:
        n = len(self.hparams.mask_thresholds)
        names = ("ferneg", "ferneg_direction", "occ_recall", "occ_iou", "amodal_iou")
        self._metric_state = {}
        for name in names:
            self._metric_state[f"{name}_sum"] = torch.zeros(n, device=self.device, dtype=torch.float64)
            self._metric_state[f"{name}_count"] = torch.zeros(n, device=self.device, dtype=torch.float64)
        for name in (
            "occ_inter", "occ_union", "gt_hidden_px", "amodal_inter", "amodal_union",
            "pred_in_rneg_px", "rneg_px", "false_nearest_bminus_px", "false_expansion_px",
        ):
            self._metric_state[name] = torch.zeros(n, device=self.device, dtype=torch.float64)

    def on_validation_epoch_start(self) -> None:
        self._reset_metrics()

    def on_test_epoch_start(self) -> None:
        self._reset_metrics()

    @torch.no_grad()
    def _update_metrics(self, batch, outputs) -> None:
        probability = torch.sigmoid(outputs["logits"]).detach().cpu().numpy()[:, 0]
        visible = batch["visible_mask"].detach().cpu().numpy()
        amodal = batch["amodal_mask"].detach().cpu().numpy()
        thresholds = [float(value) for value in self.hparams.mask_thresholds]
        for index in range(probability.shape[0]):
            mv = visible[index] > 0.5
            mo = (amodal[index] > 0.5) | mv
            sweep = completion_metrics_sweep(
                probability[index],
                thresholds,
                mo,
                mv,
                fer_radius=int(self.hparams.fer_radius),
                fer_delta=float(self.hparams.fer_delta),
            )
            for threshold_index, threshold in enumerate(thresholds):
                metrics = sweep[threshold]
                for name in ("ferneg", "ferneg_direction", "occ_recall", "occ_iou", "amodal_iou"):
                    value = metrics[name]
                    if np.isfinite(value):
                        self._metric_state[f"{name}_sum"][threshold_index] += value
                        self._metric_state[f"{name}_count"][threshold_index] += 1.0
                for name in (
                    "occ_inter", "occ_union", "gt_hidden_px", "amodal_inter", "amodal_union",
                    "pred_in_rneg_px", "rneg_px", "false_nearest_bminus_px", "false_expansion_px",
                ):
                    self._metric_state[name][threshold_index] += metrics[name]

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
        state = self._metric_state
        thresholds = torch.as_tensor(self.hparams.mask_thresholds, device=self.device, dtype=torch.float64)
        macro = {
            name: state[f"{name}_sum"] / state[f"{name}_count"].clamp(min=1.0)
            for name in ("ferneg", "ferneg_direction", "occ_recall", "occ_iou", "amodal_iou")
        }
        micro = {
            "ferneg": state["pred_in_rneg_px"] / state["rneg_px"].clamp(min=1.0),
            "ferneg_direction": (
                state["false_nearest_bminus_px"] / state["false_expansion_px"].clamp(min=1.0)
            ),
            "occ_recall": state["occ_inter"] / state["gt_hidden_px"].clamp(min=1.0),
            "occ_iou": state["occ_inter"] / state["occ_union"].clamp(min=1.0),
            "amodal_iou": state["amodal_inter"] / state["amodal_union"].clamp(min=1.0),
        }
        best_index = int(torch.argmax(macro["amodal_iou"]).item())
        fixed_index = int(torch.argmin((thresholds - float(self.hparams.mask_threshold)).abs()).item())
        metrics = {
            f"{prefix}/best_threshold": thresholds[best_index].float(),
            f"{prefix}/amodal_iou_best": macro["amodal_iou"][best_index].float(),
        }
        for name in ("ferneg", "ferneg_direction", "occ_recall", "occ_iou", "amodal_iou"):
            metrics[f"{prefix}/{name}_macro"] = macro[name][fixed_index].float()
            metrics[f"{prefix}/{name}_micro"] = micro[name][fixed_index].float()
        if bool(self.hparams.log_full_threshold_sweep):
            for index, threshold in enumerate(self.hparams.mask_thresholds):
                label = f"{float(threshold):.1f}".replace(".", "p")
                for name in ("ferneg", "ferneg_direction", "occ_recall", "occ_iou", "amodal_iou"):
                    metrics[f"{prefix}/thr_{label}/{name}_macro"] = macro[name][index].float()
                    metrics[f"{prefix}/thr_{label}/{name}_micro"] = micro[name][index].float()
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
