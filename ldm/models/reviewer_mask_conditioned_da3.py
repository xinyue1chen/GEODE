"""Uy7z's requested mask-conditioned continuous DA3 feature baseline.

Only this new model target uses the adapter; existing GEODE classes/configs
are not changed. Completion and DA3 stay frozen. The adapter and decoder are
trained together on the original amodal weighted-BCE + Dice objective.
"""

import torch
import torch.nn.functional as F

from ldm.models.diffusion.ddpm import DisentangledLatentDiffusion, RGBSegmentationUNet
from ldm.modules.ema import LitEma
from ldm.modules.mask_conditioned_da3 import MaskConditionedDA3Adapter


class MaskConditionedGeometryDecoder(RGBSegmentationUNet):
    """Same segmentation U-Net body; continuous features replace the b+ slot.

    Input evidence is RGB proposal(4), SDF(1), observed latent(4), Mv(1).
    The stem gets 32 adapted feature channels instead of one b+ channel.
    Store the adapter under segmentation_unet so the inherited optimizer,
    EMA update, and checkpointing include ALL newly trained parameters.
    """

    def __init__(self, evidence_channels=10, feature_channels=32,
                 base_channels=64, adapter_base_channels=64,
                 da3_channels=1024):
        super().__init__(
            in_channels=evidence_channels + feature_channels,
            base_channels=base_channels, out_channels=1,
            geom_in_channels=None, bplus_aux_enabled=False,
        )
        self.evidence_channels = int(evidence_channels)
        self.feature_channels = int(feature_channels)
        self.feature_adapter = MaskConditionedDA3Adapter(
            geometry_channels=da3_channels,
            base_channels=adapter_base_channels,
            out_channels=feature_channels,
        )

    def forward(self, x, x_causal=None, geometry=None, return_bplus=False):
        if x_causal is not None or return_bplus:
            raise ValueError("this controlled baseline has no causal/boundary auxiliary head")
        if x.shape[1] != self.evidence_channels:
            raise ValueError("completion/observed/Mv evidence channel mismatch")
        if geometry is None or geometry.shape[1] != self.feature_channels:
            raise ValueError("mask-conditioned continuous features are required")
        if geometry.shape[0] != x.shape[0]:
            raise ValueError("adapted feature/evidence batch mismatch")
        if geometry.shape[-2:] != x.shape[-2:]:
            geometry = F.interpolate(geometry, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return super().forward(torch.cat([x, geometry.to(x.dtype)], 1))


class MaskConditionedDA3LatentDiffusion(DisentangledLatentDiffusion):
    def __init__(self, mask_conditioned_feature_channels=32,
                 mask_conditioned_adapter_base_channels=64,
                 mask_conditioned_da3_channels=1024, *args, **kwargs):
        # The subclass is deliberately restricted to the matched eight-step,
        # frozen-completion amodal experiment. Fail rather than silently
        # accept parent launcher defaults that would change its meaning.
        required = {
            "mask_only_loss": True,
            "segmentation_unet_enabled": True,
            "segmentation_unet_input_mode": "ddim-latent",
            "segmentation_unet_include_sigma": True,
            "segmentation_unet_include_mv": True,
            "segmentation_unet_include_z_occ": True,
            "segmentation_unet_target_mode": "amodal",
            "segmentation_unet_pred_bplus_input": False,
            "segmentation_unet_geom_enabled": True,
            "segmentation_unet_geom_source": "da3",
            "segmentation_unet_geom_input_concat": False,
            "segmentation_unet_geom_mid_enabled": False,
            "segmentation_unet_geom_up3_enabled": False,
            "segmentation_unet_geom_up2_enabled": False,
            "segmentation_unet_geom_support_enabled": False,
            "segmentation_unet_causal_enabled": False,
            "segmentation_unet_disable_completion_prior": False,
            "segmentation_unet_ddim_steps": 8,
            "segmentation_unet_ddim_eta": 0.0,
            "segmentation_unet_ddim_guidance_scale": 3.0,
            # Warm-start below uses an already-frozen Stage-2 counterpart.
            # Its light model_ema is NOT a full Stage-1 diffusion EMA.
            "segmentation_unet_ddim_use_loaded_ema": False,
            "geom_encoder": "da3",
            "bplus_aux_enabled": False,
            "lora_rank": 0,
            "use_da3_concat": False,
            "use_da3_sigma_head": False,
            "disable_sigma_branch": False,
        }
        for key, value in required.items():
            if key in kwargs and kwargs[key] != value:
                raise ValueError(f"mask-conditioned baseline requires {key}={value!r}, got {kwargs[key]!r}")
            kwargs[key] = value
        self.mask_conditioned_feature_channels = int(mask_conditioned_feature_channels)
        super().__init__(*args, **kwargs)
        self.segmentation_unet = MaskConditionedGeometryDecoder(
            evidence_channels=10,
            feature_channels=self.mask_conditioned_feature_channels,
            base_channels=int(kwargs.get("segmentation_unet_base_channels", 64)),
            adapter_base_channels=int(mask_conditioned_adapter_base_channels),
            da3_channels=int(mask_conditioned_da3_channels),
        )
        # The parent built EMA for its temporary plain decoder. Rebuild only
        # that small EMA after installing the actual decoder+adapter module.
        if self.use_ema:
            self.segmentation_unet_ema = LitEma(self.segmentation_unet)
        if any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError("completion must remain fully frozen")
        adapter_n = sum(p.numel() for p in self.segmentation_unet.feature_adapter.parameters())
        all_n = sum(p.numel() for p in self.segmentation_unet.parameters())
        print(
            f"[mask-conditioned-DA3] frozen DA3 + frozen completion; "
            f"RGB/Mv-conditioned continuous features={self.mask_conditioned_feature_channels}; "
            f"stem_channels={10 + self.mask_conditioned_feature_channels}; "
            f"adapter_params={adapter_n}; decoder_params={all_n-adapter_n}; "
            f"trainable_params={all_n}; loss=amodal_wBCE+Dice; no boundary supervision"
        )

    def on_after_backward(self):
        if getattr(self, "_adapter_backward_verified", False):
            return
        adapter = self.segmentation_unet.feature_adapter
        if not any(p.grad is not None and bool(p.grad.detach().abs().sum() > 0)
                   for p in adapter.parameters()):
            raise RuntimeError("amodal loss did not reach the mask-conditioned feature adapter")
        if any(p.grad is not None for p in self.model.parameters()):
            raise RuntimeError("frozen completion unexpectedly received gradients")
        self._adapter_backward_verified = True
        print("[mask-conditioned-DA3] first backward verified: adapter gradients present; completion gradients absent")

    @torch.no_grad()
    def _extract_da3_features(self, rgb_hires):
        from da3_utils import load_da3_model
        backbone = load_da3_model(model_dir=self.da3_model_dir, device=str(rgb_hires.device))
        backbone.eval().requires_grad_(False)
        return super()._extract_da3_features(rgb_hires).detach()

    def _prepare_segmentation_geometry(self, geometry, visible_mask, device,
                                       batch_size=None, dtype=None, image=None):
        if geometry is None or image is None or visible_mask is None:
            raise ValueError("adapter needs DA3 features, RGB, and visible mask in train AND inference")
        batch_size = int(batch_size if batch_size is not None else geometry.shape[0])
        target_dtype = dtype if dtype is not None else image.dtype
        rgb = image.detach().to(device=device, dtype=target_dtype)
        geom = geometry.detach().to(device=device, dtype=target_dtype)
        visible = self._visible_mask_to_binary(
            visible_mask, target_hw=rgb.shape[-2:], device=device,
        )
        if visible is None:
            raise ValueError("unparseable visible mask")
        def expand_batch(tensor):
            if tensor.shape[0] == 1 and batch_size > 1:
                return tensor.expand(batch_size, -1, -1, -1)
            if tensor.shape[0] != batch_size:
                raise ValueError("RGB/Mv/DA3 batch sizes are incompatible")
            return tensor
        rgb, geom, visible = [expand_batch(t) for t in (rgb, geom, visible)]
        # This operation must remain outside no_grad during training: the
        # backbone inputs are detached, but L_seg trains the whole adapter.
        return self.segmentation_unet.feature_adapter(
            rgb, visible.to(dtype=target_dtype), geom,
        )
