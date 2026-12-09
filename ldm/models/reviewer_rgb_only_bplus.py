"""RGB-only completion + the SAME predicted b+ and 11-channel mask decoder.

This is the missing full-system SDF-design ablation requested by Uy7z/bYsN.
The existing stock pix2gestalt RGB teacher is frozen; only the amodal decoder
is trained. No change is made to existing GEODE or the running DA3 experiment.
"""
import torch

from ldm.models.diffusion.ddpm import DisentangledLatentDiffusion, RGBSegmentationUNet
from ldm.modules.ema import LitEma


class RGBOnlyMatchedDecoder(RGBSegmentationUNet):
    """Keep GEODE's exact decoder architecture, replacing only the SDF slot.

    Incoming evidence: RGB proposal(4), observed latent(4), Mv(1), b+(1).
    Decoder input: RGB proposal(4), ZERO(1), observed latent(4), Mv(1), b+(1).
    The one channel inserted here is never derived from an annotated mask.
    """
    def __init__(self, base_channels=64):
        super().__init__(
            in_channels=11, base_channels=base_channels, out_channels=1,
            geom_in_channels=None, bplus_aux_enabled=False,
        )

    @staticmethod
    def match_input(x):
        if x.ndim != 4 or x.shape[1] != 10:
            raise ValueError("RGB-only decoder expects RGB(4)+z_occ(4)+Mv(1)+pred_bplus(1)")
        return torch.cat([x[:, :4], torch.zeros_like(x[:, :1]), x[:, 4:]], dim=1)

    def forward(self, x, x_causal=None, geometry=None, return_bplus=False):
        if x_causal is not None or geometry is not None or return_bplus:
            raise ValueError("this matched ablation uses only the independent predicted-b+ stem input")
        return super().forward(self.match_input(x))


class RGBOnlyBoundaryLatentDiffusion(DisentangledLatentDiffusion):
    def __init__(self, *args, **kwargs):
        required = {
            "channels": 4,
            "disable_sigma_branch": True,
            "mask_only_loss": True,
            "segmentation_unet_enabled": True,
            "segmentation_unet_input_mode": "ddim-latent",
            "segmentation_unet_include_sigma": False,
            "segmentation_unet_include_mv": True,
            "segmentation_unet_include_z_occ": True,
            "segmentation_unet_target_mode": "amodal",
            "segmentation_unet_pred_bplus_input": True,
            "segmentation_unet_stem_geom_source": "predicted_bplus",
            "segmentation_unet_disable_completion_prior": False,
            "segmentation_unet_ddim_steps": 8,
            "segmentation_unet_ddim_eta": 0.0,
            "segmentation_unet_ddim_guidance_scale": 3.0,
            # The initialization is an existing frozen Stage-2 RGB teacher;
            # its light Stage-2 EMA is not a full diffusion-model EMA.
            "segmentation_unet_ddim_use_loaded_ema": False,
            "segmentation_unet_geom_enabled": False,
            "segmentation_unet_geom_input_concat": False,
            "segmentation_unet_geom_mid_enabled": False,
            "segmentation_unet_geom_up3_enabled": False,
            "segmentation_unet_geom_up2_enabled": False,
            "segmentation_unet_geom_support_enabled": False,
            "segmentation_unet_causal_enabled": False,
            "bplus_aux_enabled": False,
            "lora_rank": 0,
            "use_da3_concat": False,
            "use_da3_sigma_head": False,
        }
        for name, value in required.items():
            if name in kwargs and kwargs[name] != value:
                raise ValueError(f"RGB-only+b+ requires {name}={value!r}, got {kwargs[name]!r}")
            kwargs[name] = value
        if not kwargs.get("pred_bplus_ckpt"):
            raise ValueError("the same frozen predicted-b+ checkpoint must be explicit")
        super().__init__(*args, **kwargs)
        self.segmentation_unet = RGBOnlyMatchedDecoder(
            base_channels=int(kwargs.get("segmentation_unet_base_channels", 64)),
        )
        if self.use_ema:
            self.segmentation_unet_ema = LitEma(self.segmentation_unet)
        if any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError("RGB completion must remain frozen")
        print(
            "[RGB-only+b+] completion=stock RGB-only 4ch (frozen); "
            "decoder=GEODE exact 11ch U-Net; SDF input=zero; predicted b+=same frozen checkpoint; "
            f"ddim_steps=8; trainable_decoder_params={sum(p.numel() for p in self.segmentation_unet.parameters())}"
        )

    def on_after_backward(self):
        if getattr(self, "_rgb_only_backward_verified", False):
            return
        stem_grad = self.segmentation_unet.stem.conv1.weight.grad
        if stem_grad is None or not bool(stem_grad.abs().sum() > 0):
            raise RuntimeError("amodal segmentation loss did not reach the decoder")
        if bool(stem_grad[:, 4].abs().sum() > 0):
            raise RuntimeError("the removed SDF slot must remain zero")
        if any(p.grad is not None for p in self.model.parameters()):
            raise RuntimeError("frozen RGB completion unexpectedly received gradients")
        self._rgb_only_backward_verified = True
        print("[RGB-only+b+] first backward verified: decoder learns, SDF slot zero, RGB teacher frozen")
