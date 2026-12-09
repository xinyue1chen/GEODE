"""
DisentangledHead: replaces UNetModel.self.out with two prediction heads that share
the backbone feature map but produce independent noise predictions for the σ and RGB
channels.

Architecture (SPEC §Two-head architecture):
    backbone features h  [B, C, H, W]
        ├─ σ-head:
        │      sigma_resblock(h) → sigma_feat
        │      sigma_norm + SiLU → sigma_conv(1x1) → ε_σ  [B, 1, H, W]  zero-init
        └─ r-head:
               film_conv(sigma_feat) → γ, β  (each [B, C, H, W])
               h_mod = (1 + γ) ⊙ h + β          FiLM modulation
               r_resblock(h_mod) → r_feat
               r_norm + SiLU → r_conv(1x1) → ε_r  [B, 4, H, W]  zero-init

    return torch.cat([ε_r, ε_σ], dim=1)  →  [B, 5, H, W]

Both final 1×1 convs are zero-initialised so the model starts as pix2gestalt-
equivalent for the RGB channels (ε_r ≈ 0 means σ-head starts producing zero
output, not disturbing the inherited RGB loss).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ldm.modules.diffusionmodules.util import normalization, zero_module


# ---------------------------------------------------------------------------
# Minimal residual block that does NOT require a timestep embedding.
# The backbone ResBlocks already folded timestep info into h; we only need
# a lightweight refinement here.
# ---------------------------------------------------------------------------

class SimpleResBlock(nn.Module):
    """GroupNorm → SiLU → 3×3 Conv → GroupNorm → SiLU → 3×3 Conv, with skip."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = normalization(channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = normalization(channels)
        self.act2 = nn.SiLU()
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act1(self.norm1(x)))
        h = self.conv2(self.act2(self.norm2(h)))
        return x + h


# ---------------------------------------------------------------------------
# Lightweight full-resolution decoder for the sigma-mask readout
# ---------------------------------------------------------------------------

class SigmaHRHead(nn.Module):
    """
    Guided refinement head that closes the resolution gap of the plain sigma
    readout: bilinear x8 upsampling of the 32x32 latent sigma cannot localise
    boundaries (each latent pixel covers 8x8 px), which is where the sigma row
    loses ~10 inv-mIoU points to the RGB-threshold readout.

        inputs = cat([sigma_up_logits (1ch), input_rgb (3ch), visible (1ch)])
        delta  = small guided U-Net(inputs)       # zero-init final conv
        logits = sigma_up_logits + delta          # residual: warm start is
                                                  # exactly the plain readout

    ~0.7M params at base_channels=32 (segmentation UNet is ~2 orders larger).
    The same forward serves training (one-step denoised sigma estimate) and
    inference (final DDIM sample sigma channel divided by the training
    temperature).
    """

    def __init__(self, in_channels: int = 5, base_channels: int = 32) -> None:
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.stem = nn.Conv2d(in_channels, c1, 3, padding=1)
        self.enc1 = SimpleResBlock(c1)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.enc2 = SimpleResBlock(c2)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.mid = SimpleResBlock(c3)
        self.up2 = nn.Conv2d(c3, c2, 3, padding=1)
        self.dec2 = SimpleResBlock(c2)
        self.up1 = nn.Conv2d(c2, c1, 3, padding=1)
        self.dec1 = SimpleResBlock(c1)
        self.out_norm = normalization(c1)
        self.out_act = nn.SiLU()
        self.out_conv = zero_module(nn.Conv2d(c1, 1, kernel_size=1))

    def forward(
        self,
        sigma_logits: torch.Tensor,   # [B, 1, H, W] upsampled, temperature-scaled
        image_rgb: torch.Tensor,      # [B, 3, H, W] occluded input in [-1, 1]
        visible_mask: torch.Tensor,   # [B, 1, H, W] binary {0, 1}
    ) -> torch.Tensor:
        x = torch.cat([sigma_logits, image_rgb, visible_mask], dim=1)
        h1 = self.enc1(self.stem(x))
        h2 = self.enc2(self.down1(h1))
        h3 = self.mid(self.down2(h2))
        d2 = self.dec2(
            self.up2(F.interpolate(h3, size=h2.shape[-2:], mode="nearest")) + h2
        )
        d1 = self.dec1(
            self.up1(F.interpolate(d2, size=h1.shape[-2:], mode="nearest")) + h1
        )
        delta = self.out_conv(self.out_act(self.out_norm(d1)))
        return sigma_logits + delta


# ---------------------------------------------------------------------------
# Decoder-only mask readout from the joint diffusion latent (latent-first)
# ---------------------------------------------------------------------------

class LatentMaskDecoder(nn.Module):
    """
    Decoder-only counterpart of RGBSegmentationUNet[latent-first]: consumes the
    raw joint latent (4ch RGB or 5ch RGB+sigma, 32x32) directly and upsamples
    x8 to pixel-resolution logits — no bilinear pre-upsampling, no re-encoding
    pyramid. Tests whether the U-Net encoder is redundant when the input is
    already an encoded representation (the latent carries no sub-latent-pixel
    detail for an encoder to recover).

        stem -> N context ResBlocks @ latent res -> 3x [nearest x2 + conv + ResBlock]
             -> norm/act -> 1x1 conv -> logits [B, 1, 8H, 8W]

    ~1.4M params at base_channels=128 (vs tens of M for the seg U-Net).
    forward() keeps the RGBSegmentationUNet call signature; the geometry /
    causal / b+ extras are unsupported and rejected loudly.
    """

    def __init__(
        self,
        in_channels: int = 5,
        base_channels: int = 128,
        context_blocks: int = 4,
    ) -> None:
        super().__init__()
        c3 = base_channels
        c2 = max(base_channels // 2, 32)
        c1 = max(base_channels // 4, 32)
        self.stem = nn.Conv2d(in_channels, c3, 3, padding=1)
        self.context = nn.Sequential(
            *[SimpleResBlock(c3) for _ in range(context_blocks)]
        )
        self.up1_conv = nn.Conv2d(c3, c2, 3, padding=1)
        self.up1_res = SimpleResBlock(c2)
        self.up2_conv = nn.Conv2d(c2, c1, 3, padding=1)
        self.up2_res = SimpleResBlock(c1)
        self.up3_conv = nn.Conv2d(c1, c1, 3, padding=1)
        self.up3_res = SimpleResBlock(c1)
        self.out_norm = normalization(c1)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(c1, 1, kernel_size=1)

    def forward(self, x, x_causal=None, geometry=None, return_bplus: bool = False):
        if x_causal is not None or geometry is not None or return_bplus:
            raise ValueError(
                "LatentMaskDecoder does not support causal / geometry / b+ extras"
            )
        h = self.context(self.stem(x))
        h = self.up1_res(self.up1_conv(F.interpolate(h, scale_factor=2, mode="nearest")))
        h = self.up2_res(self.up2_conv(F.interpolate(h, scale_factor=2, mode="nearest")))
        h = self.up3_res(self.up3_conv(F.interpolate(h, scale_factor=2, mode="nearest")))
        return self.out_conv(self.out_act(self.out_norm(h)))


# ---------------------------------------------------------------------------
# Two-head module
# ---------------------------------------------------------------------------

class DisentangledHead(nn.Module):
    """
    Two-head output module for the disentangled amodal diffusion model.

    Args:
        channels:          number of feature channels arriving from the backbone
                           (= model_channels = 320 for SD-based UNet)
        out_channels_r:    output channels for the RGB head (4)
        out_channels_sigma: output channels for the shape head (1)
    """

    def __init__(
        self,
        channels: int,
        out_channels_r: int = 4,
        out_channels_sigma: int = 1,
        da3_in_channels: int = 0,   # Path 2: >0 enables DA3 direct injection into σ-head
        disable_film_to_rgb: bool = False,
        # Form of the shape -> RGB connection, for the interaction ablation:
        #   "film"   multiplicative gate, x <- (1+gamma)*x + beta   (default)
        #   "concat" undirected fusion,   x <- x + W([x; sigma_feat])
        #   "none"   no connection,       x <- x
        # "film" and "concat" both use a zero-initialised C->2C / 2C->C 1x1
        # convolution, so they start from the same identity warm start and have
        # identical parameter counts: the ablation isolates the form of the
        # interaction, not capacity. disable_film_to_rgb=True still selects
        # "none" so existing configs behave exactly as before.
        shape_to_rgb_mode: str = "film",
        # Make the RGB branch reduce exactly to pix2gestalt's original output
        # block at initialisation, so its pretrained weights can be inherited:
        #   r_resblock  becomes identity (its residual conv2 is zero-init)
        #   r_conv      becomes a 3x3 conv, matching the original out.2
        # With the shape->RGB connection also zero-init, the head then computes
        # exactly out(x) at step 0. Off by default because it changes r_conv's
        # kernel size, and checkpoints trained with the 1x1 head cannot load
        # into the 3x3 one.
        pix2gestalt_head_warmstart: bool = False,
        # Auxiliary occlusion-band coordinate field ("scheme b"): a zero-init
        # 1x1 conv off sigma_feat predicting r = d(∂Mv)/(d(∂Mv)+d(∂Ma)) inside
        # the invisible band (0 at the visible boundary, 1 at the far amodal
        # contour). Training-only supervision; the logits are stashed on
        # self.last_band_coord_logits (NOT returned) so the 5-channel output
        # contract used by the samplers is unchanged.
        band_coord_enabled: bool = False,
    ) -> None:
        super().__init__()
        if isinstance(disable_film_to_rgb, str):
            disable_film_to_rgb = disable_film_to_rgb.lower() in ("1", "true", "yes", "on")
        self.disable_film_to_rgb = bool(disable_film_to_rgb)
        mode = str(shape_to_rgb_mode).lower()
        if mode not in ("film", "concat", "none"):
            raise ValueError(
                f"shape_to_rgb_mode must be 'film', 'concat' or 'none', got {shape_to_rgb_mode!r}"
            )
        # The legacy flag wins when set, so old configs keep their behaviour.
        self.shape_to_rgb_mode = "none" if self.disable_film_to_rgb else mode
        if isinstance(band_coord_enabled, str):
            band_coord_enabled = band_coord_enabled.lower() in ("1", "true", "yes", "on")
        self.band_coord_enabled = bool(band_coord_enabled)

        # ── Optional DA3 projection for σ-head (Path 2) ────────────────────
        # Zero-init so σ-head starts as if no DA3 (warm start).
        if da3_in_channels > 0:
            self.da3_proj = nn.Sequential(
                nn.Conv2d(da3_in_channels, channels, kernel_size=1),
                normalization(channels),
                nn.SiLU(),
            )
            nn.init.zeros_(self.da3_proj[0].weight)
            nn.init.zeros_(self.da3_proj[0].bias)
        else:
            self.da3_proj = None

        # ── σ-head ─────────────────────────────────────────────────────────
        self.sigma_resblock = SimpleResBlock(channels)
        self.sigma_norm = normalization(channels)
        self.sigma_act = nn.SiLU()
        # zero-init: σ output starts at 0 → ControlNet-style warm start
        self.sigma_conv = zero_module(
            nn.Conv2d(channels, out_channels_sigma, kernel_size=1)
        )

        # ── Optional band-coordinate head (parallel to sigma_conv) ─────────
        # zero-init: sigmoid(0)=0.5 → uninformative start, no warm-start harm.
        if self.band_coord_enabled:
            self.band_coord_conv = zero_module(
                nn.Conv2d(channels, 1, kernel_size=1)
            )
        else:
            self.band_coord_conv = None
        self.last_band_coord_logits = None

        # ── FiLM generator (σ features → γ, β for r-head) ─────────────────
        # zero-init: γ=0, β=0 at init → x_modulated = x (identity), consistent
        # warm start; without this, random FiLM weights destabilise the pretrained backbone.
        self.film_conv = zero_module(
            nn.Conv2d(channels, 2 * channels, kernel_size=1)
        )
        if self.shape_to_rgb_mode != "film":
            self.film_conv.requires_grad_(False)

        # ── Concat alternative (undirected fusion, same parameter count) ───
        # zero-init so the residual starts at 0 → identical identity warm start
        # to FiLM's gamma=beta=0.
        if self.shape_to_rgb_mode == "concat":
            self.concat_proj = zero_module(
                nn.Conv2d(2 * channels, channels, kernel_size=1)
            )
        else:
            self.concat_proj = None

        # ── r-head ─────────────────────────────────────────────────────────
        self.pix2gestalt_head_warmstart = bool(pix2gestalt_head_warmstart)
        self.r_resblock = SimpleResBlock(channels)
        self.r_norm = normalization(channels)
        self.r_act = nn.SiLU()
        if self.pix2gestalt_head_warmstart:
            # SimpleResBlock is residual (x + h), so zeroing its second conv
            # makes it the identity at init; r_conv then mirrors pix2gestalt's
            # 3x3 out.2 and is loaded from it rather than zero-initialised.
            zero_module(self.r_resblock.conv2)
            self.r_conv = nn.Conv2d(channels, out_channels_r, kernel_size=3, padding=1)
        else:
            # Legacy head. Note this does NOT start out equivalent to
            # pix2gestalt: a zero-init output means the predicted RGB noise is
            # 0, which under the epsilon parameterisation is a degenerate
            # model, and the pretrained out.0/out.2 weights are discarded.
            self.r_conv = zero_module(
                nn.Conv2d(channels, out_channels_r, kernel_size=1)
            )

    def forward(self, x: torch.Tensor, da3_feat=None) -> torch.Tensor:
        """
        Args:
            x:        backbone feature map  [B, channels, H, W]
            da3_feat: optional DA3 layer features  [B, da3_in_channels, H', W']
                      interpolated and added to x before the σ-head (Path 2).
                      r-head always uses the original x (no direct DA3 influence).

        Returns:
            [B, out_channels_r + out_channels_sigma, H, W]
            channel layout: [ε_r (4ch), ε_σ (1ch)]
        """
        # ── Optional DA3 injection into σ branch (Path 2) ──────────────────
        if self.da3_proj is not None and da3_feat is not None:
            da3_res = self.da3_proj(
                F.interpolate(da3_feat.to(dtype=x.dtype),
                              size=x.shape[-2:], mode="bilinear", align_corners=False)
            )
            x_sigma = x + da3_res
        else:
            x_sigma = x

        # ── σ branch ───────────────────────────────────────────────────────
        sigma_feat = self.sigma_resblock(x_sigma)                 # [B, C, H, W]
        eps_sigma = self.sigma_conv(
            self.sigma_act(self.sigma_norm(sigma_feat))
        )                                                          # [B, 1, H, W]

        # ── Band-coordinate branch (training-only auxiliary) ───────────────
        # Stashed, not returned: keeps the [B,5,H,W] output contract intact.
        if self.band_coord_conv is not None:
            self.last_band_coord_logits = self.band_coord_conv(
                self.sigma_act(self.sigma_norm(sigma_feat))
            )                                                      # [B, 1, H, W]

        # ── FiLM modulation of backbone features by σ branch ───────────────
        if self.shape_to_rgb_mode == "none":
            x_modulated = x                                      # ablation: remove sigma->RGB path
        elif self.shape_to_rgb_mode == "concat":
            # Undirected alternative: the backbone may use or ignore the shape
            # features, with no multiplicative gating.
            x_modulated = x + self.concat_proj(
                torch.cat([x, sigma_feat], dim=1)
            )                                                    # [B, C, H, W]
        else:
            film = self.film_conv(sigma_feat)                    # [B, 2C, H, W]
            gamma, beta = film.chunk(2, dim=1)                   # each [B, C, H, W]
            x_modulated = (1.0 + gamma) * x + beta               # [B, C, H, W]

        # ── r branch ───────────────────────────────────────────────────────
        r_feat = self.r_resblock(x_modulated)                     # [B, C, H, W]
        eps_r = self.r_conv(
            self.r_act(self.r_norm(r_feat))
        )                                                          # [B, 4, H, W]

        # Stack: layout matches SPEC [ε_r, ε_σ] → 5ch
        return torch.cat([eps_r, eps_sigma], dim=1)               # [B, 5, H, W]
