"""
Loss functions for the disentangled amodal diffusion model.

Total loss (SPEC §Training loss):
    L = L_rgb + λ_1 · L_shape_eps + λ_2 · w_t · L_shape_aux

where:
    L_rgb        = MSE(ε̂_r,  ε_r)          4-channel RGB noise MSE
    L_shape_eps  = MSE(ε̂_σ,  ε_σ)          1-channel shape noise MSE
    ẑ_{0,σ}      = (z_{t,σ} - √(1-ᾱ_t) ε̂_σ) / √ᾱ_t
    σ̂            = sigmoid( upsample(ẑ_{0,σ}, 8×) )
    L_shape_aux  = DiceLoss(σ̂, σ_gt) + 0.5 · BCE(σ̂, σ_gt)
    w_t          = ᾱ_t          (auxiliary loss only meaningful at low noise)
"""

import torch
import torch.nn.functional as F


def dice_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """
    Soft Dice loss for binary segmentation.

    Shape trace (B=batch, H,W=spatial):
        pred   [B, 1, H, W]  probabilities in (0, 1)
        target [B, 1, H, W]  binary labels  in {0, 1}
        →      [B]           per-sample Dice loss

    Caller should call .mean() on the returned tensor.
    """
    # flatten spatial dims
    pred_flat   = pred.reshape(pred.shape[0], -1)    # [B, H*W]
    target_flat = target.reshape(target.shape[0], -1) # [B, H*W]

    intersection = (pred_flat * target_flat).sum(dim=1)                  # [B]
    union        = pred_flat.sum(dim=1) + target_flat.sum(dim=1)         # [B]
    return 1.0 - (2.0 * intersection + smooth) / (union + smooth)        # [B]


def disentangled_loss(
    eps_hat:               torch.Tensor,  # [B, 5, h, w]  full model output (eps-pred)
    eps_gt:                torch.Tensor,  # [B, 5, h, w]  ground-truth noise
    z_t_sigma:             torch.Tensor,  # [B, 1, h, w]  noisy σ latent channel
    sqrt_alphas:           torch.Tensor,  # [B, 1, 1, 1]  √ᾱ_t per sample
    sqrt_one_minus_alphas: torch.Tensor,  # [B, 1, 1, 1]  √(1−ᾱ_t) per sample
    alpha_bar:             torch.Tensor,  # [B, 1, 1, 1]  ᾱ_t per sample  (for w_t)
    sigma_gt_hires:        torch.Tensor,  # [B, 1, H, W]  full-res binary amodal mask
    lambda1: float = 1.0,
    lambda2: float = 0.5,
    aux_weight_map:        torch.Tensor = None,  # [B, 1, H, W]  optional pixel weights
):
    """
    Compute the disentangled training loss and return (total, component_dict).

    Tensor shape trace
    ------------------
    eps_hat[:, :4]  → eps_r_hat  [B, 4, h, w]
    eps_hat[:, 4:5] → eps_s_hat  [B, 1, h, w]
    eps_gt[:, :4]   → eps_r_gt   [B, 4, h, w]
    eps_gt[:, 4:5]  → eps_s_gt   [B, 1, h, w]

    L_rgb          scalar  (mean over B,4,h,w)
    L_shape_eps    scalar
    z0_sigma       [B, 1, h, w]
    sigma_hat      [B, 1, H, W]  after upsample+sigmoid
    L_shape_aux    scalar
    w_t            scalar  (mean of alpha_bar)
    L              scalar
    """
    eps_r_hat = eps_hat[:, :4]   # [B, 4, h, w]
    eps_s_hat = eps_hat[:, 4:5]  # [B, 1, h, w]
    eps_r_gt  = eps_gt[:, :4]    # [B, 4, h, w]
    eps_s_gt  = eps_gt[:, 4:5]   # [B, 1, h, w]

    # ── Noise-space losses ────────────────────────────────────────────────
    L_rgb        = F.mse_loss(eps_r_hat, eps_r_gt)
    L_shape_eps  = F.mse_loss(eps_s_hat, eps_s_gt)

    # ── Auxiliary pixel-space loss ─────────────────────────────────────────
    # Recover predicted x_0 for the σ channel via eps-parameterisation:
    #   ẑ_{0,σ} = (z_{t,σ} − √(1−ᾱ_t) · ε̂_σ) / √ᾱ_t
    z0_sigma = (
        z_t_sigma - sqrt_one_minus_alphas[:, :1] * eps_s_hat
    ) / sqrt_alphas[:, :1].clamp(min=1e-8)                     # [B, 1, h, w]

    # Upsample to image resolution (8× for SD latents) and sigmoid
    H, W = sigma_gt_hires.shape[-2:]
    sigma_hat = torch.sigmoid(
        F.interpolate(z0_sigma, size=(H, W), mode="bilinear", align_corners=False)
    )                                                            # [B, 1, H, W]

    # Dice + 0.5 × BCE. aux_weight_map ("scheme a": e.g. a soft band around the
    # far amodal contour inside the invisible region) reweights the pixel-wise
    # BCE term only; dice stays global — it measures overlap, and per-pixel
    # weighting would change its semantics.
    if aux_weight_map is not None:
        w = aux_weight_map.to(device=sigma_hat.device, dtype=sigma_hat.dtype)
        bce_map = F.binary_cross_entropy(sigma_hat, sigma_gt_hires, reduction="none")
        bce = (w * bce_map).sum() / w.sum().clamp(min=1.0)
    else:
        bce = F.binary_cross_entropy(sigma_hat, sigma_gt_hires, reduction="mean")
    dice  = dice_loss(sigma_hat, sigma_gt_hires).mean()
    L_shape_aux = dice + 0.5 * bce

    # ── Noise-level weight: auxiliary term only meaningful at low t ────────
    w_t = alpha_bar[:, :1].mean()                               # scalar

    # ── Total ─────────────────────────────────────────────────────────────
    L = L_rgb + lambda1 * L_shape_eps + lambda2 * w_t * L_shape_aux

    components = {
        "loss_rgb":        L_rgb.detach(),
        "loss_shape_eps":  L_shape_eps.detach(),
        "loss_shape_aux":  L_shape_aux.detach(),
        "loss_total":      L.detach(),
    }
    return L, components
