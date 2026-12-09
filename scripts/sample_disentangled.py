"""
Disentangled amodal completion — inference script.

Usage (vanilla):
    python scripts/sample_disentangled.py \\
        --config  configs/disentangled.yaml \\
        --ckpt    ckpt/disentangled.ckpt \\
        --input   path/to/occluded.png \\
        --mask    path/to/visible_mask.png \\
        --outdir  outputs/ \\
        --ddim_steps 200 --scale 3.0

Usage (with DA3 geometric guidance):
    python scripts/sample_disentangled.py ... --da3_guidance --tau 0.05

Key differences from inference.py:
  1. Initial noise shape [5, h//8, w//8]  (not 4)
  2. c_concat is [B, 9, h, w]: E_occ(4) + E_vis(4) + sigma_sc(1)
  3. Per-step sigma self-conditioning: sigma_sc updated from pred_x0 each step
  4. Output: RGB decoded from z_0[:,:4]; amodal mask from z_0[:,4:5]
  5. Optional DA3 gradient guidance on the sigma channel
"""

import argparse
import contextlib
import gc
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from omegaconf import OmegaConf
from PIL import Image
from tqdm import tqdm

from ldm.models.diffusion.ddim import DDIMSampler
from ldm.util import instantiate_from_config


# ---------------------------------------------------------------------------
# Model loading (identical to inference.py)
# ---------------------------------------------------------------------------

def load_model_from_config(config, ckpt, device, verbose=False):
    print(f"Loading model from {ckpt}")
    pl_sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    if "global_step" in pl_sd:
        print(f"Global Step: {pl_sd['global_step']}")
    sd = pl_sd["state_dict"]
    ckpt_lora_keys = [k for k in sd if "lora_A" in k or "lora_B" in k]
    ckpt_seg_keys = [k for k in sd if k.startswith("segmentation_unet.")]
    model_config = OmegaConf.create(OmegaConf.to_container(config.model, resolve=True))
    model_config.params.pop("ckpt_path", None)
    # The earlier Stage-1 model used a 1×1 RGB output convolution. New Stage-1
    # checkpoints inherit pix2gestalt's 3×3 RGB convolution on initialization.
    rgb_weight = sd.get("model.diffusion_model.disentangled_head.r_conv.weight")
    if rgb_weight is not None:
        kernel_size = tuple(rgb_weight.shape[-2:])
        if kernel_size not in {(1, 1), (3, 3)}:
            raise ValueError(f"Unsupported RGB output kernel in {ckpt}: {kernel_size}")
        model_config.params.unet_config.params.pix2gestalt_head_warmstart = kernel_size == (3, 3)
    model = instantiate_from_config(model_config)
    expected_lora = getattr(model, "lora_rank", 0) > 0
    expected_seg = (
        getattr(model, "segmentation_unet_enabled", False)
        and getattr(model, "segmentation_unet", None) is not None
    )
    model_lora_keys = [n for n, _ in model.named_parameters() if "lora_A" in n or "lora_B" in n]
    model_seg_keys = [n for n, _ in model.named_parameters() if n.startswith("segmentation_unet.")]
    m, u = model.load_state_dict(sd, strict=False)
    del pl_sd, sd
    gc.collect()
    missing_lora = [k for k in m if "lora_A" in k or "lora_B" in k]
    missing_seg = [k for k in m if k.startswith("segmentation_unet.")]
    lora_b_abs = sum(float(p.detach().abs().sum().cpu()) for n, p in model.named_parameters() if "lora_B" in n)
    print(
        "[load-check] "
        f"lora_expected={expected_lora} rank={getattr(model, 'lora_rank', 0)} "
        f"alpha={getattr(model, 'lora_alpha', None)} "
        f"model_lora_tensors={len(model_lora_keys)} ckpt_lora_tensors={len(ckpt_lora_keys)} "
        f"missing_lora={len(missing_lora)} lora_B_abs_sum={lora_b_abs:.6g}"
    )
    print(
        "[load-check] "
        f"seg_unet_expected={expected_seg} "
        f"model_seg_tensors={len(model_seg_keys)} ckpt_seg_tensors={len(ckpt_seg_keys)} "
        f"missing_seg={len(missing_seg)}"
    )
    print(f"[load-check] load_state_dict missing={len(m)} unexpected={len(u)}")
    if expected_lora and not ckpt_lora_keys:
        print("[warn] LoRA is enabled in config, but checkpoint contains no LoRA tensors.")
    if expected_lora and missing_lora:
        print(f"[warn] Missing LoRA tensors after load, first keys: {missing_lora[:8]}")
    if expected_lora and lora_b_abs == 0.0:
        print("[warn] LoRA B tensors sum to zero after load; adapters are likely untrained/no-op.")
    if expected_seg and not ckpt_seg_keys:
        print("[warn] segmentation_unet is enabled in config, but checkpoint contains no segmentation_unet tensors.")
    if expected_seg and missing_seg:
        print(f"[warn] Missing segmentation_unet tensors after load, first keys: {missing_seg[:8]}")
    if verbose:
        if m:
            print("Missing keys:", m)
        if u:
            print("Unexpected keys:", u)
    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Image I/O helpers
# ---------------------------------------------------------------------------

def load_image_256(path: str) -> np.ndarray:
    """Load RGB image, resize to 256x256, return uint8 [H,W,3]."""
    img = Image.open(path).convert("RGB").resize((256, 256))
    return np.array(img)


def load_mask_256(path: str) -> np.ndarray:
    """Load grayscale mask, resize to 256x256, return uint8 [H,W]."""
    mask = Image.open(path).convert("L").resize((256, 256))
    return np.array(mask)


def process_input(arr: np.ndarray, device) -> torch.Tensor:
    """
    Convert HxWx3 uint8 or HxW uint8 image to normalized [-1,1] tensor.
    Shape trace:
        [H, W, 3] uint8  ->  [1, 3, H, W] float  in [-1,1]
        [H, W]    uint8  ->  [1, 1, H, W] float  in [-1,1]  (for mask)
    """
    t = torch.from_numpy(arr).float() / 255.0 * 2.0 - 1.0  # [-1, 1]
    if t.dim() == 2:
        t = t.unsqueeze(0).unsqueeze(0)   # [1, 1, H, W]
    else:
        t = t.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
    return t.to(device)


# ---------------------------------------------------------------------------
# Custom DDIM loop with per-step sigma self-conditioning
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_disentangled(
    model,
    cond_base,          # dict: {"c_concat": [B,base_ch,h,w], "c_crossattn": [...], optionally "da3_feat": [...]}
    uc_base,            # dict: same layout but zeros, or None if scale==1
    h: int,
    w: int,
    n_samples: int,
    ddim_steps: int,
    ddim_eta: float,
    scale: float,
    device,
    da3_guidance=False,
    da3_kwargs=None,
    da3_scale: float = 300.0,
):
    """
    Custom DDIM loop maintaining sigma self-conditioning across steps.

    Tensor flow per step:
        sigma_sc        [B, 1, h, w]   updated from pred_x0 after each step
        c_concat        [B, 9, h, w]   = cat(cond_base c_concat[8], sigma_sc[1])
        p_sample_ddim input:
            z_t         [B, 5, h, w]   noisy 5-ch latent
            cond        {"c_concat": [B,9,h,w], "c_crossattn": ...}
        p_sample_ddim output:
            z_t         [B, 5, h, w]   one step denoised
            pred_x0     [B, 5, h, w]   predicted clean latent

    After loop:
        z_0[:, :4]   -> VAE decode -> RGB [B, 3, H, W]
        z_0[:, 4:5]  -> 8x upsample -> sigmoid -> amodal mask [B, 1, H, W]
    """
    sampler = DDIMSampler(model)
    sampler.make_schedule(ddim_num_steps=ddim_steps, ddim_eta=ddim_eta, verbose=False)

    B    = n_samples
    h_l  = h // 8   # latent height
    w_l  = w // 8   # latent width

    # disable_sigma_branch runs a plain 4-channel pix2gestalt latent: no shape
    # channel to denoise and no sigma self-conditioning slot in c_concat
    # (ddpm.py sizes it as base_ch + 0 in that mode), so both must follow the
    # model rather than being hard-coded to the 5-channel layout.
    n_lat    = int(getattr(model, "channels", 5))
    has_sigma = not bool(getattr(model, "disable_sigma_branch", False))
    z_t      = torch.randn(B, n_lat, h_l, w_l, device=device)   # [B, 4/5, h, w]
    sigma_sc = (torch.zeros(B, 1, h_l, w_l, device=device)
                if has_sigma else None)                          # [B, 1, h, w] or None

    timesteps   = np.flip(sampler.ddim_timesteps)
    total_steps = len(timesteps)

    # Replicate base conditioning for batch size
    c_concat_base = cond_base["c_concat"][0].expand(B, -1, -1, -1)   # [B, base_ch, h, w]
    c_cross       = [c.expand(B, -1, -1) for c in cond_base["c_crossattn"]]
    # DA3 feat from cond_base (Path 2); None if not using DA3 sigma head
    da3_feat_base = cond_base.get("da3_feat")
    if da3_feat_base is not None:
        da3_feat_B = da3_feat_base.expand(B, -1, -1, -1)
    else:
        da3_feat_B = None

    if uc_base is not None:
        uc_concat_base = uc_base["c_concat"][0].expand(B, -1, -1, -1)
        uc_cross       = [c.expand(B, -1, -1) for c in uc_base["c_crossattn"]]
        uc_da3_feat    = uc_base.get("da3_feat")
        if uc_da3_feat is not None:
            uc_da3_feat_B = uc_da3_feat.expand(B, -1, -1, -1)
        else:
            uc_da3_feat_B = None

    for i, step in enumerate(tqdm(timesteps, desc="Sampling", disable=True)):
        index = total_steps - i - 1
        ts    = torch.full((B,), int(step), device=device, dtype=torch.long)

        # Build (base_ch+1)-ch c_concat with current sigma_sc
        c_sc = torch.cat([c_concat_base, sigma_sc], dim=1) if has_sigma else c_concat_base
        da3_kv = {"da3_feat": da3_feat_B} if da3_feat_B is not None else {}
        cond = {"c_concat": [c_sc], "c_crossattn": c_cross, **da3_kv}

        if uc_base is not None:
            # Self-conditioning describes the current sample trajectory, not an
            # external condition.  Feed the same previous-step sigma estimate to
            # both CFG branches so their difference only reflects image/CLIP
            # conditioning; zeroing it here would also guide on sigma_sc itself.
            uc_sc = (torch.cat([uc_concat_base, sigma_sc], dim=1)
                     if has_sigma else uc_concat_base)
            uc_da3_kv = {"da3_feat": uc_da3_feat_B} if uc_da3_feat_B is not None else {}
            uc   = {"c_concat": [uc_sc], "c_crossattn": uc_cross, **uc_da3_kv}
        else:
            uc = None

        if da3_guidance and da3_kwargs is not None:
            # Guided step: gradient on sigma channel
            z_t, pred_x0 = _guided_ddim_step(
                sampler, z_t, cond, ts, index, uc, scale, da3_kwargs, da3_scale=da3_scale
            )
        else:
            z_t, pred_x0 = sampler.p_sample_ddim(
                z_t, cond, ts, index=index,
                unconditional_guidance_scale=scale,
                unconditional_conditioning=uc,
            )

        # Update sigma self-conditioning from predicted x0.
        # Clamp to avoid blowup at high-noise steps (pred_x0 = z_t/sqrt(abar)
        # diverges when abar→0, i.e. early steps of a long DDIM chain).
        # z_sigma: binary∈[0,1] or SDF∈[-1,1]; ±3 is a safe bound at high-noise steps.
        if has_sigma:
            sigma_sc = pred_x0[:, 4:5].detach().clamp(-3.0, 3.0)

    # Final z_0 = z_t after all denoising steps
    z_0 = z_t  # [B, 5, h, w]
    return z_0


def _guided_ddim_step(sampler, z_t, cond, ts, index, uc, scale, da3_kwargs, da3_scale=300.0):
    """
    One DDIM step with DA3 gradient guidance on the sigma channel.

    Guidance modifies eps_hat:
        eps_guided = eps_hat + sqrt(1 - abar_t) * grad_E
    where E depends only on sigma_hat (derived from z0_hat[:,4:5]).

    Crucially: grad_E[:,:4] ≈ 0 because E only depends on z_t[:,4:5]
    (eps_hat is computed in no_grad so the gradient path only flows through
    the explicit formula z0_hat = (z_t - sqrt(1-abar)*eps_hat) / sqrt(abar)).

    Shape trace:
        z_t           [B, 5, h, w]  requires_grad=True
        eps_hat       [B, 5, h, w]  no grad (torch.no_grad block)
        z0_hat        [B, 5, h, w]  grad flows via z_t only
        sigma_hat     [B, 1, H, W]  sigmoid(upsample(z0_hat[:,4:5]))
        E             scalar
        grad_E        [B, 5, h, w]  [:,:4] should be ~0
    """
    from ldm.guidance.da3_energy import combined_energy

    model = sampler.model

    # DDIM schedule params for this step
    a_t          = torch.full((z_t.shape[0], 1, 1, 1), sampler.ddim_alphas[index], device=z_t.device)
    sqrt_1m_at   = torch.full((z_t.shape[0], 1, 1, 1), sampler.ddim_sqrt_one_minus_alphas[index], device=z_t.device)

    z_t_grad = z_t.detach().requires_grad_(True)

    # eps_hat computed with no grad so it acts as constant w.r.t. z_t_grad
    with torch.no_grad():
        if uc is not None:
            # CFG: duplicate and split
            x_in = torch.cat([z_t_grad.detach()] * 2)
            t_in = torch.cat([ts] * 2)
            c_in = {}
            for k in cond:
                if isinstance(cond[k], list):
                    # list keys (c_concat, c_crossattn): concatenate along batch inside each list element
                    c_in[k] = [torch.cat([uc[k][i], cond[k][i]]) for i in range(len(cond[k]))]
                else:
                    # tensor keys (da3_feat): concatenate along batch dim directly
                    c_in[k] = torch.cat([uc[k], cond[k]])
            e_uncond, e_cond = model.apply_model(x_in, t_in, c_in).chunk(2)
            eps_hat = e_uncond + scale * (e_cond - e_uncond)
        else:
            eps_hat = model.apply_model(z_t_grad.detach(), ts, cond)

    # z0_hat with grad through z_t_grad (eps_hat is constant here)
    # torch.enable_grad() overrides the outer @torch.no_grad() on sample_disentangled
    with torch.enable_grad():
        z0_hat   = (z_t_grad - sqrt_1m_at * eps_hat) / a_t.sqrt()
        H, W     = z_t.shape[-2] * 8, z_t.shape[-1] * 8
        sigma_hat = torch.sigmoid(
            F.interpolate(z0_hat[:, 4:5], size=(H, W), mode="bilinear", align_corners=False)
        )

        E = combined_energy(sigma_hat, **da3_kwargs)
        grad_E = torch.autograd.grad(E, z_t_grad)[0]   # [B, 5, h, w]; [:,:4] ≈ 0

    # Shift eps (da3_scale amplifies gradient so it's large enough to affect binary IoU)
    eps_guided = eps_hat + da3_scale * sqrt_1m_at * grad_E.detach()

    # DDIM step with guided eps (replicate p_sample_ddim arithmetic)
    a_prev  = torch.full_like(a_t, sampler.ddim_alphas_prev[index])
    sigma_t = torch.full_like(a_t, sampler.ddim_sigmas[index])
    pred_x0 = (z_t_grad.detach() - sqrt_1m_at * eps_guided) / a_t.sqrt()
    dir_xt  = (1.0 - a_prev - sigma_t ** 2).sqrt() * eps_guided
    noise   = sigma_t * torch.randn_like(z_t)
    x_prev  = a_prev.sqrt() * pred_x0 + dir_xt + noise
    return x_prev.detach(), pred_x0.detach()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def infer_with_model(
    model,
    input_image: np.ndarray,   # [H, W, 3] uint8
    visible_mask: np.ndarray,  # [H, W]    uint8
    device,
    scale: float = 3.0,
    n_samples: int = 1,
    ddim_steps: int = 200,
    ddim_eta: float = 1.0,
    h: int = 256,
    w: int = 256,
    da3_guidance: bool = False,
    tau: float = 0.05,
    da3_scale: float = 300.0,
    use_ema: bool = True,
    use_segmentation_unet_mask: bool = False,
    seg_unet_on_input: bool = False,
    seg_unet_input_mode: str = None,
    mask_threshold: float = 0.5,
    return_mask_probs: bool = False,
    return_sigma_probs: bool = False,
):
    """
    Inference with a pre-loaded model. Use this for batch evaluation to avoid
    reloading the model on every call.

    Automatically detects whether the model uses DA3 training-time features
    (use_da3_concat / use_da3_sigma_head) and extracts them for inference.

    Args:
        use_ema: whether to use EMA weights during inference. Set False to evaluate
                 without EMA (useful for ablations). Default True.
        seg_unet_input_mode: what the segmentation UNet segments —
                 "completion-first" (decoded x0 RGB, default), "seg-first"
                 (occluded input RGB, skips diffusion sampling entirely), or
                 "latent-first" (sampled z_0 RGB latent, upsampled, no VAE decode).
                 If None, falls back to seg_unet_on_input / the model's training mode.
        return_sigma_probs: additionally return the sigma-latent mask probabilities
                 (the diffusion UNet's own amodal mask) from the same z_0 sample,
                 for completion-first vs sigma-channel comparison. None entries when
                 sampling is skipped (seg-first).

    Returns:
        rgb_outputs   list[np.ndarray]  [H,W,3] uint8 RGB reconstructions
        mask_outputs  list[np.ndarray]  [H,W]   bool  amodal masks
    """
    ema_ctx = model.ema_scope if use_ema else contextlib.nullcontext

    if seg_unet_input_mode is None:
        seg_unet_input_mode = (
            "seg-first" if seg_unet_on_input
            else getattr(model, "segmentation_unet_input_mode", "completion-first")
        )
    if seg_unet_input_mode not in ("completion-first", "seg-first", "latent-first", "ddim-latent"):
        raise ValueError(f"unknown seg_unet_input_mode: {seg_unet_input_mode!r}")
    seg_unet_on_input = seg_unet_on_input or (
        use_segmentation_unet_mask and seg_unet_input_mode == "seg-first"
    )

    # Detect DA3 training-time paths from model config
    use_da3_concat     = getattr(model, "use_da3_concat",     False)
    use_da3_sigma_head = getattr(model, "use_da3_sigma_head", False)
    use_seg_unet_geom = (
        bool(use_segmentation_unet_mask)
        and getattr(model, "segmentation_unet", None) is not None
        and getattr(model, "segmentation_unet_geom_enabled", False)
    )
    use_da3_train      = use_da3_concat or use_da3_sigma_head or use_seg_unet_geom

    # ── Encode conditions ────────────────────────────────────────────────
    # x_occ:  [1, 3, H, W] in [-1,1]
    x_occ_t = process_input(input_image, device)

    with torch.no_grad():
        with ema_ctx():
            # DA3 training-time feature extraction (Path 1 and/or Path 2)
            da3_feat = None
            if use_da3_train:
                da3_feat = model._extract_da3_features(x_occ_t)          # [1, C_da3, H', W']

            if seg_unet_on_input:
                if not use_segmentation_unet_mask:
                    raise RuntimeError("seg_unet_on_input requires use_segmentation_unet_mask=True")
                if getattr(model, "segmentation_unet", None) is None:
                    raise RuntimeError("seg_unet_on_input=True but model has no segmentation_unet")
                geom_cond = None
                if getattr(model, "segmentation_unet_geom_enabled", False):
                    _geom_src = getattr(model, "segmentation_unet_geom_source", "da3")
                    if da3_feat is None and _geom_src == "da3":
                        raise RuntimeError("segmentation_unet_geom_enabled requires DA3 features")
                    vm = torch.from_numpy((visible_mask > 0).astype(np.float32)).to(x_occ_t.device)
                    geom_cond = model._prepare_segmentation_geometry(
                        geometry=da3_feat,
                        visible_mask=vm,
                        device=x_occ_t.device,
                        batch_size=x_occ_t.shape[0],
                        dtype=x_occ_t.dtype,
                        image=x_occ_t,
                    )
                # Geometry as extra stem channels (predicted_bplus): must mirror
                # training, where it is appended after any causal Mv channel.
                def _with_geom(_t, _g=None):
                    if geom_cond is None or not getattr(
                        model, "segmentation_unet_geom_input_concat", False
                    ):
                        return _t
                    return torch.cat(
                        [_t, model._geometry_as_input_channels(geom_cond, _t)], dim=1
                    )
                if getattr(model, "segmentation_unet_causal_enabled", False):
                    _vis_bin = torch.from_numpy((visible_mask > 0).astype(np.float32)).to(x_occ_t.device)
                    if _vis_bin.dim() == 2:
                        _vis_bin = _vis_bin[None, None]
                    if _vis_bin.shape[-2:] != x_occ_t.shape[-2:]:
                        _vis_bin = F.interpolate(_vis_bin, size=x_occ_t.shape[-2:], mode="nearest")
                    _vis_bin_B = _vis_bin.expand(x_occ_t.shape[0], -1, -1, -1).to(dtype=x_occ_t.dtype)
                    _x_full = torch.cat([x_occ_t, _vis_bin_B], dim=1)  # [B,4]: full path cat([X, Mv])
                    _x_causal = torch.cat([torch.zeros_like(x_occ_t), _vis_bin_B], dim=1)  # [B,4]: do(X=0)
                    _seg_res = model.segmentation_unet(
                        _with_geom(_x_full), x_causal=_with_geom(_x_causal), geometry=geom_cond
                    )
                    if isinstance(_seg_res, tuple):
                        _lf, _lc = _seg_res
                        _eps = 1e-8
                        _temp = getattr(model, "segmentation_unet_causal_alpha_temperature", 0.5)
                        _pf = torch.sigmoid(_lf)
                        _pc = torch.sigmoid(_lc)
                        _ef = -(_pf * (_pf + _eps).log() + (1 - _pf) * (1 - _pf + _eps).log()).mean()
                        _ec = -(_pc * (_pc + _eps).log() + (1 - _pc) * (1 - _pc + _eps).log()).mean()
                        _alpha = torch.sigmoid((_ef - _ec) / _temp).item()
                        seg_logits = _alpha * _lc + (1.0 - _alpha) * _lf
                    else:
                        seg_logits = _seg_res
                elif getattr(model, "segmentation_unet_include_mv", False):
                    _mv = model._visible_mask_to_binary(
                        visible_mask=torch.from_numpy((visible_mask > 0).astype(np.float32)),
                        target_hw=x_occ_t.shape[-2:],
                        device=x_occ_t.device,
                    ).expand(x_occ_t.shape[0], -1, -1, -1).to(dtype=x_occ_t.dtype)
                    seg_logits = model.segmentation_unet(
                        _with_geom(torch.cat([x_occ_t, _mv], dim=1)), geometry=geom_cond
                    )
                else:
                    seg_logits = model.segmentation_unet(_with_geom(x_occ_t), geometry=geom_cond)
                if seg_logits.shape[-2:] != (h, w):
                    seg_logits = F.interpolate(
                        seg_logits, size=(h, w), mode="bilinear", align_corners=False
                    )
                mask_probs = torch.sigmoid(seg_logits).squeeze(1)
                sigma_bin = mask_probs > float(mask_threshold)
                x_rgb = torch.clamp((x_occ_t + 1.0) / 2.0, 0, 1)

                rgb_outputs = []
                mask_outputs = []
                mask_prob_outputs = []
                for i in range(x_rgb.shape[0]):
                    rgb_np = (255.0 * rearrange(x_rgb[i].cpu().numpy(), "c h w -> h w c")).astype(np.uint8)
                    mask_np = sigma_bin[i].cpu().numpy()
                    prob_np = mask_probs[i].cpu().numpy()
                    rgb_outputs.append(rgb_np)
                    mask_outputs.append(mask_np)
                    mask_prob_outputs.append(prob_np)
                if return_sigma_probs:
                    # no diffusion sampling in seg-first mode → no sigma latent
                    sigma_prob_outputs = [None] * len(mask_outputs)
                    if return_mask_probs:
                        return rgb_outputs, mask_outputs, mask_prob_outputs, sigma_prob_outputs
                    return rgb_outputs, mask_outputs, sigma_prob_outputs
                if return_mask_probs:
                    return rgb_outputs, mask_outputs, mask_prob_outputs
                return rgb_outputs, mask_outputs

            # p_modal: replicate 1ch mask to 3ch, then encode. This is only
            # needed for completion/latent-first diffusion paths.
            rgb_mask = np.stack([visible_mask] * 3, axis=-1)  # [H, W, 3] uint8
            p_modal_t = process_input(rgb_mask, device)        # [1, 3, H, W]

            # CLIP embedding for cross-attention
            clip_emb = model.get_learned_conditioning(x_occ_t)   # [1, 1, 768]
            clip_emb = model.cc_projection(clip_emb)              # [1, 1, 768]

            # VAE encodings for c_concat
            e_occ  = model.encode_first_stage(x_occ_t).mode().detach()   # [1, 4, h, w]
            e_vis  = model.encode_first_stage(p_modal_t).mode().detach() # [1, 4, h, w]
            c_concat_base = torch.cat([e_occ, e_vis], dim=1)             # [1, 8, h, w]

            if use_da3_concat and da3_feat is not None:
                _dt            = c_concat_base.dtype
                geom_enc       = model.geom_adapter(da3_feat.to(dtype=_dt), p_modal_t.to(dtype=_dt))
                c_concat_base  = torch.cat([c_concat_base, geom_enc], dim=1)  # [1, 12, h, w]

    h_l, w_l = h // 8, w // 8
    base_ch = c_concat_base.shape[1]   # 8 (no DA3 concat) or 12 (DA3 concat)

    da3_cond_kv = {"da3_feat": da3_feat} if (use_da3_sigma_head and da3_feat is not None) else {}

    cond_base = {
        "c_concat":    [c_concat_base],
        "c_crossattn": [clip_emb],
        **da3_cond_kv,
    }
    if scale != 1.0:
        # Path 1 geom_enc is part of c_concat, so CFG uncond zeros it together
        # with E_occ and E_vis.
        uc_c_concat = torch.zeros(1, base_ch, h_l, w_l, device=device, dtype=c_concat_base.dtype)
        uc_base = {
            "c_concat":    [uc_c_concat],
            "c_crossattn": [torch.zeros_like(clip_emb)],
            **da3_cond_kv,    # same DA3 features for uc (Path 2 always-on)
        }
    else:
        uc_base = None

    # ── Optional DA3 inference-time guidance kwargs ───────────────────────
    da3_kw = None
    if da3_guidance:
        from ldm.guidance.da3_energy import compute_da3_kwargs
        da3_kw = compute_da3_kwargs(input_image, visible_mask, tau=tau, device=device)

    # ── Sample ──────────────────────────────────────────────────────────
    # No-completion is a controlled source ablation: preserve the trained
    # SegUNet stem width by filling its RGB+sigma slots with zeros, while
    # avoiding the DDIM trajectory altogether.
    disable_completion_prior = bool(
        getattr(model, "segmentation_unet_disable_completion_prior", False)
    )
    if disable_completion_prior:
        if seg_unet_input_mode != "ddim-latent":
            raise RuntimeError(
                "segmentation_unet_disable_completion_prior requires ddim-latent inference"
            )
        z_0 = torch.zeros(
            n_samples,
            int(getattr(model, "channels", 5)),
            h_l,
            w_l,
            device=device,
            dtype=c_concat_base.dtype,
        )
    else:
        with ema_ctx():
            z_0 = sample_disentangled(
                model=model,
                cond_base=cond_base,
                uc_base=uc_base,
                h=h, w=w,
                n_samples=n_samples,
                ddim_steps=ddim_steps,
                ddim_eta=ddim_eta,
                scale=scale,
                device=device,
                da3_guidance=da3_guidance,
                da3_kwargs=da3_kw,
                da3_scale=da3_scale,
            )

    # ── Decode ───────────────────────────────────────────────────────────
    with torch.no_grad():
        # RGB: decode first 4 channels through VAE.
        x_dec = model.decode_first_stage(z_0[:, :4])      # [B, 3, H, W] in [-1,1]
        x_rgb = torch.clamp((x_dec + 1.0) / 2.0, 0, 1)    # [0, 1]

        # Sigma-latent mask (the diffusion UNet's own amodal prediction), kept
        # for side-by-side reporting against the segmentation UNet mask.
        # Logits are divided by the training temperature so the sigmoid matches
        # the calibration the BCE was trained under (sigmoid(σ/T)); without it
        # the probabilities cluster around 0.5 and threshold sweeps scan 1/T
        # times more logit range than they appear to. The 0.5 readout itself is
        # unchanged (σ > 0 either way).
        sigma_probs_t = None
        _has_sigma_ch = not bool(getattr(model, "disable_sigma_branch", False))
        if _has_sigma_ch and (return_sigma_probs or not use_segmentation_unet_mask):
            _sigma_temp = max(
                float(getattr(model, "sigma_mask_temperature", 1.0)), 1e-6
            )
            sigma_probs_t = torch.sigmoid(
                F.interpolate(
                    z_0[:, 4:5], size=(h, w), mode="bilinear", align_corners=False
                ) / _sigma_temp
            ).squeeze(1)  # [B, H, W] in (0,1)

        # Segmentation UNet input: decoded RGB (completion-first) or the raw
        # RGB latent upsampled to pixel resolution (latent-first / ddim-latent).
        # include_sigma adds the sampled sigma channel (5ch); the decoder-only
        # arch takes the raw latent and upsamples internally.
        if seg_unet_input_mode in ("latent-first", "ddim-latent"):
            _n_lat = 5 if getattr(model, "segmentation_unet_include_sigma", False) else 4
            if getattr(model, "segmentation_unet_arch", "unet") == "latent_decoder":
                seg_in = z_0[:, :_n_lat]  # [B, 4/5, h/8, w/8]
            else:
                seg_in = F.interpolate(
                    z_0[:, :_n_lat], size=(h, w), mode="bilinear", align_corners=False
                )  # [B, 4/5, H, W]
        else:
            seg_in = x_dec  # [B, 3, H, W]

        if getattr(model, "segmentation_unet_include_z_occ", False):
            if seg_unet_input_mode != "ddim-latent":
                raise RuntimeError(
                    "segmentation_unet_include_z_occ requires ddim-latent inference"
                )
            z_occ_in = e_occ.expand(z_0.shape[0], -1, -1, -1).to(
                device=seg_in.device, dtype=seg_in.dtype
            )
            if z_occ_in.shape[-2:] != seg_in.shape[-2:]:
                z_occ_in = F.interpolate(
                    z_occ_in,
                    size=seg_in.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            # Must match p_losses: sampled RGB+sigma, z_occ, Mv, b+/geometry.
            seg_in = torch.cat([seg_in, z_occ_in], dim=1)

        if use_segmentation_unet_mask:
            if getattr(model, "segmentation_unet", None) is None:
                raise RuntimeError("use_segmentation_unet_mask=True but model has no segmentation_unet")
            geom_cond = None
            if getattr(model, "segmentation_unet_geom_enabled", False):
                _geom_src = getattr(model, "segmentation_unet_geom_source", "da3")
                if da3_feat is None and _geom_src == "da3":
                    raise RuntimeError("segmentation_unet_geom_enabled requires DA3 features")
                vm = visible_mask
                if isinstance(vm, np.ndarray):
                    vm = torch.from_numpy((vm > 0).astype(np.float32)).to(x_dec.device)
                elif isinstance(vm, torch.Tensor):
                    vm = vm.to(x_dec.device)
                geom_cond = model._prepare_segmentation_geometry(
                    geometry=(da3_feat.expand(z_0.shape[0], -1, -1, -1)
                              if da3_feat is not None else None),
                    visible_mask=vm,
                    device=x_dec.device,
                    # predicted_bplus predicts per-sample, so the single input
                    # view must be expanded to the sampled batch first.
                    image=x_occ_t.expand(z_0.shape[0], -1, -1, -1),
                ).to(dtype=x_dec.dtype)
            pred_bplus_input = None
            if getattr(model, "segmentation_unet_pred_bplus_input", False):
                _bplus_vm = visible_mask
                if isinstance(_bplus_vm, np.ndarray):
                    _bplus_vm = torch.from_numpy(
                        (_bplus_vm > 0).astype(np.float32)
                    ).to(x_dec.device)
                elif isinstance(_bplus_vm, torch.Tensor):
                    _bplus_vm = _bplus_vm.to(x_dec.device)
                # Dispatches on segmentation_unet_stem_geom_source: the frozen
                # exp2 b+ map, or DA3's scalar depth map for the prior-work
                # (Diffusion-VAS) arm. Same slot, same channel count.
                pred_bplus_input = model._stem_geometry_input(
                    image=x_occ_t.expand(z_0.shape[0], -1, -1, -1),
                    visible_mask=_bplus_vm,
                    device=x_dec.device,
                    dtype=x_dec.dtype,
                )
            # Geometry as extra stem channels (predicted_bplus): must mirror
            # training, where it is appended after any causal Mv channel.
            def _with_geom(_t):
                if geom_cond is None or not getattr(
                    model, "segmentation_unet_geom_input_concat", False
                ):
                    return _t
                return torch.cat(
                    [_t, model._geometry_as_input_channels(geom_cond, _t)], dim=1
                )
            def _with_pred_bplus(_t):
                if pred_bplus_input is None:
                    return _t
                return torch.cat(
                    [
                        _t,
                        model._geometry_as_input_channels(pred_bplus_input, _t),
                    ],
                    dim=1,
                )
            if getattr(model, "segmentation_unet_causal_enabled", False):
                _vis = visible_mask
                _vis_bin = torch.from_numpy((_vis > 0).astype(np.float32)).to(x_dec.device) if isinstance(_vis, np.ndarray) else (_vis > 0).float().to(x_dec.device)
                if _vis_bin.dim() == 2:
                    _vis_bin = _vis_bin[None, None]
                elif _vis_bin.dim() == 3:
                    _vis_bin = _vis_bin.unsqueeze(1)
                if _vis_bin.shape[-2:] != seg_in.shape[-2:]:
                    _vis_bin = F.interpolate(_vis_bin, size=seg_in.shape[-2:], mode="nearest")
                _vis_bin_B = _vis_bin.expand(seg_in.shape[0], -1, -1, -1).to(dtype=seg_in.dtype)
                _x_full = torch.cat([seg_in, _vis_bin_B], dim=1)  # [B,X+1]: full path cat([X, Mv])
                _x_causal = torch.cat([torch.zeros_like(seg_in), _vis_bin_B], dim=1)  # [B,X+1]: do(X=0)
                _seg_res = model.segmentation_unet(
                    _with_geom(_with_pred_bplus(_x_full)),
                    x_causal=_with_geom(_with_pred_bplus(_x_causal)),
                    geometry=geom_cond,
                )
                if isinstance(_seg_res, tuple):
                    _lf, _lc = _seg_res
                    _eps = 1e-8
                    _temp = getattr(model, "segmentation_unet_causal_alpha_temperature", 0.5)
                    _pf = torch.sigmoid(_lf)
                    _pc = torch.sigmoid(_lc)
                    _ef = -(_pf * (_pf + _eps).log() + (1 - _pf) * (1 - _pf + _eps).log()).mean()
                    _ec = -(_pc * (_pc + _eps).log() + (1 - _pc) * (1 - _pc + _eps).log()).mean()
                    _alpha = torch.sigmoid((_ef - _ec) / _temp).item()
                    seg_logits = _alpha * _lc + (1.0 - _alpha) * _lf
                else:
                    seg_logits = _seg_res
            elif getattr(model, "segmentation_unet_include_mv", False):
                _mv_src = visible_mask
                if isinstance(_mv_src, np.ndarray):
                    _mv_src = torch.from_numpy((_mv_src > 0).astype(np.float32))
                _mv = model._visible_mask_to_binary(
                    visible_mask=_mv_src,
                    target_hw=seg_in.shape[-2:],
                    device=seg_in.device,
                ).expand(seg_in.shape[0], -1, -1, -1).to(dtype=seg_in.dtype)
                seg_logits = model.segmentation_unet(
                    _with_geom(_with_pred_bplus(torch.cat([seg_in, _mv], dim=1))),
                    geometry=geom_cond,
                )
            else:
                seg_logits = model.segmentation_unet(
                    _with_geom(_with_pred_bplus(seg_in)), geometry=geom_cond
                )
            if seg_logits.shape[-2:] != (h, w):
                seg_logits = F.interpolate(
                    seg_logits, size=(h, w), mode="bilinear", align_corners=False
                )
            mask_probs = torch.sigmoid(seg_logits).squeeze(1)
            if getattr(model, "segmentation_unet_target_mode", "amodal") == "invisible":
                # The opt-in residual head predicts Ma\Mv only. Convert it to
                # the public amodal probability contract here so every existing
                # evaluator, threshold sweep and vote aggregation remains
                # unchanged: visible pixels are an exact lower bound.
                _mv_src = visible_mask
                if isinstance(_mv_src, np.ndarray):
                    _mv_src = torch.from_numpy((_mv_src > 0).astype(np.float32))
                _mv_out = model._visible_mask_to_binary(
                    visible_mask=_mv_src,
                    target_hw=(h, w),
                    device=mask_probs.device,
                )
                if _mv_out is None:
                    raise RuntimeError(
                        "invisible SegUNet inference requires a parseable visible mask"
                    )
                _mv_out = _mv_out.expand(
                    mask_probs.shape[0], -1, -1, -1
                ).to(dtype=mask_probs.dtype).squeeze(1)
                mask_probs = _mv_out + (1.0 - _mv_out) * mask_probs
        elif getattr(model, "sigma_hr_head", None) is not None:
            # SigmaHRHead: refine the upsampled sigma logits at pixel
            # resolution, guided by the occluded input and the visible mask.
            # Input scale must match training: logits divided by the training
            # temperature (the raw sigma_probs_t readout above is NOT scaled;
            # it stays as the side report of the un-refined channel).
            temp = max(float(getattr(model, "sigma_mask_temperature", 0.25)), 1e-6)
            sig_logits = F.interpolate(
                z_0[:, 4:5], size=(h, w), mode="bilinear", align_corners=False
            ) / temp
            vm_t = visible_mask
            if isinstance(vm_t, np.ndarray):
                vm_t = torch.from_numpy((vm_t > 0).astype(np.float32))
            else:
                vm_t = (vm_t > 0).float()
            vm_t = vm_t.to(z_0.device)
            if vm_t.dim() == 2:
                vm_t = vm_t[None, None]
            elif vm_t.dim() == 3:
                vm_t = vm_t.unsqueeze(1)
            if vm_t.shape[-2:] != (h, w):
                vm_t = F.interpolate(vm_t, size=(h, w), mode="nearest")
            vm_B = vm_t.expand(z_0.shape[0], -1, -1, -1).to(dtype=sig_logits.dtype)
            x_occ_B = x_occ_t
            if x_occ_B.shape[-2:] != (h, w):
                x_occ_B = F.interpolate(
                    x_occ_B, size=(h, w), mode="bilinear", align_corners=False
                )
            x_occ_B = x_occ_B.expand(z_0.shape[0], -1, -1, -1).to(dtype=sig_logits.dtype)
            hr_logits = model.sigma_hr_head(sig_logits, x_occ_B, vm_B)
            mask_probs = torch.sigmoid(hr_logits).squeeze(1)
        else:
            # Amodal mask from the disentangled sigma latent.
            mask_probs = sigma_probs_t
        sigma_bin = mask_probs > float(mask_threshold)      # [B, H, W] bool

    rgb_outputs  = []
    mask_outputs = []
    mask_prob_outputs = []
    sigma_prob_outputs = []
    for i in range(z_0.shape[0]):
        rgb_np  = (255.0 * rearrange(x_rgb[i].cpu().numpy(), "c h w -> h w c")).astype(np.uint8)
        mask_np = sigma_bin[i].cpu().numpy()
        prob_np = mask_probs[i].cpu().numpy()
        rgb_outputs.append(rgb_np)
        mask_outputs.append(mask_np)
        mask_prob_outputs.append(prob_np)
        sigma_prob_outputs.append(
            sigma_probs_t[i].cpu().numpy() if sigma_probs_t is not None else None
        )

    gc.collect()
    if device != "cpu":
        torch.cuda.empty_cache()

    if return_sigma_probs:
        if return_mask_probs:
            return rgb_outputs, mask_outputs, mask_prob_outputs, sigma_prob_outputs
        return rgb_outputs, mask_outputs, sigma_prob_outputs
    if return_mask_probs:
        return rgb_outputs, mask_outputs, mask_prob_outputs
    return rgb_outputs, mask_outputs


# ---------------------------------------------------------------------------
# Original pix2gestalt inference  (4-channel latent, standard DDIM)
# ---------------------------------------------------------------------------

@torch.no_grad()
def infer_with_model_pix2gestalt(
    model,
    input_image: np.ndarray,   # [H, W, 3] uint8
    visible_mask: np.ndarray,  # [H, W]    uint8
    device,
    scale: float = 3.0,
    n_samples: int = 4,
    ddim_steps: int = 200,
    ddim_eta: float = 1.0,
    h: int = 256,
    w: int = 256,
    use_ema: bool = True,
    mask_threshold: float = 250 / 255,  # matches original pix2gestalt (threshold=250 in [0,255])
):
    """
    Inference for the original pix2gestalt model (LatentDiffusion, 4-channel).

    The model generates the full amodal RGB completion of the occluded object.
    It was trained with the object on a white background, so the amodal mask
    is extracted by thresholding: non-white pixels (grayscale < mask_threshold,
    default 250/255 matching the original pix2gestalt codebase) are object
    pixels.  The visible mask is always included as a lower bound.

    c_concat layout (matches config in_channels=12):
        [e_occ(4), e_vis(4)]  →  8 channels
    z_t shape: [B, 4, h//8, w//8]
    """
    ema_ctx = model.ema_scope if use_ema else contextlib.nullcontext

    x_occ_t  = process_input(input_image, device)               # [1, 3, H, W]
    rgb_mask  = np.stack([visible_mask] * 3, axis=-1)
    p_modal_t = process_input(rgb_mask, device)                 # [1, 3, H, W]

    with torch.no_grad():
        with ema_ctx():
            clip_emb = model.get_learned_conditioning(x_occ_t)  # [1, 1, 768]
            clip_emb = model.cc_projection(clip_emb)
            e_occ = model.encode_first_stage(x_occ_t).mode().detach()    # [1, 4, h, w]
            e_vis = model.encode_first_stage(p_modal_t).mode().detach()  # [1, 4, h, w]
            c_concat_8 = torch.cat([e_occ, e_vis], dim=1)                # [1, 8, h, w]

    B = n_samples
    h_l, w_l = h // 8, w // 8
    c_concat_B = c_concat_8.expand(B, -1, -1, -1)
    c_cross_B  = [clip_emb.expand(B, -1, -1)]
    cond = {"c_concat": [c_concat_B], "c_crossattn": c_cross_B}

    if scale != 1.0:
        uc = {
            "c_concat":   [torch.zeros(B, 8, h_l, w_l, device=device)],
            "c_crossattn": [torch.zeros_like(clip_emb).expand(B, -1, -1)],
        }
    else:
        uc = None

    sampler = DDIMSampler(model)
    sampler.make_schedule(ddim_num_steps=ddim_steps, ddim_eta=ddim_eta, verbose=False)

    with ema_ctx():
        with torch.no_grad():
            samples, _ = sampler.sample(
                S=ddim_steps,
                conditioning=cond,
                batch_size=B,
                shape=[4, h_l, w_l],
                verbose=False,
                unconditional_guidance_scale=scale,
                unconditional_conditioning=uc,
                eta=ddim_eta,
            )

    with torch.no_grad():
        x_rgb = model.decode_first_stage(samples)            # [B, 3, H, W] in [-1,1]
        x_rgb = torch.clamp((x_rgb + 1.0) / 2.0, 0.0, 1.0) # [0, 1]

    vis_bool = visible_mask.astype(bool)
    rgb_outputs  = []
    mask_outputs = []
    for i in range(B):
        rgb_np = (255.0 * rearrange(x_rgb[i].cpu().numpy(), "c h w -> h w c")).astype(np.uint8)
        # Mask: non-white pixels, matching eval_cocoa_raw_miou.py completion mode.
        gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)
        _, pred_mask = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)
        mask = (pred_mask > 0) | vis_bool
        rgb_outputs.append(rgb_np)
        mask_outputs.append(mask)

    gc.collect()
    if str(device) != "cpu":
        torch.cuda.empty_cache()

    return rgb_outputs, mask_outputs


def run_disentangled(
    config_path: str,
    ckpt_path: str,
    input_image: np.ndarray,
    visible_mask: np.ndarray,
    device,
    **kwargs,
):
    """Load model then call infer_with_model. Convenience wrapper for single-image CLI use."""
    config = OmegaConf.load(config_path)
    model  = load_model_from_config(config, ckpt_path, device)
    return infer_with_model(model, input_image, visible_mask, device, **kwargs)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config",     required=True)
    p.add_argument("--ckpt",       required=True)
    p.add_argument("--input",      required=True, help="occluded RGB image")
    p.add_argument("--mask",       required=True, help="visible-region mask (grayscale)")
    p.add_argument("--outdir",     default="outputs")
    p.add_argument("--n_samples",  type=int,   default=1)
    p.add_argument("--ddim_steps", type=int,   default=200)
    p.add_argument("--scale",      type=float, default=3.0)
    p.add_argument("--ddim_eta",   type=float, default=1.0)
    p.add_argument("--da3_guidance", action="store_true")
    p.add_argument("--tau",        type=float, default=0.05)
    p.add_argument("--device",     default="cuda")
    return p.parse_args()


if __name__ == "__main__":
    args   = parse_args()
    device = torch.device(args.device)
    os.makedirs(args.outdir, exist_ok=True)

    input_image  = load_image_256(args.input)
    visible_mask = load_mask_256(args.mask)

    rgb_outs, mask_outs = run_disentangled(
        config_path  = args.config,
        ckpt_path    = args.ckpt,
        input_image  = input_image,
        visible_mask = visible_mask,
        device       = device,
        scale        = args.scale,
        n_samples    = args.n_samples,
        ddim_steps   = args.ddim_steps,
        ddim_eta     = args.ddim_eta,
        da3_guidance = args.da3_guidance,
        tau          = args.tau,
    )

    for i, (rgb, mask) in enumerate(zip(rgb_outs, mask_outs)):
        Image.fromarray(rgb).save(os.path.join(args.outdir, f"rgb_{i:03d}.png"))
        Image.fromarray((mask * 255).astype(np.uint8)).save(
            os.path.join(args.outdir, f"mask_{i:03d}.png")
        )
        print(f"Saved sample {i} to {args.outdir}/")
