"""
wild mixture of
https://github.com/lucidrains/denoising-diffusion-pytorch/blob/7706bdfc6f527f58d33f84b7b522e61e6e3164b3/denoising_diffusion_pytorch/denoising_diffusion_pytorch.py
https://github.com/openai/improved-diffusion/blob/e94489283bb876ac1477d5dd7709bbbd2d9902ce/improved_diffusion/gaussian_diffusion.py
https://github.com/CompVis/taming-transformers
-- merci
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pytorch_lightning as pl
from torch.optim.lr_scheduler import LambdaLR
from einops import rearrange, repeat
from contextlib import contextmanager, nullcontext
from functools import partial
import itertools
from tqdm import tqdm
from torchvision.utils import make_grid
try:
    from pytorch_lightning.utilities.rank_zero import rank_zero_only
except Exception:
    from pytorch_lightning.utilities.distributed import rank_zero_only
from omegaconf import ListConfig

from ldm.util import log_txt_as_img, exists, default, ismap, isimage, mean_flat, count_params, instantiate_from_config
from ldm.modules.ema import LitEma
from ldm.modules.distributions.distributions import normal_kl, DiagonalGaussianDistribution
from ldm.models.autoencoder import VQModelInterface, IdentityFirstStage, AutoencoderKL
from ldm.modules.diffusionmodules.util import make_beta_schedule, extract_into_tensor, noise_like
from ldm.models.diffusion.ddim import DDIMSampler
from ldm.modules.attention import CrossAttention


__conditioning_keys__ = {'concat': 'c_concat',
                         'crossattn': 'c_crossattn',
                         'adm': 'y'}


def disabled_train(self, mode=True):
    """Overwrite model.train with this function to make sure train/eval mode
    does not change anymore."""
    return self


def uniform_on_device(r1, r2, shape, device):
    return (r1 - r2) * torch.rand(*shape, device=device) + r2


class SegUNetResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = 8 if out_channels % 8 == 0 else 4 if out_channels % 4 == 0 else 1
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.act = nn.SiLU()
        self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None

    def forward(self, x):
        residual = x if self.skip is None else self.skip(x)
        x = self.act(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return self.act(x + residual)


class SegUNetDownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = 8 if out_channels % 8 == 0 else 4 if out_channels % 4 == 0 else 1
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.act = nn.SiLU()
        self.block = SegUNetResBlock(out_channels, out_channels)

    def forward(self, x):
        return self.block(self.act(self.norm(self.conv(x))))


class SegUNetUpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.block = SegUNetResBlock(out_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat((x, skip), dim=1))


class SegUNetGeomFuse(nn.Module):
    def __init__(self, feat_channels: int, geom_channels: int):
        super().__init__()
        groups = 8 if feat_channels % 8 == 0 else 4 if feat_channels % 4 == 0 else 1
        self.proj = nn.Sequential(
            nn.Conv2d(geom_channels, feat_channels, kernel_size=1),
            nn.GroupNorm(groups, feat_channels),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(feat_channels * 2, feat_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, feat_channels),
            nn.SiLU(),
            nn.Conv2d(feat_channels, feat_channels, kernel_size=1),
        )
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self, feat, geom):
        if geom is None:
            return feat
        g = geom.float()
        if g.shape[-2:] != feat.shape[-2:]:
            g = F.interpolate(g, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        g = self.proj(g.to(feat.dtype))
        return feat + self.fuse(torch.cat((feat, g), dim=1))


class RGBSegmentationUNet(nn.Module):
    def __init__(
            self,
            in_channels: int = 3,
            base_channels: int = 64,
            out_channels: int = 1,
            geom_in_channels: int = None,
            geom_mid_enabled: bool = True,
            geom_up3_enabled: bool = True,
            geom_up2_enabled: bool = False,
            bplus_aux_enabled: bool = False,
            bplus_aux_channels: int = 32,
        ):
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.stem = SegUNetResBlock(in_channels, c1)
        self.down1 = SegUNetDownBlock(c1, c2)
        self.down2 = SegUNetDownBlock(c2, c3)
        self.down3 = SegUNetDownBlock(c3, c4)
        self.mid = SegUNetResBlock(c4, c4)
        self.geom_mid = SegUNetGeomFuse(c4, geom_in_channels) if geom_in_channels and geom_mid_enabled else None
        self.up3 = SegUNetUpBlock(c4, c3, c3)
        self.geom_up3 = SegUNetGeomFuse(c3, geom_in_channels) if geom_in_channels and geom_up3_enabled else None
        self.up2 = SegUNetUpBlock(c3, c2, c2)
        self.geom_up2 = SegUNetGeomFuse(c2, geom_in_channels) if geom_in_channels and geom_up2_enabled else None
        self.up1 = SegUNetUpBlock(c2, c1, c1)
        self.out = nn.Sequential(SegUNetResBlock(c1, c1), nn.Conv2d(c1, out_channels, kernel_size=1))
        self.bplus_head = None
        if bplus_aux_enabled:
            aux_channels = int(bplus_aux_channels)
            self.bplus_head = nn.Sequential(
                nn.Conv2d(c1, aux_channels, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv2d(aux_channels, aux_channels, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv2d(aux_channels, 1, kernel_size=1),
            )

    def forward(self, x, x_causal=None, geometry=None, return_bplus: bool = False):
        # Batch-doubling: x=[B,4,H,W] full path cat([X,Mv]), x_causal=[B,4,H,W] causal path cat([zeros,Mv]).
        # Both pass through the shared stem — the do(X=0) intervention is applied by the caller.
        run_causal = x_causal is not None
        if run_causal:
            if x_causal.shape[-2:] != x.shape[-2:]:
                x_causal = F.interpolate(x_causal, size=x.shape[-2:], mode="nearest")
            combined = torch.cat([x, x_causal], dim=0)  # [2B, 4, H, W]
            geom = geometry.repeat(2, 1, 1, 1) if geometry is not None else None
        else:
            combined = x
            geom = geometry
        e1 = self.stem(combined)
        e2 = self.down1(e1)
        e3 = self.down2(e2)
        e4 = self.down3(e3)
        mid = self.mid(e4)
        if self.geom_mid is not None:
            mid = self.geom_mid(mid, geom)
        d3 = self.up3(mid, e3)
        if self.geom_up3 is not None:
            d3 = self.geom_up3(d3, geom)
        d2 = self.up2(d3, e2)
        if self.geom_up2 is not None:
            d2 = self.geom_up2(d2, geom)
        # E1 attaches to the last upsampling block's full-resolution feature.
        # The main mask and b+ heads have independent final layers.
        d1 = self.up1(d2, e1)
        out = self.out(d1)
        bplus = None
        if return_bplus:
            if self.bplus_head is None:
                raise RuntimeError("return_bplus=True requires bplus_aux_enabled=True")
            bplus = self.bplus_head(d1)
        if run_causal:
            B = x.shape[0]
            if return_bplus:
                return out[:B], out[B:], bplus[:B], bplus[B:]
            return out[:B], out[B:]  # (logits_full, logits_causal)
        if return_bplus:
            return out, bplus
        return out


class DDPM(pl.LightningModule):
    # classic DDPM with Gaussian diffusion, in image space
    def __init__(self,
                 unet_config,
                 timesteps=1000,
                 beta_schedule="linear",
                 loss_type="l2",
                 ckpt_path=None,
                 ignore_keys=[],
                 load_only_unet=False,
                 monitor="val/loss",
                 use_ema=True,
                 first_stage_key="image",
                 image_size=256,
                 channels=3,
                 log_every_t=100,
                 clip_denoised=True,
                 linear_start=1e-4,
                 linear_end=2e-2,
                 cosine_s=8e-3,
                 given_betas=None,
                 original_elbo_weight=0.,
                 v_posterior=0.,  # weight for choosing posterior variance as sigma = (1-v) * beta_tilde + v * beta
                 l_simple_weight=1.,
                 conditioning_key=None,
                 parameterization="eps",  # all assuming fixed variance schedules
                 scheduler_config=None,
                 use_positional_encodings=False,
                 learn_logvar=False,
                 logvar_init=0.,
                 make_it_fit=False,
                 ucg_training=None,
                 ):
        super().__init__()
        assert parameterization in ["eps", "x0"], 'currently only supporting "eps" and "x0"'
        self.parameterization = parameterization
        print(f"{self.__class__.__name__}: Running in {self.parameterization}-prediction mode")
        self.cond_stage_model = None
        self.clip_denoised = clip_denoised
        self.log_every_t = log_every_t
        self.first_stage_key = first_stage_key
        self.image_size = image_size
        self.channels = channels
        self.use_positional_encodings = use_positional_encodings
        self.model = DiffusionWrapper(unet_config, conditioning_key)
        count_params(self.model, verbose=True)
        self.use_ema = use_ema
        if self.use_ema:
            self.model_ema = LitEma(self.model)
            print(f"Keeping EMAs of {len(list(self.model_ema.buffers()))}.")

        self.use_scheduler = scheduler_config is not None
        if self.use_scheduler:
            self.scheduler_config = scheduler_config

        self.v_posterior = v_posterior
        self.original_elbo_weight = original_elbo_weight
        self.l_simple_weight = l_simple_weight

        if monitor is not None:
            self.monitor = monitor
        self.make_it_fit = make_it_fit
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys, only_model=load_only_unet)

        self.register_schedule(given_betas=given_betas, beta_schedule=beta_schedule, timesteps=timesteps,
                               linear_start=linear_start, linear_end=linear_end, cosine_s=cosine_s)

        self.loss_type = loss_type

        self.learn_logvar = learn_logvar
        self.logvar = torch.full(fill_value=logvar_init, size=(self.num_timesteps,))
        if self.learn_logvar:
            self.logvar = nn.Parameter(self.logvar, requires_grad=True)

        self.ucg_training = ucg_training or dict()
        if self.ucg_training:
            self.ucg_prng = np.random.RandomState()

    def register_schedule(self, given_betas=None, beta_schedule="linear", timesteps=1000,
                          linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3):
        if exists(given_betas):
            betas = given_betas
        else:
            betas = make_beta_schedule(beta_schedule, timesteps, linear_start=linear_start, linear_end=linear_end,
                                       cosine_s=cosine_s)
        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.linear_start = linear_start
        self.linear_end = linear_end
        assert alphas_cumprod.shape[0] == self.num_timesteps, 'alphas have to be defined for each timestep'

        to_torch = partial(torch.tensor, dtype=torch.float32)

        self.register_buffer('betas', to_torch(betas))
        self.register_buffer('alphas_cumprod', to_torch(alphas_cumprod))
        self.register_buffer('alphas_cumprod_prev', to_torch(alphas_cumprod_prev))

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer('sqrt_alphas_cumprod', to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', to_torch(np.sqrt(1. - alphas_cumprod)))
        self.register_buffer('log_one_minus_alphas_cumprod', to_torch(np.log(1. - alphas_cumprod)))
        self.register_buffer('sqrt_recip_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod)))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod - 1)))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = (1 - self.v_posterior) * betas * (1. - alphas_cumprod_prev) / (
                    1. - alphas_cumprod) + self.v_posterior * betas
        # above: equal to 1. / (1. / (1. - alpha_cumprod_tm1) + alpha_t / beta_t)
        self.register_buffer('posterior_variance', to_torch(posterior_variance))
        # below: log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.register_buffer('posterior_log_variance_clipped', to_torch(np.log(np.maximum(posterior_variance, 1e-20))))
        self.register_buffer('posterior_mean_coef1', to_torch(
            betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)))
        self.register_buffer('posterior_mean_coef2', to_torch(
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))

        if self.parameterization == "eps":
            lvlb_weights = self.betas ** 2 / (
                        2 * self.posterior_variance * to_torch(alphas) * (1 - self.alphas_cumprod))
        elif self.parameterization == "x0":
            lvlb_weights = 0.5 * np.sqrt(torch.Tensor(alphas_cumprod)) / (2. * 1 - torch.Tensor(alphas_cumprod))
        else:
            raise NotImplementedError("mu not supported")
        # TODO how to choose this term
        lvlb_weights[0] = lvlb_weights[1]
        self.register_buffer('lvlb_weights', lvlb_weights, persistent=False)
        assert not torch.isnan(self.lvlb_weights).all()

    @contextmanager
    def ema_scope(self, context=None):
        if self.use_ema:
            self.model_ema.store(self.model.parameters())
            self.model_ema.copy_to(self.model)
            if context is not None:
                print(f"{context}: Switched to EMA weights")
        try:
            yield None
        finally:
            if self.use_ema:
                self.model_ema.restore(self.model.parameters())
                if context is not None:
                    print(f"{context}: Restored training weights")

    @torch.no_grad()
    def init_from_ckpt(self, path, ignore_keys=list(), only_model=False):
        sd = torch.load(path, map_location="cpu", weights_only=False)
        if "state_dict" in list(sd.keys()):
            sd = sd["state_dict"]
        keys = list(sd.keys())

        if self.make_it_fit:
            n_params = len([name for name, _ in
                            itertools.chain(self.named_parameters(),
                                            self.named_buffers())])
            for name, param in tqdm(
                    itertools.chain(self.named_parameters(),
                                    self.named_buffers()),
                    desc="Fitting old weights to new weights",
                    total=n_params
            ):
                if not name in sd:
                    continue
                old_shape = sd[name].shape
                new_shape = param.shape
                assert len(old_shape)==len(new_shape)
                if len(new_shape) > 2:
                    # we only modify first two axes
                    assert new_shape[2:] == old_shape[2:]
                # assumes first axis corresponds to output dim
                if not new_shape == old_shape:
                    new_param = param.clone()
                    old_param = sd[name]
                    if len(new_shape) == 1:
                        for i in range(new_param.shape[0]):
                            new_param[i] = old_param[i % old_shape[0]]
                    elif len(new_shape) >= 2:
                        for i in range(new_param.shape[0]):
                            for j in range(new_param.shape[1]):
                                new_param[i, j] = old_param[i % old_shape[0], j % old_shape[1]]

                        n_used_old = torch.ones(old_shape[1])
                        for j in range(new_param.shape[1]):
                            n_used_old[j % old_shape[1]] += 1
                        n_used_new = torch.zeros(new_shape[1])
                        for j in range(new_param.shape[1]):
                            n_used_new[j] = n_used_old[j % old_shape[1]]

                        n_used_new = n_used_new[None, :]
                        while len(n_used_new.shape) < len(new_shape):
                            n_used_new = n_used_new.unsqueeze(-1)
                        new_param /= n_used_new

                    sd[name] = new_param

        missing, unexpected = self.load_state_dict(sd, strict=False) if not only_model else self.model.load_state_dict(
            sd, strict=False)
        print(f"Restored from {path} with {len(missing)} missing and {len(unexpected)} unexpected keys")
        if len(missing) > 0:
            print(f"Missing Keys: {missing}")
        if len(unexpected) > 0:
            print(f"Unexpected Keys: {unexpected}")

    def q_mean_variance(self, x_start, t):
        """
        Get the distribution q(x_t | x_0).
        :param x_start: the [N x C x ...] tensor of noiseless inputs.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :return: A tuple (mean, variance, log_variance), all of x_start's shape.
        """
        mean = (extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start)
        variance = extract_into_tensor(1.0 - self.alphas_cumprod, t, x_start.shape)
        log_variance = extract_into_tensor(self.log_one_minus_alphas_cumprod, t, x_start.shape)
        return mean, variance, log_variance

    def predict_start_from_noise(self, x_t, t, noise):
        return (
                extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
                extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
                extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start +
                extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract_into_tensor(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract_into_tensor(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, x, t, clip_denoised: bool):
        model_out = self.model(x, t)
        if self.parameterization == "eps":
            x_recon = self.predict_start_from_noise(x, t=t, noise=model_out)
        elif self.parameterization == "x0":
            x_recon = model_out
        if clip_denoised:
            x_recon.clamp_(-1., 1.)

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_variance, posterior_log_variance

    @torch.no_grad()
    def p_sample(self, x, t, clip_denoised=True, repeat_noise=False):
        b, *_, device = *x.shape, x.device
        model_mean, _, model_log_variance = self.p_mean_variance(x=x, t=t, clip_denoised=clip_denoised)
        noise = noise_like(x.shape, device, repeat_noise)
        # no noise when t == 0
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1)))
        return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise

    @torch.no_grad()
    def p_sample_loop(self, shape, return_intermediates=False):
        device = self.betas.device
        b = shape[0]
        img = torch.randn(shape, device=device)
        intermediates = [img]
        for i in tqdm(reversed(range(0, self.num_timesteps)), desc='Sampling t', total=self.num_timesteps):
            img = self.p_sample(img, torch.full((b,), i, device=device, dtype=torch.long),
                                clip_denoised=self.clip_denoised)
            if i % self.log_every_t == 0 or i == self.num_timesteps - 1:
                intermediates.append(img)
        if return_intermediates:
            return img, intermediates
        return img

    @torch.no_grad()
    def sample(self, batch_size=16, return_intermediates=False):
        image_size = self.image_size
        channels = self.channels
        return self.p_sample_loop((batch_size, channels, image_size, image_size),
                                  return_intermediates=return_intermediates)

    def q_sample(self, x_start, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        return (extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
                extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise)

    def get_loss(self, pred, target, mean=True):
        if self.loss_type == 'l1':
            loss = (target - pred).abs()
            if mean:
                loss = loss.mean()
        elif self.loss_type == 'l2':
            if mean:
                loss = torch.nn.functional.mse_loss(target, pred)
            else:
                loss = torch.nn.functional.mse_loss(target, pred, reduction='none')
        else:
            raise NotImplementedError("unknown loss type '{loss_type}'")

        return loss

    def p_losses(self, x_start, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        model_out = self.model(x_noisy, t)

        loss_dict = {}
        if self.parameterization == "eps":
            target = noise
        elif self.parameterization == "x0":
            target = x_start
        else:
            raise NotImplementedError(f"Paramterization {self.parameterization} not yet supported")

        loss = self.get_loss(model_out, target, mean=False).mean(dim=[1, 2, 3])

        log_prefix = 'train' if self.training else 'val'

        loss_dict.update({f'{log_prefix}/loss_simple': loss.mean()})
        loss_simple = loss.mean() * self.l_simple_weight

        loss_vlb = (self.lvlb_weights[t] * loss).mean()
        loss_dict.update({f'{log_prefix}/loss_vlb': loss_vlb})

        loss = loss_simple + self.original_elbo_weight * loss_vlb

        loss_dict.update({f'{log_prefix}/loss': loss})

        return loss, loss_dict

    def forward(self, x, *args, **kwargs):
        # b, c, h, w, device, img_size, = *x.shape, x.device, self.image_size
        # assert h == img_size and w == img_size, f'height and width of image must be {img_size}'
        t = torch.randint(0, self.num_timesteps, (x.shape[0],), device=self.device).long()
        return self.p_losses(x, t, *args, **kwargs)

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = rearrange(x, 'b h w c -> b c h w')
        x = x.to(memory_format=torch.contiguous_format).float()
        return x

    def shared_step(self, batch):
        x = self.get_input(batch, self.first_stage_key)
        loss, loss_dict = self(x)
        return loss, loss_dict

    def training_step(self, batch, batch_idx):
        for k in self.ucg_training:
            p = self.ucg_training[k]["p"]
            val = self.ucg_training[k]["val"]
            if val is None:
                val = ""
            for i in range(len(batch[k])):
                if self.ucg_prng.choice(2, p=[1-p, p]):
                    batch[k][i] = val

        loss, loss_dict = self.shared_step(batch)

        self.log_dict(loss_dict, prog_bar=True,
                      logger=True, on_step=True, on_epoch=True)

        self.log("global_step", self.global_step,
                 prog_bar=True, logger=True, on_step=True, on_epoch=False)

        if self.use_scheduler:
            lr = self.optimizers().param_groups[0]['lr']
            self.log('lr_abs', lr, prog_bar=True, logger=True, on_step=True, on_epoch=False)

        return loss

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        _, loss_dict_no_ema = self.shared_step(batch)
        with self.ema_scope():
            _, loss_dict_ema = self.shared_step(batch)
            loss_dict_ema = {key + '_ema': loss_dict_ema[key] for key in loss_dict_ema}
        self.log_dict(loss_dict_no_ema, prog_bar=False, logger=True, on_step=False, on_epoch=True)
        self.log_dict(loss_dict_ema, prog_bar=False, logger=True, on_step=False, on_epoch=True)

    def on_train_batch_end(self, *args, **kwargs):
        if self.use_ema:
            self.model_ema(self.model)

    def _get_rows_from_list(self, samples):
        n_imgs_per_row = len(samples)
        denoise_grid = rearrange(samples, 'n b c h w -> b n c h w')
        denoise_grid = rearrange(denoise_grid, 'b n c h w -> (b n) c h w')
        denoise_grid = make_grid(denoise_grid, nrow=n_imgs_per_row)
        return denoise_grid

    @torch.no_grad()
    def log_images(self, batch, N=8, n_row=2, sample=True, return_keys=None, **kwargs):
        log = dict()
        x = self.get_input(batch, self.first_stage_key)
        N = min(x.shape[0], N)
        n_row = min(x.shape[0], n_row)
        x = x.to(self.device)[:N]
        log["inputs"] = x

        # get diffusion row
        diffusion_row = list()
        x_start = x[:n_row]

        for t in range(self.num_timesteps):
            if t % self.log_every_t == 0 or t == self.num_timesteps - 1:
                t = repeat(torch.tensor([t]), '1 -> b', b=n_row)
                t = t.to(self.device).long()
                noise = torch.randn_like(x_start)
                x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
                diffusion_row.append(x_noisy)

        log["diffusion_row"] = self._get_rows_from_list(diffusion_row)

        if sample:
            # get denoise row
            with self.ema_scope("Plotting"):
                samples, denoise_row = self.sample(batch_size=N, return_intermediates=True)

            log["samples"] = samples
            log["denoise_row"] = self._get_rows_from_list(denoise_row)

        if return_keys:
            if np.intersect1d(list(log.keys()), return_keys).shape[0] == 0:
                return log
            else:
                return {key: log[key] for key in return_keys}
        return log

    def configure_optimizers(self):
        lr = self.learning_rate
        params = list(self.model.parameters())
        if self.learn_logvar:
            params = params + [self.logvar]
        opt = torch.optim.AdamW(params, lr=lr)
        return opt


"""
pix2gestalt Latent Diffusion Start
"""
class LatentDiffusion(DDPM):
    """main class"""
    def __init__(self,
                 first_stage_config,
                 cond_stage_config,
                 num_timesteps_cond=None,
                 cond_stage_key="image",
                 cond_stage_trainable=False,
                 concat_mode=True,
                 cond_stage_forward=None,
                 conditioning_key=None,
                 scale_factor=1.0,
                 scale_by_std=False,
                 unet_trainable=True,
                 *args, **kwargs):
        self.num_timesteps_cond = default(num_timesteps_cond, 1)
        self.scale_by_std = scale_by_std
        assert self.num_timesteps_cond <= kwargs['timesteps']
        # for backwards compatibility after implementation of DiffusionWrapper
        if conditioning_key is None:
            conditioning_key = 'concat' if concat_mode else 'crossattn'
        if cond_stage_config == '__is_unconditional__':
            conditioning_key = None
        ckpt_path = kwargs.pop("ckpt_path", None)
        ignore_keys = kwargs.pop("ignore_keys", [])
        super().__init__(conditioning_key=conditioning_key, *args, **kwargs)
        self.concat_mode = concat_mode
        self.cond_stage_trainable = cond_stage_trainable
        self.unet_trainable = unet_trainable
        self.cond_stage_key = cond_stage_key
        try:
            self.num_downs = len(first_stage_config.params.ddconfig.ch_mult) - 1
        except:
            self.num_downs = 0
        if not scale_by_std:
            self.scale_factor = scale_factor
        else:
            self.register_buffer('scale_factor', torch.tensor(scale_factor))
        self.instantiate_first_stage(first_stage_config)
        self.instantiate_cond_stage(cond_stage_config)
        self.cond_stage_forward = cond_stage_forward

        self.cc_projection = nn.Linear(768, 768)
        nn.init.eye_(list(self.cc_projection.parameters())[0][:768, :768])
        nn.init.zeros_(list(self.cc_projection.parameters())[1])
        self.cc_projection.requires_grad_(True)

        self.clip_denoised = False
        self.bbox_tokenizer = None

        self.restarted_from_ckpt = False
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys)
            self.restarted_from_ckpt = True

    def make_cond_schedule(self, ):
        self.cond_ids = torch.full(size=(self.num_timesteps,), fill_value=self.num_timesteps - 1, dtype=torch.long)
        ids = torch.round(torch.linspace(0, self.num_timesteps - 1, self.num_timesteps_cond)).long()
        self.cond_ids[:self.num_timesteps_cond] = ids

    @rank_zero_only
    @torch.no_grad()
    def on_train_batch_start(self, batch, batch_idx, dataloader_idx=None):
        # only for very first batch
        if self.scale_by_std and self.current_epoch == 0 and self.global_step == 0 and batch_idx == 0 and not self.restarted_from_ckpt:
            assert self.scale_factor == 1., 'rather not use custom rescaling and std-rescaling simultaneously'
            # set rescale weight to 1./std of encodings
            print("### USING STD-RESCALING ###")
            x = super().get_input(batch, self.first_stage_key)
            x = x.to(self.device)
            encoder_posterior = self.encode_first_stage(x)
            z = self.get_first_stage_encoding(encoder_posterior).detach()
            del self.scale_factor
            self.register_buffer('scale_factor', 1. / z.flatten().std())
            print(f"setting self.scale_factor to {self.scale_factor}")
            print("### USING STD-RESCALING ###")

    def register_schedule(self,
                          given_betas=None, beta_schedule="linear", timesteps=1000,
                          linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3):
        super().register_schedule(given_betas, beta_schedule, timesteps, linear_start, linear_end, cosine_s)

        self.shorten_cond_schedule = self.num_timesteps_cond > 1
        if self.shorten_cond_schedule:
            self.make_cond_schedule()

    def instantiate_first_stage(self, config):
        model = instantiate_from_config(config)
        self.first_stage_model = model.eval()
        self.first_stage_model.train = disabled_train
        for param in self.first_stage_model.parameters():
            param.requires_grad = False

    def instantiate_cond_stage(self, config):
        if not self.cond_stage_trainable:
            if config == "__is_first_stage__":
                print("Using first stage also as cond stage.")
                self.cond_stage_model = self.first_stage_model
            elif config == "__is_unconditional__":
                print(f"Training {self.__class__.__name__} as an unconditional model.")
                self.cond_stage_model = None
                # self.be_unconditional = True
            else:
                model = instantiate_from_config(config)
                self.cond_stage_model = model.eval()
                self.cond_stage_model.train = disabled_train
                for param in self.cond_stage_model.parameters():
                    param.requires_grad = False
        else:
            assert config != '__is_first_stage__'
            assert config != '__is_unconditional__'
            model = instantiate_from_config(config)
            self.cond_stage_model = model

    def _get_denoise_row_from_list(self, samples, desc='', force_no_decoder_quantization=False):
        denoise_row = []
        for zd in tqdm(samples, desc=desc):
            denoise_row.append(self.decode_first_stage(zd.to(self.device),
                                                            force_not_quantize=force_no_decoder_quantization))
        n_imgs_per_row = len(denoise_row)
        denoise_row = torch.stack(denoise_row)  # n_log_step, n_row, C, H, W
        denoise_grid = rearrange(denoise_row, 'n b c h w -> b n c h w')
        denoise_grid = rearrange(denoise_grid, 'b n c h w -> (b n) c h w')
        denoise_grid = make_grid(denoise_grid, nrow=n_imgs_per_row)
        return denoise_grid

    def get_first_stage_encoding(self, encoder_posterior):
        if isinstance(encoder_posterior, DiagonalGaussianDistribution):
            z = encoder_posterior.sample()
        elif isinstance(encoder_posterior, torch.Tensor):
            z = encoder_posterior
        else:
            raise NotImplementedError(f"encoder_posterior of type '{type(encoder_posterior)}' not yet implemented")
        return self.scale_factor * z

    def get_learned_conditioning(self, c):
        if self.cond_stage_forward is None:
            if hasattr(self.cond_stage_model, 'encode') and callable(self.cond_stage_model.encode):
                c = self.cond_stage_model.encode(c)
                if isinstance(c, DiagonalGaussianDistribution):
                    c = c.mode()
            else:
                c = self.cond_stage_model(c)
        else:
            assert hasattr(self.cond_stage_model, self.cond_stage_forward)
            c = getattr(self.cond_stage_model, self.cond_stage_forward)(c)
        return c

    def meshgrid(self, h, w):
        y = torch.arange(0, h).view(h, 1, 1).repeat(1, w, 1)
        x = torch.arange(0, w).view(1, w, 1).repeat(h, 1, 1)

        arr = torch.cat([y, x], dim=-1)
        return arr

    def delta_border(self, h, w):
        """
        :param h: height
        :param w: width
        :return: normalized distance to image border,
         wtith min distance = 0 at border and max dist = 0.5 at image center
        """
        lower_right_corner = torch.tensor([h - 1, w - 1]).view(1, 1, 2)
        arr = self.meshgrid(h, w) / lower_right_corner
        dist_left_up = torch.min(arr, dim=-1, keepdims=True)[0]
        dist_right_down = torch.min(1 - arr, dim=-1, keepdims=True)[0]
        edge_dist = torch.min(torch.cat([dist_left_up, dist_right_down], dim=-1), dim=-1)[0]
        return edge_dist

    def get_weighting(self, h, w, Ly, Lx, device):
        weighting = self.delta_border(h, w)
        weighting = torch.clip(weighting, self.split_input_params["clip_min_weight"],
                               self.split_input_params["clip_max_weight"], )
        weighting = weighting.view(1, h * w, 1).repeat(1, 1, Ly * Lx).to(device)

        if self.split_input_params["tie_braker"]:
            L_weighting = self.delta_border(Ly, Lx)
            L_weighting = torch.clip(L_weighting,
                                     self.split_input_params["clip_min_tie_weight"],
                                     self.split_input_params["clip_max_tie_weight"])

            L_weighting = L_weighting.view(1, 1, Ly * Lx).to(device)
            weighting = weighting * L_weighting
        return weighting

    def get_fold_unfold(self, x, kernel_size, stride, uf=1, df=1):  # todo load once not every time, shorten code
        """
        :param x: img of size (bs, c, h, w)
        :return: n img crops of size (n, bs, c, kernel_size[0], kernel_size[1])
        """
        bs, nc, h, w = x.shape

        # number of crops in image
        Ly = (h - kernel_size[0]) // stride[0] + 1
        Lx = (w - kernel_size[1]) // stride[1] + 1

        if uf == 1 and df == 1:
            fold_params = dict(kernel_size=kernel_size, dilation=1, padding=0, stride=stride)
            unfold = torch.nn.Unfold(**fold_params)

            fold = torch.nn.Fold(output_size=x.shape[2:], **fold_params)

            weighting = self.get_weighting(kernel_size[0], kernel_size[1], Ly, Lx, x.device).to(x.dtype)
            normalization = fold(weighting).view(1, 1, h, w)  # normalizes the overlap
            weighting = weighting.view((1, 1, kernel_size[0], kernel_size[1], Ly * Lx))

        elif uf > 1 and df == 1:
            fold_params = dict(kernel_size=kernel_size, dilation=1, padding=0, stride=stride)
            unfold = torch.nn.Unfold(**fold_params)

            fold_params2 = dict(kernel_size=(kernel_size[0] * uf, kernel_size[0] * uf),
                                dilation=1, padding=0,
                                stride=(stride[0] * uf, stride[1] * uf))
            fold = torch.nn.Fold(output_size=(x.shape[2] * uf, x.shape[3] * uf), **fold_params2)

            weighting = self.get_weighting(kernel_size[0] * uf, kernel_size[1] * uf, Ly, Lx, x.device).to(x.dtype)
            normalization = fold(weighting).view(1, 1, h * uf, w * uf)  # normalizes the overlap
            weighting = weighting.view((1, 1, kernel_size[0] * uf, kernel_size[1] * uf, Ly * Lx))

        elif df > 1 and uf == 1:
            fold_params = dict(kernel_size=kernel_size, dilation=1, padding=0, stride=stride)
            unfold = torch.nn.Unfold(**fold_params)

            fold_params2 = dict(kernel_size=(kernel_size[0] // df, kernel_size[0] // df),
                                dilation=1, padding=0,
                                stride=(stride[0] // df, stride[1] // df))
            fold = torch.nn.Fold(output_size=(x.shape[2] // df, x.shape[3] // df), **fold_params2)

            weighting = self.get_weighting(kernel_size[0] // df, kernel_size[1] // df, Ly, Lx, x.device).to(x.dtype)
            normalization = fold(weighting).view(1, 1, h // df, w // df)  # normalizes the overlap
            weighting = weighting.view((1, 1, kernel_size[0] // df, kernel_size[1] // df, Ly * Lx))

        else:
            raise NotImplementedError

        return fold, unfold, normalization, weighting


    @torch.no_grad()
    def get_input(self, batch, k, return_first_stage_outputs=False, force_c_encode=False,
                  cond_key=None, return_original_cond=False, bs=None, uncond=0.05):

        x = super().get_input(batch, k)

        if bs is not None:
            x = x[:bs]

        x = x.to(self.device)
        encoder_posterior = self.encode_first_stage(x)
        z = self.get_first_stage_encoding(encoder_posterior).detach()

        cond_key = cond_key or self.cond_stage_key
        xc = super().get_input(batch, cond_key).to(self.device)

        # xc.shape: torch.Size([192, 3, 256, 256])
        cond_visible_masks = super().get_input(batch, 'visible_mask_cond').to(self.device)
        # cond_visible_masks.shape: torch.Size([192, 3, 256, 256])

        if bs is not None:
            xc = xc[:bs]
            cond_visible_masks = cond_visible_masks[:bs]
        cond = {}

        # To support classifier-free guidance, randomly drop out only text conditioning 5%, only image conditioning 5%, and both 5%.
        random = torch.rand(x.size(0), device=x.device)
        prompt_mask = rearrange(random < 2 * uncond, "n -> n 1 1")
        input_mask = 1 - rearrange((random >= uncond).float() * (random < 3 * uncond).float(), "n -> n 1 1 1")
        null_prompt = self.get_learned_conditioning([""])

        # z.shape: [8, 4, 64, 64]; c.shape: [8, 1, 768]
        with torch.enable_grad():

            # Conditioning Channel 1: CLIP(input_im)
            clip_emb = self.get_learned_conditioning(xc).detach()
            null_prompt = self.get_learned_conditioning([""]).detach()
            cond["c_crossattn"] = [self.cc_projection(torch.where(prompt_mask, null_prompt, clip_emb))]

        # Conditioning Channel 2: VAE(input_im) + VAE(visible_mask) + Z_t
        xc_encoding = self.encode_first_stage(xc.to(self.device)).mode().detach() # torch.Size([192, 4, 32, 32])
        visible_mask_encoding = self.encode_first_stage(cond_visible_masks.to(self.device)).mode().detach() # torch.Size([192, 4, 32, 32])
        c_concat = torch.cat((xc_encoding, visible_mask_encoding), dim = 1) # torch.Size([192, 8, 32, 32])
        cond["c_concat"] = [input_mask * c_concat] # torch.Size([192, 8, 32, 32])
        cond["_cfg_input_mask"]   = input_mask          # [B,1,1,1] — for child class to mask geom_enc
        cond["_visible_mask_raw"] = cond_visible_masks  # [B,3,H,W] — for DA3FeatureAdapter mask/gating
        cond["_da3_rgb_raw"]      = xc                  # [B,3,H,W] — natural RGB input for DA3 features

        out = [z, cond]
        if return_first_stage_outputs:
            xrec = self.decode_first_stage(z)
            out.extend([x, xrec])
        if return_original_cond:
            out.append(xc)
        return out

    # @torch.no_grad()
    def decode_first_stage(self, z, predict_cids=False, force_not_quantize=False):
        if predict_cids:
            if z.dim() == 4:
                z = torch.argmax(z.exp(), dim=1).long()
            z = self.first_stage_model.quantize.get_codebook_entry(z, shape=None)
            z = rearrange(z, 'b h w c -> b c h w').contiguous()

        z = 1. / self.scale_factor * z

        if hasattr(self, "split_input_params"):
            if self.split_input_params["patch_distributed_vq"]:
                ks = self.split_input_params["ks"]  # eg. (128, 128)
                stride = self.split_input_params["stride"]  # eg. (64, 64)
                uf = self.split_input_params["vqf"]
                bs, nc, h, w = z.shape
                if ks[0] > h or ks[1] > w:
                    ks = (min(ks[0], h), min(ks[1], w))
                    print("reducing Kernel")

                if stride[0] > h or stride[1] > w:
                    stride = (min(stride[0], h), min(stride[1], w))
                    print("reducing stride")

                fold, unfold, normalization, weighting = self.get_fold_unfold(z, ks, stride, uf=uf)

                z = unfold(z)  # (bn, nc * prod(**ks), L)
                # 1. Reshape to img shape
                z = z.view((z.shape[0], -1, ks[0], ks[1], z.shape[-1]))  # (bn, nc, ks[0], ks[1], L )

                # 2. apply model loop over last dim
                if isinstance(self.first_stage_model, VQModelInterface):
                    output_list = [self.first_stage_model.decode(z[:, :, :, :, i],
                                                                 force_not_quantize=predict_cids or force_not_quantize)
                                   for i in range(z.shape[-1])]
                else:
                    output_list = [self.first_stage_model.decode(z[:, :, :, :, i])
                                   for i in range(z.shape[-1])]

                o = torch.stack(output_list, axis=-1)  # # (bn, nc, ks[0], ks[1], L)
                o = o * weighting
                # Reverse 1. reshape to img shape
                o = o.view((o.shape[0], -1, o.shape[-1]))  # (bn, nc * ks[0] * ks[1], L)
                # stitch crops together
                decoded = fold(o)
                decoded = decoded / normalization  # norm is shape (1, 1, h, w)
                return decoded
            else:
                if isinstance(self.first_stage_model, VQModelInterface):
                    return self.first_stage_model.decode(z, force_not_quantize=predict_cids or force_not_quantize)
                else:
                    return self.first_stage_model.decode(z)

        else:
            if isinstance(self.first_stage_model, VQModelInterface):
                return self.first_stage_model.decode(z, force_not_quantize=predict_cids or force_not_quantize)
            else:
                return self.first_stage_model.decode(z)

    @torch.no_grad()
    def encode_first_stage(self, x):
        if hasattr(self, "split_input_params"):
            if self.split_input_params["patch_distributed_vq"]:
                ks = self.split_input_params["ks"]  # eg. (128, 128)
                stride = self.split_input_params["stride"]  # eg. (64, 64)
                df = self.split_input_params["vqf"]
                self.split_input_params['original_image_size'] = x.shape[-2:]
                bs, nc, h, w = x.shape
                if ks[0] > h or ks[1] > w:
                    ks = (min(ks[0], h), min(ks[1], w))
                    print("reducing Kernel")

                if stride[0] > h or stride[1] > w:
                    stride = (min(stride[0], h), min(stride[1], w))
                    print("reducing stride")

                fold, unfold, normalization, weighting = self.get_fold_unfold(x, ks, stride, df=df)
                z = unfold(x)  # (bn, nc * prod(**ks), L)
                # Reshape to img shape
                z = z.view((z.shape[0], -1, ks[0], ks[1], z.shape[-1]))  # (bn, nc, ks[0], ks[1], L )

                output_list = [self.first_stage_model.encode(z[:, :, :, :, i])
                               for i in range(z.shape[-1])]

                o = torch.stack(output_list, axis=-1)
                o = o * weighting

                # Reverse reshape to img shape
                o = o.view((o.shape[0], -1, o.shape[-1]))  # (bn, nc * ks[0] * ks[1], L)
                # stitch crops together
                decoded = fold(o)
                decoded = decoded / normalization
                return decoded

            else:
                return self.first_stage_model.encode(x)
        else:
            return self.first_stage_model.encode(x)

    def shared_step(self, batch, **kwargs):
        x, c = self.get_input(batch, self.first_stage_key)
        loss = self(x, c)
        return loss

    def forward(self, x, c, *args, **kwargs):
        t = torch.randint(0, self.num_timesteps, (x.shape[0],), device=self.device).long()
        if self.model.conditioning_key is not None:
            assert c is not None
            # if self.cond_stage_trainable:
            #     c = self.get_learned_conditioning(c)
            if self.shorten_cond_schedule:  # TODO: drop this option
                tc = self.cond_ids[t].to(self.device)
                c = self.q_sample(x_start=c, t=tc, noise=torch.randn_like(c.float()))
        return self.p_losses(x, c, t, *args, **kwargs)

    def _rescale_annotations(self, bboxes, crop_coordinates):  # TODO: move to dataset
        def rescale_bbox(bbox):
            x0 = clamp((bbox[0] - crop_coordinates[0]) / crop_coordinates[2])
            y0 = clamp((bbox[1] - crop_coordinates[1]) / crop_coordinates[3])
            w = min(bbox[2] / crop_coordinates[2], 1 - x0)
            h = min(bbox[3] / crop_coordinates[3], 1 - y0)
            return x0, y0, w, h

        return [rescale_bbox(b) for b in bboxes]

    def apply_model(self, x_noisy, t, cond, return_ids=False):

        if isinstance(cond, dict):
            # hybrid case, cond is exptected to be a dict
            pass
        else:
            if not isinstance(cond, list):
                cond = [cond]
            key = 'c_concat' if self.model.conditioning_key == 'concat' else 'c_crossattn'
            cond = {key: cond}

        if hasattr(self, "split_input_params"):
            assert len(cond) == 1  # todo can only deal with one conditioning atm
            assert not return_ids
            ks = self.split_input_params["ks"]  # eg. (128, 128)
            stride = self.split_input_params["stride"]  # eg. (64, 64)

            h, w = x_noisy.shape[-2:]

            fold, unfold, normalization, weighting = self.get_fold_unfold(x_noisy, ks, stride)

            z = unfold(x_noisy)  # (bn, nc * prod(**ks), L)
            # Reshape to img shape
            z = z.view((z.shape[0], -1, ks[0], ks[1], z.shape[-1]))  # (bn, nc, ks[0], ks[1], L )
            z_list = [z[:, :, :, :, i] for i in range(z.shape[-1])]

            if self.cond_stage_key in ["image", "LR_image", "segmentation",
                                       'bbox_img'] and self.model.conditioning_key:  # todo check for completeness
                c_key = next(iter(cond.keys()))  # get key
                c = next(iter(cond.values()))  # get value
                assert (len(c) == 1)  # todo extend to list with more than one elem
                c = c[0]  # get element

                c = unfold(c)
                c = c.view((c.shape[0], -1, ks[0], ks[1], c.shape[-1]))  # (bn, nc, ks[0], ks[1], L )

                cond_list = [{c_key: [c[:, :, :, :, i]]} for i in range(c.shape[-1])]

            elif self.cond_stage_key == 'coordinates_bbox':
                assert 'original_image_size' in self.split_input_params, 'BoudingBoxRescaling is missing original_image_size'

                # assuming padding of unfold is always 0 and its dilation is always 1
                n_patches_per_row = int((w - ks[0]) / stride[0] + 1)
                full_img_h, full_img_w = self.split_input_params['original_image_size']
                # as we are operating on latents, we need the factor from the original image size to the
                # spatial latent size to properly rescale the crops for regenerating the bbox annotations
                num_downs = self.first_stage_model.encoder.num_resolutions - 1
                rescale_latent = 2 ** (num_downs)

                # get top left postions of patches as conforming for the bbbox tokenizer, therefore we
                # need to rescale the tl patch coordinates to be in between (0,1)
                tl_patch_coordinates = [(rescale_latent * stride[0] * (patch_nr % n_patches_per_row) / full_img_w,
                                         rescale_latent * stride[1] * (patch_nr // n_patches_per_row) / full_img_h)
                                        for patch_nr in range(z.shape[-1])]

                # patch_limits are tl_coord, width and height coordinates as (x_tl, y_tl, h, w)
                patch_limits = [(x_tl, y_tl,
                                 rescale_latent * ks[0] / full_img_w,
                                 rescale_latent * ks[1] / full_img_h) for x_tl, y_tl in tl_patch_coordinates]
                # patch_values = [(np.arange(x_tl,min(x_tl+ks, 1.)),np.arange(y_tl,min(y_tl+ks, 1.))) for x_tl, y_tl in tl_patch_coordinates]

                # tokenize crop coordinates for the bounding boxes of the respective patches
                patch_limits_tknzd = [torch.LongTensor(self.bbox_tokenizer._crop_encoder(bbox))[None].to(self.device)
                                      for bbox in patch_limits]  # list of length l with tensors of shape (1, 2)
                # cut tknzd crop position from conditioning
                assert isinstance(cond, dict), 'cond must be dict to be fed into model'
                cut_cond = cond['c_crossattn'][0][..., :-2].to(self.device)

                adapted_cond = torch.stack([torch.cat([cut_cond, p], dim=1) for p in patch_limits_tknzd])
                adapted_cond = rearrange(adapted_cond, 'l b n -> (l b) n')
                adapted_cond = self.get_learned_conditioning(adapted_cond)
                adapted_cond = rearrange(adapted_cond, '(l b) n d -> l b n d', l=z.shape[-1])

                cond_list = [{'c_crossattn': [e]} for e in adapted_cond]

            else:
                cond_list = [cond for i in range(z.shape[-1])]  # Todo make this more efficient

            # apply model by loop over crops
            output_list = [self.model(z_list[i], t, **cond_list[i]) for i in range(z.shape[-1])]
            assert not isinstance(output_list[0],
                                  tuple)  # todo cant deal with multiple model outputs check this never happens

            o = torch.stack(output_list, axis=-1)
            o = o * weighting
            # Reverse reshape to img shape
            o = o.view((o.shape[0], -1, o.shape[-1]))  # (bn, nc * ks[0] * ks[1], L)
            # stitch crops together
            x_recon = fold(o) / normalization

        else:
            fwd_cond = {k: v for k, v in cond.items() if not k.startswith('_')}
            x_recon = self.model(x_noisy, t, **fwd_cond)

        if isinstance(x_recon, tuple) and not return_ids:
            return x_recon[0]
        else:
            return x_recon

    def _predict_eps_from_xstart(self, x_t, t, pred_xstart):
        return (extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - pred_xstart) / \
               extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)

    def _prior_bpd(self, x_start):
        """
        Get the prior KL term for the variational lower-bound, measured in
        bits-per-dim.
        This term can't be optimized, as it only depends on the encoder.
        :param x_start: the [N x C x ...] tensor of inputs.
        :return: a batch of [N] KL values (in bits), one per batch element.
        """
        batch_size = x_start.shape[0]
        t = torch.tensor([self.num_timesteps - 1] * batch_size, device=x_start.device)
        qt_mean, _, qt_log_variance = self.q_mean_variance(x_start, t)
        kl_prior = normal_kl(mean1=qt_mean, logvar1=qt_log_variance, mean2=0.0, logvar2=0.0)
        return mean_flat(kl_prior) / np.log(2.0)

    def p_losses(self, x_start, cond, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        model_output = self.apply_model(x_noisy, t, cond)

        loss_dict = {}
        prefix = 'train' if self.training else 'val'

        if self.parameterization == "x0":
            target = x_start
        elif self.parameterization == "eps":
            target = noise
        else:
            raise NotImplementedError()

        loss_simple = self.get_loss(model_output, target, mean=False).mean([1, 2, 3])
        loss_dict.update({f'{prefix}/loss_simple': loss_simple.mean()})

        logvar_t = self.logvar[t.cpu()].to(self.device)
        loss = loss_simple / torch.exp(logvar_t) + logvar_t
        # loss = loss_simple / torch.exp(self.logvar) + self.logvar
        if self.learn_logvar:
            loss_dict.update({f'{prefix}/loss_gamma': loss.mean()})
            loss_dict.update({'logvar': self.logvar.data.mean()})

        loss = self.l_simple_weight * loss.mean()

        loss_vlb = self.get_loss(model_output, target, mean=False).mean(dim=(1, 2, 3))
        loss_vlb = (self.lvlb_weights[t] * loss_vlb).mean()
        loss_dict.update({f'{prefix}/loss_vlb': loss_vlb})
        loss += (self.original_elbo_weight * loss_vlb)
        loss_dict.update({f'{prefix}/loss': loss})

        return loss, loss_dict

    def p_mean_variance(self, x, c, t, clip_denoised: bool, return_codebook_ids=False, quantize_denoised=False,
                        return_x0=False, score_corrector=None, corrector_kwargs=None):
        t_in = t
        model_out = self.apply_model(x, t_in, c, return_ids=return_codebook_ids)

        if score_corrector is not None:
            assert self.parameterization == "eps"
            model_out = score_corrector.modify_score(self, model_out, x, t, c, **corrector_kwargs)

        if return_codebook_ids:
            model_out, logits = model_out

        if self.parameterization == "eps":
            x_recon = self.predict_start_from_noise(x, t=t, noise=model_out)
        elif self.parameterization == "x0":
            x_recon = model_out
        else:
            raise NotImplementedError()

        if clip_denoised:
            x_recon.clamp_(-1., 1.)
        if quantize_denoised:
            x_recon, _, [_, _, indices] = self.first_stage_model.quantize(x_recon)
        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start=x_recon, x_t=x, t=t)
        if return_codebook_ids:
            return model_mean, posterior_variance, posterior_log_variance, logits
        elif return_x0:
            return model_mean, posterior_variance, posterior_log_variance, x_recon
        else:
            return model_mean, posterior_variance, posterior_log_variance

    @torch.no_grad()
    def p_sample(self, x, c, t, clip_denoised=False, repeat_noise=False,
                 return_codebook_ids=False, quantize_denoised=False, return_x0=False,
                 temperature=1., noise_dropout=0., score_corrector=None, corrector_kwargs=None):
        b, *_, device = *x.shape, x.device
        outputs = self.p_mean_variance(x=x, c=c, t=t, clip_denoised=clip_denoised,
                                       return_codebook_ids=return_codebook_ids,
                                       quantize_denoised=quantize_denoised,
                                       return_x0=return_x0,
                                       score_corrector=score_corrector, corrector_kwargs=corrector_kwargs)
        if return_codebook_ids:
            raise DeprecationWarning("Support dropped.")
            model_mean, _, model_log_variance, logits = outputs
        elif return_x0:
            model_mean, _, model_log_variance, x0 = outputs
        else:
            model_mean, _, model_log_variance = outputs

        noise = noise_like(x.shape, device, repeat_noise) * temperature
        if noise_dropout > 0.:
            noise = torch.nn.functional.dropout(noise, p=noise_dropout)
        # no noise when t == 0
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1)))

        if return_codebook_ids:
            return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise, logits.argmax(dim=1)
        if return_x0:
            return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise, x0
        else:
            return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise

    @torch.no_grad()
    def progressive_denoising(self, cond, shape, verbose=True, callback=None, quantize_denoised=False,
                              img_callback=None, mask=None, x0=None, temperature=1., noise_dropout=0.,
                              score_corrector=None, corrector_kwargs=None, batch_size=None, x_T=None, start_T=None,
                              log_every_t=None):
        if not log_every_t:
            log_every_t = self.log_every_t
        timesteps = self.num_timesteps
        if batch_size is not None:
            b = batch_size if batch_size is not None else shape[0]
            shape = [batch_size] + list(shape)
        else:
            b = batch_size = shape[0]
        if x_T is None:
            img = torch.randn(shape, device=self.device)
        else:
            img = x_T
        intermediates = []
        if cond is not None:
            if isinstance(cond, dict):
                cond = {key: cond[key][:batch_size] if not isinstance(cond[key], list) else
                list(map(lambda x: x[:batch_size], cond[key])) for key in cond}
            else:
                cond = [c[:batch_size] for c in cond] if isinstance(cond, list) else cond[:batch_size]

        if start_T is not None:
            timesteps = min(timesteps, start_T)
        iterator = tqdm(reversed(range(0, timesteps)), desc='Progressive Generation',
                        total=timesteps) if verbose else reversed(
            range(0, timesteps))
        if type(temperature) == float:
            temperature = [temperature] * timesteps

        for i in iterator:
            ts = torch.full((b,), i, device=self.device, dtype=torch.long)
            if self.shorten_cond_schedule:
                assert self.model.conditioning_key != 'hybrid'
                tc = self.cond_ids[ts].to(cond.device)
                cond = self.q_sample(x_start=cond, t=tc, noise=torch.randn_like(cond))

            img, x0_partial = self.p_sample(img, cond, ts,
                                            clip_denoised=self.clip_denoised,
                                            quantize_denoised=quantize_denoised, return_x0=True,
                                            temperature=temperature[i], noise_dropout=noise_dropout,
                                            score_corrector=score_corrector, corrector_kwargs=corrector_kwargs)
            if mask is not None:
                assert x0 is not None
                img_orig = self.q_sample(x0, ts)
                img = img_orig * mask + (1. - mask) * img

            if i % log_every_t == 0 or i == timesteps - 1:
                intermediates.append(x0_partial)
            if callback: callback(i)
            if img_callback: img_callback(img, i)
        return img, intermediates

    @torch.no_grad()
    def p_sample_loop(self, cond, shape, return_intermediates=False,
                      x_T=None, verbose=True, callback=None, timesteps=None, quantize_denoised=False,
                      mask=None, x0=None, img_callback=None, start_T=None,
                      log_every_t=None):

        if not log_every_t:
            log_every_t = self.log_every_t
        device = self.betas.device
        b = shape[0]
        if x_T is None:
            img = torch.randn(shape, device=device)
        else:
            img = x_T

        intermediates = [img]
        if timesteps is None:
            timesteps = self.num_timesteps

        if start_T is not None:
            timesteps = min(timesteps, start_T)
        iterator = tqdm(reversed(range(0, timesteps)), desc='Sampling t', total=timesteps) if verbose else reversed(
            range(0, timesteps))

        if mask is not None:
            assert x0 is not None
            assert x0.shape[2:3] == mask.shape[2:3]  # spatial size has to match

        for i in iterator:
            ts = torch.full((b,), i, device=device, dtype=torch.long)
            if self.shorten_cond_schedule:
                assert self.model.conditioning_key != 'hybrid'
                tc = self.cond_ids[ts].to(cond.device)
                cond = self.q_sample(x_start=cond, t=tc, noise=torch.randn_like(cond))

            img = self.p_sample(img, cond, ts,
                                clip_denoised=self.clip_denoised,
                                quantize_denoised=quantize_denoised)
            if mask is not None:
                img_orig = self.q_sample(x0, ts)
                img = img_orig * mask + (1. - mask) * img

            if i % log_every_t == 0 or i == timesteps - 1:
                intermediates.append(img)
            if callback: callback(i)
            if img_callback: img_callback(img, i)

        if return_intermediates:
            return img, intermediates
        return img

    @torch.no_grad()
    def sample(self, cond, batch_size=16, return_intermediates=False, x_T=None,
               verbose=True, timesteps=None, quantize_denoised=False,
               mask=None, x0=None, shape=None,**kwargs):
        if shape is None:
            shape = (batch_size, self.channels, self.image_size, self.image_size)
        if cond is not None:
            if isinstance(cond, dict):
                cond = {key: cond[key][:batch_size] if not isinstance(cond[key], list) else
                list(map(lambda x: x[:batch_size], cond[key])) for key in cond}
            else:
                cond = [c[:batch_size] for c in cond] if isinstance(cond, list) else cond[:batch_size]
        return self.p_sample_loop(cond,
                                  shape,
                                  return_intermediates=return_intermediates, x_T=x_T,
                                  verbose=verbose, timesteps=timesteps, quantize_denoised=quantize_denoised,
                                  mask=mask, x0=x0)

    @torch.no_grad()
    def sample_log(self, cond, batch_size, ddim, ddim_steps, **kwargs):
        if ddim:
            ddim_sampler = DDIMSampler(self)
            shape = (self.channels, self.image_size, self.image_size)
            samples, intermediates = ddim_sampler.sample(ddim_steps, batch_size,
                                                         shape, cond, verbose=False, **kwargs)

        else:
            samples, intermediates = self.sample(cond=cond, batch_size=batch_size,
                                                 return_intermediates=True, **kwargs)

        return samples, intermediates

    @torch.no_grad()
    def get_unconditional_conditioning(self, batch_size, null_label=None, image_size=512):
        if null_label is not None:
            xc = null_label
            if isinstance(xc, ListConfig):
                xc = list(xc)
            if isinstance(xc, dict) or isinstance(xc, list):
                c = self.get_learned_conditioning(xc)
            else:
                if hasattr(xc, "to"):
                    xc = xc.to(self.device)
                c = self.get_learned_conditioning(xc)
        else:
            # todo: get null label from cond_stage_model
            raise NotImplementedError()
        c = repeat(c, '1 ... -> b ...', b=batch_size).to(self.device)
        cond = {}
        cond["c_crossattn"] = [c]
        cond["c_concat"] = [torch.zeros([batch_size, 8, image_size // 8, image_size // 8]).to(self.device)]
        return cond

    @torch.no_grad()
    def log_images(self, batch, N=8, n_row=4, sample=True, ddim_steps=200, ddim_eta=1., return_keys=None,
                   quantize_denoised=True, inpaint=False, plot_denoise_rows=False, plot_progressive_rows=True,
                   plot_diffusion_rows=True, unconditional_guidance_scale=1., unconditional_guidance_label=None,
                   use_ema_scope=True,
                   **kwargs):
        ema_scope = self.ema_scope if use_ema_scope else nullcontext
        use_ddim = ddim_steps is not None

        log = dict()
        z, c, x, xrec, xc = self.get_input(batch, self.first_stage_key,
                                           return_first_stage_outputs=True,
                                           force_c_encode=True,
                                           return_original_cond=True,
                                           bs=N)
        N = min(x.shape[0], N)
        n_row = min(x.shape[0], n_row)
        log["inputs"] = x
        log["reconstruction"] = xrec
        if self.model.conditioning_key is not None:
            if hasattr(self.cond_stage_model, "decode"):
                xc = self.cond_stage_model.decode(c)
                log["conditioning"] = xc
            elif self.cond_stage_key in ["caption", "txt"]:
                xc = log_txt_as_img((x.shape[2], x.shape[3]), batch[self.cond_stage_key], size=x.shape[2]//25)
                log["conditioning"] = xc
            elif self.cond_stage_key == 'class_label':
                xc = log_txt_as_img((x.shape[2], x.shape[3]), batch["human_label"], size=x.shape[2]//25)
                log['conditioning'] = xc
            elif isimage(xc):
                log["conditioning"] = xc
            if ismap(xc):
                log["original_conditioning"] = self.to_rgb(xc)

        if plot_diffusion_rows:
            # get diffusion row
            diffusion_row = list()
            z_start = z[:n_row]
            for t in range(self.num_timesteps):
                if t % self.log_every_t == 0 or t == self.num_timesteps - 1:
                    t = repeat(torch.tensor([t]), '1 -> b', b=n_row)
                    t = t.to(self.device).long()
                    noise = torch.randn_like(z_start)
                    z_noisy = self.q_sample(x_start=z_start, t=t, noise=noise)
                    diffusion_row.append(self.decode_first_stage(z_noisy))

            diffusion_row = torch.stack(diffusion_row)  # n_log_step, n_row, C, H, W
            diffusion_grid = rearrange(diffusion_row, 'n b c h w -> b n c h w')
            diffusion_grid = rearrange(diffusion_grid, 'b n c h w -> (b n) c h w')
            diffusion_grid = make_grid(diffusion_grid, nrow=diffusion_row.shape[0])
            log["diffusion_row"] = diffusion_grid

        if sample:
            # get denoise row
            with ema_scope("Sampling"):
                samples, z_denoise_row = self.sample_log(cond=c,batch_size=N,ddim=use_ddim,
                                                         ddim_steps=ddim_steps,eta=ddim_eta)
                # samples, z_denoise_row = self.sample(cond=c, batch_size=N, return_intermediates=True)
            x_samples = self.decode_first_stage(samples)
            log["samples"] = x_samples
            if plot_denoise_rows:
                denoise_grid = self._get_denoise_row_from_list(z_denoise_row)
                log["denoise_row"] = denoise_grid

            if quantize_denoised and not isinstance(self.first_stage_model, AutoencoderKL) and not isinstance(
                    self.first_stage_model, IdentityFirstStage):
                # also display when quantizing x0 while sampling
                with ema_scope("Plotting Quantized Denoised"):
                    samples, z_denoise_row = self.sample_log(cond=c,batch_size=N,ddim=use_ddim,
                                                             ddim_steps=ddim_steps,eta=ddim_eta,
                                                             quantize_denoised=True)
                    # samples, z_denoise_row = self.sample(cond=c, batch_size=N, return_intermediates=True,
                    #                                      quantize_denoised=True)
                x_samples = self.decode_first_stage(samples.to(self.device))
                log["samples_x0_quantized"] = x_samples

        if unconditional_guidance_scale > 1.0:
            uc = self.get_unconditional_conditioning(N, unconditional_guidance_label, image_size=x.shape[-1])
            # uc = torch.zeros_like(c)
            with ema_scope("Sampling with classifier-free guidance"):
                samples_cfg, _ = self.sample_log(cond=c, batch_size=N, ddim=use_ddim,
                                                 ddim_steps=ddim_steps, eta=ddim_eta,
                                                 unconditional_guidance_scale=unconditional_guidance_scale,
                                                 unconditional_conditioning=uc,
                                                 )
                x_samples_cfg = self.decode_first_stage(samples_cfg)
                log[f"samples_cfg_scale_{unconditional_guidance_scale:.2f}"] = x_samples_cfg

        if inpaint:
            # make a simple center square
            b, h, w = z.shape[0], z.shape[2], z.shape[3]
            mask = torch.ones(N, h, w).to(self.device)
            # zeros will be filled in
            mask[:, h // 4:3 * h // 4, w // 4:3 * w // 4] = 0.
            mask = mask[:, None, ...]
            with ema_scope("Plotting Inpaint"):

                samples, _ = self.sample_log(cond=c,batch_size=N,ddim=use_ddim, eta=ddim_eta,
                                            ddim_steps=ddim_steps, x0=z[:N], mask=mask)
            x_samples = self.decode_first_stage(samples.to(self.device))
            log["samples_inpainting"] = x_samples
            log["mask"] = mask

            # outpaint
            mask = 1. - mask
            with ema_scope("Plotting Outpaint"):
                samples, _ = self.sample_log(cond=c, batch_size=N, ddim=use_ddim,eta=ddim_eta,
                                            ddim_steps=ddim_steps, x0=z[:N], mask=mask)
            x_samples = self.decode_first_stage(samples.to(self.device))
            log["samples_outpainting"] = x_samples

        if plot_progressive_rows:
            with ema_scope("Plotting Progressives"):
                img, progressives = self.progressive_denoising(c,
                                                               shape=(self.channels, self.image_size, self.image_size),
                                                               batch_size=N)
            prog_row = self._get_denoise_row_from_list(progressives, desc="Progressive Generation")
            log["progressive_row"] = prog_row

        if return_keys:
            if np.intersect1d(list(log.keys()), return_keys).shape[0] == 0:
                return log
            else:
                return {key: log[key] for key in return_keys}
        return log

    def configure_optimizers(self):
        lr = self.learning_rate
        if getattr(self, "mask_only_loss", False):
            params = []
            if getattr(self, "segmentation_unet", None) is not None:
                params.extend(list(self.segmentation_unet.parameters()))
            lora_params = []
            if getattr(self, "lora_rank", 0) > 0:
                for name, param in self.model.named_parameters():
                    if "lora_A" in name or "lora_B" in name:
                        param.requires_grad = True
                        lora_params.append(param)
                params.extend(lora_params)
            sigma_head_params = []
            if getattr(self, "sigma_mask_loss", False):
                for name, param in self.model.named_parameters():
                    if ("disentangled_head.sigma_" in name
                            or "disentangled_head.da3_proj" in name
                            or (getattr(self, "band_coord_enabled", False)
                                and "disentangled_head.band_coord_conv" in name)):
                        param.requires_grad = True
                        sigma_head_params.append(param)
                params.extend(sigma_head_params)
            hr_head_params = []
            if getattr(self, "sigma_hr_head", None) is not None:
                hr_head_params = list(self.sigma_hr_head.parameters())
                params.extend(hr_head_params)
            if not params:
                raise ValueError(
                    "mask_only_loss=True but no trainable parameters were collected "
                    "(need a segmentation UNet, sigma_mask_loss, or lora_rank>0)"
                )
            print(
                (
                    f"Training DisentangledHead sigma branch ({len(sigma_head_params)} tensors)"
                    if sigma_head_params
                    else "Training RGB segmentation UNet parameters"
                )
                + (
                    f" + SigmaHRHead ({len(hr_head_params)} tensors)"
                    if hr_head_params
                    else ""
                )
                + (
                    f" + {len(lora_params)} diffusion UNet LoRA tensors (mask_only_loss)"
                    if lora_params
                    else " (mask_only_loss)"
                )
            )
            weight_decay = float(getattr(self, "optimizer_weight_decay", 0.01))
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
            if self.use_scheduler:
                assert 'target' in self.scheduler_config
                scheduler = instantiate_from_config(self.scheduler_config)
                print("Setting up LambdaLR scheduler...")
                return [opt], [{
                    'scheduler': LambdaLR(opt, lr_lambda=scheduler.schedule),
                    'interval': 'step',
                    'frequency': 1
                }]
            return opt

        params = []
        if self.unet_trainable == "attn":
            print("Training only unet attention layers")
            for n, m in self.model.named_modules():
                if isinstance(m, CrossAttention) and n.endswith('attn2'):
                    params.extend(m.parameters())
        if self.unet_trainable == "conv_in":
            print("Training only unet input conv layers")
            params = list(self.model.diffusion_model.input_blocks[0][0].parameters())
        elif self.unet_trainable is True or self.unet_trainable == "all":
            print("Training the full unet")
            params = list(self.model.parameters())
        else:
            raise ValueError(f"Unrecognised setting for unet_trainable: {self.unet_trainable}")

        if self.cond_stage_trainable:
            print(f"{self.__class__.__name__}: Also optimizing conditioner params!")
            params = params + list(self.cond_stage_model.parameters())
        if self.learn_logvar:
            print('Diffusion model optimizing logvar')
            params.append(self.logvar)

        if self.cc_projection is not None:
            params = params + list(self.cc_projection.parameters())
            print('========== optimizing for cc projection weight ==========')

        param_groups = [{"params": self.model.parameters(), "lr": lr}]

        if getattr(self, "geom_adapter", None) is not None:
            geom_lr = lr * float(getattr(self, "geom_adapter_lr_mult", 1.0))
            param_groups.append({"params": self.geom_adapter.parameters(), "lr": geom_lr})
            print(f"========== optimizing for DA3 geom_adapter (lr={geom_lr}) ==========")

        if self.cc_projection is not None:
            param_groups.append({"params": self.cc_projection.parameters(), "lr": 10. * lr})

        opt = torch.optim.AdamW(param_groups, lr=lr)
        if self.use_scheduler:
            assert 'target' in self.scheduler_config
            scheduler = instantiate_from_config(self.scheduler_config)

            print("Setting up LambdaLR scheduler...")
            scheduler = [
                {
                    'scheduler': LambdaLR(opt, lr_lambda=scheduler.schedule),
                    'interval': 'step',
                    'frequency': 1
                }]
            return [opt], scheduler
        return opt

    @torch.no_grad()
    def to_rgb(self, x):
        x = x.float()
        if not hasattr(self, "colorize"):
            self.colorize = torch.randn(3, x.shape[1], 1, 1).to(x)
        x = nn.functional.conv2d(x, weight=self.colorize)
        x = 2. * (x - x.min()) / (x.max() - x.min()) - 1.
        return x
"""
pix2gestalt Latent Diffusion End
"""



class DiffusionWrapper(pl.LightningModule):
    def __init__(self, diff_model_config, conditioning_key):
        super().__init__()
        self.diffusion_model = instantiate_from_config(diff_model_config)
        self.conditioning_key = conditioning_key
        assert self.conditioning_key in [None, 'concat', 'crossattn', 'hybrid', 'adm', 'hybrid-adm']

    def forward(self, x, t, c_concat: list = None, c_crossattn: list = None, c_adm=None, da3_feat=None):
        if self.conditioning_key is None:
            out = self.diffusion_model(x, t)
        elif self.conditioning_key == 'concat':
            xc = torch.cat([x] + c_concat, dim=1)
            out = self.diffusion_model(xc, t, da3_feat=da3_feat)
        elif self.conditioning_key == 'crossattn':
            # c_crossattn dimension:  torch.Size([8, 1, 768]) 1
            # cc dimension:  torch.Size([8, 1, 768]
            cc = torch.cat(c_crossattn, 1)
            out = self.diffusion_model(x, t, context=cc)
        elif self.conditioning_key == 'hybrid':
            xc = torch.cat([x] + c_concat, dim=1)
            cc = torch.cat(c_crossattn, 1)
            out = self.diffusion_model(xc, t, context=cc, da3_feat=da3_feat)
        elif self.conditioning_key == 'hybrid-adm':
            assert c_adm is not None
            xc = torch.cat([x] + c_concat, dim=1)
            cc = torch.cat(c_crossattn, 1)
            out = self.diffusion_model(xc, t, context=cc, y=c_adm, da3_feat=da3_feat)
        elif self.conditioning_key == 'adm':
            cc = c_crossattn[0]
            out = self.diffusion_model(x, t, y=cc)
        else:
            raise NotImplementedError()

        return out


class LatentUpscaleDiffusion(LatentDiffusion):
    def __init__(self, *args, low_scale_config, low_scale_key="LR", **kwargs):
        super().__init__(*args, **kwargs)
        # assumes that neither the cond_stage nor the low_scale_model contain trainable params
        assert not self.cond_stage_trainable
        self.instantiate_low_stage(low_scale_config)
        self.low_scale_key = low_scale_key

    def instantiate_low_stage(self, config):
        model = instantiate_from_config(config)
        self.low_scale_model = model.eval()
        self.low_scale_model.train = disabled_train
        for param in self.low_scale_model.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def get_input(self, batch, k, cond_key=None, bs=None, log_mode=False):
        if not log_mode:
            z, c = super().get_input(batch, k, force_c_encode=True, bs=bs)
        else:
            z, c, x, xrec, xc = super().get_input(batch, self.first_stage_key, return_first_stage_outputs=True,
                                                  force_c_encode=True, return_original_cond=True, bs=bs)
        x_low = batch[self.low_scale_key][:bs]
        x_low = rearrange(x_low, 'b h w c -> b c h w')
        x_low = x_low.to(memory_format=torch.contiguous_format).float()
        zx, noise_level = self.low_scale_model(x_low)
        all_conds = {"c_concat": [zx], "c_crossattn": [c], "c_adm": noise_level}
        #import pudb; pu.db
        if log_mode:
            # TODO: maybe disable if too expensive
            interpretability = False
            if interpretability:
                zx = zx[:, :, ::2, ::2]
            x_low_rec = self.low_scale_model.decode(zx)
            return z, all_conds, x, xrec, xc, x_low, x_low_rec, noise_level
        return z, all_conds

    @torch.no_grad()
    def log_images(self, batch, N=8, n_row=4, sample=True, ddim_steps=200, ddim_eta=1., return_keys=None,
                   plot_denoise_rows=False, plot_progressive_rows=True, plot_diffusion_rows=True,
                   unconditional_guidance_scale=1., unconditional_guidance_label=None, use_ema_scope=True,
                   **kwargs):
        ema_scope = self.ema_scope if use_ema_scope else nullcontext
        use_ddim = ddim_steps is not None

        log = dict()
        z, c, x, xrec, xc, x_low, x_low_rec, noise_level = self.get_input(batch, self.first_stage_key, bs=N,
                                                                          log_mode=True)
        N = min(x.shape[0], N)
        n_row = min(x.shape[0], n_row)
        log["inputs"] = x
        log["reconstruction"] = xrec
        log["x_lr"] = x_low
        log[f"x_lr_rec_@noise_levels{'-'.join(map(lambda x: str(x), list(noise_level.cpu().numpy())))}"] = x_low_rec
        if self.model.conditioning_key is not None:
            if hasattr(self.cond_stage_model, "decode"):
                xc = self.cond_stage_model.decode(c)
                log["conditioning"] = xc
            elif self.cond_stage_key in ["caption", "txt"]:
                xc = log_txt_as_img((x.shape[2], x.shape[3]), batch[self.cond_stage_key], size=x.shape[2]//25)
                log["conditioning"] = xc
            elif self.cond_stage_key == 'class_label':
                xc = log_txt_as_img((x.shape[2], x.shape[3]), batch["human_label"], size=x.shape[2]//25)
                log['conditioning'] = xc
            elif isimage(xc):
                log["conditioning"] = xc
            if ismap(xc):
                log["original_conditioning"] = self.to_rgb(xc)

        if plot_diffusion_rows:
            # get diffusion row
            diffusion_row = list()
            z_start = z[:n_row]
            for t in range(self.num_timesteps):
                if t % self.log_every_t == 0 or t == self.num_timesteps - 1:
                    t = repeat(torch.tensor([t]), '1 -> b', b=n_row)
                    t = t.to(self.device).long()
                    noise = torch.randn_like(z_start)
                    z_noisy = self.q_sample(x_start=z_start, t=t, noise=noise)
                    diffusion_row.append(self.decode_first_stage(z_noisy))

            diffusion_row = torch.stack(diffusion_row)  # n_log_step, n_row, C, H, W
            diffusion_grid = rearrange(diffusion_row, 'n b c h w -> b n c h w')
            diffusion_grid = rearrange(diffusion_grid, 'b n c h w -> (b n) c h w')
            diffusion_grid = make_grid(diffusion_grid, nrow=diffusion_row.shape[0])
            log["diffusion_row"] = diffusion_grid

        if sample:
            # get denoise row
            with ema_scope("Sampling"):
                samples, z_denoise_row = self.sample_log(cond=c, batch_size=N, ddim=use_ddim,
                                                         ddim_steps=ddim_steps, eta=ddim_eta)
                # samples, z_denoise_row = self.sample(cond=c, batch_size=N, return_intermediates=True)
            x_samples = self.decode_first_stage(samples)
            log["samples"] = x_samples
            if plot_denoise_rows:
                denoise_grid = self._get_denoise_row_from_list(z_denoise_row)
                log["denoise_row"] = denoise_grid

        if unconditional_guidance_scale > 1.0:
            uc_tmp = self.get_unconditional_conditioning(N, unconditional_guidance_label)
            # TODO explore better "unconditional" choices for the other keys
            # maybe guide away from empty text label and highest noise level and maximally degraded zx?
            uc = dict()
            for k in c:
                if k == "c_crossattn":
                    assert isinstance(c[k], list) and len(c[k]) == 1
                    uc[k] = [uc_tmp]
                elif k == "c_adm":  # todo: only run with text-based guidance?
                    assert isinstance(c[k], torch.Tensor)
                    uc[k] = torch.ones_like(c[k]) * self.low_scale_model.max_noise_level
                elif isinstance(c[k], list):
                    uc[k] = [c[k][i] for i in range(len(c[k]))]
                else:
                    uc[k] = c[k]

            with ema_scope("Sampling with classifier-free guidance"):
                samples_cfg, _ = self.sample_log(cond=c, batch_size=N, ddim=use_ddim,
                                                 ddim_steps=ddim_steps, eta=ddim_eta,
                                                 unconditional_guidance_scale=unconditional_guidance_scale,
                                                 unconditional_conditioning=uc,
                                                 )
                x_samples_cfg = self.decode_first_stage(samples_cfg)
                log[f"samples_cfg_scale_{unconditional_guidance_scale:.2f}"] = x_samples_cfg

        if plot_progressive_rows:
            with ema_scope("Plotting Progressives"):
                img, progressives = self.progressive_denoising(c,
                                                               shape=(self.channels, self.image_size, self.image_size),
                                                               batch_size=N)
            prog_row = self._get_denoise_row_from_list(progressives, desc="Progressive Generation")
            log["progressive_row"] = prog_row

        return log


class LatentInpaintDiffusion(LatentDiffusion):
    """
    can either run as pure inpainting model (only concat mode) or with mixed conditionings,
    e.g. mask as concat and text via cross-attn.
    To disable finetuning mode, set finetune_keys to None
     """
    def __init__(self,
                 finetune_keys=("model.diffusion_model.input_blocks.0.0.weight",
                                "model_ema.diffusion_modelinput_blocks00weight"
                                ),
                 concat_keys=("mask", "masked_image"),
                 masked_image_key="masked_image",
                 keep_finetune_dims=4,  # if model was trained without concat mode before and we would like to keep these channels
                 c_concat_log_start=None, # to log reconstruction of c_concat codes
                 c_concat_log_end=None,
                 *args, **kwargs
                 ):
        ckpt_path = kwargs.pop("ckpt_path", None)
        ignore_keys = kwargs.pop("ignore_keys", list())
        super().__init__(*args, **kwargs)
        self.masked_image_key = masked_image_key
        assert self.masked_image_key in concat_keys
        self.finetune_keys = finetune_keys
        self.concat_keys = concat_keys
        self.keep_dims = keep_finetune_dims
        self.c_concat_log_start = c_concat_log_start
        self.c_concat_log_end = c_concat_log_end
        if exists(self.finetune_keys): assert exists(ckpt_path), 'can only finetune from a given checkpoint'
        if exists(ckpt_path):
            self.init_from_ckpt(ckpt_path, ignore_keys)

    def init_from_ckpt(self, path, ignore_keys=list(), only_model=False):
        sd = torch.load(path, map_location="cpu", weights_only=False)
        if "state_dict" in list(sd.keys()):
            sd = sd["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del sd[k]

            # make it explicit, finetune by including extra input channels
            if exists(self.finetune_keys) and k in self.finetune_keys:
                new_entry = None
                for name, param in self.named_parameters():
                    if name in self.finetune_keys:
                        print(f"modifying key '{name}' and keeping its original {self.keep_dims} (channels) dimensions only")
                        new_entry = torch.zeros_like(param)  # zero init
                assert exists(new_entry), 'did not find matching parameter to modify'
                new_entry[:, :self.keep_dims, ...] = sd[k]
                sd[k] = new_entry

        missing, unexpected = self.load_state_dict(sd, strict=False) if not only_model else self.model.load_state_dict(sd, strict=False)
        print(f"Restored from {path} with {len(missing)} missing and {len(unexpected)} unexpected keys")
        if len(missing) > 0:
            print(f"Missing Keys: {missing}")
        if len(unexpected) > 0:
            print(f"Unexpected Keys: {unexpected}")

    @torch.no_grad()
    def get_input(self, batch, k, cond_key=None, bs=None, return_first_stage_outputs=False):
        # note: restricted to non-trainable encoders currently
        assert not self.cond_stage_trainable, 'trainable cond stages not yet supported for inpainting'
        z, c, x, xrec, xc = super().get_input(batch, self.first_stage_key, return_first_stage_outputs=True,
                                              force_c_encode=True, return_original_cond=True, bs=bs)

        assert exists(self.concat_keys)
        c_cat = list()
        for ck in self.concat_keys:
            cc = rearrange(batch[ck], 'b h w c -> b c h w').to(memory_format=torch.contiguous_format).float()
            if bs is not None:
                cc = cc[:bs]
                cc = cc.to(self.device)
            bchw = z.shape
            if ck != self.masked_image_key:
                cc = torch.nn.functional.interpolate(cc, size=bchw[-2:])
            else:
                cc = self.get_first_stage_encoding(self.encode_first_stage(cc))
            c_cat.append(cc)
        c_cat = torch.cat(c_cat, dim=1)
        all_conds = {"c_concat": [c_cat], "c_crossattn": [c]}
        if return_first_stage_outputs:
            return z, all_conds, x, xrec, xc
        return z, all_conds

    @torch.no_grad()
    def log_images(self, batch, N=8, n_row=4, sample=True, ddim_steps=200, ddim_eta=1., return_keys=None,
                   quantize_denoised=True, inpaint=True, plot_denoise_rows=False, plot_progressive_rows=True,
                   plot_diffusion_rows=True, unconditional_guidance_scale=1., unconditional_guidance_label=None,
                   use_ema_scope=True,
                   **kwargs):
        ema_scope = self.ema_scope if use_ema_scope else nullcontext
        use_ddim = ddim_steps is not None

        log = dict()
        z, c, x, xrec, xc = self.get_input(batch, self.first_stage_key, bs=N, return_first_stage_outputs=True)
        c_cat, c = c["c_concat"][0], c["c_crossattn"][0]
        N = min(x.shape[0], N)
        n_row = min(x.shape[0], n_row)
        log["inputs"] = x
        log["reconstruction"] = xrec
        if self.model.conditioning_key is not None:
            if hasattr(self.cond_stage_model, "decode"):
                xc = self.cond_stage_model.decode(c)
                log["conditioning"] = xc
            elif self.cond_stage_key in ["caption", "txt"]:
                xc = log_txt_as_img((x.shape[2], x.shape[3]), batch[self.cond_stage_key], size=x.shape[2] // 25)
                log["conditioning"] = xc
            elif self.cond_stage_key == 'class_label':
                xc = log_txt_as_img((x.shape[2], x.shape[3]), batch["human_label"], size=x.shape[2] // 25)
                log['conditioning'] = xc
            elif isimage(xc):
                log["conditioning"] = xc
            if ismap(xc):
                log["original_conditioning"] = self.to_rgb(xc)

        if not (self.c_concat_log_start is None and self.c_concat_log_end is None):
            log["c_concat_decoded"] = self.decode_first_stage(c_cat[:,self.c_concat_log_start:self.c_concat_log_end])

        if plot_diffusion_rows:
            # get diffusion row
            diffusion_row = list()
            z_start = z[:n_row]
            for t in range(self.num_timesteps):
                if t % self.log_every_t == 0 or t == self.num_timesteps - 1:
                    t = repeat(torch.tensor([t]), '1 -> b', b=n_row)
                    t = t.to(self.device).long()
                    noise = torch.randn_like(z_start)
                    z_noisy = self.q_sample(x_start=z_start, t=t, noise=noise)
                    diffusion_row.append(self.decode_first_stage(z_noisy))

            diffusion_row = torch.stack(diffusion_row)  # n_log_step, n_row, C, H, W
            diffusion_grid = rearrange(diffusion_row, 'n b c h w -> b n c h w')
            diffusion_grid = rearrange(diffusion_grid, 'b n c h w -> (b n) c h w')
            diffusion_grid = make_grid(diffusion_grid, nrow=diffusion_row.shape[0])
            log["diffusion_row"] = diffusion_grid

        if sample:
            # get denoise row
            with ema_scope("Sampling"):
                samples, z_denoise_row = self.sample_log(cond={"c_concat": [c_cat], "c_crossattn": [c]},
                                                         batch_size=N, ddim=use_ddim,
                                                         ddim_steps=ddim_steps, eta=ddim_eta)
                # samples, z_denoise_row = self.sample(cond=c, batch_size=N, return_intermediates=True)
            x_samples = self.decode_first_stage(samples)
            log["samples"] = x_samples
            if plot_denoise_rows:
                denoise_grid = self._get_denoise_row_from_list(z_denoise_row)
                log["denoise_row"] = denoise_grid

        if unconditional_guidance_scale > 1.0:
            uc_cross = self.get_unconditional_conditioning(N, unconditional_guidance_label)
            uc_cat = c_cat
            uc_full = {"c_concat": [uc_cat], "c_crossattn": [uc_cross]}
            with ema_scope("Sampling with classifier-free guidance"):
                samples_cfg, _ = self.sample_log(cond={"c_concat": [c_cat], "c_crossattn": [c]},
                                                 batch_size=N, ddim=use_ddim,
                                                 ddim_steps=ddim_steps, eta=ddim_eta,
                                                 unconditional_guidance_scale=unconditional_guidance_scale,
                                                 unconditional_conditioning=uc_full,
                                                 )
                x_samples_cfg = self.decode_first_stage(samples_cfg)
                log[f"samples_cfg_scale_{unconditional_guidance_scale:.2f}"] = x_samples_cfg

        log["masked_image"] = rearrange(batch["masked_image"],
                                        'b h w c -> b c h w').to(memory_format=torch.contiguous_format).float()
        return log


class Layout2ImgDiffusion(LatentDiffusion):
    # TODO: move all layout-specific hacks to this class
    def __init__(self, cond_stage_key, *args, **kwargs):
        assert cond_stage_key == 'coordinates_bbox', 'Layout2ImgDiffusion only for cond_stage_key="coordinates_bbox"'
        super().__init__(cond_stage_key=cond_stage_key, *args, **kwargs)

    def log_images(self, batch, N=8, *args, **kwargs):
        logs = super().log_images(batch=batch, N=N, *args, **kwargs)

        key = 'train' if self.training else 'validation'
        dset = self.trainer.datamodule.datasets[key]
        mapper = dset.conditional_builders[self.cond_stage_key]

        bbox_imgs = []
        map_fn = lambda catno: dset.get_textual_label(dset.get_category_id(catno))
        for tknzd_bbox in batch[self.cond_stage_key][:N]:
            bboximg = mapper.plot(tknzd_bbox.detach().cpu(), map_fn, (256, 256))
            bbox_imgs.append(bboximg)

        cond_img = torch.stack(bbox_imgs, dim=0)
        logs['bbox_image'] = cond_img
        return logs


class SimpleUpscaleDiffusion(LatentDiffusion):
    def __init__(self, *args, low_scale_key="LR", **kwargs):
        super().__init__(*args, **kwargs)
        # assumes that neither the cond_stage nor the low_scale_model contain trainable params
        assert not self.cond_stage_trainable
        self.low_scale_key = low_scale_key

    @torch.no_grad()
    def get_input(self, batch, k, cond_key=None, bs=None, log_mode=False):
        if not log_mode:
            z, c = super().get_input(batch, k, force_c_encode=True, bs=bs)
        else:
            z, c, x, xrec, xc = super().get_input(batch, self.first_stage_key, return_first_stage_outputs=True,
                                                  force_c_encode=True, return_original_cond=True, bs=bs)
        x_low = batch[self.low_scale_key][:bs]
        x_low = rearrange(x_low, 'b h w c -> b c h w')
        x_low = x_low.to(memory_format=torch.contiguous_format).float()

        encoder_posterior = self.encode_first_stage(x_low)
        zx = self.get_first_stage_encoding(encoder_posterior).detach()
        all_conds = {"c_concat": [zx], "c_crossattn": [c]}

        if log_mode:
            # TODO: maybe disable if too expensive
            interpretability = False
            if interpretability:
                zx = zx[:, :, ::2, ::2]
            return z, all_conds, x, xrec, xc, x_low
        return z, all_conds

    @torch.no_grad()
    def log_images(self, batch, N=8, n_row=4, sample=True, ddim_steps=200, ddim_eta=1., return_keys=None,
                   plot_denoise_rows=False, plot_progressive_rows=True, plot_diffusion_rows=True,
                   unconditional_guidance_scale=1., unconditional_guidance_label=None, use_ema_scope=True,
                   **kwargs):
        ema_scope = self.ema_scope if use_ema_scope else nullcontext
        use_ddim = ddim_steps is not None

        log = dict()
        z, c, x, xrec, xc, x_low = self.get_input(batch, self.first_stage_key, bs=N, log_mode=True)
        N = min(x.shape[0], N)
        n_row = min(x.shape[0], n_row)
        log["inputs"] = x
        log["reconstruction"] = xrec
        log["x_lr"] = x_low

        if self.model.conditioning_key is not None:
            if hasattr(self.cond_stage_model, "decode"):
                xc = self.cond_stage_model.decode(c)
                log["conditioning"] = xc
            elif self.cond_stage_key in ["caption", "txt"]:
                xc = log_txt_as_img((x.shape[2], x.shape[3]), batch[self.cond_stage_key], size=x.shape[2]//25)
                log["conditioning"] = xc
            elif self.cond_stage_key == 'class_label':
                xc = log_txt_as_img((x.shape[2], x.shape[3]), batch["human_label"], size=x.shape[2]//25)
                log['conditioning'] = xc
            elif isimage(xc):
                log["conditioning"] = xc
            if ismap(xc):
                log["original_conditioning"] = self.to_rgb(xc)

        if sample:
            # get denoise row
            with ema_scope("Sampling"):
                samples, z_denoise_row = self.sample_log(cond=c, batch_size=N, ddim=use_ddim,
                                                         ddim_steps=ddim_steps, eta=ddim_eta)
                # samples, z_denoise_row = self.sample(cond=c, batch_size=N, return_intermediates=True)
            x_samples = self.decode_first_stage(samples)
            log["samples"] = x_samples

        if unconditional_guidance_scale > 1.0:
            uc_tmp = self.get_unconditional_conditioning(N, unconditional_guidance_label)
            uc = dict()
            for k in c:
                if k == "c_crossattn":
                    assert isinstance(c[k], list) and len(c[k]) == 1
                    uc[k] = [uc_tmp]
                elif isinstance(c[k], list):
                    uc[k] = [c[k][i] for i in range(len(c[k]))]
                else:
                    uc[k] = c[k]

            with ema_scope("Sampling with classifier-free guidance"):
                samples_cfg, _ = self.sample_log(cond=c, batch_size=N, ddim=use_ddim,
                                                 ddim_steps=ddim_steps, eta=ddim_eta,
                                                 unconditional_guidance_scale=unconditional_guidance_scale,
                                                 unconditional_conditioning=uc,
                                                 )
                x_samples_cfg = self.decode_first_stage(samples_cfg)
                log[f"samples_cfg_scale_{unconditional_guidance_scale:.2f}"] = x_samples_cfg
        return log

class MultiCatFrameDiffusion(LatentDiffusion):
    def __init__(self, *args, low_scale_key="LR", **kwargs):
        super().__init__(*args, **kwargs)
        # assumes that neither the cond_stage nor the low_scale_model contain trainable params
        assert not self.cond_stage_trainable
        self.low_scale_key = low_scale_key

    @torch.no_grad()
    def get_input(self, batch, k, cond_key=None, bs=None, log_mode=False):
        n = 2
        if not log_mode:
            z, c = super().get_input(batch, k, force_c_encode=True, bs=bs)
        else:
            z, c, x, xrec, xc = super().get_input(batch, self.first_stage_key, return_first_stage_outputs=True,
                                                  force_c_encode=True, return_original_cond=True, bs=bs)
        cat_conds = batch[self.low_scale_key][:bs]
        cats = []
        for i in range(n):
            x_low = cat_conds[:,:,:,3*i:3*(i+1)]
            x_low = rearrange(x_low, 'b h w c -> b c h w')
            x_low = x_low.to(memory_format=torch.contiguous_format).float()
            encoder_posterior = self.encode_first_stage(x_low)
            zx = self.get_first_stage_encoding(encoder_posterior).detach()
            cats.append(zx)

        all_conds = {"c_concat": [torch.cat(cats, dim=1)], "c_crossattn": [c]}

        if log_mode:
            # TODO: maybe disable if too expensive
            interpretability = False
            if interpretability:
                zx = zx[:, :, ::2, ::2]
            return z, all_conds, x, xrec, xc, x_low
        return z, all_conds

    @torch.no_grad()
    def log_images(self, batch, N=8, n_row=4, sample=True, ddim_steps=200, ddim_eta=1., return_keys=None,
                   plot_denoise_rows=False, plot_progressive_rows=True, plot_diffusion_rows=True,
                   unconditional_guidance_scale=1., unconditional_guidance_label=None, use_ema_scope=True,
                   **kwargs):
        ema_scope = self.ema_scope if use_ema_scope else nullcontext
        use_ddim = ddim_steps is not None

        log = dict()
        z, c, x, xrec, xc, x_low = self.get_input(batch, self.first_stage_key, bs=N, log_mode=True)
        N = min(x.shape[0], N)
        n_row = min(x.shape[0], n_row)
        log["inputs"] = x
        log["reconstruction"] = xrec
        log["x_lr"] = x_low

        if self.model.conditioning_key is not None:
            if hasattr(self.cond_stage_model, "decode"):
                xc = self.cond_stage_model.decode(c)
                log["conditioning"] = xc
            elif self.cond_stage_key in ["caption", "txt"]:
                xc = log_txt_as_img((x.shape[2], x.shape[3]), batch[self.cond_stage_key], size=x.shape[2]//25)
                log["conditioning"] = xc
            elif self.cond_stage_key == 'class_label':
                xc = log_txt_as_img((x.shape[2], x.shape[3]), batch["human_label"], size=x.shape[2]//25)
                log['conditioning'] = xc
            elif isimage(xc):
                log["conditioning"] = xc
            if ismap(xc):
                log["original_conditioning"] = self.to_rgb(xc)

        if sample:
            # get denoise row
            with ema_scope("Sampling"):
                samples, z_denoise_row = self.sample_log(cond=c, batch_size=N, ddim=use_ddim,
                                                         ddim_steps=ddim_steps, eta=ddim_eta)
                # samples, z_denoise_row = self.sample(cond=c, batch_size=N, return_intermediates=True)
            x_samples = self.decode_first_stage(samples)
            log["samples"] = x_samples

        if unconditional_guidance_scale > 1.0:
            uc_tmp = self.get_unconditional_conditioning(N, unconditional_guidance_label)
            uc = dict()
            for k in c:
                if k == "c_crossattn":
                    assert isinstance(c[k], list) and len(c[k]) == 1
                    uc[k] = [uc_tmp]
                elif isinstance(c[k], list):
                    uc[k] = [c[k][i] for i in range(len(c[k]))]
                else:
                    uc[k] = c[k]

            with ema_scope("Sampling with classifier-free guidance"):
                samples_cfg, _ = self.sample_log(cond=c, batch_size=N, ddim=use_ddim,
                                                 ddim_steps=ddim_steps, eta=ddim_eta,
                                                 unconditional_guidance_scale=unconditional_guidance_scale,
                                                 unconditional_conditioning=uc,
                                                 )
                x_samples_cfg = self.decode_first_stage(samples_cfg)
                log[f"samples_cfg_scale_{unconditional_guidance_scale:.2f}"] = x_samples_cfg
        return log


# ============================================================================
# Disentangled amodal completion — extends LatentDiffusion
# ============================================================================

# Process-global cache for the frozen exp2 checkpoint used by the
# segmentation_unet_geom_source="predicted_bplus" variant. Kept out of self so
# it can never leak into a checkpoint's state_dict, mirroring
# experiment1_oracle._load_pred_oracle_model.
_PRED_BPLUS_CACHE = {}


def _load_pred_bplus_model(ckpt_path: str, device: str):
    key = (ckpt_path, device)
    if key not in _PRED_BPLUS_CACHE:
        # Imported lazily: experiment2_geometry pulls in the DA3 stack, and
        # nothing else in ddpm.py needs it.
        from ldm.models.experiment2_geometry import Experiment2GeometryModule

        model = Experiment2GeometryModule.load_from_checkpoint(ckpt_path, map_location="cpu")
        model = model.to(device=torch.device(device)).eval()
        for param in model.parameters():
            param.requires_grad_(False)
        _PRED_BPLUS_CACHE[key] = model
    return _PRED_BPLUS_CACHE[key]


class DisentangledLatentDiffusion(LatentDiffusion):
    """
    Extends LatentDiffusion with:
      - 5-channel joint latent  z = [z_r (4ch), z_sigma (1ch)]
      - DisentangledHead in UNet (sigma-head + r-head with FiLM)
      - sigma self-conditioning (50% per step)
      - Disentangled loss: L = L_rgb + lambda1*L_shape_eps + lambda2*w_t*L_shape_aux

    Key invariant: c_concat has shape [B, 9, h, w] (8 from parent + 1 sigma_sc).
    DiffusionWrapper prepends z_t (5ch) giving 14ch UNet input total.

    Channel layout:
        z            [B, 5, h, w]  = cat(z_r[4], z_sigma[1])
        c_concat     [B, 9, h, w]  = cat(E_occ[4], E_vis[4], sigma_sc[1])
        UNet input   [B,14, h, w]  = cat(z_t[5], c_concat[9])
    """

    def __init__(
        self,
        lambda1: float = 1.0,
        lambda2: float = 0.5,
        sigma_repr: str = "binary",
        sigma_scale: float = 1.0,
        # Normaliser for sigma_repr="sdf-clip", in pixels at the sigma
        # resolution. "sdf" divides by the image height instead, which makes
        # the field's slope 1/H per pixel: on a 256px input that is 0.004, so a
        # small error on the predicted channel moves the zero crossing by many
        # pixels. Measured on COCOA (tools/check_sigma_representation.py), at
        # channel noise 0.1x the channel's own std, the readout holds 0.892 IoU
        # under "sdf-clip" and 0.680 under "sdf". Smaller lambda is steeper and
        # more robust; 8 beat 16/24/32 at every noise level tested.
        sigma_sdf_lambda: float = 8.0,
        # Ablation: run as a plain 4-channel RGB-latent model with no shape
        # branch, i.e. the original pix2gestalt formulation. The joint latent
        # drops z_sigma (5ch -> 4ch) and c_concat drops the sigma
        # self-conditioning slot (9ch -> 8ch), so the UNet becomes
        # in=12/out=4 and a stock pix2gestalt checkpoint loads directly. Used
        # to attach the same segmentation UNet to an un-disentangled Stage-1
        # and isolate what the shape branch contributes to the latent.
        # Requires mask_only_loss with a latent-first/completion-first
        # segmentation UNet (there is no sigma channel to supervise).
        disable_sigma_branch: bool = False,
        # DA3 geometry integration ─────────────────────────────────────────
        use_da3_concat: bool = False,           # Path 1: DA3 → c_concat (8→12 ch base)
        use_da3_sigma_head: bool = False,       # Path 2: DA3 → DisentangledHead σ-head
        geom_stage_config: dict = None,         # DA3FeatureAdapter config (required if use_da3_concat)
        da3_model_dir: str = "depth-anything/DA3MONO-LARGE",
        da3_feat_layer: int = 17,
        da3_process_res: int = 256,
        da3_online_batch_size: int = 4,
        # Geometry backbone selector: "da3" (default) | "dav2". Both are ViT-L
        # with 1024-ch features, so every downstream consumer (geom adapter,
        # σ-head, seg-UNet fuse) is agnostic; the cond key stays "da3_feat"
        # for plumbing compatibility.
        geom_encoder: str = "da3",
        dav2_model_id: str = "depth-anything/Depth-Anything-V2-Large-hf",
        dav2_feat_layer: int = 17,
        dav2_input_res: int = 518,
        da3_zero_uncond_geom: bool = True,      # Kept for old configs; Path 1 geom is always zeroed in CFG uncond.
        geom_adapter_lr_mult: float = 1.0,
        lora_enabled: bool = False,
        lora_rank: int = 0,
        lora_alpha: float = 4.0,   # aligned to pix2gestalt_cocoaeval_copy's default (was 1.0)
        lora_dropout: float = 0.0,
        mask_only_loss: bool = False,
        # σ-mask training (segmentation-UNet-free): the mask-only loss is read
        # directly off the one-step denoised σ channel, so the trainables are
        # the LoRA adapters + the DisentangledHead σ branch (+ da3_proj when
        # use_da3_sigma_head). Requires mask_only_loss=True and
        # segmentation_unet_enabled=False.
        sigma_mask_loss: bool = False,
        # BCE logits = upsampled σ̂₀ / temperature. SDF-valued σ (sigma_repr
        # "sdf", scale 4) has small magnitudes near the boundary; the
        # temperature sharpens sigmoid without changing the sign, so the
        # eval-time sigmoid(σ)>0.5 readout stays consistent.
        sigma_mask_temperature: float = 0.25,
        # "Scheme a" (stage-1): reweight the L_shape_aux BCE with a soft band
        # around the far amodal contour inside the invisible region
        # (∂Ma ∩ invisible) — attacks under-prediction of the expansion range.
        # weight map = 1 + weight * exp(-dist/tau); 0 disables.
        sigma_aux_boundary_weight: float = 0.0,
        sigma_aux_boundary_tau: float = 4.0,
        # "Scheme b" (stage-1): auxiliary occlusion-band coordinate field
        # r = d(Mv) / (d(Mv) + d(bg)) supervised on the invisible band (0 at
        # the visible boundary, 1 at the far amodal contour). Requires
        # unet_config.params.band_coord_enabled=true (adds the head).
        band_coord_enabled: bool = False,
        band_coord_loss_weight: float = 0.5,
        band_coord_far_weight: float = 2.0,   # pixel weight = 1 + far_weight * r
        # Lightweight full-resolution decoder for the σ-mask readout: refines
        # the bilinearly upsampled σ logits at pixel resolution, guided by the
        # occluded input RGB and the visible mask (SigmaHRHead, ~0.7M params).
        # Residual + zero-init, so warm start equals the plain readout.
        # Requires sigma_mask_loss=True.
        sigma_hr_head_enabled: bool = False,
        sigma_hr_head_channels: int = 32,
        # Anchor weight for the coarse (pre-refinement) BCE+dice: keeps the σ
        # latent channel itself mask-shaped so the raw sigmoid(σ) readout and
        # the self-conditioning semantics stay intact. 0 disables.
        sigma_hr_coarse_weight: float = 0.3,
        segmentation_unet_enabled: bool = False,
        # latent-first extras:
        #   include_sigma — feed the joint latent's sigma channel (5ch input).
        #     The one-step x̂0 sigma at low t is nearly the GT mask, so the
        #     sigma channel is dropped per-sample during training with
        #     probability sigma_dropout to block the copy shortcut.
        #   arch — "unet" (RGBSegmentationUNet on the x8-upsampled latent) or
        #     "latent_decoder" (decoder-only LatentMaskDecoder on the raw
        #     latent; no geom/causal/b+ support).
        segmentation_unet_include_sigma: bool = False,
        # Append the binary visible mask as a seg-UNet input channel.
        #
        # Without it (and with causal mode off) the decoder sees only the
        # completed-object latent: it cannot tell which pixels were observed
        # from which were inferred, even though its headline metric,
        # invisible mIoU, is defined on exactly that difference. Experiment 1's
        # U-Net always receives Mv. Mutually exclusive with causal mode, which
        # already concatenates Mv itself.
        segmentation_unet_include_mv: bool = False,
        # DDIM-latent ablation: also expose the observed/occluded RGB latent
        # E_occ=VAE(x_occ) to the segmentation UNet.  The frozen diffusion
        # already computes E_occ as the first four c_concat channels, so this
        # adds no VAE pass and changes only the SegUNet input contract:
        # [sampled RGB(4), sigma(1), E_occ(4), Mv(1), optional b+/geometry].
        segmentation_unet_include_z_occ: bool = False,
        # What the segmentation UNet predicts. "amodal" preserves every
        # existing experiment. The opt-in "invisible" mode predicts only
        # Ma\Mv and reconstructs the final amodal mask as Mv union prediction.
        segmentation_unet_target_mode: str = "amodal",
        # Fully-visible instances are useful negative examples, but otherwise
        # dominate a residual-mask batch. Applied only in invisible mode.
        segmentation_unet_invisible_empty_weight: float = 0.25,
        # Independent one-channel predicted-b+ stem input. This is separate
        # from the legacy geometry-source plumbing so champion runs can keep
        # all DA3 mid/up fusion disabled while old predicted-b+ checkpoints
        # retain their original contract.
        segmentation_unet_pred_bplus_input: bool = False,
        # What fills that one stem channel. The channel count, the stem, the
        # SegUNet parameter count and the frozen Stage-1 teacher are identical
        # across the options — only the information carried by the channel
        # changes, which is the whole point of the comparison.
        #   "predicted_bplus" — the frozen exp2 head's b+ probability map
        #     (champion recipe; requires pred_bplus_ckpt).
        #   "da3_depth"       — DA3's scalar pseudo-depth map, normalised
        #     per sample. This is Diffusion-VAS's geometry interface: a depth
        #     map handed straight to the mask decoder, with no task-specific
        #     distillation in between. It closes the ablation grid — the
        #     descriptor-vs-feature comparison is measured on exp2's b+ F1 and
        #     the feature-vs-b+ comparison on Stage-2 mIoU, so without this
        #     cell "depth < feature < predicted b+" is a transitive inference
        #     across two different rulers rather than one measurement, and it
        #     never tests prior work's actual depth-channel conditioning.
        segmentation_unet_stem_geom_source: str = "predicted_bplus",
        # Normalisation for segmentation_unet_stem_geom_source="da3_depth".
        #   "minmax" — per-sample (d - min) / (max - min) into [0, 1]. Matches
        #     Diffusion-VAS (convert_rgb_to_depth2) and puts the channel on the
        #     same [0, 1] scale as the sigmoid b+ map it replaces, so the stem
        #     sees an unchanged input range.
        #   "robust" — per-sample (d - median) / MAD, clamped to +/-5 and
        #     rescaled to [-1, 1]. Identical to the depth channel of exp2's
        #     _depth_descriptor, for the reviewer who asks whether min/max
        #     outliers, not depth itself, cost the depth arm its accuracy.
        segmentation_unet_stem_depth_norm: str = "minmax",
        segmentation_unet_sigma_dropout: float = 0.5,
        segmentation_unet_arch: str = "unet",
        # Ablation switch: what the segmentation UNet segments.
        #   "completion-first" — one-step denoised x0, VAE-decoded RGB (default)
        #   "seg-first"        — occluded input RGB directly (no diffusion, no decode)
        #   "latent-first"     — one-step denoised x0 RGB latent (4ch), 8x upsampled,
        #                        fed to the seg UNet without VAE decoding
        #   "ddim-latent"      — frozen diffusion, full DDIM sample (5ch), then
        #                        feed RGB latent + sigma + Mv to the seg UNet
        segmentation_unet_input_mode: str = "completion-first",
        segmentation_unet_ddim_steps: int = 10,
        segmentation_unet_ddim_eta: float = 0.0,
        segmentation_unet_ddim_guidance_scale: float = 3.0,
        segmentation_unet_ddim_use_loaded_ema: bool = True,
        # Controlled no-completion baseline. Keep the DDIM-latent SegUNet
        # contract (and therefore exactly the same stem/parameter count), but
        # replace sampled RGB+sigma slots with zeros and skip the teacher.
        segmentation_unet_disable_completion_prior: bool = False,
        segmentation_unet_base_channels: int = 64,
        segmentation_unet_loss_weight: float = 1.0,
        segmentation_unet_dice_weight: float = 1.0,
        segmentation_unet_bce_pos_weight: float = 1.0,
        segmentation_unet_adaptive_pos_weight: bool = False,
        segmentation_unet_pos_weight_max: float = 20.0,
        # BCE label smoothing: targets become [eps, 1-eps] for the BCE term only
        # (dice keeps hard targets). Counters over-confidence on train pixels.
        segmentation_unet_bce_label_smoothing: float = 0.0,
        # Down-weight total_mask_loss by alpha_bar_t (mean over the batch),
        # mirroring the w_t=alpha_bar_t weighting disentangled_loss already
        # applies to L_shape_aux (see p_losses docstring). x0_pred is a
        # single-step reconstruction, so at high t (heavy noise) it — and
        # any include_sigma channel derived from it — is a poor estimate;
        # unweighted, the seg UNet's mask_loss trains equally hard on those
        # unreliable batches as on the near-exact low-t ones. Off by default
        # (byte-identical to existing behaviour/checkpoints).
        segmentation_unet_mask_loss_time_weighted: bool = False,
        segmentation_unet_mask_loss_time_weight_power: float = 1.0,
        # AdamW weight decay for the mask_only_loss optimizer (torch default 0.01).
        optimizer_weight_decay: float = 0.01,
        segmentation_unet_geom_enabled: bool = False,
        segmentation_unet_geom_in_channels: int = 1024,
        # What geometry gets injected into the segmentation UNet.
        #   "da3"             — DA3's raw 1024-d feature (default, unchanged).
        #   "predicted_bplus" — a 1-channel positive-boundary probability map
        #     that a frozen exp2 checkpoint predicts from DA3. Experiment 1
        #     found injecting exp2's *predictions* outperforms injecting the raw
        #     feature (OccIoU 0.723 vs 0.689), so this exposes that as a
        #     pipeline option. Set segmentation_unet_geom_in_channels=1 with it.
        # Lower bound on the diffusion timestep sampled during mask-only
        # adaptation. 0 keeps the inherited uniform sampling over all steps.
        #
        # Under mask_only_loss the diffusion losses are never computed, but z_0
        # is still used to build z_t, and the segmentation UNet reads the
        # one-step estimate x0_pred. On COCO-A there is no whole-object
        # appearance target, so image_target is the occluded image itself: at
        # small t, x_noisy is close to that occluded latent and x0_pred largely
        # reproduces it, which is not what the decoder sees at inference, where
        # the reverse chain starts from pure noise and produces a completion.
        # Raising the lower bound keeps x0_pred dominated by the model's own
        # completion prior instead of by the leaked occluded appearance.
        mask_adapt_t_min: int = 0,
        segmentation_unet_geom_source: str = "da3",
        # Feed the geometry as extra seg-UNet *input channels* at full
        # resolution, instead of (or as well as) fusing it at mid/up3.
        #
        # This is how Experiment 1 injects b+: its stem is ResidualBlock(6, c1)
        # = RGB(3) + Mv(1) + b+ slot(1) + bfar slot(1), and pred_both runs with
        # use_da3=False, i.e. b+ enters *only* here. Since b+ is a sparse,
        # high-frequency map registered to the input grid — not an abstract
        # descriptor like DA3's feature — downsampling it to the 32x32
        # bottleneck destroys the precise boundary location that makes it
        # useful. Only sensible for low-channel geometry (predicted_bplus).
        segmentation_unet_geom_input_concat: bool = False,
        # Required when segmentation_unet_geom_source="predicted_bplus": the
        # frozen exp2 "da3" checkpoint whose bplus head supplies the geometry.
        pred_bplus_ckpt: str = "",
        segmentation_unet_geom_mid_enabled: bool = True,
        segmentation_unet_geom_up3_enabled: bool = True,
        segmentation_unet_geom_up2_enabled: bool = False,
        segmentation_unet_geom_support_enabled: bool = False,
        segmentation_unet_geom_support_mode: str = "multiply",
        segmentation_unet_geom_bbox_enlarge_box: float = 3.0,
        segmentation_unet_geom_support_floor: float = 0.25,
        segmentation_unet_geom_support_radius_frac: float = 0.12,
        segmentation_unet_geom_box_softness_frac: float = 0.08,
        segmentation_unet_causal_enabled: bool = False,
        segmentation_unet_causal_lambda: float = 0.5,
        segmentation_unet_causal_alpha_temperature: float = 0.5,
        segmentation_unet_causal_dropout_prob: float = 0.5,
        bplus_aux_enabled: bool = False,
        bplus_aux_channels: int = 32,
        bplus_aux_loss_weight: float = 0.5,
        bplus_aux_bce_weight: float = 1.0,
        bplus_aux_dice_weight: float = 1.0,
        bplus_aux_pos_weight: float = 0.0,
        bplus_aux_pos_weight_max: float = 50.0,
        bplus_aux_target_mode: str = "dilate",
        bplus_aux_target_radius: int = 2,
        bplus_aux_distance_tau: float = 2.0,
        # Restrict the softened train target to the invisible region (Ma\Mv):
        # b+ is by definition immediately OUTSIDE Mv, so soft mass landing
        # inside Mv teaches the head the expansion boundary can sit in the
        # visible region. Off by default for reproducibility of earlier runs.
        bplus_aux_target_invisible_only: bool = False,
        bplus_aux_f1_tolerance: int = 2,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # A fresh DDIM-latent Stage-2 run should sample from the Stage-1 EMA
        # teacher. Promote the EMA shadow loaded by the parent into the live
        # diffusion model before the post-freeze lightweight EMA is rebuilt.
        # Lightning resume restores the complete Stage-2 state afterwards, so
        # this promotion is needed only for model.params.ckpt_path warm starts.
        _ddim_latent_mode = str(segmentation_unet_input_mode) == "ddim-latent"
        if (
            _ddim_latent_mode
            and bool(segmentation_unet_ddim_use_loaded_ema)
            and self.use_ema
            and bool(kwargs.get("ckpt_path"))
        ):
            self.model_ema.copy_to(self.model)
            print("DDIM-latent teacher: promoted loaded Stage-1 EMA weights into frozen diffusion model.")
        self.lambda1    = lambda1
        self.lambda2    = lambda2
        # A typo used to fall through to the binary branch silently, which is
        # a very expensive way to discover a spelling mistake.
        if sigma_repr not in ("binary", "sdf", "sdf-clip"):
            raise ValueError(
                f"sigma_repr must be 'binary', 'sdf' or 'sdf-clip', got {sigma_repr!r}"
            )
        self.sigma_repr = sigma_repr   # "binary" | "sdf" | "sdf-clip"
        self.sigma_scale = float(sigma_scale)
        self.sigma_sdf_lambda = float(sigma_sdf_lambda)
        self.disable_sigma_branch = bool(disable_sigma_branch)
        if self.disable_sigma_branch and sigma_mask_loss:
            raise ValueError(
                "disable_sigma_branch=True removes the sigma latent channel, "
                "so sigma_mask_loss has nothing to read; use a segmentation UNet instead."
            )

        self.use_da3_concat      = use_da3_concat
        self.use_da3_sigma_head  = use_da3_sigma_head
        self.da3_model_dir       = da3_model_dir
        self.da3_feat_layer      = da3_feat_layer
        self.da3_process_res     = da3_process_res
        self.da3_online_batch_size = da3_online_batch_size
        self.geom_encoder = str(geom_encoder).lower()
        if self.geom_encoder not in ("da3", "dav2"):
            raise ValueError(f"geom_encoder must be 'da3' or 'dav2', got {geom_encoder!r}")
        self.dav2_model_id   = dav2_model_id
        self.dav2_feat_layer = int(dav2_feat_layer)
        self.dav2_input_res  = int(dav2_input_res)
        self.da3_zero_uncond_geom = da3_zero_uncond_geom
        self.geom_adapter_lr_mult = float(geom_adapter_lr_mult)
        self.lora_enabled = bool(lora_enabled) or int(lora_rank) > 0
        self.lora_rank = int(lora_rank) if self.lora_enabled else 0
        self.lora_alpha = float(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        if self.lora_rank > 0:
            from ldm.modules.lora import inject_lora_into_attention
            n_attn = inject_lora_into_attention(
                self.model,
                rank=self.lora_rank,
                alpha=self.lora_alpha,
                dropout=self.lora_dropout,
            )
            print(
                f"LoRA rank={self.lora_rank} alpha={self.lora_alpha} "
                f"injected into {n_attn} CrossAttention modules "
                f"({n_attn * 3} LoRA linear adapters: q/k/v)"
            )
            if self.use_ema:
                self.model_ema = LitEma(self.model)
                print(f"EMA re-initialised post-LoRA: tracking {len(list(self.model_ema.buffers()))} buffers.")
        self.mask_only_loss = bool(mask_only_loss)
        self.sigma_mask_loss = bool(sigma_mask_loss)
        self.sigma_mask_temperature = float(sigma_mask_temperature)
        self.sigma_aux_boundary_weight = float(sigma_aux_boundary_weight)
        self.sigma_aux_boundary_tau = float(sigma_aux_boundary_tau)
        self.band_coord_enabled = bool(band_coord_enabled)
        self.band_coord_loss_weight = float(band_coord_loss_weight)
        self.band_coord_far_weight = float(band_coord_far_weight)
        if self.band_coord_enabled:
            _head = getattr(self.model.diffusion_model, "disentangled_head", None)
            if _head is None or getattr(_head, "band_coord_conv", None) is None:
                raise ValueError(
                    "band_coord_enabled=True requires the head: set "
                    "unet_config.params.band_coord_enabled=true as well"
                )
        if self.sigma_mask_loss:
            if not self.mask_only_loss:
                raise ValueError("sigma_mask_loss=True requires mask_only_loss=True")
            if segmentation_unet_enabled:
                raise ValueError(
                    "sigma_mask_loss=True is the segmentation-UNet-free readout; "
                    "set segmentation_unet_enabled=false"
                )
        self.sigma_hr_head_enabled = bool(sigma_hr_head_enabled)
        self.sigma_hr_coarse_weight = float(sigma_hr_coarse_weight)
        if self.sigma_hr_head_enabled and not self.sigma_mask_loss:
            raise ValueError("sigma_hr_head_enabled=True requires sigma_mask_loss=True")
        self.segmentation_unet_enabled = bool(segmentation_unet_enabled)
        self.segmentation_unet_input_mode = str(segmentation_unet_input_mode)
        _valid_seg_input_modes = ("completion-first", "seg-first", "latent-first", "ddim-latent")
        if self.segmentation_unet_input_mode not in _valid_seg_input_modes:
            raise ValueError(
                f"segmentation_unet_input_mode={self.segmentation_unet_input_mode!r} "
                f"not in {_valid_seg_input_modes}"
            )
        if (
            self.segmentation_unet_input_mode == "seg-first"
            and self.mask_only_loss
            and int(lora_rank) > 0
        ):
            raise ValueError(
                "seg-first ablation never forwards the diffusion UNet, so LoRA adapters "
                "would receive no gradients (DDP unused-parameter error). "
                "Set lora_rank=0 for this mode."
            )
        if self.segmentation_unet_input_mode == "ddim-latent" and int(lora_rank) > 0:
            raise ValueError(
                "ddim-latent runs the diffusion teacher under no_grad; LoRA would "
                "receive no gradients. Set lora_rank=0."
            )
        self.segmentation_unet_ddim_steps = int(segmentation_unet_ddim_steps)
        self.segmentation_unet_ddim_eta = float(segmentation_unet_ddim_eta)
        self.segmentation_unet_ddim_guidance_scale = float(
            segmentation_unet_ddim_guidance_scale
        )
        self.segmentation_unet_disable_completion_prior = bool(
            segmentation_unet_disable_completion_prior
        )
        if (
            self.segmentation_unet_disable_completion_prior
            and self.segmentation_unet_input_mode != "ddim-latent"
        ):
            raise ValueError(
                "segmentation_unet_disable_completion_prior is isolated to "
                "segmentation_unet_input_mode='ddim-latent'"
            )
        if self.segmentation_unet_ddim_steps <= 0:
            raise ValueError("segmentation_unet_ddim_steps must be positive")
        if self.segmentation_unet_ddim_eta < 0.0:
            raise ValueError("segmentation_unet_ddim_eta must be non-negative")
        if self.segmentation_unet_ddim_guidance_scale < 1.0:
            raise ValueError("segmentation_unet_ddim_guidance_scale must be >= 1")
        self.segmentation_unet_arch = str(segmentation_unet_arch).lower()
        if self.segmentation_unet_arch not in ("unet", "latent_decoder"):
            raise ValueError(
                f"segmentation_unet_arch must be 'unet' or 'latent_decoder', "
                f"got {segmentation_unet_arch!r}"
            )
        self.segmentation_unet_include_sigma = bool(segmentation_unet_include_sigma)
        self.segmentation_unet_include_mv = bool(segmentation_unet_include_mv)
        self.segmentation_unet_include_z_occ = bool(segmentation_unet_include_z_occ)
        self.segmentation_unet_target_mode = str(segmentation_unet_target_mode).lower()
        self.segmentation_unet_invisible_empty_weight = float(
            segmentation_unet_invisible_empty_weight
        )
        self.segmentation_unet_pred_bplus_input = bool(
            segmentation_unet_pred_bplus_input
        )
        self.segmentation_unet_stem_geom_source = str(
            segmentation_unet_stem_geom_source
        ).lower()
        self.segmentation_unet_stem_depth_norm = str(
            segmentation_unet_stem_depth_norm
        ).lower()
        if self.segmentation_unet_stem_geom_source not in ("predicted_bplus", "da3_depth"):
            raise ValueError(
                "segmentation_unet_stem_geom_source must be 'predicted_bplus' or "
                f"'da3_depth', got {self.segmentation_unet_stem_geom_source!r}"
            )
        if self.segmentation_unet_stem_depth_norm not in ("minmax", "robust"):
            raise ValueError(
                "segmentation_unet_stem_depth_norm must be 'minmax' or 'robust', "
                f"got {self.segmentation_unet_stem_depth_norm!r}"
            )
        if (
            self.segmentation_unet_stem_geom_source == "da3_depth"
            and not self.segmentation_unet_pred_bplus_input
        ):
            raise ValueError(
                "segmentation_unet_stem_geom_source='da3_depth' only takes effect "
                "through the stem channel; set segmentation_unet_pred_bplus_input=true"
            )
        if self.segmentation_unet_target_mode not in ("amodal", "invisible"):
            raise ValueError(
                "segmentation_unet_target_mode must be 'amodal' or 'invisible', "
                f"got {segmentation_unet_target_mode!r}"
            )
        if not 0.0 <= self.segmentation_unet_invisible_empty_weight <= 1.0:
            raise ValueError(
                "segmentation_unet_invisible_empty_weight must lie in [0, 1], "
                f"got {self.segmentation_unet_invisible_empty_weight}"
            )
        if (
            self.segmentation_unet_target_mode == "invisible"
            and not self.segmentation_unet_include_mv
        ):
            raise ValueError(
                "segmentation_unet_target_mode='invisible' requires "
                "segmentation_unet_include_mv=true"
            )
        if (
            self.segmentation_unet_pred_bplus_input
            and self.segmentation_unet_input_mode != "ddim-latent"
        ):
            raise ValueError(
                "segmentation_unet_pred_bplus_input is isolated to "
                "segmentation_unet_input_mode='ddim-latent'"
            )
        if self.segmentation_unet_include_z_occ and self.segmentation_unet_input_mode != "ddim-latent":
            raise ValueError(
                "segmentation_unet_include_z_occ is a controlled ddim-latent "
                "ablation; set segmentation_unet_input_mode='ddim-latent'"
            )
        if self.segmentation_unet_input_mode == "ddim-latent":
            if not self.segmentation_unet_include_mv:
                raise ValueError(
                    "ddim-latent requires segmentation_unet_include_mv=true; "
                    "optional z_occ adds four channels"
                )
            if self.segmentation_unet_include_sigma == self.disable_sigma_branch:
                raise ValueError(
                    "ddim-latent sigma input must match the Stage-1 architecture: "
                    "set segmentation_unet_include_sigma=false when "
                    "disable_sigma_branch=true (stock 4-channel pix2gestalt), and true "
                    "when disable_sigma_branch=false (5-channel SDF completion)"
                )
            if str(segmentation_unet_arch).lower() != "unet":
                raise ValueError(
                    "ddim-latent first version keeps RGBSegmentationUNet; set "
                    "segmentation_unet_arch='unet'"
                )
        if self.segmentation_unet_include_mv and bool(segmentation_unet_causal_enabled):
            raise ValueError(
                "segmentation_unet_include_mv and segmentation_unet_causal_enabled both "
                "concatenate Mv; enable only one"
            )
        self.segmentation_unet_sigma_dropout = float(segmentation_unet_sigma_dropout)
        if (
            (self.segmentation_unet_include_sigma or self.segmentation_unet_arch == "latent_decoder")
            and self.segmentation_unet_input_mode not in ("latent-first", "ddim-latent")
        ):
            raise ValueError(
                "segmentation_unet_include_sigma / segmentation_unet_arch='latent_decoder' "
                "require segmentation_unet_input_mode='latent-first'"
            )
        self.segmentation_unet_loss_weight = float(segmentation_unet_loss_weight)
        self.segmentation_unet_dice_weight = float(segmentation_unet_dice_weight)
        self.segmentation_unet_bce_pos_weight = float(segmentation_unet_bce_pos_weight)
        self.segmentation_unet_adaptive_pos_weight = bool(segmentation_unet_adaptive_pos_weight)
        self.segmentation_unet_pos_weight_max = float(segmentation_unet_pos_weight_max)
        self.segmentation_unet_bce_label_smoothing = float(segmentation_unet_bce_label_smoothing)
        self.segmentation_unet_mask_loss_time_weighted = bool(segmentation_unet_mask_loss_time_weighted)
        self.segmentation_unet_mask_loss_time_weight_power = float(segmentation_unet_mask_loss_time_weight_power)
        if not 0.0 <= self.segmentation_unet_bce_label_smoothing < 0.5:
            raise ValueError(
                f"segmentation_unet_bce_label_smoothing must be in [0, 0.5), "
                f"got {self.segmentation_unet_bce_label_smoothing}"
            )
        self.optimizer_weight_decay = float(optimizer_weight_decay)
        self.segmentation_unet_geom_enabled = bool(segmentation_unet_geom_enabled)
        self.segmentation_unet_geom_in_channels = int(segmentation_unet_geom_in_channels)
        self.mask_adapt_t_min = int(mask_adapt_t_min)
        if not 0 <= self.mask_adapt_t_min < self.num_timesteps:
            raise ValueError(
                f"mask_adapt_t_min must lie in [0, {self.num_timesteps}), got {self.mask_adapt_t_min}"
            )
        if self.mask_adapt_t_min > 0 and not self.mask_only_loss:
            raise ValueError("mask_adapt_t_min>0 only applies to mask_only_loss adaptation")
        self.segmentation_unet_geom_source = str(segmentation_unet_geom_source)
        self.segmentation_unet_geom_input_concat = bool(segmentation_unet_geom_input_concat)
        self.pred_bplus_ckpt = str(pred_bplus_ckpt)
        if (
            self.segmentation_unet_pred_bplus_input
            and self.segmentation_unet_stem_geom_source == "predicted_bplus"
            and not self.pred_bplus_ckpt
        ):
            raise ValueError(
                "segmentation_unet_pred_bplus_input=true requires "
                "pred_bplus_ckpt=/path/to/exp2_da3.ckpt"
            )
        if (
            self.segmentation_unet_pred_bplus_input
            and self.segmentation_unet_stem_geom_source == "da3_depth"
            and self.geom_encoder != "da3"
        ):
            # dav2_utils exposes features only; the depth arm must read the
            # depth map from the same backbone exp2 distilled b+ out of, or the
            # comparison changes two things at once.
            raise ValueError(
                "segmentation_unet_stem_geom_source='da3_depth' requires "
                f"geom_encoder='da3', got {self.geom_encoder!r}"
            )
        if self.segmentation_unet_geom_input_concat and self.segmentation_unet_geom_source == "da3":
            # 1024 extra input channels would dwarf the 4-channel latent.
            raise ValueError(
                "segmentation_unet_geom_input_concat is meant for low-channel geometry; "
                "it is not supported with segmentation_unet_geom_source='da3'"
            )
        if (
            self.segmentation_unet_pred_bplus_input
            and self.segmentation_unet_geom_enabled
            and self.segmentation_unet_geom_input_concat
            and self.segmentation_unet_geom_source == "predicted_bplus"
        ):
            raise ValueError(
                "predicted b+ would be concatenated twice: use either the new "
                "segmentation_unet_pred_bplus_input flag or the legacy "
                "predicted_bplus geometry-input path"
            )
        if self.segmentation_unet_geom_source not in ("da3", "predicted_bplus"):
            raise ValueError(
                "segmentation_unet_geom_source must be 'da3' or 'predicted_bplus', "
                f"got {self.segmentation_unet_geom_source!r}"
            )
        if self.segmentation_unet_geom_source == "predicted_bplus":
            if self.segmentation_unet_geom_enabled and not self.pred_bplus_ckpt:
                raise ValueError(
                    "segmentation_unet_geom_source='predicted_bplus' requires "
                    "pred_bplus_ckpt=/path/to/exp2_da3.ckpt"
                )
            # The injected map is a single boundary-probability channel, so a
            # 1024-in GeometryFuse would silently be reading 1023 dead channels.
            # (concat support adds its own +1 below — do not pre-count it here.)
            if self.segmentation_unet_geom_in_channels != 1:
                raise ValueError(
                    "segmentation_unet_geom_source='predicted_bplus' injects 1 channel; "
                    f"set segmentation_unet_geom_in_channels=1 (got {self.segmentation_unet_geom_in_channels})"
                )
        self.segmentation_unet_geom_support_enabled = bool(segmentation_unet_geom_support_enabled)
        self.segmentation_unet_geom_support_mode = str(segmentation_unet_geom_support_mode)
        self.segmentation_unet_geom_bbox_enlarge_box = float(segmentation_unet_geom_bbox_enlarge_box)
        self.segmentation_unet_geom_support_floor = float(segmentation_unet_geom_support_floor)
        self.segmentation_unet_geom_support_radius_frac = float(segmentation_unet_geom_support_radius_frac)
        self.segmentation_unet_geom_box_softness_frac = float(segmentation_unet_geom_box_softness_frac)
        self.segmentation_unet_causal_enabled = bool(segmentation_unet_causal_enabled)
        self.segmentation_unet_causal_lambda = float(segmentation_unet_causal_lambda)
        self.segmentation_unet_causal_alpha_temperature = float(segmentation_unet_causal_alpha_temperature)
        self.segmentation_unet_causal_dropout_prob = float(segmentation_unet_causal_dropout_prob)
        self.bplus_aux_enabled = bool(bplus_aux_enabled)
        self.bplus_aux_loss_weight = float(bplus_aux_loss_weight)
        self.bplus_aux_bce_weight = float(bplus_aux_bce_weight)
        self.bplus_aux_dice_weight = float(bplus_aux_dice_weight)
        self.bplus_aux_pos_weight = float(bplus_aux_pos_weight)
        self.bplus_aux_pos_weight_max = float(bplus_aux_pos_weight_max)
        self.bplus_aux_target_mode = str(bplus_aux_target_mode).lower()
        self.bplus_aux_target_radius = int(bplus_aux_target_radius)
        self.bplus_aux_distance_tau = float(bplus_aux_distance_tau)
        self.bplus_aux_target_invisible_only = bool(bplus_aux_target_invisible_only)
        self.bplus_aux_f1_tolerance = int(bplus_aux_f1_tolerance)
        if self.bplus_aux_enabled and not self.segmentation_unet_enabled:
            raise ValueError("bplus_aux_enabled requires segmentation_unet_enabled=True")
        if self.bplus_aux_target_mode not in ("hard", "dilate", "distance"):
            raise ValueError("bplus_aux_target_mode must be hard, dilate, or distance")
        if self.bplus_aux_target_radius < 0 or self.bplus_aux_f1_tolerance < 0:
            raise ValueError("b+ target/F1 radii must be non-negative")
        if self.bplus_aux_distance_tau <= 0.0:
            raise ValueError("bplus_aux_distance_tau must be positive")

        if use_da3_concat:
            if geom_stage_config is None:
                raise ValueError("geom_stage_config is required when use_da3_concat=True")
            self.geom_adapter = instantiate_from_config(geom_stage_config)
        else:
            self.geom_adapter = None

        self.segmentation_unet = None
        if self.segmentation_unet_enabled:
            _geom_ch = None
            if self.segmentation_unet_geom_enabled and self.segmentation_unet_geom_in_channels > 0:
                _geom_ch = self.segmentation_unet_geom_in_channels
                if (self.segmentation_unet_geom_support_enabled
                        and self.segmentation_unet_geom_support_mode == "concat"):
                    _geom_ch += 1
            # latent-first feeds the 4-ch VAE latent instead of 3-ch RGB
            # (+1 sigma channel when include_sigma); causal mode appends one
            # Mv channel in either case.
            _seg_x_ch = 4 if self.segmentation_unet_input_mode in ("latent-first", "ddim-latent") else 3
            if self.segmentation_unet_include_sigma:
                _seg_x_ch += 1
            if self.segmentation_unet_include_mv:
                _seg_x_ch += 1
            if self.segmentation_unet_include_z_occ:
                _seg_x_ch += 4
            if self.segmentation_unet_pred_bplus_input:
                _seg_x_ch += 1
            # Geometry fed as input channels rather than fused at the bottleneck.
            if self.segmentation_unet_geom_enabled and self.segmentation_unet_geom_input_concat:
                _seg_x_ch += self.segmentation_unet_geom_in_channels
            if self.segmentation_unet_arch == "latent_decoder":
                if (self.segmentation_unet_geom_enabled
                        or self.segmentation_unet_causal_enabled
                        or self.bplus_aux_enabled):
                    raise ValueError(
                        "segmentation_unet_arch='latent_decoder' does not support "
                        "geom / causal / b+ extras"
                    )
                from ldm.modules.disentangled_head import LatentMaskDecoder
                # base 64 (U-Net default) maps to 128 decoder context channels.
                self.segmentation_unet = LatentMaskDecoder(
                    in_channels=_seg_x_ch,
                    base_channels=int(segmentation_unet_base_channels) * 2,
                )
                print(
                    f"LatentMaskDecoder enabled: in_channels={_seg_x_ch}, "
                    f"{sum(p.numel() for p in self.segmentation_unet.parameters())/1e6:.2f}M params"
                )
            else:
                self.segmentation_unet = RGBSegmentationUNet(
                    in_channels=_seg_x_ch + (1 if self.segmentation_unet_causal_enabled else 0),
                    base_channels=int(segmentation_unet_base_channels),
                    out_channels=1,
                    geom_in_channels=_geom_ch,
                    geom_mid_enabled=bool(segmentation_unet_geom_mid_enabled),
                    geom_up3_enabled=bool(segmentation_unet_geom_up3_enabled),
                    geom_up2_enabled=bool(segmentation_unet_geom_up2_enabled),
                    bplus_aux_enabled=self.bplus_aux_enabled,
                    bplus_aux_channels=int(bplus_aux_channels),
                )

        self.sigma_hr_head = None
        if self.sigma_hr_head_enabled:
            from ldm.modules.disentangled_head import SigmaHRHead
            self.sigma_hr_head = SigmaHRHead(
                in_channels=5, base_channels=int(sigma_hr_head_channels)
            )
            print(
                f"SigmaHRHead enabled: base_channels={int(sigma_hr_head_channels)}, "
                f"{sum(p.numel() for p in self.sigma_hr_head.parameters())/1e6:.2f}M params, "
                f"coarse_weight={self.sigma_hr_coarse_weight}"
            )

        if self.mask_only_loss:
            for param in self.model.parameters():
                param.requires_grad = False
            if self.geom_adapter is not None:
                for param in self.geom_adapter.parameters():
                    param.requires_grad = False
            if self.cc_projection is not None:
                self.cc_projection.requires_grad_(False)
            if self.segmentation_unet is not None:
                for param in self.segmentation_unet.parameters():
                    param.requires_grad = True
            if self.lora_rank > 0:
                for name, param in self.model.named_parameters():
                    if "lora_A" in name or "lora_B" in name:
                        param.requires_grad = True
            if self.sigma_mask_loss:
                # σ-mask training: unfreeze only the DisentangledHead σ branch
                # (+ the zero-init DA3 projection, which is dead weight unless
                # trainable). The FiLM/r-head stay frozen — RGB is not a target.
                # band_coord_conv only when its loss is active (an unfrozen
                # param with no loss would break DDP find_unused=false).
                for name, param in self.model.named_parameters():
                    if ("disentangled_head.sigma_" in name
                            or "disentangled_head.da3_proj" in name
                            or (self.band_coord_enabled
                                and "disentangled_head.band_coord_conv" in name)):
                        param.requires_grad = True

        # EMA must be (re-)built AFTER the requires_grad flags above are final:
        # LitEma registers only requires_grad params and its update/copy assert
        # that frozen params were never registered — an EMA built pre-freeze
        # crashes on the first update and shadows ~860M frozen weights (~3.3GB).
        # Post-freeze, model_ema tracks just the LoRA adapters.
        self.segmentation_unet_ema = None
        self.sigma_hr_head_ema = None
        if self.use_ema:
            if self.mask_only_loss:
                self.model_ema = LitEma(self.model)
                print(f"EMA re-initialised post-freeze: tracking {len(list(self.model_ema.buffers()))} diffusion buffers (LoRA only).")
            if self.segmentation_unet is not None:
                self.segmentation_unet_ema = LitEma(self.segmentation_unet)
                print(f"EMA tracking segmentation_unet: {len(list(self.segmentation_unet_ema.buffers()))} buffers.")
            if self.sigma_hr_head is not None:
                self.sigma_hr_head_ema = LitEma(self.sigma_hr_head)
                print(f"EMA tracking sigma_hr_head: {len(list(self.sigma_hr_head_ema.buffers()))} buffers.")

    @contextmanager
    def ema_scope(self, context=None):
        # Extends the base scope to also swap the segmentation UNet weights.
        if self.use_ema:
            # LitEma tracks requires_grad parameters only. Storing every frozen
            # diffusion parameter here cloned the ~860M teacher during each
            # validation scope even when DDIM-latent has no trainable diffusion
            # parameters. Keep only the parameters that can actually be swapped.
            ema_model_params = [p for p in self.model.parameters() if p.requires_grad]
            self.model_ema.store(ema_model_params)
            self.model_ema.copy_to(self.model)
            if self.segmentation_unet_ema is not None:
                self.segmentation_unet_ema.store(self.segmentation_unet.parameters())
                self.segmentation_unet_ema.copy_to(self.segmentation_unet)
            if self.sigma_hr_head_ema is not None:
                self.sigma_hr_head_ema.store(self.sigma_hr_head.parameters())
                self.sigma_hr_head_ema.copy_to(self.sigma_hr_head)
            if context is not None:
                print(f"{context}: Switched to EMA weights")
        try:
            yield None
        finally:
            if self.use_ema:
                self.model_ema.restore(ema_model_params)
                if self.segmentation_unet_ema is not None:
                    self.segmentation_unet_ema.restore(self.segmentation_unet.parameters())
                if self.sigma_hr_head_ema is not None:
                    self.sigma_hr_head_ema.restore(self.sigma_hr_head.parameters())
                if context is not None:
                    print(f"{context}: Restored training weights")

    def on_train_batch_end(self, *args, **kwargs):
        if self.use_ema:
            self.model_ema(self.model)
            if self.segmentation_unet_ema is not None:
                self.segmentation_unet_ema(self.segmentation_unet)
            if self.sigma_hr_head_ema is not None:
                self.sigma_hr_head_ema(self.sigma_hr_head)

    def _visible_mask_to_binary(self, visible_mask, target_hw, device):
        if visible_mask is None:
            return None
        if not torch.is_tensor(visible_mask):
            visible_mask = torch.as_tensor(visible_mask)
        vis = visible_mask.to(device=device).float()
        if vis.dim() == 2:
            # [H,W] (e.g. a resized numpy mask at inference) -> [1,1,H,W].
            # This case used to fall through to `return None`, which silently
            # disabled the geom support prior at eval while training applied it
            # (jobs 35716737/35716739: amodal mIoU 0.23/0.13 vs 0.86 nogeom).
            vis = vis.unsqueeze(0).unsqueeze(0)
        elif vis.dim() == 3:
            vis = vis.unsqueeze(1)
        if vis.dim() != 4:
            return None
        vis = vis[:, :1]
        # visible_mask_cond is normally in [-1, 1]; raw masks may already be [0, 1].
        if float(vis.detach().min().cpu()) < 0.0:
            vis = (vis + 1.0) * 0.5
        vis = vis.clamp(0.0, 1.0)
        if vis.shape[-2:] != tuple(target_hw):
            vis = F.interpolate(vis, size=tuple(target_hw), mode="nearest")
        return (vis > 0.5).float()

    def _build_segmentation_geometry_support(self, visible_mask, out_hw, device):
        vis = self._visible_mask_to_binary(
            visible_mask=visible_mask,
            target_hw=tuple(out_hw),
            device=device,
        )
        if vis is None:
            return None

        out_h = max(1, int(out_hw[0]))
        out_w = max(1, int(out_hw[1]))
        supports = []
        for b in range(vis.shape[0]):
            vis_b = vis[b:b + 1]
            area = float((vis_b > 0.5).sum().item())
            if area <= 0.0:
                supports.append(torch.zeros_like(vis_b))
                continue

            ys, xs = torch.where(vis_b[0, 0] > 0.5)
            y0 = int(ys.min().item())
            y1 = int(ys.max().item())
            x0 = int(xs.min().item())
            x1 = int(xs.max().item())

            box_h = max(1, y1 - y0 + 1)
            box_w = max(1, x1 - x0 + 1)
            cy = 0.5 * (y0 + y1)
            cx = 0.5 * (x0 + x1)
            enlarge = max(1.0, float(self.segmentation_unet_geom_bbox_enlarge_box))
            half_h = 0.5 * box_h * enlarge
            half_w = 0.5 * box_w * enlarge

            ey0 = max(0, int(np.floor(cy - half_h)))
            ey1 = min(out_h - 1, int(np.ceil(cy + half_h)))
            ex0 = max(0, int(np.floor(cx - half_w)))
            ex1 = min(out_w - 1, int(np.ceil(cx + half_w)))

            box_mask = torch.zeros_like(vis_b)
            box_mask[:, :, ey0:ey1 + 1, ex0:ex1 + 1] = 1.0

            softness_scale = max(box_h, box_w) * max(
                0.0, float(self.segmentation_unet_geom_box_softness_frac)
            )
            blur_radius = int(round(softness_scale))
            if blur_radius > 0:
                blur_kernel = 2 * blur_radius + 1
                soft_box = F.avg_pool2d(
                    box_mask, kernel_size=blur_kernel, stride=1, padding=blur_radius
                )
                soft_box = torch.clamp(
                    soft_box / max(float(soft_box.max().item()), 1e-6), 0.0, 1.0
                )
            else:
                soft_box = box_mask

            dilate_radius = int(round(
                np.sqrt(max(area, 1.0))
                * max(0.01, float(self.segmentation_unet_geom_support_radius_frac))
            ))
            if dilate_radius > 0:
                dilate_kernel = 2 * dilate_radius + 1
                vis_support = F.max_pool2d(
                    vis_b, kernel_size=dilate_kernel, stride=1, padding=dilate_radius
                )
            else:
                vis_support = vis_b

            floor = float(np.clip(self.segmentation_unet_geom_support_floor, 0.0, 1.0))
            support = torch.maximum(vis_support, soft_box * floor)
            supports.append(torch.clamp(support, 0.0, 1.0))
        return torch.cat(supports, dim=0)

    @staticmethod
    def _geometry_as_input_channels(geom, x_seg_in):
        """Align a geometry map to the seg-UNet input grid for channel concat.

        Bilinear, matching how SegUNetGeomFuse resamples; in the intended
        configuration (predicted b+ at 256x256, latent-first x_seg_in also at
        256x256) this is already a no-op, which is exactly the point — the map
        reaches the stem at full resolution instead of being downsampled to the
        32x32 bottleneck.
        """
        g = geom.to(device=x_seg_in.device, dtype=x_seg_in.dtype)
        if g.shape[-2:] != x_seg_in.shape[-2:]:
            g = F.interpolate(g, size=x_seg_in.shape[-2:], mode="bilinear", align_corners=False)
        if g.shape[0] == 1 and x_seg_in.shape[0] > 1:
            g = g.expand(x_seg_in.shape[0], -1, -1, -1)
        return g

    @torch.no_grad()
    def _predict_bplus_geometry(self, image, visible_mask, device, dtype=None):
        """1-channel b+ probability map from a frozen exp2 checkpoint.

        exp2's bplus head was trained against the same `bplus_soft` target used
        throughout, so sigmoid(logits) is already in b+ units — no rescaling.
        exp2 runs its own DA3 extraction internally (`self.network(image,
        visible, self._geometry(image))`), which is why callers do not pass
        da3_feat here and why get_input skips its own DA3 pass in this mode.
        """
        if image is None:
            raise RuntimeError(
                "predicted-b+ input requires the RGB image "
                "(cond['_da3_rgb_raw'] during training, x_occ_t at inference)"
            )
        img = image.to(device=device, dtype=torch.float32)
        vis = self._visible_mask_to_binary(
            visible_mask=visible_mask, target_hw=img.shape[-2:], device=device
        )
        if vis is None:
            raise RuntimeError(
                "predicted-b+ input requires a parseable visible mask; "
                "exp2's b+ head is conditioned on it"
            )
        if vis.shape[0] == 1 and img.shape[0] > 1:
            vis = vis.expand(img.shape[0], -1, -1, -1)
        predictor = _load_pred_bplus_model(self.pred_bplus_ckpt, str(device))
        bplus_logits, _ = predictor(img, vis)
        return torch.sigmoid(bplus_logits).to(dtype=(dtype if dtype is not None else img.dtype))

    @torch.no_grad()
    def _da3_depth_input(self, image, device, dtype=None):
        """1-channel normalised DA3 pseudo-depth map — prior work's interface.

        Diffusion-VAS conditions its mask generator on a monocular depth map
        normalised to a fixed range and handed to the decoder as extra
        channels; nothing task-specific is distilled out of it first. This
        reproduces that interface in the champion's stem slot: same channel
        count, same resolution, same frozen Stage-1 teacher, so the only
        difference from the predicted-b+ arm is what the channel carries.

        DA3 runs at the config's da3_process_res (504), which is also the
        resolution exp2 extracts at, so both arms see the same backbone pass.
        Unlike b+ this needs no visible mask: depth describes the whole scene
        and carries no notion of which object is being completed — which is
        exactly the property under test.
        """
        if image is None:
            raise RuntimeError(
                "da3_depth stem input requires the RGB image "
                "(cond['_da3_rgb_raw'] during training, x_occ_t at inference)"
            )
        img = image.to(device=device, dtype=torch.float32)
        from da3_utils import load_da3_model, extract_da3_depth_batch

        model = load_da3_model(model_dir=self.da3_model_dir, device=str(device))
        depth = extract_da3_depth_batch(
            images=img,                # _to_numpy_image_list handles [-1,1] tensors
            model=model,
            device=str(device),
            process_res=self.da3_process_res,
            batch_size=self.da3_online_batch_size,
        ).to(device=device, dtype=torch.float32)   # [B, 1, H', W'] on CPU -> device
        flat = depth.flatten(1)
        if self.segmentation_unet_stem_depth_norm == "robust":
            median = flat.median(dim=1).values.view(-1, 1, 1, 1)
            mad = (flat - median.flatten(1)).abs().median(dim=1).values.view(-1, 1, 1, 1)
            depth = ((depth - median) / mad.clamp(min=1e-4)).clamp(-5.0, 5.0) / 5.0
        else:
            dmin = flat.min(dim=1).values.view(-1, 1, 1, 1)
            dmax = flat.max(dim=1).values.view(-1, 1, 1, 1)
            # Degenerate (flat) depth maps would divide by zero; upstream's
            # normalisation has the same guard.
            depth = (depth - dmin) / (dmax - dmin).clamp(min=1e-6)
        return depth.to(dtype=(dtype if dtype is not None else img.dtype))

    def _stem_geometry_input(self, image, visible_mask, device, dtype=None):
        """The single geometry channel appended to the SegUNet stem.

        Dispatches on segmentation_unet_stem_geom_source so training
        (p_losses) and inference (sample_disentangled.infer_with_model) can
        never drift apart on which map fills the slot.
        """
        if self.segmentation_unet_stem_geom_source == "da3_depth":
            return self._da3_depth_input(image=image, device=device, dtype=dtype)
        return self._predict_bplus_geometry(
            image=image, visible_mask=visible_mask, device=device, dtype=dtype
        )

    def _prepare_segmentation_geometry(self, geometry, visible_mask, device, batch_size=None, dtype=None,
                                       image=None):
        if not self.segmentation_unet_geom_enabled:
            return None
        if self.segmentation_unet_geom_source == "predicted_bplus":
            # Replaces DA3's raw feature entirely; `geometry` is ignored.
            geometry = self._predict_bplus_geometry(
                image=image, visible_mask=visible_mask, device=device, dtype=dtype
            )
        if geometry is None:
            return None
        geom = geometry.to(device=device, dtype=(dtype if dtype is not None else geometry.dtype))
        if batch_size is not None and geom.shape[0] == 1 and int(batch_size) > 1:
            geom = geom.expand(int(batch_size), -1, -1, -1)
        if not self.segmentation_unet_geom_support_enabled:
            return geom
        support = self._build_segmentation_geometry_support(
            visible_mask=visible_mask,
            out_hw=geom.shape[-2:],
            device=device,
        )
        if support is None:
            # Support is enabled but the visible mask was missing/unparseable.
            # Feeding unmasked geometry to a support-trained seg UNet is badly
            # out-of-distribution — never fail silently.
            if not getattr(self, "_warned_geom_support_none", False):
                self._warned_geom_support_none = True
                print(
                    "[WARN] segmentation_unet_geom_support_enabled=True but the "
                    "support prior could not be built (visible_mask "
                    f"{'missing' if visible_mask is None else 'unparseable, shape=' + str(tuple(visible_mask.shape))}); "
                    "geometry features are passed UNMASKED — results will not "
                    "match training."
                )
            return geom
        if support.shape[0] == 1 and geom.shape[0] > 1:
            support = support.expand(geom.shape[0], -1, -1, -1)
        if self.segmentation_unet_geom_support_mode == "multiply":
            return geom * support.to(device=geom.device, dtype=geom.dtype)
        else:  # concat
            return torch.cat([geom, support.to(device=geom.device, dtype=geom.dtype)], dim=1)

    def _segmentation_bce_loss(
        self, pred_logits, seg_target, pixel_weight=None, sample_weight=None
    ):
        # pixel_weight [B,1,H,W] (optional): extra per-pixel emphasis (e.g. the
        # scheme-a far-edge band). Folded into the weight map BEFORE the
        # per-sample mean-1 normalisation, so it acts as a relative
        # within-sample reweighting without changing the loss scale.
        # sample_weight [B] (optional) controls each instance's contribution.
        # Both defaults None keep behaviour byte-identical for existing callers.
        # Label smoothing on the BCE targets only; pos_weight and the fg/bg
        # split below still use the hard seg_target.
        bce_target = seg_target
        smoothing = self.segmentation_unet_bce_label_smoothing
        if smoothing > 0.0:
            bce_target = seg_target * (1.0 - 2.0 * smoothing) + smoothing
        bce_map = F.binary_cross_entropy_with_logits(
            pred_logits,
            bce_target,
            reduction="none",
        )
        pos_weight = None
        if self.segmentation_unet_adaptive_pos_weight:
            pos = seg_target.sum(dim=(1, 2, 3), keepdim=True)
            total = torch.full_like(pos, float(seg_target[0].numel()))
            neg = (total - pos).clamp(min=0.0)
            pos_weight = (neg / pos.clamp(min=1.0)).clamp(
                min=1.0,
                max=max(1.0, float(self.segmentation_unet_pos_weight_max)),
            )
        elif self.segmentation_unet_bce_pos_weight > 1.0:
            pos_weight = torch.full(
                (seg_target.shape[0], 1, 1, 1),
                min(
                    float(self.segmentation_unet_bce_pos_weight),
                    max(1.0, float(self.segmentation_unet_pos_weight_max)),
                ),
                device=seg_target.device,
                dtype=seg_target.dtype,
            )

        if pos_weight is None:
            if pixel_weight is None:
                weighted_map = bce_map
            else:
                weight = pixel_weight.to(device=seg_target.device, dtype=seg_target.dtype)
                weight = weight / weight.mean(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
                weighted_map = bce_map * weight
            if sample_weight is None:
                return weighted_map.mean(), bce_map.new_tensor(1.0)
            per_sample = weighted_map.mean(dim=(1, 2, 3))
            sample_weight = sample_weight.to(
                device=per_sample.device, dtype=per_sample.dtype
            ).reshape(-1)
            return (
                (per_sample * sample_weight).sum()
                / sample_weight.sum().clamp(min=1e-6),
                bce_map.new_tensor(1.0),
            )

        weight = torch.where(
            seg_target > 0.5,
            pos_weight.to(device=seg_target.device, dtype=seg_target.dtype),
            torch.ones_like(seg_target),
        )
        if pixel_weight is not None:
            weight = weight * pixel_weight.to(device=seg_target.device, dtype=seg_target.dtype)
        # Normalise the weight map to mean 1 per sample: the fg/bg ratio within
        # a sample is preserved, but every sample contributes the same loss
        # scale — otherwise small-object samples (large pos_weight) dominate
        # the batch gradient and act as a random per-batch LR multiplier.
        weight = weight / weight.mean(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
        weighted_map = bce_map * weight
        if sample_weight is None:
            return weighted_map.mean(), pos_weight.mean().detach()
        per_sample = weighted_map.mean(dim=(1, 2, 3))
        sample_weight = sample_weight.to(
            device=per_sample.device, dtype=per_sample.dtype
        ).reshape(-1)
        return (
            (per_sample * sample_weight).sum()
            / sample_weight.sum().clamp(min=1e-6),
            pos_weight.mean().detach(),
        )

    @staticmethod
    def _dilate_mask(mask, radius):
        radius = int(radius)
        if radius <= 0:
            return mask
        coords = torch.arange(-radius, radius + 1, device=mask.device)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        disk = ((xx * xx + yy * yy) <= radius * radius).to(mask.dtype)
        disk = disk.view(1, 1, 2 * radius + 1, 2 * radius + 1)
        return (
            F.conv2d(mask, disk, stride=1, padding=radius) > 0
        ).to(mask.dtype)

    def _make_far_edge_weight(self, amodal, visible):
        """Soft band weight around the far amodal contour (scheme a).

        far edge = 1px inner ring of Ma adjacent to background, restricted to
        the invisible region (Ma \\ Mv) — the boundary the model has to *find*
        (the visible-side boundary is given). Returns
            w [B,1,H,W] = 1 + weight * exp(-dist(x, far_edge) / tau)
        computed per sample with a CPU distance transform (same tooling as
        _binary_to_sdf). Samples with no far edge get uniform weight 1.
        """
        import numpy as np
        from scipy.ndimage import distance_transform_edt

        inv = amodal * (1.0 - visible)
        background = 1.0 - amodal
        far_edge = self._dilate_mask(background, 1) * inv          # [B,1,H,W]

        lam = self.sigma_aux_boundary_weight
        tau = max(self.sigma_aux_boundary_tau, 1e-6)
        fe_np = far_edge.detach().cpu().numpy() > 0.5
        w_np = np.ones_like(fe_np, dtype=np.float32)
        for b in range(fe_np.shape[0]):
            band = fe_np[b, 0]
            if band.any():
                dist = distance_transform_edt(~band).astype(np.float32)
                w_np[b, 0] += lam * np.exp(-dist / tau)
        return torch.from_numpy(w_np).to(device=amodal.device, dtype=amodal.dtype)

    def _make_band_coord_target(self, amodal, visible):
        """Occlusion-band coordinate GT (scheme b).

        For pixels in M_inv = Ma \\ Mv:
            r = d(Mv) / (d(Mv) + d(bg))   ∈ (0,1)
        with d(Mv) the distance to the visible region (expansion start) and
        d(bg) the distance to the background (expansion end). r → 0 at the
        visible boundary, → 1 at the far amodal contour: a normalized
        "expansion progress" coordinate. Outside M_inv the target is
        undefined; the returned valid mask restricts the loss.

        Returns (r [B,1,H,W], valid [B,1,H,W]).
        """
        import numpy as np
        from scipy.ndimage import distance_transform_edt

        a_np = amodal.detach().cpu().numpy() > 0.5
        v_np = visible.detach().cpu().numpy() > 0.5
        r_np = np.zeros_like(a_np, dtype=np.float32)
        valid_np = np.zeros_like(a_np, dtype=np.float32)
        for b in range(a_np.shape[0]):
            ma, mv = a_np[b, 0], v_np[b, 0]
            minv = ma & ~mv
            if not minv.any() or not mv.any():
                continue
            d_v = distance_transform_edt(~mv).astype(np.float32)
            d_a = distance_transform_edt(ma).astype(np.float32)
            r_b = d_v / (d_v + d_a + 1e-6)
            r_np[b, 0][minv] = r_b[minv]
            valid_np[b, 0][minv] = 1.0
        to_kwargs = {"device": amodal.device, "dtype": amodal.dtype}
        return (
            torch.from_numpy(r_np).to(**to_kwargs),
            torch.from_numpy(valid_np).to(**to_kwargs),
        )

    def _make_bplus_targets(self, amodal_target, visible_target):
        """Return one-pixel GT b+ and the optionally softened train target.

        b+ is the positive expansion arc immediately outside Mv but inside the
        invisible GT: (dilate(Mv, 1) \\ Mv) intersect (Ma \\ Mv).  This is the
        same B_pos convention used by scripts/eval_coco_amodal.py.
        """
        visible = (visible_target > 0.5).to(amodal_target.dtype)
        amodal = (amodal_target > 0.5).to(amodal_target.dtype)
        invisible = amodal * (1.0 - visible)
        hard = self._dilate_mask(visible, 1) * (1.0 - visible) * invisible

        if self.bplus_aux_target_mode == "hard":
            return hard, hard
        if self.bplus_aux_target_mode == "dilate":
            train_target = self._dilate_mask(hard, self.bplus_aux_target_radius)
        else:
            from scipy.ndimage import distance_transform_edt
            hard_np = hard.detach().cpu().numpy()
            soft_np = np.zeros_like(hard_np, dtype=np.float32)
            for sample_idx in range(hard_np.shape[0]):
                boundary = hard_np[sample_idx, 0] > 0.5
                if boundary.any():
                    distance = distance_transform_edt(~boundary).astype(np.float32)
                    soft_np[sample_idx, 0] = np.exp(-distance / self.bplus_aux_distance_tau)
            train_target = torch.from_numpy(soft_np).to(device=hard.device, dtype=hard.dtype)

        # Directional asymmetry: b+ can only sit outside Mv, so keep the soft
        # ridge from leaking into the visible region (and outside Ma).
        if self.bplus_aux_target_invisible_only:
            train_target = train_target * invisible
        return hard, train_target

    def _bplus_bce_loss(self, pred_logits, target):
        bce_map = F.binary_cross_entropy_with_logits(pred_logits, target, reduction="none")
        pos = target.sum(dim=(1, 2, 3), keepdim=True)
        total = torch.full_like(pos, float(target[0].numel()))
        if self.bplus_aux_pos_weight > 0.0:
            pos_weight = torch.full_like(pos, self.bplus_aux_pos_weight)
        else:
            pos_weight = (total - pos).clamp(min=0.0) / pos.clamp(min=1.0)
        pos_weight = pos_weight.clamp(
            min=1.0,
            max=max(1.0, self.bplus_aux_pos_weight_max),
        )
        # Keep the auxiliary loss scale stable across differently sized arcs.
        weight = 1.0 + (pos_weight - 1.0) * target
        weight = weight / weight.mean(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
        return (bce_map * weight).mean(), pos_weight.mean().detach()

    def _bplus_instance_f1(self, pred_logits, hard_target):
        """Tolerance-aware F1 for GT-positive b+ instances (not pixels)."""
        pred = (torch.sigmoid(pred_logits) > 0.5).to(hard_target.dtype)
        tolerance = self.bplus_aux_f1_tolerance
        pred_hits = pred * self._dilate_mask(hard_target, tolerance)
        gt_hits = hard_target * self._dilate_mask(pred, tolerance)
        pred_count = pred.sum(dim=(1, 2, 3))
        gt_count = hard_target.sum(dim=(1, 2, 3))
        precision = pred_hits.sum(dim=(1, 2, 3)) / pred_count.clamp(min=1.0)
        recall = gt_hits.sum(dim=(1, 2, 3)) / gt_count.clamp(min=1.0)
        f1 = 2.0 * precision * recall / (precision + recall).clamp(min=1e-6)
        # F1 is undefined when an instance has no positive b+ arc (fully
        # visible target). Exclude it instead of inflating the macro score.
        return f1[gt_count > 0]

    def on_validation_epoch_start(self):
        self._val_invisible_inter = None
        self._val_invisible_union = None
        self._val_invisible_inter_ema = None
        self._val_invisible_union_ema = None
        self._val_bplus_f1_sum = None
        self._val_bplus_f1_count = None
        self._val_bplus_f1_sum_ema = None
        self._val_bplus_f1_count_ema = None

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        _, loss_dict_no_ema = self.shared_step(batch)
        inter = loss_dict_no_ema.pop("val/invisible_inter", None)
        union = loss_dict_no_ema.pop("val/invisible_union", None)
        loss_dict_no_ema.pop("val/invisible_micro_miou", None)
        if inter is not None and union is not None:
            inter = inter.detach()
            union = union.detach()
            if self._val_invisible_inter is None:
                self._val_invisible_inter = torch.zeros_like(inter)
                self._val_invisible_union = torch.zeros_like(union)
            self._val_invisible_inter = self._val_invisible_inter + inter
            self._val_invisible_union = self._val_invisible_union + union
        bplus_sum = loss_dict_no_ema.pop("val/bplus_f1_sum", None)
        bplus_count = loss_dict_no_ema.pop("val/bplus_f1_count", None)
        if bplus_sum is not None and bplus_count is not None:
            if self._val_bplus_f1_sum is None:
                self._val_bplus_f1_sum = torch.zeros_like(bplus_sum)
                self._val_bplus_f1_count = torch.zeros_like(bplus_count)
            self._val_bplus_f1_sum = self._val_bplus_f1_sum + bplus_sum.detach()
            self._val_bplus_f1_count = self._val_bplus_f1_count + bplus_count.detach()

        with self.ema_scope():
            _, loss_dict_ema = self.shared_step(batch)
            loss_dict_ema = {key + '_ema': loss_dict_ema[key] for key in loss_dict_ema}
        inter_ema = loss_dict_ema.pop("val/invisible_inter_ema", None)
        union_ema = loss_dict_ema.pop("val/invisible_union_ema", None)
        loss_dict_ema.pop("val/invisible_micro_miou_ema", None)
        if inter_ema is not None and union_ema is not None:
            inter_ema = inter_ema.detach()
            union_ema = union_ema.detach()
            if self._val_invisible_inter_ema is None:
                self._val_invisible_inter_ema = torch.zeros_like(inter_ema)
                self._val_invisible_union_ema = torch.zeros_like(union_ema)
            self._val_invisible_inter_ema = (
                self._val_invisible_inter_ema + inter_ema
            )
            self._val_invisible_union_ema = (
                self._val_invisible_union_ema + union_ema
            )
        bplus_sum_ema = loss_dict_ema.pop("val/bplus_f1_sum_ema", None)
        bplus_count_ema = loss_dict_ema.pop("val/bplus_f1_count_ema", None)
        if bplus_sum_ema is not None and bplus_count_ema is not None:
            if self._val_bplus_f1_sum_ema is None:
                self._val_bplus_f1_sum_ema = torch.zeros_like(bplus_sum_ema)
                self._val_bplus_f1_count_ema = torch.zeros_like(bplus_count_ema)
            self._val_bplus_f1_sum_ema = self._val_bplus_f1_sum_ema + bplus_sum_ema.detach()
            self._val_bplus_f1_count_ema = self._val_bplus_f1_count_ema + bplus_count_ema.detach()

        # sync_dist so the checkpoint monitor sees the cross-GPU mean, not the
        # rank-0 shard (which mis-ranks epochs by up to a couple of points).
        self.log_dict(loss_dict_no_ema, prog_bar=False, logger=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log_dict(loss_dict_ema, prog_bar=False, logger=True, on_step=False, on_epoch=True, sync_dist=True)

    def on_validation_epoch_end(self):
        distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        for suffix in ("", "_ema"):
            inter = getattr(self, f"_val_invisible_inter{suffix}", None)
            union = getattr(self, f"_val_invisible_union{suffix}", None)
            if inter is None or union is None:
                continue
            inter = inter.to(self.device)
            union = union.to(self.device)
            if distributed:
                torch.distributed.all_reduce(inter, op=torch.distributed.ReduceOp.SUM)
                torch.distributed.all_reduce(union, op=torch.distributed.ReduceOp.SUM)
            metric = torch.where(
                union > 0,
                inter / union.clamp(min=1e-6),
                torch.ones_like(union),
            )
            self.log(
                f"val/invisible_micro_miou{suffix}",
                metric.detach(),
                prog_bar=False,
                logger=True,
                on_step=False,
                on_epoch=True,
                sync_dist=False,
            )

        for suffix in ("", "_ema"):
            f1_sum = getattr(self, f"_val_bplus_f1_sum{suffix}", None)
            f1_count = getattr(self, f"_val_bplus_f1_count{suffix}", None)
            if f1_sum is None or f1_count is None:
                continue
            f1_sum = f1_sum.to(self.device)
            f1_count = f1_count.to(self.device)
            if distributed:
                torch.distributed.all_reduce(f1_sum, op=torch.distributed.ReduceOp.SUM)
                torch.distributed.all_reduce(f1_count, op=torch.distributed.ReduceOp.SUM)
            self.log(
                f"val/bplus_f1{suffix}",
                (f1_sum / f1_count.clamp(min=1.0)).detach(),
                prog_bar=False,
                logger=True,
                on_step=False,
                on_epoch=True,
                sync_dist=False,
            )

    @staticmethod
    def _binary_to_sdf(mask: torch.Tensor) -> torch.Tensor:
        """Binary mask [B,1,H,W] ∈ {0,1} → normalized SDF [B,1,H,W].

        Uses Euclidean distance transform (scipy):
          SDF > 0 inside the mask, < 0 outside, = 0 on boundary.
        Normalized by image height H so values lie in roughly [-1, 1].
        """
        import numpy as np
        from scipy.ndimage import distance_transform_edt

        device, dtype = mask.device, mask.dtype
        B, _, H, W = mask.shape
        binary = mask.detach().cpu().float().numpy()[:, 0] > 0.5  # [B, H, W] bool

        sdf_batch = np.empty((B, H, W), dtype=np.float32)
        for b in range(B):
            m = binary[b]
            d_in  = distance_transform_edt(m).astype(np.float32)
            d_out = distance_transform_edt(~m).astype(np.float32)
            sdf_batch[b] = (d_in - d_out) / H

        return torch.from_numpy(sdf_batch[:, None]).to(device=device, dtype=dtype)

    @staticmethod
    def _binary_to_sdf_clipped(mask: torch.Tensor, lam: float) -> torch.Tensor:
        """Binary mask [B,1,H,W] -> SDF clipped to [-1,1] at +-lam pixels.

        Deliberately a separate method from ``_binary_to_sdf`` rather than a
        flag on it: the "sdf" path stays bit-identical, so existing
        checkpoints and ablations keep reproducing.

        Two differences from ``_binary_to_sdf``, both about the slope at the
        boundary rather than the overall amplitude:

        * normalised by a pixel constant, not by the image height, so the slope
          is 1/lam per pixel regardless of image or object size. Dividing by H
          makes it 1/H, and the readout is a zero crossing, so displacement =
          value error / slope -- a shallow field turns a small channel error
          into a large boundary error.
        * clipped, so the far field is a plateau. Noise out there cannot move
          the boundary at all, and the channel's variance stops being dominated
          by pixels far from the only place the readout looks.
        """
        import numpy as np
        from scipy.ndimage import distance_transform_edt

        device, dtype = mask.device, mask.dtype
        B, _, H, W = mask.shape
        binary = mask.detach().cpu().float().numpy()[:, 0] > 0.5

        sdf_batch = np.empty((B, H, W), dtype=np.float32)
        scale = max(float(lam), 1e-6)
        for b in range(B):
            m = binary[b]
            d_in = distance_transform_edt(m).astype(np.float32)
            d_out = distance_transform_edt(~m).astype(np.float32)
            sdf_batch[b] = np.clip((d_in - d_out) / scale, -1.0, 1.0)

        return torch.from_numpy(sdf_batch[:, None]).to(device=device, dtype=dtype)

    @property
    def _c_concat_base_ch(self) -> int:
        """Channels in c_concat base before sigma_sc is appended."""
        return 12 if self.use_da3_concat else 8

    @torch.no_grad()
    def _extract_da3_features(self, rgb_hires: torch.Tensor) -> torch.Tensor:
        """Extract frozen geometry features (self.geom_encoder: da3 | dav2)
        from natural RGB conditioning images.

        Args:
            rgb_hires: [B, 3, H, W] in [-1, 1]

        Returns:
            geom_feat: [B, 1024, H', W'] float32, on same device as model
            (kept under the cond key "da3_feat" regardless of backbone)
        """
        device = rgb_hires.device
        if self.geom_encoder == "dav2":
            from dav2_utils import load_dav2_model, extract_dav2_feature_batch
            model = load_dav2_model(model_id=self.dav2_model_id, device=str(device))
            feats = extract_dav2_feature_batch(
                images=rgb_hires,      # [-1,1] tensor handled like da3_utils
                model=model,
                device=str(device),
                feat_layer=self.dav2_feat_layer,
                input_res=self.dav2_input_res,
                batch_size=self.da3_online_batch_size,
            )  # returns [B, C, g, g] on CPU
        else:
            from da3_utils import load_da3_model, extract_da3_feature_batch
            model = load_da3_model(model_dir=self.da3_model_dir, device=str(device))
            feats = extract_da3_feature_batch(
                images=rgb_hires,      # _to_numpy_image_list handles [-1,1] tensor
                model=model,
                device=str(device),
                feat_layer=self.da3_feat_layer,
                process_res=self.da3_process_res,
                batch_size=self.da3_online_batch_size,
            )  # returns [B, C, H', W'] on CPU
        return feats.to(device=device, dtype=rgb_hires.dtype)

    def apply_model(self, x_noisy, t, cond, return_ids=False):
        """Strip internal book-keeping keys before forwarding to DiffusionWrapper.

        DiffusionWrapper.forward signature: c_concat, c_crossattn, c_adm, da3_feat.
        Keys prefixed with '_' are stripped; 'sigma_gt_hires' is also stripped.
        """
        if isinstance(cond, dict):
            cond = {k: v for k, v in cond.items()
                    if k not in ("sigma_gt_hires", "_cfg_input_mask", "_visible_mask_raw", "_da3_rgb_raw")}
        return super().apply_model(x_noisy, t, cond, return_ids=return_ids)

    def decode_first_stage(self, z, predict_cids=False, force_not_quantize=False):
        """Accept 4-ch or 5-ch z; always feed only first 4 channels to VAE.

        Shape trace:
            z [B,5,h,w] -> z[:,:4] [B,4,h,w] -> VAE decode -> [B,3,H,W]
        """
        if isinstance(z, torch.Tensor) and z.shape[1] == 5:
            z = z[:, :4]
        return super().decode_first_stage(
            z, predict_cids=predict_cids, force_not_quantize=force_not_quantize
        )

    def get_unconditional_conditioning(self, batch_size, null_label=None, image_size=512):
        """Replace parent 8-ch c_concat zeros with (base_ch + 1)-ch zeros (+ sigma_sc slot)."""
        cond = super().get_unconditional_conditioning(batch_size, null_label, image_size)
        h = image_size // 8
        # 4-channel pix2gestalt mode has no sigma_sc slot.
        uc_ch = self._c_concat_base_ch + (0 if self.disable_sigma_branch else 1)
        cond["c_concat"] = [torch.zeros(batch_size, uc_ch, h, h, device=self.device)]
        return cond

    @torch.no_grad()
    def get_input(
        self,
        batch,
        k,
        return_first_stage_outputs=False,
        force_c_encode=False,
        cond_key=None,
        return_original_cond=False,
        bs=None,
        uncond=0.05,
    ):
        """
        Tensor flow:
            super() -> z_r [B,4,h,w], cond with c_concat [B,8,h,w]
            sigma_amodal from batch -> sigma_raw [B,1,H,W]
            resize/pool to z_r grid -> z_sigma   [B,1,h,w]
            if sigma_repr="sdf"/"sdf-clip", z_sigma is multiplied by sigma_scale
            cat(z_r, z_sigma)       -> z         [B,5,h,w]
            cond["sigma_gt_hires"]  = sigma_raw  (stripped by apply_model)
        """
        # DDIM-latent training must sample with the same fully conditioned input
        # used at inference. The parent's 5% classifier-free dropout would make
        # a subset of cached/on-line teacher completions unconditional.
        if self.segmentation_unet_input_mode == "ddim-latent":
            uncond = 0.0
        result = super().get_input(
            batch, k,
            return_first_stage_outputs=return_first_stage_outputs,
            force_c_encode=force_c_encode,
            cond_key=cond_key,
            return_original_cond=return_original_cond,
            bs=bs,
            uncond=uncond,
        )
        z_r  = result[0]   # [B, 4, h, w]
        cond = result[1]
        B    = z_r.shape[0]

        if "sigma_amodal" in batch:
            sigma_raw = batch["sigma_amodal"]
            if not isinstance(sigma_raw, torch.Tensor):
                sigma_raw = torch.tensor(sigma_raw)
            sigma_raw = sigma_raw.float().to(self.device)
            if sigma_raw.dim() == 3:
                sigma_raw = sigma_raw.unsqueeze(1)   # [B, 1, H, W]
            if bs is not None:
                sigma_raw = sigma_raw[:bs]
        else:
            H_lat, W_lat = z_r.shape[-2], z_r.shape[-1]
            sigma_raw = torch.zeros(B, 1, H_lat * 8, W_lat * 8, device=self.device)

        target_hires = (z_r.shape[-2] * 8, z_r.shape[-1] * 8)
        if sigma_raw.shape[-2:] != target_hires:
            sigma_raw = F.interpolate(sigma_raw, size=target_hires, mode="nearest")

        target_latent = z_r.shape[-2:]
        # Area-pool sigma to the same latent grid as the first-stage encoder.
        # SDF: compute at full resolution first (boundary precision), then avg_pool
        if self.sigma_repr == "sdf":
            sdf_hires = self._binary_to_sdf(sigma_raw)  # [B,1,H,W] normalized SDF
            z_sigma = F.adaptive_avg_pool2d(sdf_hires, target_latent) * self.sigma_scale
        elif self.sigma_repr == "sdf-clip":
            # Already ~unit variance after clipping, so sigma_scale belongs near
            # 1.0 here. The 4.0 the "sdf" configs carry was compensating for a
            # pooled std of ~0.2 and would put this channel several times above
            # z_r, which shares the noise schedule with it.
            sdf_hires = self._binary_to_sdf_clipped(sigma_raw, self.sigma_sdf_lambda)
            z_sigma = F.adaptive_avg_pool2d(sdf_hires, target_latent) * self.sigma_scale
        else:
            z_sigma = F.adaptive_avg_pool2d(sigma_raw, target_latent)

        if self.disable_sigma_branch:
            # pix2gestalt-style 4-channel latent: no shape branch in the
            # diffusion target. sigma_gt_hires is still exposed because the
            # segmentation UNet supervises the amodal mask from it.
            z = z_r                                    # [B, 4, h, w]
        else:
            z = torch.cat([z_r, z_sigma], dim=1)       # [B, 5, h, w]
        cond["sigma_gt_hires"] = sigma_raw             # stripped by apply_model

        # DA3 feature extraction (only when at least one path is active)
        # predicted_bplus does not consume da3_feat — the frozen exp2 predictor
        # runs DA3 itself — so skip this pass rather than pay for it twice.
        _seg_needs_da3 = (
            self.segmentation_unet_enabled
            and self.segmentation_unet_geom_enabled
            and self.segmentation_unet_geom_source == "da3"
        )
        if self.use_da3_concat or self.use_da3_sigma_head or _seg_needs_da3:
            rgb_hires = cond["_da3_rgb_raw"]  # [B, 3, H, W] in [-1,1]
            if bs is not None:
                rgb_hires = rgb_hires[:bs]
            cond["da3_feat"] = self._extract_da3_features(rgb_hires)

        result[0] = z
        result[1] = cond
        return result

    @torch.no_grad()
    def _sample_segmentation_ddim_latent(self, cond, batch_size):
        """Generate the Stage-2 SegUNet input with the frozen Stage-1 teacher.

        Returns the final latent after the configured DDIM trajectory: RGB(4)
        for stock pix2gestalt, or [RGB(4), sigma(1)] for the SDF model. Both CFG
        branches share sigma self-conditioning when that branch exists. No mask
        GT enters the sampler.
        """
        c_concat = cond["c_concat"][0]
        c_crossattn = cond["c_crossattn"]
        uc = {
            # sample_log appends the zero sigma_sc slot and, when configured,
            # the unconditional geometry slots.
            "c_concat": [torch.zeros_like(c_concat)],
            "c_crossattn": [torch.zeros_like(c) for c in c_crossattn],
        }
        samples, _ = self.sample_log(
            cond=cond,
            batch_size=batch_size,
            ddim=True,
            ddim_steps=self.segmentation_unet_ddim_steps,
            eta=self.segmentation_unet_ddim_eta,
            unconditional_guidance_scale=self.segmentation_unet_ddim_guidance_scale,
            unconditional_conditioning=uc,
        )
        expected_channels = 4 if self.disable_sigma_branch else 5
        if samples.shape[1] != expected_channels:
            raise RuntimeError(
                f"ddim-latent expected a {expected_channels}-channel sample, "
                f"got {tuple(samples.shape)}"
            )
        return samples.detach()

    def forward(self, x, c, *args, **kwargs):
        # Identical to LatentDiffusion.forward except for the lower bound on t.
        if self.mask_adapt_t_min <= 0:
            return super().forward(x, c, *args, **kwargs)
        t = torch.randint(
            self.mask_adapt_t_min, self.num_timesteps, (x.shape[0],), device=self.device
        ).long()
        if self.model.conditioning_key is not None:
            assert c is not None
            if self.shorten_cond_schedule:
                tc = self.cond_ids[t].to(self.device)
                c = self.q_sample(x_start=c, t=tc, noise=torch.randn_like(c.float()))
        return self.p_losses(x, c, t, *args, **kwargs)

    def p_losses(self, x_start, cond, t, noise=None):
        """
        Tensor flow:
            x_noisy   [B,5,h,w]   noisy joint latent
            sigma_sc  [B,1,h,w]   self-conditioning (zeros or recovered z0_sigma)
            c_concat  [B,9,h,w]   = cat(E_occ[4], E_vis[4], sigma_sc[1])
            DiffusionWrapper: xc = cat(x_noisy[5], c_concat[9]) -> 14ch -> UNet
            model_out [B,5,h,w]   [eps_r(4) | eps_sigma(1)]

        Loss:
            L_rgb       = MSE(eps_r_hat, eps_r_gt)
            L_shape_eps = MSE(eps_sigma_hat, eps_sigma_gt)
            z0_sigma    = (z_t_sigma - sqrt(1-abar)*eps_sigma_hat) / sqrt(abar)
            sigma_hat   = sigmoid(upsample(z0_sigma, 8x))
            L_shape_aux = DiceLoss(sigma_hat, sigma_gt) + 0.5*BCE
            w_t         = abar_t
            L = L_rgb + lambda1*L_shape_eps + lambda2*w_t*L_shape_aux
        """
        from ldm.losses.disentangled_loss import disentangled_loss

        noise   = default(noise, lambda: torch.randn_like(x_start))
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)   # [B, 5, h, w]

        B, _, h, w = x_noisy.shape

        # schedule tensors broadcast-ready as [B, 1, 1, 1]
        sqrt_abar    = extract_into_tensor(
            self.sqrt_alphas_cumprod,           t, x_start.shape)[:, :1]
        sqrt_1m_abar = extract_into_tensor(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)[:, :1]
        alpha_bar    = extract_into_tensor(
            self.alphas_cumprod,                t, x_start.shape)[:, :1]

        sigma_gt_hires = cond.get("sigma_gt_hires")    # [B, 1, H, W] or None
        c_concat_base  = cond["c_concat"][0]            # [B, 8, h, w]
        da3_feat       = cond.get("da3_feat")           # [B, C_da3, H', W'] or None

        # ── Path 1: extend c_concat base with geom_encoding from DA3 ───────
        # geom_adapter(da3_feat, visible_mask) → [B, 4, 32, 32].
        # Treat geom_enc as part of c_concat, aligned with E_occ/E_vis:
        # when classifier-free training drops image conditioning, geom_enc is
        # dropped with the same sample-level mask.
        if self.use_da3_concat and da3_feat is not None:
            visible_mask  = cond.get("_visible_mask_raw")       # [B, 3, H, W]
            cfg_input_mask = cond.get("_cfg_input_mask")         # [B, 1, 1, 1]
            _dt           = c_concat_base.dtype
            geom_enc      = self.geom_adapter(
                da3_feat.to(dtype=_dt),
                visible_mask.to(dtype=_dt) if visible_mask is not None else None,
            )
            if cfg_input_mask is not None:
                geom_enc = geom_enc * cfg_input_mask.to(device=geom_enc.device, dtype=geom_enc.dtype)
            c_concat_base = torch.cat([c_concat_base, geom_enc], dim=1)   # [B, 12, h, w]

        # ── Path 2: pass da3_feat to DisentangledHead σ-head ───────────────
        # Stored in cond dicts so apply_model forwards it to DiffusionWrapper → UNet.
        da3_for_cond = {"da3_feat": da3_feat} if (self.use_da3_sigma_head and da3_feat is not None) else {}

        seg_active = self.segmentation_unet_enabled and self.segmentation_unet is not None
        seg_input_mode = getattr(self, "segmentation_unet_input_mode", "completion-first")
        # seg-first ablation with mask-only loss: the segmentation UNet reads the
        # occluded input directly, so the diffusion UNet contributes nothing to
        # the loss — skip its forward (and self-conditioning) entirely.
        run_diffusion = not (
            seg_active
            and self.mask_only_loss
            and seg_input_mode in ("seg-first", "ddim-latent")
        )

        model_output = None
        if run_diffusion and self.disable_sigma_branch:
            # 4-channel pix2gestalt mode: no sigma channel, hence no sigma
            # self-conditioning slot; c_concat stays at its base width.
            cond_final = {
                "c_concat":    [c_concat_base],
                "c_crossattn": cond["c_crossattn"],
                **da3_for_cond,
            }
            model_output = self.apply_model(x_noisy, t, cond_final)   # [B, 4, h, w]
        elif run_diffusion:
            # sigma self-conditioning: 50% probability during training
            sigma_sc = torch.zeros(B, 1, h, w, device=x_noisy.device, dtype=x_noisy.dtype)
            if self.training and torch.rand(1).item() > 0.5:
                with torch.no_grad():
                    cond_z = {
                        "c_concat":    [torch.cat([c_concat_base, sigma_sc], dim=1)],
                        "c_crossattn": cond["c_crossattn"],
                        **da3_for_cond,
                    }
                    eps_first = self.apply_model(x_noisy, t, cond_z)
                    z0_sigma_first = (
                        x_noisy[:, 4:5] - sqrt_1m_abar * eps_first[:, 4:5]
                    ) / sqrt_abar.clamp(min=1e-8)
                    sigma_sc = z0_sigma_first.detach()

            cond_final = {
                "c_concat":    [torch.cat([c_concat_base, sigma_sc], dim=1)],  # [B,9/13,h,w]
                "c_crossattn": cond["c_crossattn"],
                **da3_for_cond,
            }
            model_output = self.apply_model(x_noisy, t, cond_final)   # [B, 5, h, w]

        if self.parameterization != "eps":
            raise NotImplementedError(
                "DisentangledLatentDiffusion requires parameterization='eps'"
            )

        # ── σ-mask readout (mask-only training without a segmentation UNet) ─
        # The amodal mask is read directly off the one-step denoised σ channel;
        # gradient reaches the LoRA adapters and the DisentangledHead σ branch
        # (the same one-step-x̂₀ gradient path the latent-first ablation uses).
        if self.sigma_mask_loss and not seg_active:
            if sigma_gt_hires is None:
                raise RuntimeError("sigma_mask_loss requires sigma_gt_hires in conditioning")
            z0_sigma = (
                x_noisy[:, 4:5] - sqrt_1m_abar * model_output[:, 4:5]
            ) / sqrt_abar.clamp(min=1e-8)

            seg_target = sigma_gt_hires.to(device=z0_sigma.device, dtype=z0_sigma.dtype)
            if seg_target.dim() == 3:
                seg_target = seg_target.unsqueeze(1)
            seg_target = (seg_target > 0.5).float()

            # Temperature turns the small-magnitude SDF σ into usable BCE
            # logits; the sign is unchanged, so the eval-time sigmoid(σ)>0.5
            # readout stays consistent with training.
            pred_logits = F.interpolate(
                z0_sigma,
                size=seg_target.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ) / max(self.sigma_mask_temperature, 1e-6)

            # Option C — scheme a: far-edge band weighting on the finetune BCE
            # (defaults keep this off: sigma_aux_boundary_weight=0).
            # The visible mask is also an input of the SigmaHRHead refiner.
            ft_visible_hires = None
            if (self.sigma_aux_boundary_weight > 0.0 or self.band_coord_enabled
                    or self.sigma_hr_head is not None):
                ft_visible_hires = self._visible_mask_to_binary(
                    visible_mask=cond.get("_visible_mask_raw"),
                    target_hw=seg_target.shape[-2:],
                    device=seg_target.device,
                )
            ft_pixel_weight = None
            if self.sigma_aux_boundary_weight > 0.0 and ft_visible_hires is not None:
                ft_pixel_weight = self._make_far_edge_weight(seg_target, ft_visible_hires)

            # ── SigmaHRHead: full-resolution refinement of the σ readout ──
            # The main BCE/dice/metrics then supervise the refined logits; the
            # coarse (pre-refinement) logits keep a reduced anchor loss below.
            coarse_logits = pred_logits
            if self.sigma_hr_head is not None:
                rgb_raw = cond.get("_da3_rgb_raw")
                if rgb_raw is None:
                    raise RuntimeError("sigma_hr_head requires _da3_rgb_raw in conditioning")
                rgb_raw = rgb_raw.to(device=pred_logits.device, dtype=pred_logits.dtype)
                if rgb_raw.shape[0] != pred_logits.shape[0]:
                    rgb_raw = rgb_raw[: pred_logits.shape[0]]
                if rgb_raw.shape[-2:] != seg_target.shape[-2:]:
                    rgb_raw = F.interpolate(
                        rgb_raw, size=seg_target.shape[-2:],
                        mode="bilinear", align_corners=False,
                    )
                vis_in = ft_visible_hires
                if vis_in is None:
                    vis_in = torch.zeros_like(seg_target)
                vis_in = vis_in.to(dtype=pred_logits.dtype)
                if vis_in.shape[0] != pred_logits.shape[0]:
                    vis_in = vis_in[: pred_logits.shape[0]]
                pred_logits = self.sigma_hr_head(coarse_logits, rgb_raw, vis_in)

            bce, bce_pos_weight = self._segmentation_bce_loss(
                pred_logits, seg_target, pixel_weight=ft_pixel_weight
            )
            probs = torch.sigmoid(pred_logits)
            intersection = (probs * seg_target).sum(dim=(1, 2, 3))
            denom = probs.sum(dim=(1, 2, 3)) + seg_target.sum(dim=(1, 2, 3))
            dice = 1.0 - (2.0 * intersection + 1e-6) / (denom + 1e-6)
            mask_loss = (
                self.segmentation_unet_loss_weight * bce
                + self.segmentation_unet_dice_weight * dice.mean()
            )

            # Coarse anchor: keep the σ latent channel itself mask-shaped so
            # the raw sigmoid(σ) readout and the self-conditioning semantics
            # survive the refinement (otherwise all shape fidelity could
            # migrate into the HR head and σ degrade to a hint channel).
            coarse_anchor = None
            if self.sigma_hr_head is not None and self.sigma_hr_coarse_weight > 0.0:
                bce_c, _ = self._segmentation_bce_loss(
                    coarse_logits, seg_target, pixel_weight=ft_pixel_weight
                )
                probs_c = torch.sigmoid(coarse_logits)
                inter_c = (probs_c * seg_target).sum(dim=(1, 2, 3))
                denom_c = probs_c.sum(dim=(1, 2, 3)) + seg_target.sum(dim=(1, 2, 3))
                dice_c = 1.0 - (2.0 * inter_c + 1e-6) / (denom_c + 1e-6)
                coarse_anchor = (
                    self.segmentation_unet_loss_weight * bce_c
                    + self.segmentation_unet_dice_weight * dice_c.mean()
                )
                mask_loss = mask_loss + self.sigma_hr_coarse_weight * coarse_anchor

            # Option C — scheme b: band-coordinate aux loss on the stashed head
            # logits. No w_t gating — consistent with the main finetune mask
            # loss, which is likewise unweighted across timesteps.
            band_loss = None
            if self.band_coord_enabled:
                bc_logits = getattr(
                    self.model.diffusion_model.disentangled_head,
                    "last_band_coord_logits", None,
                )
                if bc_logits is not None and ft_visible_hires is not None:
                    r_gt, r_valid = self._make_band_coord_target(seg_target, ft_visible_hires)
                    bc_hires = F.interpolate(
                        bc_logits,
                        size=seg_target.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                    w_map = r_valid * (1.0 + self.band_coord_far_weight * r_gt)
                    bce_bc = F.binary_cross_entropy_with_logits(
                        bc_hires, r_gt, reduction="none"
                    )
                    band_loss = (w_map * bce_bc).sum() / w_map.sum().clamp(min=1.0)
                    mask_loss = mask_loss + self.band_coord_loss_weight * band_loss
                elif bc_logits is not None:
                    # Keep the head in the autograd graph (zero gradient) so
                    # DDP with find_unused_parameters=false does not error.
                    mask_loss = mask_loss + 0.0 * bc_logits.sum()

            pred_bin = (probs > 0.5).float()
            union = ((pred_bin + seg_target) > 0).float().sum(dim=(1, 2, 3))
            inter_bin = (pred_bin * seg_target).sum(dim=(1, 2, 3))
            valid = union > 0
            miou = torch.where(valid, inter_bin / union.clamp(min=1e-6), torch.ones_like(union)).mean()
            visible_target = self._visible_mask_to_binary(
                visible_mask=cond.get("_visible_mask_raw"),
                target_hw=seg_target.shape[-2:],
                device=seg_target.device,
            )
            if visible_target is None:
                visible_target = seg_target
            else:
                visible_target = visible_target.to(dtype=seg_target.dtype) * seg_target
            invisible_target = (seg_target > 0.5).float() * (1.0 - (visible_target > 0.5).float())
            pred_invisible = pred_bin * (1.0 - (visible_target > 0.5).float())
            invisible_inter = (pred_invisible * invisible_target).sum()
            invisible_union = ((pred_invisible + invisible_target) > 0).float().sum()
            invisible_micro_miou = torch.where(
                invisible_union > 0,
                invisible_inter / invisible_union.clamp(min=1e-6),
                torch.ones_like(invisible_union),
            )

            prefix = "train" if self.training else "val"
            loss_dict = {
                f"{prefix}/loss_mask_bce": bce.detach(),
                f"{prefix}/loss_mask_bce_pos_weight": bce_pos_weight.detach(),
                f"{prefix}/loss_mask_dice": dice.mean().detach(),
                f"{prefix}/loss_mask": mask_loss.detach(),
                f"{prefix}/miou_amodal": miou.detach(),
                f"{prefix}/invisible_micro_miou": invisible_micro_miou.detach(),
                f"{prefix}/loss_total": mask_loss.detach(),
                f"{prefix}/loss_simple": mask_loss.detach(),
            }
            if band_loss is not None:
                loss_dict[f"{prefix}/loss_band_coord"] = band_loss.detach()
            if coarse_anchor is not None:
                loss_dict[f"{prefix}/loss_mask_coarse"] = coarse_anchor.detach()
            if prefix == "val":
                loss_dict[f"{prefix}/invisible_inter"] = invisible_inter.detach()
                loss_dict[f"{prefix}/invisible_union"] = invisible_union.detach()
            return mask_loss, loss_dict

        if seg_active:
            if sigma_gt_hires is None:
                raise RuntimeError("segmentation_unet_enabled requires sigma_gt_hires in conditioning")
            if seg_input_mode == "seg-first":
                # Segmentation-first ablation: occluded input RGB, no completion.
                x0_img = cond.get("_da3_rgb_raw")
                if x0_img is None:
                    raise RuntimeError("seg-first mode requires _da3_rgb_raw in conditioning")
                x0_img = x0_img.detach()  # [B, 3, H, W] in [-1, 1]
            elif seg_input_mode == "ddim-latent":
                # Exact train/inference input alignment: sample the frozen
                # Stage-1 joint diffusion trajectory, then train only the
                # segmentation UNet on [RGB latent(4)(+sigma), optional
                # observed z_occ(4), Mv(1)].
                # Unlike latent-first's one-step sigma estimate, this sigma is
                # model-generated, so no GT-copy dropout is needed.
                # Take the same n_lat channels the SegUNet stem was built for
                # (4, or 5 with include_sigma). The joint sample is always 5ch;
                # feeding all 5 into a 4-channel stem would size-mismatch.
                n_lat = 5 if self.segmentation_unet_include_sigma else 4
                if self.segmentation_unet_disable_completion_prior:
                    # Zero only the generated completion slots. z_occ, Mv and
                    # predicted b+ are appended below exactly as in champion,
                    # so this removes one source without changing capacity.
                    x0_img = torch.zeros(
                        B,
                        n_lat,
                        *sigma_gt_hires.shape[-2:],
                        device=sigma_gt_hires.device,
                        dtype=sigma_gt_hires.dtype,
                    )
                else:
                    sampled_z0 = self._sample_segmentation_ddim_latent(cond, B)
                    x0_img = F.interpolate(
                        sampled_z0[:, :n_lat],
                        size=sigma_gt_hires.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
            else:
                train_diffusion_lora = (
                    self.training and self.mask_only_loss and getattr(self, "lora_rank", 0) > 0
                )
                decode_context = nullcontext() if train_diffusion_lora else torch.no_grad()
                with decode_context:
                    x0_pred = (
                        x_noisy - sqrt_1m_abar * model_output
                    ) / sqrt_abar.clamp(min=1e-8)
                    if seg_input_mode == "latent-first":
                        # Latent-first ablation: RGB latent, upsampled to pixel
                        # resolution so geometry fusion sees the same spatial
                        # grid. include_sigma adds the joint latent's sigma
                        # channel — but the one-step x̂0 sigma at low t is nearly
                        # the GT mask (the leak the 4ch row avoids), so it is
                        # dropped per-sample during training to block the copy
                        # shortcut; at inference the channel is the genuinely
                        # sampled sigma and is always present.
                        n_lat = 5 if self.segmentation_unet_include_sigma else 4
                        lat = x0_pred[:, :n_lat]
                        if n_lat == 5 and self.training and self.segmentation_unet_sigma_dropout > 0.0:
                            keep = (
                                torch.rand(lat.shape[0], 1, 1, 1, device=lat.device)
                                >= self.segmentation_unet_sigma_dropout
                            ).to(lat.dtype)
                            lat = torch.cat([lat[:, :4], lat[:, 4:5] * keep], dim=1)
                        if self.segmentation_unet_arch == "latent_decoder":
                            x0_img = lat  # decoder-only head upsamples internally
                        else:
                            x0_img = F.interpolate(
                                lat,
                                size=sigma_gt_hires.shape[-2:],
                                mode="bilinear",
                                align_corners=False,
                            )  # [B, 4/5, H, W]
                    else:
                        x0_img = self.decode_first_stage(x0_pred)  # [B, 3, H, W]
                    if not train_diffusion_lora:
                        x0_img = x0_img.detach()

            if self.segmentation_unet_include_z_occ:
                c_concat = cond.get("c_concat")
                if not isinstance(c_concat, (list, tuple)) or not c_concat:
                    raise RuntimeError(
                        "segmentation_unet_include_z_occ requires cond['c_concat']"
                    )
                z_occ = c_concat[0]
                if z_occ.dim() != 4 or z_occ.shape[1] < 4:
                    raise RuntimeError(
                        "segmentation_unet_include_z_occ expected E_occ in the "
                        f"first four c_concat channels, got {tuple(z_occ.shape)}"
                    )
                z_occ = z_occ[:, :4].detach().to(
                    device=x0_img.device, dtype=x0_img.dtype
                )
                if z_occ.shape[0] != x0_img.shape[0]:
                    if z_occ.shape[0] == 1:
                        z_occ = z_occ.expand(x0_img.shape[0], -1, -1, -1)
                    else:
                        raise RuntimeError(
                            "z_occ/sample batch mismatch: "
                            f"{z_occ.shape[0]} vs {x0_img.shape[0]}"
                        )
                if z_occ.shape[-2:] != x0_img.shape[-2:]:
                    z_occ = F.interpolate(
                        z_occ,
                        size=x0_img.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                # Fixed channel order for train/eval/checkpoint preflight:
                # sampled RGB(4), sampled sigma(1), z_occ(4), Mv(1), b+/geometry.
                x0_img = torch.cat([x0_img, z_occ], dim=1)

            amodal_target = sigma_gt_hires.to(
                device=x0_img.device, dtype=x0_img.dtype
            )
            if amodal_target.dim() == 3:
                amodal_target = amodal_target.unsqueeze(1)
            amodal_target = (amodal_target > 0.5).float()
            visible_binary = self._visible_mask_to_binary(
                visible_mask=cond.get("_visible_mask_raw"),
                target_hw=amodal_target.shape[-2:],
                device=amodal_target.device,
            )
            if visible_binary is None:
                if self.segmentation_unet_target_mode == "invisible":
                    raise RuntimeError(
                        "invisible SegUNet target requires a parseable visible mask"
                    )
                visible_binary = amodal_target
            visible_binary = (visible_binary > 0.5).to(amodal_target.dtype)
            outside_visible = 1.0 - visible_binary

            seg_pixel_weight = None
            seg_sample_weight = None
            if self.segmentation_unet_target_mode == "invisible":
                seg_target = amodal_target * outside_visible
                # The residual output is undefined inside the known visible
                # region. Do not spend loss capacity forcing those logits to 0.
                seg_pixel_weight = outside_visible
                has_invisible = (
                    seg_target.sum(dim=(1, 2, 3)) > 0
                ).to(seg_target.dtype)
                empty_weight = self.segmentation_unet_invisible_empty_weight
                seg_sample_weight = (
                    has_invisible + (1.0 - has_invisible) * empty_weight
                )
            else:
                # Historical task and loss, unchanged unless the opt-in mode
                # above is selected.
                seg_target = amodal_target

            geom_cond = None
            if self.segmentation_unet_geom_enabled:
                if da3_feat is None and self.segmentation_unet_geom_source == "da3":
                    raise RuntimeError("segmentation_unet_geom_enabled requires DA3 features")
                geom_cond = self._prepare_segmentation_geometry(
                    geometry=da3_feat,
                    visible_mask=cond.get("_visible_mask_raw"),
                    device=x0_img.device,
                    batch_size=x0_img.shape[0],
                    dtype=x0_img.dtype,
                    image=cond.get("_da3_rgb_raw"),
                )

            x_causal_in = None
            if self.segmentation_unet_causal_enabled:
                mv_binary = self._visible_mask_to_binary(
                    visible_mask=cond.get("_visible_mask_raw"),
                    target_hw=x0_img.shape[-2:],
                    device=x0_img.device,
                )  # [B, 1, H, W]
                x_seg_in = torch.cat([x0_img, mv_binary], dim=1)  # [B, 4, H, W]: full path cat([X, Mv])
                # Stochastic modality dropout: per-sample, zero out RGB with prob p.
                # p < 1 ensures X-channel weights receive gradient from L_causal when RGB is present,
                # preventing the encoder from ignoring the CRL constraint on X channels.
                p = self.segmentation_unet_causal_dropout_prob
                drop = (torch.rand(x0_img.shape[0], 1, 1, 1, device=x0_img.device) < p).to(x0_img.dtype)
                rgb_causal = x0_img * (1.0 - drop)  # [B, 3, H, W]: zeros where dropped, real RGB otherwise
                x_causal_in = torch.cat([rgb_causal, mv_binary], dim=1)  # [B, 4, H, W]
            elif self.segmentation_unet_include_mv:
                mv_binary = self._visible_mask_to_binary(
                    visible_mask=cond.get("_visible_mask_raw"),
                    target_hw=x0_img.shape[-2:],
                    device=x0_img.device,
                )  # [B, 1, H, W]
                if mv_binary is None:
                    raise RuntimeError(
                        "segmentation_unet_include_mv requires a parseable visible mask"
                    )
                # Same channel order causal mode uses: [x, Mv], geometry appended after.
                x_seg_in = torch.cat([x0_img, mv_binary.to(dtype=x0_img.dtype)], dim=1)
            else:
                x_seg_in = x0_img  # [B, 3, H, W]

            if self.segmentation_unet_pred_bplus_input:
                pred_bplus_in = self._stem_geometry_input(
                    image=cond.get("_da3_rgb_raw"),
                    visible_mask=cond.get("_visible_mask_raw"),
                    device=x_seg_in.device,
                    dtype=x_seg_in.dtype,
                )
                pred_bplus_in = self._geometry_as_input_channels(
                    pred_bplus_in, x_seg_in
                )
                x_seg_in = torch.cat([x_seg_in, pred_bplus_in], dim=1)
                if x_causal_in is not None:
                    x_causal_in = torch.cat([x_causal_in, pred_bplus_in], dim=1)

            if geom_cond is not None and self.segmentation_unet_geom_input_concat:
                geom_in = self._geometry_as_input_channels(geom_cond, x_seg_in)
                x_seg_in = torch.cat([x_seg_in, geom_in], dim=1)
                if x_causal_in is not None:
                    x_causal_in = torch.cat([x_causal_in, geom_in], dim=1)

            seg_result = self.segmentation_unet(
                x_seg_in,
                x_causal=x_causal_in,
                geometry=geom_cond,
                return_bplus=self.bplus_aux_enabled,
            )
            bplus_logits = None
            bplus_logits_causal = None
            if self.bplus_aux_enabled and x_causal_in is not None:
                pred_logits, pred_logits_causal, bplus_logits, bplus_logits_causal = seg_result
            elif self.bplus_aux_enabled:
                pred_logits, bplus_logits = seg_result
                pred_logits_causal = None
            elif isinstance(seg_result, tuple):
                pred_logits, pred_logits_causal = seg_result
            else:
                pred_logits, pred_logits_causal = seg_result, None

            if pred_logits.shape[-2:] != seg_target.shape[-2:]:
                pred_logits = F.interpolate(
                    pred_logits,
                    size=seg_target.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )

            bce, bce_pos_weight = self._segmentation_bce_loss(
                pred_logits,
                seg_target,
                pixel_weight=seg_pixel_weight,
                sample_weight=seg_sample_weight,
            )
            probs = torch.sigmoid(pred_logits)
            loss_probs = (
                probs * outside_visible
                if self.segmentation_unet_target_mode == "invisible"
                else probs
            )
            intersection = (loss_probs * seg_target).sum(dim=(1, 2, 3))
            denom = loss_probs.sum(dim=(1, 2, 3)) + seg_target.sum(dim=(1, 2, 3))
            dice = 1.0 - (2.0 * intersection + 1e-6) / (denom + 1e-6)
            if self.segmentation_unet_target_mode == "invisible":
                nonempty = seg_target.sum(dim=(1, 2, 3)) > 0
                if nonempty.any():
                    dice_loss = dice[nonempty].mean()
                else:
                    # Preserve a valid graph on all-empty batches; BCE remains
                    # the negative-only supervision for hallucinated residuals.
                    dice_loss = probs.sum() * 0.0
            else:
                dice_loss = dice.mean()
            mask_loss = (
                self.segmentation_unet_loss_weight * bce
                + self.segmentation_unet_dice_weight * dice_loss
            )

            # do-calculus constraint: causal path (Mv, G) must solve the task alone
            if pred_logits_causal is not None:
                if pred_logits_causal.shape[-2:] != seg_target.shape[-2:]:
                    pred_logits_causal = F.interpolate(
                        pred_logits_causal,
                        size=seg_target.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                bce_causal, _ = self._segmentation_bce_loss(
                    pred_logits_causal,
                    seg_target,
                    pixel_weight=seg_pixel_weight,
                    sample_weight=seg_sample_weight,
                )
                probs_causal = torch.sigmoid(pred_logits_causal)
                loss_probs_causal = (
                    probs_causal * outside_visible
                    if self.segmentation_unet_target_mode == "invisible"
                    else probs_causal
                )
                inter_c = (loss_probs_causal * seg_target).sum(dim=(1, 2, 3))
                denom_c = (
                    loss_probs_causal.sum(dim=(1, 2, 3))
                    + seg_target.sum(dim=(1, 2, 3))
                )
                dice_causal = 1.0 - (2.0 * inter_c + 1e-6) / (denom_c + 1e-6)
                if self.segmentation_unet_target_mode == "invisible":
                    nonempty_c = seg_target.sum(dim=(1, 2, 3)) > 0
                    if nonempty_c.any():
                        dice_causal_loss = dice_causal[nonempty_c].mean()
                    else:
                        dice_causal_loss = probs_causal.sum() * 0.0
                else:
                    dice_causal_loss = dice_causal.mean()
                mask_loss_causal = (
                    self.segmentation_unet_loss_weight * bce_causal
                    + self.segmentation_unet_dice_weight * dice_causal_loss
                )
                mask_loss = mask_loss + self.segmentation_unet_causal_lambda * mask_loss_causal

            bplus_loss = None
            bplus_bce = None
            bplus_dice = None
            bplus_pos_weight = None
            bplus_f1 = None
            if bplus_logits is not None:
                if bplus_logits.shape[-2:] != seg_target.shape[-2:]:
                    bplus_logits = F.interpolate(
                        bplus_logits,
                        size=seg_target.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                visible_for_bplus = visible_binary * amodal_target
                bplus_hard, bplus_target = self._make_bplus_targets(
                    amodal_target=amodal_target,
                    visible_target=visible_for_bplus,
                )
                bplus_bce, bplus_pos_weight = self._bplus_bce_loss(
                    bplus_logits, bplus_target
                )
                bplus_probs = torch.sigmoid(bplus_logits)
                bplus_intersection = (bplus_probs * bplus_target).sum(dim=(1, 2, 3))
                bplus_denom = (
                    bplus_probs.sum(dim=(1, 2, 3))
                    + bplus_target.sum(dim=(1, 2, 3))
                )
                bplus_dice = 1.0 - (
                    (2.0 * bplus_intersection + 1e-6) / (bplus_denom + 1e-6)
                ).mean()
                bplus_loss = (
                    self.bplus_aux_bce_weight * bplus_bce
                    + self.bplus_aux_dice_weight * bplus_dice
                )
                bplus_f1 = self._bplus_instance_f1(bplus_logits.detach(), bplus_hard)

            total_mask_loss = mask_loss
            if bplus_loss is not None:
                total_mask_loss = mask_loss + self.bplus_aux_loss_weight * bplus_loss

            pred_bin = (probs > 0.5).float()
            if self.segmentation_unet_target_mode == "invisible":
                pred_invisible = pred_bin * outside_visible
                pred_amodal = torch.clamp(visible_binary + pred_invisible, 0.0, 1.0)
            else:
                pred_amodal = pred_bin
                pred_invisible = pred_bin * outside_visible
            union = ((pred_amodal + amodal_target) > 0).float().sum(dim=(1, 2, 3))
            inter_bin = (pred_amodal * amodal_target).sum(dim=(1, 2, 3))
            valid = union > 0
            miou = torch.where(valid, inter_bin / union.clamp(min=1e-6), torch.ones_like(union)).mean()
            invisible_target = amodal_target * outside_visible
            invisible_inter = (pred_invisible * invisible_target).sum()
            invisible_union = ((pred_invisible + invisible_target) > 0).float().sum()
            invisible_micro_miou = torch.where(
                invisible_union > 0,
                invisible_inter / invisible_union.clamp(min=1e-6),
                torch.ones_like(invisible_union),
            )

            prefix = "train" if self.training else "val"
            loss_dict = {
                f"{prefix}/loss_mask_bce": bce.detach(),
                f"{prefix}/loss_mask_bce_pos_weight": bce_pos_weight.detach(),
                f"{prefix}/loss_mask_dice": dice_loss.detach(),
                f"{prefix}/loss_mask": mask_loss.detach(),
                f"{prefix}/miou_amodal": miou.detach(),
                f"{prefix}/invisible_micro_miou": invisible_micro_miou.detach(),
                f"{prefix}/loss_total": total_mask_loss.detach(),
                f"{prefix}/loss_simple": total_mask_loss.detach(),
            }
            if bplus_loss is not None:
                loss_dict.update({
                    f"{prefix}/loss_bplus_bce": bplus_bce.detach(),
                    f"{prefix}/loss_bplus_dice": bplus_dice.detach(),
                    f"{prefix}/loss_bplus": bplus_loss.detach(),
                    f"{prefix}/bplus_pos_weight": bplus_pos_weight.detach(),
                })
                if prefix == "train" and bplus_f1.numel() > 0:
                    loss_dict[f"{prefix}/bplus_f1"] = bplus_f1.mean().detach()
                elif prefix == "val" and bplus_f1.numel() > 0:
                    loss_dict[f"{prefix}/bplus_f1_sum"] = bplus_f1.sum().detach()
                    loss_dict[f"{prefix}/bplus_f1_count"] = bplus_f1.new_tensor(
                        float(bplus_f1.numel())
                    )
            if pred_logits_causal is not None:
                loss_dict[f"{prefix}/loss_mask_causal_bce"] = bce_causal.detach()
                loss_dict[f"{prefix}/loss_mask_causal_dice"] = dice_causal_loss.detach()
                loss_dict[f"{prefix}/loss_mask_causal"] = mask_loss_causal.detach()
            if prefix == "val":
                loss_dict[f"{prefix}/invisible_inter"] = invisible_inter.detach()
                loss_dict[f"{prefix}/invisible_union"] = invisible_union.detach()
            if self.mask_only_loss:
                return total_mask_loss, loss_dict

        # Hires binary GT pair for the boundary-supervision schemes (a/b).
        amodal_hires = None
        visible_hires = None
        if sigma_gt_hires is not None and (
            self.sigma_aux_boundary_weight > 0.0 or self.band_coord_enabled
        ):
            amodal_hires = sigma_gt_hires
            if amodal_hires.dim() == 3:
                amodal_hires = amodal_hires.unsqueeze(1)
            amodal_hires = (amodal_hires[:, :1] > 0.5).float()
            visible_hires = self._visible_mask_to_binary(
                visible_mask=cond.get("_visible_mask_raw"),
                target_hw=amodal_hires.shape[-2:],
                device=amodal_hires.device,
            )

        # Scheme a: far-edge band weight for the aux BCE.
        aux_weight_map = None
        if (
            self.sigma_aux_boundary_weight > 0.0
            and amodal_hires is not None
            and visible_hires is not None
        ):
            aux_weight_map = self._make_far_edge_weight(amodal_hires, visible_hires)

        L, components = disentangled_loss(
            eps_hat               = model_output,
            eps_gt                = noise,
            z_t_sigma             = x_noisy[:, 4:5],
            sqrt_alphas           = sqrt_abar,
            sqrt_one_minus_alphas = sqrt_1m_abar,
            alpha_bar             = alpha_bar,
            sigma_gt_hires        = sigma_gt_hires,
            lambda1               = self.lambda1,
            lambda2               = self.lambda2,
            aux_weight_map        = aux_weight_map,
        )

        # Scheme b: occlusion-band coordinate loss on the stashed head logits.
        if self.band_coord_enabled:
            bc_logits = getattr(
                self.model.diffusion_model.disentangled_head,
                "last_band_coord_logits", None,
            )
            if (
                bc_logits is not None
                and amodal_hires is not None
                and visible_hires is not None
            ):
                r_gt, r_valid = self._make_band_coord_target(amodal_hires, visible_hires)
                bc_hires = F.interpolate(
                    bc_logits,
                    size=amodal_hires.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                # soft-label BCE on the band, weighted toward the far edge
                # (w = 1 + far_weight * r) — same motive as scheme a.
                w_map = r_valid * (1.0 + self.band_coord_far_weight * r_gt)
                bce_map = F.binary_cross_entropy_with_logits(
                    bc_hires, r_gt, reduction="none"
                )
                L_band = (w_map * bce_map).sum() / w_map.sum().clamp(min=1.0)
                w_t = alpha_bar[:, :1].mean()
                L = L + self.band_coord_loss_weight * w_t * L_band
                components["loss_band_coord"] = L_band.detach()
                components["loss_total"] = L.detach()
            elif bc_logits is not None:
                # Keep the head in the autograd graph (zero gradient) so DDP
                # with find_unused_parameters=false does not error on batches
                # without usable band targets.
                L = L + 0.0 * bc_logits.sum()

        prefix = "train" if self.training else "val"
        loss_dict = {f"{prefix}/{k}": v for k, v in components.items()}
        if self.segmentation_unet_enabled and self.segmentation_unet is not None:
            if self.segmentation_unet_mask_loss_time_weighted:
                # Same w_t=alpha_bar_t precedent as L_band above: at high t the
                # single-step x0_pred this branch reads (and any include_sigma
                # channel derived from it) is a poor reconstruction, so batches
                # sampled there shouldn't train mask_loss as hard as low-t ones.
                mask_w_t = alpha_bar[:, :1].mean().clamp(min=1e-6) ** self.segmentation_unet_mask_loss_time_weight_power
                L = L + mask_w_t * total_mask_loss
                loss_dict[f"{prefix}/loss_mask_time_weight"] = mask_w_t.detach()
            else:
                L = L + total_mask_loss
            loss_dict.update({
                f"{prefix}/loss_mask_bce": bce.detach(),
                f"{prefix}/loss_mask_bce_pos_weight": bce_pos_weight.detach(),
                f"{prefix}/loss_mask_dice": dice_loss.detach(),
                f"{prefix}/loss_mask": mask_loss.detach(),
                f"{prefix}/miou_amodal": miou.detach(),
                f"{prefix}/invisible_micro_miou": invisible_micro_miou.detach(),
                f"{prefix}/loss_total": L.detach(),
            })
            if bplus_loss is not None:
                loss_dict.update({
                    f"{prefix}/loss_bplus_bce": bplus_bce.detach(),
                    f"{prefix}/loss_bplus_dice": bplus_dice.detach(),
                    f"{prefix}/loss_bplus": bplus_loss.detach(),
                    f"{prefix}/bplus_pos_weight": bplus_pos_weight.detach(),
                })
            if pred_logits_causal is not None:
                loss_dict[f"{prefix}/loss_mask_causal_bce"] = bce_causal.detach()
                loss_dict[f"{prefix}/loss_mask_causal_dice"] = dice_causal_loss.detach()
                loss_dict[f"{prefix}/loss_mask_causal"] = mask_loss_causal.detach()
            if prefix == "val":
                loss_dict[f"{prefix}/invisible_inter"] = invisible_inter.detach()
                loss_dict[f"{prefix}/invisible_union"] = invisible_union.detach()
        loss_dict[f"{prefix}/loss_simple"] = L.detach()
        return L, loss_dict

    def init_from_ckpt(self, path, ignore_keys=None):
        """Load pix2gestalt ckpt (12-in / 4-out) into this 14-in / 5-out model.

        Zero-pads the first-conv weight along the input-channel dimension so that
        new channels 12-13 start with zero influence (ControlNet-style warm start).

        Shape trace:
            sd[first_conv_key]  [320, 12, 3, 3]
            pad                 [320,  2, 3, 3]  zeros
            cat(sd, pad, dim=1) [320, 14, 3, 3]  loaded into model
        """
        if ignore_keys is None:
            ignore_keys = []
        sd = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]

        # Both the live weight and its EMA copy need zero-padding.
        # EMA key uses flattened naming (dots replaced): model_ema.diffusion_modelinput_blocks00weight
        first_conv_keys = [
            "model.diffusion_model.input_blocks.0.0.weight",
            "model_ema.diffusion_modelinput_blocks00weight",
        ]
        target_in = self.model.diffusion_model.in_channels   # 14
        for first_conv_key in first_conv_keys:
            if first_conv_key not in sd:
                continue
            w = sd[first_conv_key]
            if w.shape[1] < target_in:
                # The new channels are NOT appended at the end: the stem reads
                #   [z_rgb(4)] [z_sigma(1)] [E_occ(4)] [E_vis(4)] [sigma_sc(1)]
                # because xc = cat([z] + c_concat) with z = cat([z_r, z_sigma])
                # and c_concat = cat(E_occ, E_vis, sigma_sc). pix2gestalt's stem
                # is [z_rgb(4)] [E_occ(4)] [E_vis(4)]. Appending two zero columns
                # therefore shifted every conditioning channel by one, so
                # z_sigma inherited E_occ's first-channel weights and E_vis's
                # last channel was zeroed. Copy each old block to the position
                # it actually occupies now and leave only the genuinely new
                # slots at zero.
                new_w = torch.zeros(w.shape[0], target_in, *w.shape[2:], dtype=w.dtype)
                n_lat = int(self.channels)          # 4 (pix2gestalt) or 5 (+sigma)
                n_old_lat = 4
                n_cond = min(w.shape[1] - n_old_lat, target_in - n_lat)
                new_w[:, :n_old_lat] = w[:, :n_old_lat]                      # z_rgb
                new_w[:, n_lat:n_lat + n_cond] = w[:, n_old_lat:n_old_lat + n_cond]
                sd[first_conv_key] = new_w
                print(
                    f"[DisentangledLatentDiffusion] remapped {first_conv_key} "
                    f"from {w.shape[1]} to {target_in} input channels "
                    f"(z_rgb[0:{n_old_lat}] kept, conditioning moved to "
                    f"[{n_lat}:{n_lat + n_cond}], new slots zeroed)"
                )

        # pix2gestalt's output block is `out = GroupNorm -> SiLU -> Conv3x3`.
        # DisentangledHead replaces `out` entirely, so without this remap those
        # pretrained weights are dropped (they show up as "unexpected") and the
        # RGB branch is relearned from scratch. Only valid when the head was
        # built with pix2gestalt_head_warmstart, where r_conv is 3x3 and the
        # residual block is identity at init.
        head = getattr(self.model.diffusion_model, "disentangled_head", None)
        if head is not None and getattr(head, "pix2gestalt_head_warmstart", False):
            # The EMA copy is remapped too: LitEma clones parameters at
            # construction, i.e. before this loader runs, so leaving its head
            # buffers untouched would pair pretrained live weights with a
            # randomly initialised EMA shadow and corrupt EMA-based validation
            # and checkpoint selection for the first epochs. LitEma flattens
            # names by dropping dots (ema.py: name.replace('.', '')).
            remap = {
                "model.diffusion_model.out.0.weight": "model.diffusion_model.disentangled_head.r_norm.weight",
                "model.diffusion_model.out.0.bias":   "model.diffusion_model.disentangled_head.r_norm.bias",
                "model.diffusion_model.out.2.weight": "model.diffusion_model.disentangled_head.r_conv.weight",
                "model.diffusion_model.out.2.bias":   "model.diffusion_model.disentangled_head.r_conv.bias",
                "model_ema.diffusion_modelout0weight": "model_ema.diffusion_modeldisentangled_headr_normweight",
                "model_ema.diffusion_modelout0bias":   "model_ema.diffusion_modeldisentangled_headr_normbias",
                "model_ema.diffusion_modelout2weight": "model_ema.diffusion_modeldisentangled_headr_convweight",
                "model_ema.diffusion_modelout2bias":   "model_ema.diffusion_modeldisentangled_headr_convbias",
            }
            moved = 0
            for old_key, new_key in remap.items():
                if old_key not in sd:
                    continue
                target = self.state_dict().get(new_key)
                if target is None or target.shape != sd[old_key].shape:
                    print(
                        f"[DisentangledLatentDiffusion] WARNING: cannot map {old_key} "
                        f"-> {new_key} (shape {tuple(sd[old_key].shape)} vs "
                        f"{tuple(target.shape) if target is not None else None}); "
                        "the RGB head will not inherit pix2gestalt weights"
                    )
                    continue
                sd[new_key] = sd.pop(old_key)
                moved += 1
            if moved:
                print(
                    f"[DisentangledLatentDiffusion] migrated {moved} pix2gestalt "
                    "output-block tensors into the DisentangledHead RGB branch"
                )

        for k in list(sd.keys()):
            for ik in ignore_keys:
                if k.startswith(ik):
                    del sd[k]
                    break

        missing, unexpected = self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}: {len(missing)} missing, {len(unexpected)} unexpected")
        if missing:
            print(f"  Missing (DisentangledHead weights, expected): {missing[:10]}")
        if unexpected:
            print(f"  Unexpected: {unexpected[:5]}")

    @torch.no_grad()
    def sample_log(self, cond, batch_size, ddim, ddim_steps, **kwargs):
        """
        Before handing to the DDIM sampler:
          1. Strip internal training-only keys.
          2. For Path 1, materialize geom_enc from da3_feat + visible mask.
          3. For Path 2, preserve da3_feat so the σ-head DA3 projection is used.
          4. Pad c_concat with the sigma_sc slot.
          5. During DDIM sampling, update that slot after every step from the
             current pred_x0 sigma channel (for both CFG branches).

        Shape trace:
            no DA3 concat:  [B, 8, h, w]  → [B, 9, h, w]
            DA3 concat:     [B, 8, h, w]  → [B,12, h, w] → [B,13,h,w]
        """
        base_ch = self._c_concat_base_ch   # 8 or 12
        cond_da3_feat = cond.get("da3_feat") if isinstance(cond, dict) else None

        def _clean(d, da3_fallback=None, include_geom=True):
            """Strip internal keys and pad c_concat with the sigma_sc slot.

            cond from get_input() always has 8ch c_concat (from parent, before geom_enc).
            For Path 1 (base_ch=12): compute geom_enc before padding.
            For Path 2 / baseline (base_ch=8): pad from 8 → 9ch.
            include_geom=False: skip geom_enc (zero-pad instead) for CFG uncond.
            """
            if not isinstance(d, dict):
                return d

            # da3_feat_p1: used for Path 1 c_concat; None when include_geom=False.
            # da3_feat_p2: used for Path 2 sigma head; passed independently.
            da3_feat_all = d.get("da3_feat", da3_fallback)
            da3_feat_p1  = da3_feat_all if include_geom else None
            visible_mask = d.get("_visible_mask_raw")

            d = {k: v for k, v in d.items()
                 if k not in ("sigma_gt_hires", "_cfg_input_mask", "_visible_mask_raw", "_da3_rgb_raw", "da3_feat")}

            if "c_concat" in d:
                cb = d["c_concat"][0]

                if self.use_da3_concat and da3_feat_p1 is not None and cb.shape[1] == 8:
                    _dt = cb.dtype
                    geom_enc = self.geom_adapter(
                        da3_feat_p1.to(device=cb.device, dtype=_dt),
                        visible_mask.to(device=cb.device, dtype=_dt) if visible_mask is not None else None,
                    )
                    cb = torch.cat([cb, geom_enc], dim=1)

                # Four-channel pix2gestalt ablations have no sigma branch and
                # therefore no self-conditioning slot.
                target_ch = base_ch + (0 if self.disable_sigma_branch else 1)
                pad_ch = target_ch - cb.shape[1]
                if pad_ch > 0:
                    sc = torch.zeros(
                        cb.shape[0], pad_ch, *cb.shape[2:],
                        device=cb.device, dtype=cb.dtype,
                    )
                    cb = torch.cat([cb, sc], dim=1)
                d["c_concat"] = [cb]

            if self.use_da3_sigma_head and da3_feat_all is not None:
                d["da3_feat"] = da3_feat_all
            return d

        cond = _clean(cond)

        # Also clean unconditional_conditioning if supplied (CFG path).
        uc = kwargs.get("unconditional_conditioning")
        if uc is not None:
            uc = _clean(
                uc,
                da3_fallback=cond_da3_feat,
                include_geom=False,
            )
            kwargs["unconditional_conditioning"] = uc

        if ddim and not self.disable_sigma_branch:
            user_callback = kwargs.pop("callback", None)

            def _sigma_self_conditioning_callback(i, img, pred_x0):
                """Feed this step's sigma x0 estimate into the next DDIM step."""
                sigma_sc = pred_x0[:, 4:5].detach().clamp(-3.0, 3.0)

                # Self-conditioning is trajectory state, not an external CFG
                # condition.  Both branches must receive the same sigma_sc so
                # classifier-free guidance only measures external conditioning.
                cond_cb = cond["c_concat"][0]
                cond["c_concat"][0] = torch.cat(
                    [cond_cb[:, :base_ch], sigma_sc.to(cond_cb.dtype)], dim=1
                )
                if uc is not None:
                    uc_cb = uc["c_concat"][0]
                    uc["c_concat"][0] = torch.cat(
                        [uc_cb[:, :base_ch], sigma_sc.to(uc_cb.dtype)], dim=1
                    )

                if user_callback is not None:
                    callback_result = user_callback(i, img, pred_x0)
                    if callback_result is not None:
                        img = callback_result
                return img

            kwargs["callback"] = _sigma_self_conditioning_callback

        return super().sample_log(cond, batch_size, ddim, ddim_steps, **kwargs)
