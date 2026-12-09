"""Unit tests for LatentMaskDecoder (decoder-only latent-first mask readout).

Run on the cluster:
    python -m pytest tests/test_latent_mask_decoder.py -v
"""

import pytest
import torch

from ldm.modules.disentangled_head import LatentMaskDecoder


def test_output_is_x8_upsampled():
    dec = LatentMaskDecoder(in_channels=5)
    z = torch.randn(2, 5, 32, 32)
    out = dec(z)
    assert out.shape == (2, 1, 256, 256)


def test_4ch_variant():
    dec = LatentMaskDecoder(in_channels=4)
    out = dec(torch.randn(1, 4, 32, 32))
    assert out.shape == (1, 1, 256, 256)


def test_rejects_unsupported_extras():
    dec = LatentMaskDecoder(in_channels=5)
    z = torch.randn(1, 5, 32, 32)
    with pytest.raises(ValueError):
        dec(z, geometry=torch.randn(1, 8, 32, 32))
    with pytest.raises(ValueError):
        dec(z, x_causal=z)
    with pytest.raises(ValueError):
        dec(z, return_bplus=True)


def test_gradients_flow():
    dec = LatentMaskDecoder(in_channels=5)
    z = torch.randn(1, 5, 32, 32, requires_grad=True)
    dec(z).mean().backward()
    assert z.grad is not None and z.grad.abs().sum() > 0


def test_param_count_is_light():
    n = sum(p.numel() for p in LatentMaskDecoder(in_channels=5).parameters())
    assert n < 3_000_000, f"LatentMaskDecoder unexpectedly heavy: {n/1e6:.2f}M params"
