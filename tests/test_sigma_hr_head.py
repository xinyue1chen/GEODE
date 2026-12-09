"""Unit tests for SigmaHRHead (full-resolution sigma readout refinement).

Run on the cluster:
    python -m pytest tests/test_sigma_hr_head.py -v
"""

import torch

from ldm.modules.disentangled_head import SigmaHRHead


def test_warm_start_is_identity():
    """Zero-init output conv => refined logits == plain bilinear readout."""
    torch.manual_seed(0)
    head = SigmaHRHead()
    s = torch.randn(2, 1, 256, 256)
    img = torch.randn(2, 3, 256, 256)
    vis = (torch.rand(2, 1, 256, 256) > 0.5).float()
    out = head(s, img, vis)
    assert out.shape == (2, 1, 256, 256)
    assert torch.equal(out, s)


def test_gradients_flow_to_input_and_weights():
    """Gradient must reach both the sigma logits (-> LoRA path) and the head."""
    torch.manual_seed(0)
    head = SigmaHRHead()
    torch.nn.init.normal_(head.out_conv.weight, std=0.01)  # break zero-init
    s = torch.randn(2, 1, 64, 64, requires_grad=True)
    img = torch.randn(2, 3, 64, 64)
    vis = torch.zeros(2, 1, 64, 64)
    head(s, img, vis).mean().backward()
    assert s.grad is not None and s.grad.abs().sum() > 0
    assert head.stem.weight.grad is not None
    assert head.stem.weight.grad.abs().sum() > 0


def test_odd_spatial_sizes():
    """Skip connections must survive sizes not divisible by 4."""
    head = SigmaHRHead()
    s = torch.randn(1, 1, 250, 202)
    img = torch.randn(1, 3, 250, 202)
    vis = torch.zeros(1, 1, 250, 202)
    out = head(s, img, vis)
    assert out.shape == (1, 1, 250, 202)


def test_param_count_is_light():
    n = sum(p.numel() for p in SigmaHRHead().parameters())
    assert n < 2_000_000, f"SigmaHRHead unexpectedly heavy: {n/1e6:.2f}M params"
