"""Unit tests for the SegUNet stem geometry source (predicted b+ vs DA3 depth).

The depth arm is the missing ablation cell: Diffusion-VAS conditions its mask
decoder on a scalar pseudo-depth map, so refuting *feature fusion* does not
refute *depth-channel conditioning*. These tests pin the properties that make
the two arms a controlled comparison:

  - the depth channel is 1 channel, like the b+ channel it replaces;
  - it lands in [0, 1] under Diffusion-VAS's min/max normalisation, i.e. the
    same numeric range as the sigmoid b+ map, so the stem's input statistics do
    not shift with the content;
  - normalisation is per sample, never across the batch;
  - "robust" reproduces exp2's median/MAD depth channel exactly;
  - the depth arm never touches the frozen exp2 predictor or the visible mask.

DA3 itself is stubbed, so these run without the depth-anything stack.

Run on the cluster:
    python -m pytest tests/test_stem_geom_source.py -v
"""

import sys
import types

import pytest
import torch
import torch.nn.functional as F

from ldm.models.diffusion.ddpm import DisentangledLatentDiffusion
from ldm.models.experiment2_geometry import Experiment2GeometryModule


DEPTH_INPUT = DisentangledLatentDiffusion._da3_depth_input
STEM_INPUT = DisentangledLatentDiffusion._stem_geometry_input


class _FakeModel:
    """Stands in for the loaded DA3 model handle; never called directly."""


def _stub_da3(monkeypatch, depth):
    """Install a da3_utils stub whose depth extractor returns `depth` [B,1,H,W]."""
    calls = {"n": 0, "kwargs": None}

    def extract_da3_depth_batch(**kwargs):
        calls["n"] += 1
        calls["kwargs"] = kwargs
        return depth.clone()

    stub = types.ModuleType("da3_utils")
    stub.load_da3_model = lambda **kwargs: _FakeModel()
    stub.extract_da3_depth_batch = extract_da3_depth_batch
    monkeypatch.setitem(sys.modules, "da3_utils", stub)
    return calls


def _fake_self(norm="minmax", source="da3_depth"):
    return types.SimpleNamespace(
        segmentation_unet_stem_depth_norm=norm,
        segmentation_unet_stem_geom_source=source,
        da3_model_dir="depth-anything/DA3MONO-LARGE",
        da3_process_res=504,
        da3_online_batch_size=4,
    )


def test_minmax_lands_in_unit_range_like_the_bplus_map(monkeypatch):
    depth = torch.tensor([12.0, 3.0, 7.5, 40.0]).view(1, 1, 2, 2)
    _stub_da3(monkeypatch, depth)
    out = DEPTH_INPUT(_fake_self(), image=torch.zeros(1, 3, 8, 8), device="cpu")
    assert out.shape == (1, 1, 2, 2)
    assert out.min().item() == pytest.approx(0.0)
    assert out.max().item() == pytest.approx(1.0)


def test_minmax_is_per_sample_not_per_batch(monkeypatch):
    # Sample 1 spans a far wider range than sample 0. Batch-wide normalisation
    # would crush sample 0 into a sliver of [0,1] and make the channel's meaning
    # depend on which images share a batch.
    depth = torch.stack(
        [
            torch.tensor([1.0, 2.0, 3.0, 4.0]).view(1, 2, 2),
            torch.tensor([0.0, 100.0, 200.0, 300.0]).view(1, 2, 2),
        ]
    )
    _stub_da3(monkeypatch, depth)
    out = DEPTH_INPUT(_fake_self(), image=torch.zeros(2, 3, 8, 8), device="cpu")
    for b in range(2):
        assert out[b].min().item() == pytest.approx(0.0)
        assert out[b].max().item() == pytest.approx(1.0)


def test_flat_depth_does_not_divide_by_zero(monkeypatch):
    _stub_da3(monkeypatch, torch.full((1, 1, 4, 4), 5.0))
    out = DEPTH_INPUT(_fake_self(), image=torch.zeros(1, 3, 8, 8), device="cpu")
    assert torch.isfinite(out).all()
    assert out.abs().max().item() == pytest.approx(0.0)


def test_robust_matches_exp2_depth_descriptor_channel(monkeypatch):
    depth = torch.randn(3, 1, 16, 16) * 4.0 + 10.0
    _stub_da3(monkeypatch, depth)
    out = DEPTH_INPUT(_fake_self(norm="robust"), image=torch.zeros(3, 3, 16, 16), device="cpu")
    # exp2's descriptor stacks [depth, dx, dy, normals]; channel 0 is the
    # normalised depth this arm injects. Same H,W so its interpolate is a no-op.
    expected = Experiment2GeometryModule._depth_descriptor(depth, (16, 16))[:, :1]
    assert torch.allclose(out, expected, atol=1e-6)


def test_extraction_uses_the_configured_da3_settings(monkeypatch):
    calls = _stub_da3(monkeypatch, torch.rand(2, 1, 8, 8))
    DEPTH_INPUT(_fake_self(), image=torch.zeros(2, 3, 8, 8), device="cpu")
    assert calls["n"] == 1
    # 504 is exp2's extraction resolution too: both arms drive DA3 identically.
    assert calls["kwargs"]["process_res"] == 504
    assert calls["kwargs"]["batch_size"] == 4


def test_depth_arm_needs_neither_visible_mask_nor_exp2_checkpoint(monkeypatch):
    _stub_da3(monkeypatch, torch.rand(1, 1, 8, 8))

    fake = _fake_self(source="da3_depth")

    def _boom(*args, **kwargs):
        raise AssertionError("depth arm must not call the frozen exp2 predictor")

    fake._predict_bplus_geometry = _boom
    out = STEM_INPUT(fake, image=torch.zeros(1, 3, 8, 8), visible_mask=None, device="cpu")
    assert out.shape[1] == 1


def test_predicted_bplus_remains_the_default_route():
    sentinel = torch.rand(1, 1, 8, 8)
    seen = {}

    fake = _fake_self(source="predicted_bplus")

    def _pred(image, visible_mask, device, dtype=None):
        seen["called"] = True
        return sentinel

    fake._predict_bplus_geometry = _pred
    vis = torch.ones(1, 1, 8, 8)
    out = STEM_INPUT(fake, image=torch.zeros(1, 3, 8, 8), visible_mask=vis, device="cpu")
    assert seen.get("called") is True
    assert out is sentinel


def test_both_arms_produce_one_stem_channel(monkeypatch):
    depth = torch.rand(2, 1, 12, 12)
    _stub_da3(monkeypatch, depth)
    x_seg_in = torch.zeros(2, 10, 256, 256)
    geom = DEPTH_INPUT(_fake_self(), image=torch.zeros(2, 3, 12, 12), device="cpu")
    aligned = DisentangledLatentDiffusion._geometry_as_input_channels(geom, x_seg_in)
    # Same +1 the champion's b+ map contributes, at the seg-UNet's resolution.
    assert aligned.shape == (2, 1, 256, 256)
    assert torch.cat([x_seg_in, aligned], dim=1).shape[1] == 11


def test_dtype_follows_the_seg_input(monkeypatch):
    _stub_da3(monkeypatch, torch.rand(1, 1, 8, 8))
    out = DEPTH_INPUT(
        _fake_self(), image=torch.zeros(1, 3, 8, 8), device="cpu", dtype=torch.float16
    )
    assert out.dtype == torch.float16
