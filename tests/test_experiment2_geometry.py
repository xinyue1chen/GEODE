import numpy as np
import torch

from ldm.experiment2.targets import (
    build_experiment2_targets,
    remove_visible_boundary,
    tolerance_f1,
    zero_level_boundary,
)
from ldm.models.experiment2_geometry import Experiment2DualUNet, Experiment2GeometryModule


def test_targets_obey_domains_and_sign_conventions():
    visible = np.zeros((32, 32), dtype=np.float32)
    visible[10:20, 8:16] = 1
    amodal = np.zeros_like(visible)
    amodal[10:20, 8:25] = 1
    targets = build_experiment2_targets(
        visible,
        amodal,
        bplus_band_radius=3,
        bplus_tau=2.5,
        sdf_delta_scale=0.5,
        far_support_radius_frac=0.5,
    )

    assert targets["bplus_hard"].sum() > 0
    assert np.all(targets["bplus_soft"][targets["bplus_band"] == 0] == 0)
    assert targets["far_sdf"][15, 20] > 0
    assert targets["far_sdf"][0, 0] < 0
    assert np.all(targets["far_support"][visible > 0] == 0)
    assert targets["bfar_hard"].sum() > 0


def test_bfar_visible_overlap_is_removed():
    visible = np.zeros((24, 24), dtype=np.float32)
    visible[6:18, 6:14] = 1
    amodal = np.zeros_like(visible)
    amodal[6:18, 6:20] = 1
    sdf = np.where(amodal > 0, 1.0, -1.0)
    boundary = zero_level_boundary(sdf)
    far = remove_visible_boundary(boundary, visible, tolerance=2)
    assert far.sum() < boundary.sum()
    assert far[:, 19].sum() > 0


def test_tolerance_f1_matches_shift_within_tolerance():
    target = np.zeros((16, 16), dtype=np.uint8)
    target[8, 3:12] = 1
    prediction = np.zeros_like(target)
    prediction[9, 3:12] = 1
    assert tolerance_f1(prediction, target, tolerance=2) == 1.0


def test_dual_unet_heads_have_expected_shapes_and_far_range():
    model = Experiment2DualUNet(base_channels=8, geometry_channels=6)
    image = torch.randn(2, 3, 64, 64)
    visible = torch.zeros(2, 1, 64, 64)
    geometry = torch.randn(2, 6, 16, 16)
    bplus, far = model(image, visible, geometry)
    assert bplus.shape == (2, 1, 64, 64)
    assert far.shape == (2, 1, 64, 64)
    assert torch.all(far <= 1.0)
    assert torch.all(far >= -1.0)


def test_three_conditions_have_identical_trainable_parameter_count():
    counts = []
    for mode in ("baseline", "depth", "da3"):
        module = Experiment2GeometryModule(
            geometry_mode=mode, base_channels=8, da3_feature_channels=16
        )
        counts.append(sum(parameter.numel() for parameter in module.network.parameters()))
    assert counts[0] == counts[1] == counts[2]
