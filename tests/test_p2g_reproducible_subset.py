from pathlib import Path

from ldm.data.amodal_mask_loader import AmodalGestaltData


def _fake_p2g(root: Path, count: int = 100):
    suffixes = {
        "occlusion": "_occlusion",
        "whole": "_whole",
        "whole_mask": "_whole_mask",
        "visible_object_mask": "_visible_mask",
    }
    for directory, suffix in suffixes.items():
        target = root / directory
        target.mkdir(parents=True)
        for index in range(count):
            # Dataset construction only enumerates paths; __getitem__ is not
            # exercised by these membership/split tests.
            (target / f"sample_{index:04d}{suffix}.png").touch()


def _relative_members(dataset):
    return [Path(path).relative_to(dataset.occlusion_root).as_posix()
            for path in dataset.occlusion_paths]


def test_p2g_ten_percent_subset_is_exact_and_reproducible(tmp_path):
    root_a = tmp_path / "mount_a"
    root_b = tmp_path / "different_mount" / "mount_b"
    _fake_p2g(root_a)
    _fake_p2g(root_b)

    first = AmodalGestaltData(root_a, subset_fraction=0.1, subset_seed=42)
    repeated = AmodalGestaltData(root_a, subset_fraction=0.1, subset_seed=42)
    remounted = AmodalGestaltData(root_b, subset_fraction=0.1, subset_seed=42)

    # GestaltData reserves the final 1% first, then takes floor(10% of 99).
    assert len(first) == 9
    assert _relative_members(first) == _relative_members(repeated)
    assert _relative_members(first) == _relative_members(remounted)
    assert first.subset_fingerprint == repeated.subset_fingerprint
    assert first.subset_fingerprint == remounted.subset_fingerprint


def test_p2g_subset_seed_changes_membership_and_validation_stays_full(tmp_path):
    root = tmp_path / "p2g"
    _fake_p2g(root)

    seed_42 = AmodalGestaltData(root, subset_fraction=0.1, subset_seed=42)
    seed_43 = AmodalGestaltData(root, subset_fraction=0.1, subset_seed=43)
    validation = AmodalGestaltData(
        root, validation=True, subset_fraction=0.1, subset_seed=42
    )

    assert _relative_members(seed_42) != _relative_members(seed_43)
    assert len(validation) == 1


def test_p2g_pair_alignment_mismatch_fails_fast(tmp_path):
    root = tmp_path / "p2g"
    _fake_p2g(root, count=10)
    (root / "whole_mask" / "sample_0004_whole_mask.png").rename(
        root / "whole_mask" / "wrong_sample_whole_mask.png"
    )

    try:
        AmodalGestaltData(root, subset_fraction=0.1, subset_seed=42)
    except RuntimeError as error:
        assert "alignment mismatch" in str(error)
    else:
        raise AssertionError("misaligned Pix2Gestalt directories were accepted")
