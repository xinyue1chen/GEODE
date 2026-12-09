"""
Extends GestaltData to emit sigma_amodal (whole-object amodal mask) per sample.

The whole_mask/ directory already exists in the pix2gestalt dataset and contains
binary SAM masks of the full object before occlusion was composited. GestaltData
loads these paths (simple.py:64) but silently drops them in __getitem__. This
module adds them back as sigma_amodal.
"""

import hashlib
import heapq
import math
import os

import numpy as np
import cv2
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ldm.data.simple import GestaltData, GestaltDataModule, read_mask


_P2G_SAMPLE_SUFFIXES = {
    "occlusion": "_occlusion",
    "whole": "_whole",
    "whole_mask": "_whole_mask",
    # Directory name is visible_object_mask/, but release filenames use
    # <sample>_visible_mask.*.
    "visible_object_mask": "_visible_mask",
}


def _p2g_sample_key(path, root, kind):
    """Return one identity for the four filename conventions of a sample."""
    relative = os.path.splitext(os.path.relpath(path, root))[0].replace(os.sep, "/")
    directory, basename = os.path.split(relative)
    suffix = _P2G_SAMPLE_SUFFIXES[kind]
    if basename.endswith(suffix):
        basename = basename[:-len(suffix)]
    return f"{directory}/{basename}" if directory else basename


class AmodalGestaltData(GestaltData):
    """GestaltData extended with sigma_amodal from the whole_mask/ directory."""

    def __init__(
        self,
        root_dir,
        validation=False,
        is_trainsize_ablation=False,
        size=256,
        subset_fraction=1.0,
        subset_seed=42,
    ):
        super().__init__(
            root_dir=root_dir,
            validation=validation,
            is_trainsize_ablation=is_trainsize_ablation,
            size=size,
        )

        paired_lists = {
            "occlusion": self.occlusion_paths,
            "whole": self.whole_paths,
            "whole_mask": self.whole_mask_paths,
            "visible_object_mask": self.visible_mask_paths,
        }
        paired_lengths = {name: len(paths) for name, paths in paired_lists.items()}
        if len(set(paired_lengths.values())) != 1:
            raise RuntimeError(f"Pix2Gestalt paired-directory length mismatch: {paired_lengths}")

        # The historical loader pairs four independently sorted lists by
        # position. Fail fast if relative sample identities disagree, rather
        # than silently training on an RGB/mask pair from different objects.
        roots = {
            "occlusion": self.occlusion_root,
            "whole": self.whole_root,
            "whole_mask": self.whole_mask_root,
            "visible_object_mask": self.visible_mask_root,
        }
        for index, paths_at_index in enumerate(zip(*paired_lists.values())):
            keys = {
                name: _p2g_sample_key(path, roots[name], name)
                for name, path in zip(paired_lists, paths_at_index)
            }
            expected = keys["occlusion"]
            mismatch = next((name for name, key in keys.items() if key != expected), None)
            if mismatch is not None:
                raise RuntimeError(
                    f"Pix2Gestalt sample alignment mismatch at index {index}: "
                    f"occlusion={expected!r}, {mismatch}={keys[mismatch]!r}"
                )

        fraction = float(subset_fraction)
        if not 0.0 < fraction <= 1.0:
            raise ValueError(f"subset_fraction must be in (0, 1], got {fraction}")
        self.subset_fraction = fraction
        self.subset_seed = int(subset_seed)
        self.subset_fingerprint = None

        # Validation always remains the complete, fixed final 1% split.  The
        # reproducible subset is taken only after GestaltData has constructed
        # its first-99% training split, so changing the Stage-2 budget cannot
        # move samples between train and validation.
        if validation or fraction == 1.0:
            return

        seed = self.subset_seed
        total = len(self.occlusion_paths)
        keep = max(1, int(math.floor(total * fraction)))

        # Rank samples by SHA-256(seed, relative path) and take exactly `keep`.
        # Unlike random.sample/hash(), this is invariant to Python versions,
        # PYTHONHASHSEED, DDP rank, DataLoader workers, absolute mount paths and
        # filesystem traversal order.
        def ranked_samples():
            for index, path in enumerate(self.occlusion_paths):
                key = _p2g_sample_key(path, self.occlusion_root, "occlusion")
                digest = hashlib.sha256(f"{seed}\0{key}".encode("utf-8")).digest()
                yield digest, key, index

        # Exact 10% without materialising/sorting a record for the other 90%.
        selected = sorted(index for _, _, index in heapq.nsmallest(keep, ranked_samples()))

        self.occlusion_paths = [self.occlusion_paths[i] for i in selected]
        self.whole_paths = [self.whole_paths[i] for i in selected]
        self.whole_mask_paths = [self.whole_mask_paths[i] for i in selected]
        self.visible_mask_paths = [self.visible_mask_paths[i] for i in selected]

        sample_keys = [
            _p2g_sample_key(path, self.occlusion_root, "occlusion")
            for path in self.occlusion_paths
        ]
        fingerprint = hashlib.sha256("\n".join(sample_keys).encode("utf-8")).hexdigest()
        self.subset_fingerprint = fingerprint
        print(
            "============= reproducible training subset "
            f"fraction={fraction:.6g} seed={seed} selected={keep}/{total} "
            f"sha256={fingerprint} ============="
        )

    def __getitem__(self, index):
        data = super().__getitem__(index)

        # whole_mask_paths is loaded by GestaltData.__init__ (simple.py:64)
        # but never returned in __getitem__. Read it here.
        whole_mask = read_mask(self.whole_mask_paths[index])  # [H, W] uint8
        if self.size != whole_mask.shape[0] or self.size != whole_mask.shape[1]:
            whole_mask = cv2.resize(
                whole_mask,
                (self.size, self.size),
                interpolation=cv2.INTER_NEAREST,
            )

        # Binarise: any non-zero pixel belongs to the object.
        sigma = (whole_mask > 0).astype(np.float32)  # [H, W] in {0.0, 1.0}
        data["sigma_amodal"] = sigma
        return data


class AmodalGestaltDataModule(GestaltDataModule):
    """DataModule that substitutes AmodalGestaltData for GestaltData."""

    def __init__(self, *args, subset_fraction=1.0, subset_seed=42, **kwargs):
        super().__init__(*args, **kwargs)
        self.subset_fraction = float(subset_fraction)
        self.subset_seed = int(subset_seed)

    def train_dataloader(self):
        dataset = AmodalGestaltData(
            root_dir=self.root_dir,
            validation=False,
            size=self.size,
            subset_fraction=self.subset_fraction,
            subset_seed=self.subset_seed,
        )
        use_distributed = dist.is_available() and dist.is_initialized()
        sampler = DistributedSampler(dataset, shuffle=True) if use_distributed else None
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=(sampler is None),
            sampler=sampler,
            drop_last=True,
        )

    def val_dataloader(self):
        dataset = AmodalGestaltData(root_dir=self.root_dir, validation=True, size=self.size)
        use_distributed = dist.is_available() and dist.is_initialized()
        sampler = DistributedSampler(dataset, shuffle=False) if use_distributed else None
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            sampler=sampler,
        )
