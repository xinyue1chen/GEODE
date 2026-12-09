"""COCOA datamodule for Experiment 2's frozen dual-task protocol."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pytorch_lightning as pl
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ldm.data.cocoa_joint import COCOAShapeDataset
from ldm.experiment2.targets import build_experiment2_targets


class Experiment2COCOADataset(COCOAShapeDataset):
    def __init__(
        self,
        *args,
        bplus_band_radius: int = 3,
        bplus_tau: float = 2.5,
        sdf_delta_scale: float = 0.5,
        far_support_radius_frac: float = 0.12,
        far_visible_exclusion: int = 2,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.target_kwargs = {
            "bplus_band_radius": int(bplus_band_radius),
            "bplus_tau": float(bplus_tau),
            "sdf_delta_scale": float(sdf_delta_scale),
            "far_support_radius_frac": float(far_support_radius_frac),
            "far_visible_exclusion": int(far_visible_exclusion),
        }

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = super().__getitem__(idx)
        # Keep the region target consistent with the enforced annotation
        # invariant used by target generation (Mv must be a subset of Mo).
        sample["amodal_mask"] = sample["amodal_mask"].clip(0.0, 1.0)
        sample["amodal_mask"] = np.maximum(sample["amodal_mask"], sample["visible_mask"])
        sample["sigma_amodal"] = sample["amodal_mask"].copy()
        targets = build_experiment2_targets(
            sample["visible_mask"], sample["amodal_mask"], **self.target_kwargs
        )
        sample.update(targets)
        return sample


class Experiment2COCOADataModule(pl.LightningDataModule):
    def __init__(
        self,
        annotation_json: str,
        image_root: str,
        val_annotation_json: str,
        val_image_root: str,
        batch_size: int = 8,
        num_workers: int = 4,
        size: int = 256,
        ignore_stuff: bool = False,
        augment: bool = True,
        test_annotation_json: str = "",
        test_image_root: str = "",
        max_train_samples: int = 0,
        bplus_band_radius: int = 3,
        bplus_tau: float = 2.5,
        sdf_delta_scale: float = 0.5,
        far_support_radius_frac: float = 0.12,
        far_visible_exclusion: int = 2,
        **kwargs,
    ) -> None:
        super().__init__()
        self.annotation_json = annotation_json
        self.image_root = image_root
        self.val_annotation_json = val_annotation_json
        self.val_image_root = val_image_root
        self.test_annotation_json = test_annotation_json
        self.test_image_root = test_image_root
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.size = int(size)
        self.ignore_stuff = bool(ignore_stuff)
        self.augment = bool(augment)
        self.max_train_samples = int(max_train_samples)
        self.target_kwargs = {
            "bplus_band_radius": int(bplus_band_radius),
            "bplus_tau": float(bplus_tau),
            "sdf_delta_scale": float(sdf_delta_scale),
            "far_support_radius_frac": float(far_support_radius_frac),
            "far_visible_exclusion": int(far_visible_exclusion),
        }

    def _make_dataset(self, split: str) -> Experiment2COCOADataset:
        if split == "train":
            annotation_json, image_root = self.annotation_json, self.image_root
            validation, augment = False, self.augment
        elif split == "val":
            annotation_json, image_root = self.val_annotation_json, self.val_image_root
            validation, augment = True, False
        elif split == "test":
            if not self.test_annotation_json or not self.test_image_root:
                raise ValueError("test_annotation_json and test_image_root are required for test")
            annotation_json, image_root = self.test_annotation_json, self.test_image_root
            validation, augment = True, False
        else:
            raise ValueError(f"unknown split: {split}")
        return Experiment2COCOADataset(
            annotation_json=annotation_json,
            image_root=image_root,
            validation=validation,
            val_fraction=0.0,
            ignore_stuff=self.ignore_stuff,
            size=self.size,
            max_train_samples=self.max_train_samples if split == "train" else 0,
            augment=augment,
            **self.target_kwargs,
        )

    def _loader(self, split: str, shuffle: bool, drop_last: bool) -> DataLoader:
        dataset = self._make_dataset(split)
        distributed = dist.is_available() and dist.is_initialized()
        sampler = DistributedSampler(dataset, shuffle=shuffle) if distributed else None
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=shuffle and sampler is None,
            sampler=sampler,
            drop_last=drop_last,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader("train", shuffle=True, drop_last=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader("val", shuffle=False, drop_last=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader("test", shuffle=False, drop_last=False)
