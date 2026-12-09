import json
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytorch_lightning as pl
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

try:
    from pycocotools import mask as mask_utils
except ImportError as exc:
    raise ImportError("pycocotools is required for COCOA training") from exc


def polygons_to_mask(segmentation, height: int, width: int) -> Optional[np.ndarray]:
    if segmentation is None:
        return None
    if isinstance(segmentation, dict):
        mask = mask_utils.decode(segmentation)
    else:
        if not segmentation:
            return None
        if all(isinstance(x, (int, float, np.integer, np.floating)) for x in segmentation):
            segmentation = [segmentation]
        rles = mask_utils.frPyObjects(segmentation, height, width)
        mask = mask_utils.decode(mask_utils.merge(rles))
    if mask is None:
        return None
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return mask.astype(np.uint8)


def read_rgb(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class COCOAShapeDataset(Dataset):
    def __init__(
        self,
        annotation_json: str,
        image_root: str,
        validation: bool = False,
        val_fraction: float = 0.01,
        ignore_stuff: bool = False,
        size: int = 256,
        max_train_samples: int = 0,
        augment: bool = False,
        aug_crop_scale_min: float = 0.75,
        aug_flip_prob: float = 0.5,
        aug_color_prob: float = 0.8,
        aug_color_strength: float = 0.2,
    ) -> None:
        self.annotation_json = annotation_json
        self.image_root = image_root
        self.validation = bool(validation)
        self.size = int(size)
        # Augmentation is train-only; geometric ops are applied identically to
        # the image and both masks, photometric ops to the image alone.
        self.augment = bool(augment) and not self.validation
        self.aug_crop_scale_min = float(aug_crop_scale_min)
        self.aug_flip_prob = float(aug_flip_prob)
        self.aug_color_prob = float(aug_color_prob)
        self.aug_color_strength = float(aug_color_strength)

        with open(annotation_json, "r") as handle:
            data = json.load(handle)
        self.images_by_id = {img["id"]: img for img in data.get("images", [])}
        annotations = data.get("annotations", [])
        ann_by_image_id = {ann.get("image_id"): ann for ann in annotations}

        index: List[Tuple[int, int]] = []
        for ann in annotations:
            image_id = ann.get("image_id")
            for region_idx, region in enumerate(ann.get("regions", [])):
                if ignore_stuff and region.get("isStuff", 0) == 1:
                    continue
                if image_id in self.images_by_id and image_id in ann_by_image_id:
                    index.append((image_id, region_idx))

        if val_fraction > 0:
            split_idx = int(len(index) * (1.0 - float(val_fraction)))
            self.index = index[split_idx:] if self.validation else index[:split_idx]
        else:
            self.index = index

        if not self.validation and max_train_samples > 0:
            self.index = self.index[:max_train_samples]

        self.ann_by_image_id = ann_by_image_id

        split_name = "validation" if self.validation else "training"
        print(f"COCOA {split_name} samples: {len(self.index)}")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        image_id, region_idx = self.index[idx]
        image_info = self.images_by_id[image_id]
        ann = self.ann_by_image_id[image_id]
        region = ann.get("regions", [])[region_idx]

        height = int(image_info["height"])
        width = int(image_info["width"])
        image = read_rgb(os.path.join(self.image_root, image_info["file_name"]))

        visible_mask = polygons_to_mask(region.get("visible_mask"), height, width)
        if visible_mask is None:
            visible_mask = polygons_to_mask(region.get("segmentation"), height, width)
        if visible_mask is None:
            visible_mask = np.zeros((height, width), dtype=np.uint8)

        amodal_mask = polygons_to_mask(region.get("segmentation"), height, width)
        if amodal_mask is None:
            amodal_mask = np.zeros((height, width), dtype=np.uint8)

        if self.augment:
            image, visible_mask, amodal_mask = self._augment(image, visible_mask, amodal_mask)

        image = cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_AREA)
        visible_mask = cv2.resize(
            (visible_mask > 0).astype(np.uint8),
            (self.size, self.size),
            interpolation=cv2.INTER_NEAREST,
        )
        amodal_mask = cv2.resize(
            (amodal_mask > 0).astype(np.uint8),
            (self.size, self.size),
            interpolation=cv2.INTER_NEAREST,
        )

        rgb_visible_mask = np.repeat((visible_mask * 255)[:, :, None], 3, axis=2)
        return {
            "image_cond": self.process_image(image),
            "visible_mask_cond": self.process_image(rgb_visible_mask),
            "image_target": self.process_image(image),
            "sigma_amodal": amodal_mask.astype(np.float32),
            "amodal_mask": amodal_mask.astype(np.float32),
            "visible_mask": visible_mask.astype(np.float32),
        }

    def _augment(
        self, image: np.ndarray, visible_mask: np.ndarray, amodal_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = image.shape[:2]

        # Random scale-crop constrained to keep the full amodal mask inside the
        # window (a crop that truncates the target object would corrupt the
        # supervision). Skipped when the object is too large for the window.
        if self.aug_crop_scale_min < 1.0:
            scale = np.random.uniform(self.aug_crop_scale_min, 1.0)
            ch = max(1, int(round(h * scale)))
            cw = max(1, int(round(w * scale)))
            ys, xs = np.where(amodal_mask > 0)
            if ys.size > 0:
                y0_lo, y0_hi = max(0, int(ys.max()) + 1 - ch), min(int(ys.min()), h - ch)
                x0_lo, x0_hi = max(0, int(xs.max()) + 1 - cw), min(int(xs.min()), w - cw)
            else:
                y0_lo, y0_hi = 0, h - ch
                x0_lo, x0_hi = 0, w - cw
            if y0_hi >= y0_lo and x0_hi >= x0_lo:
                y0 = np.random.randint(y0_lo, y0_hi + 1)
                x0 = np.random.randint(x0_lo, x0_hi + 1)
                image = image[y0:y0 + ch, x0:x0 + cw]
                visible_mask = visible_mask[y0:y0 + ch, x0:x0 + cw]
                amodal_mask = amodal_mask[y0:y0 + ch, x0:x0 + cw]

        if np.random.rand() < self.aug_flip_prob:
            image = image[:, ::-1]
            visible_mask = visible_mask[:, ::-1]
            amodal_mask = amodal_mask[:, ::-1]

        # Photometric jitter (brightness / contrast / saturation), image only.
        if np.random.rand() < self.aug_color_prob:
            s = self.aug_color_strength
            img = image.astype(np.float32)
            img = img * np.random.uniform(1.0 - s, 1.0 + s)
            mean = img.mean(axis=(0, 1), keepdims=True)
            img = (img - mean) * np.random.uniform(1.0 - s, 1.0 + s) + mean
            gray = img.mean(axis=2, keepdims=True)
            img = (img - gray) * np.random.uniform(1.0 - s, 1.0 + s) + gray
            image = np.clip(img, 0.0, 255.0).astype(np.uint8)

        # cv2.resize rejects negative-stride (flipped) views.
        return (
            np.ascontiguousarray(image),
            np.ascontiguousarray(visible_mask),
            np.ascontiguousarray(amodal_mask),
        )

    @staticmethod
    def process_image(image: np.ndarray) -> np.ndarray:
        image = image.astype(np.float32) / 255.0
        return image * 2.0 - 1.0


class COCOAShapeDataModule(pl.LightningDataModule):
    def __init__(
        self,
        annotation_json: str,
        image_root: str,
        batch_size: int,
        val_annotation_json: str = "",
        val_image_root: str = "",
        num_workers: int = 4,
        val_fraction: float = 0.01,
        ignore_stuff: bool = False,
        size: int = 256,
        max_train_samples: int = 0,
        augment: bool = False,
        aug_crop_scale_min: float = 0.75,
        aug_flip_prob: float = 0.5,
        aug_color_prob: float = 0.8,
        aug_color_strength: float = 0.2,
        **kwargs,
    ) -> None:
        super().__init__()
        self.annotation_json = annotation_json
        self.image_root = image_root
        self.val_annotation_json = str(val_annotation_json or "").strip()
        self.val_image_root = str(val_image_root or "").strip()
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.val_fraction = float(val_fraction)
        self.ignore_stuff = bool(ignore_stuff)
        self.size = int(size)
        self.max_train_samples = int(max_train_samples)
        self.augment = bool(augment)
        self.aug_crop_scale_min = float(aug_crop_scale_min)
        self.aug_flip_prob = float(aug_flip_prob)
        self.aug_color_prob = float(aug_color_prob)
        self.aug_color_strength = float(aug_color_strength)

    def _dataset(self, validation: bool) -> COCOAShapeDataset:
        annotation_json = self.annotation_json
        image_root = self.image_root
        val_fraction = self.val_fraction
        if validation and self.val_annotation_json and self.val_image_root:
            annotation_json = self.val_annotation_json
            image_root = self.val_image_root
            val_fraction = 0.0
        return COCOAShapeDataset(
            annotation_json=annotation_json,
            image_root=image_root,
            validation=validation,
            val_fraction=val_fraction,
            ignore_stuff=self.ignore_stuff,
            size=self.size,
            max_train_samples=self.max_train_samples,
            augment=self.augment and not validation,
            aug_crop_scale_min=self.aug_crop_scale_min,
            aug_flip_prob=self.aug_flip_prob,
            aug_color_prob=self.aug_color_prob,
            aug_color_strength=self.aug_color_strength,
        )

    def train_dataloader(self):
        dataset = self._dataset(validation=False)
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
        dataset = self._dataset(validation=True)
        use_distributed = dist.is_available() and dist.is_initialized()
        sampler = DistributedSampler(dataset, shuffle=False) if use_distributed else None
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            sampler=sampler,
        )
