"""
ldm/data/sailvos_loader.py — SailVOS → DisentangledLatentDiffusion bridge

No intermediate files written to disk.  Reads the annotation JSON once, holds
RLE dicts in memory (compact strings, ~100–500 B each), and decodes masks
on-the-fly in __getitem__.

Strategy: "occlusion simulation on clean frames"
  • A frame is "clean" if its visibility ratio (modal_area / amodal_area) >= CLEAN_THRESH.
  • Each clean frame becomes one training sample.
  • A synthetic occluder (real object shape from the annotation pool, randomly
    placed) is applied to simulate occlusion.
  • image_target  = the clean RGB crop, background zeroed  (→ whole/)
  • image_cond    = same crop with occluder region zeroed   (→ occlusion/)
  • visible_mask_cond = amodal AND NOT occluder             (→ visible_object_mask/)
  • sigma_amodal  = amodal mask in [0,1]                   (→ whole_mask/)

All four outputs match AmodalGestaltData exactly, so the model is unchanged.

Expected JSON format (same as diffusion-vas sailvos annotations):
  [
    {
      "segmentation":     [<COCO-RLE>, ...],   # amodal mask per frame
      "visible_mask":     [<COCO-RLE>, ...],   # modal mask per frame
      "image_file_names": ["rel/path.jpg", ...],
      "obj_id": int, "category_id": int, ...
    },
    ...
  ]
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import pycocotools.mask as maskUtils
import pytorch_lightning as pl
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


# ── tiny helpers ──────────────────────────────────────────────────────────────

def _decode(rle) -> np.ndarray:
    """COCO RLE → binary uint8 [H, W]."""
    m = maskUtils.decode(rle)
    return (m[:, :, 0] if m.ndim == 3 else m).astype(np.uint8)


def _vis_ratio(modal_rle, amodal_rle) -> float:
    a = int(maskUtils.area(amodal_rle))
    return int(maskUtils.area(modal_rle)) / a if a else 0.0


def _tight_box(mask: np.ndarray, pad_frac: float = 0.05):
    """Tight bounding box with percentage padding.  Returns (x1,y1,x2,y2) or None."""
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return None
    H, W = mask.shape
    ext = max(4, int(pad_frac * max(xs.max() - xs.min(), ys.max() - ys.min())))
    return (
        max(0, int(xs.min()) - ext),
        max(0, int(ys.min()) - ext),
        min(W, int(xs.max()) + ext + 1),
        min(H, int(ys.max()) + ext + 1),
    )


def _norm(arr: np.ndarray) -> np.ndarray:
    """[0,255] → [-1,1] float32."""
    return arr.astype(np.float32) / 127.5 - 1.0


def _mask3(m: np.ndarray) -> np.ndarray:
    """Binary [H,W] float → 3-channel [-1,1] float32."""
    return (np.stack([m, m, m], axis=-1).astype(np.float32)) * 2.0 - 1.0


# ── dataset ───────────────────────────────────────────────────────────────────

class SailVOSAmodalDataset(Dataset):
    """
    SailVOS dataset wrapped to match AmodalGestaltData's output dict.
    Each sample is a clean (high-visibility) frame with simulated occlusion.
    """

    CLEAN_THRESH = 0.90   # visibility ratio threshold to be a "reference" frame
    MIN_AREA     = 500    # minimum amodal pixel area (in original resolution)

    def __init__(
        self,
        annot_path: str,
        rgb_base_path: str,
        size: int = 256,
        validation: bool = False,
    ) -> None:
        self.rgb_base = Path(rgb_base_path)
        self.size = size

        with open(annot_path) as f:
            tracks = json.load(f)

        # train_annot and val_annot are already separate files (diffusion-vas
        # convention), so no further train/val split is applied here.

        # flat sample list + occluder pool (both reference into already-loaded dicts)
        self.samples: list[dict] = []
        self.occ_pool: list[dict] = []   # list of amodal RLE dicts for occluder sampling

        for track in tracks:
            nf = len(track["segmentation"])
            for fi in range(nf):
                amodal_rle = track["segmentation"][fi]
                area = int(maskUtils.area(amodal_rle))
                if area < self.MIN_AREA:
                    continue
                # Every large-enough frame contributes to the occluder pool
                self.occ_pool.append(amodal_rle)
                # Only high-visibility frames become training samples
                vis = _vis_ratio(track["visible_mask"][fi], amodal_rle)
                if vis >= self.CLEAN_THRESH:
                    self.samples.append({"track": track, "fi": fi})

        mode = "val" if validation else "train"
        print(
            f"[SailVOSAmodalDataset/{mode}]  {len(self.samples)} samples  "
            f"({len(self.occ_pool)} occluder candidates)"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        entry = self.samples[idx]
        track = entry["track"]
        fi    = entry["fi"]

        # ── decode amodal mask ────────────────────────────────────────────────
        amodal_full = _decode(track["segmentation"][fi])  # [H_orig, W_orig]
        box = _tight_box(amodal_full)
        if box is None:
            return self._zero()

        x1, y1, x2, y2 = box
        S = self.size

        # ── load RGB frame ────────────────────────────────────────────────────
        rel = track["image_file_names"][fi].lstrip("/")
        bgr = cv2.imread(str(self.rgb_base / rel))
        if bgr is None:
            return self._zero()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # ── crop + resize ─────────────────────────────────────────────────────
        rgb_crop    = cv2.resize(rgb[y1:y2, x1:x2],           (S, S), interpolation=cv2.INTER_AREA)
        amodal_crop = cv2.resize(amodal_full[y1:y2, x1:x2],   (S, S), interpolation=cv2.INTER_NEAREST)

        # image_target: complete object RGB, background zeroed
        target = rgb_crop.astype(np.float32)
        target[amodal_crop == 0] = 0.0

        # ── simulate occluder in crop space ───────────────────────────────────
        occ_mask = self._make_occluder(amodal_crop)   # [S, S] uint8 {0,1}

        # modal = visible part of object (amodal minus occluder)
        modal_crop = ((amodal_crop > 0) & (occ_mask == 0)).astype(np.uint8)

        # image_cond: only the visible object region, rest zeroed
        cond = rgb_crop.astype(np.float32)
        cond[modal_crop == 0] = 0.0

        return {
            "image_cond":        _norm(cond),
            "visible_mask_cond": _mask3(modal_crop.astype(np.float32)),
            "image_target":      _norm(target),
            "sigma_amodal":      amodal_crop.astype(np.float32),
        }

    # ── private ───────────────────────────────────────────────────────────────

    def _make_occluder(self, amodal_rs: np.ndarray) -> np.ndarray:
        """
        Build a binary occluder mask that overlaps the object.

        Tries up to MAX_TRIES times to find a real object shape from occ_pool,
        resize it so it covers 10–60 % of the object's pixel area, and place it
        randomly.  Falls back to a random rectangle if nothing overlaps.
        """
        S = self.size
        obj_area = int(amodal_rs.sum())
        if obj_area == 0:
            return np.zeros((S, S), np.uint8)

        target_px = random.uniform(0.10, 0.60) * obj_area
        MAX_TRIES = 8

        for _ in range(MAX_TRIES):
            rle = random.choice(self.occ_pool)
            raw = _decode(rle)                               # [H_src, W_src]
            src_area = int(raw.sum())
            if src_area == 0:
                continue

            scale = float(np.sqrt(target_px / src_area))
            rh = max(1, int(raw.shape[0] * scale))
            rw = max(1, int(raw.shape[1] * scale))
            resized = cv2.resize(raw, (rw, rh), interpolation=cv2.INTER_NEAREST)

            # Random placement; clip to canvas boundaries
            max_dy = max(0, S - rh)
            max_dx = max(0, S - rw)
            dy = random.randint(0, max_dy)
            dx = random.randint(0, max_dx)
            canvas = np.zeros((S, S), np.uint8)
            ph = min(rh, S - dy)
            pw = min(rw, S - dx)
            canvas[dy : dy + ph, dx : dx + pw] = resized[:ph, :pw]

            # Accept only if it actually overlaps the object
            if int((canvas & amodal_rs).sum()) > 10:
                return canvas

        # Fallback: random rectangle
        frac = random.uniform(0.20, 0.50)
        bh = max(1, int(S * frac))
        bw = max(1, int(S * frac))
        dy = random.randint(0, max(0, S - bh))
        dx = random.randint(0, max(0, S - bw))
        canvas = np.zeros((S, S), np.uint8)
        canvas[dy : dy + bh, dx : dx + bw] = 1
        return canvas

    def _zero(self) -> dict:
        """Return a zeroed sample for degenerate cases (missing file, empty mask)."""
        black = np.full((self.size, self.size, 3), -1.0, np.float32)
        zm    = np.zeros((self.size, self.size), np.float32)
        return {
            "image_cond":        black,
            "visible_mask_cond": black.copy(),
            "image_target":      black.copy(),
            "sigma_amodal":      zm,
        }


# ── real-occlusion eval dataset ─────────────────────────────────────────────────

class SailVOSRealOcclusionDataset(Dataset):
    """
    Eval-only counterpart to SailVOSAmodalDataset: uses the *real* occlusion
    already present in a frame instead of synthesizing one.

    SAIL-VOS's amodal mask ("segmentation") and modal mask ("visible_mask") are
    both rendered directly by the game engine, so they are valid ground truth
    for genuinely occluded frames -- no synthetic occluder is needed to get a
    mask target. There is, however, no ground-truth *appearance* for the
    hidden pixels of a really-occluded frame (the engine never rendered what
    the object would look like without the real occluder), so this dataset
    does NOT provide "image_target"; only mask-based metrics are valid on its
    output (see scripts/eval_sailvos_val.py, --occlusion_mode real).

    A frame qualifies if its visibility ratio (modal_area / amodal_area) falls
    in [min_visibility, max_visibility] -- i.e. it is neither (near-)fully
    occluded nor (near-)fully clean.
    """

    MIN_AREA = 500  # minimum amodal pixel area (in original resolution)

    def __init__(
        self,
        annot_path: str,
        rgb_base_path: str,
        size: int = 256,
        min_visibility: float = 0.05,
        max_visibility: float = 0.90,
    ) -> None:
        self.rgb_base = Path(rgb_base_path)
        self.size = size

        with open(annot_path) as f:
            tracks = json.load(f)

        self.samples: list[dict] = []
        for track in tracks:
            nf = len(track["segmentation"])
            for fi in range(nf):
                amodal_rle = track["segmentation"][fi]
                area = int(maskUtils.area(amodal_rle))
                if area < self.MIN_AREA:
                    continue
                vis = _vis_ratio(track["visible_mask"][fi], amodal_rle)
                if min_visibility <= vis <= max_visibility:
                    self.samples.append({"track": track, "fi": fi})

        print(
            f"[SailVOSRealOcclusionDataset]  {len(self.samples)} real-occlusion samples  "
            f"(visibility in [{min_visibility}, {max_visibility}])"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        entry = self.samples[idx]
        track = entry["track"]
        fi    = entry["fi"]

        amodal_full = _decode(track["segmentation"][fi])   # [H_orig, W_orig]
        modal_full  = _decode(track["visible_mask"][fi])   # [H_orig, W_orig] -- real occlusion
        box = _tight_box(amodal_full)
        if box is None:
            return self._zero()

        x1, y1, x2, y2 = box
        S = self.size

        rel = track["image_file_names"][fi].lstrip("/")
        bgr = cv2.imread(str(self.rgb_base / rel))
        if bgr is None:
            return self._zero()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        rgb_crop    = cv2.resize(rgb[y1:y2, x1:x2],          (S, S), interpolation=cv2.INTER_AREA)
        amodal_crop = cv2.resize(amodal_full[y1:y2, x1:x2],  (S, S), interpolation=cv2.INTER_NEAREST)
        modal_crop  = cv2.resize(modal_full[y1:y2, x1:x2],   (S, S), interpolation=cv2.INTER_NEAREST)
        modal_crop  = ((modal_crop > 0) & (amodal_crop > 0)).astype(np.uint8)

        # image_cond: only the really-visible object region, rest zeroed (matches
        # SailVOSAmodalDataset's convention so infer_with_model sees the same format).
        cond = rgb_crop.astype(np.float32)
        cond[modal_crop == 0] = 0.0

        return {
            "image_cond":        _norm(cond),
            "visible_mask_cond": _mask3(modal_crop.astype(np.float32)),
            "sigma_amodal":      amodal_crop.astype(np.float32),
        }

    def _zero(self) -> dict:
        black = np.full((self.size, self.size, 3), -1.0, np.float32)
        zm    = np.zeros((self.size, self.size), np.float32)
        return {
            "image_cond":        black,
            "visible_mask_cond": black.copy(),
            "sigma_amodal":      zm,
        }


# ── datamodule ────────────────────────────────────────────────────────────────

class SailVOSDataModule(pl.LightningDataModule):
    """
    Drop-in replacement for AmodalGestaltDataModule.
    Change data.target in the YAML to ldm.data.sailvos_loader.SailVOSDataModule.

    The diffusion-vas JSONs store paths WITHOUT a split prefix, e.g.
      "ah_3a_ext/images/000003.bmp"
    while the actual files sit under sailvos_val/ or sailvos_train/.
    Use train_rgb_root / val_rgb_root to point at the correct subdirectory.

    Params (all passed via YAML data.params):
        root_dir       — SailVOS dataset root (used to locate annotation JSONs)
        train_rgb_root — directory that contains train sequences directly
                         (default: root_dir/sailvos_train)
        val_rgb_root   — directory that contains val sequences directly
                         (default: root_dir/sailvos_val)
        batch_size     — per-GPU batch size
        num_workers    — DataLoader workers
        size           — output resolution (default 256)
        train_annot    — JSON path (absolute or relative to root_dir)
        val_annot      — JSON path (absolute or relative to root_dir)
    """

    def __init__(
        self,
        root_dir: str,
        batch_size: int,
        num_workers: int = 4,
        size: int = 256,
        train_annot: str = "diffusion_vas_sailvos_train.json",
        val_annot: str   = "diffusion_vas_sailvos_val.json",
        train_rgb_root: str = "",
        val_rgb_root: str   = "",
        # absorb YAML train/validation sub-dicts without error
        train=None,
        validation=None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.root_dir    = Path(root_dir)
        self.batch_size  = batch_size
        self.num_workers = num_workers
        self.size        = int(size)
        self.train_annot = train_annot
        self.val_annot   = val_annot
        # Default: root_dir/sailvos_train and root_dir/sailvos_val
        self.train_rgb_root = Path(train_rgb_root) if train_rgb_root else self.root_dir / "sailvos_train"
        self.val_rgb_root   = Path(val_rgb_root)   if val_rgb_root   else self.root_dir / "sailvos_val"

    def _resolve_annot(self, annot: str) -> str:
        p = Path(annot)
        return str(p if p.is_absolute() else self.root_dir / annot)

    def _make(self, annot: str, rgb_root: Path, validation: bool) -> SailVOSAmodalDataset:
        return SailVOSAmodalDataset(
            annot_path    = self._resolve_annot(annot),
            rgb_base_path = str(rgb_root),
            size          = self.size,
            validation    = validation,
        )

    def train_dataloader(self) -> DataLoader:
        ds = self._make(self.train_annot, self.train_rgb_root, validation=False)
        use_dist = dist.is_available() and dist.is_initialized()
        sampler  = DistributedSampler(ds, shuffle=True) if use_dist else None
        return DataLoader(
            ds,
            batch_size  = self.batch_size,
            num_workers = self.num_workers,
            shuffle     = (sampler is None),
            sampler     = sampler,
            drop_last   = True,
            pin_memory  = True,
        )

    def val_dataloader(self) -> DataLoader:
        ds = self._make(self.val_annot, self.val_rgb_root, validation=True)
        use_dist = dist.is_available() and dist.is_initialized()
        sampler  = DistributedSampler(ds, shuffle=False) if use_dist else None
        return DataLoader(
            ds,
            batch_size  = self.batch_size,
            num_workers = self.num_workers,
            shuffle     = False,
            sampler     = sampler,
            pin_memory  = True,
        )
