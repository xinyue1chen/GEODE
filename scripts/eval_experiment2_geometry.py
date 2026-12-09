#!/usr/bin/env python3
"""Evaluate Experiment-2 checkpoints with one frozen B+ threshold.

Calibrate once on the *baseline* validation checkpoint, then pass the printed
threshold unchanged to baseline/depth/DA3 test evaluations.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytorch_lightning as pl

# Running this file directly makes Python use ``scripts/`` as sys.path[0].
# Add the pix2gestalt code root so the sibling ``ldm`` package is importable.
_CODE_ROOT = str(Path(__file__).resolve().parents[1])
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)

from ldm.data.experiment2_cocoa import Experiment2COCOADataModule
from ldm.models.experiment2_geometry import Experiment2GeometryModule


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--bplus-threshold", type=float, default=0.5)
    p.add_argument("--output-json", default="")
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--train-ann", default="data/cocoa/amodal_annotations/COCO_amodal_train2014.json")
    p.add_argument("--train-images", default="data/cocoa/images/train2014")
    p.add_argument("--val-ann", default="data/cocoa/amodal_annotations/COCO_amodal_val2014.json")
    p.add_argument("--val-images", default="data/cocoa/images/val2014")
    p.add_argument("--test-ann", default="data/cocoa/amodal_annotations/COCO_amodal_test2014.json")
    p.add_argument("--test-images", default="data/cocoa/images/test2014")
    p.add_argument("--far-support-radius-frac", type=float, default=0.12)
    # Pin the soft-IoU temperature used by occ_iou so runs trained with
    # different far_sigmoid_epsilon stay comparable. Unset = follow the ckpt.
    p.add_argument("--occ-iou-epsilon", type=float, default=None)
    return p


def main() -> None:
    args = parser().parse_args()
    model = Experiment2GeometryModule.load_from_checkpoint(
        args.ckpt, bplus_threshold=float(args.bplus_threshold), map_location="cpu"
    )
    model.occ_iou_eval_epsilon = (
        None if args.occ_iou_epsilon is None else float(args.occ_iou_epsilon)
    )
    if model.occ_iou_eval_epsilon is not None:
        print(
            f"[eval] occ_iou soft-IoU epsilon pinned to {model.occ_iou_eval_epsilon} "
            f"(checkpoint trained with {float(model.hparams.far_sigmoid_epsilon)})"
        )
    data = Experiment2COCOADataModule(
        annotation_json=args.train_ann,
        image_root=args.train_images,
        val_annotation_json=args.val_ann,
        val_image_root=args.val_images,
        test_annotation_json=args.test_ann,
        test_image_root=args.test_images,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        size=args.size,
        augment=False,
        far_support_radius_frac=args.far_support_radius_frac,
    )
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=args.devices,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=True,
    )
    if args.split == "val":
        results = trainer.validate(model, dataloaders=data.val_dataloader())
    else:
        results = trainer.test(model, dataloaders=data.test_dataloader())
    payload = {
        "checkpoint": args.ckpt,
        "geometry_mode": model.geometry_mode,
        "split": args.split,
        "frozen_bplus_threshold": args.bplus_threshold,
        "metrics": results[0] if results else {},
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.output_json:
        path = Path(args.output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
