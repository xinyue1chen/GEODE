"""Check the datasets used for completion and boundary training."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    datasets = parser.add_subparsers(dest="dataset", required=True)

    synthetic = datasets.add_parser("pix2gestalt", help="Check the released synthetic RGB and mask pairs.")
    synthetic.add_argument("--root", type=Path, required=True)
    synthetic.add_argument("--split", choices=("train", "val"), default="train")

    cocoa = datasets.add_parser("cocoa", help="Decode instances and build boundary targets from a COCO-A split.")
    cocoa.add_argument("--annotations", type=Path, required=True)
    cocoa.add_argument("--images", type=Path, required=True)

    parser.add_argument("--samples", type=int, default=4, help="Number of items to read after building the index.")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")

    if args.dataset == "pix2gestalt":
        from ldm.data.amodal_mask_loader import AmodalGestaltData

        for directory in ("occlusion", "whole", "whole_mask", "visible_object_mask"):
            if not (args.root / directory).is_dir():
                parser.error(f"missing dataset directory: {args.root / directory}")
        dataset = AmodalGestaltData(str(args.root), validation=args.split == "val")
    else:
        from ldm.data.experiment2_cocoa import Experiment2COCOADataset

        dataset = Experiment2COCOADataset(
            annotation_json=str(args.annotations),
            image_root=str(args.images),
            validation=True,
            val_fraction=0.0,
        )

    if not len(dataset):
        parser.error("the selected dataset split is empty")
    count = min(len(dataset), args.samples)
    for index in range(count):
        example = dataset[index]
        shapes = {name: list(value.shape) for name, value in example.items() if hasattr(value, "shape")}
        print(f"{index}: {shapes}")
    print(f"Loaded {count} of {len(dataset)} instances.")


if __name__ == "__main__":
    main()
