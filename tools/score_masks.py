"""Score binary amodal-mask predictions using dataset-level IoU."""

import argparse
import json
from pathlib import Path


def load_mask(path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        pixels = np.asarray(image)
    if pixels.ndim != 2:
        raise ValueError(f"Mask must be single-channel: {path}")
    return pixels > 0


def summarize(manifest):
    records = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty JSON array of instance records.")

    instance_ids = set()
    amodal_intersection = amodal_union = 0
    invisible_intersection = invisible_union = 0
    occluded_instances = 0
    for record in records:
        instance_id = record["id"]
        if not isinstance(instance_id, str) or not instance_id:
            raise ValueError("Each instance ID must be a nonempty string.")
        if instance_id in instance_ids:
            raise ValueError(f"Duplicate instance ID: {instance_id}")
        instance_ids.add(instance_id)
        visible, amodal, prediction = (
            load_mask(manifest.parent / record[name])
            for name in ("visible", "amodal", "prediction")
        )
        if visible.shape != amodal.shape or visible.shape != prediction.shape:
            raise ValueError(f"Mask dimensions differ for {instance_id}.")
        if not visible.any() or (visible & ~amodal).any():
            raise ValueError(f"Invalid visible annotation for {instance_id}.")
        prediction |= visible
        amodal_intersection += int((prediction & amodal).sum())
        amodal_union += int((prediction | amodal).sum())

        invisible = amodal & ~visible
        if invisible.any():
            occluded_instances += 1
            predicted_invisible = prediction & ~visible
            invisible_intersection += int((predicted_invisible & invisible).sum())
            invisible_union += int((predicted_invisible | invisible).sum())

    return {
        "instances": len(records),
        "occluded_instances": occluded_instances,
        "amodal_iou": 100 * amodal_intersection / amodal_union,
        "invisible_iou": (
            100 * invisible_intersection / invisible_union if invisible_union else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON instance manifest.")
    args = parser.parse_args()
    try:
        scores = summarize(args.manifest)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
