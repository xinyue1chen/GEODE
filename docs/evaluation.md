# Evaluation

GEODE is evaluated on **COCO-A**, **BSDS-A**, and **KINS**. GEODE-Comp uses the completion model in the zero-shot setting. GEODE uses COCO-A supervision for the boundary predictor and mask decoder. BSDS-A and KINS serve as held-out transfer benchmarks for the full model.

## Scoring protocol

- **A-IoU** sums amodal intersections and unions over all valid target instances, then divides the sums. Each prediction includes the known visible region.
- **O-IoU** applies the same aggregation to the invisible regions. Subtract the visible region from the full masks and score the targets with a nonempty ground-truth invisible region.

The scorer expects predictions and annotations at the original image resolution. Use one row per evaluation instance and supply the same manifest and annotations for every method. The script calculates scores from the supplied instance list. Benchmark split construction and image inference are separate steps.

## Run the scorer

```bash
python -m pip install -r requirements.txt
python tools/score_masks.py path/to/instances.json
```

The JSON manifest is an array of records. Use paths relative to the manifest file. Each mask is a single-channel image with foreground encoded by nonzero pixels. Give each record a unique target ID.

```json
[
  {
    "id": "scene_001_target_02",
    "visible": "masks/scene_001_target_02_visible.png",
    "amodal": "masks/scene_001_target_02_amodal.png",
    "prediction": "predictions/scene_001_target_02.png"
  }
]
```

The output is JSON with instance counts and IoUs on a 0–100 scale. An undefined score is reported as `null`.

The [example manifest](../examples/mask_scoring/instances.json) gives an A-IoU of 80 and an O-IoU of 50. Its extra prediction on the unoccluded instance contributes to A-IoU. O-IoU uses the occluded instance only.
