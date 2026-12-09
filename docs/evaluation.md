# Evaluation

GEODE is evaluated on **COCO-A**, **BSDS-A**, and **KINS**. GEODE-Comp uses the completion model in the zero-shot setting. GEODE uses COCO-A supervision for the boundary predictor and mask decoder. BSDS-A and KINS serve as held-out transfer benchmarks for the full model.

## Evaluate a trained model

Run from the repository root with the [model environment](reproduce.md).
COCO-A and BSDS-A use the same evaluator. Set
`GEODE_BOUNDARY_CHECKPOINT` to the boundary checkpoint for full GEODE.

```bash
export GEODE_BOUNDARY_CHECKPOINT=checkpoints/boundary.ckpt
mkdir -p outputs/eval
python -m scripts.eval_coco_amodal \
  --annotation_json data/cocoa/amodal_annotations/COCO_amodal_test2014.json \
  --image_root data/cocoa/images/test2014 \
  --config configs/geode.yaml --ckpt checkpoints/geode.ckpt \
  --model_type disentangled --use_segmentation_unet_mask \
  --seg_unet_input_mode ddim-latent --n_samples 3 \
  --ddim_steps 8 --ddim_eta 0 --guidance_scale 3 \
  --aggregation vote --eval_mode ema --report_or_visible \
  --metrics_summary_json outputs/eval/cocoa.json
```

For BSDS-A, replace the annotation, image, and JSON output paths with those for
the BSDS-A test split. For KINS, use the KINS evaluator with its annotations.

```bash
python -m scripts.eval_kins_amodal \
  --annotation_json data/kins/update_test_2020.json \
  --image_root data/kins/testing/image_2 \
  --config configs/geode.yaml --ckpt checkpoints/geode.ckpt \
  --model_type disentangled --use_segmentation_unet_mask \
  --seg_unet_input_mode ddim-latent --n_samples 3 \
  --ddim_steps 8 --ddim_eta 0 --guidance_scale 3 \
  --aggregation vote --eval_mode ema --report_or_visible \
  --skip_fully_visible --sample_metrics_csv outputs/eval/kins.csv
```

To evaluate GEODE-Comp, use `configs/disentangled.yaml` and the completion
checkpoint. Replace the segmentation decoder flags with
`--mask_from_rgb --rgb_mask_threshold 250`, and use
`--ddim_steps 200 --ddim_eta 1 --guidance_scale 2`. Keep EMA and the
three-sample vote. Use `--limit 4` for a short run on any benchmark split.

## Scoring protocol

- **A-IoU** sums amodal intersections and unions over all valid target instances, then divides the sums. Each prediction includes the known visible region.
- **O-IoU** applies the same aggregation to the invisible regions. Subtract the visible region from the full masks and score the targets with a nonempty ground-truth invisible region.

The scorer uses the instance list you supply. For a comparison, keep the instance IDs and annotations fixed across methods and provide each method's prediction paths.

## 1. Export the masks

For each evaluated object, export its visible annotation, amodal annotation, and amodal prediction as single-channel PNGs. Use 0 for background and 255 for foreground. The three files must have the same dimensions at the original image resolution. The visible annotation must be nonempty and contained within the amodal annotation.

## 2. Build the instance manifest

Create `instances.json` as a JSON array with one record per target. Give each record a unique `id` and make file paths relative to the manifest. For example:

```text
evaluation/
├── instances.json
├── masks/
│   ├── scene_001_target_02_amodal.png
│   └── scene_001_target_02_visible.png
└── predictions/
    └── scene_001_target_02.png
```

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

## 3. Compute the scores

Activate the environment from the [quick start](../README.md#quick-start). From the repository root, point the scorer to your manifest. Redirect the JSON output to keep a results file.

```bash
python tools/score_masks.py /path/to/evaluation/instances.json > scores.json
```

The JSON includes `instances`, `occluded_instances`, `amodal_iou`, and `invisible_iou`. Scores use a 0–100 scale. `invisible_iou` is `null` when the manifest has no occluded targets.

## Check the example

```bash
python tools/score_masks.py examples/mask_scoring/instances.json
```

```json
{
  "instances": 2,
  "occluded_instances": 1,
  "amodal_iou": 80.0,
  "invisible_iou": 50.0
}
```

The extra prediction on the unoccluded instance contributes to A-IoU. O-IoU uses the occluded instance only. See the [example manifest](../examples/mask_scoring/instances.json).

## Troubleshooting

| Scorer message | What to check |
| --- | --- |
| `Mask must be single-channel` | Export each mask as a grayscale PNG. |
| `Mask dimensions differ` | Match the visible, amodal, and prediction masks to the original image grid. |
| `Invalid visible annotation` | Check that the visible mask has foreground pixels and that all of them belong to the amodal annotation. |
| `Duplicate instance ID` | Give every target object a distinct `id`, including targets that share an image. |
