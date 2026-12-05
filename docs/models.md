# Inference guide

Model inference code and checkpoints are pending release. Use these steps to prepare inputs and follow the paper's inference settings.

## 1. Prepare an image and visible mask

1. Save the scene as an RGB image.
2. Export a single-channel PNG for one target object. Use white for the target's visible pixels and black elsewhere, including occluded areas.
3. Keep the image and the mask at the same original resolution, with matching orientation and crop. For multiple targets in one image, prepare one mask per target.

Example input layout:

```text
data/custom/
├── scene_001.png
└── scene_001_target_02_visible.png
```

Resize both inputs to 256 × 256 for model inference. Use nearest-neighbor interpolation for the mask to preserve its binary values. Retain the original-resolution mask and image dimensions for scoring the output.

## 2. Choose a model variant

| Variant | Use case | Amodal mask | Release status |
| --- | --- | --- | --- |
| GEODE-Comp | Zero-shot completion after training on synthetic occlusion pairs | Combine the visible mask with pixels at or below grayscale intensity 250 in the generated RGB | Completion checkpoint under validation |
| GEODE | Boundary-guided decoding with COCO-A-trained predictor and decoder | Decode the joint RGB–SDF proposal with the observed image latent, visible mask, and predicted positive boundary | Full model and boundary predictor pending release |

The full model uses frozen [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) features to predict the target's positive boundary.

## 3. Full GEODE inference settings

| Setting | Value |
| --- | --- |
| Inference resolution | 256 × 256 |
| DDIM steps per sample | 8 |
| DDIM eta | 0 |
| Classifier-free guidance scale | 3 |
| Weights | EMA |
| Mask probability threshold | 0.5 |
| Aggregation | Per-pixel majority vote over three independently initialized samples |

The joint proposal contains a completed RGB appearance and an SDF shape state. The positive-boundary map indicates where the hidden region attaches to the visible contour.

## 4. Export masks for evaluation

Project the binary amodal prediction back to the original image grid and retain the known visible region. Save it as a single-channel PNG on the same grid as the visible and ground-truth amodal masks. Use the [evaluation walkthrough](evaluation.md) to compute A-IoU and O-IoU.
