<p align="center">
  <img src="assets/geode-banner.png" width="960" alt="GEODE. The illustrated visible contour and positive boundary mark where the hidden object continues.">
</p>

<h1 align="center">Where and How Far</h1>
<p align="center"><strong>Geometry-Aware Completion for Amodal Segmentation</strong></p>

<p align="center">
  <a href="#updates">Updates</a> &nbsp;·&nbsp;
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#inference">Inference</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="docs/evaluation.md">Evaluation</a>
</p>

Given an RGB image and the visible mask of a target object, **GEODE** recovers its full extent, including the regions hidden behind other objects. It generates a whole-object proposal and predicts the contour segments where the visible object continues behind an occluder.

## Updates

- **December 4, 2026.** The project preview is available with the architecture overview and a runnable A/O-IoU scoring example.

## Method

| Question | GEODE component |
| --- | --- |
| **How far does the object extend?** | A latent diffusion model generates whole-object RGB and a signed distance field (SDF) jointly. Shape features modulate RGB denoising through FiLM. |
| **Where does the hidden region attach?** | The positive-boundary predictor uses the image, visible mask, and frozen Depth Anything 3 (DA3) features to locate attachment sites along the visible contour. |
| **What is the complete mask?** | A segmentation decoder combines the sampled RGB–SDF proposal, observed image latent, visible mask, and predicted positive-boundary map. |

![GEODE architecture showing joint RGB–SDF completion and positive-boundary-guided mask decoding](assets/framework.png)

**GEODE-Comp** is the zero-shot completion-only variant. It reads out a mask from the completed appearance. **GEODE** adds the COCO-A-trained boundary predictor and mask decoder. Its BSDS-A and KINS evaluations measure transfer from COCO-A.

## Inference

GEODE takes one RGB image and a binary visible mask of the target object on the same pixel grid. The full model uses **8 DDIM steps per sample** and combines three samples by pixel-wise majority vote. The output is a binary amodal mask at the input resolution, including the known visible region.

Inference code and checkpoints are pending release. See the [model guide](docs/models.md) for input preparation and sampling settings for GEODE and GEODE-Comp.

## Quick start

Run the mask scorer with Python 3.10 or later. The included example uses two small synthetic masks to demonstrate visible-region union and occlusion filtering.

```bash
python -m pip install -r requirements.txt
python tools/score_masks.py examples/mask_scoring/instances.json
```

See the [evaluation guide](docs/evaluation.md) for scoring your own predictions.

## Acknowledgments

GEODE builds on [pix2gestalt](https://github.com/cvlab-columbia/pix2gestalt) for whole-object completion and uses [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) features for positive-boundary prediction.
