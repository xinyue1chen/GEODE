<p align="center">
  <img src="assets/geode-banner.png" width="960" alt="GEODE. A foreground occluder hides part of the target. The mint positive boundary highlights the visible contour adjoining the hidden region, which has a dashed outer contour.">
</p>

<h1 align="center">Where and How Far</h1>
<p align="center"><strong>Geometry-Aware Completion for Amodal Segmentation</strong></p>

<p align="center">
  <a href="#updates">Updates</a> &nbsp;·&nbsp;
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#inference">Inference</a> &nbsp;·&nbsp;
  <a href="docs/evaluation.md">Evaluation</a>
</p>

Given an RGB image and the visible mask of a target object, **GEODE** recovers its full extent, including the regions hidden behind other objects. It generates a whole-object proposal and predicts the contour segments where the visible object continues behind an occluder.

## Updates

- **December 5, 2026.** Added setup instructions, a guide for preparing inference inputs, and a walkthrough for scoring custom predictions.
- **December 4, 2026.** The project preview is available with the architecture overview and a runnable A/O-IoU scoring example.

## Method

| Question | GEODE component |
| --- | --- |
| **How far does the object extend?** | A latent diffusion model generates whole-object RGB and a signed distance field (SDF) jointly. Shape features modulate RGB denoising through FiLM. |
| **Where does the hidden region attach?** | The positive-boundary predictor uses the image, visible mask, and frozen Depth Anything 3 (DA3) features to locate attachment sites along the visible contour. |
| **What is the complete mask?** | A segmentation decoder combines the sampled RGB–SDF proposal, observed image latent, visible mask, and predicted positive-boundary map. |

![GEODE architecture showing joint RGB–SDF completion and positive-boundary-guided mask decoding](assets/framework.png)

**GEODE-Comp** is the zero-shot completion-only variant. It reads out a mask from the completed appearance. **GEODE** adds the COCO-A-trained boundary predictor and mask decoder. Its BSDS-A and KINS evaluations measure transfer from COCO-A.

## Quick start

Run the mask-scoring example on a CPU with Python 3.10 or later.

### 1. Clone the repository

```bash
git clone https://github.com/xinyue1chen/GEODE.git
cd GEODE
```

### 2. Set up a Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 3. Score the example masks

```bash
python tools/score_masks.py examples/mask_scoring/instances.json
```

The example contains two target instances, including one occluded target. The expected scores are **80.0 A-IoU** and **50.0 O-IoU**. Follow the [evaluation walkthrough](docs/evaluation.md) to prepare a manifest and score your own predictions.

## Inference

Use one RGB image and one binary visible mask for the target object. Keep the files aligned on the same pixel grid. Full GEODE uses **8 DDIM steps per sample** and combines three samples by pixel-wise majority vote. The amodal output includes the visible and predicted hidden regions.

Model inference code and checkpoints are pending release. The [inference guide](docs/models.md) gives the input layout, variant selection, and sampling settings.

## Acknowledgments

GEODE builds on [pix2gestalt](https://github.com/cvlab-columbia/pix2gestalt) for whole-object completion and uses [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) features for positive-boundary prediction.
