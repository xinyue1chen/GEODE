<p align="center">
  <img src="assets/geode-banner.png" width="960" alt="GEODE. A foreground occluder hides part of the target. The mint positive boundary highlights the visible contour adjoining the hidden region, which has a dashed outer contour.">
</p>

<h1 align="center">Where and How Far</h1>
<p align="center"><strong>Geometry-Aware Completion for Amodal Segmentation</strong></p>

<p align="center">
  <a href="#updates">Updates</a> &nbsp;·&nbsp;
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="docs/reproduce.md">Training</a> &nbsp;·&nbsp;
  <a href="#inference">Inference</a> &nbsp;·&nbsp;
  <a href="docs/evaluation.md">Evaluation</a>
</p>

Given an RGB image and the visible mask of a target object, **GEODE** recovers its full extent, including the regions hidden behind other objects. It generates a whole-object proposal and predicts the contour segments where the visible object continues behind an occluder.

## Updates

- **Coming soon.** Release the checkpoint.
- **December 9, 2026.** Released the data loaders, model, training, inference, and benchmark evaluation code.
- **December 5, 2026.** Added setup instructions and an inference guide.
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

Run GEODE on an RGB image and its visible-object mask with a trained checkpoint.

```bash
python -m scripts.predict --image scene.png --visible-mask visible.png \
  --checkpoint checkpoints/geode.ckpt \
  --boundary-checkpoint checkpoints/boundary.ckpt \
  --output outputs/amodal.png
```

The [inference guide](docs/models.md) covers GEODE and GEODE-Comp. The
[training guide](docs/reproduce.md) includes environment setup, dataset
preparation, and the steps to train the completion model, positive-boundary
predictor, and decoder. Checkpoint downloads are pending.

## Acknowledgments

GEODE builds on [pix2gestalt](https://github.com/cvlab-columbia/pix2gestalt) for whole-object completion and uses [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) features for positive-boundary prediction.

Third-party notices are included in [licenses](licenses/README.md).
