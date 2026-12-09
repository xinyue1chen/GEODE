# Reproduce GEODE

Run the commands from the repository root. The training configurations target
Linux, Python 3.10, PyTorch 2.6 and NVIDIA GPUs. The CPU mask-scoring example
uses the smaller `requirements.txt` environment.

## Install

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-model.txt
```

Full GEODE uses frozen DA3 features. Install the DA3 revision used for the model
interface and apply the patch that defers imports for optional 3D exporters.

```bash
mkdir -p vendor
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git vendor/Depth-Anything-3
git -C vendor/Depth-Anything-3 checkout 41736238f5bced4debf3f2a12375d2466874866d
git -C vendor/Depth-Anything-3 apply "$PWD/patches/depth-anything-3-lazy-imports.patch"
python -m pip install -r requirements-model.txt -e vendor/Depth-Anything-3
```

DA3 loads `depth-anything/DA3MONO-LARGE` from Hugging Face by default. Set
`GEODE_DA3_MODEL` to the path to a local copy for offline use. The RGB
conditioner uses OpenAI CLIP ViT-L/14 and caches its weights on first use.
[DA3 weights](https://huggingface.co/depth-anything/DA3MONO-LARGE)

## Prepare data

- Download the official pix2gestalt occlusion pairs. Place their
  `occlusion/`, `whole/`, `whole_mask/`, and `visible_object_mask/`
  directories under `data/pix2gestalt_occlusions_release/`. Use
  `GEODE_P2G_ROOT` to point to a different location. The loader pairs images
  and masks by sample, uses the last 1% of the sorted release for validation,
  and supplies the full mask for SDF supervision. [Dataset download](https://github.com/cvlab-columbia/pix2gestalt#dataset)
- Put the COCO-A split JSON files under `data/cocoa/amodal_annotations/` and the
  matching COCO images under `data/cocoa/images/{train,val,test}2014/`.
  The config supports relocation through `GEODE_COCOA_ROOT`. The loader
  decodes the visible and amodal polygons, aligns them with the image,
  and constructs the positive-boundary and extent targets on load.
  [COCO-A loader](../ldm/data/cocoa_joint.py) · [Target generation](../ldm/experiment2/targets.py)
- For transfer evaluation, pass the BSDS-A split JSON and image directory to
  the COCO-A evaluator. Pass the KINS `update_test_2020.json` and
  `testing/image_2/` to the KINS evaluator. The evaluation commands below
  take the files directly.

Check the training inputs before starting each stage.

```bash
python -m scripts.check_data pix2gestalt --root data/pix2gestalt_occlusions_release
python -m scripts.check_data cocoa \
  --annotations data/cocoa/amodal_annotations/COCO_amodal_train2014.json \
  --images data/cocoa/images/train2014
```

## Train the completion model

Use the official five-epoch pix2gestalt checkpoint as initialization. Set its
path in the command. The model initializes the RGB and conditioning channels
from pix2gestalt and initializes the two SDF input slots to zero. Train for
ten epochs and select the checkpoint with the lowest EMA validation
diffusion loss. [Pix2Gestalt checkpoint download](https://github.com/cvlab-columbia/pix2gestalt#inference-and-weights)

```bash
python main.py --train --no-test --scale_lr false --seed 23 \
  --base configs/disentangled.yaml --logdir outputs/completion -- \
  model.params.ckpt_path=checkpoints/pix2gestalt.ckpt
```

## Train the positive-boundary predictor

```bash
python main.py --train --no-test --scale_lr false --seed 42 \
  --base configs/experiment2_geometry.yaml --logdir outputs/boundary
```

The config uses the COCO-A training and validation splits. Its checkpoint
selection uses the validation loss. Place the selected checkpoint at
`checkpoints/boundary.ckpt`, or set `GEODE_BOUNDARY_CHECKPOINT` to its path.

## Train the GEODE decoder

Use the completion checkpoint trained above as `checkpoints/geode-comp.ckpt`.
The decoder learns invisible-mask prediction on COCO-A with the frozen
completion model and positive-boundary predictor.

```bash
python main.py --train --no-test --scale_lr false --seed 42 \
  --base configs/geode.yaml --logdir outputs/geode -- \
  model.params.ckpt_path=checkpoints/geode-comp.ckpt
```

Select a decoder checkpoint using EMA validation invisible IoU. The
checkpoint configuration is saved alongside the training outputs. Use the
same model settings at evaluation time. A warm start from a completion
checkpoint with a 1 × 1 RGB output convolution requires
`model.params.unet_config.params.pix2gestalt_head_warmstart=false`. The
documented completion training uses 3 × 3.

Use `--devices` and `lightning.trainer.accumulate_grad_batches` to adapt the
GPU count while preserving the effective batch size. To continue a run with
its optimizer state, pass `--resume` with the run's last checkpoint.

## Test and evaluate

See the [single-image inference command](models.md) and the
[benchmark evaluation commands](evaluation.md). Install pytest and run the
model and data tests from the repository root.

```bash
python -m pip install pytest
python -m pytest -q tests
```
