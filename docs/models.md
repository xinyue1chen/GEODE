# Inference

Use an RGB image and a single-channel PNG on the same pixel grid. The target's
visible pixels are white and the background is black. Prepare one mask per
target. The inference entry point resizes inputs to 256 × 256, runs the model,
and writes an amodal mask on the original grid.

## GEODE

Use a trained GEODE decoder checkpoint and its compatible positive-boundary
checkpoint. The model samples three RGB–SDF proposals with EMA weights,
uses 8 DDIM steps per proposal with guidance 3 and eta 0, and combines the
decoder masks by majority vote.

```bash
python -m scripts.predict \
  --image scene.png --visible-mask visible.png \
  --checkpoint checkpoints/geode.ckpt \
  --boundary-checkpoint checkpoints/boundary.ckpt \
  --output outputs/amodal.png
```

## GEODE-Comp

Use the completion checkpoint. This variant reads the mask from completed
RGB using grayscale intensity 250, then combines the three sample masks.
It uses 200 DDIM steps, guidance 2, and eta 1.

```bash
python -m scripts.predict --variant geode-comp \
  --image scene.png --visible-mask visible.png \
  --checkpoint checkpoints/geode-comp.ckpt \
  --output outputs/amodal.png
```

Use `--config` to load the configuration saved for a particular run. The
training commands produce the required checkpoints. [Training guide](reproduce.md)
