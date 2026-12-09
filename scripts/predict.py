"""Predict an amodal mask from one aligned RGB image and visible-mask PNG."""

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "geode": ("geode.yaml", 8, 0.0, 3.0),
    "geode-comp": ("disentangled.yaml", 200, 1.0, 2.0),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--visible-mask", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--boundary-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="geode")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.variant == "geode" and args.boundary_checkpoint is None:
        parser.error("--boundary-checkpoint is required for GEODE")
    if args.output.suffix.lower() != ".png":
        parser.error("--output must be a PNG file")
    return args


def main():
    args = parse_args()

    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from PIL import Image

    from scripts.eval_coco_amodal import mask_from_rgb_completion, majority_vote
    from scripts.sample_disentangled import infer_with_model, load_model_from_config

    with Image.open(args.image) as source:
        image = np.asarray(source.convert("RGB"))
    with Image.open(args.visible_mask) as source:
        visible = np.asarray(source.convert("L")) > 0
    if image.shape[:2] != visible.shape or not visible.any():
        raise ValueError("Provide a nonempty visible mask aligned to the RGB image.")

    filename, steps, eta, guidance = VARIANTS[args.variant]
    config = OmegaConf.load(args.config or (ROOT / "configs" / filename))
    config.model.params.pop("ckpt_path", None)
    full_model = args.variant == "geode"
    if full_model:
        config.model.params.pred_bplus_ckpt = str(args.boundary_checkpoint.resolve())
    device = args.device
    torch.manual_seed(args.seed)
    model = load_model_from_config(config, str(args.checkpoint), device)
    if full_model and not getattr(model, "segmentation_unet_enabled", False):
        raise ValueError("The GEODE configuration must enable its segmentation decoder.")

    image_in = np.asarray(Image.fromarray(image).resize((256, 256), Image.Resampling.BILINEAR))
    visible_in = np.asarray(
        Image.fromarray(visible.astype(np.uint8) * 255).resize((256, 256), Image.Resampling.NEAREST)
    )
    if not visible_in.any():
        raise ValueError("The visible mask is empty after resizing to 256 × 256.")

    rgb_samples, masks = infer_with_model(
        model,
        image_in,
        visible_in,
        device,
        scale=guidance,
        n_samples=3,
        ddim_steps=steps,
        ddim_eta=eta,
        use_ema=True,
        use_segmentation_unet_mask=full_model,
        seg_unet_input_mode="ddim-latent" if full_model else None,
        mask_threshold=0.5,
    )
    if not full_model:
        masks = [mask_from_rgb_completion(rgb, visible_in, threshold=250) for rgb in rgb_samples]
    # Project the prediction back before restoring the original visible pixels.
    voted = Image.fromarray(majority_vote(masks).astype(np.uint8) * 255)
    height, width = visible.shape
    mask = (np.asarray(voted.resize((width, height), Image.Resampling.NEAREST)) > 0) | visible
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255).save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
