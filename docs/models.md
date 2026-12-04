# Models

GEODE takes a single RGB image and a binary visible mask for one target object. The image and mask share a pixel coordinate system. Resize the RGB input and the mask to 256 × 256 for inference, using nearest-neighbor interpolation for the mask. Project predictions back to the input image grid for scoring.

| Variant | Training | Mask readout | Checkpoints |
| --- | --- | --- | --- |
| GEODE-Comp | RGB–SDF completion trained on synthetic occlusion pairs | Threshold the generated RGB's grayscale intensity at 250 on the 8-bit scale and union with the visible mask | Completion checkpoint under validation |
| GEODE | Completion module plus COCO-A-trained positive-boundary predictor and segmentation decoder | Decode the sampled proposal with the observed image latent, visible mask, and predicted positive boundary | Full-model and boundary-predictor release files pending |

For the full GEODE model, the manuscript uses **8 DDIM steps per sample**, `eta = 0`, classifier-free guidance scale `3`, and EMA weights. It thresholds probabilities at `0.5` and takes a per-pixel majority vote over three independently initialized samples. The visible pixels are retained in the final amodal mask.

The inspectable intermediate predictions are a whole-object appearance, an SDF shape state, and a target-conditioned positive-boundary map. The completed appearance and SDF show the global shape hypothesis. The boundary map shows where the hidden region attaches to the visible contour.
