#!/usr/bin/env python3
"""Measure the existing full GEODE inference path, without editing shared code.

One target instance per call, three samples in a single DDIM batch, eight
steps. Use uninstrumented calls for headline latency and a separate pass
with synchronized wrappers for a component breakdown. File I/O, annotation
parsing, model loading, metrics and visualization are outside the timer.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.sample_disentangled as sampling
from scripts.eval_coco_amodal import load_cocoa, get_visible_mask, majority_vote
from ldm.models.diffusion.ddpm import _load_pred_bplus_model


def summarize(values):
    a = np.asarray(values, dtype=np.float64)
    return dict(n=len(values), mean_ms=float(a.mean()), median_ms=float(np.median(a)),
                p95_ms=float(np.percentile(a, 95)), std_ms=float(a.std()))


class Timers:
    def __init__(self, device):
        self.device, self.times, self.counts, self.originals = device, {}, {}, []

    def wrap(self, owner, attribute, label):
        original = getattr(owner, attribute)
        self.originals.append((owner, attribute, original))

        def timed(*args, **kwargs):
            torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            result = original(*args, **kwargs)
            torch.cuda.synchronize(self.device)
            self.times[label] = self.times.get(label, 0.) + (time.perf_counter() - start) * 1000.
            self.counts[label] = self.counts.get(label, 0) + 1
            return result
        setattr(owner, attribute, timed)

    def restore(self):
        for owner, attribute, original in reversed(self.originals):
            setattr(owner, attribute, original)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--config', default='configs/disentangled_seg_adapt_predbplus_lora.yaml')
    p.add_argument('--annotation-json', required=True)
    p.add_argument('--image-root', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--iters', type=int, default=20)
    p.add_argument('--profile-iters', type=int, default=10)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--target', choices=['amodal', 'invisible'], default='invisible')
    args = p.parse_args()
    if min(args.iters, args.profile_iters, args.warmup) < 1:
        raise ValueError('positive warmup and sample counts required')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    memory_bytes = torch.cuda.get_device_properties(device).total_memory
    print(f'BENCHMARK_GPU name={torch.cuda.get_device_name(device)} memory_GiB={memory_bytes / 2**30:.2f}', flush=True)
    if memory_bytes < 20 * 2**30:
        raise RuntimeError('Full benchmark requires >=20 GiB; do not run on a small MIG slice')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    cfg = OmegaConf.load(args.config)
    overrides = dict(
        lora_rank=0, image_size=args.size // 8, geom_encoder='da3', da3_process_res=504,
        segmentation_unet_input_mode='ddim-latent', segmentation_unet_include_sigma=True,
        segmentation_unet_include_mv=True, segmentation_unet_include_z_occ=True,
        segmentation_unet_disable_completion_prior=False,
        segmentation_unet_target_mode=args.target, segmentation_unet_pred_bplus_input=True,
        segmentation_unet_arch='unet', segmentation_unet_geom_enabled=False,
        segmentation_unet_geom_mid_enabled=False, segmentation_unet_geom_up3_enabled=False,
        segmentation_unet_geom_support_enabled=False, segmentation_unet_causal_enabled=False,
        segmentation_unet_ddim_steps=8, segmentation_unet_ddim_eta=0.,
        segmentation_unet_ddim_guidance_scale=3., bplus_aux_enabled=False,
    )
    for key, value in overrides.items():
        cfg.model.params[key] = value
    cfg.model.params.unet_config.params.image_size = args.size // 8
    cfg.model.params.first_stage_config.params.ddconfig.resolution = args.size
    cfg.model.params.unet_config.params.pix2gestalt_head_warmstart = False
    model = sampling.load_model_from_config(cfg, args.ckpt, device, verbose=True)
    # Preserve parameter flags: LitEma uses them to identify tracked weights.
    # Actual inference runs under no_grad, without changing the EMA contract.
    model.eval()
    # This is the exact cached predictor the formal inference function uses.
    predictor = _load_pred_bplus_model(model.pred_bplus_ckpt, str(device))
    predictor.eval().requires_grad_(False)

    # Load fixed, valid COCO-A instances before timing. No amodal GT is used.
    images, annotations = load_cocoa(args.annotation_json)
    instances = []
    needed = max(args.iters, args.profile_iters, args.warmup)
    for ann in annotations:
        info = images.get(ann['image_id'])
        if info is None:
            continue
        path = Path(args.image_root) / info['file_name']
        if not path.exists():
            path = Path(args.image_root) / Path(info['file_name']).name
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for region_idx, region in enumerate(ann.get('regions', [])):
            visible = get_visible_mask(region, info['height'], info['width'])
            if visible is None or not visible.any():
                continue
            instances.append(dict(rgb=rgb, visible=visible, image_id=ann['image_id'],
                                  region_idx=region_idx, filename=info['file_name']))
            if len(instances) >= needed:
                break
        if len(instances) >= needed:
            break
    if len(instances) < needed:
        raise RuntimeError(f'only {len(instances)} valid instances, require {needed}')

    def prepare(item):
        rgb = cv2.resize(item['rgb'], (args.size, args.size), interpolation=cv2.INTER_AREA)
        vis = cv2.resize((item['visible'] * 255).astype(np.uint8), (args.size, args.size),
                         interpolation=cv2.INTER_NEAREST)
        return rgb, vis

    def infer(rgb, vis):
        return sampling.infer_with_model(
            model=model, input_image=rgb, visible_mask=vis, device=device,
            scale=3., n_samples=3, ddim_steps=8, ddim_eta=0., h=args.size, w=args.size,
            use_ema=True, use_segmentation_unet_mask=True, seg_unet_input_mode='ddim-latent',
            mask_threshold=.5, return_mask_probs=True, return_sigma_probs=False)

    def vote(outputs, item):
        height, width = item['visible'].shape
        masks = [cv2.resize(m.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
                 for m in outputs[1]]
        return majority_vote(masks)

    def run(item):
        rgb, vis = prepare(item)
        return vote(infer(rgb, vis), item)

    cold_start = time.perf_counter()
    with torch.no_grad():
        for i in range(args.warmup):
            run(instances[i])
    torch.cuda.synchronize(device)
    warmup_seconds = time.perf_counter() - cold_start
    torch.cuda.reset_peak_memory_stats(device)
    resident_bytes = torch.cuda.memory_allocated(device)
    rows = []
    with torch.no_grad():
        for i in range(args.iters):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            prediction = run(instances[i])
            torch.cuda.synchronize(device)
            elapsed = (time.perf_counter() - start) * 1000.
            rows.append(dict(index=i, image_id=instances[i]['image_id'],
                             region_idx=instances[i]['region_idx'], total_ms=elapsed,
                             output_sha256=hashlib.sha256(prediction.tobytes()).hexdigest()))
            print(json.dumps({'pass':'end_to_end', **rows[-1]}), flush=True)
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)

    # Separate pass: synchronized wrappers perturb execution, so these totals
    # are not substituted for the uninstrumented headline latency above.
    timers = Timers(device)
    timers.wrap(predictor, '_geometry', 'da3_feature_extraction')
    timers.wrap(predictor.network, 'forward', 'boundary_predictor')
    timers.wrap(sampling, 'sample_disentangled', 'ddim_three_samples_batch3_k8')
    timers.wrap(model, 'get_learned_conditioning', 'clip_conditioning')
    timers.wrap(model.cc_projection, 'forward', 'conditioning_projection')
    timers.wrap(model, 'encode_first_stage', 'vae_condition_encodings')
    timers.wrap(model, 'decode_first_stage', 'rgb_vae_decode')
    timers.wrap(model.segmentation_unet, 'forward', 'mask_decoder')
    profiled = []
    try:
        # Verify instrumentation does not change a fixed-seed prediction.
        timers.restore()
        torch.manual_seed(12345)
        reference = run(instances[0])
        originals = list(timers.originals)
        timers.originals.clear()
        for owner, attr, _ in originals:
            labels = {('_geometry'): 'da3_feature_extraction',
                      'sample_disentangled': 'ddim_three_samples_batch3_k8',
                      'get_learned_conditioning': 'clip_conditioning',
                      'encode_first_stage': 'vae_condition_encodings',
                      'decode_first_stage': 'rgb_vae_decode'}
            label = labels.get(attr)
            if label is None:
                label = ('boundary_predictor' if owner is predictor.network else
                         'mask_decoder' if owner is model.segmentation_unet else 'conditioning_projection')
            timers.wrap(owner, attr, label)
        torch.manual_seed(12345)
        check = run(instances[0])
        if not np.array_equal(reference, check):
            raise RuntimeError('instrumented output differs from uninstrumented reference')
        for i in range(args.profile_iters):
            timers.times, timers.counts = {}, {}
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            rgb, vis = prepare(instances[i])
            prep_ms = (time.perf_counter() - t0) * 1000.
            outputs = infer(rgb, vis)
            tv = time.perf_counter()
            vote(outputs, instances[i])
            vote_ms = (time.perf_counter() - tv) * 1000.
            torch.cuda.synchronize(device)
            total_ms = (time.perf_counter() - t0) * 1000.
            components = dict(timers.times, input_resize=prep_ms, resize_and_vote=vote_ms)
            components['other_overhead'] = total_ms - sum(components.values())
            profiled.append(dict(index=i, total_ms=total_ms, components_ms=components,
                                 calls=timers.counts.copy()))
            print(json.dumps({'pass':'profile', **profiled[-1]}), flush=True)
    finally:
        timers.restore()
    report = dict(
        hardware=dict(gpu=torch.cuda.get_device_name(device),
                      total_memory_bytes=torch.cuda.get_device_properties(device).total_memory,
                      hostname=platform.node(), torch=torch.__version__, cuda=torch.version.cuda,
                      cpu_threads=torch.get_num_threads()),
        protocol=dict(dataset='COCO-A test, first valid instances in annotation order',
                      ckpt=str(Path(args.ckpt).resolve()), pred_bplus_ckpt=model.pred_bplus_ckpt,
                      config=args.config, overrides=overrides, size=args.size, da3_process_res=504,
                      instances_per_call=1, n_samples=3, sample_batch_size=3, ddim_steps=8,
                      guidance=3., eta=0., use_ema=True, target=args.target,
                      diffusion_parameter_dtype=str(next(model.model.parameters()).dtype),
                      warmup=args.warmup, warmup_seconds=warmup_seconds,
                      timed_includes='input resize, conditioning, full formal inference including DA3, '
                                     'three-sample DDIM, RGB decode, mask decode, CPU transfer, '
                                     'formal gc/cache cleanup, original-resolution resize and vote',
                      timed_excludes='file I/O, annotations, model/checkpoint initialization, '
                                     'metric computation and saved visualizations',
                      instrumentation_output_equal=True),
        end_to_end=summarize([r['total_ms'] for r in rows]),
        memory=dict(resident_allocated_bytes=resident_bytes, peak_allocated_bytes=peak_allocated,
                    peak_reserved_bytes=peak_reserved),
        component_profile={k:summarize([r['components_ms'][k] for r in profiled])
                           for k in profiled[0]['components_ms']},
        profile_total=summarize([r['total_ms'] for r in profiled]),
        raw_end_to_end=rows, raw_profile=profiled,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2)+'\n')
    print('BENCHMARK_COMPLETE '+json.dumps({'output':str(out), 'latency':report['end_to_end'],
                                          'memory':report['memory']}), flush=True)


if __name__ == '__main__':
    main()
