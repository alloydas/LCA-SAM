#!/usr/bin/env python
"""
train_sam3_lsa.py
=================
Fine-tune SAM 3's tracker with LSA blocks on the paired lighting splits.

Mirrors version_train_sam_lsa.py: same paired clean-vs-variant batches, same
bce+dice supervised loss blended by --sup_w, same L1 consistency across the two
views weighted by --cons_w, same variants and per-group learning rates.  The
loss, prompt sampling and metric code are IMPORTED from the SAM scripts rather
than re-implemented, so the two models are trained and scored identically.

What differs from SAM (all of it forced by the model, not by choice):
  * Sam3TrackerModel is driven through its processor; prompts are scaled from
    the 256x256 mask space onto the image and passed as input_points/boxes.
  * The encoder is run ONCE per view with gradients enabled (LSA lives inside
    it), then the cached embedding is fed to the decoder per instance.
  * SAM 3 emits 288x288 mask logits; they are resized to 256 to match the GT.

Runs in the `sam23` conda env (torch 2.13 / transformers 5.x).

    python train_sam3_lsa.py --out_root <dataset> --variant lsa_only \
        --lsa_version v1 --seed 42 --epochs 20 --outdir ./trained_model/sam3_x
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

CUR = Path(__file__).resolve().parent
sys.path.append(str(CUR))

import wandb
from transformers import Sam3TrackerModel, Sam3TrackerProcessor

import evaluation_sam as E
from version_train_sam_lsa import bce_dice_loss
from sam3_lsa_patch import set_sam3_trainables, find_sam3_vit_layers
from sam23_adapter import _to_uint8_hwc, _scale_prompts, MASK_SIDE
from dataset.build_loader_split import build_pair_loader

MODEL_ID = "facebook/sam3"


# ---------------------------------------------------------------------------
# model I/O  (gradient-carrying; sam23_adapter's versions are no_grad for eval)
# ---------------------------------------------------------------------------

def image_embeddings_with_grad(model, pixel_values):
    """
    Differentiable re-implementation of Sam3TrackerModel.get_image_embeddings().

    The upstream method is decorated with @torch.no_grad() — it is an inference
    helper — so using it for training silently detaches the encoder and the loss
    comes back with no grad_fn.  That matters more here than for SAM, because
    LSA lives INSIDE the vision encoder: with the upstream helper, the LSA
    parameters can never receive gradient at all.

    Body mirrors upstream exactly (get_image_features -> add no_memory_embedding
    to the last map -> reshape to backbone_feature_sizes); only the decorator is
    dropped.  get_image_features itself is not no_grad, so it is safe to call.
    """
    batch_size = pixel_values.shape[0]
    image_outputs = model.get_image_features(pixel_values, return_dict=True)
    feature_maps = list(image_outputs.fpn_hidden_states)
    feature_maps[-1] = feature_maps[-1] + model.no_memory_embedding
    return [
        feat.permute(1, 2, 0).view(batch_size, -1, *feat_size)
        for feat, feat_size in zip(feature_maps, model.backbone_feature_sizes)
    ]


def encode(model, processor, image_3hw, device):
    """Run the vision encoder once, WITH grad — LSA lives inside it."""
    img = _to_uint8_hwc(image_3hw)
    inputs = processor(images=img, return_tensors="pt").to(device)
    emb = image_embeddings_with_grad(model, inputs["pixel_values"])
    return {"emb": emb, "hw": img.shape[:2]}


def decode(model, processor, handle, pt256, lab, box256, device):
    """Decode one instance to a [1,1,256,256] logit, keeping the graph."""
    h, w = handle["hw"]
    pts, labels, box = _scale_prompts(pt256, lab, box256, handle["hw"])
    inputs = processor(images=None, input_points=[[pts]], input_labels=[[labels]],
                       input_boxes=[[box]], original_sizes=[[h, w]],
                       return_tensors="pt").to(device)
    out = model(input_points=inputs.get("input_points"),
                input_labels=inputs.get("input_labels"),
                input_boxes=inputs.get("input_boxes"),
                image_embeddings=handle["emb"],
                multimask_output=True)
    masks, scores = out.pred_masks, out.iou_scores
    while masks.dim() > 4:
        masks = masks.squeeze(0)
    s = scores.reshape(-1)
    best = int(torch.argmax(s).item())
    logit = masks[0, best][None, None].float()
    if logit.shape[-2:] != (MASK_SIDE, MASK_SIDE):     # SAM 3 emits 288x288
        logit = F.interpolate(logit, size=(MASK_SIDE, MASK_SIDE),
                              mode="bilinear", align_corners=False)
    return logit


class _EvalShim:
    """Presents the live model to evaluation_sam.evaluate() (no_grad path)."""

    def __init__(self, model, processor, device):
        self.model, self.processor, self.device = model, processor, device
        self.image_encoder = type("S", (), {"img_size": 1024})()

    def eval(self):
        self.model.eval(); return self

    def encode(self, image_3hw):
        with torch.no_grad():
            return encode(self.model, self.processor, image_3hw, self.device)

    def decode(self, handle, pt256, lab, box256):
        with torch.no_grad():
            logit = decode(self.model, self.processor, handle,
                           pt256, lab, box256, self.device)
        return logit, 0.0          # conf unused by the mAP definition


def _eval_encode(m, image_3hw, img_size=1024):
    return m.encode(image_3hw)


def _eval_decode(m, handle, pt256, lab, box256, use_neg=True):
    return m.decode(handle, pt256, lab, box256)


# ---------------------------------------------------------------------------
# train step
# ---------------------------------------------------------------------------

def train_step(model, processor, optimizer, batch, device, scaler,
               dice_w, cons_w, sup_w, grad_clip, use_amp):
    """Per-instance loss accumulation, mirroring run_train_step()."""
    model.train()
    img1 = batch["img1"].to(device).float()
    img2 = batch["img2"].to(device).float()
    m1 = [E.resize_masks_to_256(m.to(device)) for m in batch["masks1"]]
    m2 = [E.resize_masks_to_256(m.to(device)) for m in batch["masks2"]]
    B = img1.shape[0]

    total = sum(max(m1[b].shape[0], m2[b].shape[0]) for b in range(B))
    if total == 0:
        return 0.0, 0.0, 0.0, 0

    optimizer.zero_grad(set_to_none=True)
    accum = torch.zeros(1, device=device)
    sup_acc = cons_acc = 0.0
    n_inst = 0
    w = 1.0 / total

    for b in range(B):
        N1, N2 = m1[b].shape[0], m2[b].shape[0]
        if N1 == 0 and N2 == 0:
            continue
        with torch.autocast("cuda", enabled=use_amp):
            h1 = encode(model, processor, img1[b], device)
            h2 = encode(model, processor, img2[b], device)

        for n in range(min(N1, N2)):
            gt = m1[b][n, 0]
            pt, lab, box = E.sample_prompt_from_mask(gt.cpu())
            with torch.autocast("cuda", enabled=use_amp):
                l1 = decode(model, processor, h1, pt, lab, box, device)
                l2 = decode(model, processor, h2, pt, lab, box, device)
                g = gt.unsqueeze(0).unsqueeze(0)
                s1, _ = bce_dice_loss(l1, g, dice_w=dice_w)
                s2, _ = bce_dice_loss(l2, g, dice_w=dice_w)
                sup = sup_w * s1 + (1.0 - sup_w) * s2
                cons = F.l1_loss(torch.sigmoid(l1), torch.sigmoid(l2))
                inst = (sup + cons_w * cons) * w
            accum = accum + inst
            sup_acc += sup.item() * w
            cons_acc += cons.item() * w
            n_inst += 1

    if n_inst == 0:
        return 0.0, 0.0, 0.0, 0

    if not accum.requires_grad:
        raise RuntimeError(
            "loss has no grad_fn — the encoder was detached. Most likely an "
            "upstream @torch.no_grad() helper crept back into encode(); see "
            "image_embeddings_with_grad()."
        )
    scaler.scale(accum).backward()
    scaler.unscale_(optimizer)
    if grad_clip:
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], grad_clip)
    scaler.step(optimizer)
    scaler.update()
    return accum.item(), sup_acc, cons_acc, n_inst


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Fine-tune SAM 3 + LSA on paired lighting splits.")
    ap.add_argument("--out_root", type=str, required=True)
    ap.add_argument("--variant", type=str, default="lsa_only",
                    choices=["lsa_only", "lsa_plus_decoder", "decoder_only"])
    ap.add_argument("--lsa_version", type=str, default="v1",
                    choices=["v1", "v2", "v3"],
                    help="v1/v2 cost ~0.5M here; v3 ~11M (1024-wide, 10 blocks).")
    ap.add_argument("--lsa_bottleneck", type=int, default=8)
    ap.add_argument("--lsa_se_mid", type=int, default=16)
    ap.add_argument("--lsa_dropout", type=float, default=0.1)
    # Component ablation, same vocabulary as version_train_sam_lsa.py. These
    # are recorded in the checkpoint because evaluation_sam23.py rebuilds the
    # encoder from the blob and then loads STRICTLY -- an unrecorded ablation
    # would abort at eval rather than silently mis-score, but it would abort
    # every time.
    ap.add_argument("--lsa_ablate", type=str, default="",
                    help="Gates to remove from every LSA block: channel, "
                         "spatial, laplacian (alias contrast), or cbam for "
                         "channel+spatial. 'no_' prefix optional.")
    ap.add_argument("--gate_mode", type=str, default="learned",
                    choices=["learned", "fixed"],
                    help="Outer residual gate: 'learned' is the method; "
                         "'fixed' removes the parameter and adds the LSA "
                         "residual at full strength.")
    ap.add_argument("--lsa_blocks", type=str, default="",
                    help="Blocks to patch: '' / 'auto' for the last third "
                         "(10 of SAM 3's 32), 'last:N', 'first:N', or an "
                         "explicit index list.")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=2, help="scenes per step")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--train_scenes", type=int, default=None)
    ap.add_argument("--val_scenes", type=int, default=None)
    ap.add_argument("--dice_w", type=float, default=0.5)
    ap.add_argument("--cons_w", type=float, default=0.1)
    ap.add_argument("--sup_w", type=float, default=0.5)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no_amp", dest="amp", action="store_false")
    ap.add_argument("--grad_ckpt", action="store_true", default=True)
    ap.add_argument("--no_grad_ckpt", dest="grad_ckpt", action="store_false")
    ap.add_argument("--max_steps", type=int, default=None,
                    help="Cap steps per epoch (smoke tests).")
    ap.add_argument("--val_max_batches", type=int, default=None)
    ap.add_argument("--resume", type=str, default="auto")
    ap.add_argument("--outdir", type=str, default="./trained_model/sam3_lsa")
    ap.add_argument("--project", type=str, default="iclight-sam-lsa")
    ap.add_argument("--run_name", type=str, default="")
    ap.add_argument("--no_wandb", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed); torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and device.type == "cuda"
    print(f"[seed] {args.seed}  [amp] {use_amp}  [grad_ckpt] {args.grad_ckpt}")
    if device.type == "cuda":
        print(f"[gpu] {torch.cuda.get_device_name(0)}")

    # ---- model ----------------------------------------------------------
    processor = Sam3TrackerProcessor.from_pretrained(MODEL_ID)
    model = Sam3TrackerModel.from_pretrained(MODEL_ID, dtype=torch.float32)
    # Resolve the block spec against SAM 3's real depth (32, so the last third
    # is 10) rather than SAM's 12. The resolved list is what lands in the blob.
    from sam_lsa_patch import resolve_blocks_spec
    from sam3_lsa_patch import find_sam3_vit_layers as _find
    _layers, _ = _find(model)
    blocks_spec = resolve_blocks_spec(args.lsa_blocks, len(_layers))
    if blocks_spec == [] and args.variant in ("lsa_only", "lsa_plus_decoder"):
        raise SystemExit(
            f"variant={args.variant} with --lsa_blocks resolving to zero blocks "
            "has no LSA to train; use --variant decoder_only or evaluate the "
            "released weights zero-shot instead.")

    groups, patched = set_sam3_trainables(
        model, args.variant, lsa_version=args.lsa_version,
        blocks_to_patch=blocks_spec, gate_mode=args.gate_mode,
        bottleneck=args.lsa_bottleneck, se_mid=args.lsa_se_mid,
        dropout=args.lsa_dropout, ablate=args.lsa_ablate)
    model.to(device)
    if args.grad_ckpt:
        # Sam3TrackerModel raises "does not support gradient checkpointing", so
        # apply it directly to the ViT layers — the same monkey-patch approach
        # version_train_sam_lsa.enable_encoder_grad_checkpointing() uses for
        # SAM. use_reentrant=False is required: these layers take **kwargs.
        from torch.utils.checkpoint import checkpoint as _ckpt
        layers, _ = find_sam3_vit_layers(model)

        def _wrap(fwd):
            def inner(x, **kw):
                if torch.is_grad_enabled():
                    return _ckpt(lambda t: fwd(t, **kw), x, use_reentrant=False)
                return fwd(x, **kw)
            return inner

        for blk in layers:
            blk.forward = _wrap(blk.forward)
        print(f"[mem] gradient checkpointing on {len(layers)} ViT layers")

    optimizer = torch.optim.AdamW(groups) if groups else None
    if optimizer is None:
        raise SystemExit(f"variant={args.variant} produced no trainable params")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    print(f"[model] trainable={trainable:,} / {total_p:,} "
          f"({100*trainable/total_p:.3f}%)  patched_blocks={patched}")
    print(f"[lsa] version={args.lsa_version}  gate_mode={args.gate_mode}  "
          f"ablate={args.lsa_ablate or 'none'}  "
          f"blocks={args.lsa_blocks or 'auto (last third)'}")

    # ---- resume ---------------------------------------------------------
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    start_epoch, best_iou = 1, 0.0
    if args.resume != "never":
        cand = (outdir / "sam3_lsa_last.pth" if args.resume == "auto"
                else Path(args.resume))
        if cand.is_file():
            blob = torch.load(cand, map_location="cpu")
            model.load_state_dict(blob["model_state"], strict=False)
            if blob.get("opt_state"):
                optimizer.load_state_dict(blob["opt_state"])
            start_epoch = blob.get("epoch", 0) + 1
            best_iou = blob.get("best_iou", 0.0)
            print(f"[resume] {cand} -> epoch {start_epoch}, best {best_iou:.4f}")
        else:
            print(f"[resume] no checkpoint at {cand} — fresh start")

    # ---- data -----------------------------------------------------------
    tr_root, va_root = Path(args.out_root) / "train", Path(args.out_root) / "val"
    tr_ann = next((tr_root / "annotations").glob("*.json")).as_posix()
    va_ann = next((va_root / "annotations").glob("*.json")).as_posix()
    train_loader = build_pair_loader(
        root=tr_root.as_posix(), ann_file=tr_ann, max_scenes=args.train_scenes,
        pick_policy="clean_vs_random", size=args.size,
        batch_scenes=args.batch_size, workers=args.workers, shuffle=True)
    val_loader = build_pair_loader(
        root=va_root.as_posix(), ann_file=va_ann, max_scenes=args.val_scenes,
        pick_policy="clean_vs_random", size=args.size,
        batch_scenes=args.batch_size, workers=args.workers, shuffle=False)
    print(f"[data] train={len(train_loader.dataset)}  val={len(val_loader.dataset)}")

    # ---- wandb ----------------------------------------------------------
    if not args.no_wandb:
        wandb.init(project=args.project,
                   name=args.run_name or f"sam3-{args.variant}-{args.lsa_version}-s{args.seed}",
                   config=vars(args),
                   tags=["sam3", args.variant, f"lsa_{args.lsa_version}",
                         f"seed{args.seed}"],
                   resume="allow")

    # metrics come from evaluation_sam, driven through the shim
    E.encode_image, E.decode_single = _eval_encode, _eval_decode
    shim = _EvalShim(model, processor, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for epoch in range(start_epoch, args.epochs + 1):
        t0, run_loss, nsteps = time.time(), 0.0, 0
        for i, batch in enumerate(train_loader, 1):
            loss, sup, cons, n = train_step(
                model, processor, optimizer, batch, device, scaler,
                args.dice_w, args.cons_w, args.sup_w, args.grad_clip, use_amp)
            if n:
                run_loss += loss; nsteps += 1
            if i % 20 == 0:
                print(f"[epoch {epoch:03d} step {i:05d}] loss={run_loss/max(1,nsteps):.4f}")
                if not args.no_wandb:
                    wandb.log({"train/loss": run_loss / max(1, nsteps),
                               "train/sup": sup, "train/cons": cons})
            if args.max_steps and i >= args.max_steps:
                break
        print(f"[epoch {epoch:03d}] avg_loss={run_loss/max(1,nsteps):.4f} "
              f"steps={nsteps} ({time.time()-t0:.1f}s)")

        res = E.evaluate(shim, val_loader, device, world_size=1, use_amp=False,
                         max_batches=args.val_max_batches, desc=f"val-e{epoch}")
        miou = res["mIoU_avg"]
        print(f"[val] clean={res['mIoU_clean']:.4f} variant={res['mIoU_variant']:.4f} "
              f"avg={miou:.4f} mAP={res['mAP_avg']:.4f} "
              f"({int(res['n_instances'])} instances)")
        if not args.no_wandb:
            wandb.log({f"val/{k}": v for k, v in res.items()} | {"epoch": epoch})

        blob = {"epoch": epoch, "best_iou": best_iou,
                "model_state": model.state_dict(),
                "opt_state": optimizer.state_dict(),
                "args": vars(args), "patched_blocks": patched}
        torch.save(blob, outdir / "sam3_lsa_last.pth")
        if miou > best_iou:
            best_iou = miou
            blob["best_iou"] = best_iou
            torch.save(blob, outdir / "sam3_lsa_best.pth")
            print(f"[ckpt] new best {best_iou:.4f}")

    print(f"[done] best mIoU_avg={best_iou:.4f}")


if __name__ == "__main__":
    main()
