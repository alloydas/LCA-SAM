"""
evaluate_sam_lsa.py
===================
Standalone evaluation for SAM (+LSA) checkpoints.

WHY mAP WAS BROKEN IN train_sam_lsa.py
---------------------------------------
The original code used SAM's IoU-prediction head score as the confidence
for the AP precision-recall ranking.  In a prompted segmentation setup
(1-to-1  GT → prediction), that head outputs values near 0.9+ for almost
every mask regardless of actual quality, so the ranking is essentially
random noise.  mAP therefore shows no signal even while mIoU improves.

THE FIX  (prompted-segmentation mAP)
--------------------------------------
For 1-to-1 prompted evaluation there is *no ranking step* — every GT
instance has exactly one prediction.  The correct AP is simply:

    AP@t  =  fraction of instances whose mask IoU ≥ t

    mAP   =  mean AP over COCO thresholds  [0.50, 0.55, …, 0.95]
    mAP50 =  AP@0.50
    mAP75 =  AP@0.75

This definition:
  • rises monotonically as masks improve  (same direction as mIoU)
  • is consistent with COCO segmentation evaluation for the prompted case
  • does not require a well-calibrated confidence score

Usage
-----
  # Evaluate a single checkpoint
  python evaluate_sam_lsa.py \\
      --checkpoint ./trained_model/lsa_plus_decoder/sam_lsa_best.pth \\
      --out_root   /path/to/dataset \\
      --split      val \\
      --model      vit_b \\
      --results_json ./eval_results.json

  # Zero-shot (no checkpoint, raw SAM)
  python evaluate_sam_lsa.py \\
      --variant zero_shot \\
      --ckpt_dir /path/to/sam/pretrained \\
      --out_root /path/to/dataset \\
      --model vit_b

  # Multi-GPU
  torchrun --nproc_per_node=4 evaluate_sam_lsa.py --checkpoint ...
"""

from __future__ import annotations

import os
import sys
import json
import random
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

CUR = Path(__file__).resolve().parent
sys.path.append(str(CUR))

from segment_anything import sam_model_registry
from sam_lsa_patch import patch_sam_image_encoder_with_lsa
from sam_resolution import (
    NATIVE_IMG_SIZE, infer_enc_size_from_state, set_encoder_resolution,
)
from sam_impl import HQ_VARIANTS, build_sam_model
from dataset.build_loader_split import build_pair_loader

# ---------------------------------------------------------------------------
# DDP helpers (same as train script)
# ---------------------------------------------------------------------------

def setup_ddp():
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        rank       = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank = local_rank = 0
        world_size = 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return rank, local_rank, world_size, device


def all_reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


# ---------------------------------------------------------------------------
# THE FIXED mAP  —  prompted-segmentation AP (no confidence ranking)
# ---------------------------------------------------------------------------

COCO_THRESHOLDS = np.linspace(0.50, 0.95, 10)   # [.50, .55, …, .95]


def compute_prompted_ap_at_threshold(
    ious: np.ndarray,
    iou_thresh: float,
) -> float:
    """
    AP@t for 1-to-1 prompted segmentation.

    Every GT has exactly one prediction — no ranking step is needed.
    A prediction is a true positive iff its mask IoU ≥ iou_thresh.

        AP@t = (# instances with IoU ≥ t) / (# total instances)

    This value rises when masks get better and falls when they degrade,
    giving the same signal direction as mIoU.
    """
    if len(ious) == 0:
        return 0.0
    return float((ious >= iou_thresh).mean())


def compute_prompted_map_metrics(ious: np.ndarray) -> Dict[str, float]:
    """
    Full COCO-style mAP for 1-to-1 prompted instance segmentation.

    Returns
    -------
    mAP     : mean AP over COCO thresholds [0.50 : 0.05 : 0.95]
    mAP_50  : AP @ IoU 0.50
    mAP_75  : AP @ IoU 0.75
    """
    if len(ious) == 0:
        return {"mAP": 0.0, "mAP_50": 0.0, "mAP_75": 0.0}

    aps = [compute_prompted_ap_at_threshold(ious, t) for t in COCO_THRESHOLDS]
    return {
        "mAP":    float(np.mean(aps)),
        "mAP_50": compute_prompted_ap_at_threshold(ious, 0.50),
        "mAP_75": compute_prompted_ap_at_threshold(ious, 0.75),
    }


# ---------------------------------------------------------------------------
# WHY the old code was wrong — kept here for reference / unit test
# ---------------------------------------------------------------------------

def _broken_compute_ap_at_threshold(
    confidences: np.ndarray,
    ious: np.ndarray,
    iou_thresh: float,
) -> float:
    """
    [BROKEN - for reference only]

    The original implementation.  Uses SAM's IoU-head score as confidence
    to rank predictions before computing the PR curve.

    Problem: in prompted segmentation SAM's IoU head outputs near-identical
    high scores for all masks.  The ranking is random noise, so AP never
    rises even as masks improve.

    Use compute_prompted_ap_at_threshold() instead.
    """
    if len(confidences) == 0:
        return 0.0
    order  = np.argsort(-confidences)
    tp     = (ious[order] >= iou_thresh).astype(np.float64)
    fp     = 1.0 - tp
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    n_gt   = len(confidences)
    recall    = tp_cum / n_gt
    precision = tp_cum / (tp_cum + fp_cum)
    ap = 0.0
    for r_level in np.linspace(0.0, 1.0, 101):
        prec_at = precision[recall >= r_level]
        ap += prec_at.max() if prec_at.size > 0 else 0.0
    return ap / 101.0


# ---------------------------------------------------------------------------
# SAM utility (mirrors train script exactly)
# ---------------------------------------------------------------------------

def sam_preprocess_torch(images: torch.Tensor, img_size: int = 1024) -> torch.Tensor:
    assert images.ndim == 4 and images.shape[1] == 3
    if images.max() > 1.5:
        images = images / 255.0
    _, _, H, W = images.shape
    scale = img_size / float(max(H, W))
    nh, nw = int(round(H * scale)), int(round(W * scale))
    resized = F.interpolate(images, size=(nh, nw), mode="bilinear", align_corners=False)
    padded  = F.pad(resized, (0, img_size - nw, 0, img_size - nh))
    mean = torch.tensor([123.675, 116.28,  103.53 ], device=images.device).view(1,3,1,1) / 255.0
    std  = torch.tensor([ 58.395,  57.12,   57.375], device=images.device).view(1,3,1,1) / 255.0
    return (padded - mean) / std


def resize_masks_to_256(masks: torch.Tensor) -> torch.Tensor:
    return F.interpolate(masks.unsqueeze(1), size=(256, 256), mode="nearest")


def sample_prompt_from_mask(
    mask_2d: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    H, W   = mask_2d.shape
    ys, xs = torch.where(mask_2d > 0.5)
    if ys.numel() == 0:
        return (
            torch.tensor([[W / 2.0, H / 2.0]], dtype=torch.float32),
            torch.tensor([0], dtype=torch.int64),
            torch.tensor([[0.0, 0.0, 0.0, 0.0]], dtype=torch.float32),
        )
    idx = random.randrange(ys.numel())
    pt  = torch.tensor([[xs[idx].float(), ys[idx].float()]], dtype=torch.float32)
    lab = torch.tensor([1], dtype=torch.int64)
    box = torch.tensor(
        [[xs.min().float(), ys.min().float(),
          xs.max().float(), ys.max().float()]],
        dtype=torch.float32,
    )
    return pt, lab, box


def encode_image(sam, image_3hw: torch.Tensor, img_size: int = 1024):
    """
    Stock SAM returns the embedding; HQ-SAM returns
    (embedding, interm_embeddings).  Passed through unchanged and unpacked
    in decode_single(), so callers stay implementation-agnostic.
    """
    img1024 = sam_preprocess_torch(image_3hw.unsqueeze(0), img_size=img_size)
    return sam.image_encoder(img1024)


def decode_single(
    sam,
    image_emb,
    pt256:     torch.Tensor,
    lab:       torch.Tensor,
    box256:    torch.Tensor,
    use_neg:   bool = True,
) -> Tuple[torch.Tensor, float]:
    """Returns (low_res_logit [1,1,256,256], iou_head_conf)."""
    interm = None
    if isinstance(image_emb, (tuple, list)):
        image_emb, interm = image_emb

    device   = image_emb.device
    img_size = sam.image_encoder.img_size
    scale    = float(img_size) / 256.0

    pts  = (pt256 * scale).to(device).unsqueeze(0)
    labs = lab.to(device).unsqueeze(0)

    if use_neg and box256.sum() > 0:
        x1, y1, x2, y2 = box256[0].tolist()
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        corners = torch.tensor([[0.,0.],[255.,0.],[0.,255.],[255.,255.]])
        d2  = (corners[:,0]-cx)**2 + (corners[:,1]-cy)**2
        neg = (corners[d2.argmax()] * scale).to(device).view(1,1,2)
        pts  = torch.cat([pts,  neg],                                              dim=1)
        labs = torch.cat([labs, torch.zeros(1,1,dtype=torch.int64,device=device)], dim=1)

    scaled_box = (box256 * scale).to(device).unsqueeze(0)
    sparse, dense = sam.prompt_encoder(
        points=(pts, labs), boxes=scaled_box, masks=None,
    )
    dec_kwargs = dict(
        image_embeddings=image_emb,
        image_pe=sam.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=True,
    )
    if interm is not None:                     # HQ-SAM decoder
        dec_kwargs["interm_embeddings"] = interm
        dec_kwargs["hq_token_only"]     = getattr(sam, "hq_token_only", False)

    low_res_masks, iou_preds = sam.mask_decoder(**dec_kwargs)
    best = iou_preds.argmax(dim=1).item()
    mask = low_res_masks[:, best : best + 1]   # [1, 1, img_size/4, img_size/4]

    # The decoder emits masks at a quarter of the encoder's input resolution:
    # 256 at the native 1024, but 32 at --enc_size 128.  IoU, mAP and prompt
    # sampling all live in a fixed 256 mask space, so resample here and the
    # encoder-resolution ablation changes nothing else downstream.
    if mask.shape[-1] != 256:
        mask = F.interpolate(
            mask.float(), size=(256, 256), mode="bilinear", align_corners=False
        )
    conf = iou_preds[0, best].item()
    return mask, conf


@torch.no_grad()
def compute_iou(pred: torch.Tensor, gt: torch.Tensor, thresh: float = 0.5) -> float:
    pred  = (pred.squeeze() > thresh)
    gt    = (gt.squeeze()   > 0.5)
    inter = (pred & gt).sum().item()
    union = (pred | gt).sum().item()
    if union == 0:
        return 1.0 if inter == 0 else 0.0
    return inter / union


# ---------------------------------------------------------------------------
# Model loader
# ---------------------------------------------------------------------------

def infer_lsa_kwargs_from_state(sam_state, model_name: str):
    """
    Recover the LSA architecture from a checkpoint that did not record it.

    `version_train_sam_lsa.py` stores `lsa_kwargs` in the blob, but the older
    `multi_train_new_loss.py` does not — and the build path below only patched
    LSA when `lsa_kwargs` was truthy.  The result was silent and undetectable:
    the encoder stayed unpatched, `load_state_dict(strict=False)` dropped every
    LSA weight as "unexpected", and the eval reported near-zero-shot numbers
    under a fine-tuned checkpoint's filename.

    Rather than guess from key-name heuristics that rot when a variant changes,
    patch a throwaway model with each version and take the one whose LSA key set
    matches exactly.  Returns None when the checkpoint has no LSA at all.
    """
    lsa_keys = {k for k in sam_state if ".lsa." in k}
    if not lsa_keys:
        return None
    for version in ("v1", "v2", "v3"):
        probe = sam_model_registry[model_name]()
        patch_sam_image_encoder_with_lsa(probe.image_encoder, lsa_version=version)
        if {k for k in probe.state_dict() if ".lsa." in k} == lsa_keys:
            return {"version": version}
    raise SystemExit(
        f"checkpoint has {len(lsa_keys)} LSA keys matching no known LSA version "
        f"(v1/v2/v3). Refusing to evaluate it as a plain SAM model."
    )


def load_model(args, device: torch.device):
    """
    Load SAM, optionally patch with LSA, and load checkpoint weights.
    Mirrors the logic from train_sam_lsa.py set_trainables_and_build_opt().
    """
    # Read the trained checkpoint first: it records which SAM implementation
    # (stock vs HQ-SAM) the weights belong to, and the base model must be
    # built from the matching registry before any weights are loaded.
    blob = None
    if args.checkpoint is not None:
        blob = torch.load(args.checkpoint, map_location="cpu")

    saved_args = blob.get("args", {}) if blob else {}
    variant    = saved_args.get("variant", args.variant)
    # Prefer the explicitly saved impl; fall back to inferring from the
    # variant, then to the HQ-specific keys in the state dict (older blobs).
    sam_impl = blob.get("sam_impl") if blob else None
    if sam_impl is None:
        sam_impl = "hq" if (
            variant in HQ_VARIANTS
            or (blob is not None
                and any("hf_token" in k for k in blob.get("sam_state", {})))
        ) else args.sam_impl
    if sam_impl == "auto":
        sam_impl = "sam"

    # Resolve base checkpoint path
    ckpt_path = args.ckpt_dir
    if os.path.isdir(ckpt_path):
        names = {
            "sam": {"vit_b": "sam_vit_b_01ec64.pth",
                    "vit_l": "sam_vit_l_0b3195.pth",
                    "vit_h": "sam_vit_h_4b8939.pth"},
            "hq":  {"vit_b": "sam_hq_vit_b.pth",
                    "vit_l": "sam_hq_vit_l.pth",
                    "vit_h": "sam_hq_vit_h.pth"},
        }[sam_impl]
        ckpt_path = os.path.join(ckpt_path, names[args.model])

    print(f"[model] sam_impl={sam_impl}  variant={variant}  base={ckpt_path}")
    sam = build_sam_model(args.model, ckpt_path, impl=sam_impl)

    # Encoder resolution.  This has to happen before load_state_dict(): a
    # checkpoint trained at --enc_size 256 carries a 16x16 pos_embed that will
    # not load into a model still built for 64x64.  The geometry is read out of
    # the weights themselves rather than the saved args, so blobs written before
    # --enc_size existed still resolve correctly.
    ckpt_enc = (infer_enc_size_from_state(blob["sam_state"])
                if blob is not None else NATIVE_IMG_SIZE)
    enc_size = args.enc_size or ckpt_enc
    if blob is not None and args.enc_size and args.enc_size != ckpt_enc:
        raise SystemExit(
            f"--enc_size {args.enc_size} contradicts the checkpoint, whose "
            f"pos_embed was trained at {ckpt_enc}. Evaluating a model at a "
            f"resolution it was not trained for needs an explicit re-patch, "
            f"not a silent reshape."
        )
    if enc_size != NATIVE_IMG_SIZE:
        geom = set_encoder_resolution(sam, enc_size)
        print(f"[model] encoder resolution {geom['enc_size']}x{geom['enc_size']} "
              f"-> {geom['token_grid']}x{geom['token_grid']} tokens, "
              f"decoder masks {geom['mask_out']}x{geom['mask_out']}")
    sam.hq_token_only = getattr(args, "hq_token_only", False) or bool(
        saved_args.get("hq_token_only", False)
    )

    # If a trained checkpoint is provided, apply LSA patches first then load weights
    if blob is not None:
        lsa_kwargs = blob.get("lsa_kwargs", {})
        if not lsa_kwargs:
            # Older trainers did not record the arch — read it off the weights.
            inferred = infer_lsa_kwargs_from_state(blob["sam_state"], args.model)
            if inferred:
                lsa_kwargs = inferred
                print(f"[model] blob has no lsa_kwargs; inferred {inferred} "
                      f"from the state dict")

        # Patch iff the WEIGHTS contain LSA, not merely iff the blob records
        # lsa_kwargs. build_lsa_kwargs() is variant-independent, so a
        # decoder_only checkpoint carries a full lsa_kwargs dict describing an
        # LSA it never trained; patching on that alone bolts an untrained LSA
        # onto the encoder and the strict key check then aborts the eval. The
        # state dict is the authority on what the checkpoint actually is.
        has_lsa_weights = any(".lsa." in k for k in blob.get("sam_state", {}))
        if lsa_kwargs and not has_lsa_weights:
            print(f"[model] blob records lsa_kwargs but the weights contain no "
                  f"LSA keys (variant={saved_args.get('variant', '?')}) — "
                  f"loading as a plain fine-tune, encoder unpatched.")
            lsa_kwargs = {}

        if lsa_kwargs:
            kw          = lsa_kwargs.copy()
            lsa_version = kw.pop("version", "v1")
            # blocks_to_patch / gate_mode / ablate ride along in kw and bind to
            # the patch function's named parameters, so a component- or
            # block-count-ablated checkpoint rebuilds exactly the encoder it was
            # trained with. Blobs written before those knobs existed simply lack
            # the keys and get the old defaults.
            print(f"[model] patching encoder with LSA version={lsa_version}  kwargs={kw}")
            patch_sam_image_encoder_with_lsa(
                sam.image_encoder,
                lsa_version=lsa_version,
                **kw,
            )

        missing, unexpected = sam.load_state_dict(blob["sam_state"], strict=False)
        if missing:
            print(f"[model] missing keys  ({len(missing)}): {missing[:5]}{'…' if len(missing)>5 else ''}")
        if unexpected:
            print(f"[model] unexpected keys ({len(unexpected)}): {unexpected[:5]}{'…' if len(unexpected)>5 else ''}")
        # A dropped LSA weight means the evaluated encoder is not the trained
        # one, and every metric below would be quietly wrong — the exact failure
        # the inference above exists to prevent. Refuse rather than emit a
        # number nothing downstream can tell is bogus.
        # ".gate" as well as ".lsa.": a gate_mode mismatch shows up only as a
        # stray outer-gate scalar (blocks.N.gate), which the .lsa. filter alone
        # would wave through — and evaluating a "learned" checkpoint as "fixed"
        # silently multiplies the LSA residual by 1 instead of sigmoid(gate).
        stray_lsa = [k for k in list(missing) + list(unexpected)
                     if ".lsa." in k or k.endswith(".gate")]
        if stray_lsa:
            raise SystemExit(
                f"{len(stray_lsa)} LSA keys did not load (e.g. {stray_lsa[:3]}). "
                f"The evaluated model would not be the trained one."
            )
        print(f"[model] loaded checkpoint from {args.checkpoint}  (epoch={blob.get('epoch','?')})")
    else:
        print("[model] no fine-tuned checkpoint — running zero-shot SAM")

    sam.eval()
    sam.to(device)

    total_p = sum(p.numel() for p in sam.parameters())
    print(f"[model] parameters: {total_p:,}")
    return sam


# ---------------------------------------------------------------------------
# Core evaluation loop  (FIXED mAP)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(
    sam,
    loader: DataLoader,
    device: torch.device,
    world_size:   int  = 1,
    use_amp:      bool = True,
    max_batches:  Optional[int] = None,
    desc:         str  = "eval",
) -> Dict[str, float]:
    """
    Evaluate SAM on a paired clean-vs-variant loader.

    Metrics returned
    ----------------
    mIoU_clean / mIoU_variant / mIoU_avg
        Mean IoU over all prompted instances.

    mAP_clean / mAP_variant / mAP_avg   (FIXED)
        COCO-style mAP for prompted segmentation.
        AP@t = fraction of instances with IoU ≥ t,  no confidence ranking.

    mAP50 / mAP75 variants accordingly.

    iou_head_corr_clean / _variant
        Pearson correlation between SAM's IoU-head score and actual mask
        IoU.  Useful for diagnosing whether the IoU head is calibrated.
        Values near 0 confirm the original mAP was meaningless.
    """
    sam.eval()
    img_size = sam.image_encoder.img_size

    # Accumulators — store all per-instance values across batches
    clean_ious: List[float] = []
    var_ious:   List[float] = []

    # SAM IoU-head scores — kept for diagnostics only
    clean_confs: List[float] = []
    var_confs:   List[float] = []

    n_batches = 0
    for bi, batch in enumerate(loader, 1):
        img1 = batch["img1"].to(device).float()
        img2 = batch["img2"].to(device).float()
        masks1_256 = [resize_masks_to_256(m.to(device)) for m in batch["masks1"]]
        masks2_256 = [resize_masks_to_256(m.to(device)) for m in batch["masks2"]]
        B = img1.shape[0]

        for b in range(B):
            inst = masks1_256[b]          # use clean masks as GT prompts
            N = inst.shape[0]
            if N == 0:
                continue

            with torch.cuda.amp.autocast(enabled=use_amp):
                emb1 = encode_image(sam, img1[b], img_size)
                emb2 = encode_image(sam, img2[b], img_size)

            for n in range(N):
                m = inst[n, 0]
                pt, lab, box = sample_prompt_from_mask(m.cpu())

                with torch.cuda.amp.autocast(enabled=use_amp):
                    pred_clean,   conf_c = decode_single(sam, emb1, pt, lab, box)
                    pred_variant, conf_v = decode_single(sam, emb2, pt, lab, box)

                # Actual mask IoU — the ONLY thing that matters for prompted mAP
                iou_c = compute_iou(torch.sigmoid(pred_clean[0, 0]),   m)
                iou_v = compute_iou(torch.sigmoid(pred_variant[0, 0]), m)

                clean_ious.append(iou_c)
                var_ious.append(iou_v)
                clean_confs.append(conf_c)
                var_confs.append(conf_v)

        n_batches += 1
        if max_batches is not None and n_batches >= max_batches:
            break

        if bi % 20 == 0:
            c_arr = np.array(clean_ious)
            print(
                f"  [{desc}] batch {bi:04d}  "
                f"mIoU_clean={c_arr.mean():.4f}  "
                f"n={len(clean_ious)}"
            )

    # ---- aggregate across DDP ranks ----------------------------------------
    def _gather_floats(lst: List[float]) -> np.ndarray:
        """Gather a list of floats across all ranks into one array on rank-0."""
        t = torch.tensor(lst, dtype=torch.float64, device=device)
        if dist.is_initialized():
            # Tell everyone how many elements each rank has
            size_t = torch.tensor([len(lst)], dtype=torch.int64, device=device)
            all_sizes = [torch.zeros(1, dtype=torch.int64, device=device)
                         for _ in range(world_size)]
            dist.all_gather(all_sizes, size_t)
            max_sz = max(s.item() for s in all_sizes)
            # Pad to equal length and gather
            padded = torch.zeros(max_sz, dtype=torch.float64, device=device)
            padded[:len(lst)] = t
            all_tensors = [torch.zeros(max_sz, dtype=torch.float64, device=device)
                           for _ in range(world_size)]
            dist.all_gather(all_tensors, padded)
            combined = []
            for s, tt in zip(all_sizes, all_tensors):
                combined.append(tt[:s.item()].cpu().numpy())
            return np.concatenate(combined)
        return t.cpu().numpy()

    c_ious = _gather_floats(clean_ious)
    v_ious = _gather_floats(var_ious)
    c_conf = _gather_floats(clean_confs)
    v_conf = _gather_floats(var_confs)

    # ---- FIXED mAP  (no confidence ranking) --------------------------------
    clean_map = compute_prompted_map_metrics(c_ious)
    var_map   = compute_prompted_map_metrics(v_ious)

    # ---- IoU head correlation  (diagnostic) --------------------------------
    def _pearson(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) < 2:
            return float("nan")
        corr = np.corrcoef(a, b)
        return float(corr[0, 1]) if not np.isnan(corr[0, 1]) else 0.0

    corr_clean = _pearson(c_conf, c_ious)
    corr_var   = _pearson(v_conf, v_ious)

    n = max(1, len(c_ious))

    return {
        # ---- mIoU -----------------------------------------------------------
        "mIoU_clean":   float(c_ious.mean()),
        "mIoU_variant": float(v_ious.mean()),
        "mIoU_avg":     float((c_ious.mean() + v_ious.mean()) / 2.0),

        # ---- FIXED mAP ------------------------------------------------------
        "mAP_clean":    clean_map["mAP"],
        "mAP_50_clean": clean_map["mAP_50"],
        "mAP_75_clean": clean_map["mAP_75"],
        "mAP_variant":  var_map["mAP"],
        "mAP_50_var":   var_map["mAP_50"],
        "mAP_75_var":   var_map["mAP_75"],
        "mAP_avg":      (clean_map["mAP"]    + var_map["mAP"])    / 2.0,
        "mAP_50_avg":   (clean_map["mAP_50"] + var_map["mAP_50"]) / 2.0,
        "mAP_75_avg":   (clean_map["mAP_75"] + var_map["mAP_75"]) / 2.0,

        # ---- IoU-head calibration (diagnostic only) -------------------------
        "iou_head_corr_clean":   corr_clean,
        "iou_head_corr_variant": corr_var,

        "n_instances": n,
    }


# ---------------------------------------------------------------------------
# Two-line drop-in fix for validate_val_split in train_sam_lsa.py
# ---------------------------------------------------------------------------
# Replace the entire compute_map_metrics() call inside validate_val_split with:
#
#   clean_map = compute_prompted_map_metrics(np.array(clean_ious))
#   var_map   = compute_prompted_map_metrics(np.array(var_ious))
#
# And delete the clean_confs / var_confs lists — they are no longer needed.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Evaluate SAM(+LSA) checkpoint with corrected mAP.",
    )

    ap.add_argument("--checkpoint",   type=str, default=None,
                    help="Path to .pth checkpoint saved by train_sam_lsa.py. "
                         "Omit for zero-shot evaluation.")
    ap.add_argument("--out_root",     type=str, required=True,
                    help="Dataset root containing train/ and val/ subdirs.")
    ap.add_argument("--split",        type=str, default="val",
                    choices=["train", "val",
                             "test/sev1", "test/sev2", "test/sev3"],
                    help="Split directory under --out_root. The test/sevN "
                         "splits are the val images re-lit at a fixed "
                         "severity, so mIoU_clean is a control that should "
                         "stay flat across the three.")
    ap.add_argument("--model",        type=str, default="vit_b",
                    choices=["vit_b", "vit_l", "vit_h"])
    ap.add_argument("--ckpt_dir",     type=str,
                    default="./segment-anything/pretrained_checkpoint/",
                    help="Directory containing SAM pretrained weights.")
    ap.add_argument("--variant",      type=str, default="lsa_plus_decoder",
                    help="Used only when --checkpoint is None.")
    ap.add_argument("--sam_impl",     type=str, default="auto",
                    choices=["auto", "sam", "hq"],
                    help="SAM implementation to build when it cannot be read "
                         "from the checkpoint. Use 'hq' with no --checkpoint "
                         "to evaluate HQ-SAM's released weights zero-shot.")
    ap.add_argument("--hq_token_only", action="store_true",
                    help="HQ-SAM only: use the HQ token's mask alone instead of "
                         "masks_sam + masks_hq.")
    ap.add_argument("--size",         type=int, default=512)
    ap.add_argument("--enc_size",     type=int, default=0,
                    help="Image-encoder input resolution (multiple of 16). "
                         "0 = take it from the checkpoint, or the native "
                         "1024 when running zero-shot. Unlike --size, which "
                         "only sets the loader resolution before images are "
                         "resampled to the encoder's own size, this rebuilds "
                         "the ViT so the encoder itself runs at this size.")
    ap.add_argument("--batch_size",   type=int, default=32)
    ap.add_argument("--workers",      type=int, default=32)
    ap.add_argument("--max_batches",  type=int, default=None,
                    help="Cap evaluation at N batches (for quick testing).")
    ap.add_argument("--max_scenes",   type=int, default=None)
    ap.add_argument("--no_amp",       action="store_true")
    ap.add_argument("--results_json", type=str, default=True,
                    help="Save results dict to this JSON file.")
    ap.add_argument("--seed",         type=int, default=42)

    args = ap.parse_args()

    rank, local_rank, world_size, device = setup_ddp()
    is_main = (rank == 0)

    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    use_amp = not args.no_amp and torch.cuda.is_available()

    # ---- model --------------------------------------------------------------
    sam = load_model(args, device)

    if world_size > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        sam = DDP(sam, device_ids=[local_rank], find_unused_parameters=True)
        sam_module = sam.module
    else:
        sam_module = sam

    # ---- data ---------------------------------------------------------------
    data_root = Path(args.out_root) / args.split
    ann_file  = next((data_root / "annotations").glob("*.json")).as_posix()

    base_loader = build_pair_loader(
        root=data_root.as_posix(), ann_file=ann_file,
        max_scenes=args.max_scenes,
        pick_policy="clean_vs_random",
        size=args.size,
        batch_scenes=args.batch_size,
        workers=args.workers,
        shuffle=False,
    )

    if world_size > 1:
        sampler = DistributedSampler(
            base_loader.dataset,
            num_replicas=world_size, rank=rank, shuffle=False,
        )
        loader = DataLoader(
            base_loader.dataset,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=args.workers,
            collate_fn=base_loader.collate_fn,
            pin_memory=True,
        )
    else:
        loader = base_loader

    if is_main:
        print(
            f"[eval] split={args.split}  "
            f"n_scenes={len(base_loader.dataset)}  "
            f"GPUs={world_size}  AMP={use_amp}"
        )

    # ---- run evaluation -----------------------------------------------------
    results = evaluate(
        sam_module, loader, device,
        world_size=world_size,
        use_amp=use_amp,
        max_batches=args.max_batches,
        desc=args.split,
    )

    if is_main:
        _print_results(results)

        if args.results_json is not None:
            out = Path(args.results_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w") as f:
                json.dump(results, f, indent=2)
            print(f"\n[saved] {out}")

    if dist.is_initialized():
        dist.destroy_process_group()


def _print_results(r: Dict) -> None:
    sep = "─" * 58
    print(f"\n{sep}")
    print("  EVALUATION RESULTS  (fixed prompted-segmentation mAP)")
    print(sep)
    print(f"  Instances evaluated  : {int(r['n_instances']):,}")
    print(sep)
    print(f"  {'Metric':<28}  {'Clean':>8}  {'Variant':>8}  {'Avg':>8}")
    print(sep)
    rows = [
        ("mIoU",    "mIoU_clean",   "mIoU_variant", "mIoU_avg"),
        ("mAP",     "mAP_clean",    "mAP_variant",  "mAP_avg"),
        ("mAP@50",  "mAP_50_clean", "mAP_50_var",   "mAP_50_avg"),
        ("mAP@75",  "mAP_75_clean", "mAP_75_var",   "mAP_75_avg"),
    ]
    for label, ck, vk, ak in rows:
        print(
            f"  {label:<28}  {r[ck]:>8.4f}  {r[vk]:>8.4f}  {r[ak]:>8.4f}"
        )
    print(sep)
    print(
        f"  IoU-head correlation (diagnostic)\n"
        f"    clean   : {r['iou_head_corr_clean']:+.4f}  "
        f"(near 0 → head was poor ranking signal)\n"
        f"    variant : {r['iou_head_corr_variant']:+.4f}"
    )
    print(sep)
    print(
        "  NOTE: mAP@t = fraction(IoU ≥ t), no confidence ranking.\n"
        "  This is the correct metric for 1-to-1 prompted segmentation.\n"
        "  mAP will now improve as masks improve, same direction as mIoU."
    )
    print(sep)


if __name__ == "__main__":
    main()
