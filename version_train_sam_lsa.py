"""
Train SAM(+LSA) under multiple ablation variants with Weights & Biases logging.
Supports single-GPU and multi-GPU (DDP via torchrun).

Memory optimisations (important for lsa_plus_decoder)
------------------------------------------------------
  1. Mixed precision (AMP)          — autocast + GradScaler halves activation memory
  2. Gradient checkpointing         -- encoder blocks recompute activations on backward
                                       instead of storing them; trades FLOPS for VRAM
  3. Per-instance loss accumulation -- only ONE instance's computation graph is alive
                                       at any time; old approach kept ALL instances in
                                       memory simultaneously until backward()

LSA Versions  (CBAM + Laplacian family)
----------------------------------------
  v1  Sequential gates  ch → sp → contrast   low-rank bottleneck residual
  v2  Parallel gates + learnable gate_mix     low-rank bottleneck residual
  v3  Parallel gates (equal) + depthwise-sep  residual; most param-efficient

Variants
--------
  zero_shot        : build official SAM and evaluate only (no training)
  decoder_only     : fine-tune SAM mask decoder only
  lsa_only         : fine-tune LSA + gates only (decoder frozen)
  lsa_plus_decoder : fine-tune decoder + LSA + gates (recommended full method)

Multi-GPU launch
----------------
  # Single GPU
  python train_sam_lsa.py --out_root ... --variant lsa_plus_decoder

  # 4 GPUs
  torchrun --nproc_per_node=4 train_sam_lsa.py --out_root ... --variant lsa_plus_decoder

Example
-------
  torchrun --nproc_per_node=4 train_sam_lsa.py \\
      --out_root /path/to/coco_lighting_variants \\
      --epochs 50 --batch_size 2 --size 512 \\
      --variant lsa_plus_decoder --workers 4 \\
      --lsa_version v2 --lsa_bottleneck 8 --lsa_se_mid 16 \\
      --dice_w 0.5 --cons_w 0.1 --sup_w 0.5 --grad_clip 1.0 \\
      --model vit_b \\
      --ckpt ./pretrained_checkpoint/ \\
      --outdir ./trained_model/lsa_plus_decoder
"""

from __future__ import annotations

import os
import sys
import time
import random
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.checkpoint import checkpoint as grad_ckpt
import wandb

# ---------------------------------------------------------------------------
# Local project imports
# ---------------------------------------------------------------------------
CUR = Path(__file__).resolve().parent
sys.path.append(str(CUR))

from segment_anything import sam_model_registry
from sam_lsa_patch import (patch_sam_image_encoder_with_lsa,
                           resolve_blocks_spec)
from sam_resolution import (
    NATIVE_IMG_SIZE, infer_enc_size_from_state, set_encoder_resolution,
)
from sam_impl import (
    HQ_CKPT_URLS, HQ_PARAM_KEYS, HQ_VARIANTS,
    build_sam_model, is_hq_sam, resolve_sam_impl,
)
from lsa_cbam import create_lsa
from dataset.build_loader_split import (
    build_pair_loader,
    build_single_loader,
    build_clean_loader,
)

# ---------------------------------------------------------------------------
# DDP helpers
# ---------------------------------------------------------------------------

def setup_ddp() -> Tuple[int, int, int, torch.device]:
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        rank       = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank       = 0
        local_rank = 0
        world_size = 1
        device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return rank, local_rank, world_size, device


def cleanup_ddp() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def all_reduce_dict(metrics: Dict[str, float], world_size: int) -> Dict[str, float]:
    if world_size == 1 or not dist.is_initialized():
        return metrics
    keys   = sorted(metrics.keys())
    tensor = torch.tensor([metrics[k] for k in keys],
                          dtype=torch.float64, device="cuda")
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= world_size
    return {k: tensor[i].item() for i, k in enumerate(keys)}


def make_ddp_loader(
    loader: DataLoader,
    rank: int,
    world_size: int,
    shuffle: bool = True,
    seed: int = 42,
) -> Tuple[DataLoader, Optional[DistributedSampler]]:
    if world_size == 1:
        return loader, None
    sampler = DistributedSampler(
        loader.dataset, num_replicas=world_size, rank=rank,
        shuffle=shuffle, drop_last=True, seed=seed,
    )
    new_loader = DataLoader(
        loader.dataset,
        batch_size=loader.batch_size,
        sampler=sampler,
        num_workers=loader.num_workers,
        collate_fn=loader.collate_fn,
        pin_memory=True,
        drop_last=True,
    )
    return new_loader, sampler


# ---------------------------------------------------------------------------
# SAM checkpoint helpers
# ---------------------------------------------------------------------------
CKPT_URLS = {
    "vit_b": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
    "vit_l": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
    "vit_h": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
}


def ensure_checkpoint(model_key: str, ckpt_path: str, impl: str = "sam") -> str:
    import shutil, urllib.request
    url = (HQ_CKPT_URLS if impl == "hq" else CKPT_URLS).get(model_key)
    if url is None:
        raise ValueError(f"No {impl} URL for model_key={model_key!r}.")
    if ckpt_path.endswith(("/", "\\")) or os.path.isdir(ckpt_path):
        ckpt_path = os.path.join(ckpt_path, url.split("/")[-1])
    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
    if os.path.exists(ckpt_path) and os.path.getsize(ckpt_path) > 0:
        print(f"[ckpt] found existing checkpoint at {ckpt_path}")
        return ckpt_path
    tmp = ckpt_path + ".tmp"
    print(f"[ckpt] downloading {model_key} …")
    try:
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp, ckpt_path)
    finally:
        if os.path.exists(tmp):
            try: os.remove(tmp)
            except OSError: pass
    print(f"[ckpt] saved → {ckpt_path}")
    return ckpt_path


# ---------------------------------------------------------------------------
# Gradient checkpointing for SAM's ViT blocks
# ---------------------------------------------------------------------------

def enable_encoder_grad_checkpointing(sam_image_encoder) -> None:
    """
    Monkey-patch each ViT block to use torch.utils.checkpoint so that
    activations are recomputed during backward instead of stored.
    Typically saves ~40-60% encoder activation memory at ~30% extra compute.
    """
    for blk in sam_image_encoder.blocks:
        original_forward = blk.forward

        def make_ckpt_forward(fwd):
            def ckpt_forward(x):
                return grad_ckpt(fwd, x, use_reentrant=False)
            return ckpt_forward

        blk.forward = make_ckpt_forward(original_forward)

    print("[mem] gradient checkpointing enabled on image encoder blocks")


# ---------------------------------------------------------------------------
# Losses & metrics
# ---------------------------------------------------------------------------

class DiceLoss(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        num = 2.0 * (probs * targets).sum(dim=(2, 3)) + self.eps
        den = (probs ** 2 + targets ** 2).sum(dim=(2, 3)) + self.eps
        return (1.0 - num / den).mean()


def bce_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    dice_w: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    bce  = F.binary_cross_entropy_with_logits(logits, targets)
    dice = DiceLoss()(logits, targets)
    loss = (1.0 - dice_w) * bce + dice_w * dice
    return loss, {"bce": bce.item(), "dice": dice.item()}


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
# mAP metrics  (COCO-style 101-point interpolated AP)
# ---------------------------------------------------------------------------

COCO_IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10)   # [.50, .55, …, .95]


def compute_ap_at_threshold(
    confidences: np.ndarray,
    ious: np.ndarray,
    iou_thresh: float,
) -> float:
    """
    Compute Average Precision at a single IoU threshold.

    Each entry is one prompted instance; a prediction counts as a true
    positive if its mask IoU with the matched ground truth >= iou_thresh.
    Confidence is the SAM IoU-prediction head score.

    Sorts by descending confidence, accumulates TP/FP, and returns the
    101-point interpolated AP (COCO style).
    """
    if len(confidences) == 0:
        return 0.0

    order = np.argsort(-confidences)
    tp    = (ious[order] >= iou_thresh).astype(np.float64)
    fp    = 1.0 - tp

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    n_gt   = len(confidences)          # 1-to-1 prompted: every GT has a pred

    recall    = tp_cum / n_gt
    precision = tp_cum / (tp_cum + fp_cum)

    # 101-point interpolation
    ap = 0.0
    for r_level in np.linspace(0.0, 1.0, 101):
        prec_at = precision[recall >= r_level]
        ap += prec_at.max() if prec_at.size > 0 else 0.0
    return ap / 101.0


def compute_map_metrics(
    confidences: np.ndarray,
    ious: np.ndarray,
) -> Dict[str, float]:
    """
    Return mAP (COCO 0.50:0.95), mAP@50, mAP@75, plus per-threshold APs
    keyed AP_50, AP_55, ..., AP_95 so the full breakdown can be logged
    to W&B.
    """
    aps_per_t = {f"AP_{int(t * 100):02d}":
                 compute_ap_at_threshold(confidences, ious, t)
                 for t in COCO_IOU_THRESHOLDS}
    mean_ap = float(np.mean(list(aps_per_t.values()))) if aps_per_t else 0.0
    return {
        "mAP":    mean_ap,
        "mAP_50": aps_per_t.get("AP_50", 0.0),
        "mAP_75": aps_per_t.get("AP_75", 0.0),
        **aps_per_t,
    }


# ---------------------------------------------------------------------------
# Instance helpers
# ---------------------------------------------------------------------------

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


def sam_preprocess_torch(images: torch.Tensor, img_size: int = 1024) -> torch.Tensor:
    assert images.ndim == 4 and images.shape[1] == 3
    if images.max() > 1.5:
        images = images / 255.0
    _, _, H, W = images.shape
    scale   = img_size / float(max(H, W))
    new_h, new_w = int(round(H * scale)), int(round(W * scale))
    resized = F.interpolate(images, size=(new_h, new_w), mode="bilinear", align_corners=False)
    padded  = F.pad(resized, (0, img_size - new_w, 0, img_size - new_h))
    mean = torch.tensor([123.675, 116.28,  103.53 ], device=images.device).view(1,3,1,1) / 255.0
    std  = torch.tensor([ 58.395,  57.12,   57.375], device=images.device).view(1,3,1,1) / 255.0
    return (padded - mean) / std


# ---------------------------------------------------------------------------
# Encode / decode
# ---------------------------------------------------------------------------

def encode_image(sam, image_3hw: torch.Tensor, img_size: int = 1024):
    """
    Run image encoder once.

    Stock SAM returns the embedding [1, C, H, W].  HQ-SAM's encoder returns
    (embedding, interm_embeddings) — the outputs of every global-attention
    block, which its decoder fuses for high-frequency detail.  Whatever comes
    out is passed through unchanged and unpacked again in decode_single(), so
    callers do not need to know which implementation they hold.
    """
    img1024 = sam_preprocess_torch(image_3hw.unsqueeze(0), img_size=img_size)
    return sam.image_encoder(img1024)


def decode_single(
    sam,
    image_emb: torch.Tensor,
    pt256:     torch.Tensor,
    lab:       torch.Tensor,
    box256:    torch.Tensor,
    use_neg:   bool = True,
    return_conf: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, float]]:
    """
    Decode a single instance mask.

    When return_conf=True, also returns the SAM IoU-prediction head
    confidence score (float) for the selected mask.  This is used as
    the detection confidence for mAP computation.

    image_emb may be the plain embedding (stock SAM) or the
    (embedding, interm_embeddings) pair produced by HQ-SAM's encoder; the
    HQ decoder needs the intermediate features as an extra argument.
    """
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
        pts  = torch.cat([pts,  neg],                                               dim=1)
        labs = torch.cat([labs, torch.zeros(1,1,dtype=torch.int64,device=device)],  dim=1)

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
    if interm is not None:
        # HQ-SAM. hq_token_only=False returns masks_sam + masks_hq (the
        # upstream recommendation for general/COCO-style instances);
        # True returns the HQ token's mask alone, better on fine structures.
        # With multimask_output=True the HQ decoder already picks the best of
        # the three SAM tokens internally and returns a single mask, so the
        # argmax below is a no-op rather than a second selection.
        dec_kwargs["interm_embeddings"] = interm
        dec_kwargs["hq_token_only"]     = getattr(sam, "hq_token_only", False)

    low_res_masks, iou_preds = sam.mask_decoder(**dec_kwargs)
    best = iou_preds.argmax(dim=1).item()
    mask = low_res_masks[:, best : best + 1]   # [1, 1, img_size/4, img_size/4]

    # The decoder emits masks at a quarter of the encoder's input resolution:
    # 256 at the native 1024, but 32 at --enc_size 128.  Loss, IoU, mAP and
    # prompt sampling all live in a fixed 256 mask space, so resample here and
    # the encoder-resolution ablation changes nothing else downstream.
    if mask.shape[-1] != 256:
        mask = F.interpolate(
            mask.float(), size=(256, 256), mode="bilinear", align_corners=False
        )

    if return_conf:
        conf = iou_preds[0, best].item()
        return mask, conf
    return mask


# ---------------------------------------------------------------------------
# Batch preparation
# ---------------------------------------------------------------------------

def prepare_batch(batch, device):
    img1 = batch["img1"].to(device).float()
    img2 = batch["img2"].to(device).float()
    masks1_256 = [resize_masks_to_256(m.to(device)) for m in batch["masks1"]]
    masks2_256 = [resize_masks_to_256(m.to(device)) for m in batch["masks2"]]
    return img1, img2, masks1_256, masks2_256


# ---------------------------------------------------------------------------
# LSA kwargs builder
# ---------------------------------------------------------------------------

def build_lsa_kwargs(args) -> Dict[str, Any]:
    """
    Collect LSA constructor kwargs from CLI args.
    'version' is consumed by create_lsa / the patch function.
    The remaining keys are forwarded as constructor kwargs to the LSA module.
    This dict is kept intact throughout main() for W&B logging and
    checkpoint saving — callers that need to strip 'version' must use a copy.
    """
    return {
        "version":    args.lsa_version,
        "bottleneck": args.lsa_bottleneck,
        "se_mid":     args.lsa_se_mid,
        "dropout":    args.lsa_dropout,
        # Component ablation. Both keys are consumed by the patch function
        # (ablate reaches create_lsa, gate_mode the wrapper) and both are
        # written into the checkpoint, because a blob that does not record
        # them cannot be rebuilt: an ablated module has a different parameter
        # set, not just different weights.
        "ablate":     args.lsa_ablate,
        "gate_mode":  args.gate_mode,
        # Resolved to an explicit index list in main(), once the encoder depth
        # is known. None means "the patch function's default", the last third.
        "blocks_to_patch": None,
    }


# ---------------------------------------------------------------------------
# Model build & optimiser
# ---------------------------------------------------------------------------

def set_trainables_and_build_opt(
    sam,
    variant: str,
    lsa_kwargs: Dict[str, Any],
) -> Optional[torch.optim.Optimizer]:
    """
    Freeze all SAM parameters, then selectively unfreeze based on variant.
    Patches the image encoder with the chosen CBAM LSA version if required.

    KEY FIX
    -------
    patch_sam_image_encoder_with_lsa() does not know about 'version' —
    that key is an LSA-family concept consumed by create_lsa() inside the
    patch function.  We therefore:
      1. Work on a COPY of lsa_kwargs (so the original is never mutated).
      2. Pop 'version' from the copy and pass it as a named arg.
      3. Forward the remaining constructor kwargs (**patch_kwargs).
    This keeps lsa_kwargs intact for W&B config and checkpoint saving.
    """
    for p in sam.parameters():
        p.requires_grad = False

    has_lsa = variant in ("lsa_only", "lsa_plus_decoder")

    if has_lsa:
        patch_kwargs = lsa_kwargs.copy()              # do NOT mutate the original
        lsa_version  = patch_kwargs.pop("version", "v1")
        # An empty list is a real, reachable request (--lsa_blocks last:0, the
        # N=0 cell of the block-count ablation) and it would produce an LSA
        # variant with nothing to train. AdamW would then die on an empty
        # parameter list several minutes into the job; say so now instead.
        if patch_kwargs.get("blocks_to_patch") == []:
            raise ValueError(
                f"variant={variant!r} with --lsa_blocks resolving to zero "
                "blocks has no trainable parameters. The N=0 cell of the "
                "block-count ablation IS the zero-shot model — evaluate it "
                "with --variant zero_shot instead of training it."
            )
        patch_sam_image_encoder_with_lsa(
            sam.image_encoder,
            lsa_version=lsa_version,
            **patch_kwargs,                           # bottleneck, se_mid, dropout
        )

    lsa_params: List[torch.Tensor]      = []
    gate_mix_params: List[torch.Tensor] = []   # V2 only: 3-scalar gate weighting
    gate_params: List[torch.Tensor]     = []
    dec_params: List[torch.Tensor]      = []

    if has_lsa:
        for blk in sam.image_encoder.blocks:
            if hasattr(blk, "lsa"):
                for name, p in blk.lsa.named_parameters():
                    p.requires_grad = True
                    if name == "gate_mix":
                        # V2: gate_mix needs a higher LR so the
                        # ch/sp/contrast blend adapts quickly
                        gate_mix_params.append(p)
                    else:
                        lsa_params.append(p)
            if hasattr(blk, "gate"):
                blk.gate.requires_grad = True
                with torch.no_grad():
                    blk.gate.copy_(torch.tensor(-1.0))
                gate_params.append(blk.gate)

    # HQ-SAM: unfreeze only the modules HQ adds to the mask decoder
    # (hf_token, hf_mlp, compress_vit_feat, embedding_encoder,
    # embedding_maskfeature) — the same set upstream trains.  The encoder and
    # the original decoder stay frozen, which is the parameter-efficient
    # counterpart to lsa_only.  hq_plus_decoder additionally tunes the rest of
    # the decoder, mirroring lsa_plus_decoder.
    hq_params: List[torch.Tensor] = []
    if variant in HQ_VARIANTS:
        if not is_hq_sam(sam):
            raise RuntimeError(
                f"variant={variant!r} needs an HQ-SAM model; got a stock SAM "
                "mask decoder. Build with --sam_impl hq."
            )
        for name, p in sam.mask_decoder.named_parameters():
            if any(k in name for k in HQ_PARAM_KEYS):
                p.requires_grad = True
                hq_params.append(p)
        if not hq_params:
            raise RuntimeError("No HQ-SAM parameters matched HQ_PARAM_KEYS.")

    if variant in ("decoder_only", "lsa_plus_decoder", "hq_plus_decoder"):
        hq_ids = {id(p) for p in hq_params}
        for p in sam.mask_decoder.parameters():
            p.requires_grad = True
        # keep the HQ modules in their own group so they get the higher LR
        dec_params = [p for p in sam.mask_decoder.parameters()
                      if id(p) not in hq_ids]

    if variant == "zero_shot":
        return None

    groups = []
    if lsa_params:
        groups.append({
            "params":       lsa_params,
            "lr":           1e-4,
            "weight_decay": 1e-2,
            "name":         "lsa_weights",
        })
    if gate_mix_params:
        groups.append({
            "params":       gate_mix_params,
            "lr":           5e-3,
            "weight_decay": 0.0,
            "name":         "lsa_gate_mix",
        })
    if gate_params:
        groups.append({
            "params":       gate_params,
            "lr":           2e-3,
            "weight_decay": 0.0,
            "name":         "lsa_gates",
        })
    if hq_params:
        # Trained from a released HQ checkpoint, so 1e-4 (upstream's LR for
        # the HQ modules) rather than the decoder's gentler fine-tune rate.
        groups.append({
            "params":       hq_params,
            "lr":           1e-4,
            "weight_decay": 1e-2,
            "name":         "hq_modules",
        })
    if dec_params:
        groups.append({
            "params":       dec_params,
            "lr":           5e-5,
            "weight_decay": 5e-2,
            "name":         "decoder",
        })

    return torch.optim.AdamW(groups)


# ---------------------------------------------------------------------------
# Training step  — memory-efficient per-instance loss accumulation
# ---------------------------------------------------------------------------

def run_train_step(
    sam,
    optimizer: torch.optim.Optimizer,
    batch: Dict[str, Any],
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler,
    dice_w:    float = 0.5,
    cons_w:    float = 0.1,
    sup_w:     float = 0.5,
    grad_clip: float = 1.0,
    use_amp:   bool  = True,
) -> Tuple[float, float, float, int]:
    """
    Memory-efficient training step.

    Accumulates the scalar loss across instances so that at most ONE
    instance's computation graph is alive at any time.

    sup_w blends clean vs variant supervised losses:
        sup_i = sup_w * s1 + (1 - sup_w) * s2
    At sup_w=0.5 this is an equal blend (original behaviour).
    """
    sam.train()
    img1, img2, masks1_256, masks2_256 = prepare_batch(batch, device)
    B        = img1.shape[0]
    img_size = sam.image_encoder.img_size

    optimizer.zero_grad(set_to_none=True)

    accum_loss = torch.zeros(1, device=device)
    accum_sup  = 0.0
    accum_cons = 0.0
    n_inst     = 0

    total_inst = sum(
        max(masks1_256[b].shape[0], masks2_256[b].shape[0])
        for b in range(B)
        if masks1_256[b].shape[0] > 0 or masks2_256[b].shape[0] > 0
    )
    if total_inst == 0:
        return 0.0, 0.0, 0.0, 0

    for b in range(B):
        inst_masks1 = masks1_256[b]
        inst_masks2 = masks2_256[b]
        N1, N2 = inst_masks1.shape[0], inst_masks2.shape[0]
        if N1 == 0 and N2 == 0:
            continue

        with torch.cuda.amp.autocast(enabled=use_amp):
            emb1 = encode_image(sam, img1[b], img_size)
            emb2 = encode_image(sam, img2[b], img_size)

        N_paired = min(N1, N2)

        def _accumulate(logit1, logit2, gt_mask, weight):
            nonlocal accum_sup, accum_cons, n_inst, accum_loss
            gt = gt_mask.unsqueeze(0).unsqueeze(0)
            with torch.cuda.amp.autocast(enabled=use_amp):
                s1, _ = bce_dice_loss(logit1, gt, dice_w=dice_w)
                s2, _ = bce_dice_loss(logit2, gt, dice_w=dice_w)
                sup_i  = sup_w * s1 + (1.0 - sup_w) * s2
                cons_i = F.l1_loss(torch.sigmoid(logit1), torch.sigmoid(logit2))
                inst_loss = (sup_i + cons_w * cons_i) * weight
            accum_loss = accum_loss + inst_loss
            accum_sup  += sup_i.item()  * weight
            accum_cons += cons_i.item() * weight
            n_inst     += 1

        w = 1.0 / total_inst

        for n in range(N_paired):
            m1 = inst_masks1[n, 0]
            pt, lab, box = sample_prompt_from_mask(m1.cpu())
            with torch.cuda.amp.autocast(enabled=use_amp):
                logit1 = decode_single(sam, emb1, pt, lab, box)
                logit2 = decode_single(sam, emb2, pt, lab, box)
            _accumulate(logit1, logit2, m1, w)

        for n in range(N_paired, N1):
            m1 = inst_masks1[n, 0]
            pt, lab, box = sample_prompt_from_mask(m1.cpu())
            with torch.cuda.amp.autocast(enabled=use_amp):
                logit1 = decode_single(sam, emb1, pt, lab, box)
            _accumulate(logit1, logit1.detach(), m1, w)

        for n in range(N_paired, N2):
            m2 = inst_masks2[n, 0]
            pt, lab, box = sample_prompt_from_mask(m2.cpu())
            with torch.cuda.amp.autocast(enabled=use_amp):
                logit2 = decode_single(sam, emb2, pt, lab, box)
            _accumulate(logit2.detach(), logit2, m2, w)

    if n_inst == 0:
        return 0.0, 0.0, 0.0, 0

    scaler.scale(accum_loss).backward()
    scaler.unscale_(optimizer)
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(
            [p for p in sam.parameters() if p.requires_grad], grad_clip
        )
    scaler.step(optimizer)
    scaler.update()

    return accum_loss.item(), accum_sup, accum_cons, n_inst


# ---------------------------------------------------------------------------
# Validation  (mIoU + mAP / mAP@50 / mAP@75)
# ---------------------------------------------------------------------------

@torch.no_grad()
def validate_val_split(
    sam,
    val_loader,
    device: torch.device,
    world_size: int = 1,
    use_amp: bool   = True,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    """
    Validate on the paired clean-vs-variant split.

    Returns mIoU (as before) plus COCO-style mAP, mAP@50, mAP@75 for
    both the clean and variant streams.  SAM's IoU-prediction head score
    is used as the detection confidence for AP computation.
    """
    sam.eval()
    iou_clean, iou_var, total = 0.0, 0.0, 0
    img_size = sam.image_encoder.img_size

    # Collect per-instance (confidence, mask_iou) for mAP
    clean_confs: List[float] = []
    clean_ious:  List[float] = []
    var_confs:   List[float] = []
    var_ious:    List[float] = []

    print("Validation starts")
    for bi, batch in enumerate(val_loader, 1):
        img1, img2, masks1_256, masks2_256 = prepare_batch(batch, device)
        B = img1.shape[0]

        for b in range(B):
            inst_masks = masks1_256[b]
            N = inst_masks.shape[0]
            if N == 0:
                continue

            with torch.cuda.amp.autocast(enabled=use_amp):
                emb1 = encode_image(sam, img1[b], img_size)
                emb2 = encode_image(sam, img2[b], img_size)

            for n in range(N):
                m = inst_masks[n, 0]
                pt, lab, box = sample_prompt_from_mask(m.cpu())
                with torch.cuda.amp.autocast(enabled=use_amp):
                    pred_clean,   conf_clean = decode_single(
                        sam, emb1, pt, lab, box, return_conf=True)
                    pred_variant, conf_var   = decode_single(
                        sam, emb2, pt, lab, box, return_conf=True)

                iou_c = compute_iou(torch.sigmoid(pred_clean[0, 0]),   m)
                iou_v = compute_iou(torch.sigmoid(pred_variant[0, 0]), m)

                iou_clean += iou_c
                iou_var   += iou_v
                total     += 1

                clean_confs.append(conf_clean)
                clean_ious.append(iou_c)
                var_confs.append(conf_var)
                var_ious.append(iou_v)

        if max_batches is not None and bi >= max_batches:
            break

    # ---- aggregate mIoU across ranks (same as before) -----------------------
    raw = {
        "val/iou_clean_sum": iou_clean,
        "val/iou_var_sum":   iou_var,
        "val/total":         float(total),
    }
    reduced = all_reduce_dict(raw, world_size)
    n = max(1.0, reduced["val/total"])

    # ---- compute mAP on this rank's data ------------------------------------
    #   In DDP each rank sees a disjoint shard of the val set.  We compute
    #   mAP on the local shard and then average across ranks.  This is an
    #   approximation that becomes exact when val_set % world_size == 0.
    clean_map = compute_map_metrics(
        np.array(clean_confs, dtype=np.float64),
        np.array(clean_ious,  dtype=np.float64),
    )
    var_map = compute_map_metrics(
        np.array(var_confs, dtype=np.float64),
        np.array(var_ious,  dtype=np.float64),
    )

    # Average mAP across ranks. We also propagate every per-threshold
    # AP (AP_50 ... AP_95) so they show up as their own W&B scalars.
    map_raw: Dict[str, float] = {
        "val/mAP_clean":    clean_map["mAP"],
        "val/mAP_50_clean": clean_map["mAP_50"],
        "val/mAP_75_clean": clean_map["mAP_75"],
        "val/mAP_var":      var_map["mAP"],
        "val/mAP_50_var":   var_map["mAP_50"],
        "val/mAP_75_var":   var_map["mAP_75"],
    }
    for t in COCO_IOU_THRESHOLDS:
        key = f"AP_{int(t * 100):02d}"
        map_raw[f"val/{key}_clean"] = clean_map[key]
        map_raw[f"val/{key}_var"]   = var_map[key]

    map_reduced = all_reduce_dict(map_raw, world_size)

    print("Validation ends")
    out: Dict[str, float] = {
        "val/mIoU_clean":   reduced["val/iou_clean_sum"] / n,
        "val/mIoU_variant": reduced["val/iou_var_sum"]   / n,
        "val/mIoU_avg":     (reduced["val/iou_clean_sum"] + reduced["val/iou_var_sum"]) / (2 * n),
        "val/n_instances":  reduced["val/total"],
        # mAP metrics (legacy summary keys)
        "val/mAP_clean":    map_reduced["val/mAP_clean"],
        "val/mAP_50_clean": map_reduced["val/mAP_50_clean"],
        "val/mAP_75_clean": map_reduced["val/mAP_75_clean"],
        "val/mAP_var":      map_reduced["val/mAP_var"],
        "val/mAP_50_var":   map_reduced["val/mAP_50_var"],
        "val/mAP_75_var":   map_reduced["val/mAP_75_var"],
        "val/mAP_avg":      (map_reduced["val/mAP_clean"]    + map_reduced["val/mAP_var"])    / 2.0,
        "val/mAP_50_avg":   (map_reduced["val/mAP_50_clean"] + map_reduced["val/mAP_50_var"]) / 2.0,
        "val/mAP_75_avg":   (map_reduced["val/mAP_75_clean"] + map_reduced["val/mAP_75_var"]) / 2.0,
    }
    # Per-threshold AP_50 ... AP_95 for clean / variant / avg
    for t in COCO_IOU_THRESHOLDS:
        key = f"AP_{int(t * 100):02d}"
        c = map_reduced[f"val/{key}_clean"]
        v = map_reduced[f"val/{key}_var"]
        out[f"val/{key}_clean"] = c
        out[f"val/{key}_var"]   = v
        out[f"val/{key}_avg"]   = (c + v) / 2.0
    return out


# ---------------------------------------------------------------------------
# W&B preview
# ---------------------------------------------------------------------------

@torch.no_grad()
def log_preview_images(sam, val_loader, device, use_amp=True, max_samples=2):
    sam.eval()
    img_size = sam.image_encoder.img_size
    samples  = 0
    try:
        for batch in val_loader:
            img1, img2, masks1_256, _ = prepare_batch(batch, device)
            inst = masks1_256[0]
            if inst.shape[0] == 0:
                continue
            with torch.cuda.amp.autocast(enabled=use_amp):
                emb1 = encode_image(sam, img1[0], img_size)
                emb2 = encode_image(sam, img2[0], img_size)
            m = inst[0, 0]
            pt, lab, box = sample_prompt_from_mask(m.cpu())
            with torch.cuda.amp.autocast(enabled=use_amp):
                pred1 = torch.sigmoid(decode_single(sam, emb1, pt, lab, box)[0, 0])
                pred2 = torch.sigmoid(decode_single(sam, emb2, pt, lab, box)[0, 0])
            wandb.log({
                "preview": [
                    wandb.Image(pred1.float().cpu().numpy(), caption="pred_clean"),
                    wandb.Image(pred2.float().cpu().numpy(), caption="pred_variant"),
                    wandb.Image(m.cpu().numpy(),             caption="gt_instance"),
                ]
            })
            samples += 1
            if samples >= max_samples:
                break
    except Exception as exc:
        print(f"[wandb] preview skipped: {exc}")


# ---------------------------------------------------------------------------
# LSA internals logger  (v1 / v2 / v3)
# ---------------------------------------------------------------------------

def _log_lsa_internals(
    sam_module,
    global_step: int,
    lsa_version: str,
) -> None:
    """
    Log per-block alpha gates for all versions.
    V2 additionally logs the learned gate_mix weights [ch, sp, contrast]
    for the first 4 blocks so you can observe which gate dominates.
    """
    blocks = getattr(sam_module.image_encoder, "blocks", [])
    alphas: List[float]            = []
    gate_mix_log: Dict[str, float] = {}

    for i, blk in enumerate(blocks):
        if not hasattr(blk, "gate"):
            continue
        alpha = torch.sigmoid(blk.gate).detach().item()
        alphas.append(alpha)

        if lsa_version == "v2" and hasattr(blk, "lsa") and hasattr(blk.lsa, "gate_mix"):
            w = blk.lsa.gate_mix.softmax(dim=0).detach().cpu().tolist()
            if i < 4:
                gate_mix_log[f"lsa/gate_mix_ch_b{i}"] = w[0]
                gate_mix_log[f"lsa/gate_mix_sp_b{i}"] = w[1]
                gate_mix_log[f"lsa/gate_mix_ct_b{i}"] = w[2]

    log_d: Dict[str, Any] = {}
    if alphas:
        log_d["lsa/alpha_mean"] = float(np.mean(alphas))
        log_d.update({f"lsa/alpha_b{i}": a for i, a in enumerate(alphas[:4])})
    log_d.update(gate_mix_log)

    if log_d:
        wandb.log(log_d, step=global_step)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # ---- data ---------------------------------------------------------------
    ap.add_argument("--out_root",         type=str, required=True)
    ap.add_argument("--size",             type=int, default=512)
    ap.add_argument("--val_size",         type=int, default=0,
                    help="Loader resolution for validation. 0 = follow --size. "
                         "Before this existed the val loader silently used "
                         "build_pair_loader's 1024 default, so a run trained at "
                         "512 selected its best checkpoint at 1024; pass 1024 "
                         "explicitly to reproduce that older behaviour.")
    ap.add_argument("--enc_size",         type=int, default=0,
                    help="Image-encoder input resolution (multiple of 16). "
                         "0 = the native 1024 every released SAM checkpoint "
                         "was trained at. --size is a data knob: images and "
                         "masks are loaded at that size and then resampled to "
                         "the encoder resolution, so the ViT cost does not "
                         "change with it. --enc_size rebuilds the ViT itself "
                         "(interpolating pos_embed), so it does.")
    ap.add_argument("--batch_size",       type=int, default=2,
                    help="Per-GPU batch size.")
    ap.add_argument("--workers",          type=int, default=2)
    ap.add_argument("--train_scenes",     type=int, default=None)
    ap.add_argument("--val_scenes",       type=int, default=None)
    ap.add_argument("--random_pair_frac", type=float, default=0.3)

    # ---- model / optimiser --------------------------------------------------
    ap.add_argument("--variant", type=str, default="lsa_plus_decoder",
                    choices=["zero_shot", "decoder_only", "lsa_only",
                             "lsa_plus_decoder", "hq_only", "hq_plus_decoder"],
                    help="hq_only / hq_plus_decoder are the HQ-SAM baselines: "
                         "hq_only trains just HQ's added decoder modules "
                         "(counterpart of lsa_only), hq_plus_decoder also "
                         "tunes the rest of the mask decoder.")
    ap.add_argument("--sam_impl", type=str, default="auto",
                    choices=["auto", "sam", "hq"],
                    help="Which SAM implementation to build. 'auto' picks HQ-SAM "
                         "for hq_* variants and stock SAM otherwise. Set 'hq' "
                         "explicitly to evaluate released HQ weights zero-shot.")
    ap.add_argument("--hq_token_only", action="store_true",
                    help="HQ-SAM only: return the HQ token's mask alone instead "
                         "of masks_sam + masks_hq. Upstream recommends off for "
                         "general/COCO-style instances, on for fine structures.")
    ap.add_argument("--model",   type=str, default="vit_b",
                    choices=list(sam_model_registry.keys()))
    ap.add_argument("--ckpt",    type=str,
                    default="./pretrained_checkpoint/")
    ap.add_argument("--epochs",           type=int,   default=3)
    ap.add_argument("--dice_w",           type=float, default=0.5)
    ap.add_argument("--cons_w",           type=float, default=0.1)
    ap.add_argument("--sup_w",            type=float, default=0.5,
                    help="Weight for clean image supervised loss. "
                         "sup_i = sup_w * s1 + (1-sup_w) * s2.")
    ap.add_argument("--grad_clip",        type=float, default=1.0)
    ap.add_argument("--resume",           type=str,   default="auto",
                    help="'auto' resumes from <outdir>/sam_lsa_last.pth if it "
                         "exists (the preemption/requeue case — same job id, so "
                         "same outdir); 'never' always starts fresh; or give an "
                         "explicit checkpoint path.")
    ap.add_argument("--seed",             type=int,   default=42,
                    help="Base RNG seed. Rank r uses seed+r; the DistributedSampler "
                         "shuffle order and dataloader workers derive from it too. "
                         "Vary across repeat runs to get mean/std over seeds.")
    ap.add_argument("--lr_warmup_steps",  type=int,   default=100)
    ap.add_argument("--steps_per_epoch",  type=int,   default=None)

    # ---- LSA version & architecture knobs -----------------------------------
    ap.add_argument("--lsa_version",    type=str,   default="v1",
                    choices=["v1", "v2", "v3"],
                    help="CBAM+Laplacian LSA variant. "
                         "v1=sequential gates, v2=parallel+learnable mix, "
                         "v3=parallel+depthwise residual.")
    ap.add_argument("--lsa_bottleneck", type=int,   default=8,
                    help="Low-rank bottleneck width for v1/v2 residual projection.")
    ap.add_argument("--lsa_se_mid",     type=int,   default=16,
                    help="Channel-MLP hidden dim for CBAM channel attention.")
    ap.add_argument("--lsa_ablate",     type=str,   default="",
                    help="Component ablation: comma-separated gates to remove "
                         "from every LSA block. One or more of channel, "
                         "spatial, laplacian (alias contrast), or cbam for "
                         "channel+spatial. A leading 'no_' is accepted, so the "
                         "grid tags pass straight through. Ablated gates are "
                         "not built, so the parameter count drops with them.")
    ap.add_argument("--gate_mode",      type=str,   default="learned",
                    choices=["learned", "fixed"],
                    help="Outer residual gate in ParallelLSAWrapper. 'learned' "
                         "is the method: a trained scalar, sigmoid-squashed, "
                         "cold-started near zero. 'fixed' removes the "
                         "parameter and adds the LSA residual at full "
                         "strength from step 0.")
    ap.add_argument("--lsa_blocks",     type=str,   default="",
                    help="Which encoder blocks to patch: '' or 'auto' for the "
                         "last third (the default), 'last:N' / 'first:N' for a "
                         "count, or an explicit comma-separated index list. A "
                         "bare integer means last:N.")
    ap.add_argument("--lsa_dropout",    type=float, default=0.0,
                    help="Dropout inside LSA (v3 only).")

    # ---- memory -------------------------------------------------------------
    ap.add_argument("--amp",          action="store_true", default=True,
                    help="Use mixed precision (AMP). Default: on.")
    ap.add_argument("--no_amp",       dest="amp", action="store_false",
                    help="Disable AMP.")
    ap.add_argument("--grad_ckpt",    action="store_true", default=True,
                    help="Gradient checkpointing on encoder. Default: on.")
    ap.add_argument("--no_grad_ckpt", dest="grad_ckpt", action="store_false",
                    help="Disable gradient checkpointing.")

    # ---- output / logging ---------------------------------------------------
    ap.add_argument("--outdir",               type=str, default="./checkpoints_lsa")
    ap.add_argument("--val_max_batches",      type=int, default=None)
    ap.add_argument("--log_every",            type=int, default=1)
    ap.add_argument("--log_gates_every",      type=int, default=50)
    ap.add_argument("--preview_every_epochs", type=int, default=5)
    ap.add_argument("--save_wandb_artifacts", action="store_true")
    ap.add_argument("--project",  type=str, default="iclight-sam-lsa")
    ap.add_argument("--run_name", type=str, default="")

    args = ap.parse_args()

    # ---- DDP init -----------------------------------------------------------
    rank, local_rank, world_size, device = setup_ddp()
    is_main = (rank == 0)

    seed = args.seed + rank
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

    sam_impl = resolve_sam_impl(args.sam_impl, args.variant)

    use_amp = args.amp and torch.cuda.is_available()
    if is_main:
        print(f"[seed] base={args.seed}  (rank r uses {args.seed}+r)")
        print(f"[impl] sam_impl={sam_impl}  variant={args.variant}"
              + (f"  hq_token_only={args.hq_token_only}" if sam_impl == "hq" else ""))
        print(f"[mem] AMP={'on' if use_amp else 'off'}  "
              f"grad_ckpt={'on' if args.grad_ckpt else 'off'}")
        print(f"[lsa] version={args.lsa_version}  bottleneck={args.lsa_bottleneck}  "
              f"se_mid={args.lsa_se_mid}  dropout={args.lsa_dropout}")
        print(f"[lsa] blocks={args.lsa_blocks or 'auto (last third)'}  "
              f"gate_mode={args.gate_mode}  "
              f"ablate={args.lsa_ablate or 'none'}")

    # Build once — never mutated; shared by optimizer builder, W&B, checkpoint
    lsa_kwargs = build_lsa_kwargs(args)

    # ---- W&B ----------------------------------------------------------------
    if is_main:
        run_name = args.run_name or (
            f"{args.variant}-{args.model}-lsa{args.lsa_version}"
            f"-bs{args.batch_size}x{world_size}-sz{args.size}"
            + (f"-enc{args.enc_size}" if args.enc_size else "")
            + f"-s{args.seed}"
        )
        wandb.init(
            project=args.project, name=run_name,
            config={**vars(args), "world_size": world_size},
            tags=[args.variant, args.model, f"lsa_{args.lsa_version}",
                  f"bs{args.batch_size}x{world_size}", f"sz{args.size}",
                  f"supw{args.sup_w}", f"seed{args.seed}", f"impl_{sam_impl}",
                  f"enc{args.enc_size or 1024}"],
            resume="allow",
        )
        wandb.define_metric("train/global_step")
        wandb.define_metric("train/*", step_metric="train/global_step")
        wandb.define_metric("val/*",   step_metric="epoch")
        wandb.define_metric("lsa/*",   step_metric="train/global_step")
        wandb.config.update({
            "env/hostname":   os.uname().nodename,
            "env/world_size": world_size,
            "env/gpu":        torch.cuda.get_device_name(local_rank) if torch.cuda.is_available() else "cpu",
            "env/cuda":       torch.version.cuda if torch.cuda.is_available() else None,
            "mem/amp":        use_amp,
            "mem/grad_ckpt":  args.grad_ckpt,
            "sup_w":          args.sup_w,
            "seed":           args.seed,
            "sam_impl":       sam_impl,
            "lsa/version":    args.lsa_version,
            "lsa/bottleneck": args.lsa_bottleneck,
            "lsa/se_mid":     args.lsa_se_mid,
            "lsa/dropout":    args.lsa_dropout,
        }, allow_val_change=True)

    # ---- loaders ------------------------------------------------------------
    train_root = Path(args.out_root) / "train"
    val_root   = Path(args.out_root) / "val"
    train_ann  = next((train_root / "annotations").glob("*.json")).as_posix()
    val_ann    = next((val_root   / "annotations").glob("*.json")).as_posix()

    _kw = dict(size=args.size, batch_scenes=args.batch_size, workers=args.workers)

    _cvr_base = build_pair_loader(
        root=train_root.as_posix(), ann_file=train_ann,
        max_scenes=args.train_scenes, pick_policy="clean_vs_random",
        shuffle=True, **_kw,
    )
    _rp_base = build_pair_loader(
        root=train_root.as_posix(), ann_file=train_ann,
        max_scenes=args.train_scenes, pick_policy="random_pair",
        shuffle=True, **_kw,
    )
    # Validation resolution.  This used to fall through to build_pair_loader's
    # own default of 1024 because `size` was never passed, so every run
    # validated -- and picked its best checkpoint -- at 1024 no matter what
    # --size said.  Default it to the training resolution and let --val_size
    # override, so `--size` means one thing everywhere.
    val_size = args.val_size or args.size
    val_loader = build_pair_loader(
        root=val_root.as_posix(), ann_file=val_ann,
        max_scenes=args.val_scenes, pick_policy="clean_vs_random",
        size=val_size, workers=args.workers, shuffle=False,
    )

    train_cvr, sampler_cvr = make_ddp_loader(_cvr_base, rank, world_size,
                                             shuffle=True, seed=args.seed)
    train_rp,  sampler_rp  = make_ddp_loader(_rp_base,  rank, world_size,
                                             shuffle=True, seed=args.seed)

    if is_main:
        print(
            f"[data] train={len(_cvr_base.dataset.items)} scenes | "
            f"val={len(val_loader.dataset)} pairs @ size {val_size} | "
            f"GPUs={world_size}  eff_batch={args.batch_size * world_size}"
        )

    # ---- model --------------------------------------------------------------
    if is_main:
        ckpt_path = ensure_checkpoint(args.model, args.ckpt, impl=sam_impl)
    if dist.is_initialized():
        dist.barrier()
    if not is_main:
        ckpt_path = ensure_checkpoint(args.model, args.ckpt, impl=sam_impl)

    sam = build_sam_model(args.model, ckpt_path, impl=sam_impl)

    # Encoder resolution, applied before LSA patching so the wrappers see the
    # real token grid.  --size only changes what the loader produces (it is
    # resampled to the encoder's input size regardless); this changes what the
    # ViT actually computes on.
    if args.enc_size and args.enc_size != NATIVE_IMG_SIZE:
        geom = set_encoder_resolution(sam, args.enc_size)
        if is_main:
            print(f"[enc_res] encoder at {geom['enc_size']}x{geom['enc_size']} "
                  f"-> {geom['token_grid']}x{geom['token_grid']} tokens, "
                  f"decoder masks {geom['mask_out']}x{geom['mask_out']} "
                  f"(pos_embed interpolated from {geom['prev_enc_size']})")

    # Resolve --lsa_blocks against the real encoder depth, and record the
    # explicit list. It has to happen here (the depth is a property of the
    # built model, not of the CLI) and it has to be stored rather than
    # re-derived at eval time, because "last:4" means different blocks on
    # vit_b and vit_l. This is the one mutation of lsa_kwargs, and it happens
    # before any consumer reads it.
    lsa_kwargs["blocks_to_patch"] = resolve_blocks_spec(
        args.lsa_blocks, len(sam.image_encoder.blocks)
    )

    # Read back in decode_single(); HQ decoder arg, ignored by stock SAM.
    sam.hq_token_only = args.hq_token_only
    sam.to(device)

    # lsa_kwargs is copied internally in set_trainables — original stays intact
    optimizer = set_trainables_and_build_opt(sam, args.variant, lsa_kwargs)
    sam.to(device)   # move newly added LSA modules to device after patching

    if args.grad_ckpt and args.variant in ("lsa_only", "lsa_plus_decoder",
                                           "decoder_only", "hq_only",
                                           "hq_plus_decoder"):
        enable_encoder_grad_checkpointing(sam.image_encoder)

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # ---- resume -------------------------------------------------------------
    # Scavenger/preemptible partitions use PreemptMode=REQUEUE: a preempted job
    # restarts with the SAME job id, so OUTDIR is unchanged and the previous
    # sam_lsa_last.pth is still there.  Without this, the restart silently
    # begins at epoch 0 and overwrites that checkpoint.  Must run AFTER
    # set_trainables_and_build_opt() (which patches in the LSA modules) and
    # BEFORE the DDP wrap, so keys match and every rank starts identical.
    resume_state = None
    if args.resume != "never":
        cand = (Path(args.outdir) / "sam_lsa_last.pth" if args.resume == "auto"
                else Path(args.resume))
        if cand.is_file():
            resume_state = torch.load(cand, map_location="cpu")
            missing, unexpected = sam.load_state_dict(
                resume_state["sam_state"], strict=False)
            if optimizer is not None and resume_state.get("opt_state"):
                optimizer.load_state_dict(resume_state["opt_state"])
            if is_main:
                print(f"[resume] loaded {cand}  epoch={resume_state.get('epoch')}  "
                      f"best_iou={resume_state.get('best_iou', 0.0):.4f}")
                if missing or unexpected:
                    print(f"[resume] missing={len(missing)} unexpected={len(unexpected)}")
        elif is_main and args.resume != "auto":
            print(f"[resume] WARNING: {cand} not found — starting from scratch")
        elif is_main:
            print(f"[resume] no checkpoint at {cand} — fresh start")

    if world_size > 1:
        ddp_sam    = DDP(sam, device_ids=[local_rank], find_unused_parameters=True)
        sam_module = ddp_sam.module
    else:
        ddp_sam    = sam
        sam_module = sam

    total_p     = sum(p.numel() for p in sam_module.parameters())
    trainable_p = sum(p.numel() for p in sam_module.parameters() if p.requires_grad)
    if is_main:
        print(f"[model] total={total_p:,}  trainable={trainable_p:,}  GPUs={world_size}")
        wandb.log({"params/total": total_p, "params/trainable": trainable_p}, step=0)
        if trainable_p > 0:
            wandb.watch(sam_module, log="gradients", log_freq=200, log_graph=False)

    # ---- baseline val -------------------------------------------------------
    val_metrics = validate_val_split(
        sam_module, val_loader, device,
        world_size=world_size, use_amp=use_amp,
        max_batches=args.val_max_batches,
    )
    if is_main:
        print(
            f"[val] clean={val_metrics['val/mIoU_clean']:.4f}  "
            f"variant={val_metrics['val/mIoU_variant']:.4f}  "
            f"avg={val_metrics['val/mIoU_avg']:.4f}  "
            f"mAP={val_metrics['val/mAP_avg']:.4f}  "
            f"mAP50={val_metrics['val/mAP_50_avg']:.4f}  "
            f"mAP75={val_metrics['val/mAP_75_avg']:.4f}  "
            f"({int(val_metrics['val/n_instances'])} instances)"
        )
        wandb.log({**val_metrics, "epoch": 0}, step=0)

    best_iou   = val_metrics["val/mIoU_avg"]
    best_epoch = 0
    start_epoch = 1
    if resume_state is not None:
        # The validation just run doubles as a resume sanity check: it is the
        # restored model's score, so it should be near the checkpoint's best.
        best_iou    = resume_state.get("best_iou", best_iou)
        best_epoch  = resume_state.get("epoch", 0)
        start_epoch = best_epoch + 1
        if is_main:
            print(f"[resume] continuing at epoch {start_epoch}/{args.epochs}  "
                  f"(restored model scores {val_metrics['val/mIoU_avg']:.4f}, "
                  f"checkpoint best {best_iou:.4f})")
    if is_main:
        wandb.summary["best/val_mIoU_avg"] = best_iou
        wandb.summary["best/val_mAP_avg"]  = val_metrics["val/mAP_avg"]

    # ---- training loop ------------------------------------------------------
    global_step = 0
    warmup      = args.lr_warmup_steps

    def _lrs(optim):
        return [(g.get("name", f"g{i}"), g.get("lr", 0.0))
                for i, g in enumerate(optim.param_groups)]

    def interleave_iters(la, lb, mix_b=0.3):
        ia, ib = iter(la), iter(lb)
        ca = cb = 0
        while True:
            use_b = random.random() < mix_b
            try:
                batch  = next(ib) if use_b else next(ia)
                cb    += use_b
                ca    += not use_b
                yield batch, use_b, ca, cb
            except StopIteration:
                break

    for epoch in range(start_epoch, args.epochs + 1):
        if sampler_cvr: sampler_cvr.set_epoch(epoch)
        if sampler_rp:  sampler_rp.set_epoch(epoch)

        t0     = time.time()
        run    = {"loss": 0.0, "sup": 0.0, "cons": 0.0, "inst": 0}
        nsteps = 0

        for step_idx, (batch, used_b, ca, cb) in enumerate(
            interleave_iters(train_cvr, train_rp, mix_b=args.random_pair_frac),
            start=1,
        ):
            # LR warmup
            if optimizer is not None and global_step < warmup:
                scale = (global_step + 1) / max(1, warmup)
                for g in optimizer.param_groups:
                    if "base_lr" not in g:
                        g["base_lr"] = g["lr"]
                    g["lr"] = g["base_lr"] * scale

            loss, sup, cons, n_inst = run_train_step(
                sam_module, optimizer, batch, device,
                scaler=scaler,
                dice_w=args.dice_w, cons_w=args.cons_w,
                sup_w=args.sup_w,
                grad_clip=args.grad_clip, use_amp=use_amp,
            )

            if n_inst > 0:
                run["loss"] += loss
                run["sup"]  += sup
                run["cons"] += cons
                run["inst"] += n_inst
                nsteps += 1
            global_step += 1

            if is_main and (global_step % args.log_every) == 0:
                log_d: Dict[str, Any] = {
                    "train/loss":        loss,
                    "train/supervised":  sup,
                    "train/consistency": cons,
                    "train/n_instances": n_inst,
                    "train/epoch":       epoch,
                    "train/global_step": global_step,
                    "train/seen_cvr":    ca,
                    "train/seen_rp":     cb,
                    "mem/scaler_scale":  scaler.get_scale(),
                }
                if optimizer:
                    for name, lr in _lrs(optimizer):
                        log_d[f"lr/{name}"] = lr
                wandb.log(log_d, step=global_step)

            if is_main and (args.variant in ("lsa_only", "lsa_plus_decoder")
                            and global_step % args.log_gates_every == 0):
                _log_lsa_internals(sam_module, global_step, args.lsa_version)

            if is_main and step_idx % 20 == 0:
                avg = {k: v / max(1, nsteps) for k, v in run.items() if k != "inst"}
                print(
                    f"[rank0 | epoch {epoch:03d} step {step_idx:05d}] "
                    f"loss={avg['loss']:.4f}  sup={avg['sup']:.4f}  "
                    f"cons={avg['cons']:.4f}  "
                    f"inst/step={run['inst']/max(1,nsteps):.1f}"
                )

            if args.steps_per_epoch is not None and nsteps >= args.steps_per_epoch:
                break

        # ---- end of epoch ---------------------------------------------------
        if dist.is_initialized():
            dist.barrier()

        elapsed = time.time() - t0
        if is_main:
            avg_loss = run["loss"] / max(1, nsteps)
            avg_inst = run["inst"] / max(1, nsteps)
            print(
                f"[epoch {epoch:03d}] avg_loss={avg_loss:.4f}  "
                f"inst/step={avg_inst:.1f}  steps={nsteps}  ({elapsed:.1f}s)"
            )

        # Peak allocation for the TRAINING phase only, sampled before the
        # validation pass adds its own. This is what a batch-size probe reads,
        # so reset the counter each epoch rather than reporting a run-wide high
        # water mark that never comes back down.
        if torch.cuda.is_available():
            peak_gb = torch.cuda.max_memory_allocated(device) / 2**30
            resv_gb = torch.cuda.max_memory_reserved(device) / 2**30
            total_gb = torch.cuda.get_device_properties(device).total_memory / 2**30
            if is_main:
                print(f"[mem] peak allocated {peak_gb:.2f} GiB  "
                      f"reserved {resv_gb:.2f} GiB  of {total_gb:.1f} GiB "
                      f"({100 * resv_gb / total_gb:.0f}% of card)  "
                      f"batch={args.batch_size}x{world_size}")
            torch.cuda.reset_peak_memory_stats(device)

        val_metrics = validate_val_split(
            sam_module, val_loader, device,
            world_size=world_size, use_amp=use_amp,
            max_batches=args.val_max_batches,
        )
        miou_avg = val_metrics["val/mIoU_avg"]

        if is_main:
            print(
                f"[val] clean={val_metrics['val/mIoU_clean']:.4f}  "
                f"variant={val_metrics['val/mIoU_variant']:.4f}  "
                f"avg={miou_avg:.4f}  "
                f"mAP={val_metrics['val/mAP_avg']:.4f}  "
                f"mAP50={val_metrics['val/mAP_50_avg']:.4f}  "
                f"mAP75={val_metrics['val/mAP_75_avg']:.4f}  "
                f"({int(val_metrics['val/n_instances'])} instances)"
            )
            wandb.log({
                **val_metrics,
                "epoch":               epoch,
                "time/epoch_sec":      elapsed,
                "train/steps_epoch":   nsteps,
                "train/inst_per_step": run["inst"] / max(1, nsteps),
                **({"mem/peak_gb": peak_gb} if torch.cuda.is_available() else {}),
            }, step=global_step)

            if epoch % args.preview_every_epochs == 0:
                log_preview_images(sam_module, val_loader, device,
                                   use_amp=use_amp, max_samples=2)

            # checkpoint
            outdir = Path(args.outdir)
            outdir.mkdir(parents=True, exist_ok=True)
            blob = {
                "epoch":      epoch,
                "best_iou":   best_iou,
                "sam_state":  sam_module.state_dict(),
                "opt_state":  optimizer.state_dict() if optimizer else None,
                "args":       vars(args),
                "lsa_kwargs": lsa_kwargs,   # full dict incl. version; for exact rebuild
                "sam_impl":   sam_impl,     # eval must rebuild from the same registry
            }
            last_p = outdir / "sam_lsa_last.pth"
            torch.save(blob, last_p)
            print(f"[ckpt] saved last → {last_p}")
            if args.save_wandb_artifacts:
                _try_log_artifact(
                    f"sam_lsa_{args.variant}_{args.lsa_version}_last", last_p
                )

            if miou_avg > best_iou:
                best_iou   = miou_avg
                best_epoch = epoch
                best_p     = outdir / "sam_lsa_best.pth"
                torch.save(blob, best_p)
                print(f"[ckpt] new best ({best_iou:.4f}) → {best_p}")
                wandb.summary["best/val_mIoU_avg"] = best_iou
                wandb.summary["best/val_mAP_avg"]  = val_metrics["val/mAP_avg"]
                wandb.summary["best/val_mAP_50"]   = val_metrics["val/mAP_50_avg"]
                wandb.summary["best/val_mAP_75"]   = val_metrics["val/mAP_75_avg"]
                wandb.summary["best/epoch"]        = best_epoch
                if args.save_wandb_artifacts:
                    _try_log_artifact(
                        f"sam_lsa_{args.variant}_{args.lsa_version}_best", best_p
                    )

        # Sync best_iou across ranks
        if dist.is_initialized():
            t = torch.tensor(best_iou, device=device)
            dist.broadcast(t, src=0)
            best_iou = t.item()

    if is_main:
        print(f"[done] best mIoU_avg={best_iou:.4f} @ epoch {best_epoch}")
        wandb.finish()

    cleanup_ddp()


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _try_log_artifact(name: str, path: Path) -> None:
    try:
        art = wandb.Artifact(name, type="model")
        art.add_file(str(path))
        wandb.log_artifact(art)
    except Exception as exc:
        print(f"[wandb] artifact '{name}' skipped: {exc}")


if __name__ == "__main__":
    main()