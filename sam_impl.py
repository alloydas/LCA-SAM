"""
sam_impl.py
===========
Selection layer over the two SAM implementations this project trains and
evaluates:

  "sam"  — stock `segment_anything` (Kirillov et al., 2023)
  "hq"   — `segment_anything_hq` (HQ-SAM, Ke et al., NeurIPS 2023), used as a
           parameter-efficient adaptation baseline against LSA

Both share the prompt encoder and the (B,C,64,64) embedding contract, so the
training and evaluation loops differ in only two places:

  1. HQ's image encoder returns ``(embedding, interm_embeddings)`` rather than
     a bare tensor — the outputs of every global-attention block (4 of them
     for vit_b: blocks 2, 5, 8, 11).
  2. HQ's mask decoder takes two extra required arguments,
     ``interm_embeddings`` and ``hq_token_only``.

Callers handle both by passing the encoder output through untouched and
unpacking it inside decode_single(); see version_train_sam_lsa.py.

Note for anyone combining LSA with HQ: LSA patches the last third of encoder
blocks ([8,9,10,11] for vit_b), which overlaps the global-attention blocks HQ
harvests — so an LSA+HQ model feeds LSA-modified features to HQ's fusion.
That is a meaningful architecture, not a bug, but it is not what the
hq_only / hq_plus_decoder baselines do (they leave the encoder untouched).
"""

from __future__ import annotations

import torch

from segment_anything import sam_model_registry


# Variants that imply the HQ-SAM implementation
HQ_VARIANTS = ("hq_only", "hq_plus_decoder")

# Parameter-name fragments identifying HQ-SAM's added modules — the same list
# upstream's build_sam.py uses to decide what stays trainable.
HQ_PARAM_KEYS = (
    "hf_token", "hf_mlp", "compress_vit_feat",
    "embedding_encoder", "embedding_maskfeature",
)

# HQ-SAM released weights. These are FULL model checkpoints (encoder + prompt
# encoder + HQ mask decoder), so they replace the stock SAM checkpoint rather
# than layering on top of it.
HQ_CKPT_URLS = {
    "vit_b": "https://huggingface.co/lkeab/hq-sam/resolve/main/sam_hq_vit_b.pth",
    "vit_l": "https://huggingface.co/lkeab/hq-sam/resolve/main/sam_hq_vit_l.pth",
    "vit_h": "https://huggingface.co/lkeab/hq-sam/resolve/main/sam_hq_vit_h.pth",
}

HQ_CKPT_NAMES = {k: v.rsplit("/", 1)[-1] for k, v in HQ_CKPT_URLS.items()}


def resolve_sam_impl(sam_impl: str, variant: str) -> str:
    """
    Decide which SAM implementation to build.

    "auto" infers from the variant: hq_* variants need HQ-SAM, everything else
    uses stock segment_anything.  Pass "hq" explicitly to evaluate HQ-SAM's
    released weights zero-shot.
    """
    if sam_impl in ("sam", "hq"):
        return sam_impl
    return "hq" if variant in HQ_VARIANTS else "sam"


def build_sam_model(model_key: str, ckpt_path: str, impl: str = "sam"):
    """
    Build a SAM model from the stock or HQ registry.

    HQ-SAM is imported lazily: it pulls in timm (for TinyViT, which we never
    use) and emits deprecation warnings at import time, so stock runs should
    not pay that cost.
    """
    if impl == "hq":
        try:
            from segment_anything_hq import sam_model_registry as hq_registry
        except ImportError as e:                       # pragma: no cover
            raise ImportError(
                "HQ-SAM variants need `pip install segment-anything-hq timm`."
            ) from e
        # Built without a checkpoint, then loaded here: upstream's _build_sam
        # calls torch.load() with no map_location, and the released HQ weights
        # carry CUDA storage tags — so its own loader dies on a CPU-only host.
        sam   = hq_registry[model_key](checkpoint=None)
        state = torch.load(str(ckpt_path), map_location="cpu")
        info  = sam.load_state_dict(state, strict=False)
        if info.missing_keys or info.unexpected_keys:
            print(f"[ckpt] hq load: {len(info.missing_keys)} missing, "
                  f"{len(info.unexpected_keys)} unexpected keys")
        return sam
    return sam_model_registry[model_key](checkpoint=str(ckpt_path))


def is_hq_sam(sam) -> bool:
    """True when the model carries HQ-SAM's mask decoder."""
    return hasattr(getattr(sam, "mask_decoder", None), "hf_token")
