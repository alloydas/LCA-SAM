"""
sam_resolution.py — run SAM's ViT at an input resolution other than 1024.

Why this exists
---------------
`--size` in the training/eval scripts is a *data* knob, not a model knob:
images and masks are loaded at `size`, then `sam_preprocess_torch` resamples
every image to `sam.image_encoder.img_size` (1024) before the ViT sees it.  So
the encoder cost is identical at `--size 128` and `--size 1024`.

To ablate the *encoder's* resolution you have to rebuild the ViT at a smaller
img_size.  Three things have to move together, and getting one wrong produces a
silent shape mismatch deep in the decoder rather than a clean error:

  1. `image_encoder.pos_embed` — a learned (1, 64, 64, C) grid at 1024/patch16.
     Must be interpolated to (1, g, g, C) with g = enc_size // 16.
  2. `image_encoder.img_size` — read by `decode_single` to scale prompts out of
     the canonical 256 space, and by `Sam.postprocess_masks`.
  3. `prompt_encoder.input_image_size` and `.image_embedding_size` — the prompt
     encoder normalises point coords by the former and builds the dense
     positional encoding at the latter.  Leave them at (1024, 1024)/(64, 64)
     and `get_dense_pe()` returns a 64x64 grid that will not broadcast against a
     g x g image embedding.

The *relative* position tables need no help: upstream `get_rel_pos` already
interpolates them whenever the query/key grid differs from the stored table.

What changes downstream: the mask decoder emits masks at 4x the embedding grid,
so low-res masks are enc_size/4 on a side (32 at enc 128, 256 at enc 1024).
`decode_single` resamples to the canonical 256 mask space so loss, IoU and mAP
are computed identically at every resolution.

Validated on stock SAM `vit_b`.  HQ-SAM is rejected: its decoder fuses
`interm_embeddings` through convs tied to the 64x64 grid, which this function
does not adjust.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

# The native input resolution every released SAM checkpoint was trained at.
NATIVE_IMG_SIZE = 1024


def set_encoder_resolution(sam, enc_size: int) -> Dict[str, int]:
    """
    Rebuild `sam` to run its image encoder at `enc_size` x `enc_size`.

    Idempotent, and a no-op when `enc_size` already matches the encoder.
    Returns a small dict describing the resulting geometry (for logging and
    for recording in the checkpoint blob).
    """
    enc = sam.image_encoder

    if isinstance(enc.patch_embed.proj, nn.Conv2d):
        patch = enc.patch_embed.proj.kernel_size[0]
    else:                                            # pragma: no cover
        raise TypeError(f"unexpected patch_embed.proj: {type(enc.patch_embed.proj)}")

    if enc_size % patch != 0:
        raise ValueError(
            f"enc_size={enc_size} is not a multiple of the patch size {patch}"
        )
    grid = enc_size // patch
    if grid < 1:
        raise ValueError(f"enc_size={enc_size} leaves no tokens (patch {patch})")

    if hasattr(sam, "interm_embeddings") or type(sam).__name__.startswith("SamHQ"):
        raise NotImplementedError("set_encoder_resolution does not support HQ-SAM")

    old_size = int(getattr(enc, "img_size", NATIVE_IMG_SIZE))

    pe = getattr(enc, "pos_embed", None)
    if pe is not None and pe.shape[1] != grid:
        # (1, g0, g0, C) -> (1, C, g0, g0) -> resize -> back
        resized = F.interpolate(
            pe.detach().permute(0, 3, 1, 2).float(),
            size=(grid, grid),
            mode="bicubic",
            align_corners=False,
        ).permute(0, 2, 3, 1)
        enc.pos_embed = nn.Parameter(
            resized.to(pe.dtype), requires_grad=pe.requires_grad
        )

    enc.img_size = enc_size
    sam.prompt_encoder.input_image_size    = (enc_size, enc_size)
    sam.prompt_encoder.image_embedding_size = (grid, grid)

    return {
        "enc_size":      enc_size,
        "prev_enc_size": old_size,
        "patch":         patch,
        "token_grid":    grid,
        "mask_out":      grid * 4,
    }


def infer_enc_size_from_state(state_dict, patch: int = 16) -> int:
    """
    Recover the encoder resolution a checkpoint was trained at, from the shape
    of its saved `pos_embed`.

    Eval has to apply `set_encoder_resolution` *before* `load_state_dict`, or a
    checkpoint trained at enc 256 fails to load into a 1024 model.  Reading the
    geometry out of the weights themselves means this keeps working for blobs
    written before `--enc_size` existed.
    """
    for key in ("image_encoder.pos_embed", "pos_embed"):
        pe = state_dict.get(key)
        if pe is not None:
            return int(pe.shape[1]) * patch
    return NATIVE_IMG_SIZE
