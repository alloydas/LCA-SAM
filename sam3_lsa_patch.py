"""
sam3_lsa_patch.py
=================
Patch LSA blocks into SAM 3's tracker vision encoder.

Why a separate patcher
----------------------
SAM 3's promptable image path (Sam3TrackerModel) turned out to be a plain ViT,
not Hiera: vision_encoder.backbone.layers is a ModuleList of 32 Sam3ViTLayer,
hidden size 1024.  Crucially each layer is

    forward(hidden_states, **kwargs) -> Tensor          # (B, H, W, C)

— a single tensor in, a single tensor out, with rotary embeddings computed
inside the layer and window partition/unpartition handled internally.  That is
exactly the contract ParallelLSAWrapper already satisfies, so the LSA module
itself is reused unchanged from sam_lsa_patch.py.

Only the *introspection* differs from SAM, which is why sam_lsa_patch's own
patch function cannot be used directly:

    SAM (segment_anything)        SAM 3 (transformers)
    ---------------------------   ------------------------------
    encoder.blocks                vision_encoder.backbone.layers
    blk.attn                      layer.attention
    blk.attn.qkv (fused)          layer.attention.{q,k,v,o}_proj
    blk.norm1                     layer.layer_norm1
    encoder.pos_embed             (none — rotary, computed per layer)

Parameter cost
--------------
SAM 3's ViT is width 1024 against SAM vit_b's 768, and has 32 layers rather
than 12, so "last third" means 10 blocks rather than 4.  Per-block LSA cost
scales with C (v3 is dominated by a C x C pointwise conv), so v3 here is
~1.1M/block ~= 11M total.  v1/v2 use a low-rank bottleneck and cost ~55k/block
~= 0.55M.  Pick deliberately: pass blocks_to_patch to patch fewer.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from lsa_cbam import create_lsa
from sam_lsa_patch import ParallelLSAWrapper


class Sam3LSAWrapper(ParallelLSAWrapper):
    """
    ParallelLSAWrapper for Sam3ViTLayer.

    Identical maths to the parent; the only difference is the call signature.
    transformers threads **kwargs (attention flags, and anything extra the
    processor put in the model inputs — e.g. original_sizes) down through every
    layer, so a wrapper that accepts only `x` raises
    ``TypeError: forward() got an unexpected keyword argument``.  We accept and
    forward them.

    Subclassed rather than changing ParallelLSAWrapper because that class is
    imported by the SAM training script currently running live jobs.
    """

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        if x.ndim != 4:                       # SAM 3 is always (B, H, W, C)
            return self.blk(x, **kwargs)
        x_blk = self.blk(x, **kwargs)
        delta = self.lsa(x_blk.permute(0, 3, 1, 2))       # (B, C, H, W)
        return x_blk + self.gate_scale() * delta.permute(0, 2, 3, 1)


def find_sam3_vit_layers(model) -> Tuple[nn.ModuleList, int]:
    """
    Locate the ViT layer stack inside a Sam3TrackerModel and infer its width.

    Returns (layers, embed_dim).  Raises if the structure is not what this
    patcher expects, rather than silently patching the wrong thing.
    """
    enc = getattr(model, "vision_encoder", None)
    if enc is None:
        raise ValueError("model has no .vision_encoder — not a Sam3TrackerModel?")
    backbone = getattr(enc, "backbone", None)
    layers   = getattr(backbone, "layers", None)
    if layers is None or not isinstance(layers, nn.ModuleList):
        raise ValueError("expected vision_encoder.backbone.layers ModuleList")

    l0 = layers[0]
    attn = getattr(l0, "attention", None)
    if attn is None or not hasattr(attn, "q_proj"):
        raise ValueError("expected layer.attention.q_proj on Sam3ViTLayer")
    embed_dim = int(attn.q_proj.in_features)
    return layers, embed_dim


def patch_sam3_with_lsa(
    model,
    blocks_to_patch: Optional[Sequence[int]] = None,
    lsa_version: str = "v1",
    gate_mode: str = "learned",
    **lsa_kwargs: Any,
):
    """
    Wrap selected Sam3ViTLayer blocks with ParallelLSAWrapper.

    blocks_to_patch defaults to the last third, matching the SAM convention
    (32 layers -> [22..31]).  Idempotent: already-wrapped blocks are skipped.

    Returns the list of patched indices.
    """
    layers, embed_dim = find_sam3_vit_layers(model)
    L = len(layers)
    if blocks_to_patch is None:
        blocks_to_patch = list(range(L - (L // 3), L))

    # Rotary + windowing are internal to each layer, so the wrapper never needs
    # a grid; grid_hw only matters for the (B, N, C) branch, which SAM 3 does
    # not use. Pass a sane value rather than leaving it undefined.
    grid_hw = (64, 64)

    patched: List[int] = []
    for i in blocks_to_patch:
        blk = layers[i]
        if isinstance(blk, ParallelLSAWrapper):   # covers Sam3LSAWrapper
            continue
        lsa = create_lsa(version=lsa_version, in_ch=embed_dim, **lsa_kwargs)
        layers[i] = Sam3LSAWrapper(
            blk=blk, embed_dim=embed_dim, grid_hw=grid_hw, lsa=lsa,
            gate_mode=gate_mode,
        )
        patched.append(i)

    n_lsa = sum(p.numel() for i in patched
                for p in layers[i].lsa.parameters())
    print(f"[sam3_lsa] version={lsa_version}  embed_dim={embed_dim}  "
          f"layers={L}  patched={patched}  lsa_params={n_lsa:,}  kwargs={lsa_kwargs}")
    return patched


def set_sam3_trainables(model, variant: str, lsa_version: str = "v1",
                        blocks_to_patch=None, gate_mode: str = "learned",
                        **lsa_kwargs: Any):
    """
    Freeze SAM 3, then unfreeze per variant, mirroring
    version_train_sam_lsa.set_trainables_and_build_opt().

      lsa_only          — LSA modules + gates
      lsa_plus_decoder  — the above plus the mask decoder
      decoder_only      — mask decoder alone (no LSA patch)

    Returns (param_groups, patched_indices) for AdamW.
    """
    for p in model.parameters():
        p.requires_grad = False

    patched: List[int] = []
    lsa_params, gate_params, gate_mix_params = [], [], []

    if variant in ("lsa_only", "lsa_plus_decoder"):
        patched = patch_sam3_with_lsa(model, blocks_to_patch=blocks_to_patch,
                                      lsa_version=lsa_version,
                                      gate_mode=gate_mode, **lsa_kwargs)
        layers, _ = find_sam3_vit_layers(model)
        for blk in layers:
            if not hasattr(blk, "lsa"):
                continue
            for name, p in blk.lsa.named_parameters():
                p.requires_grad = True
                (gate_mix_params if name == "gate_mix" else lsa_params).append(p)
            # gate_mode="fixed" registers no gate parameter at all, so this
            # must be guarded rather than assuming every wrapper has one.
            if hasattr(blk, "gate") and isinstance(blk.gate, nn.Parameter):
                blk.gate.requires_grad = True
                with torch.no_grad():
                    blk.gate.copy_(torch.tensor(-1.0))
                gate_params.append(blk.gate)

    dec_params = []
    if variant in ("decoder_only", "lsa_plus_decoder"):
        for p in model.mask_decoder.parameters():
            p.requires_grad = True
        dec_params = list(model.mask_decoder.parameters())

    groups = []
    if lsa_params:
        groups.append({"params": lsa_params, "lr": 1e-4,
                       "weight_decay": 1e-2, "name": "lsa_weights"})
    if gate_mix_params:
        groups.append({"params": gate_mix_params, "lr": 5e-3,
                       "weight_decay": 0.0, "name": "lsa_gate_mix"})
    if gate_params:
        groups.append({"params": gate_params, "lr": 2e-3,
                       "weight_decay": 0.0, "name": "lsa_gates"})
    if dec_params:
        groups.append({"params": dec_params, "lr": 5e-5,
                       "weight_decay": 5e-2, "name": "decoder"})
    return groups, patched
