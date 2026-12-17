"""
sam_lsa_patch.py
================
Patch SAM's image encoder with parallel CBAM+Laplacian LSA blocks.

Supports all three LSA versions via the create_lsa() factory:
  v1 — Sequential gates  (ch → sp → contrast)  low-rank bottleneck residual
  v2 — Parallel gates + learnable gate_mix       low-rank bottleneck residual
  v3 — Parallel gates (equal) + depthwise-sep    residual; most param-efficient

Usage
-----
  from sam_lsa_patch import patch_sam_image_encoder_with_lsa

  # Default: auto-patch last third of blocks with LSA v1
  patch_sam_image_encoder_with_lsa(sam.image_encoder)

  # Specific version + architecture kwargs
  patch_sam_image_encoder_with_lsa(
      sam.image_encoder,
      lsa_version="v2",
      bottleneck=8,
      se_mid=16,
  )

  # Explicit block selection
  patch_sam_image_encoder_with_lsa(
      sam.image_encoder,
      blocks_to_patch=[8, 9, 10, 11],
      lsa_version="v3",
      se_mid=16,
      dropout=0.1,
  )
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from lsa_cbam import create_lsa


# ---------------------------------------------------------------------------
# ViT introspection helpers  (unchanged from original)
# ---------------------------------------------------------------------------

def infer_embed_dim(vit) -> int:
    """
    Infer the token/channel dimension from the first ViT block.
    Tries qkv.in_features → attn.embed_dim → norm1.normalized_shape.
    """
    blk0 = vit.blocks[0]
    attn = getattr(blk0, "attn", None)
    if attn is not None:
        qkv = getattr(attn, "qkv", None)
        if qkv is not None and hasattr(qkv, "in_features"):
            return int(qkv.in_features)
        if hasattr(attn, "embed_dim"):
            return int(attn.embed_dim)
    if hasattr(blk0, "norm1") and hasattr(blk0.norm1, "normalized_shape"):
        ns = blk0.norm1.normalized_shape
        if isinstance(ns, (tuple, list)) and len(ns) > 0:
            return int(ns[0])
    raise RuntimeError("Could not infer embed dim from vit blocks.")


def infer_grid_hw(vit) -> Tuple[int, int]:
    """
    Infer the spatial grid (H, W) from pos_embed.
    SAM stores pos_embed as (1, H, W, C); standard ViT as (1, N, C).
    Falls back to (64, 64) which is correct for SAM vit_b/l/h at 1024 input.
    """
    pos = getattr(vit, "pos_embed", None)
    if pos is not None and isinstance(pos, torch.Tensor):
        if pos.ndim == 4:                         # SAM format: (1, H, W, C)
            return pos.shape[1], pos.shape[2]
        elif pos.ndim == 3:                       # standard ViT: (1, N, C)
            N = pos.shape[1]
            s = int(N ** 0.5)
            if s * s == N:
                return s, s
    return 64, 64


# ---------------------------------------------------------------------------
# Block selection
# ---------------------------------------------------------------------------

def resolve_blocks_spec(spec, n_blocks: int) -> Optional[list]:
    """
    Turn a block-selection spec into an explicit list of block indices.

    Accepted forms
    --------------
      None / "" / "auto"   -> None  (caller's default: the last third)
      "last:N" / "N"       -> the last N blocks, e.g. "last:2" on a 12-block
                              encoder gives [10, 11]
      "first:N"            -> the first N blocks
      "8,9,10,11"          -> exactly those indices
      an iterable of ints  -> returned as a sorted list

    "last:0" resolves to an EMPTY list, not None: it means "patch nothing",
    which is the N=0 floor of the block-count ablation and must not be
    silently reinterpreted as the default.  Callers building an LSA variant
    should reject an empty list rather than train a model with no LSA in it.
    """
    if spec is None:
        return None
    if not isinstance(spec, str):
        idx = sorted(int(i) for i in spec)
        _check_range(idx, n_blocks)
        return idx

    s = spec.strip().lower()
    if s in ("", "auto", "default"):
        return None

    for prefix, take in (("last:", "last"), ("first:", "first")):
        if s.startswith(prefix):
            n = int(s[len(prefix):])
            if not 0 <= n <= n_blocks:
                raise ValueError(
                    f"block spec {spec!r} asks for {n} of {n_blocks} blocks"
                )
            return (list(range(n_blocks - n, n_blocks)) if take == "last"
                    else list(range(n)))

    if s.replace(",", " ").split() and all(
            t.lstrip("-").isdigit() for t in s.replace(",", " ").split()):
        toks = s.replace(",", " ").split()
        if len(toks) == 1:                      # bare count -> last N
            return resolve_blocks_spec(f"last:{toks[0]}", n_blocks)
        idx = sorted(int(t) for t in toks)
        _check_range(idx, n_blocks)
        return idx

    raise ValueError(
        f"unparsable block spec {spec!r}; expected 'auto', 'last:N', "
        "'first:N', or a comma-separated index list"
    )


def _check_range(idx, n_blocks: int) -> None:
    bad = [i for i in idx if not 0 <= i < n_blocks]
    if bad:
        raise ValueError(
            f"block indices {bad} out of range for a {n_blocks}-block encoder"
        )


# ---------------------------------------------------------------------------
# ParallelLSAWrapper
# ---------------------------------------------------------------------------

class ParallelLSAWrapper(nn.Module):
    """
    Wrap a single ViT block with a parallel CBAM+Laplacian LSA branch.

    SAM's image encoder passes tensors in (B, H, W, C) spatial layout.
    Standard ViT uses (B, N, C) token layout.  Both are handled here.

    The LSA branch always operates on (B, C, H, W), computes a residual
    delta, then adds it back (gated by a learned scalar) in the original
    layout.  The gate is initialised to -2.0 → sigmoid ≈ 0.12, so the
    LSA contribution starts small and grows as training progresses.

    Parameters
    ----------
    blk       : original frozen ViT block
    embed_dim : channel/token dimension  (C)
    grid_hw   : (H, W) spatial grid used to reshape (B, N, C) ↔ (B, C, H, W)
    lsa       : pre-built LSA module (created by create_lsa in the patch fn)
    gate_mode : "learned" (default) — the scalar above, trained;
                "fixed"            — no gate parameter at all, the residual is
                                     added at full strength from step 0.
                The ablation exists because the cold-start-and-grow schedule is
                a design claim, not a neutral detail.  "fixed" registers no
                `gate` attribute, so the trainer's gate parameter group and the
                alpha logger both skip these blocks rather than reporting a
                constant.
    """

    def __init__(
        self,
        blk:       nn.Module,
        embed_dim: int,
        grid_hw:   Tuple[int, int],
        lsa:       nn.Module,
        gate_mode: str = "learned",
    ):
        super().__init__()
        if gate_mode not in ("learned", "fixed"):
            raise ValueError(
                f"gate_mode must be 'learned' or 'fixed', got {gate_mode!r}"
            )
        self.blk       = blk
        self.grid_hw   = grid_hw
        self.lsa       = lsa
        self.gate_mode = gate_mode
        if gate_mode == "learned":
            self.gate = nn.Parameter(torch.tensor(-2.0))  # sigmoid ≈ 0.12 cold-start

    # ------------------------------------------------------------------

    def __getattr__(self, name: str):
        """
        Fall back to the wrapped block for anything this wrapper does not define.

        Host encoders introspect their blocks, not just call them. HQ-SAM's
        ImageEncoderViT.forward reads `blk.window_size` to decide which blocks
        contribute to `interm_embeddings`:

            x = blk(x)
            if blk.window_size == 0:
                interm_embeddings.append(x)

        so an opaque wrapper raises AttributeError there and HQ cannot be
        patched at all. Delegating keeps the wrapper substitutable for the
        block it replaces, which is the contract the patcher already assumes.

        nn.Module.__getattr__ resolves parameters, buffers and submodules and
        raises AttributeError otherwise; only then do we look at the block.
        `_modules` is read out of __dict__ rather than as self.blk, which would
        re-enter this method and recurse if `blk` were ever missing (during
        unpickling, say, before __init__ has run).
        """
        try:
            return super().__getattr__(name)
        except AttributeError:
            blk = self.__dict__.get("_modules", {}).get("blk")
            if blk is not None:
                try:
                    return getattr(blk, name)
                except AttributeError:
                    pass
            raise

    def gate_scale(self):
        """Residual scale: sigmoid(gate) when learned, 1.0 when ablated."""
        return torch.sigmoid(self.gate) if self.gate_mode == "learned" else 1.0

    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # ── SAM path: (B, H, W, C) ────────────────────────────────────────
        if x.ndim == 4:
            B, H, W, C = x.shape

            x_blk = self.blk(x)                            # (B, H, W, C)

            feat  = x_blk.permute(0, 3, 1, 2)             # (B, C, H, W)
            delta = self.lsa(feat)                         # (B, C, H, W)  residual

            delta_spatial = delta.permute(0, 2, 3, 1)     # (B, H, W, C)
            return x_blk + self.gate_scale() * delta_spatial

        # ── Standard ViT path: (B, N, C) ──────────────────────────────────
        elif x.ndim == 3:
            B, N, C = x.shape
            H, W = self.grid_hw
            if H * W != N:
                s = int(N ** 0.5)
                if s * s != N:
                    # Cannot reshape safely — skip LSA for this token count
                    return self.blk(x)
                H = W = s

            x_blk = self.blk(x)                                        # (B, N, C)

            feat         = x_blk.transpose(1, 2).reshape(B, C, H, W)  # (B, C, H, W)
            delta        = self.lsa(feat)                               # (B, C, H, W)
            delta_tokens = delta.flatten(2).transpose(1, 2)            # (B, N, C)
            return x_blk + self.gate_scale() * delta_tokens

        # ── Unexpected shape — pass through unchanged ──────────────────────
        else:
            return self.blk(x)


# ---------------------------------------------------------------------------
# Public patch function
# ---------------------------------------------------------------------------

def patch_sam_image_encoder_with_lsa(
    sam_image_encoder,
    blocks_to_patch: Optional[Sequence[int]] = None,
    lsa_version:     str                     = "v1",
    gate_mode:       str                     = "learned",
    **lsa_kwargs:    Any,
) -> Any:
    """
    Replace selected ViT blocks inside SAM's image encoder with
    ParallelLSAWrapper instances, each carrying its own CBAM LSA module.

    By default patches the last third of encoder blocks
    (e.g. vit_b has 12 blocks → patches [8, 9, 10, 11]).

    Parameters
    ----------
    sam_image_encoder : SAM ImageEncoderViT
    blocks_to_patch   : explicit list of block indices, or None for auto
                        (last third of all blocks).
    lsa_version       : "v1" | "v2" | "v3"  — CBAM LSA variant to build.
    gate_mode         : "learned" | "fixed" — see ParallelLSAWrapper.
    **lsa_kwargs      : constructor kwargs forwarded to create_lsa().
                        Valid keys per version:
                          v1 / v2 — bottleneck (int), se_mid (int)
                          v3      — se_mid (int), dropout (float)
                          all     — ablate (gates to leave unbuilt)
                        Unknown keys are silently ignored by create_lsa.

    Returns
    -------
    sam_image_encoder  (mutated in-place)

    Notes
    -----
    The 'version' key must NOT be present in lsa_kwargs — it is passed as
    the dedicated lsa_version argument.  The train script enforces this by
    calling  lsa_kwargs.copy() + pop("version")  before invoking this fn.
    """
    vit = sam_image_encoder
    if not hasattr(vit, "blocks"):
        raise ValueError("Expected a ViT-like image encoder with `blocks`.")
    L = len(vit.blocks)
    if L == 0:
        raise ValueError("No blocks found in image encoder.")

    # Auto-select last third
    if blocks_to_patch is None:
        start = L - (L // 3)
        blocks_to_patch = list(range(start, L))

    embed_dim = infer_embed_dim(vit)
    grid_hw   = infer_grid_hw(vit)

    print(
        f"[lsa_patch] version={lsa_version}  embed_dim={embed_dim}  "
        f"grid_hw={grid_hw}  gate_mode={gate_mode}  "
        f"patching {len(list(blocks_to_patch))}/{L} blocks "
        f"{list(blocks_to_patch)}  kwargs={lsa_kwargs}"
    )

    for i in blocks_to_patch:
        blk = vit.blocks[i]

        # Skip blocks that have already been wrapped (idempotent patching)
        if isinstance(blk, ParallelLSAWrapper):
            print(f"[lsa_patch]   block {i} already wrapped — skipping")
            continue

        if not hasattr(blk, "attn"):
            print(f"[lsa_patch]   block {i} has no attn — skipping")
            continue

        # Build a fresh LSA module for this block
        lsa_module = create_lsa(
            version=lsa_version,
            in_ch=embed_dim,
            **lsa_kwargs,
        )

        vit.blocks[i] = ParallelLSAWrapper(
            blk=blk,
            embed_dim=embed_dim,
            grid_hw=grid_hw,
            lsa=lsa_module,
            gate_mode=gate_mode,
        )

    return sam_image_encoder