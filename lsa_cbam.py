"""
Lighting Self-Attention (LSA) — CBAM + Laplacian family
=========================================================

All three versions share the same lightweight CBAM + Laplacian design
philosophy.  They differ only in how the three gates are combined and
how the output residual is projected.

Available versions
------------------
  V1  — Sequential gates  (ch → sp → contrast)
        Original CBAM ordering; standard low-rank bottleneck residual.

  V2  — Parallel gates + learnable fusion weights
        All three gates are computed independently then combined via
        learned scalar weights (softmax-normalised).  Lets the network
        discover the optimal gate mix rather than hard-coding order.

  V3  — Parallel gates + depthwise-separable residual
        Same parallel gates as V2, but the residual projection is a
        depthwise 3×3 followed by a full-width pointwise 1×1 instead of
        the low-rank bottleneck.  This BUYS a local receptive field and
        COSTS 16.5× the parameters of V1 — see the breakdown below.

Parameter breakdown  (in_ch=768, bottleneck=8, se_mid=16)
----------------------------------------------------------
  Shared gate cost (all versions)
    to_gray          Conv2d(768,1,1)          :       769
    contrast_gate    Conv2d(1,1,3)            :        10
    ch_mlp           Conv2d×2 (768↔16)        :    24,576
    sp_conv          Conv2d(2,1,7)            :        98
    ────────────────────────────────────────────────────
    gates total                               :    25,453

  V1 extra  down+norm+up                      :    12,304
  V2 extra  gate_mix(3) + down+norm+up        :    12,307
  V3 extra  dw_proj + norm + pw_proj          :   598,272
              dw_proj  Conv2d(768,768,3,g=768):     6,912
              norm     GroupNorm(32,768)      :     1,536
              pw_proj  Conv2d(768,768,1)      :   589,824

  Per-block total
    V1  :   37,757   V2  :   37,760   V3  :  623,725

  × 4 blocks
    V1  :  151,028   V2  :  151,040   V3  :  2,494,900

  Original (4 blocks)  : ~2,330,000
    V1 / V2  →  15× reduction
    V3       →  NO reduction: it is ~7% LARGER than the original.

  V3 IS NOT THE SMALL ONE.  "Depthwise-separable" describes the 3×3, but the
  pointwise 1×1 that follows it is a full 768×768 projection, and that single
  layer is 95% of the block.  V1 and V2 avoid it by projecting through a
  bottleneck of 8.  Read "most param-efficient" in the version list below as
  applying to the *3×3* only; the block as a whole is 16.5× V1.  Counts here
  are checked by the audit at the bottom of this file (python lsa_cbam.py) and
  by make_component_table.py, which prints the same numbers per grid row.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def laplacian_kernel() -> torch.Tensor:
    k = torch.tensor(
        [[0.,  1., 0.],
         [1., -4., 1.],
         [0.,  1., 0.]], dtype=torch.float32
    )
    return k.view(1, 1, 3, 3)


# ---------------------------------------------------------------------------
# Component ablation
# ---------------------------------------------------------------------------

GATE_NAMES = ("channel", "spatial", "laplacian")

_GATE_ALIASES = {
    "ch": "channel", "chan": "channel",
    "sp": "spatial",
    "ct": "laplacian", "contrast": "laplacian", "lap": "laplacian",
}


def normalise_ablate(ablate) -> frozenset:
    """
    Canonicalise an ablation spec into a frozenset of disabled gate names.

    Accepts a string ("no_channel", "channel,spatial", "no_cbam"), an iterable
    of such tokens, or None/"" for "ablate nothing".  A leading "no_" is
    optional so a grid's row tag can be passed straight through, and "cbam"
    expands to {channel, spatial} - the two CBAM gates - leaving the Laplacian
    contrast branch as the only survivor.

    An ablated gate is not merely bypassed: the modules that compute it are
    never constructed, so a row's parameter count reflects what that row
    actually runs.  That also means a checkpoint can only be rebuilt under the
    same spec, which is why the trainer records it in `lsa_kwargs`.
    """
    if ablate is None:
        return frozenset()
    if isinstance(ablate, str):
        items = [t for t in ablate.replace(",", " ").split() if t]
    else:
        items = list(ablate)

    out = set()
    for raw in items:
        tok = str(raw).strip().lower()
        if not tok or tok in ("none", "full"):
            continue
        if tok.startswith("no_"):
            tok = tok[3:]
        if tok == "cbam":
            out.update({"channel", "spatial"})
            continue
        tok = _GATE_ALIASES.get(tok, tok)
        if tok not in GATE_NAMES:
            raise ValueError(
                f"unknown LSA ablation target {raw!r}; expected one of "
                f"{GATE_NAMES} (or 'cbam'), optionally 'no_'-prefixed"
            )
        out.add(tok)
    return frozenset(out)


# ---------------------------------------------------------------------------
# Shared gate mixin  (avoids repeating identical gate code in all 3 classes)
# ---------------------------------------------------------------------------

class _LSAGates(nn.Module):
    """
    Shared CBAM + Laplacian gates used by all three LSA versions.

    Sub-modules
    -----------
    to_gray        : (B, C, H, W) → (B, 1, H, W)   feature surrogate
    contrast_gate  : (B, 1, H, W) → (B, 1, H, W)   sigmoid gate
    ch_mlp         : shared MLP for channel attention
    sp_conv        : 7×7 conv for spatial attention

    `ablate` disables gates by *not building them* (see normalise_ablate).
    The corresponding accessor then returns None and every version's forward
    skips what is missing, so an ablated row costs no parameters for the
    component whose absence it is measuring.
    """

    def __init__(self, in_ch: int, se_mid: int = 16, ablate=()):
        super().__init__()
        self.in_ch  = in_ch
        self.ablate = normalise_ablate(ablate)

        self.use_channel   = "channel"   not in self.ablate
        self.use_spatial   = "spatial"   not in self.ablate
        self.use_laplacian = "laplacian" not in self.ablate

        # -- Laplacian contrast gate --
        if self.use_laplacian:
            self.to_gray = nn.Conv2d(in_ch, 1, kernel_size=1)
            self.register_buffer("lap", laplacian_kernel(), persistent=False)
            self.contrast_gate = nn.Sequential(
                nn.Conv2d(1, 1, kernel_size=3, padding=1),
                nn.Sigmoid(),
            )

        # -- Channel attention (shared MLP, avg + max) --
        if self.use_channel:
            self.ch_pool_avg = nn.AdaptiveAvgPool2d(1)
            self.ch_pool_max = nn.AdaptiveMaxPool2d(1)
            self.ch_mlp = nn.Sequential(
                nn.Conv2d(in_ch, se_mid, kernel_size=1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(se_mid, in_ch, kernel_size=1, bias=False),
            )

        # -- Spatial attention --
        if self.use_spatial:
            self.sp_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    # ---- gate computations ------------------------------------------------

    @property
    def n_active_gates(self) -> int:
        return (int(self.use_channel) + int(self.use_spatial)
                + int(self.use_laplacian))

    def _channel_attn(self, x: torch.Tensor):
        """→ (B, C, 1, 1), or None when ablated"""
        if not self.use_channel:
            return None
        avg_out = self.ch_mlp(self.ch_pool_avg(x))
        max_out = self.ch_mlp(self.ch_pool_max(x))
        return torch.sigmoid(avg_out + max_out)

    def _spatial_attn(self, x: torch.Tensor):
        """→ (B, 1, H, W), or None when ablated"""
        if not self.use_spatial:
            return None
        avg_map = x.mean(dim=1, keepdim=True)
        max_map = x.amax(dim=1, keepdim=True)
        return torch.sigmoid(
            self.sp_conv(torch.cat([avg_map, max_map], dim=1))
        )

    def _contrast_attn(self, x: torch.Tensor):
        """→ (B, 1, H, W), or None when ablated"""
        if not self.use_laplacian:
            return None
        gray     = self.to_gray(x)
        contrast = F.conv2d(gray, self.lap, padding=1)
        c_min    = contrast.amin(dim=(2, 3), keepdim=True)
        c_max    = contrast.amax(dim=(2, 3), keepdim=True)
        contrast = (contrast - c_min) / (c_max - c_min).clamp_min(1e-6)
        return self.contrast_gate(contrast)

    def _active_gates(self, x: torch.Tensor):
        """Surviving gates, in canonical ch / sp / ct order."""
        return [g for g in (self._channel_attn(x),
                            self._spatial_attn(x),
                            self._contrast_attn(x)) if g is not None]

    def extra_repr(self) -> str:
        return f"ablate={sorted(self.ablate) or 'none'}"

    def _init_gate_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.GroupNorm):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias,   0.0)


# ---------------------------------------------------------------------------
# V1  —  Sequential gates  (ch → sp → contrast)
# ---------------------------------------------------------------------------

class LightingSelfAttentionFeature(_LSAGates):
    """
    V1: Sequential CBAM + Laplacian gates.

    Gates are applied in the classical CBAM order
    (channel first, then spatial, then contrast).
    Low-rank bottleneck residual (zero-initialised).

    Input  : (B, C, H, W)
    Output : (B, C, H, W)  residual
    """

    def __init__(self, in_ch: int = 768, bottleneck: int = 8,
                 se_mid: int = 16, ablate=()):
        super().__init__(in_ch=in_ch, se_mid=se_mid, ablate=ablate)
        self.bottleneck = bottleneck

        self.down = nn.Conv2d(in_ch, bottleneck, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(min(bottleneck, 2), bottleneck)
        self.up   = nn.Conv2d(bottleneck, in_ch,  kernel_size=1, bias=False)

        self._init_weights()

    def _init_weights(self) -> None:
        self._init_gate_weights()
        nn.init.constant_(self.up.weight, 0.0)   # residual starts at 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Sequential application: channel → spatial → contrast.
        # Ablated gates drop out; the survivors keep their relative order.
        x_att = x
        for gate_fn in (self._channel_attn, self._spatial_attn,
                        self._contrast_attn):
            g = gate_fn(x_att)
            if g is not None:
                x_att = x_att * g
        return self.up(F.relu(self.norm(self.down(x_att)), inplace=True))


# ---------------------------------------------------------------------------
# V2  —  Parallel gates + learnable fusion weights
# ---------------------------------------------------------------------------

class LightingSelfAttentionFeatureV2(_LSAGates):
    """
    V2: Parallel CBAM + Laplacian gates with learned fusion.

    All three gates are computed from the original x (not sequentially).
    A softmax-normalised learnable weight vector (shape [3]) decides
    the contribution of each gate, letting the network adapt the gate
    mix during training rather than hard-coding the sequential order.

    gate_mix[0] → channel attention weight
    gate_mix[1] → spatial attention weight
    gate_mix[2] → contrast attention weight

    Input  : (B, C, H, W)
    Output : (B, C, H, W)  residual
    """

    def __init__(self, in_ch: int = 768, bottleneck: int = 8,
                 se_mid: int = 16, ablate=()):
        super().__init__(in_ch=in_ch, se_mid=se_mid, ablate=ablate)
        self.bottleneck = bottleneck

        # Learnable gate mixing weights (initialised equally). One entry per
        # SURVIVING gate, so an ablated row neither carries nor trains a
        # weight for a gate it does not compute.
        if self.n_active_gates:
            self.gate_mix = nn.Parameter(torch.ones(self.n_active_gates))

        self.down = nn.Conv2d(in_ch, bottleneck, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(min(bottleneck, 2), bottleneck)
        self.up   = nn.Conv2d(bottleneck, in_ch,  kernel_size=1, bias=False)

        self._init_weights()

    def _init_weights(self) -> None:
        self._init_gate_weights()
        nn.init.constant_(self.up.weight, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # All surviving gates from the same x  →  no sequential dependency
        gates = self._active_gates(x)

        if gates:
            # Soft-weighted combination, renormalised over the survivors
            w = self.gate_mix.softmax(dim=0)     # sums to 1 over active gates
            mix = w[0] * gates[0]
            for i, g in enumerate(gates[1:], start=1):
                mix = mix + w[i] * g
            x_att = x * mix
        else:
            x_att = x

        return self.up(F.relu(self.norm(self.down(x_att)), inplace=True))


# ---------------------------------------------------------------------------
# V3  —  Parallel gates + depthwise-separable residual  (minimal params)
# ---------------------------------------------------------------------------

class LightingSelfAttentionFeatureV3(_LSAGates):
    """
    V3: Parallel gates + depthwise-separable residual projection.

    Identical gate stack to V2 (parallel, equal weight) but the
    residual projection replaces the 1×1 bottleneck with a single
    depthwise Conv2d(in_ch, in_ch, 3×3, groups=in_ch) followed by
    a pointwise 1×1.  This is parameter-comparable but adds a local
    receptive field to the residual while keeping cost low.

    Input  : (B, C, H, W)
    Output : (B, C, H, W)  residual
    """

    def __init__(self, in_ch: int = 768, se_mid: int = 16,
                 dropout: float = 0.0, ablate=()):
        super().__init__(in_ch=in_ch, se_mid=se_mid, ablate=ablate)

        # Depthwise 3×3 + pointwise 1×1  (zero-init on pointwise)
        self.dw_proj = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, padding=1,
            groups=in_ch, bias=False
        )
        self.norm    = nn.GroupNorm(min(in_ch // 16, 32), in_ch)
        self.pw_proj = nn.Conv2d(in_ch, in_ch, kernel_size=1, bias=False)
        self.drop    = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self._init_weights()

    def _init_weights(self) -> None:
        self._init_gate_weights()
        nn.init.constant_(self.pw_proj.weight, 0.0)   # zero-init residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Parallel gates (equal contribution). The gate product is formed
        # first and applied once, so the unablated path is bit-identical to
        # the original  x * (ch * sp * ct).
        gates = self._active_gates(x)
        if gates:
            mix = gates[0]
            for g in gates[1:]:
                mix = mix * g
            x_att = x * mix
        else:
            x_att = x

        # Depthwise-separable residual
        out = self.dw_proj(x_att)
        out = F.relu(self.norm(out), inplace=True)
        out = self.drop(self.pw_proj(out))
        return out


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_lsa(version: str = "v1", in_ch: int = 768, **kwargs):
    """
    Create an LSA module.

    Args
    ----
    version   : "v1" | "v2" | "v3"
    in_ch     : input channel dimension (768 for ViT-B, 1024 for ViT-L)
    **kwargs  : bottleneck, se_mid, dropout  (version-dependent), and
                ablate (all versions) - gates to leave unbuilt, see
                normalise_ablate()

    Returns
    -------
    nn.Module with interface  forward(x: Tensor[B,C,H,W]) → Tensor[B,C,H,W]
    """
    bottleneck = kwargs.get("bottleneck", 8)
    se_mid     = kwargs.get("se_mid",     16)
    dropout    = kwargs.get("dropout",    0.0)
    ablate     = kwargs.get("ablate",     ())

    if version == "v1":
        return LightingSelfAttentionFeature(
            in_ch=in_ch, bottleneck=bottleneck, se_mid=se_mid, ablate=ablate
        )
    elif version == "v2":
        return LightingSelfAttentionFeatureV2(
            in_ch=in_ch, bottleneck=bottleneck, se_mid=se_mid, ablate=ablate
        )
    elif version == "v3":
        return LightingSelfAttentionFeatureV3(
            in_ch=in_ch, se_mid=se_mid, dropout=dropout, ablate=ablate
        )
    else:
        raise ValueError(
            f"Unknown version '{version}'. Choose from 'v1', 'v2', 'v3'."
        )


# ---------------------------------------------------------------------------
# Audit  (python lsa_cbam.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    def _count(m: nn.Module) -> int:
        return sum(p.numel() for p in m.parameters())

    ORIGINAL_4 = 2_330_000

    print("\n══ CBAM+Laplacian LSA  —  version comparison ══════════════════")
    print(f"  {'Component':<28}  {'V1':>8}  {'V2':>8}  {'V3':>8}")
    print(f"  {'─'*56}")

    v1 = LightingSelfAttentionFeature()
    v2 = LightingSelfAttentionFeatureV2()
    v3 = LightingSelfAttentionFeatureV3()

    for name, attr in [
        ("to_gray",         "to_gray"),
        ("contrast_gate",   "contrast_gate"),
        ("ch_mlp (shared)", "ch_mlp"),
        ("sp_conv",         "sp_conv"),
    ]:
        n1 = _count(getattr(v1, attr))
        n2 = _count(getattr(v2, attr))
        n3 = _count(getattr(v3, attr))
        print(f"  {name:<28}  {n1:>8,}  {n2:>8,}  {n3:>8,}")

    print(f"  {'─'*56}")
    t1, t2, t3 = _count(v1), _count(v2), _count(v3)
    print(f"  {'TOTAL per block':<28}  {t1:>8,}  {t2:>8,}  {t3:>8,}")
    print(f"  {'TOTAL × 4 blocks':<28}  {4*t1:>8,}  {4*t2:>8,}  {4*t3:>8,}")
    print(f"\n  Original (4 blocks)  : {ORIGINAL_4:>10,}")
    print(f"  V1 reduction         : {ORIGINAL_4/(4*t1):.1f}×")
    print(f"  V2 reduction         : {ORIGINAL_4/(4*t2):.1f}×")
    print(f"  V3 reduction         : {ORIGINAL_4/(4*t3):.1f}×")

    print("\n══ Forward pass checks ════════════════════════════════════════")
    x = torch.randn(2, 768, 64, 64)
    for label, model in [("V1", v1), ("V2", v2), ("V3", v3)]:
        model.eval()
        with torch.no_grad():
            out = model(x)
        assert out.shape == x.shape, f"{label} shape mismatch: {out.shape}"
        norm_out = out.abs().mean().item()
        print(f"  {label}  output shape: {tuple(out.shape)}  "
              f"mean |output| at init: {norm_out:.2e}  ✓")

    # V2: verify gate_mix starts uniform
    w = v2.gate_mix.softmax(dim=0).tolist()
    print(f"\n  V2 initial gate weights  ch={w[0]:.3f}  sp={w[1]:.3f}  "
          f"ct={w[2]:.3f}  (expect 0.333 each)")
