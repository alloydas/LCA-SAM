#!/usr/bin/env python
"""bench_table3.py — computational overhead across all model families.

Two scopes:

  --scope encoder   (default; the original Table 3 protocol)
      image encoder alone, fp16 weights, batch 1 at 1024x1024.
      Rows: base encoder, + LCA at the patcher default (4 blocks), + LCA at
      the tuned config (10 blocks, ablate=cbam) -- see the section below.

  --scope full      (per training arm: base / Dec / LCA / LCA+Dec)
      the whole prompted-segmentation path that evaluation_sam.evaluate()
      times per instance: image encoder -> prompt encoder (1 positive point,
      1 negative corner point, 1 box) -> mask decoder -> best-of-3 mask.
      fp32 weights under fp16 autocast, exactly as `--amp` runs it in
      evaluation_sam.py / version_train_sam_lsa.py.  Every arm is built the
      way training built it (set_trainables_and_build_opt / set_sam3_trainables
      with the tuned config read back from the shipped checkpoints), so the
      TRAINABLE column is the number each arm actually optimised.  Inference
      cost is identical between LCA and LCA+Dec by construction -- the decoder
      is run either way, fine-tuned or frozen -- and the table shows that
      rather than hiding one of the rows.

    python bench_table3.py --family sam  --scope full --mode flops  --device cpu   # iclight, no GPU needed
    python bench_table3.py --family sam  --scope full --mode timing                # iclight, GPU
    python bench_table3.py --family hq   --scope full ...                          # iclight
    python bench_table3.py --family sam3 --scope full ...                          # sam23 env
    python bench_table3.py --family sam2 --scope full ...                          # sam23 env (zero-shot only)
    python bench_table3.py --merge                                                 # JSONs -> table3.md + table3_full.md/.csv

## The parameter count Table 3 reports is not the one the results use

Table 3 gives LCA = 92.17 M against SAM's 89.67 M, i.e. +2.49 M. That is v3 at
**four** blocks with no ablation, which is what `patch_sam_image_encoder_with_lsa`
does when `blocks_to_patch` is left at its default (the last third of vit_b's 12).

Every number in Table 2, and the whole tuned sweep, was produced with
`--lsa_blocks last:10 --lsa_ablate cbam`. Measured from the shipped checkpoints
that is **+5.99 M** over **ten** blocks -- 2.4x the reported overhead:

    v3, 4 blocks, no ablation   (Table 3)      89.67 -> 92.17 M   +2.495 M
    v3, 10 blocks, ablate=cbam  (the runs)     89.67 -> 95.66 M   +5.991 M

Both rows are emitted so the paper can report the configuration it evaluated and
say plainly which one the overhead belongs to.

The tuned config is the same on all three LSA-bearing families (verified by
reading `lsa_kwargs` / `args` back from `trained_model/*_tuned_*` blobs):
v3, se_mid=16, dropout=0.1, bottleneck=8 (unused by v3), ablate=cbam,
gate_mode=learned, last 10 blocks -- [2..11] on vit_b, [22..31] on SAM 3's 32.
The older `sam3_v1_lsa_only_*` cells are a different, pre-tuning sweep (v1,
0.50 M) and are not what Table 2 reports.

## Protocol

Median of `--iters` timed iterations after `--warmup`, batch 1, CUDA-event
timed, one GPU. IQR (25th-75th percentile) is reported alongside, since latency
distributions here are right-skewed and a standard deviation overstates the
spread.  Peak memory is `torch.cuda.max_memory_allocated` over one forward with
only that model resident.

**Latency and memory are hardware-specific.** The paper's numbers are an RTX
4090; this cluster has none, so these are NOT drop-in replacements for that
column -- they are internally consistent across the families on one card,
which is what a cross-model comparison needs. The card is recorded in the JSON.
Parameters and GFLOPs are hardware-independent and directly comparable.

GFLOPs are in fvcore's MAC convention (one multiply-add = 1), the convention of
the published 486.4 for SAM's encoder.  Where fvcore cannot trace (SAM 2.1 /
SAM 3), torch's FlopCounterMode is used and divided by the ratio measured on
the models where both work (1.998 ~ 2.0), printed every run.

**Count FLOPs on the GPU, not with --device cpu, for SAM 2.1 / SAM 3.** On CPU
the torch counter reported 2418.6 GF for SAM 3 and 267.0 for SAM 2.1; the same
code on an A100 gave 2810.1 and 325.7, and only the GPU figures are consistent
with the encoder-only count (a full forward cannot cost less than its encoder).
The CPU attention kernel that transformers dispatches to has no FLOP formula
registered, so its matmuls are silently dropped. SAM / HQ-SAM are unaffected
(fvcore and torch agree on CPU and GPU to 0.1%). --device cpu remains fine for
parameter counts.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import platform
from pathlib import Path
from statistics import median

import numpy as np
import torch
import torch.nn as nn

OUT = Path("eval_results/table3")

# torch-flops : fvcore-flops, measured on the models where both tracers
# work and printed every run so it is auditable rather than assumed.
MAC_FACTOR = 2.0

# The two configurations that matter, for the SAM-family LSA rows.
CONFIGS = {
    "table3_default": dict(blocks_to_patch=[8, 9, 10, 11], se_mid=16, dropout=0.1),
    "tuned":          dict(blocks_to_patch=list(range(2, 12)), se_mid=16,
                           dropout=0.1, ablate="cbam"),
}

# What the tuned sweep trained with, as recorded in the checkpoints' lsa_kwargs.
# Passed whole to set_trainables_and_build_opt (SAM / HQ-SAM) so the arm is
# built by the same code path that trained it.
TUNED_SAM = dict(version="v3", bottleneck=8, se_mid=16, dropout=0.1,
                 ablate="cbam", gate_mode="learned",
                 blocks_to_patch=list(range(2, 12)))
TUNED_SAM3 = dict(lsa_version="v3", blocks_to_patch=list(range(22, 32)),
                  gate_mode="learned", bottleneck=8, se_mid=16, dropout=0.1,
                  ablate="cbam")

# Training arms per family, (short label, --variant).  SAM 2.1 has no LSA
# patcher (Hiera is not a plain ViT), so it is a reference base row only.
ARMS = {
    "sam":  [("zero-shot", "zero_shot"), ("Dec", "decoder_only"),
             ("LCA", "lsa_only"), ("LCA+Dec", "lsa_plus_decoder")],
    "hq":   [("zero-shot", "zero_shot"), ("LCA", "lsa_only"),
             ("LCA+Dec", "lsa_plus_decoder")],
    "sam3": [("zero-shot", "zero_shot"), ("LCA", "lsa_only"),
             ("LCA+Dec", "lsa_plus_decoder")],
    "sam2": [("zero-shot", "zero_shot")],
}
FAMILY_NAME = {"sam": "SAM (vit_b)", "hq": "HQ-SAM (vit_b)",
               "sam3": "SAM 3", "sam2": "SAM 2.1 (hiera-b+)"}

# One prompt, in the 256x256 mask space evaluate() samples prompts in: a
# positive point at the centre and a box; decode_single adds the negative
# corner point itself, exactly as it does per instance in evaluation.
PT256  = torch.tensor([[128.0, 128.0]])
LAB    = torch.tensor([1])
BOX256 = torch.tensor([[64.0, 64.0, 192.0, 192.0]])


def count_flops(module, x):
    """GFLOPs in fvcore's MAC convention, so the numbers stay comparable with
    the published 486.4 for SAM's encoder.

    fvcore cannot trace the SAM 3 vision tower (it returned n/a). torch's
    FlopCounterMode can, but it counts a multiply-add as 2 while fvcore counts
    it as 1, so the two are not interchangeable. Where BOTH work the ratio is
    measured and printed rather than assumed, and the fallback is divided by the
    measured factor -- see `--calibrate`.
    """
    fv = tc = None
    try:
        from fvcore.nn import FlopCountAnalysis
        f = FlopCountAnalysis(module, x)
        f.unsupported_ops_warnings(False); f.uncalled_modules_warnings(False)
        with contextlib.redirect_stderr(io.StringIO()):
            fv = float(f.total()) / 1e9
    except Exception as e:
        print(f"      [flops] fvcore failed: {type(e).__name__}: {str(e)[:100]}")
    try:
        from torch.utils.flop_counter import FlopCounterMode
        m = FlopCounterMode(display=False)
        with contextlib.redirect_stdout(io.StringIO()), m:
            module(x)
        tc = float(m.get_total_flops()) / 1e9
    except Exception as e:
        print(f"      [flops] torch counter failed: {type(e).__name__}: {str(e)[:100]}")
    if fv is not None and tc is not None:
        print(f"      [flops] fvcore {fv:.1f} | torch {tc:.1f} | ratio {tc / fv:.3f}")
        return fv, tc / fv
    if fv is not None:
        return fv, None
    if tc is not None:
        return tc / MAC_FACTOR, None      # MAC convention, calibrated below
    return None, None


@torch.no_grad()
def timed(module, x, warmup, iters, autocast=False):
    """(median_ms, iqr_ms, peak_MB) — CUDA-event timed."""
    ac = (torch.autocast("cuda", dtype=torch.float16) if autocast
          else contextlib.nullcontext())
    with ac:
        for _ in range(warmup):
            module(x)
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); module(x); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b))
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(x.device)
        module(x); torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(x.device) / (1024 ** 2)
    q1, q3 = np.percentile(ts, [25, 75])
    return float(median(ts)), float(q3 - q1), float(peak)


# ---------------------------------------------------------------------------
# scope=encoder  (original Table 3 rows)
# ---------------------------------------------------------------------------

def sam_family(family, size, device):
    """Returns [(label, encoder_module)] for stock SAM or HQ-SAM."""
    if family == "hq":
        from segment_anything_hq import sam_model_registry
        base = "HQ-SAM"
    else:
        from segment_anything import sam_model_registry
        base = "SAM"
    from sam_lsa_patch import patch_sam_image_encoder_with_lsa

    def plain():
        return sam_model_registry["vit_b"](checkpoint=None).image_encoder

    def patched(kw):
        def f():
            s2 = sam_model_registry["vit_b"](checkpoint=None)
            with contextlib.redirect_stdout(io.StringIO()):
                patch_sam_image_encoder_with_lsa(s2.image_encoder, lsa_version="v3", **kw)
            return s2.image_encoder
        return f

    out = [(f"{base} (zero-shot / decoder-only)", plain)]
    for name, kw in CONFIGS.items():
        label = (f"{base} + LCA  [{len(kw['blocks_to_patch'])} blocks"
                 + (f", ablate={kw['ablate']}" if "ablate" in kw else "") + "]")
        out.append((label + ("  <- the runs" if name == "tuned" else "  <- Table 3"),
                    patched(kw)))
    return out


def sam3_native_size(device) -> int:
    """SAM 3's vision tower is built for 1008, not 1024: 1008/14 = 72 patches,
    and a 1024 input produces a 73x73 grid that will not broadcast against the
    72x72 position embedding (RuntimeError: 5329 vs 5184). The wrapper's
    img_side=1024 is only the prompt-scaling reference; the processor resizes to
    1008 before the model sees anything. Benchmarking at anything else measures
    a model that cannot run."""
    import sam23_adapter as A
    w = A.build("sam3", torch.device("cpu"))
    cfg = w.model.config
    return int(getattr(getattr(cfg, "vision_config", cfg), "image_size", 1008))


def sam3_family(size, device):
    """Builders, not built models — see main(). Building both SAM 3 models up
    front left 464 M parameters of the second one resident while the first was
    being measured, which reported the base model at 2870.7 MB against the LCA
    model's 1135.5 MB: the LCA model appearing to use 60% LESS memory than the
    model it wraps. Peak memory is only meaningful with one model on the card."""
    import sam23_adapter as A
    from sam3_lsa_patch import patch_sam3_with_lsa

    def plain():
        return A.build("sam3", torch.device("cpu")).model.vision_encoder

    def patched():
        w = A.build("sam3", torch.device("cpu"))
        with contextlib.redirect_stdout(io.StringIO()):
            patch_sam3_with_lsa(w.model, blocks_to_patch=list(range(22, 32)),
                                lsa_version="v3", se_mid=16, dropout=0.1, ablate="cbam")
        return w.model.vision_encoder

    return [("SAM 3 (zero-shot)", plain),
            ("SAM 3 + LCA  [10 blocks, ablate=cbam]  <- the runs", patched)]


# ---------------------------------------------------------------------------
# scope=full  (encoder + prompt encoder + mask decoder, per training arm)
# ---------------------------------------------------------------------------

class PromptedSAM(nn.Module):
    """evaluation_sam's per-instance path as one module: encode, then
    decode_single with the fixed prompt. Returns the chosen low-res mask."""

    def __init__(self, sam):
        super().__init__()
        self.sam = sam

    def forward(self, x):
        from evaluation_sam import decode_single
        emb = self.sam.image_encoder(x)        # HQ returns (emb, interm)
        # Prompts on the input's device. Not enough for fvcore: decode_single
        # builds further CPU constants (the negative-corner point) that its jit
        # trace rejects as a device mix, so the full scope is counted by torch's
        # FlopCounterMode, calibrated against fvcore on the encoder scope.
        d = x.device
        mask, _ = decode_single(self.sam, emb, PT256.to(d), LAB.to(d), BOX256.to(d))
        return mask


def build_sam_arm(family, variant):
    """Build SAM / HQ-SAM for a training arm exactly as training did."""
    if family == "hq":
        from segment_anything_hq import sam_model_registry
    else:
        from segment_anything import sam_model_registry
    from version_train_sam_lsa import set_trainables_and_build_opt
    sam = sam_model_registry["vit_b"](checkpoint=None)
    with contextlib.redirect_stdout(io.StringIO()):
        set_trainables_and_build_opt(sam, variant, dict(TUNED_SAM))
    sam.hq_token_only = False
    return PromptedSAM(sam)


class PromptedHF(nn.Module):
    """SAM 2.1 / SAM 3 through sam23_adapter's protocol: get_image_embeddings,
    then the prompted forward, then the same best-of-K mask pick."""

    def __init__(self, model, prompts):
        super().__init__()
        self.model = model
        self.prompts = prompts

    def forward(self, pixel_values):
        from sam23_adapter import _best_mask
        emb = self.model.get_image_embeddings(pixel_values)
        out = self.model(input_points=self.prompts.get("input_points"),
                         input_labels=self.prompts.get("input_labels"),
                         input_boxes=self.prompts.get("input_boxes"),
                         image_embeddings=emb, multimask_output=True)
        return _best_mask(out.pred_masks, out.iou_scores)[0]


def build_hf_arm(family, variant, size, device):
    """Returns (module, pixel_values).  Built on CPU, moved by the caller."""
    import sam23_adapter as A
    w = A.build(family, torch.device("cpu"))
    model = w.model
    for p in model.parameters():
        p.requires_grad = False
    if variant != "zero_shot":
        if family != "sam3":
            raise ValueError(f"{family} has no LSA patcher; only zero_shot")
        from sam3_lsa_patch import set_sam3_trainables
        with contextlib.redirect_stdout(io.StringIO()):
            set_sam3_trainables(model, variant, **TUNED_SAM3)
    # Same prompt geometry as the SAM rows, scaled from the 256 mask space.
    img = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
    pix = w.processor(images=img, return_tensors="pt")["pixel_values"]
    pts, labels, box = A._scale_prompts(PT256, LAB, BOX256, (size, size))
    prompts = w.processor(images=None, input_points=[[pts]], input_labels=[[labels]],
                          input_boxes=[[box]], original_sizes=[[size, size]],
                          return_tensors="pt")
    prompts = {k: v.to(device) for k, v in prompts.items()
               if k in ("input_points", "input_labels", "input_boxes")}
    del w.processor
    return PromptedHF(model, prompts), pix


def n_params(mod):
    tot = sum(p.numel() for p in mod.parameters())
    tr = sum(p.numel() for p in mod.parameters() if p.requires_grad)
    return tot / 1e6, tr / 1e6


# ---------------------------------------------------------------------------

METHOD = """
## How these were computed

Everything comes from `bench_table3.py --scope full` (`bench_table3.sbatch`,
`MODE=both`), one family per process, one model resident on the card at a time.

**Models.** Built from the architecture alone (no weights loaded; parameter
counts and FLOPs do not depend on weight values). SAM and HQ-SAM from their
`sam_model_registry["vit_b"]`; SAM 3 is `Sam3TrackerModel` and SAM 2.1 is
`Sam2Model` from transformers, via `sam23_adapter.build`. Each arm is produced by
the function that produced it in training -- `set_trainables_and_build_opt`
(SAM, HQ-SAM) or `set_sam3_trainables` (SAM 3) with the tuned LSA config read
back from the shipped checkpoints' `lsa_kwargs`: v3, `ablate=cbam`, `se_mid=16`,
`dropout=0.1`, learned gate, last 10 blocks ([2..11] of vit_b's 12, [22..31] of
SAM 3's 32). Zero-shot arms are the unmodified model.

**Params total** = `sum(p.numel())` over the whole model: image encoder, prompt
encoder and mask decoder (for SAM 3 / SAM 2.1, everything inside the
transformers module). **Trainable** = the parameters with `requires_grad=True`
after the arm's trainable set was applied, i.e. exactly what AdamW optimised:
LSA modules + gates for LCA; those plus the mask decoder for LCA+Dec; the mask
decoder alone for Dec; nothing for zero-shot.

**Input and prompt.** One random image tensor, batch 1, at the encoder's native
side: 1024 for SAM / HQ-SAM / SAM 2.1, 1008 for SAM 3 (its 14-px patch grid is
72x72; 1024 does not fit). One instance prompt in the 256x256 mask space that
`evaluate()` samples prompts in -- a positive point at (128,128) and a box
(64,64,192,192) -- passed through the same `decode_single` / adapter `decode`
path evaluation uses, which adds the far image corner as a negative point and
takes the best of the three multimask outputs by the IoU head. Image
preprocessing (resize, normalise) is not included in any column.

**GFLOPs** count one forward of that whole path, forward only, batch 1, in the
MAC convention (one multiply-add = 1, as in the paper's 486.4 for SAM's
encoder). The full path is counted with torch's `FlopCounterMode` and divided
by 2.0, its multiply-add convention: fvcore's `FlopCountAnalysis` cannot
jit-trace `decode_single` (it mixes CPU prompt constants with CUDA tensors)
nor the transformers models. The factor is measured, not assumed: on the
encoder scope, where both tracers run, torch/fvcore = 1.998 on every model,
and on CPU fvcore traced the full SAM path at 488.3 against the torch
counter's 487.9. Counted on the GPU: the CPU attention kernel the
transformers models dispatch to has no FLOP formula registered and
under-counts SAM 2.1 / SAM 3 by ~15%.

**Latency** is measured with `torch.no_grad()`, `model.eval()`, fp32 weights
under `torch.autocast("cuda", dtype=float16)` -- the `--amp` setting evaluation
and training run in. 20 warm-up forwards, then 100 forwards each bracketed by
CUDA events with a `torch.cuda.synchronize()` after every one. The column is
the median of those 100 and **IQR** is the 75th minus the 25th percentile;
the distribution is right-skewed so a standard deviation would overstate the
spread. The two host syncs inside the decode (the `.item()` calls that pick
the best mask) are included because evaluation pays them per instance.

**Peak mem** is `torch.cuda.max_memory_allocated` after
`reset_peak_memory_stats`, over one forward with only that model on the card:
fp32 weights, activations, and autocast's fp16 copies. It is allocator-level
peak, not `nvidia-smi` reserved memory, and not a training footprint.

**Hardware / software.** All rows on the same card type (named in the header;
the JSONs record GPU and node). SAM / HQ-SAM run in the `iclight` env (torch
2.5.1 / CUDA 12.1), SAM 2.1 / SAM 3 in `sam23` (torch 2.13 / CUDA 13.0), so the
two groups' latencies also reflect two torch builds. LCA and LCA+Dec share one
architecture: their GFLOPs are identical by construction and the gap in their
latency and memory is run-to-run noise. The paper's latency column is an
RTX 4090; this cluster has none, so these are for cross-model comparison, not
replacements for that column. Parameters and GFLOPs are hardware-independent.
"""


def merge():
    enc, full = {}, {}
    for p in sorted(OUT.glob("*.json")):
        if p.stem.endswith("_cpu"):
            continue
        d = json.loads(p.read_text())
        for r in d["rows"]:
            tgt = full if r.get("scope") == "full" else enc
            k = (r["family"], r["label"])
            tgt.setdefault(k, {}).update({q: v for q, v in r.items() if v is not None})

    def fmt(v, f):
        return (f % v) if isinstance(v, (int, float)) else "n/a"

    rows = list(enc.values())
    w = max(len(r["label"]) for r in rows)
    lines = [f"| {'Model':<{w}} | Params (M) | GFLOPs | Latency med (ms) | IQR (ms) | Mem (MB) |",
             f"|{'-' * (w + 2)}|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['label']:<{w}} | {r['params_m']:.2f} | {fmt(r.get('gflops'), '%.1f')} | "
                     f"{fmt(r.get('latency_med_ms'), '%.2f')} | {fmt(r.get('latency_iqr_ms'), '%.2f')} | "
                     f"{fmt(r.get('peak_mb'), '%.1f')} |")
    (OUT / "table3.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines)); print(f"\nwrote {OUT / 'table3.md'}\n")

    if not full:
        return
    order = ["sam", "hq", "sam2", "sam3"]
    rows = sorted(full.values(), key=lambda r: (order.index(r["family"]), r["arm_idx"]))
    # Only the timed rows name the card: FLOPs and params are hardware-
    # independent and may have been counted on whatever GPU was free.
    gpus = sorted({r["gpu"] for r in rows if r.get("latency_med_ms") is not None})
    hdr = ("| Model | Arm | Variant | Input | Params total (M) | Trainable (M) | GFLOPs | "
           "Latency med (ms) | IQR (ms) | Peak mem (MB) |")
    lines = ["# Table 3, full model — encoder + prompt encoder + mask decoder, per training arm",
             "",
             "One prompted instance (1 positive point, 1 negative corner point, 1 box), batch 1, "
             "fp32 weights under fp16 autocast, as `--amp` evaluates. GFLOPs in the MAC convention "
             "(torch FlopCounterMode / 2.0, calibrated against fvcore at 1.998; see below). Latency = median of the "
             f"timed iterations, IQR = 75th-25th percentile. GPU: {', '.join(gpus) or 'n/a'}.",
             "LCA and LCA+Dec share one architecture, so their inference columns are the same "
             "measurement repeated; only the trainable count differs. SAM 2.1 has no LCA arm.",
             "", hdr, "|" + "---|" * 10]
    csv = ["family,arm,variant,input,params_total_m,trainable_m,gflops,latency_med_ms,latency_iqr_ms,peak_mb,gpu"]
    for r in rows:
        lines.append(f"| {FAMILY_NAME[r['family']]} | {r['arm']} | `{r['variant']}` | {r['size']} | "
                     f"{r['params_m']:.2f} | {r['trainable_m']:.3f} | {fmt(r.get('gflops'), '%.1f')} | "
                     f"{fmt(r.get('latency_med_ms'), '%.2f')} | {fmt(r.get('latency_iqr_ms'), '%.2f')} | "
                     f"{fmt(r.get('peak_mb'), '%.1f')} |")
        csv.append(",".join(str(r.get(k, "")) if r.get(k) is not None else ""
                            for k in ("family", "arm", "variant", "size", "params_m", "trainable_m",
                                      "gflops", "latency_med_ms", "latency_iqr_ms", "peak_mb", "gpu")))
    lines += ["", METHOD.strip()]
    (OUT / "table3_full.md").write_text("\n".join(lines) + "\n")
    (OUT / "table3_full.csv").write_text("\n".join(csv) + "\n")
    print("\n".join(lines)); print(f"\nwrote {OUT / 'table3_full.md'} and .csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--family", choices=["sam", "hq", "sam3", "sam2"])
    ap.add_argument("--scope", choices=["encoder", "full"], default="encoder")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--fp16", action="store_true", default=True,
                    help="encoder scope: .half() weights (the original protocol)")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--mode", choices=["timing", "flops"], default="timing",
                    help="timing = latency+memory, no tracer in the process; "
                         "flops = FLOPs only. They cannot share a pass.")
    ap.add_argument("--device", default="cuda",
                    help="flops mode works on cpu (params/GFLOPs need no GPU)")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if args.merge:
        merge(); return
    if not args.family:
        ap.error("--family is required unless --merge")
    if args.mode == "timing" and args.device != "cuda":
        ap.error("timing needs --device cuda")
    device = torch.device(args.device)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else f"cpu:{platform.node()}"
    print(f"[gpu] {gpu}   scope={args.scope} mode={args.mode} size={args.size}  "
          f"iters={args.iters} warmup={args.warmup}")

    size = args.size
    if args.family == "sam3":
        size = sam3_native_size(device)
        if size != args.size:
            print(f"[size] SAM 3 runs at its native {size}x{size}, not {args.size} "
                  f"— GFLOPs are therefore over {size*size/(args.size*args.size)*100:.1f}% "
                  f"of the pixels the SAM rows see. Not like-for-like; say so.")

    rows = []
    if args.scope == "encoder":
        if args.family == "sam2":
            ap.error("encoder scope has no SAM 2.1 rows; use --scope full")
        mods = sam3_family(size, device) if args.family == "sam3" \
            else sam_family(args.family, size, device)
        x = torch.randn(1, 3, size, size, device=device)
        if args.fp16:
            x = x.half()
        for label, build in mods:
            if device.type == "cuda":
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
            mod = build().to(device).eval()
            if args.fp16:
                mod = mod.half()
            params = sum(p.numel() for p in mod.parameters()) / 1e6
            if args.mode == "flops":
                gf, ratio = count_flops(mod, x)
                med = iqr = peak = None
            else:
                gf = ratio = None
                med, iqr, peak = timed(mod, x, args.warmup, args.iters)
            rows.append({"family": args.family, "scope": "encoder", "label": label,
                         "params_m": params, "flop_ratio": ratio,
                         "gflops": gf, "latency_med_ms": med, "latency_iqr_ms": iqr,
                         "peak_mb": peak, "gpu": gpu, "size": size,
                         "fp16": args.fp16, "iters": args.iters, "warmup": args.warmup})
            print(f"  {label:<52} {params:7.2f} M  "
                  f"{('%.1f' % gf) if gf else '   -':>8} GF  "
                  f"{('%7.2f ms (IQR %.2f)' % (med, iqr)) if med else '':>24}  "
                  f"{('%8.1f MB' % peak) if peak else ''}", flush=True)
            del mod
            if device.type == "cuda":
                torch.cuda.empty_cache()
    else:
        for idx, (arm, variant) in enumerate(ARMS[args.family]):
            if device.type == "cuda":
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
            if args.family in ("sam", "hq"):
                mod = build_sam_arm(args.family, variant)
                x = torch.randn(1, 3, size, size)
            else:
                mod, x = build_hf_arm(args.family, variant, size, device)
            mod = mod.to(device).eval()
            x = x.to(device)
            tot, tr = n_params(mod)
            label = f"{FAMILY_NAME[args.family]} {arm}"
            if args.mode == "flops":
                gf, ratio = count_flops(mod, x)
                med = iqr = peak = None
            else:
                gf = ratio = None
                med, iqr, peak = timed(mod, x, args.warmup, args.iters, autocast=True)
            rows.append({"family": args.family, "scope": "full", "label": label,
                         "arm": arm, "arm_idx": idx, "variant": variant,
                         "params_m": tot, "trainable_m": tr, "flop_ratio": ratio,
                         "gflops": gf, "latency_med_ms": med, "latency_iqr_ms": iqr,
                         "peak_mb": peak, "gpu": gpu, "size": size,
                         "precision": "fp32 weights + fp16 autocast",
                         "iters": args.iters, "warmup": args.warmup})
            print(f"  {label:<28} {variant:<17} total {tot:7.2f} M  trainable {tr:7.3f} M  "
                  f"{('%.1f' % gf) if gf else '   -':>8} GF  "
                  f"{('%7.2f ms (IQR %.2f)' % (med, iqr)) if med else '':>24}  "
                  f"{('%8.1f MB' % peak) if peak else ''}", flush=True)
            del mod, x
            if device.type == "cuda":
                torch.cuda.empty_cache()

    suffix = "" if args.scope == "encoder" else "_full"
    # A CPU run is a smoke test / parameter count, never the table's source
    # (see the docstring on CPU FLOP undercounting): keep it out of the file
    # the merge reads, so a late-finishing CPU run cannot overwrite GPU results.
    if device.type != "cuda":
        suffix += "_cpu"
    p = OUT / f"{args.family}{suffix}_{args.mode}.json"
    p.write_text(json.dumps({"gpu": gpu, "host": platform.node(), "scope": args.scope,
                             "rows": rows}, indent=2))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
