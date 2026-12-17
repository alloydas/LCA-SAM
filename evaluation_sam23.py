#!/usr/bin/env python
"""
evaluation_sam23.py
===================
Evaluation of SAM 2.1 / SAM 3 on the paired lighting splits, using the *same*
protocol as evaluation_sam.py so the numbers sit in one table with the SAM and
HQ-SAM rows.

    # released weights (zero-shot)
    python evaluation_sam23.py --model sam3 --out_root <dataset> --split val \
        --results_json eval_results/zeroshot_sam3_voc.json

    # a train_sam3_lsa.py checkpoint, on a fixed-severity test split
    python evaluation_sam23.py \
        --checkpoint trained_model/sam3_v1_lsa_only_voc_s42/sam3_lsa_best.pth \
        --out_root <dataset> --split test/sev2 \
        --results_json eval_results/sam3/voc_sev2_lsa_only_s42.json

How comparability is guaranteed
-------------------------------
evaluate() from evaluation_sam.py is reused verbatim — same prompt sampling,
same negative-corner trick, same IoU at 256x256, same prompted-mAP definition
(AP@t = fraction of instances with IoU >= t, no confidence ranking).  Only the
two model-facing functions it calls, encode_image() and decode_single(), are
swapped for the SAM 2 / SAM 3 versions in sam23_adapter.py.  That swap is done
by rebinding those names on the evaluation_sam module below: evaluate() looks
them up as module globals at call time, so rebinding is what makes the reuse
possible without duplicating the metric code.

Loading a fine-tuned checkpoint
-------------------------------
train_sam3_lsa.py saves the *full* Sam3TrackerModel state dict alongside the
LSA architecture it was patched with (``patched_blocks``, plus ``lsa_version``
and the arch kwargs inside ``args``).  --checkpoint replays that patch onto a
freshly built Sam3Wrapper before loading, so the two key sets line up exactly.

The load is deliberately STRICT.  A missing or unexpected key aborts the run
instead of quietly leaving released weights in place — that failure mode would
write zero-shot numbers under a fine-tuned filename, and nothing downstream
could tell.  The same reasoning is why evaluation_sam.py auto-detects LSA keys
rather than trusting a --variant flag.

Runs in the `sam23` conda env (torch 2.13 / transformers 5.x), NOT `iclight`.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

import evaluation_sam as E
import sam23_adapter as A
from dataset.build_loader_split import build_pair_loader

# Arch knobs create_lsa() understands, as train_sam3_lsa.py names them in its
# args namespace. `version` is NOT among them — create_lsa takes it separately.
# ck_args key -> patch/create_lsa kwarg. "lsa_ablate" and "gate_mode" must be
# here: an ablated module has a different PARAMETER SET, not just different
# weights, so replaying without them builds the wrong encoder and the strict
# load below aborts every time. Blobs predating these keys simply lack them and
# fall through to the unablated defaults.
LSA_KWARG_MAP = {"lsa_bottleneck": "bottleneck",
                 "lsa_se_mid": "se_mid",
                 "lsa_dropout": "dropout",
                 "lsa_ablate": "ablate",
                 "gate_mode": "gate_mode"}


def load_finetuned(wrapper, ckpt_path: str, device: torch.device) -> dict:
    """
    Replay a train_sam3_lsa.py checkpoint onto a built Sam3Wrapper.

    Returns the provenance fields worth recording in the results JSON.
    """
    from sam3_lsa_patch import patch_sam3_with_lsa

    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ck_args = blob.get("args") or {}
    patched = blob.get("patched_blocks") or []
    variant = ck_args.get("variant", "unknown")
    lsa_version = ck_args.get("lsa_version", "v1")

    if patched:
        lsa_kwargs = {dst: ck_args[src] for src, dst in LSA_KWARG_MAP.items()
                      if ck_args.get(src) is not None}
        got = patch_sam3_with_lsa(wrapper.model, blocks_to_patch=patched,
                                  lsa_version=lsa_version, **lsa_kwargs)
        if list(got) != list(patched):
            raise SystemExit(
                f"!! patch mismatch: checkpoint says {patched}, patcher wrapped "
                f"{got} — the encoder structure changed under the checkpoint.")
    elif variant not in ("decoder_only",):
        print(f"[ckpt] warning: variant={variant} but the blob records no "
              f"patched blocks — loading as a plain fine-tune.")

    missing, unexpected = wrapper.model.load_state_dict(
        blob["model_state"], strict=False)
    if missing or unexpected:
        raise SystemExit(
            f"!! state dict does not match the built model — refusing to "
            f"evaluate released weights under a fine-tuned name.\n"
            f"   missing ({len(missing)}): {list(missing)[:8]}\n"
            f"   unexpected ({len(unexpected)}): {list(unexpected)[:8]}")

    # patch_sam3_with_lsa builds the LSA modules on CPU; move the whole model
    # back and re-assert eval mode (the wrapper's ctor already did both, but
    # the new submodules missed it).
    wrapper.model.to(device).eval()

    n_lsa = sum(p.numel() for n, p in wrapper.model.named_parameters()
                if ".lsa." in n or n.endswith(".gate"))
    print(f"[ckpt] {ckpt_path}\n"
          f"       variant={variant} lsa={lsa_version} "
          f"seed={ck_args.get('seed')} epoch={blob.get('epoch')} "
          f"best_iou={blob.get('best_iou')}\n"
          f"       patched_blocks={patched}  lsa_params={n_lsa:,}")
    return {"checkpoint": str(ckpt_path),
            "variant": variant,
            "lsa_version": lsa_version if patched else None,
            "patched_blocks": patched,
            "train_seed": ck_args.get("seed"),
            "ckpt_epoch": blob.get("epoch"),
            "ckpt_best_iou": blob.get("best_iou")}


def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="SAM 2.1 / SAM 3 evaluation, SAM-comparable protocol.",
    )
    ap.add_argument("--model", type=str, default=None, choices=["sam2", "sam3"],
                    help="Required without --checkpoint; inferred as sam3 with "
                         "one (train_sam3_lsa.py is the only producer).")
    ap.add_argument("--checkpoint", type=str, default=None,
                    help="A train_sam3_lsa.py blob; replays its LSA patch and "
                         "loads its weights instead of evaluating zero-shot.")
    ap.add_argument("--out_root", type=str, required=True)
    # Free-form rather than a choice list: the fixed-severity splits live at
    # test/sev1 .. test/sev3, i.e. a nested path under out_root.
    ap.add_argument("--split", type=str, default="val",
                    help="Split directory under --out_root: train, val, "
                         "test/sev1, test/sev2, test/sev3.")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_batches", type=int, default=None)
    ap.add_argument("--max_scenes", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--results_json", type=str, required=True)
    args = ap.parse_args()

    model_key = args.model or ("sam3" if args.checkpoint else None)
    if model_key is None:
        ap.error("--model is required when evaluating released weights")
    if args.checkpoint and model_key != "sam3":
        ap.error("--checkpoint is only supported for sam3 (train_sam3_lsa.py)")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"[gpu] {torch.cuda.get_device_name(0)}  "
              f"sm_{''.join(map(str, torch.cuda.get_device_capability(0)))}")

    # ---- model ----------------------------------------------------------
    model = A.build(model_key, device)
    provenance = {}
    if args.checkpoint:
        provenance = load_finetuned(model, args.checkpoint, device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[model] {model_key}  parameters={n_par:,}")

    # Rebind the two model-facing hooks; every metric stays evaluation_sam's.
    E.encode_image  = A.encode_image
    E.decode_single = A.decode_single

    # ---- data -----------------------------------------------------------
    data_root = Path(args.out_root) / args.split
    if not data_root.is_dir():
        raise SystemExit(f"!! no split directory at {data_root}")
    try:
        ann_file = next((data_root / "annotations").glob("*.json")).as_posix()
    except StopIteration:
        raise SystemExit(f"!! no annotations JSON under {data_root}/annotations")
    loader = build_pair_loader(
        root=data_root.as_posix(), ann_file=ann_file,
        max_scenes=args.max_scenes, pick_policy="clean_vs_random",
        size=args.size, batch_scenes=args.batch_size,
        workers=args.workers, shuffle=False,
    )
    print(f"[eval] split={args.split}  n_scenes={len(loader.dataset)}")

    # AMP off: these run in fp32 to avoid any dtype mismatch inside the
    # transformers models, and the eval is only a few minutes either way.
    results = E.evaluate(
        model, loader, device,
        world_size=1, use_amp=False,
        max_batches=args.max_batches, desc=f"{model_key}/{args.split}",
    )

    E._print_results(results)

    results["model"]      = model_key
    results["split"]      = args.split
    results["parameters"] = n_par
    results.update(provenance)
    out = Path(args.results_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
