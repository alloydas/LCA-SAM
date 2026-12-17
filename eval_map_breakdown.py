"""
eval_map_breakdown.py
=====================
Evaluate a trained SAM(+LSA) checkpoint and report the full mAP breakdown
that `evaluation_sam.py` collapses to summary numbers.

Axes reported
-------------
  • Per-IoU-threshold AP @ every COCO threshold [0.50, 0.55, ..., 0.95]
  • Clean / variant / average split
  • Per-lighting-tag (derived from the variant filename stem)
  • Per-category-id (when COCO categories are available)

Mathematics
-----------
For 1-to-1 prompted segmentation,  AP@t = (#instances with IoU >= t) / N.
This matches the corrected definition in evaluation_sam.py — see that
file's docstring for why confidence-ranked AP is meaningless here.

Examples
--------
  # Single-GPU
  python eval_map_breakdown.py \\
      --checkpoint ./trained_model/lsa_v3/sam_lsa_best.pth \\
      --out_root  /path/to/dataset --split val \\
      --results_json ./map_breakdown.json \\
      --per_instance_csv ./per_instance.csv

  # Multi-GPU
  torchrun --nproc_per_node=4 eval_map_breakdown.py --checkpoint ...

  # Zero-shot SAM (no checkpoint)
  python eval_map_breakdown.py --variant zero_shot \\
      --out_root /path/to/dataset --model vit_b
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

CUR = Path(__file__).resolve().parent
sys.path.append(str(CUR))

from dataset.build_loader_split import build_pair_loader
from evaluation_sam import (
    COCO_THRESHOLDS,
    compute_iou,
    compute_prompted_ap_at_threshold,
    decode_single,
    encode_image,
    load_model,
    resize_masks_to_256,
    sample_prompt_from_mask,
    setup_ddp,
)


# ---------------------------------------------------------------------------
# Per-instance evaluation loop  (collects raw IoUs + grouping keys)
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_per_instance(
    sam,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
    max_batches: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """
    Run the eval loop and return raw per-instance arrays for downstream
    breakdown.

    Returns
    -------
    dict with arrays of equal length N_instances:
        ious_clean    : [N]  float64
        ious_variant  : [N]  float64
        category_id   : [N]  int64
        lighting_idx  : [N]  int64    (index into 'lighting_tags' list below)
        lighting_tags : list[str]     (vocabulary for lighting_idx)
    """
    sam.eval()
    img_size = sam.image_encoder.img_size

    ious_c: List[float] = []
    ious_v: List[float] = []
    cat_ids: List[int] = []
    light_codes: List[int] = []

    # Lighting-tag vocab grows as we see new variant filename stems
    tag_to_idx: Dict[str, int] = {}

    def _tag_idx(tag: str) -> int:
        idx = tag_to_idx.get(tag)
        if idx is None:
            idx = len(tag_to_idx)
            tag_to_idx[tag] = idx
        return idx

    n_batches = 0
    for bi, batch in enumerate(loader, 1):
        img1 = batch["img1"].to(device).float()
        img2 = batch["img2"].to(device).float()
        masks1_256 = [resize_masks_to_256(m.to(device)) for m in batch["masks1"]]
        labels1 = batch["labels1"]      # list[B] of LongTensor [N_i]
        meta = batch["meta"]            # list[B] of dict
        B = img1.shape[0]

        for b in range(B):
            inst = masks1_256[b]
            N = inst.shape[0]
            if N == 0:
                continue

            tag = Path(str(meta[b].get("v2", "unknown"))).stem
            tag_idx = _tag_idx(tag)
            labs_b = labels1[b]

            with torch.cuda.amp.autocast(enabled=use_amp):
                emb1 = encode_image(sam, img1[b], img_size)
                emb2 = encode_image(sam, img2[b], img_size)

            for n in range(N):
                m = inst[n, 0]
                pt, lab, box = sample_prompt_from_mask(m.cpu())

                with torch.cuda.amp.autocast(enabled=use_amp):
                    pred_c, _ = decode_single(sam, emb1, pt, lab, box)
                    pred_v, _ = decode_single(sam, emb2, pt, lab, box)

                iou_c = compute_iou(torch.sigmoid(pred_c[0, 0]), m)
                iou_v = compute_iou(torch.sigmoid(pred_v[0, 0]), m)

                ious_c.append(iou_c)
                ious_v.append(iou_v)
                cat_ids.append(int(labs_b[n].item()) if n < len(labs_b) else -1)
                light_codes.append(tag_idx)

        n_batches += 1
        if max_batches is not None and n_batches >= max_batches:
            break
        if bi % 20 == 0 and len(ious_c):
            print(f"  batch {bi:04d}  n={len(ious_c)}  "
                  f"running mIoU_clean={np.mean(ious_c):.4f}")

    # vocab list ordered by insertion
    tags_sorted = [t for t, _ in sorted(tag_to_idx.items(), key=lambda kv: kv[1])]

    return {
        "ious_clean":    np.asarray(ious_c, dtype=np.float64),
        "ious_variant":  np.asarray(ious_v, dtype=np.float64),
        "category_id":   np.asarray(cat_ids, dtype=np.int64),
        "lighting_idx":  np.asarray(light_codes, dtype=np.int64),
        "lighting_tags": tags_sorted,
    }


# ---------------------------------------------------------------------------
# DDP gather helpers
# ---------------------------------------------------------------------------

def _all_gather_1d(t: torch.Tensor, world_size: int) -> torch.Tensor:
    """All-gather a 1-D tensor of variable length across ranks → [sum_n]."""
    n_local = torch.tensor([t.numel()], dtype=torch.int64, device=t.device)
    sizes = [torch.zeros(1, dtype=torch.int64, device=t.device)
             for _ in range(world_size)]
    dist.all_gather(sizes, n_local)
    sizes = [int(s.item()) for s in sizes]
    max_n = max(sizes) if sizes else 0
    if max_n == 0:
        return t.new_empty(0)
    pad = torch.zeros(max_n, dtype=t.dtype, device=t.device)
    pad[: t.numel()] = t
    bufs = [torch.zeros(max_n, dtype=t.dtype, device=t.device)
            for _ in range(world_size)]
    dist.all_gather(bufs, pad)
    return torch.cat([b[:n] for b, n in zip(bufs, sizes)])


def gather_results(
    local: Dict[str, np.ndarray],
    device: torch.device,
    world_size: int,
) -> Dict[str, np.ndarray]:
    """Gather per-instance arrays across ranks. Lighting vocab is unioned."""
    if world_size == 1 or not dist.is_initialized():
        return local

    # Gather numeric arrays
    out: Dict[str, np.ndarray] = {}
    for k in ("ious_clean", "ious_variant", "category_id"):
        t = torch.as_tensor(local[k], device=device)
        out[k] = _all_gather_1d(t, world_size).cpu().numpy()

    # Reconcile lighting vocab: each rank sends its own list of tags via a
    # round trip through all_gather_object, then we remap local indices to
    # the union vocab.
    obj_list: List[List[str]] = [None] * world_size  # type: ignore
    dist.all_gather_object(obj_list, local["lighting_tags"])

    union_tags: List[str] = []
    seen = {}
    for rank_tags in obj_list:
        for t in rank_tags:
            if t not in seen:
                seen[t] = len(union_tags)
                union_tags.append(t)

    # Remap each rank's local lighting_idx into union space, then gather
    local_remap = np.asarray(
        [seen[local["lighting_tags"][i]] for i in local["lighting_idx"]],
        dtype=np.int64,
    ) if len(local["lighting_idx"]) else np.zeros(0, dtype=np.int64)
    t = torch.as_tensor(local_remap, device=device)
    out["lighting_idx"] = _all_gather_1d(t, world_size).cpu().numpy()
    out["lighting_tags"] = union_tags
    return out


# ---------------------------------------------------------------------------
# Breakdown computation
# ---------------------------------------------------------------------------

def map_summary(ious: np.ndarray) -> Dict[str, float]:
    """Return mIoU plus per-threshold AP and the COCO-mean mAP."""
    if len(ious) == 0:
        d = {"mIoU": 0.0, "mAP": 0.0, "n": 0}
        d.update({f"AP_{int(t * 100):02d}": 0.0 for t in COCO_THRESHOLDS})
        return d
    aps = {f"AP_{int(t * 100):02d}":
           compute_prompted_ap_at_threshold(ious, t) for t in COCO_THRESHOLDS}
    return {
        "n":    int(len(ious)),
        "mIoU": float(ious.mean()),
        "mAP":  float(np.mean(list(aps.values()))),
        **aps,
    }


def build_breakdown(res: Dict[str, np.ndarray]) -> Dict[str, dict]:
    c = res["ious_clean"]
    v = res["ious_variant"]
    cat = res["category_id"]
    light = res["lighting_idx"]
    tags = res["lighting_tags"]

    out: Dict[str, dict] = {}

    # Overall
    out["overall"] = {
        "clean":   map_summary(c),
        "variant": map_summary(v),
        "avg":     {k: (map_summary(c)[k] + map_summary(v)[k]) / 2.0
                    if isinstance(map_summary(c)[k], float) else map_summary(c)[k]
                    for k in map_summary(c)},
    }

    # Per lighting tag (variant only — clean is the reference)
    by_light: Dict[str, dict] = {}
    for idx, tag in enumerate(tags):
        sel = (light == idx)
        if sel.sum() == 0:
            continue
        by_light[tag] = {
            "clean":   map_summary(c[sel]),
            "variant": map_summary(v[sel]),
        }
    out["by_lighting"] = by_light

    # Per category id
    by_cat: Dict[str, dict] = {}
    for cid in sorted(np.unique(cat).tolist()):
        sel = (cat == cid)
        if sel.sum() == 0:
            continue
        by_cat[str(int(cid))] = {
            "clean":   map_summary(c[sel]),
            "variant": map_summary(v[sel]),
        }
    out["by_category"] = by_cat

    return out


# ---------------------------------------------------------------------------
# Pretty printing
# ---------------------------------------------------------------------------

def _fmt_row(name: str, m: dict, width: int = 18) -> str:
    cells = [f"{name:<{width}}"]
    cells.append(f"{m['n']:>6}")
    cells.append(f"{m['mIoU']:.4f}")
    cells.append(f"{m['mAP']:.4f}")
    for t in COCO_THRESHOLDS:
        cells.append(f"{m[f'AP_{int(t*100):02d}']:.4f}")
    return "  ".join(cells)


def _header(width: int = 18) -> str:
    cols = [f"{'group':<{width}}", f"{'n':>6}", "mIoU  ", "mAP   "]
    cols += [f"AP@{int(t*100):02d}" for t in COCO_THRESHOLDS]
    return "  ".join(cols)


def print_breakdown(bd: Dict[str, dict]) -> None:
    head = _header()
    sep = "-" * len(head)

    print("\n=== Overall  (clean | variant) ===")
    print(head); print(sep)
    print(_fmt_row("clean",   bd["overall"]["clean"]))
    print(_fmt_row("variant", bd["overall"]["variant"]))

    if bd["by_lighting"]:
        print("\n=== Per lighting tag  (variant only) ===")
        print(head); print(sep)
        for tag, dd in sorted(bd["by_lighting"].items()):
            print(_fmt_row(tag, dd["variant"]))

    if bd["by_category"]:
        print("\n=== Per category id  (variant only, top by support) ===")
        print(head); print(sep)
        # Print up to 30 rows sorted by support
        rows = sorted(bd["by_category"].items(),
                      key=lambda kv: kv[1]["variant"]["n"], reverse=True)[:30]
        for cid, dd in rows:
            print(_fmt_row(f"cat_{cid}", dd["variant"]))


def write_breakdown_csv(bd: Dict[str, dict], path: str) -> None:
    fieldnames = ["axis", "group", "split", "n", "mIoU", "mAP"]
    fieldnames += [f"AP_{int(t*100):02d}" for t in COCO_THRESHOLDS]

    rows = []
    for split in ("clean", "variant"):
        rows.append({"axis": "overall", "group": "all", "split": split,
                     **bd["overall"][split]})
    for tag, dd in bd["by_lighting"].items():
        for split in ("clean", "variant"):
            rows.append({"axis": "lighting", "group": tag, "split": split,
                         **dd[split]})
    for cid, dd in bd["by_category"].items():
        for split in ("clean", "variant"):
            rows.append({"axis": "category", "group": cid, "split": split,
                         **dd[split]})

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Per-threshold mAP breakdown for a saved SAM(+LSA) checkpoint.",
    )
    ap.add_argument("--checkpoint", type=str, default=None,
                    help="Saved .pth from training. Omit for zero-shot.")
    ap.add_argument("--out_root",   type=str, required=True,
                    help="Dataset root containing train/, val/, test/.")
    ap.add_argument("--split",      type=str, default="val",
                    choices=["train", "val", "test"])
    ap.add_argument("--model",      type=str, default="vit_b",
                    choices=["vit_b", "vit_l", "vit_h"])
    ap.add_argument("--ckpt_dir",   type=str,
                    default="./segment-anything/pretrained_checkpoint/",
                    help="Dir with SAM pretrained weights (auto-download).")
    ap.add_argument("--variant",    type=str, default="lsa_plus_decoder",
                    help="Used only when --checkpoint is None.")
    ap.add_argument("--size",        type=int, default=512)
    ap.add_argument("--batch_size",  type=int, default=8)
    ap.add_argument("--workers",     type=int, default=8)
    ap.add_argument("--max_batches", type=int, default=None)
    ap.add_argument("--max_scenes",  type=int, default=None)
    ap.add_argument("--no_amp",      action="store_true")
    ap.add_argument("--seed",        type=int, default=42)

    ap.add_argument("--results_json",     type=str, default="map_breakdown.json")
    ap.add_argument("--breakdown_csv",    type=str, default=None,
                    help="Optional CSV with full per-axis breakdown.")
    ap.add_argument("--per_instance_csv", type=str, default=None,
                    help="Optional CSV with one row per prompted instance "
                         "(for downstream analysis).")
    args = ap.parse_args()

    rank, local_rank, world_size, device = setup_ddp()
    is_main = (rank == 0)

    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    use_amp = (not args.no_amp) and torch.cuda.is_available()

    sam = load_model(args, device)
    if world_size > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        sam = DDP(sam, device_ids=[local_rank], find_unused_parameters=True)
        sam_module = sam.module
    else:
        sam_module = sam

    data_root = Path(args.out_root) / args.split
    ann_file = next((data_root / "annotations").glob("*.json")).as_posix()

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
            base_loader.dataset, num_replicas=world_size, rank=rank, shuffle=False,
        )
        loader = DataLoader(
            base_loader.dataset, batch_size=args.batch_size,
            sampler=sampler, num_workers=args.workers,
            collate_fn=base_loader.collate_fn, pin_memory=True,
        )
    else:
        loader = base_loader

    if is_main:
        print(f"[eval] split={args.split}  scenes={len(base_loader.dataset)}  "
              f"GPUs={world_size}  AMP={use_amp}")

    local = collect_per_instance(
        sam_module, loader, device,
        use_amp=use_amp, max_batches=args.max_batches,
    )

    res = gather_results(local, device, world_size)

    if not is_main:
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
        return

    bd = build_breakdown(res)
    print_breakdown(bd)

    Path(args.results_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.results_json, "w") as f:
        json.dump({
            "checkpoint": args.checkpoint,
            "split": args.split,
            "model": args.model,
            "n_instances": int(len(res["ious_clean"])),
            "thresholds": [round(float(t), 2) for t in COCO_THRESHOLDS],
            "breakdown": bd,
        }, f, indent=2)
    print(f"\n[ok] wrote {args.results_json}")

    if args.breakdown_csv:
        write_breakdown_csv(bd, args.breakdown_csv)
        print(f"[ok] wrote {args.breakdown_csv}")

    if args.per_instance_csv:
        with open(args.per_instance_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "iou_clean", "iou_variant",
                        "category_id", "lighting_tag"])
            tags = res["lighting_tags"]
            for i in range(len(res["ious_clean"])):
                w.writerow([
                    i,
                    f"{res['ious_clean'][i]:.6f}",
                    f"{res['ious_variant'][i]:.6f}",
                    int(res["category_id"][i]),
                    tags[res["lighting_idx"][i]] if tags else "",
                ])
        print(f"[ok] wrote {args.per_instance_csv}")

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
