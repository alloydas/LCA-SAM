"""
visualize_gradcam.py
====================
For each instance in the COCO val set, produce a 4-panel figure:

  ┌─────────────────┬─────────────────┬─────────────────┬─────────────────┐
  │  Baseline       │  LCA-V3         │  Difference     │  IoU scores     │
  │  GradCAM        │  GradCAM        │  (LCA − Base)   │  + GT mask      │
  │  + bbox         │  + bbox         │  diverging      │  text card      │
  └─────────────────┴─────────────────┴─────────────────┴─────────────────┘

GradCAM is computed w.r.t. the mask decoder score, using the GT bounding box
from the COCO annotation as the SAM prompt — so both models receive identical
prompts and the comparison is fair.

Usage
-----
  python visualize_gradcam.py \\
      --out_root   /path/to/coco_severity_full \\
      --sam_ckpt   /path/to/sam_vit_b_01ec64.pth \\
      --lsa_ckpt   ./trained_model/lca_v3/sam_lsa_best.pth \\
      --out_dir    ./viz/gradcam \\
      --max_images 50 \\
      --min_area   1.0

  # Compare decoder-only baseline:
  python visualize_gradcam.py \\
      --out_root   ... \\
      --sam_ckpt   ... \\
      --lsa_ckpt   ... \\
      --baseline_ckpt ./trained_model/baseline_decoder/baseline_decoder_best.pth \\
      --out_dir    ./viz/gradcam_decoder
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

CUR = Path(__file__).resolve().parent
sys.path.append(str(CUR))

from segment_anything import sam_model_registry
from sam_lsa_patch import patch_sam_image_encoder_with_lsa


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _model_key(path: str) -> str:
    n = Path(path).stem.lower()
    return "vit_l" if "vit_l" in n else ("vit_h" if "vit_h" in n else "vit_b")


def load_zero_shot_sam(sam_ckpt: str, device: torch.device):
    key = _model_key(sam_ckpt)
    sam = sam_model_registry[key](checkpoint=sam_ckpt)
    sam.to(device).eval()
    print(f"[load] zero-shot SAM ({key})")
    return sam, key


def load_decoder_sam(baseline_ckpt: str, sam_ckpt: str, device: torch.device):
    blob      = torch.load(baseline_ckpt, map_location="cpu")
    key       = blob.get("args", {}).get("model", None) or _model_key(sam_ckpt)
    sam       = sam_model_registry[key](checkpoint=sam_ckpt)
    sam.load_state_dict(blob["sam_state"], strict=False)
    sam.to(device).eval()
    print(f"[load] decoder-only baseline ({key})  epoch={blob.get('epoch','?')}")
    return sam, key


def load_lca_sam(lsa_ckpt: str, sam_ckpt: str, device: torch.device):
    blob       = torch.load(lsa_ckpt, map_location="cpu")
    lsa_kwargs = blob.get("lsa_kwargs", {})
    key        = _model_key(sam_ckpt)
    sam        = sam_model_registry[key](checkpoint=sam_ckpt)
    kw = {k: v for k, v in lsa_kwargs.items() if k not in ("version", "bottleneck")}
    kw.setdefault("se_mid", 16)
    kw.setdefault("dropout", 0.0)
    patch_sam_image_encoder_with_lsa(sam.image_encoder, lsa_version="v3", **kw)
    sam.load_state_dict(blob["sam_state"], strict=False)
    sam.to(device).eval()
    print(f"[load] LCA-V3 ({key})  epoch={blob.get('epoch','?')}  "
          f"best_iou={blob.get('best_iou', float('nan')):.4f}")
    return sam, key


# ---------------------------------------------------------------------------
# Image / mask helpers
# ---------------------------------------------------------------------------

def load_rgb(path: str) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def poly_to_mask(segmentation: list, H: int, W: int) -> np.ndarray:
    mask = np.zeros((H, W), dtype=np.uint8)
    for poly in segmentation:
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask.astype(np.float32)


def preprocess(img_rgb: np.ndarray, img_size: int, device: torch.device) -> torch.Tensor:
    """SAM-normalised (1, 3, img_size, img_size) tensor."""
    t = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
    H, W  = t.shape[1:]
    scale = img_size / max(H, W)
    nh, nw = int(round(H * scale)), int(round(W * scale))
    t = F.interpolate(t.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False)
    t = F.pad(t, (0, img_size - nw, 0, img_size - nh))
    mean = torch.tensor([123.675, 116.28, 103.53], device=device).view(1,3,1,1) / 255.0
    std  = torch.tensor([ 58.395,  57.12,  57.375], device=device).view(1,3,1,1) / 255.0
    t    = t.to(device)
    return (t - mean) / std


def scale_box_to_img_size(bbox_xywh: list, orig_H: int, orig_W: int,
                           img_size: int) -> torch.Tensor:
    """
    Scale a COCO [x, y, w, h] bbox from original image coords to SAM's
    img_size coordinate space (with letterbox padding preserved).
    Returns (1, 4) tensor in [x1, y1, x2, y2] format.
    """
    x, y, w, h = bbox_xywh
    scale = img_size / max(orig_H, orig_W)
    x1 = x * scale
    y1 = y * scale
    x2 = (x + w) * scale
    y2 = (y + h) * scale
    return torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32)


# ---------------------------------------------------------------------------
# GradCAM
# ---------------------------------------------------------------------------

def gradcam(sam, img_tensor: torch.Tensor,
            box_xyxy: torch.Tensor,          # (1,4) in img_size coords
            gt_mask_256: torch.Tensor,       # (256,256) float
            out_hw: Tuple[int,int],
            orig_hw: Tuple[int,int] = (1024, 1024),
            ) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute GradCAM of the mask decoder score w.r.t. the neck feature map,
    prompted by the GT bounding box.

    Returns:
        cam        — (H, W) float32 heatmap in [0, 1]
        pred_mask  — (H, W) float32 binary mask at out_hw resolution
        iou        — float IoU vs GT
    """
    device   = img_tensor.device
    img_size = sam.image_encoder.img_size

    # ── forward pass ─────────────────────────────────────────────────────────
    with torch.no_grad():
        feat = sam.image_encoder(img_tensor)      # (1, 256, H_f, W_f)

    feat_grad = feat.clone().detach().requires_grad_(True)

    # box prompt in img_size space
    box = box_xyxy.to(device)
    sparse, dense = sam.prompt_encoder(points=None, boxes=box, masks=None)

    # interpolate PE to match feat spatial size if needed
    pe = sam.prompt_encoder.get_dense_pe()
    if pe.shape[-2:] != feat_grad.shape[-2:]:
        pe = F.interpolate(pe, size=feat_grad.shape[-2:],
                           mode="bilinear", align_corners=False)

    logits, iou_pred = sam.mask_decoder(
        image_embeddings=feat_grad,
        image_pe=pe,
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=False,
    )

    score = iou_pred.sum()
    score.backward()

    g = feat_grad.grad                           # (1, 256, H_f, W_f)
    if g is None:
        g = torch.zeros_like(feat_grad)

    # GradCAM: weight channels by mean gradient, ReLU
    weights = g.mean(dim=(2, 3), keepdim=True)
    cam     = F.relu((weights * feat_grad.detach()).sum(dim=1))[0]  # (H_f, W_f)
    cam_np  = cam.cpu().numpy()                    # (H_f, W_f)
    # Crop letterbox padding before resize so heatmap aligns with image
    orig_H_c, orig_W_c = orig_hw
    H_f, W_f = cam_np.shape
    long_side = max(orig_H_c, orig_W_c)
    crop_h    = max(1, int(round(H_f * orig_H_c / long_side)))
    crop_w    = max(1, int(round(W_f * orig_W_c / long_side)))
    cam_np    = cam_np[:crop_h, :crop_w]
    cam_np    = cv2.resize(cam_np, (out_hw[1], out_hw[0]),
                           interpolation=cv2.INTER_LINEAR)
    cam_np    = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)

    # ── predicted mask ────────────────────────────────────────────────────────
    with torch.no_grad():
        pred = torch.sigmoid(
            F.interpolate(logits, size=(256, 256),
                          mode="bilinear", align_corners=False)[0, 0]
        )

    iou = float(
        ((pred > 0.5) & (gt_mask_256 > 0.5)).sum() /
        (((pred > 0.5) | (gt_mask_256 > 0.5)).sum() + 1e-6)
    )

    pred_np = cv2.resize(pred.cpu().numpy(),
                         (out_hw[1], out_hw[0]),
                         interpolation=cv2.INTER_LINEAR)

    return cam_np.astype(np.float32), pred_np.astype(np.float32), iou


# ---------------------------------------------------------------------------
# Overlay helper
# ---------------------------------------------------------------------------

def overlay(img_rgb: np.ndarray, heatmap: np.ndarray,
            alpha: float = 0.55) -> np.ndarray:
    """Blend inferno heatmap onto uint8 RGB image."""
    import matplotlib.cm as cm
    heat = (cm.inferno(heatmap)[:, :, :3] * 255).astype(np.uint8)
    img  = cv2.resize(img_rgb, (heatmap.shape[1], heatmap.shape[0]))
    return (img * (1 - alpha) + heat * alpha).astype(np.uint8)


def draw_bbox_on_ax(ax, bbox_xywh_disp: list, color: str = "#00ff99",
                    lw: float = 2.0) -> None:
    """Draw dashed bounding box on a matplotlib axis."""
    x, y, w, h = bbox_xywh_disp
    ax.add_patch(plt.Rectangle(
        (x, y), w, h,
        linewidth=lw, edgecolor=color, facecolor="none", linestyle="--"
    ))


# ---------------------------------------------------------------------------
# Helper: build mask-overlaid image
# ---------------------------------------------------------------------------

def build_mask_overlay(img_rgb: np.ndarray,
                       pred_mask: np.ndarray,
                       gt_mask:   np.ndarray,
                       bbox_disp: list) -> np.ndarray:
    """
    Overlay predicted mask (cyan fill) + GT contour (white) + dashed bbox.
    Returns uint8 RGB.
    """
    H, W = img_rgb.shape[:2]
    pred_mask = cv2.resize(pred_mask, (W, H), interpolation=cv2.INTER_NEAREST)
    gt_mask   = cv2.resize(gt_mask,   (W, H), interpolation=cv2.INTER_NEAREST)

    out = img_rgb.copy().astype(np.float32)
    fill = np.zeros_like(out)
    fill[pred_mask > 0.5] = [0, 210, 255]
    out = np.where(pred_mask[..., None] > 0.5, out * 0.45 + fill * 0.55, out)

    out_u8 = out.astype(np.uint8)
    contours, _ = cv2.findContours(
        (gt_mask > 0.5).astype(np.uint8),
        cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out_u8, contours, -1, (255, 255, 255), 2)

    x, y, w, h = [int(v) for v in bbox_disp]
    for i in range(0, w, 8):
        if i % 16 < 8:
            cv2.line(out_u8, (x+i, y),   (min(x+i+7, x+w), y),   (0,255,100), 2)
            cv2.line(out_u8, (x+i, y+h), (min(x+i+7, x+w), y+h), (0,255,100), 2)
    for i in range(0, h, 8):
        if i % 16 < 8:
            cv2.line(out_u8, (x,   y+i), (x,   min(y+i+7, y+h)), (0,255,100), 2)
            cv2.line(out_u8, (x+w, y+i), (x+w, min(y+i+7, y+h)), (0,255,100), 2)

    return out_u8


# ---------------------------------------------------------------------------
# Single figure: 3-panel GradCAM comparison
# ---------------------------------------------------------------------------

def render_instance(
    img_rgb:        np.ndarray,
    base_cam:       np.ndarray,
    lca_cam:        np.ndarray,
    base_pred:      np.ndarray,
    lca_pred:       np.ndarray,
    gt_mask_disp:   np.ndarray,
    bbox_disp:      list,
    base_iou:       float,
    lca_iou:        float,
    baseline_label: str = "Baseline",
    title:          str = "",
    save_path:      Optional[Path] = None,
    dpi:            int = 160,
) -> plt.Figure:
    """
    Panel 0 — Baseline GradCAM + predicted mask (cyan) + GT contour (white) + IoU
    Panel 1 — LCA-V3   GradCAM + predicted mask (cyan) + GT contour (white) + IoU
    Panel 2 — Difference map (LCA − Baseline) + ΔIoU
    """
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    diff  = np.clip(lca_cam.astype(np.float64) - base_cam.astype(np.float64),
                    -1, 1).astype(np.float32)
    delta     = lca_iou - base_iou
    delta_col = "#44ff88" if delta >= 0 else "#ff4444"

    fig, axes = plt.subplots(1, 3, figsize=(18, 6),
                              gridspec_kw={"wspace": 0.06})
    fig.patch.set_facecolor("white")

    def _iou_badge(ax, iou: float, color: str) -> None:
        ax.text(0.02, 0.03, f"IoU = {iou:.3f}",
                transform=ax.transAxes, color=color,
                fontsize=11, fontweight="bold", va="bottom",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.75))

    # Panel 0 — Baseline
    ax = axes[0]
    ax.imshow(overlay(img_rgb, base_cam, 0.55))
    draw_bbox_on_ax(ax, bbox_disp, color="#00ff99")
    _iou_badge(ax, base_iou, "#ff9966")
    ax.set_title(f"{baseline_label}\nGradCAM",
                 color="black", fontsize=11, pad=6, fontweight="bold")
    ax.axis("off")

    # Panel 1 — LCA-V3
    ax = axes[1]
    ax.imshow(overlay(img_rgb, lca_cam, 0.55))
    draw_bbox_on_ax(ax, bbox_disp, color="#00ff99")
    _iou_badge(ax, lca_iou, "#66ccff")
    ax.set_title("LCA\nGradCAM",
                 color="black", fontsize=11, pad=6, fontweight="bold")
    ax.axis("off")

    # Panel 2 — Difference
    ax = axes[2]
    im  = ax.imshow(diff, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="bilinear")
    draw_bbox_on_ax(ax, bbox_disp, color="#ffdd00")
    div = make_axes_locatable(ax)
    cax = div.append_axes("right", size="4%", pad=0.04)
    cb  = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=7, colors="black")
    cb.outline.set_edgecolor("black")
    ax.text(0.02, 0.03, f"ΔIoU = {delta:+.3f}",
            transform=ax.transAxes, color=delta_col,
            fontsize=11, fontweight="bold", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.75))
    ax.set_title("Δ (LCA − Baseline)\nFocus Difference",
                 color="black", fontsize=11, pad=6, fontweight="bold")
    ax.axis("off")

    if title:
        fig.suptitle(title, color="#333333", fontsize=8, y=1.01,
                     fontfamily="monospace")

    plt.tight_layout(pad=0.4)

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"[viz] saved → {save_path}")

    return fig

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--out_root",      type=str, required=True,
                    help="Dataset root with val/ subdir.")
    ap.add_argument("--sam_ckpt",      type=str, required=True)
    ap.add_argument("--lsa_ckpt",      type=str, required=True)
    ap.add_argument("--baseline_ckpt", type=str, default=None,
                    help="Decoder-only checkpoint. If omitted uses zero-shot SAM.")
    ap.add_argument("--out_dir",       type=str, default="./viz/gradcam")
    ap.add_argument("--max_images",    type=int, default=20,
                    help="Top-N instances to save figures for (by ΔIoU).")
    ap.add_argument("--max_scan",      type=int, default=200,
                    help="Stop scanning after this many valid instances are collected.")
    ap.add_argument("--min_area",      type=float, default=1.0,
                    help="Skip instances smaller than this %% of image area.")
    ap.add_argument("--display_size",  type=int, default=512)
    ap.add_argument("--val_split",     type=str, default="val",
                    help="Subfolder name inside out_root (default: val).")
    ap.add_argument("--seed",          type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── load models ───────────────────────────────────────────────────────────
    if args.baseline_ckpt:
        baseline_sam, _ = load_decoder_sam(args.baseline_ckpt, args.sam_ckpt, device)
        baseline_label  = "Decoder-Only"
    else:
        baseline_sam, _ = load_zero_shot_sam(args.sam_ckpt, device)
        baseline_label  = "Zero-Shot SAM"

    lca_sam, _ = load_lca_sam(args.lsa_ckpt, args.sam_ckpt, device)

    img_size = baseline_sam.image_encoder.img_size   # 1024

    # ── load COCO annotations ─────────────────────────────────────────────────
    val_root = Path(args.out_root) / args.val_split
    ann_path = next((val_root / "annotations").glob("*.json"))
    print(f"[data] {ann_path}")
    with open(ann_path) as f:
        ann_data = json.load(f)

    # build lookups
    id_to_img   = {im["id"]: im for im in ann_data["images"]}
    ann_by_img  = {}
    for a in ann_data["annotations"]:
        ann_by_img.setdefault(a["image_id"], []).append(a)
    cat_by_id   = {c["id"]: c["name"] for c in ann_data.get("categories", [])}

    # ── pass 1: collect ALL instances with IoU scores ────────────────────────
    img_ids = list(id_to_img.keys())
    DS      = args.display_size
    records = []   # list of dicts, one per instance

    print(f"[collect] scanning {len(img_ids)} images ...")
    for img_id in img_ids:
        img_meta = id_to_img[img_id]
        anns     = ann_by_img.get(img_id, [])
        if not anns:
            continue

        img_rel  = img_meta["file_name"]
        img_path = val_root / "images" / img_rel
        if not img_path.exists():
            img_path = val_root / img_rel
        if not img_path.exists():
            continue

        try:
            img_rgb = load_rgb(str(img_path))
        except Exception as e:
            print(f"[warn] {img_rel}: {e}")
            continue

        orig_H, orig_W = img_rgb.shape[:2]
        disp_img = cv2.resize(img_rgb, (DS, DS))
        img_t    = preprocess(img_rgb, img_size, device)

        for ann in anns:
            bbox_xywh = ann.get("bbox", None)
            seg       = ann.get("segmentation", [])
            if bbox_xywh is None or not seg:
                continue

            obj_area_pct = (bbox_xywh[2] * bbox_xywh[3]) / (orig_H * orig_W) * 100
            if obj_area_pct < args.min_area:
                continue

            gt_orig    = poly_to_mask(seg, orig_H, orig_W)
            gt_256     = torch.from_numpy(
                cv2.resize(gt_orig, (256, 256), interpolation=cv2.INTER_NEAREST)
            ).float().to(device)
            gt_disp    = cv2.resize(gt_orig, (DS, DS), interpolation=cv2.INTER_NEAREST)
            box_prompt = scale_box_to_img_size(bbox_xywh, orig_H, orig_W, img_size).to(device)

            sx, sy = DS / orig_W, DS / orig_H
            bx, by, bw, bh = bbox_xywh
            bbox_disp = [bx * sx, by * sy, bw * sx, bh * sy]

            try:
                base_cam, base_pred, base_iou = gradcam(
                    baseline_sam, img_t, box_prompt, gt_256, (DS, DS),
                    orig_hw=(orig_H, orig_W))
                lca_cam,  lca_pred,  lca_iou  = gradcam(
                    lca_sam,      img_t, box_prompt, gt_256, (DS, DS),
                    orig_hw=(orig_H, orig_W))
            except Exception as e:
                print(f"[warn] {img_rel} ann {ann['id']}: {e}")
                continue

            records.append(dict(
                disp_img  = disp_img,
                base_cam  = base_cam,
                lca_cam   = lca_cam,
                base_pred = base_pred,
                lca_pred  = lca_pred,
                gt_disp   = gt_disp,
                bbox_disp = bbox_disp,
                base_iou  = base_iou,
                lca_iou   = lca_iou,
                delta_iou = lca_iou - base_iou,
                img_rel   = img_rel,
                img_stem  = img_path.stem,
                ann_id    = ann["id"],
                cat_name  = cat_by_id.get(ann.get("category_id", 0), "object"),
                area_pct  = obj_area_pct,
            ))
            print(f"  [{len(records):4d}] {img_rel}  "
                  f"base={base_iou:.3f}  lca={lca_iou:.3f}  "
                  f"Δ={lca_iou - base_iou:+.3f}")
            if len(records) >= args.max_scan:
                print(f"[collect] max_scan={args.max_scan} reached, stopping.")
                break

        if len(records) >= args.max_scan:
            break
    # ── pass 2: sort by ΔIoU (descending) and save top-N ────────────────────────
    records.sort(key=lambda r: r["delta_iou"], reverse=True)
    top = records[:args.max_images]

    # outer break already handled by inner break + else; ensure we stop
    print(f"\n[select] {len(records)} instances total, "
          f"saving top {len(top)} by ΔIoU")
    if top:
        print(f"         ΔIoU range: {top[0]['delta_iou']:+.3f} → "
              f"{top[-1]['delta_iou']:+.3f}")

    for rank, r in enumerate(top, 1):
        title = (f"Rank {rank}  |  {r['img_rel']}  |  {r['cat_name']}  |  "
                 f"base={r['base_iou']:.3f}  lca={r['lca_iou']:.3f}  "
                 f"Δ={r['delta_iou']:+.3f}  area={r['area_pct']:.1f}%")

        save_path = out_dir / f"rank{rank:03d}_{r['img_stem']}_ann{r['ann_id']}.png"

        fig = render_instance(
            img_rgb        = r["disp_img"],
            base_cam       = r["base_cam"],
            lca_cam        = r["lca_cam"],
            base_pred      = r["base_pred"],
            lca_pred       = r["lca_pred"],
            gt_mask_disp   = r["gt_disp"],
            bbox_disp      = r["bbox_disp"],
            base_iou       = r["base_iou"],
            lca_iou        = r["lca_iou"],
            baseline_label = baseline_label,
            title          = title,
            save_path      = save_path,
        )
        plt.close(fig)

    print(f"\n[done] saved {len(top)} figures → {out_dir}")
if __name__ == "__main__":
    main()