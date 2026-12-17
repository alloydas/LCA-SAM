import argparse, json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from PIL import Image
import numpy as np
import cv2

def load_coco(ann_path: Path):
    data = json.loads(ann_path.read_text())
    images = {img["id"]: img for img in data.get("images", [])}
    anns_by_img = {}
    for ann in data.get("annotations", []):
        anns_by_img.setdefault(ann["image_id"], []).append(ann)
    cats = {c["id"]: c for c in data.get("categories", [])}
    return images, anns_by_img, cats

def random_color(cid):
    rnd = np.random.RandomState(cid)
    return (float(rnd.rand()), float(rnd.rand()), float(rnd.rand()))

def draw_polys(ax, anns, cats, alpha=0.35, lw=1.5):
    legend = {}
    for ann in anns:
        cid = ann.get("category_id", 1)
        cname = cats.get(cid, {}).get("name", f"cat_{cid}")
        color = random_color(cid)
        seg = ann.get("segmentation", [])
        if isinstance(seg, list) and seg and isinstance(seg[0], list):
            for poly in seg:
                if len(poly) < 6:  
                    continue
                xs, ys = poly[0::2], poly[1::2]
                patch = MplPolygon(list(zip(xs, ys)), closed=True,
                                   facecolor=color+(alpha,), edgecolor=color, linewidth=lw)
                ax.add_patch(patch)
        elif "bbox" in ann:
            x,y,w,h = ann["bbox"]
            patch = MplPolygon([(x,y),(x+w,y),(x+w,y+h),(x,y+h)], closed=True,
                               facecolor=color+(alpha,), edgecolor=color, linewidth=lw)
            ax.add_patch(patch)
        legend.setdefault(cname, color)
    if legend:
        handles=[MplPolygon([[0,0],[1,0],[0,1]], facecolor=c+(0.8,), edgecolor=c, label=n)
                 for n,c in legend.items()]
        ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.8)

def rasterize_union_mask(width, height, anns):

    mask = np.zeros((height, width), dtype=np.uint8)
    for ann in anns:
        seg = ann.get("segmentation", [])
        if isinstance(seg, list) and seg and isinstance(seg[0], list):
            for poly in seg:
                if len(poly) < 6:
                    continue
                pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
                cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
        elif "bbox" in ann:
            x,y,w,h = ann["bbox"]
            x0,y0,x1,y1 = int(x), int(y), int(x+w), int(y+h)
            cv2.rectangle(mask, (x0,y0), (x1,y1), 255, thickness=-1)
    return mask

def main():
    ap = argparse.ArgumentParser(description="Visualize one scene; save overlay + BW mask in CWD.")
    ap.add_argument("--dataset_root", required=True, type=Path)
    ap.add_argument("--split", default="train", choices=["train","val","test"])
    ap.add_argument("--scene", required=True)
    ap.add_argument("--show_variant", action="store_true", help="Also place overlays on the first variant_*")
    # Optional custom output prefix; default is current directory
    ap.add_argument("--out_prefix", type=Path, default=Path.cwd(), help="Output directory or file prefix")
    args = ap.parse_args()

    split_root = args.dataset_root / args.split
    ann_path = split_root / "annotations" / f"instances_{args.split}.json"
    scene_dir = split_root / "images" / args.scene

    print(f"[info] ann:   {ann_path}")
    print(f"[info] scene: {scene_dir}")
    if not ann_path.exists(): raise SystemExit(f"[error] Missing {ann_path}")
    if not scene_dir.exists(): raise SystemExit(f"[error] Missing {scene_dir}")

    images, anns_by_img, cats = load_coco(ann_path)

    # find clean.jpg
    clean_rel = f"images/{args.scene}/clean.jpg"
    clean_id = None
    for iid, img in images.items():
        if img.get("file_name") == clean_rel:
            clean_id = iid; break
    if clean_id is None:
        raise SystemExit(f"[error] clean not listed in COCO: {clean_rel}")

    clean_path = split_root / images[clean_id]["file_name"]
    if not clean_path.exists():
        raise SystemExit(f"[error] clean file missing: {clean_path}")

    clean_anns = anns_by_img.get(clean_id, [])
    print(f"[info] clean id={clean_id}, anns={len(clean_anns)}")
    print(f"[info] categories: {[c['name'] for c in cats.values()]}")

    variant_path = None
    if args.show_variant:
        cand = sorted(scene_dir.glob("variant_*.jpg"))
        if cand:
            variant_path = cand[0]
            print(f"[info] variant: {variant_path.name}")
        else:
            print("[warn] no variant_* found; proceeding with clean only")
            args.show_variant = False

    # ============ overlay figure ============
    cols = 2 if args.show_variant else 1
    fig, axs = plt.subplots(1, cols, figsize=(8*cols, 8))
    if cols == 1: axs = [axs]

    # clean
    clean_img = Image.open(clean_path).convert("RGB")
    axs[0].imshow(clean_img)
    axs[0].set_title(f"{args.scene} — clean.jpg")
    axs[0].axis("off")
    draw_polys(axs[0], clean_anns, cats)

    # variant 
    if args.show_variant and variant_path:
        var_img = Image.open(variant_path).convert("RGB")
        axs[1].imshow(var_img)
        axs[1].set_title(f"{args.scene} — {variant_path.name}")
        axs[1].axis("off")
        draw_polys(axs[1], clean_anns, cats)

    fig.tight_layout()

    out_dir = args.out_prefix if args.out_prefix.is_dir() else args.out_prefix.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    overlay_name = "viz_clean_vs_variant.png" if args.show_variant else "viz_clean.png"
    overlay_path = out_dir / overlay_name
    fig.savefig(overlay_path, dpi=120)
    plt.close(fig)
    print(f"[ok] overlay saved -> {overlay_path}")

    # ============ black & white mask ============
    w, h = clean_img.size
    clean_mask = rasterize_union_mask(w, h, clean_anns)
    clean_mask_path = out_dir / "mask_clean.png"
    Image.fromarray(clean_mask).save(clean_mask_path)
    print(f"[ok] mask saved -> {clean_mask_path}")

    if args.show_variant and variant_path:
        var_mask_path = out_dir / "mask_variant.png"
        Image.fromarray(clean_mask).save(var_mask_path)
        print(f"[ok] mask (variant) saved -> {var_mask_path}")

if __name__ == "__main__":
    main()
