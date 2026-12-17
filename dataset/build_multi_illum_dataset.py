#!/usr/bin/env python3
"""
Build a COCO-like dataset from the Multi-Illumination scenes.

Structure produced:
OUT_ROOT/
  train|val|test/
    images/
      <scene_id>/
        clean.jpg              # from thumb.jpg
        variant_dir_0.jpg
        variant_dir_1.jpg
        ...
    annotations/
      instances_<split>.json   # COCO; annotations ONLY for clean.jpg per scene

      
"""

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png"}
DIR_RE   = re.compile(r"dir_(\d+)_", re.IGNORECASE)


# ----------------------- I/O helpers -----------------------
def is_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMG_EXTS


def list_scene_files(scene_dir: Path):
    """
    Return (thumb, variants{var_id->Path}, mask_png, meta_json or None).

    - thumb        : thumb.jpg if present
    - variants     : all other images, normalized to var_id like 'dir_12' when possible
    - mask_png     : materials_mip2.png if present
    - meta         : meta.json if present
    """
    thumb = None
    variants = {}
    mask_png = None
    meta = None
    for p in scene_dir.iterdir():
        if p.is_dir():
            continue
        name = p.name.lower()
        if name == "thumb.jpg":
            thumb = p
            continue
        if name == "materials_mip2.png":
            mask_png = p
            continue
        if name == "meta.json":
            meta = p
            continue
        if is_image(p):
            m = DIR_RE.search(p.name)
            var_id = f"dir_{int(m.group(1))}" if m else p.stem
            variants[var_id] = p
    variants = dict(sorted(variants.items(), key=lambda kv: kv[0]))
    return thumb, variants, mask_png, meta


# ----------------------- geometry --------------------------
def crop_square_params(w: int, h: int):
    if w == h:
        return (0, 0, w, h)
    if w > h:
        left = (w - h) // 2
        return (left, 0, h, h)
    else:
        top = (h - w) // 2
        return (0, top, w, w)


def center_crop_to_square(im: Image.Image):
    w, h = im.size
    if w == h:
        return im
    left, top, size, _ = crop_square_params(w, h)
    return im.crop((left, top, left + size, top + size))


def process_image(src: Path, size: int) -> Image.Image:
    im = Image.open(src).convert("RGB")
    if size > 0:
        im = center_crop_to_square(im)
        im = im.resize((size, size), Image.BICUBIC)
    return im


def transform_poly(poly_xy, orig_w: int, orig_h: int, out_size: int):
    """
    Transform a polygon [x1,y1,...] in original coords to the resized square coords.
    Applies center-crop-to-square then scale to out_size.
    """
    if out_size == 0:
        return poly_xy[:]  # unchanged
    left, top, size, _ = crop_square_params(orig_w, orig_h)
    s = out_size / float(size)
    out = []
    for i in range(0, len(poly_xy), 2):
        x = (poly_xy[i]   - left) * s
        y = (poly_xy[i+1] - top ) * s
        out += [x, y]
    return out


# ----------------------- mask → polygons -------------------
def find_regions_from_colormap(mask_rgb: np.ndarray):
    """
    mask_rgb: HxWx3 uint8
    returns: list of (color_rgb_tuple, binary_mask(HxW))
    """
    H, W, _ = mask_rgb.shape
    flat = mask_rgb.reshape(-1, 3)
    colors, inv = np.unique(flat, axis=0, return_inverse=True)
    labels = inv.reshape(H, W)
    regions = []
    for idx, col in enumerate(colors):
        binmask = (labels == idx).astype(np.uint8)
        regions.append((tuple(int(c) for c in col), binmask))
    return regions


def mask_to_coco_polygons(binmask: np.ndarray, simplify_eps: float = 1.0, area_thresh: float = 5.0):
    contours, _ = cv2.findContours(binmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for cnt in contours:
        if len(cnt) < 3:
            continue
        if simplify_eps and simplify_eps > 0:
            cnt = cv2.approxPolyDP(cnt, epsilon=simplify_eps, closed=True)
        pts = cnt.reshape(-1, 2).astype(float)
        if len(pts) >= 3:
            area = float(cv2.contourArea(pts.astype(np.float32)))
            if area >= area_thresh:
                polys.append(pts.flatten().tolist())
    return polys


def bbox_and_area(polys):
    xs, ys = [], []
    for p in polys:
        xs += p[0::2]
        ys += p[1::2]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)], float((x1 - x0) * (y1 - y0))


# ----------------------- meta.json (probes) ----------------
def read_meta_polys(meta_path: Path):
    """
    Return {'chrome': [x1,y1,...], 'gray':[...]} in original coords, if present.
    Otherwise {}.
    """
    if not meta_path or not meta_path.exists():
        return {}
    data = json.loads(meta_path.read_text())

    def to_xy(lst):
        out = []
        for pt in lst:
            out += [pt["x"], pt["y"]]
        return out

    out = {}
    if "chrome" in data and "boundary_points" in data["chrome"]:
        out["chrome"] = to_xy(data["chrome"]["boundary_points"])
    if "gray" in data and "boundary_points" in data["gray"]:
        out["gray"] = to_xy(data["gray"]["boundary_points"])
    return out


# ----------------------- main build ------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_root",  required=True, type=Path, help="Original multi-illum root (scene folders)")
    ap.add_argument("--out_root", required=True, type=Path, help="Output root (train/val/test/images/<scene>/...)")
    ap.add_argument("--size", type=int, default=512, help="Final square size for images/masks (0=keep original)")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--test_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--mode", choices=["class_agnostic", "per_color"], default="class_agnostic",
                    help="How to interpret materials_mip2.png")
    ap.add_argument("--include_probes", action="store_true",
                    help="Also add chrome/gray polygons from meta.json")
    ap.add_argument("--simplify_eps", type=float, default=1.0, help="Polygon simplification epsilon (px)")
    args = ap.parse_args()

    random.seed(args.seed)


    scenes = []
    for sd in sorted(p for p in args.in_root.iterdir() if p.is_dir()):
        thumb, variants, mask_png, meta = list_scene_files(sd)
        if thumb is None or not variants:
            continue
        scenes.append((sd, thumb, variants, mask_png, meta))
    if not scenes:
        raise SystemExit("No valid scenes (need thumb.jpg and at least one variant).")

    scene_ids = [sd.name for sd, *_ in scenes]
    random.shuffle(scene_ids)
    n = len(scene_ids)
    n_test = max(0, int(n * args.test_frac))
    n_val  = max(1, int(n * args.val_frac)) if n > 1 else 0
    test_set = set(scene_ids[:n_test])
    val_set  = set(scene_ids[n_test:n_test + n_val])
    train_set = set(scene_ids[n_test + n_val:])

    for split in ("train", "val", "test"):
        (args.out_root / split / "images").mkdir(parents=True, exist_ok=True)
        (args.out_root / split / "annotations").mkdir(parents=True, exist_ok=True)


    categories = []
    cat_map = {}  # name -> id

    def add_cat(name: str) -> int:
        if name in cat_map:
            return cat_map[name]
        cid = len(categories) + 1
        categories.append({"id": cid, "name": name})
        cat_map[name] = cid
        return cid

    if args.include_probes:
        add_cat("chrome")
        add_cat("gray")

    if args.mode == "per_color":
        global_colors = set()
        for sd, _, _, mask_png, _ in scenes:
            if mask_png and mask_png.exists():
                mask_im = Image.open(mask_png).convert("RGB")
                if args.size > 0:
                    mask_im = center_crop_to_square(mask_im)
                    mask_im = mask_im.resize((args.size, args.size), Image.NEAREST)
                mask_np = np.array(mask_im)
                flat = mask_np.reshape(-1, 3)
                colors = np.unique(flat, axis=0)
                for c in colors:
                    global_colors.add(tuple(int(x) for x in c))
        for r, g, b in sorted(global_colors):
            cname = f"mat_{r:02x}{g:02x}{b:02x}"
            add_cat(cname)

    # build per split
    for split in ("train", "val", "test"):
        images = []
        annotations = []
        img_id = 1
        ann_id = 1

        for sd, thumb, variants, mask_png, meta in scenes:
            scene_id = sd.name
            in_split = ("test" if scene_id in test_set else "val" if scene_id in val_set else "train")
            if in_split != split:
                continue

            scene_out = args.out_root / split / "images" / scene_id
            scene_out.mkdir(parents=True, exist_ok=True)

            clean_out = scene_out / "clean.jpg"
            process_image(thumb, args.size).save(clean_out, quality=95)

            variant_outs = []
            for var_id, src in variants.items():
                dst = scene_out / f"variant_{var_id}.jpg"
                process_image(src, args.size).save(dst, quality=95)
                variant_outs.append((var_id, dst))

            coco_imgs = []
            for p in [clean_out] + [v for _, v in variant_outs]:
                with Image.open(p) as im:
                    w, h = im.size
                rel = f"images/{scene_id}/{p.name}"
                images.append({"id": img_id, "file_name": rel, "width": w, "height": h})
                coco_imgs.append((rel, img_id))
                img_id += 1

            region_polys = []  # list of (category_id, [poly1, poly2, ...])
            if mask_png and mask_png.exists():
                mask_im = Image.open(mask_png).convert("RGB")
                if args.size > 0:
                    mask_im = center_crop_to_square(mask_im)
                    mask_im = mask_im.resize((args.size, args.size), Image.NEAREST)
                mask_np = np.array(mask_im)
                regions = find_regions_from_colormap(mask_np)

                if args.mode == "class_agnostic":
                    cid = add_cat("region")
                    for color, binmask in regions:
                        polys = mask_to_coco_polygons(binmask, simplify_eps=args.simplify_eps)
                        if polys:
                            region_polys.append((cid, polys))
                else:  # per_color
                    for color, binmask in regions:
                        cname = f"mat_{color[0]:02x}{color[1]:02x}{color[2]:02x}"
                        cid = cat_map[cname]  
                        polys = mask_to_coco_polygons(binmask, simplify_eps=args.simplify_eps)
                        if polys:
                            region_polys.append((cid, polys))

            probe_polys = []
            if args.include_probes and meta and meta.exists():
                meta_polys = read_meta_polys(meta)
                with Image.open(thumb) as oim:
                    ow, oh = oim.size
                for name, poly in meta_polys.items():
                    cid = add_cat(name)
                    poly_t = transform_poly(poly, ow, oh, args.size)
                    probe_polys.append((cid, [poly_t]))

            rel2id = {rel: iid for (rel, iid) in coco_imgs}
            clean_rel = f"images/{scene_id}/clean.jpg"
            clean_image_id = rel2id.get(clean_rel, None)

            if clean_image_id is not None:
                for cid, polys in region_polys:
                    for poly in polys:
                        bbox, area = bbox_and_area([poly])
                        annotations.append({
                            "id": ann_id, "image_id": clean_image_id, "category_id": cid,
                            "iscrowd": 0, "segmentation": [poly], "bbox": bbox, "area": area
                        })
                        ann_id += 1

                for cid, polys in probe_polys:
                    for poly in polys:
                        bbox, area = bbox_and_area([poly])
                        annotations.append({
                            "id": ann_id, "image_id": clean_image_id, "category_id": cid,
                            "iscrowd": 0, "segmentation": [poly], "bbox": bbox, "area": area
                        })
                        ann_id += 1
            else:
                print(f"[warn] clean.jpg missing for scene {scene_id}; skipping annotations")

            print(f"[{split}] {scene_id}: anns on clean.jpg -> "
                  f"{sum(len(p) for _, p in region_polys)} region polys "
                  f"+ {sum(len(p) for _, p in probe_polys)} probe polys")

        coco = {
            "info": {"description": f"{split} split (multi-illum)", "version": "1.0"},
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": categories
        }
        out_json = args.out_root / split / "annotations" / f"instances_{split}.json"
        out_json.write_text(json.dumps(coco))
        print(f"[DONE {split}] images={len(images)} anns={len(annotations)} cats={len(categories)} -> {out_json}")

if __name__ == "__main__":
    main()
