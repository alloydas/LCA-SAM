#!/usr/bin/env python3
"""
Build lighting-variant VOC dataset 

Per split (<split> = train/val/test):

  <output_root>/<split>/
    images/<voc_id>/clean.jpg
    images/<voc_id>/variant.jpg
    masks/<voc_id>_inst0.png, <voc_id>_inst1.png, ...
    annotations/instances_<split>.json

JSON format:

{
  "images": [
    { "id": 1, "file_name": "2007_000033/clean.jpg", "height": H, "width": W },
    { "id": 2, "file_name": "2007_000033/variant.jpg", "height": H, "width": W },
    ...
  ],
  "annotations": [
    { "id": 1, "image_id": 1, "mask_path": "masks/2007_000033_inst0.png" },
    { "id": 2, "image_id": 1, "mask_path": "masks/2007_000033_inst1.png" },
    ...
  ],
  "categories": []
}
"""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# Import lighting pipeline from your COCO builder
from build_coco_dataset import apply_random_lighting


# -----------------------------
# Helpers
# -----------------------------

def load_voc_ids(txt_path: Path):
    with open(txt_path, "r") as f:
        ids = [x.strip() for x in f.readlines() if x.strip()]
    return ids


def connected_components_instances(fg_mask: np.ndarray):

    # Connected components expects 8-bit single channel 0/255
    fg = (fg_mask > 0).astype(np.uint8)

    num_labels, labels = cv2.connectedComponents(fg)
    instances = {}
    inst_idx = 0
    for label in range(1, num_labels):
        inst_mask = (labels == label).astype(np.uint8)
        if inst_mask.sum() == 0:
            continue
        instances[inst_idx] = inst_mask
        inst_idx += 1
    return instances


def process_split(
    ids,
    jpeg_dir: Path,
    seg_dir: Path,
    out_split_dir: Path,
    rng: random.Random,
    split_name: str,
):
    out_images_root = out_split_dir / "images"
    out_masks_root = out_split_dir / "masks"
    out_ann_dir = out_split_dir / "annotations"

    out_images_root.mkdir(parents=True, exist_ok=True)
    out_masks_root.mkdir(parents=True, exist_ok=True)
    out_ann_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Processing {split_name} split ({len(ids)} images)...")

    images_out = []
    annotations_out = []
    next_img_id = 1
    next_ann_id = 1

    for voc_id in ids:
        img_path = jpeg_dir / f"{voc_id}.jpg"
        mask_path = seg_dir / f"{voc_id}.png"

        if not img_path.is_file():
            print(f"[WARN] Missing JPEG: {img_path}")
            continue
        if not mask_path.is_file():
            print(f"[WARN] Missing mask: {mask_path}")
            continue

        # ---- Load image ----
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"[WARN] Failed to read image: {img_path}")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]

        # ---- Output image folder ----
        img_folder = out_images_root / voc_id
        img_folder.mkdir(parents=True, exist_ok=True)

        # Save clean image
        clean_rel = f"{voc_id}/clean.jpg"
        clean_path = img_folder / "clean.jpg"
        cv2.imwrite(str(clean_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        # Save lighting variant
        variant_rgb, _lighting_meta = apply_random_lighting(rgb, rng=rng)
        variant_rel = f"{voc_id}/variant.jpg"
        variant_path = img_folder / "variant.jpg"
        cv2.imwrite(str(variant_path), cv2.cvtColor(variant_rgb, cv2.COLOR_RGB2BGR))

        # ---- Register images ----
        clean_img_id = next_img_id
        images_out.append(
            {
                "id": clean_img_id,
                "file_name": clean_rel,
                "height": height,
                "width": width,
            }
        )
        next_img_id += 1

        images_out.append(
            {
                "id": next_img_id,
                "file_name": variant_rel,
                "height": height,
                "width": width,
            }
        )
        next_img_id += 1


        mask_indices = np.array(Image.open(mask_path))


        fg = ((mask_indices != 0) & (mask_indices != 255)).astype(np.uint8)

        # ---- Split into connected components (instances) ----
        instances = connected_components_instances(fg)

        for inst_k, inst_mask in instances.items():
            mask_fname = f"{voc_id}_inst{inst_k}.png"
            mask_rel = f"masks/{mask_fname}"
            out_mask_path = out_masks_root / mask_fname
            cv2.imwrite(str(out_mask_path), (inst_mask * 255).astype(np.uint8))

            annotations_out.append(
                {
                    "id": next_ann_id,
                    "image_id": clean_img_id,
                    "mask_path": mask_rel,
                }
            )
            next_ann_id += 1

    # ---- Save annotation JSON ----
    out_ann_path = out_ann_dir / f"instances_{split_name}.json"
    ann_data = {
        "images": images_out,
        "annotations": annotations_out,
        "categories": [],  
    }
    with open(out_ann_path, "w") as f:
        json.dump(ann_data, f)

    print(f"[INFO] Saved annotation JSON to {out_ann_path}")
    print(f"[INFO] Finished {split_name} split. Output: {out_split_dir}")


# -----------------------------
# CLI & main
# -----------------------------

def parse_args():
    ap = argparse.ArgumentParser(
        description="Build lighting-variant VOC dataset with instance mask annotations (class-agnostic)."
    )
    ap.add_argument(
        "--voc_root",
        type=str,
        required=True,
        help="Path to VOC2012 root (contains JPEGImages/, SegmentationClass/, ImageSets/).",
    )
    ap.add_argument(
        "--output_root",
        type=str,
        required=True,
        help="Output root directory for the lighting VOC dataset.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for lighting ops.",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    rng = random.Random(args.seed)

    voc_root = Path(args.voc_root)
    output_root = Path(args.output_root)

    jpeg_dir = voc_root / "JPEGImages"
    seg_dir = voc_root / "SegmentationClass"
    set_dir = voc_root / "ImageSets" / "Segmentation"

    train_txt = set_dir / "train.txt"
    val_txt = set_dir / "val.txt"

    if not jpeg_dir.is_dir():
        print(f"[ERROR] JPEGImages not found: {jpeg_dir}")
        return
    if not seg_dir.is_dir():
        print(f"[ERROR] SegmentationClass not found: {seg_dir}")
        return
    if not train_txt.is_file() or not val_txt.is_file():
        print(f"[ERROR] train.txt or val.txt not found in {set_dir}")
        return


    train_ids = load_voc_ids(train_txt)
    val_ids = load_voc_ids(val_txt)
    # test = val 
    test_ids = val_ids

    print(f"[INFO] Train images: {len(train_ids)}")
    print(f"[INFO] Val images:   {len(val_ids)}")
    print(f"[INFO] Test images:  {len(test_ids)}")

    for split_name, ids in [
        ("train", train_ids),
        ("val", val_ids),
        ("test", test_ids),
    ]:
        split_dir = output_root / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        process_split(ids, jpeg_dir, seg_dir, split_dir, rng, split_name)

    print("[INFO] Done. VOC lighting variants dataset created at:", output_root)


if __name__ == "__main__":
    main()
