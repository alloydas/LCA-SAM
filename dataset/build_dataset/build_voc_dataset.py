import argparse
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image

from build_coco_dataset import apply_random_lighting


def load_voc_ids(txt_path: Path):
    with open(txt_path, "r") as f:
        ids = [x.strip() for x in f.readlines() if x.strip()]
    return ids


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
    out_images_root.mkdir(parents=True, exist_ok=True)
    out_masks_root.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Processing {split_name} split ({len(ids)} images)...")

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

        # ---- Output image folder ----
        img_folder = out_images_root / voc_id
        img_folder.mkdir(parents=True, exist_ok=True)

        # Save clean image
        clean_path = img_folder / "clean.jpg"
        cv2.imwrite(str(clean_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        # Save lighting variant
        variant_rgb, _lighting_meta = apply_random_lighting(rgb, rng=rng)
        variant_path = img_folder / "variant.jpg"
        cv2.imwrite(str(variant_path), cv2.cvtColor(variant_rgb, cv2.COLOR_RGB2BGR))

        # ---- Load segmentation mask as label indices ----
        mask = np.array(Image.open(mask_path))

        # VOC convention:
        #   0   = background
        #   1-20 = classes
        #   255 = border / void
        fg = ((mask != 0) & (mask != 255)).astype(np.uint8) * 255

        # Save binary mask
        out_mask_path = out_masks_root / f"{voc_id}.png"
        cv2.imwrite(str(out_mask_path), fg)

    print(f"[INFO] Finished {split_name} split. Output: {out_split_dir}")


def parse_args():
    ap = argparse.ArgumentParser(
        description="Build lighting-variant VOC dataset with binary masks for SAM."
    )
    ap.add_argument(
        "--voc_root",
        type=str,
        required=True,
        help="Path to VOC2012 root (contains JPEGImages/, SegmentationClass/, Annotations/, ImageSets/).",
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
        help="Random seed for reproducibility.",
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
    # For convenience, define test as same as val
    test_ids = val_ids

    print(f"[INFO] Train images: {len(train_ids)}")
    print(f"[INFO] Val images:   {len(val_ids)}")
    print(f"[INFO] Test images:  {len(test_ids)}")

    # Process each split
    for split_name, ids in [
        ("train", train_ids),
        ("val", val_ids),
        ("test", test_ids),
    ]:
        split_dir = output_root / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        process_split(ids, jpeg_dir, seg_dir, split_dir, rng, split_name)

    print("[INFO] Done. VOC lighting variants (with masks) created at:", output_root)


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Build lighting-variant VOC dataset for SAM (class-agnostic).

For each image in the VOC Segmentation splits:
  - save clean + lighting-variant images
  - save a single binary mask (foreground vs background)
We do NOT save COCO-style JSON or categories.
"""

import argparse
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image

# Import lighting pipeline from your COCO builder
from build_coco_dataset import apply_random_lighting


def load_voc_ids(txt_path: Path):
    """Load image IDs (one per line) from VOC ImageSets txt file."""
    with open(txt_path, "r") as f:
        ids = [x.strip() for x in f.readlines() if x.strip()]
    return ids


def process_split(
    ids,
    jpeg_dir: Path,
    seg_dir: Path,
    out_split_dir: Path,
    rng: random.Random,
    split_name: str,
):
    """
    For each VOC image id:
      - read JPEG and SegmentationClass mask
      - create folder <out_split_dir>/images/<id>/
      - save clean.jpg and variant.jpg
      - save binary mask as <out_split_dir>/masks/<id>.png
    """

    out_images_root = out_split_dir / "images"
    out_masks_root = out_split_dir / "masks"
    out_images_root.mkdir(parents=True, exist_ok=True)
    out_masks_root.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Processing {split_name} split ({len(ids)} images)...")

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

        # ---- Output image folder ----
        img_folder = out_images_root / voc_id
        img_folder.mkdir(parents=True, exist_ok=True)

        # Save clean image
        clean_path = img_folder / "clean.jpg"
        cv2.imwrite(str(clean_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        # Save lighting variant
        variant_rgb, _lighting_meta = apply_random_lighting(rgb, rng=rng)
        variant_path = img_folder / "variant.jpg"
        cv2.imwrite(str(variant_path), cv2.cvtColor(variant_rgb, cv2.COLOR_RGB2BGR))

        # ---- Load segmentation mask as label indices ----
        # PIL preserves the palette indices (0..255), unlike cv2
        mask = np.array(Image.open(mask_path))

        # VOC convention:
        #   0   = background
        #   1-20 = classes
        #   255 = border / void
        # For SAM class-agnostic segmentation, we can treat
        # all valid objects as foreground:
        #   foreground = (mask != 0) & (mask != 255)
        fg = ((mask != 0) & (mask != 255)).astype(np.uint8) * 255

        # Save binary mask
        out_mask_path = out_masks_root / f"{voc_id}.png"
        cv2.imwrite(str(out_mask_path), fg)

    print(f"[INFO] Finished {split_name} split. Output: {out_split_dir}")


def parse_args():
    ap = argparse.ArgumentParser(
        description="Build lighting-variant VOC dataset with binary masks for SAM."
    )
    ap.add_argument(
        "--voc_root",
        type=str,
        required=True,
        help="Path to VOC2012 root (contains JPEGImages/, SegmentationClass/, Annotations/, ImageSets/).",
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
        help="Random seed for reproducibility.",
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

    # Use official VOC Segmentation splits:
    train_ids = load_voc_ids(train_txt)
    val_ids = load_voc_ids(val_txt)
    # For convenience, define test as same as val (you can change this if needed)
    test_ids = val_ids

    print(f"[INFO] Train images: {len(train_ids)}")
    print(f"[INFO] Val images:   {len(val_ids)}")
    print(f"[INFO] Test images:  {len(test_ids)}")

    # Process each split
    for split_name, ids in [
        ("train", train_ids),
        ("val", val_ids),
        ("test", test_ids),
    ]:
        split_dir = output_root / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        process_split(ids, jpeg_dir, seg_dir, split_dir, rng, split_name)

    print("[INFO] Done. VOC lighting variants (with masks) created at:", output_root)


if __name__ == "__main__":
    main()
