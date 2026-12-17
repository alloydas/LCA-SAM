import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from lighting_ops import apply_random_lighting

import concurrent.futures
from functools import partial

# Helper function MUST be at the top level to be picklable by multiprocessing
def process_single_image(task_data):
    """
    Worker function that processes one image.
    Args:
        task_data: A tuple containing (img, annotations_list, images_dir, out_images_root, seed)
    Returns:
        A dict containing 'clean_image', 'variant_image', and 'annotations' (or None if failed)
    """
    img, anns, images_dir, out_images_root, seed = task_data
    
    # 1. Setup local RNG for this worker (ensures true randomness across processes)
    local_rng = random.Random(seed)

    # 2. Check file existence
    img_path = images_dir / img.file_name
    if not img_path.is_file():
        return None

    # 3. Read Image
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # 4. Prepare Folders
    img_folder = out_images_root / f"{img.id:012d}"
    img_folder.mkdir(parents=True, exist_ok=True)

    # 5. Save Clean Image
    clean_name = "clean.jpg"
    cv2.imwrite(str(img_folder / clean_name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    
    clean_info = {
        "file_name": f"{img.id:012d}/{clean_name}",
        "height": img.height,
        "width": img.width,
        "original_id": img.id 
    }

    # 6. Generate & Save Variant
    variant_rgb, lighting_meta = apply_random_lighting(rgb, rng=local_rng)
    variant_name = "variant.jpg"
    cv2.imwrite(str(img_folder / variant_name), cv2.cvtColor(variant_rgb, cv2.COLOR_RGB2BGR))

    variant_info = {
        "file_name": f"{img.id:012d}/{variant_name}",
        "height": img.height,
        "width": img.width,
        "lighting": lighting_meta,
        "original_id": img.id
    }

    # 7. Return Data (We do NOT assign final IDs here, we do that in the main thread)
    return {
        "clean_img": clean_info,
        "variant_img": variant_info,
        "annotations": anns # Pass these through to help reconstruction
    }


# =============================
# COCO structures & dataset building
# =============================

from dataclasses import dataclass


@dataclass
class CocoImage:
    id: int
    file_name: str
    height: int
    width: int


@dataclass
class CocoAnnotation:
    id: int
    image_id: int
    category_id: int
    bbox: List[float]
    area: float
    iscrowd: int
    segmentation: List


@dataclass
class CocoDataset:
    images: List[CocoImage]
    annotations: List[CocoAnnotation]
    categories: List[Dict]


def load_coco_dataset(annotations_path: Path) -> CocoDataset:
    with open(annotations_path, "r") as f:
        data = json.load(f)

    images = [
        CocoImage(
            id=img["id"],
            file_name=img["file_name"],
            height=img.get("height", 0),
            width=img.get("width", 0),
        )
        for img in data["images"]
    ]

    annotations = [
        CocoAnnotation(
            id=ann["id"],
            image_id=ann["image_id"],
            category_id=ann["category_id"],
            bbox=ann["bbox"],
            area=ann.get("area", 0.0),
            iscrowd=ann.get("iscrowd", 0),
            segmentation=ann.get("segmentation", []),
        )
        for ann in data["annotations"]
    ]

    categories = data.get("categories", [])

    return CocoDataset(images=images, annotations=annotations, categories=categories)


def split_dataset(image_ids: List[int], train_ratio: float, val_ratio: float,
                  rng: random.Random) -> Tuple[List[int], List[int], List[int]]:
    ids = image_ids.copy()
    rng.shuffle(ids)

    n = len(ids)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val

    train_ids = ids[:n_train]
    val_ids = ids[n_train:n_train + n_val]
    test_ids = ids[n_train + n_val:]

    return train_ids, val_ids, test_ids


def build_index_by_image_id(coco: CocoDataset) -> Dict[int, List[CocoAnnotation]]:
    by_img: Dict[int, List[CocoAnnotation]] = {}
    for ann in coco.annotations:
        by_img.setdefault(ann.image_id, []).append(ann)
    return by_img


def save_per_image_annotation(out_ann_path: Path, anns: List[CocoAnnotation],
                              categories: List[Dict], clean_name: str,
                              variant_name: str, lighting_meta: Dict) -> None:
    """Save one JSON per image folder.

    Structure will be something like:
    {
      "images": [
        {"file_name": "clean.jpg", ...},
        {"file_name": "variant.jpg", ...}
      ],
      "annotations": [...],
      "categories": [...],
      "lighting": {...}
    }

    """
    images = [
        {"id": 1, "file_name": clean_name},
        {"id": 2, "file_name": variant_name},
    ]

    out_anns = []
    next_id = 1
    for base_img_id in [1, 2]:  # clean + variant
        for a in anns:
            out_anns.append(
                {
                    "id": next_id,
                    "image_id": base_img_id,
                    "category_id": a.category_id,
                    "bbox": a.bbox,
                    "area": a.area,
                    "iscrowd": a.iscrowd,
                    "segmentation": a.segmentation,
                }
            )
            next_id += 1

    data = {
        "images": images,
        "annotations": out_anns,
        "categories": categories,
        "lighting": lighting_meta,
    }

    with open(out_ann_path, "w") as f:
        json.dump(data, f)


# def process_split(coco: CocoDataset, image_ids: List[int], images_dir: Path,
#                   out_split_dir: Path, split_name: str, rng: random.Random) -> None:
#     """
#     For each image id:
#       - create a folder under out_split_dir / "images" / <image_id>
#       - save clean image as clean.jpg
#       - generate variant as variant.jpg using random lighting
#     After all images, write one COCO-style annotation file for the split.
#     """
#     by_img = build_index_by_image_id(coco)
#     out_images_root = out_split_dir / "images"
#     out_images_root.mkdir(parents=True, exist_ok=True)

#     images_out = []
#     annotations_out = []
#     next_img_id = 1
#     next_ann_id = 1

#     for img in coco.images:
#         if img.id not in image_ids:
#             continue

#         img_path = images_dir / img.file_name
#         if not img_path.is_file():
#             print(f"[WARN] Image not found: {img_path}")
#             continue

#         bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
#         if bgr is None:
#             print(f"[WARN] Failed to read image: {img_path}")
#             continue

#         rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
#         img_folder = out_images_root / f"{img.id:012d}"
#         img_folder.mkdir(parents=True, exist_ok=True)

#         # Clean image
#         clean_name = "clean.jpg"
#         clean_path = img_folder / clean_name
#         cv2.imwrite(str(clean_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
#         images_out.append({
#             "id": next_img_id,
#             "file_name": f"{img.id:012d}/clean.jpg",
#             "height": img.height,
#             "width": img.width
#         })
#         anns = by_img.get(img.id, [])
#         for a in anns:
#             annotations_out.append({
#                 "id": next_ann_id,
#                 "image_id": next_img_id,
#                 "category_id": a.category_id,
#                 "bbox": a.bbox,
#                 "area": a.area,
#                 "iscrowd": a.iscrowd,
#                 "segmentation": a.segmentation
#             })
#             next_ann_id += 1
#         clean_img_id = next_img_id
#         next_img_id += 1

#         # Variant image
#         variant_rgb, lighting_meta = apply_random_lighting(rgb, rng=rng)
#         variant_name = "variant.jpg"
#         variant_path = img_folder / variant_name
#         cv2.imwrite(str(variant_path), cv2.cvtColor(variant_rgb, cv2.COLOR_RGB2BGR))
#         images_out.append({
#             "id": next_img_id,
#             "file_name": f"{img.id:012d}/variant.jpg",
#             "height": img.height,
#             "width": img.width,
#             "lighting": lighting_meta
#         })

#         next_img_id += 1

#     # Write one annotation file for the split
#     out_ann_dir = out_split_dir / "annotations"
#     out_ann_dir.mkdir(parents=True, exist_ok=True)
#     out_ann_path = out_ann_dir / f"instances_{split_name}.json"
#     with open(out_ann_path, "w") as f:
#         json.dump({
#             "images": images_out,
#             "annotations": annotations_out,
#             "categories": coco.categories
#         }, f)



def process_split(coco: CocoDataset, image_ids: List[int], images_dir: Path,
                  out_split_dir: Path, split_name: str, rng: random.Random) -> None:
    
    by_img = build_index_by_image_id(coco)
    out_images_root = out_split_dir / "images"
    out_images_root.mkdir(parents=True, exist_ok=True)

    # Prepare tasks for parallel execution
    # We pre-generate seeds so every image gets deterministic random processing
    tasks = []
    for img in coco.images:
        if img.id in image_ids:
            # Create a unique seed for this specific image task
            task_seed = rng.randint(0, 2**32 - 1)
            # Get annotations for this image
            current_anns = by_img.get(img.id, [])
            tasks.append((img, current_anns, images_dir, out_images_root, task_seed))

    print(f"[INFO] Parallelizing {len(tasks)} images across available cores...")

    # --- THE PARALLEL PART ---
    # max_workers=None defaults to the number of processors on the machine (32 in your case)
    results = []
    with concurrent.futures.ProcessPoolExecutor() as executor:
        # map returns results in the order they were submitted
        for res in executor.map(process_single_image, tasks):
            if res is not None:
                results.append(res)
    
    # --- AGGREGATION PART ---
    # Now we are back to a single thread to assign sequential IDs safely
    images_out = []
    annotations_out = []
    
    next_img_id = 1
    next_ann_id = 1

    for res in results:
        # Process Clean
        clean_entry = res['clean_img']
        clean_entry['id'] = next_img_id
        # Remove internal key 'original_id' if you don't want it in final JSON
        del clean_entry['original_id'] 
        images_out.append(clean_entry)
        
        # Link annotations to the clean image ID
        current_image_anns = res['annotations']
        for a in current_image_anns:
            annotations_out.append({
                "id": next_ann_id,
                "image_id": next_img_id, # Links to the clean image we just added
                "category_id": a.category_id,
                "bbox": a.bbox,
                "area": a.area,
                "iscrowd": a.iscrowd,
                "segmentation": a.segmentation
            })
            next_ann_id += 1
        
        next_img_id += 1

        # Process Variant
        variant_entry = res['variant_img']
        variant_entry['id'] = next_img_id
        del variant_entry['original_id']
        images_out.append(variant_entry)
        
        # Note: Your original code did NOT add annotations for the variant image.
        # If that was intentional, we stop here.
        
        next_img_id += 1

    # Write output
    out_ann_dir = out_split_dir / "annotations"
    out_ann_dir.mkdir(parents=True, exist_ok=True)
    out_ann_path = out_ann_dir / f"instances_{split_name}.json"
    
    with open(out_ann_path, "w") as f:
        json.dump({
            "images": images_out,
            "annotations": annotations_out,
            "categories": coco.categories
        }, f)



# =============================
# CLI and main entry
# =============================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build lighting variants dataset from COCO-style dataset.")
    parser.add_argument("--images_dir", type=str, required=True,
                        help="Directory containing the original images (e.g. COCO images directory).")
    parser.add_argument("--annotations", type=str, required=True,
                        help="Path to COCO-style annotations JSON (instances.json).")
    parser.add_argument("--output_root", type=str, required=True,
                        help="Output root directory for the lighting dataset.")
    parser.add_argument("--train_ratio", type=float, default=0.7,
                        help="Train split ratio (default: 0.7).")
    parser.add_argument("--val_ratio", type=float, default=0.15,
                        help="Val split ratio (default: 0.15). Test will be the rest.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility.")
    return parser.parse_args()



def main() -> None:
    args = parse_args()

    images_dir = Path(args.images_dir)
    annotations_path = Path(args.annotations)
    output_root = Path(args.output_root)

    print(f"[INFO] Images directory: {images_dir}")
    print(f"[INFO] Annotations file: {annotations_path}")
    print(f"[INFO] Output root: {output_root}")

    if not images_dir.is_dir():
        print(f"[ERROR] Images directory not found: {images_dir}")
        return
    if not annotations_path.is_file():
        print(f"[ERROR] Annotations file not found: {annotations_path}")
        return

    rng = random.Random(args.seed)

    coco = load_coco_dataset(annotations_path)
    image_ids = [img.id for img in coco.images]

    train_ids, val_ids, test_ids = split_dataset(image_ids, args.train_ratio, args.val_ratio, rng)

    print(f"[INFO] Total images: {len(image_ids)}")
    print(f"[INFO] Train: {len(train_ids)}, Val: {len(val_ids)}, Test: {len(test_ids)}")

    for split_name, ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        split_dir = output_root / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Processing {split_name} split ({len(ids)} images)...")
        process_split(coco, ids, images_dir, split_dir, split_name, rng)
        print(f"[INFO] Finished {split_name} split. Output: {split_dir}")

    print("[INFO] Done. Lighting variants dataset created at:", output_root)


if __name__ == "__main__":
    main()
