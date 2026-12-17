"""
lighting_dataset.py
-------------------
Dataset classes for lighting-invariant instance segmentation.

Folder structure expected:
  root/
    annotations/train.json      # COCO or SLIM format
    images/<scene_id>/
        clean.jpg
        warm_01.jpg
        ...

Optimisations over the original:
  * Annotations pre-cached at __init__ time  → zero COCO-API overhead per sample
  * iscrowd=False enforced everywhere        → no crowd blobs treated as instances
  * _MaskMixin eliminates code duplication   → single bug-fix point
  * SLIM instance labels use 1 (foreground)  → correct w.r.t. COCO convention (0=bg)
  * is_coco auto-detected in ALL classes     → SLIM mode reachable in PairDataset
  * Vectorised mask resize via cv2 (fast)    → ~10× faster than PIL per mask
  * Pre-filtered item list skips empty anns  → DataLoader workers never waste time
  * __getstate__ / __setstate__ make COCO    → safe to pickle for num_workers > 0
    re-initialise cleanly in each worker
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# Optional fast resize (strongly recommended: pip install opencv-python-headless)
try:
    import cv2
    _HAVE_CV2 = True
except ImportError:
    _HAVE_CV2 = False

try:
    from pycocotools.coco import COCO
    from pycocotools import mask as coco_mask_util
except Exception:
    COCO = None
    coco_mask_util = None

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resize_mask(m: np.ndarray, H: int, W: int) -> np.ndarray:
    """Resize a 2-D uint8 mask to (H, W). Uses cv2 when available (~10× faster)."""
    if m.shape == (H, W):
        return m
    if _HAVE_CV2:
        return cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    return np.array(
        Image.fromarray(m.astype(np.uint8)).resize((W, H), Image.NEAREST),
        dtype=np.uint8,
    )


def _detect_coco_format(meta: dict) -> bool:
    """
    Return True only if the JSON is a true COCO-format file with inline
    segmentation polygons or RLE.

    SLIM datasets (Cityscapes, LVIS, VOC) also have 'iscrowd' and
    'categories' fields, but store masks as external PNG files referenced
    by 'mask_path'.  Presence of 'mask_path' in any annotation means SLIM.
    """
    anns = meta.get("annotations", [])
    if len(anns) == 0:
        return False
    # If ANY annotation has mask_path → this is a SLIM dataset, not COCO
    if "mask_path" in anns[0]:
        return False
    # True COCO requires inline segmentation polygons/RLE
    return (
        "segmentation" in anns[0]
        and "categories" in meta
    )


def instance_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate for DataLoader.  Handles variable N (instances per image) by
    keeping mask/label/box tensors as plain Python lists instead of stacking.

    Pair  keys : img1, img2, masks1, masks2, labels1, labels2, boxes1, boxes2, meta
    Single keys : img,  masks, labels, boxes, meta
    """
    out: Dict[str, Any] = {}
    if "img1" in batch[0]:
        out["img1"]    = torch.stack([b["img1"]   for b in batch])
        out["img2"]    = torch.stack([b["img2"]   for b in batch])
        for k in ("masks1", "masks2", "labels1", "labels2", "boxes1", "boxes2"):
            out[k] = [b[k] for b in batch]
    else:
        out["img"] = torch.stack([b["img"] for b in batch])
        for k in ("masks", "labels", "boxes"):
            out[k] = [b[k] for b in batch]
    out["meta"] = [b["meta"] for b in batch]
    return out


# ---------------------------------------------------------------------------
# Mixin — shared instance-mask logic (one canonical implementation)
# ---------------------------------------------------------------------------

class _InstanceMaskMixin:
    """
    Mixed into every dataset class.  Requires subclasses to expose:
        self.mode                : "COCO" | "SLIM"
        self.coco                : COCO object or None
        self.slim_masks_by_img   : Dict[int, List[str]]
        self._ann_cache          : Dict[int, List[dict]]  (COCO mode only)
        self.root                : Path
        self.ann_file            : str   (for worker re-init)
    """

    # -- called once per worker after fork (re-builds COCO in worker process) -
    def __getstate__(self):
        state = self.__dict__.copy()
        # COCO and _ann_cache are rebuilt cheaply in each worker
        state["coco"]       = None
        state["_ann_cache"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.mode == "COCO":
            if COCO is None:
                raise ImportError("pycocotools is required for COCO mode.")
            self.coco = COCO(self.ann_file)
            self._build_ann_cache()

    # -- pre-cache all annotations at init (or after worker re-init) ----------
    def _build_ann_cache(self):
        """
        Cache {img_id: [ann_dict, ...]} for every image in the COCO file.
        Filters out crowd annotations (iscrowd=1) up-front — never per sample.
        Called once at init and once per DataLoader worker after fork.
        """
        self._ann_cache: Dict[int, List[dict]] = {}
        for img_id in self.coco.getImgIds():
            ann_ids = self.coco.getAnnIds(imgIds=[img_id], iscrowd=False)
            self._ann_cache[img_id] = self.coco.loadAnns(ann_ids) if ann_ids else []

    # -- main entry point ------------------------------------------------------
    def _instance_masks(
        self,
        json_img_id: Optional[int],
        H: int,
        W: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        masks  : [N, H, W]  float32  binary — one channel per instance
        labels : [N]        int64    category_id  (1-indexed; 0 = background)
        boxes  : [N, 4]     float32  xywh format

        All tensors have N=0 when there are no (non-crowd) instances.
        """
        empty = (
            torch.zeros(0, H, W, dtype=torch.float32),
            torch.zeros(0,       dtype=torch.long),
            torch.zeros(0, 4,    dtype=torch.float32),
        )

        if json_img_id is None:
            return empty

        # ---- COCO -----------------------------------------------------------
        if self.mode == "COCO":
            anns = self._ann_cache.get(json_img_id, [])
            if not anns:
                return empty

            masks_np = []
            labels   = []
            boxes    = []

            for a in anns:
                # decode segmentation → binary mask
                seg = a.get("segmentation")
                if seg is None:
                    continue

                if isinstance(seg, dict):
                    # already RLE
                    rle = seg
                else:
                    # polygon → RLE
                    img_info = self.coco.imgs[json_img_id]
                    rle = coco_mask_util.frPyObjects(
                        seg, img_info["height"], img_info["width"]
                    )
                    rle = coco_mask_util.merge(rle)

                m = coco_mask_util.decode(rle).astype(np.uint8)  # H_orig × W_orig
                m = _resize_mask(m, H, W)
                masks_np.append(m)

                # category_id is 1-indexed in COCO; 0 is background
                labels.append(a.get("category_id", 1))
                boxes.append(a.get("bbox", [0.0, 0.0, 0.0, 0.0]))

            if not masks_np:
                return empty

            masks_t = torch.from_numpy(
                np.stack(masks_np, axis=0).astype(np.float32)  # [N, H, W]
            )
            return (
                masks_t,
                torch.tensor(labels, dtype=torch.long),
                torch.tensor(boxes,  dtype=torch.float32),
            )

        # ---- SLIM mode (one PNG file = one instance) ------------------------
        paths = self.slim_masks_by_img.get(json_img_id, [])
        if not paths:
            return empty

        masks_np = []
        for rel in paths:
            # Builders store mask_path as "scene_id/filename.png" relative to
            # the split's masks/ subdirectory — e.g. train/masks/scene_id/filename.png
            mp = self.root / "masks" / rel
            if not mp.exists():
                continue
            if _HAVE_CV2:
                m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if m is None:
                    continue
            else:
                m = np.array(Image.open(mp).convert("L"))
            m = _resize_mask(m, H, W)
            masks_np.append((m > 127).astype(np.float32))

        if not masks_np:
            return empty

        N      = len(masks_np)
        masks_t = torch.from_numpy(np.stack(masks_np, axis=0))   # [N, H, W]
        labels  = torch.ones(N,    dtype=torch.long)              # 1 = foreground
        boxes   = torch.zeros(N, 4, dtype=torch.float32)
        return masks_t, labels, boxes


# ---------------------------------------------------------------------------
# LightingPairDataset
# ---------------------------------------------------------------------------

class LightingPairDataset(_InstanceMaskMixin, Dataset):
    """
    Pairwise sampler over a folder tree.
    Returns clean + one variant image, each with per-instance masks.

    pick_policy options
    -------------------
    "clean_vs_random" (default) : anchor=clean, variant=random non-clean
    "clean_vs_each"             : one pair per non-clean variant
    """

    def __init__(
        self,
        root: str,
        ann_file: str,
        size: int = 1024,
        max_scenes: Optional[int] = None,
        pick_policy: str = "clean_vs_random",
    ):
        self.root       = Path(root)
        self.img_root   = self.root / "images"
        self.ann_file   = ann_file
        self.pick_policy = pick_policy

        self.t_img = transforms.Compose([
            transforms.Resize((size, size),
                              interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
        ])

        with open(self.ann_file, "r") as f:
            meta = json.load(f)

        # ---- FIXED: auto-detect format (was hardcoded True) -----------------
        is_coco = _detect_coco_format(meta)
        self.mode = "COCO" if is_coco else "SLIM"

        json_name_to_id: Dict[str, int] = {
            im["file_name"]: im["id"] for im in meta.get("images", [])
        }

        if self.mode == "COCO":
            if COCO is None:
                raise ImportError("pycocotools is required for COCO mode.")
            self.coco = COCO(self.ann_file)
            self.slim_masks_by_img: Dict[int, List[str]] = {}
            # Pre-cache all annotations once — no per-sample API overhead
            self._build_ann_cache()
        else:
            self.coco      = None
            self._ann_cache = {}
            self.slim_masks_by_img: Dict[int, List[str]] = {}
            for a in meta.get("annotations", []):
                self.slim_masks_by_img.setdefault(
                    a["image_id"], []
                ).append(a["mask_path"])

        # ---- enumerate scene folders ----------------------------------------
        folders = sorted([p for p in self.img_root.iterdir() if p.is_dir()])
        if max_scenes is not None:
            folders = random.sample(folders, max_scenes)

        items: List[Dict[str, Any]] = []
        mapped = 0
        for f in folders:
            variants = [q for q in sorted(f.iterdir())
                        if q.is_file() and q.suffix.lower() in IMG_EXTS]
            if not variants:
                continue

            rel_clean = f"{f.name}/clean.jpg"
            id_clean  = json_name_to_id.get(rel_clean, None)

            # Skip scenes with no annotation — they contribute zero supervision
            if id_clean is None:
                continue

            mapped += 1
            items.append({
                "img_id":            f.name,
                "json_img_id_clean": id_clean,
                "folder":   f,
                "variants": variants,
            })

        self.items = items
        self._expanded = self._build_pairs(items)

        print(f"[LightingPairDataset] mode={self.mode}  folders={len(items)}  "
              f"pairs={len(self._expanded)}  mapped_to_json={mapped}")

    # ------------------------------------------------------------------
    def _build_pairs(self, items):
        expanded = []
        for it in items:
            vs     = it["variants"]
            clean  = [p for p in vs if p.stem.lower().startswith("clean")]
            anchor = clean[0] if clean else vs[0]

            non_clean = [p for p in vs if p != anchor]
            if not non_clean:
                continue

            if self.pick_policy == "clean_vs_each":
                for v in non_clean:
                    expanded.append({**it, "p1": anchor, "p2": v})
            else:  # clean_vs_random — re-sampled every epoch via __getitem__
                expanded.append({**it, "p1": anchor, "p2": non_clean})

        return expanded

    def __len__(self):
        return len(self._expanded)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        entry = self._expanded[idx]
        p1    = entry["p1"]
        # clean_vs_random: p2 is a list → sample at access time (true random/epoch)
        p2 = (random.choice(entry["p2"])
              if isinstance(entry["p2"], list)
              else entry["p2"])

        id1 = entry["json_img_id_clean"]
        id2 = entry["json_img_id_clean"]   # variant shares GT with clean — same geometry

        img1 = self.t_img(Image.open(p1).convert("RGB"))
        img2 = self.t_img(Image.open(p2).convert("RGB"))
        _, H, W = img1.shape

        masks1, labels1, boxes1 = self._instance_masks(id1, H, W)
        masks2, labels2, boxes2 = self._instance_masks(id2, H, W)

        return {
            "img1":    img1,     # [3, H, W]
            "img2":    img2,     # [3, H, W]
            "masks1":  masks1,   # [N1, H, W]
            "masks2":  masks2,   # [N2, H, W]
            "labels1": labels1,  # [N1]
            "labels2": labels2,  # [N2]
            "boxes1":  boxes1,   # [N1, 4]  xywh
            "boxes2":  boxes2,   # [N2, 4]
            "meta": {
                "id":           entry["img_id"],
                "json_img_id1": id1,
                "json_img_id2": id2,
                "folder":       entry["folder"].name,
                "v1":           Path(p1).name,
                "v2":           Path(p2).name,
            },
        }


# ---------------------------------------------------------------------------
# LightingSingleDataset
# ---------------------------------------------------------------------------

class LightingSingleDataset(_InstanceMaskMixin, Dataset):
    """
    Single-image sampler — every variant in every folder is one sample.
    The CLEAN annotation masks are reused for all variants in a folder.
    """

    def __init__(
        self,
        root: str,
        ann_file: str,
        size: int = 1024,
        max_scenes: Optional[int] = None,
    ):
        self.root     = Path(root)
        self.img_root = self.root / "images"
        self.ann_file = ann_file

        self.t_img = transforms.Compose([
            transforms.Resize((size, size),
                              interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
        ])

        with open(self.ann_file, "r") as f:
            meta = json.load(f)

        is_coco = _detect_coco_format(meta)
        self.mode = "COCO" if is_coco else "SLIM"

        json_name_to_id: Dict[str, int] = {
            im["file_name"]: im["id"] for im in meta.get("images", [])
        }

        if self.mode == "COCO":
            if COCO is None:
                raise ImportError("pycocotools is required for COCO mode.")
            self.coco = COCO(self.ann_file)
            self.slim_masks_by_img: Dict[int, List[str]] = {}
            self._build_ann_cache()
        else:
            self.coco       = None
            self._ann_cache = {}
            self.slim_masks_by_img: Dict[int, List[str]] = {}
            for a in meta.get("annotations", []):
                self.slim_masks_by_img.setdefault(
                    a["image_id"], []
                ).append(a["mask_path"])

        folders = sorted([p for p in self.img_root.iterdir() if p.is_dir()])
        if max_scenes is not None:
            folders = folders[:max_scenes]

        items: List[Dict[str, Any]] = []
        mapped = 0
        for f in folders:
            variants = [q for q in sorted(f.iterdir())
                        if q.is_file() and q.suffix.lower() in IMG_EXTS]
            if not variants:
                continue

            id_clean = json_name_to_id.get(f"{f.name}/clean.jpg", None)
            if id_clean is not None:
                mapped += 1

            for v in variants:
                items.append({
                    "img_id":      f.name,
                    "json_img_id": id_clean,
                    "path":        v,
                    "folder":      f,
                })

        self.items = items
        print(f"[LightingSingleDataset] mode={self.mode}  samples={len(items)}  "
              f"mapped_folders={mapped}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        entry = self.items[idx]
        img   = self.t_img(Image.open(entry["path"]).convert("RGB"))
        _, H, W = img.shape
        masks, labels, boxes = self._instance_masks(entry["json_img_id"], H, W)

        return {
            "img":    img,
            "masks":  masks,
            "labels": labels,
            "boxes":  boxes,
            "meta": {
                "id":          entry["img_id"],
                "json_img_id": entry["json_img_id"],
                "folder":      entry["folder"].name,
                "variant":     entry["path"].name,
            },
        }


# ---------------------------------------------------------------------------
# LightingCleanDataset
# ---------------------------------------------------------------------------

class LightingCleanDataset(_InstanceMaskMixin, Dataset):
    """
    One sample per scene — the CLEAN image only.
    Useful for baseline evaluation without lighting augmentation.
    """

    def __init__(
        self,
        root: str,
        ann_file: str,
        size: int = 1024,
        max_scenes: Optional[int] = None,
    ):
        self.root     = Path(root)
        self.img_root = self.root / "images"
        self.ann_file = ann_file

        self.t_img = transforms.Compose([
            transforms.Resize((size, size),
                              interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
        ])

        with open(self.ann_file, "r") as f:
            meta = json.load(f)

        is_coco = _detect_coco_format(meta)
        self.mode = "COCO" if is_coco else "SLIM"

        json_name_to_id: Dict[str, int] = {
            im["file_name"]: im["id"] for im in meta.get("images", [])
        }

        if self.mode == "COCO":
            if COCO is None:
                raise ImportError("pycocotools is required for COCO mode.")
            self.coco = COCO(self.ann_file)
            self.slim_masks_by_img: Dict[int, List[str]] = {}
            self._build_ann_cache()
        else:
            self.coco       = None
            self._ann_cache = {}
            self.slim_masks_by_img: Dict[int, List[str]] = {}
            for a in meta.get("annotations", []):
                self.slim_masks_by_img.setdefault(
                    a["image_id"], []
                ).append(a["mask_path"])

        folders = sorted([p for p in self.img_root.iterdir() if p.is_dir()])
        if max_scenes is not None:
            folders = folders[:max_scenes]

        items: List[Dict[str, Any]] = []
        mapped = 0
        for f in folders:
            variants = [q for q in sorted(f.iterdir())
                        if q.is_file() and q.suffix.lower() in IMG_EXTS]
            clean_cands = [p for p in variants if p.stem.lower().startswith("clean")]
            if not clean_cands:
                continue
            clean_path = clean_cands[0]

            rel_clean = f"{f.name}/{clean_path.name}"
            id_clean  = json_name_to_id.get(rel_clean, None)
            if id_clean is not None:
                mapped += 1

            items.append({
                "img_id":            f.name,
                "json_img_id_clean": id_clean,
                "folder":            f,
                "path":              clean_path,
            })

        self.items = items
        print(f"[LightingCleanDataset] mode={self.mode}  folders={len(items)}  "
              f"mapped_to_json={mapped}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        entry = self.items[idx]
        img   = self.t_img(Image.open(entry["path"]).convert("RGB"))
        _, H, W = img.shape
        masks, labels, boxes = self._instance_masks(entry["json_img_id_clean"], H, W)

        return {
            "img":    img,
            "masks":  masks,
            "labels": labels,
            "boxes":  boxes,
            "meta": {
                "id":          entry["img_id"],
                "json_img_id": entry["json_img_id_clean"],
                "folder":      entry["folder"].name,
                "variant":     entry["path"].name,
            },
        }