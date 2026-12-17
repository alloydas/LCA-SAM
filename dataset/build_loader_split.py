import os
from typing import Optional
import torch
from torch.utils.data import DataLoader
from .dataset_lighting import (
    LightingPairDataset,
    LightingSingleDataset,
    LightingCleanDataset,
    instance_collate_fn,
)


def build_single_loader(
    root: str,
    ann_file: str,
    size: int = 1024,
    batch_scenes: int = 1,
    workers: int = 2,
    max_scenes: Optional[int] = None,
    shuffle: bool = True,
) -> DataLoader:
    """
    Single-image loader (clean + all variants).

    Each batch:
      {
        "img":    [B, 3, H, W],
        "masks":  list[B] of [N_i, H, W]   -- one tensor per image, N_i instances
        "labels": list[B] of [N_i]          -- category_id per instance (1-indexed)
        "boxes":  list[B] of [N_i, 4]       -- xywh per instance
        "meta":   list[B] of dict
      }
    """
    ds = LightingSingleDataset(
        root=root,
        ann_file=ann_file,
        size=size,
        max_scenes=max_scenes,
    )

    return DataLoader(
        ds,
        batch_size=batch_scenes,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        collate_fn=instance_collate_fn,
    )


def build_pair_loader(
    root: str,
    ann_file: str,
    size: int = 1024,
    batch_scenes: int = 1,
    workers: int = 2,
    max_scenes: Optional[int] = None,
    pick_policy: str = "clean_vs_random",
    shuffle: bool = True,
) -> DataLoader:
    """
    Pair loader (clean vs lighting variant).

    Each batch:
      {
        "img1":    [B, 3, H, W],
        "img2":    [B, 3, H, W],
        "masks1":  list[B] of [N_i, H, W]
        "masks2":  list[B] of [N_i, H, W]
        "labels1": list[B] of [N_i]
        "labels2": list[B] of [N_i]
        "boxes1":  list[B] of [N_i, 4]
        "boxes2":  list[B] of [N_i, 4]
        "meta":    list[B] of dict
      }
    """
    ds = LightingPairDataset(
        root=root,
        ann_file=ann_file,
        size=size,
        max_scenes=max_scenes,
        pick_policy=pick_policy,
    )

    return DataLoader(
        ds,
        batch_size=batch_scenes,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        collate_fn=instance_collate_fn,
    )


def build_clean_loader(
    root: str,
    ann_file: str,
    size: int = 1024,
    batch_scenes: int = 1,
    workers: int = 2,
    max_scenes: Optional[int] = None,
    shuffle: bool = True,
) -> DataLoader:
    """
    Clean-only loader (one image per scene).

    Each batch:
      {
        "img":    [B, 3, H, W],
        "masks":  list[B] of [N_i, H, W]
        "labels": list[B] of [N_i]
        "boxes":  list[B] of [N_i, 4]
        "meta":   list[B] of dict
      }
    """
    ds = LightingCleanDataset(
        root=root,
        ann_file=ann_file,
        size=size,
        max_scenes=max_scenes,
    )

    return DataLoader(
        ds,
        batch_size=batch_scenes,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        collate_fn=instance_collate_fn,
    )