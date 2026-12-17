"""
sam23_adapter.py
================
Drive SAM 2.1 and SAM 3 through the same prompted-segmentation protocol used
for SAM and HQ-SAM, so their rows are comparable to the existing table.

Why an adapter is needed
------------------------
evaluation_sam.py talks to a model through exactly two functions,
``encode_image(model, img) -> handle`` and
``decode_single(model, handle, pt256, lab, box256) -> (logit_1x1x256x256, conf)``.
Stock SAM and HQ-SAM both satisfy that via ``sam.image_encoder`` /
``sam.mask_decoder``.  SAM 2's Hiera encoder returns multi-scale features and
SAM 3's promptable path lives in its tracker sub-model, so neither exposes that
seam.  These wrappers re-present them in the same shape, which lets us reuse
evaluation_sam.evaluate() verbatim — identical prompt sampling, identical IoU,
identical prompted-mAP definition.

What is compared
----------------
These are *reference rows*, not an apples-to-apples method comparison:
different backbones, parameter counts, and training data (SA-V).  SAM 3 is
additionally concept/text-promptable, but we deliberately drive it with the
same point+box geometry prompts as every other row — its Sam3Tracker branch —
so the protocol is held fixed.  A caption should say so.

Environment
-----------
Runs in the separate `sam23` conda env (torch 2.13 / transformers 5.x); the
`iclight` env cannot host these models without replacing its torch.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

# Prompts are sampled in a 256x256 space (see sample_prompt_from_mask); the
# loader hands us images at IMG_SIDE, so prompt coords scale by IMG_SIDE/256.
MASK_SIDE = 256


class _EncoderShim:
    """evaluate() reads `sam.image_encoder.img_size`; give it something real."""

    def __init__(self, img_size: int):
        self.img_size = img_size


class Sam2Wrapper(torch.nn.Module):
    """SAM 2.1 via transformers Sam2Model + Sam2Processor."""

    def __init__(self, model_id: str = "facebook/sam2.1-hiera-base-plus",
                 device: torch.device = torch.device("cuda"),
                 img_side: int = 1024):
        super().__init__()
        from transformers import Sam2Model, Sam2Processor
        self.model     = Sam2Model.from_pretrained(model_id).to(device).eval()
        self.processor = Sam2Processor.from_pretrained(model_id)
        self.device    = device
        self.img_side  = img_side
        self.image_encoder = _EncoderShim(img_side)

    # -- protocol ---------------------------------------------------------
    def encode(self, image_3hw: torch.Tensor):
        """Cache the processed image; SAM 2 fuses prompts with vision features."""
        img = _to_uint8_hwc(image_3hw)
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            emb = self.model.get_image_embeddings(inputs["pixel_values"])
        return {"emb": emb, "hw": img.shape[:2]}

    def decode(self, handle, pt256, lab, box256) -> Tuple[torch.Tensor, float]:
        h, w = handle["hw"]
        pts, labels, box = _scale_prompts(pt256, lab, box256, handle["hw"])
        # images=None means the processor cannot infer the frame size, so the
        # original size must be supplied for prompt normalisation.
        inputs = self.processor(
            images=None, input_points=[[pts]], input_labels=[[labels]],
            input_boxes=[[box]], original_sizes=[[h, w]], return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            out = self.model(
                input_points=inputs.get("input_points"),
                input_labels=inputs.get("input_labels"),
                input_boxes=inputs.get("input_boxes"),
                image_embeddings=handle["emb"],
                multimask_output=True,
            )
        return _best_mask(out.pred_masks, out.iou_scores)


class Sam3Wrapper(torch.nn.Module):
    """
    SAM 3 via transformers Sam3TrackerModel.

    facebook/sam3 is published as a Sam3VideoModel; Sam3TrackerModel pulls the
    promptable-image tracker out of that checkpoint (verified: 0 missing, 0
    unexpected, 0 mismatched keys).  The transformers type warning about
    sam3_video -> sam3_tracker is expected and benign for that reason.
    """

    def __init__(self, model_id: str = "facebook/sam3",
                 device: torch.device = torch.device("cuda"),
                 img_side: int = 1024):
        super().__init__()
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor
        self.model = Sam3TrackerModel.from_pretrained(
            model_id, dtype=torch.float32).to(device).eval()
        self.processor = Sam3TrackerProcessor.from_pretrained(model_id)
        self.device    = device
        self.img_side  = img_side
        self.image_encoder = _EncoderShim(img_side)

    def encode(self, image_3hw: torch.Tensor):
        img = _to_uint8_hwc(image_3hw)
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            emb = self.model.get_image_embeddings(inputs["pixel_values"])
        return {"emb": emb, "hw": img.shape[:2]}

    def decode(self, handle, pt256, lab, box256) -> Tuple[torch.Tensor, float]:
        h, w = handle["hw"]
        pts, labels, box = _scale_prompts(pt256, lab, box256, handle["hw"])
        # images=None means the processor cannot infer the frame size, so the
        # original size must be supplied for prompt normalisation.
        inputs = self.processor(
            images=None, input_points=[[pts]], input_labels=[[labels]],
            input_boxes=[[box]], original_sizes=[[h, w]], return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            out = self.model(
                input_points=inputs.get("input_points"),
                input_labels=inputs.get("input_labels"),
                input_boxes=inputs.get("input_boxes"),
                image_embeddings=handle["emb"],
                multimask_output=True,
            )
        return _best_mask(out.pred_masks, out.iou_scores)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _to_uint8_hwc(image_3hw: torch.Tensor) -> np.ndarray:
    """Loader gives float CHW in [0,1]; processors want uint8 HWC RGB."""
    a = image_3hw.detach().cpu().float()
    if a.max() <= 1.5:
        a = a * 255.0
    return a.clamp(0, 255).byte().permute(1, 2, 0).numpy()


def _scale_prompts(pt256, lab, box256, hw):
    """Map prompts from the 256x256 mask space onto the actual image size."""
    h, w = hw
    sx, sy = w / MASK_SIDE, h / MASK_SIDE
    pts = [[float(p[0]) * sx, float(p[1]) * sy] for p in pt256.tolist()]
    labels = [int(v) for v in lab.tolist()]
    x1, y1, x2, y2 = [float(v) for v in box256[0].tolist()]
    box = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
    return pts, labels, box


def _best_mask(pred_masks: torch.Tensor,
               iou_scores: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """
    Pick the highest-IoU-scored mask and return it as a [1,1,256,256] logit,
    matching what decode_single() returns for SAM/HQ-SAM.

    evaluate() applies sigmoid to this, so we must return LOGITS. Masks are
    resized in logit space, which is what SAM's own 256->image upscaling does.
    """
    m = pred_masks
    while m.dim() > 4:            # (B, obj, K, H, W) -> (B*obj, K, H, W)
        m = m.squeeze(0)
    s = iou_scores.reshape(-1)
    best = int(torch.argmax(s).item())
    logit = m[0, best][None, None].float()
    if logit.shape[-2:] != (MASK_SIDE, MASK_SIDE):
        logit = F.interpolate(logit, size=(MASK_SIDE, MASK_SIDE),
                              mode="bilinear", align_corners=False)
    return logit, float(s[best].item())


# ---------------------------------------------------------------------------
# functions injected into evaluation_sam so evaluate() drives these models
# ---------------------------------------------------------------------------

def encode_image(model, image_3hw: torch.Tensor, img_size: int = 1024):
    return model.encode(image_3hw)


def decode_single(model, handle, pt256, lab, box256, use_neg: bool = True):
    return model.decode(handle, pt256, lab, box256)


def build(model_key: str, device: torch.device):
    if model_key == "sam2":
        return Sam2Wrapper(device=device)
    if model_key == "sam3":
        return Sam3Wrapper(device=device)
    raise ValueError(f"unknown model_key={model_key!r} (want sam2|sam3)")
