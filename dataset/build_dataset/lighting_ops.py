
import math
import random
from typing import Dict, List, Tuple
import numpy as np


# =============================
# Basic helpers
# =============================

def _clip01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


def _srgb_to_linear(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    a = 0.055
    return np.where(u <= 0.04045, u / 12.92, ((u + a) / (1 + a)) ** 2.4)


def _linear_to_srgb(l: np.ndarray) -> np.ndarray:
    l = np.clip(l, 0.0, 1.0)
    a = 0.055
    return np.where(l <= 0.0031308, 12.92 * l, (1 + a) * np.power(l, 1 / 2.4) - a)


# =============================
# Lighting operations
# =============================

def op_exposure_ev(rgb_uint8: np.ndarray, ev: float = 0.0) -> np.ndarray:
    """Apply exposure change in EV (stops)."""
    x = rgb_uint8.astype(np.float32) / 255.0
    lin = _srgb_to_linear(x)
    lin = _clip01(lin * (2.0 ** float(ev)))
    out = (_linear_to_srgb(lin) * 255.0).astype(np.uint8)
    return out


def op_shadow(rgb: np.ndarray, angle_deg: float = 60.0, strength: float = 0.5, sharpness: float = 1.3) -> np.ndarray:
    h, w = rgb.shape[:2]
    theta = math.radians(angle_deg)

    dir_vec = np.array([math.cos(theta), math.sin(theta)], dtype=np.float32)

    yy, xx = np.mgrid[0:h, 0:w]
    coords = np.stack([(xx - w / 2) / w, (yy - h / 2) / h], axis=-1)

    proj = coords @ dir_vec
    proj = (proj - proj.min()) / (proj.max() - proj.min() + 1e-6)

    mask = 1.0 - float(strength) * (proj ** float(sharpness))
    x = rgb.astype(np.float32) / 255.0
    x = _clip01(x * mask[..., None])
    return (x * 255.0).astype(np.uint8)


def op_warm(rgb_uint8: np.ndarray, k: float = 0.10) -> np.ndarray:
    x = rgb_uint8.astype(np.float32) / 255.0
    scale = np.array([1.0 + 0.6 * k, 1.0, 1.0 - 0.6 * k], dtype=np.float32)
    y = _clip01(x * scale)
    return (y * 255.0).astype(np.uint8)


def op_cool(rgb_uint8: np.ndarray, k: float = 0.10) -> np.ndarray:
    x = rgb_uint8.astype(np.float32) / 255.0
    k = abs(k)
    scale = np.array([1.0 - 0.6 * k, 1.0, 1.0 + 0.6 * k], dtype=np.float32)
    y = _clip01(x * scale)
    return (y * 255.0).astype(np.uint8)


def op_vignette(rgb_uint8: np.ndarray, strength: float = 0.30, power: float = 2.0,
                cx_ratio: float = 0.5, cy_ratio: float = 0.5) -> np.ndarray:
    x = rgb_uint8.astype(np.float32) / 255.0
    h, w = x.shape[:2]
    cx, cy = w * float(cx_ratio), h * float(cy_ratio)

    yy, xx = np.mgrid[0:h, 0:w]
    rx = (xx - cx) / max(1.0, w / 2)
    ry = (yy - cy) / max(1.0, h / 2)
    r = np.sqrt(rx * rx + ry * ry)
    r = _clip01(r)

    mask = 1.0 - float(strength) * (r ** float(power))
    y = _clip01(x * mask[..., None])
    return (y * 255.0).astype(np.uint8)


def op_contrast(rgb_uint8: np.ndarray, factor: float = 1.2, per_channel: bool = True) -> np.ndarray:
    x = rgb_uint8.astype(np.float32) / 255.0

    if per_channel:
        m = x.mean(axis=(0, 1), keepdims=True)
    else:
        m = np.full((1, 1, 3), x.mean(), dtype=x.dtype)

    y = (x - m) * float(factor) + m
    y = _clip01(y)
    return (y * 255.0).astype(np.uint8)


def op_gamma(rgb_uint8: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    x = rgb_uint8.astype(np.float32) / 255.0
    inv_gamma = 1.0 / max(gamma, 1e-6)
    y = _clip01(x ** inv_gamma)
    return (y * 255.0).astype(np.uint8)


def apply_brightness(rgb: np.ndarray, percent: float) -> np.ndarray:
    arr = rgb.astype(np.float32) / 255.0
    factor = 1.0 + percent / 100.0
    arr = np.clip(arr * factor, 0.0, 1.0)
    return (arr * 255.0).astype(np.uint8)


# =============================
# Random lighting pipeline
# =============================

LIGHTING_OPS = ["exposure", "shadow", "warm", "cool", "vignette", "contrast", "gamma", "brightness"]


def apply_random_lighting(rgb: np.ndarray, rng: random.Random) -> Tuple[np.ndarray, Dict]:
    """Apply a random combination of lighting operations to an RGB image.

    Returns: (variant_image, metadata_dict_describing_ops)
    """
    ops_applied: List[Dict] = []
    out = rgb.copy()

    # Randomly decide how many operations to apply (at least 1)
    num_ops = rng.randint(1, min(3, len(LIGHTING_OPS)))
    ops = rng.sample(LIGHTING_OPS, k=num_ops)

    for op_name in ops:
        if op_name == "exposure":
            ev = rng.uniform(-1.5, 1.5)
            out = op_exposure_ev(out, ev=ev)
            ops_applied.append({"op": "exposure", "ev": ev})

        elif op_name == "shadow":
            angle = rng.uniform(0, 180)
            strength = rng.uniform(0.3, 0.7)
            sharpness = rng.uniform(1.0, 3.0)
            out = op_shadow(out, angle_deg=angle, strength=strength, sharpness=sharpness)
            ops_applied.append({"op": "shadow", "angle": angle, "strength": strength, "sharpness": sharpness})

        elif op_name == "warm":
            k = rng.uniform(0.05, 0.2)
            out = op_warm(out, k=k)
            ops_applied.append({"op": "warm", "k": k})

        elif op_name == "cool":
            k = rng.uniform(0.05, 0.2)
            out = op_cool(out, k=k)
            ops_applied.append({"op": "cool", "k": k})

        elif op_name == "vignette":
            strength = rng.uniform(0.2, 0.6)
            power = rng.uniform(1.8, 3.0)
            cx_ratio = rng.uniform(0.45, 0.55)
            cy_ratio = rng.uniform(0.45, 0.55)
            out = op_vignette(out, strength=strength, power=power, cx_ratio=cx_ratio, cy_ratio=cy_ratio)
            ops_applied.append({
                "op": "vignette",
                "strength": strength,
                "power": power,
                "cx_ratio": cx_ratio,
                "cy_ratio": cy_ratio,
            })

        elif op_name == "contrast":
            factor = rng.uniform(0.7, 1.4)
            out = op_contrast(out, factor=factor, per_channel=True)
            ops_applied.append({"op": "contrast", "factor": factor})

        elif op_name == "gamma":
            gamma = rng.uniform(0.7, 1.4)
            out = op_gamma(out, gamma=gamma)
            ops_applied.append({"op": "gamma", "gamma": gamma})

        elif op_name == "brightness":
            percent = rng.uniform(-40.0, 40.0)
            out = apply_brightness(out, percent=percent)
            ops_applied.append({"op": "brightness", "percent": percent})

    return out, {"ops": ops_applied}


if __name__ == "__main__":
    import cv2

    rng = random.Random(1234)

    image_address = ""
    img = cv2.imread(image_address, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    variant, meta = apply_random_lighting(img, rng)
    print("Applied operations:", meta)
    cv2.imwrite("variant.jpg", variant)
