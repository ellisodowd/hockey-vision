"""Crop the jersey (torso) region out of a player box."""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def torso_crop(
    frame: np.ndarray,
    xyxy,
    *,
    top: float = 0.15,
    bottom: float = 0.60,
    pad_x: float = 0.10,
    upscale_to: Optional[int] = 128,
) -> Optional[np.ndarray]:
    """Slice the band of the box where hockey numbers sit (back / shoulders), padded sideways.

    ``top``/``bottom`` are fractions of box height. The crop is upscaled so its height is at
    least ``upscale_to`` px, since far-side players are only ~40-100 px tall at 4K.
    Returns None for degenerate boxes.
    """
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in xyxy[:4])
    w, h = x2 - x1, y2 - y1
    if w < 4 or h < 8:
        return None
    cx1 = int(max(0, x1 - pad_x * w))
    cx2 = int(min(W, x2 + pad_x * w))
    cy1 = int(max(0, y1 + top * h))
    cy2 = int(min(H, y1 + bottom * h))
    if cx2 - cx1 < 2 or cy2 - cy1 < 2:
        return None
    crop = frame[cy1:cy2, cx1:cx2]
    if upscale_to and crop.shape[0] < upscale_to:
        s = upscale_to / crop.shape[0]
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    return crop


def sharpness(crop: np.ndarray, height: int = 64) -> float:
    """Blur score: variance of the Laplacian divided by the variance of the pixels, on the crop
    resized to a fixed ``height``. High when edges are crisp, low under motion blur. Dividing by
    the pixel variance makes it independent of contrast (a dark jersey is not "blurrier" than a
    white one), and the fixed size makes it comparable across box sizes. 0 for a flat crop."""
    if crop is None or crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    s = height / gray.shape[0]
    gray = cv2.resize(gray, (max(1, int(round(gray.shape[1] * s))), height), interpolation=cv2.INTER_AREA)
    gray = gray.astype(np.float64)
    v = gray.var()
    return float(cv2.Laplacian(gray, cv2.CV_64F).var() / v) if v > 1e-6 else 0.0


def jersey_color(frame: np.ndarray, xyxy) -> Optional[np.ndarray]:
    """Median Lab color of the central torso, a cheap team-color feature (3,) float32.

    Uses the middle half of the box width so ice/boards at the box edges contribute little.
    """
    x1, y1, x2, y2 = (float(v) for v in xyxy[:4])
    w, h = x2 - x1, y2 - y1
    H, W = frame.shape[:2]
    cx1, cx2 = int(max(0, x1 + 0.25 * w)), int(min(W, x2 - 0.25 * w))
    cy1, cy2 = int(max(0, y1 + 0.2 * h)), int(min(H, y1 + 0.55 * h))
    if cx2 - cx1 < 2 or cy2 - cy1 < 2:
        return None
    lab = cv2.cvtColor(frame[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return np.median(lab, axis=0).astype(np.float32)
