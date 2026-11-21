"""Drawing helpers and a lazily-opened, optionally downscaled video writer."""
from __future__ import annotations

import colorsys
from pathlib import Path
from typing import Mapping, Optional

import cv2
import numpy as np


def color_for(key: int) -> tuple[int, int, int]:
    """Stable, well-separated BGR color for an integer key (track id or class id)."""
    h = (key * 0.61803398875) % 1.0  # golden-ratio hue stepping
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def _box(img: np.ndarray, xyxy, color, label: str, thickness: int) -> None:
    x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    if label:
        scale = max(0.5, thickness * 0.3)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)


def draw_detections(frame: np.ndarray, dets: np.ndarray, names: Mapping[int, str], thickness: int = 2) -> np.ndarray:
    """dets: (N, 6) [x1, y1, x2, y2, score, cls]."""
    img = frame.copy()
    for x1, y1, x2, y2, s, c in dets:
        _box(img, (x1, y1, x2, y2), color_for(int(c)), f"{names.get(int(c), int(c))} {s:.2f}", thickness)
    return img


def draw_tracks(
    frame: np.ndarray,
    tracks: np.ndarray,
    names: Mapping[int, str],
    thickness: int = 2,
    extra: Optional[list[str]] = None,
) -> np.ndarray:
    """tracks: (M, 7) [x1, y1, x2, y2, track_id, score, cls]. ``extra``: per-row label suffix."""
    img = frame.copy()
    multi_class = len(np.unique(tracks[:, 6])) > 1 if len(tracks) else False
    for k, (x1, y1, x2, y2, tid, s, c) in enumerate(tracks):
        label = f"{int(tid)}" + (f" {names.get(int(c), int(c))}" if multi_class else "")
        if extra is not None:
            label += f" {extra[k]}"
        _box(img, (x1, y1, x2, y2), color_for(int(tid)), label, thickness)
    return img


class VideoSink:
    """mp4 writer that opens on the first frame and optionally downscales (4K output is huge)."""

    def __init__(self, path: str | Path, fps: float, scale: float = 1.0) -> None:
        self.path = Path(path)
        self.fps = fps
        self.scale = scale
        self._writer: Optional[cv2.VideoWriter] = None

    def write(self, frame: np.ndarray) -> None:
        if self.scale != 1.0:
            frame = cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        if self._writer is None:
            h, w = frame.shape[:2]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        self._writer.write(frame)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> "VideoSink":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
