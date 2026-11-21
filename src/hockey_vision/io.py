"""Frame sources: iterate (frame_idx, BGR frame) over a video, a single image, or a folder of images."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Seek with CAP_PROP_POS_FRAMES only when jumping further than this; otherwise grab() forward,
# which is cheaper and frame-accurate on most codecs.
_SEEK_THRESHOLD = 30


@dataclass
class SourceInfo:
    path: Path
    kind: str  # "video" | "images"
    fps: float
    width: int
    height: int
    n_frames: int


class FrameSource:
    """Iterable of ``(frame_idx, frame)`` with 0-based indices into the original source.

    Frame selection, applied in order:
      1. the ``[start, end)`` window,
      2. either ``n_frames`` evenly spaced frames (what the explore notebook does) or every ``stride``-th frame,
      3. a ``max_frames`` cap.
    """

    def __init__(
        self,
        source: str | Path,
        *,
        start: int = 0,
        end: Optional[int] = None,
        stride: int = 1,
        n_frames: Optional[int] = None,
        max_frames: Optional[int] = None,
    ) -> None:
        self.path = Path(source)
        if not self.path.exists():
            raise FileNotFoundError(f"source not found: {source}")
        if stride < 1:
            raise ValueError("stride must be >= 1")

        suffix = self.path.suffix.lower()
        self._images: Optional[list[Path]]
        if self.path.is_dir():
            self._images = sorted(p for p in self.path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
            if not self._images:
                raise ValueError(f"no images found in {source}")
        elif suffix in IMAGE_EXTS:
            self._images = [self.path]
        elif suffix in VIDEO_EXTS:
            self._images = None
        else:
            raise ValueError(f"unsupported source type: {source}")

        if self._images is None:
            cap = cv2.VideoCapture(str(self.path))
            if not cap.isOpened():
                raise ValueError(f"cannot open video: {source}")
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            kind = "video"
        else:
            first = cv2.imread(str(self._images[0]))
            if first is None:
                raise ValueError(f"cannot read image: {self._images[0]}")
            h, w = first.shape[:2]
            fps, n, kind = 30.0, len(self._images), "images"

        self.info = SourceInfo(self.path, kind, float(fps), w, h, n)
        self.stride = stride

        end = n if end is None else min(end, n)
        if start >= end:
            raise ValueError(f"empty frame window [{start}, {end})")
        if n_frames:
            span = end - 1 - start
            ids = sorted({start + round(i * span / max(n_frames - 1, 1)) for i in range(n_frames)})
        else:
            ids = list(range(start, end, stride))
        if max_frames:
            ids = ids[:max_frames]
        self.frame_ids: list[int] = ids

    @property
    def effective_fps(self) -> float:
        """Frame rate of the selected frames (matters for tracker motion/timeouts when striding)."""
        return self.info.fps / self.stride

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        if self._images is not None:
            for i in self.frame_ids:
                img = cv2.imread(str(self._images[i]))
                if img is not None:
                    yield i, img
            return

        cap = cv2.VideoCapture(str(self.path))
        try:
            pos = 0  # index of the next frame read() would return
            for i in self.frame_ids:
                if i - pos > _SEEK_THRESHOLD or i < pos:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                    pos = i
                while pos < i:
                    cap.grab()
                    pos += 1
                ok, frame = cap.read()
                pos += 1
                if not ok:  # container frame counts can overestimate; stop quietly
                    break
                yield i, frame
        finally:
            cap.release()
