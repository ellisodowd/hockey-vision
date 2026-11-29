"""Thin wrapper around an Ultralytics YOLO model that returns plain numpy arrays."""
from __future__ import annotations

from typing import Optional

import numpy as np

EMPTY_DETS = np.zeros((0, 6), dtype=np.float32)


def resolve_classes(spec: Optional[str], names: dict[int, str]) -> Optional[list[int]]:
    """'person,sports ball' or '0,32' -> [0, 32]. None / '' / 'all' -> None (keep every class)."""
    if spec is None or spec.strip().lower() in ("", "all"):
        return None
    by_name = {v.lower(): k for k, v in names.items()}
    out = []
    for tok in (t.strip() for t in spec.split(",")):
        if not tok:
            continue
        if tok.isdigit():
            if int(tok) not in names:
                raise ValueError(f"class id {tok} not in model (has {len(names)} classes)")
            out.append(int(tok))
        elif tok.lower() in by_name:
            out.append(by_name[tok.lower()])
        else:
            raise ValueError(f"unknown class {tok!r}; model classes include: {', '.join(list(names.values())[:10])}, ...")
    return out


def results_to_array(r) -> np.ndarray:
    """Ultralytics Results -> (N, 6) float32 [x1, y1, x2, y2, score, cls]."""
    b = r.boxes
    if b is None or len(b) == 0:
        return EMPTY_DETS.copy()
    return np.concatenate(
        [b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None], b.cls.cpu().numpy()[:, None]], axis=1
    ).astype(np.float32)


def default_device() -> str:
    """CUDA if available, else Apple-silicon MPS, else CPU. Ultralytics only auto-picks CUDA."""
    import torch

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Detector:
    def __init__(
        self,
        model_path: str,
        *,
        imgsz: int = 1920,
        conf: float = 0.25,
        iou: float = 0.7,
        classes: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        from ultralytics import YOLO  # lazy: heavy import

        self.model = YOLO(model_path)
        self.device = device or default_device()
        self.names: dict[int, str] = dict(self.model.names)
        self.classes = resolve_classes(classes, self.names)
        self.kw = dict(imgsz=imgsz, conf=conf, iou=iou, classes=self.classes, device=self.device, verbose=False)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        return results_to_array(self.model.predict(frame, **self.kw)[0])

    def track_ultralytics(self, frame: np.ndarray, tracker_cfg: str) -> np.ndarray:
        """Ultralytics' built-in tracker (baseline). Returns (M, 7) [x1, y1, x2, y2, id, score, cls]."""
        r = self.model.track(frame, persist=True, tracker=tracker_cfg, **self.kw)[0]
        b = r.boxes
        if b is None or b.id is None or len(b) == 0:
            return np.zeros((0, 7), dtype=np.float32)
        return np.concatenate(
            [b.xyxy.cpu().numpy(), b.id.cpu().numpy()[:, None], b.conf.cpu().numpy()[:, None], b.cls.cpu().numpy()[:, None]],
            axis=1,
        ).astype(np.float32)
