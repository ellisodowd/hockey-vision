"""Detector checkpoints the labeler can pre-label with, and a wrapper that speaks the project's classes.

A COCO model (yolo26n.pt) only knows "person", so its boxes come in as ``player``. A fine-tune trained
on our export (classes player/goalie/referee) also fills in the class, which saves the reviewer a click
on every goalie and referee.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from label.project import CLASSES, LabelError

DEFAULT_MODEL = "yolo26n.pt"
_SEARCH = ("*.pt", "models/*.pt", "out/*.pt", "out/**/weights/*.pt", "runs/**/weights/*.pt")
_NOT_DETECTORS = ("parseq",)  # OCR checkpoints share the folder


def list_models(root: str | Path) -> list[str]:
    """Detector checkpoints under the repo, as forward-slash paths relative to root (newest first)."""
    root = Path(root)
    found: dict[str, float] = {}
    for pat in _SEARCH:
        for p in root.glob(pat):
            if p.is_file() and not any(s in p.name.lower() for s in _NOT_DETECTORS):
                found[p.relative_to(root).as_posix()] = p.stat().st_mtime
    if DEFAULT_MODEL not in found and not any(Path(m).name == DEFAULT_MODEL for m in found):
        found[DEFAULT_MODEL] = 0.0  # Ultralytics downloads it on first use
    return sorted(found, key=lambda m: -found[m])


PARSEQ_PRETRAINED = "parseq-pretrained"  # stands for the released weights when models/ has no copy
_PRETRAINED_FILE = "parseq-bb5792a6.pt"


def list_ocr_models(root: str | Path) -> list[str]:
    """PARSeq checkpoints: fine-tunes newest first, then the pretrained weights."""
    root = Path(root)
    found: dict[str, float] = {}
    for pat in _SEARCH:
        for p in root.glob(pat):
            if p.is_file() and "parseq" in p.name.lower():
                found[p.relative_to(root).as_posix()] = p.stat().st_mtime
    pre = [m for m in found if Path(m).name == _PRETRAINED_FILE] or [PARSEQ_PRETRAINED]
    return sorted((m for m in found if m not in pre), key=lambda m: -found[m]) + pre


def resolve_ocr_model(model: str, root: str | Path) -> str | None:
    """Checkpoint path for PARSeqBackend, or None for the pretrained weights."""
    if model == PARSEQ_PRETRAINED:
        return None
    p = Path(root) / model
    if p.is_file():
        return str(p)
    if Path(model).is_file():
        return model
    raise LabelError(f"OCR model {model} not found")


def resolve_model(model: str, root: str | Path) -> str:
    """A path the detector can load: relative to root if it exists there, else as given."""
    model = (model or DEFAULT_MODEL).strip()
    p = Path(root) / model
    if p.is_file():
        return str(p)
    if Path(model).is_file() or Path(model).name == model:  # bare names: Ultralytics downloads them
        return model
    raise LabelError(f"model {model} not found")


class ProjectDetector:
    """Wraps a Detector so the cls column is an index into CLASSES (COCO 'person' -> player)."""

    def __init__(self, model: str, *, width: int, conf: float = 0.25) -> None:
        from detect.detector import Detector

        from ultralytics import YOLO

        names = {int(k): str(v).lower() for k, v in YOLO(model).names.items()}
        if "person" in names.values():
            spec, cls_map = "person", {k: 0 for k, v in names.items() if v == "person"}
        else:
            known = {k: CLASSES.index(v) for k, v in names.items() if v in CLASSES}
            if not known:
                raise LabelError(f"{Path(model).name} has none of the classes {CLASSES} (or COCO 'person')")
            spec, cls_map = ",".join(str(k) for k in known), known
        imgsz = min(1920, max(320, (width + 31) // 32 * 32))
        self.model = model
        self.fine_tuned = spec != "person"
        self.cls_map = cls_map
        self.det = Detector(model, imgsz=imgsz, conf=conf, classes=spec)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        d = self.det(frame)
        if len(d):
            d[:, 5] = [self.cls_map.get(int(c), 0) for c in d[:, 5]]
        return d

