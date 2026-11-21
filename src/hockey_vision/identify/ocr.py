"""Pluggable jersey-number readers.

A backend takes a batch of torso crops and returns one :class:`OCRRead` per crop. Return
``number=None`` when nothing legible is found; that is the common case and costs nothing
downstream. Add a backend by implementing ``read`` and registering it in :func:`build_ocr`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Protocol, Sequence

import numpy as np


@dataclass(frozen=True)
class OCRRead:
    number: Optional[int]
    conf: float = 0.0


NO_READ = OCRRead(None, 0.0)


class OCRBackend(Protocol):
    def read(self, crops: Sequence[np.ndarray]) -> list[OCRRead]: ...


def parse_number(text: str, max_digits: int = 2) -> Optional[int]:
    """Keep digits only; accept 1-2 digit numbers (no leading zero except '0' and '00')."""
    digits = "".join(ch for ch in text if ch.isdigit())
    if not digits or len(digits) > max_digits:
        return None
    if len(digits) > 1 and digits[0] == "0" and digits != "00":
        return None
    return int(digits)


class NullOCR:
    """Never reads anything. Lets the identity pipeline (team color, state) run without OCR."""

    def read(self, crops: Sequence[np.ndarray]) -> list[OCRRead]:
        return [NO_READ for _ in crops]


class CallableOCR:
    """Wrap any ``fn(crop) -> (number | None, conf)``: a VLM call, a fine-tuned PARSeq, a test stub."""

    def __init__(self, fn: Callable[[np.ndarray], tuple[Optional[int], float]]) -> None:
        self.fn = fn

    def read(self, crops: Sequence[np.ndarray]) -> list[OCRRead]:
        return [OCRRead(*self.fn(c)) for c in crops]


class EasyOCRBackend:
    """EasyOCR restricted to digits. ``pip install easyocr`` (pulls torch). Off-the-shelf, so expect
    weak recall on small/blurred jerseys; it's a starting point to compare a fine-tuned reader against."""

    def __init__(self, gpu: bool = False) -> None:
        try:
            import easyocr
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ValueError("EasyOCR backend needs `pip install easyocr`") from e
        self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)

    def read(self, crops: Sequence[np.ndarray]) -> list[OCRRead]:  # pragma: no cover - needs model
        out = []
        for c in crops:
            best = NO_READ
            for _box, text, conf in self.reader.readtext(c, allowlist="0123456789", detail=1):
                n = parse_number(text)
                if n is not None and conf > best.conf:
                    best = OCRRead(n, float(conf))
            out.append(best)
        return out


OCR_BACKENDS = ("none", "easyocr")


def build_ocr(name: str, **kwargs) -> OCRBackend:
    if name == "none":
        return NullOCR()
    if name == "easyocr":
        return EasyOCRBackend(**kwargs)
    raise ValueError(f"unknown OCR backend {name!r}; choose from {', '.join(OCR_BACKENDS)}")
