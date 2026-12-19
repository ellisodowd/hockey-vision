"""Pluggable jersey-number readers.

A backend takes a batch of torso crops and returns one :class:`OCRRead` per crop. Return
``number=None`` when nothing legible is found; that is the common case and costs nothing
downstream. Add a backend by implementing ``read`` and registering it in :func:`build_ocr`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Protocol, Sequence

import numpy as np

# Local copies of the pretrained weights, so they load without the download caches. Git ignores
# models/; when a file isn't there (a fresh clone, Colab) the backends download it as before.
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
PARSEQ_PRETRAINED = MODELS_DIR / "parseq-bb5792a6.pt"
EASYOCR_DIR = MODELS_DIR / "easyocr"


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

    def __init__(self, gpu: Optional[bool] = None) -> None:
        try:
            import easyocr
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ValueError("EasyOCR backend needs `pip install easyocr`") from e
        if gpu is None:  # default: use a GPU when available (EasyOCR picks CUDA, then MPS)
            import torch
            gpu = torch.cuda.is_available() or torch.backends.mps.is_available()
        local = EASYOCR_DIR.is_dir() and any(EASYOCR_DIR.glob("*.pth"))
        self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False,
                                     **({"model_storage_directory": str(EASYOCR_DIR)} if local else {}))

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


class PARSeqBackend:
    """PARSeq scene-text recognizer (Bautista & Atienza, ECCV 2022), pretrained weights via torch.hub.

    Needs ``pip install pytorch_lightning timm nltk``; the first use downloads the hub code and a
    ~90 MB checkpoint into the torch hub cache. Decoding is restricted to digits + end-of-text, but
    the confidence is the geometric mean of each chosen token's probability under the *full*
    charset (see :func:`decode_digits`), so a crop the model thinks says letters scores low instead
    of being forced into a confident number, and 1- and 2-digit reads are scored on equal terms.

    The pretrained weights load from ``models/parseq-bb5792a6.pt`` when that file exists, else
    from torch.hub's download. For fine-tuned weights pass ``checkpoint=`` (a state_dict saved from
    the same model, e.g. by notebooks/03_train_ocr_colab.ipynb).
    """

    def __init__(self, device: Optional[str] = None, checkpoint: Optional[str] = None,
                 batch_size: int = 64, max_digits: int = 2) -> None:
        try:
            import torch
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if checkpoint is None and PARSEQ_PRETRAINED.exists():
                    checkpoint = str(PARSEQ_PRETRAINED)
                model = torch.hub.load("baudm/parseq", "parseq", pretrained=checkpoint is None,
                                       trust_repo=True, verbose=False)
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ValueError("PARSeq backend needs `pip install pytorch_lightning timm nltk`") from e
        if checkpoint:
            sd = torch.load(checkpoint, map_location="cpu")
            if all(k.startswith("model.") for k in sd):
                model.load_state_dict(sd)          # fine-tuned: the whole Lightning system
            else:
                model.model.load_state_dict(sd)    # the released pretrained file: the inner model
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available()
                                 else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model = model.eval().to(self.device)
        self.h, self.w = model.hparams.img_size
        tok = model.tokenizer
        self.eos = tok.eos_id
        self.digit_ids = [tok._stoi[d] for d in "0123456789"]
        self.keep = [self.eos] + self.digit_ids          # allowed tokens when decoding
        self.batch_size = batch_size
        self.max_digits = max_digits

    def _prep(self, crop: np.ndarray):
        import cv2
        rgb = cv2.cvtColor(cv2.resize(crop, (self.w, self.h), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
        x = self.torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
        return x.sub_(0.5).div_(0.5)  # PARSeq's normalization

    def read(self, crops: Sequence[np.ndarray]) -> list[OCRRead]:  # pragma: no cover - needs model
        torch, out = self.torch, []
        for i in range(0, len(crops), self.batch_size):
            batch = torch.stack([self._prep(c) for c in crops[i:i + self.batch_size]]).to(self.device)
            with torch.inference_mode():
                probs = self.model(batch).softmax(-1)               # (B, T, charset)
            keep = torch.tensor(self.keep, device=probs.device)
            choice = keep[probs[:, :, keep].argmax(-1)]             # best allowed token per position
            chosen_p = probs.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
            for toks, ps in zip(choice.tolist(), chosen_p.tolist()):
                digits, conf = decode_digits(toks, ps, self.eos, self.digit_ids, self.max_digits)
                n = parse_number(digits, self.max_digits)
                out.append(OCRRead(n, conf) if n is not None else NO_READ)
        return out


def decode_digits(tokens: Sequence[int], probs: Sequence[float], eos: int, digit_ids: Sequence[int],
                  max_digits: int = 2) -> tuple[str, float]:
    """Greedy token ids + their probabilities -> (digit string, confidence).

    The confidence is the *geometric mean* of the chosen tokens' probabilities, end-of-text
    included. A plain product would add one factor < 1 per digit, so "77" would score lower than
    "7" at the same per-character certainty, biasing votes toward single-digit (often partial) reads.
    """
    digits, log_sum, n = "", 0.0, 0
    for t, p in zip(tokens, probs):
        log_sum += math.log(max(p, 1e-12))
        n += 1
        if t == eos:
            break
        digits += str(digit_ids.index(t))
        if len(digits) > max_digits:
            break
    return digits, (math.exp(log_sum / n) if n else 0.0)


OCR_BACKENDS = ("none", "easyocr", "parseq")


def build_ocr(name: str, **kwargs) -> OCRBackend:
    if name == "none":
        return NullOCR()
    if name == "easyocr":
        return EasyOCRBackend(**kwargs)
    if name == "parseq":
        return PARSeqBackend(**kwargs)
    raise ValueError(f"unknown OCR backend {name!r}; choose from {', '.join(OCR_BACKENDS)}")
