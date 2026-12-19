"""Jersey-number crops for training and testing an OCR model, built from the labeled frames.

Every labeled frame says who each player is (team + number). A number labeled on one sampled frame
belongs to that player for as long as the tracker follows them, so we track each player for a few
seconds around the sampled frame and cut a torso crop every few frames. That turns a few hundred
labeled boxes into thousands of crops, including views where a number that was hidden on the sampled
frame becomes readable. A person then reviews the crops in the OCR page (accept / correct / unreadable)
because tracks can switch players and many views won't show the number.

Layout on disk, next to project.json::

    <project>/ocr/ocr.json          crops + review labels
    <project>/ocr/crops/<id>.jpg     torso crops

Each crop (``ocr`` is present once an OCR model has read it)::

    {"id", "frame_id", "video", "frame", "dt", "box_id", "team", "cls", "xyxy",
     "suggested": "17" | "unknown",   # the number on the labeled box this track was matched to
     "label": None | "17" | "unknown", # the reviewer's answer (None = not reviewed yet)
     "source": "label" | "track",      # the labeled box itself, or a tracked view of it
     "ocr": {"model", "number": "17" | None, "conf": 0.93}}  # what the OCR model read
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import cv2
import numpy as np

from label.export import assign_splits
from label.project import UNKNOWN, LabelError, load_project

OCR_DIR = "ocr"
OCR_FILE = "ocr.json"
CROPS_DIR = "crops"
PEOPLE = ("player", "goalie")  # referees have no jersey numbers


# ---------------------------------------------------------------------- storage
def load_ocr(project_dir: str | Path) -> dict[str, Any]:
    p = Path(project_dir) / OCR_DIR / OCR_FILE
    if not p.exists():
        return {"version": 1, "crops": [], "done_frames": [], "params": {}}
    return json.loads(p.read_text())


def save_ocr(project_dir: str | Path, data: dict[str, Any]) -> None:
    d = Path(project_dir) / OCR_DIR
    d.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(data, f)
    os.replace(tmp, d / OCR_FILE)


def norm_label(v: Any) -> Optional[str]:
    """None (unreviewed), 'unknown', or a jersey number '0'-'99' as a string."""
    if v is None or v == "":
        return None
    s = str(v).strip().lower()
    if s in (UNKNOWN, "u", "?"):
        return UNKNOWN
    if s.isdigit() and 0 <= int(s) <= 99 and len(s) <= 2:
        return str(int(s)) if s != "00" else "00"
    raise LabelError(f"label must be a number 0-99 or 'unknown', got {v!r}")


def summary(data: dict[str, Any]) -> dict[str, Any]:
    crops = data["crops"]
    reviewed = [c for c in crops if c["label"] is not None]
    agree = [c for c in reviewed if c["label"] == c["suggested"]]
    return {"crops": len(crops), "reviewed": len(reviewed), "todo": len(crops) - len(reviewed),
            "readable": sum(1 for c in reviewed if c["label"] != UNKNOWN),
            "suggestion_kept": round(len(agree) / len(reviewed), 3) if reviewed else None,
            "frames_done": len(data.get("done_frames", []))}


# ---------------------------------------------------------------------- geometry
def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in a (N,4) with every box in b (M,4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match_tracks(tracks: np.ndarray, boxes: list[dict], min_iou: float = 0.5) -> dict[int, dict]:
    """Greedy one-to-one match of tracker boxes [x1,y1,x2,y2,id,...] to labeled boxes -> {track id: box}."""
    if len(tracks) == 0 or not boxes:
        return {}
    m = _iou(tracks[:, :4], np.array([b["xyxy"] for b in boxes], dtype=float))
    out: dict[int, dict] = {}
    used_t, used_b = set(), set()
    for ti, bi in sorted(np.argwhere(m >= min_iou).tolist(), key=lambda p: -m[p[0], p[1]]):
        if ti in used_t or bi in used_b:
            continue
        used_t.add(ti); used_b.add(bi)
        out[int(tracks[ti, 4])] = boxes[bi]
    return out


def isolated(boxes: np.ndarray, max_overlap: float = 0.15) -> np.ndarray:
    """Mask of boxes that overlap no other box by more than max_overlap IoU (clean crops only)."""
    m = _iou(boxes[:, :4], boxes[:, :4])
    np.fill_diagonal(m, 0)
    return (m.max(axis=1) if len(m) else np.zeros(0)) <= max_overlap


# ---------------------------------------------------------------------- generation
def _default_detector(model: str, width: int):
    from detect.detector import Detector

    from ultralytics import YOLO

    names = dict(YOLO(model).names)
    classes = "person" if "person" in [n.lower() for n in names.values()] else None  # COCO vs our fine-tune
    imgsz = min(1920, max(320, (width + 31) // 32 * 32))
    return Detector(model, imgsz=imgsz, conf=0.1, classes=classes)


def generate_crops(
    project_dir: str | Path,
    *,
    model: str = "yolo26n.pt",
    window_s: float = 2.0,
    step: int = 15,
    track_stride: int = 1,
    min_box_h: float = 40,
    games: Optional[Iterable[str]] = None,
    redo: bool = False,
    detector_factory: Optional[Callable[[int], Callable[[np.ndarray], np.ndarray]]] = None,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> dict[str, Any]:
    """Track the labeled players of every done frame for ±window_s seconds and save torso crops.

    Frames already processed are skipped (unless redo), and reviews of existing crops are kept, so
    this can be re-run after labeling more frames.
    """
    from identify.crops import torso_crop
    from track.bytetrack import ByteTracker

    project_dir = Path(project_dir)
    project = load_project(project_dir)
    data = load_ocr(project_dir)
    crops_dir = project_dir / OCR_DIR / CROPS_DIR
    crops_dir.mkdir(parents=True, exist_ok=True)
    games = set(games) if games else None
    done_frames = set() if redo else set(data.get("done_frames", []))
    todo = [f for f in project["frames"] if f["status"] == "done" and f["id"] not in done_frames
            and (games is None or f["video"] in games)
            and any(b["cls"] in PEOPLE for b in f["boxes"])]
    old = {c["id"]: c for c in data["crops"]}
    if redo:
        data["crops"] = [c for c in data["crops"] if c["frame_id"] not in {f["id"] for f in todo}]
    detectors: dict[int, Any] = {}
    new = 0
    for k, fr in enumerate(todo):
        vid = project["videos"][fr["video"]]
        if progress:
            progress(k, len(todo), fr["id"])
        w = vid["width"]
        if w not in detectors:
            detectors[w] = (detector_factory or (lambda width: _default_detector(model, width)))(w)
        detect = detectors[w]
        fps = vid["fps"] or 30.0
        half = int(round(window_s * fps))
        f0 = fr["frame"]
        start = max(0, f0 - half)
        start += (f0 - start) % track_stride  # make sure the labeled frame itself is processed
        end = min(vid["n_frames"] - 1, f0 + half)
        people = [b for b in fr["boxes"] if b["cls"] in PEOPLE]
        tracker = ByteTracker(frame_rate=fps / track_stride, class_aware=False)

        cap = cv2.VideoCapture(vid["path"])
        if not cap.isOpened():
            raise LabelError(f"can't open {vid['path']}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        pending: dict[tuple[int, int], tuple[np.ndarray, list[float]]] = {}  # (frame, track id) -> crop, box
        matched: dict[int, dict] = {}
        fi = start
        while fi <= end:
            ok, img = cap.read()
            if not ok:
                break
            if (fi - start) % track_stride == 0:
                tracks = tracker.update(detect(img), img)
                if fi == f0:
                    matched = match_tracks(tracks, people)
                    for b in people:  # the labeled box itself is always a crop
                        c = torso_crop(img, b["xyxy"])
                        if c is not None:
                            pending[(fi, -b["id"])] = (c, b["xyxy"])
                elif (fi - f0) % step == 0 and len(tracks):
                    keep = isolated(tracks) & ((tracks[:, 3] - tracks[:, 1]) >= min_box_h)
                    for t in tracks[keep]:
                        c = torso_crop(img, t[:4])
                        if c is not None:
                            pending[(fi, int(t[4]))] = (c, [round(float(v), 1) for v in t[:4]])
            fi += 1
        cap.release()

        by_box = {b["id"]: b for b in people}
        for (fidx, tid), (crop, xyxy) in sorted(pending.items()):
            if tid < 0:
                box, source = by_box[-tid], "label"
            elif tid in matched:
                box, source = matched[tid], "track"
            else:
                continue
            cid = f"{fr['id']}_b{box['id']}_f{fidx}"
            suggested = UNKNOWN if box["number"] in (None, UNKNOWN) else str(box["number"])
            cv2.imwrite(str(crops_dir / f"{cid}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            prev = old.get(cid)
            label = prev["label"] if prev else (suggested if source == "label" else None)
            if not prev or redo:
                data["crops"] = [c for c in data["crops"] if c["id"] != cid]
                data["crops"].append({
                    "id": cid, "frame_id": fr["id"], "video": fr["video"], "frame": fidx,
                    "dt": round((fidx - f0) / fps, 2), "box_id": box["id"], "team": box["team"], "cls": box["cls"],
                    "xyxy": [round(float(v), 1) for v in xyxy], "suggested": suggested, "label": label,
                    "source": source,
                })
                new += 1
        done_frames.add(fr["id"])
        data["done_frames"] = sorted(done_frames)
        data["params"] = {"model": model, "window_s": window_s, "step": step, "track_stride": track_stride,
                          "min_box_h": min_box_h}
        save_ocr(project_dir, data)  # after every frame, so an interrupted run keeps its work
    if progress:
        progress(len(todo), len(todo), "")
    save_ocr(project_dir, data)
    return {"frames": len(todo), "new_crops": new, **summary(data)}


def read_numbers(
    project_dir: str | Path,
    reader: Any,
    model_name: str,
    *,
    redo: bool = False,
    batch: int = 64,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> dict[str, Any]:
    """Run an OCR reader (``.read(crops) -> [OCRRead]``, see identify.ocr) over the crops.

    Crops this model already read are skipped unless redo, so it is cheap to re-run after generating
    more crops. The read is stored on each crop as ``ocr``; reviews are untouched.
    """
    project_dir = Path(project_dir)
    data = load_ocr(project_dir)
    crops_dir = project_dir / OCR_DIR / CROPS_DIR
    todo = [c for c in data["crops"] if redo or (c.get("ocr") or {}).get("model") != model_name]
    for i in range(0, len(todo), batch):
        if progress:
            progress(i, len(todo), "")
        pairs = [(c, cv2.imread(str(crops_dir / f"{c['id']}.jpg"))) for c in todo[i:i + batch]]
        pairs = [(c, im) for c, im in pairs if im is not None]
        for (c, _), r in zip(pairs, reader.read([im for _, im in pairs])):
            c["ocr"] = {"model": model_name, "number": None if r.number is None else str(r.number),
                        "conf": round(float(r.conf), 3)}
        save_ocr(project_dir, data)
    if progress:
        progress(len(todo), len(todo), "")
    return {"read": len(todo), "with_number": sum(1 for c in todo if (c.get("ocr") or {}).get("number"))}


# ---------------------------------------------------------------------- review
def sorted_crops(data: dict[str, Any]) -> list[dict]:
    """Group each player's crops together (frame, box, time) so a reviewer sees one player at a time."""
    return sorted(data["crops"], key=lambda c: (c["video"], c["frame_id"], c["box_id"], c["dt"]))


def set_label(project_dir: str | Path, data: dict[str, Any], crop_id: str, label: Any) -> dict[str, Any]:
    for c in data["crops"]:
        if c["id"] == crop_id:
            c["label"] = norm_label(label)
            save_ocr(project_dir, data)
            return c
    raise LabelError(f"no crop {crop_id!r}")


# ---------------------------------------------------------------------- export
def export_ocr(
    project_dir: str | Path,
    out: str | Path,
    *,
    test_games: Iterable[str] = (),
    val_games: Iterable[str] = (),
    val_frac: float = 0.15,
    include_unknown: bool = True,
) -> dict[str, Any]:
    """Write reviewed crops as <out>/<split>/<crop id>.jpg plus labels.csv (path,label,...).

    Splits follow the source frames with the same rule as the detector export, so a crop is never in
    a different split from the frame it came from.
    """
    project_dir, out = Path(project_dir), Path(out)
    project = load_project(project_dir)
    data = load_ocr(project_dir)
    splits = assign_splits([f for f in project["frames"] if f["status"] == "done"],
                           test_games=test_games, val_games=val_games, val_frac=val_frac)
    rows = [c for c in data["crops"] if c["label"] is not None and c["frame_id"] in splits
            and (include_unknown or c["label"] != UNKNOWN)]
    if not rows:
        raise LabelError("no reviewed crops to export yet")
    if out.exists():
        shutil.rmtree(out)
    counts: dict[str, dict[str, int]] = {}
    with open(_mk(out) / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "split", "video", "frame", "team", "cls", "source", "crop_id",
                    "ocr_number", "ocr_conf", "ocr_model"])
        for c in rows:
            split = splits[c["frame_id"]]
            rel = f"{split}/{c['id']}.jpg"
            shutil.copyfile(project_dir / OCR_DIR / CROPS_DIR / f"{c['id']}.jpg", _mk(out / split) / f"{c['id']}.jpg")
            r = c.get("ocr") or {}
            w.writerow([rel, c["label"], split, c["video"], c["frame"], c["team"], c["cls"], c["source"], c["id"],
                        r.get("number") or "", r.get("conf", ""), r.get("model", "")])
            s = counts.setdefault(split, {"crops": 0, "readable": 0})
            s["crops"] += 1
            s["readable"] += c["label"] != UNKNOWN
    return {"out": str(out), "splits": counts, "crops": len(rows)}


def _mk(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p
