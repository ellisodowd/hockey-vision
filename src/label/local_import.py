"""The in-browser labeler (static/local.html): build it for hosting, and import the labels it exports.

Labelers open the hosted page, pick a game video on their own computer, label in the browser and
download a JSON file (format ``hv-label-local/1``). The file holds labels, not images: each frame's
time in the video plus a small grayscale thumbnail. ``import_labels`` finds the same frames in your
copy of the video (checked against the thumbnail), saves them as JPEGs and adds them to the project.
"""
from __future__ import annotations

import base64
import json
import shutil
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from label.project import (CLASSES, FRAMES_DIR, LabelError, UNKNOWN, clean_box, frame_id_for, load_project,
                           save_project)
from label.sample import check_game_name, merge_game, probe_video

FORMAT = "hv-label-local/1"
STATIC = Path(__file__).parent / "static"
THUMB = (128, 64)
PART_BYTES = 20 * 1024 * 1024  # model file chunk size, under static hosts' per-file limits
MATCH_WINDOW = 2   # frames either side of the expected index to compare
MAX_THUMB_DIFF = 12.0  # mean abs gray difference above which a frame is reported as a poor match


def build_web(out: str | Path, model: str | Path) -> Path:
    """Write a static site (index.html, local.js, model.onnx) for any static host."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    html = (STATIC / "index.html").read_text()
    marker = "<script>\n\"use strict\";"
    if marker not in html:
        raise LabelError("index.html changed: can't find the main script to insert local.js before")
    html = html.replace(marker, '<script src="local.js"></script>\n' + marker, 1)
    # Server-only buttons: the jersey-crop review page.
    html = html.replace('<button id="ocrBtn"', '<button id="ocrBtn" hidden', 1)
    html = html.replace('title="Export a training dataset">Export<', 'title="Download your labels to send back">Send labels<', 1)
    (out / "index.html").write_text(html)
    shutil.copy(STATIC / "local.js", out / "local.js")
    model = Path(model)
    if model.suffix == ".pt":
        onnx = model.with_suffix(".onnx")
        if not onnx.exists() or onnx.stat().st_mtime < model.stat().st_mtime:
            from ultralytics import YOLO
            onnx = Path(YOLO(str(model)).export(format="onnx", imgsz=1280, simplify=True, opset=17))
        model = onnx
    # Static hosts cap file size (Cloudflare Workers: 25 MiB), so ship the model in parts the page joins.
    for old in out.glob("model.onnx*"):
        old.unlink()
    data = model.read_bytes()
    parts = []
    for i in range(0, len(data), PART_BYTES):
        name = f"model.onnx.part{len(parts)}"
        (out / name).write_bytes(data[i:i + PART_BYTES])
        parts.append(name)
    (out / "model.json").write_text(json.dumps({"parts": parts, "bytes": len(data), "source": model.name}))
    return out


def _thumb(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(frame, THUMB, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.int16)


def _decode_thumb(s: str) -> np.ndarray:
    a = np.frombuffer(base64.b64decode(s), dtype=np.uint8)
    if a.size != THUMB[0] * THUMB[1]:
        raise LabelError("bad thumbnail in labels file")
    return a.reshape(THUMB[1], THUMB[0]).astype(np.int16)


def import_labels(
    labels_file: str | Path,
    project_dir: str | Path,
    videos: dict[Optional[str], str | Path],
    *,
    include_todo: bool = False,
    overwrite: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Add the frames in a browser labels file to the project.

    ``videos`` maps game name -> video path; the key ``None`` means "the only game in the file".
    Done frames are imported (plus todo frames with ``include_todo``); removed frames never are.
    """
    labels_file = Path(labels_file)
    data = json.loads(labels_file.read_text())
    if data.get("format") != FORMAT:
        raise LabelError(f"{labels_file.name} isn't a browser labels file ({FORMAT})")
    games = data.get("videos", {})
    if None in videos:
        if len(games) != 1:
            raise LabelError(f"the file has {len(games)} games ({', '.join(games)}): pass --video GAME=PATH for each")
        videos = {next(iter(games)): videos[None]}
    project_dir = Path(project_dir)
    project = load_project(project_dir)
    have = {f["id"]: f for f in project["frames"]}
    frames_dir = project_dir / FRAMES_DIR
    frames_dir.mkdir(parents=True, exist_ok=True)
    keep = {"done"} | ({"todo"} if include_todo else set())
    summary: dict[str, Any] = {"labeler": data.get("labeler"), "games": {}}

    for game, meta in games.items():
        todo = [f for f in data["frames"] if f["video"] == game and f["status"] in keep]
        if not todo:
            continue
        if game not in videos:
            log(f"{game}: skipped, no --video given for it ({len(todo)} frames)")
            continue
        check_game_name(game)
        video = Path(videos[game]).resolve()
        if meta.get("file_size") and video.stat().st_size != meta["file_size"]:
            raise LabelError(f"{video.name} is {video.stat().st_size} bytes, but {game} was labeled on "
                             f"{meta.get('file_name')} ({meta['file_size']} bytes): not the same file")
        info = probe_video(video)
        if (info["width"], info["height"]) != (meta["width"], meta["height"]):
            raise LabelError(f"{video.name} is {info['width']}x{info['height']}, labels are for {meta['width']}x{meta['height']}")
        fps = info["fps"]
        cap = cv2.VideoCapture(str(video))
        added, replaced, skipped, poor = [], 0, 0, []
        for f in sorted(todo, key=lambda f: f["t"]):
            want = _decode_thumb(f["thumb"])
            mid = int(round(float(f.get("media_time", f["t"])) * fps))
            lo = max(0, mid - MATCH_WINDOW)
            cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
            best = (float("inf"), None, None)
            for idx in range(lo, mid + MATCH_WINDOW + 1):
                ok, img = cap.read()
                if not ok:
                    break
                d = float(np.abs(_thumb(img) - want).mean())
                if d < best[0]:
                    best = (d, idx, img)
            diff, idx, img = best
            if img is None:
                raise LabelError(f"{game}: couldn't read the video at {f['t']:.1f}s")
            fid = frame_id_for(game, idx)
            if fid in have and not overwrite:
                skipped += 1
                continue
            if diff > MAX_THUMB_DIFF:
                poor.append(f"{f['t']:.1f}s (diff {diff:.1f})")
            boxes = []
            for i, b in enumerate(f["boxes"], 1):
                cb = clean_box(b, CLASSES, meta["width"], meta["height"])
                cb["id"] = i
                if f["status"] == "done" and cb["number"] is None:
                    cb["number"] = UNKNOWN
                boxes.append(cb)
            cv2.imwrite(str(frames_dir / f"{fid}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            fr = {"id": fid, "video": game, "frame": idx, "t": round(idx / fps, 3), "status": f["status"],
                  "boxes": boxes, "labeled_by": f.get("labeled_by") or data.get("labeler"),
                  "imported_from": labels_file.name}
            if f["status"] == "done":
                fr["done_by"] = f.get("done_by") or data.get("labeler")
            if fid in have:
                have[fid].clear()
                have[fid].update(fr)
                replaced += 1
            else:
                added.append(fr)
                have[fid] = fr
        cap.release()
        vinfo = {"path": str(video), **{k: info[k] for k in ("fps", "width", "height", "n_frames")}}
        merge_game(project, game, vinfo, added)
        summary["games"][game] = {"added": len(added), "replaced": replaced, "skipped_existing": skipped, "poor_match": poor}
        log(f"{game}: added {len(added)} frames" + (f", replaced {replaced}" if replaced else "")
            + (f", {skipped} already in the project (use --overwrite to replace)" if skipped else ""))
        if poor:
            log(f"  warning: {len(poor)} frames matched the video poorly, check their boxes: {', '.join(poor[:5])}")
    save_project(project_dir, project)
    return summary
