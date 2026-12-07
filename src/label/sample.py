"""Add a game video to a labeling project: pick frames spread over it, save them, pre-label them."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import cv2
import numpy as np

from frames import VIDEO_EXTS, FrameSource
from label.project import CLASSES, FRAMES_DIR, LabelError, frame_id_for, load_project, save_project

# A detector maps a BGR frame to an (N, 6) array [x1, y1, x2, y2, score, cls].
DetectFn = Callable[[np.ndarray], np.ndarray]
# progress(done, total) is called after each sampled frame.
ProgressFn = Callable[[int, int], None]

GAME_RE = re.compile(r"^[A-Za-z0-9_\-]+$")
_LIVEBARN = re.compile(r"livebarn.*?_(\d{8})_(\d{6})")


def check_game_name(game: str) -> None:
    if not GAME_RE.match(game or ""):
        raise LabelError("game name may only contain letters, digits, '_' and '-'")


def suggest_game_name(video: str | Path) -> str:
    """A readable default game name from a video filename.

    LiveBarn files are named ``livebarn_<rink>_pano_<YYYYMMDD>_<HHMMSS>`` in UTC, so they become
    ``livebarn_<local date>`` (Pacific), the date the game was actually played.
    """
    stem = Path(video).stem
    m = _LIVEBARN.search(stem)
    if m:
        try:
            from zoneinfo import ZoneInfo

            t = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            return "livebarn_" + t.astimezone(ZoneInfo("America/Los_Angeles")).strftime("%Y_%m_%d")
        except Exception:
            pass
    name = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem).strip("_")
    return name[:40] or "game"


def probe_video(video: str | Path) -> dict[str, Any]:
    info = FrameSource(video).info
    return {"fps": info.fps, "width": info.width, "height": info.height, "n_frames": info.n_frames,
            "duration_s": round(info.n_frames / info.fps, 1) if info.fps else 0.0}


def list_videos(data_dir: str | Path) -> list[Path]:
    d = Path(data_dir)
    if not d.is_dir():
        return []
    return sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("."))


def _thumb(frame: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(cv2.resize(frame, (64, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return g.astype(np.float32)


def sample_video(
    video: str | Path,
    game: str,
    frames_dir: str | Path,
    *,
    n: int = 200,
    start_s: float = 0.0,
    end_s: Optional[float] = None,
    min_change: float = 2.0,
    detect: Optional[DetectFn] = None,
    prelabel_conf: float = 0.25,
    skip_ids: Iterable[str] = (),
    jpeg_quality: int = 95,
    progress: Optional[ProgressFn] = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, int]]:
    """Sample ``n`` frames evenly from ``[start_s, end_s)``; write JPEGs; return (video info, frames, counts).

    Does not touch project.json, so a caller can merge the result in under its own lock.
    Frames that barely differ from the previous kept frame (mean absolute difference of a small
    grayscale thumbnail below ``min_change``, on a 0-255 scale) are skipped: these are usually
    stoppages or the empty rink. ``detect`` pre-labels each kept frame; its cls column indexes CLASSES (see label.models.ProjectDetector).
    """
    check_game_name(game)
    if n < 1:
        raise LabelError("n must be at least 1")
    video = Path(video).resolve()
    info = probe_video(video)
    fps = info["fps"]
    start = int(round(start_s * fps))
    end = int(round(end_s * fps)) if end_s is not None else None
    if start >= info["n_frames"]:
        raise LabelError(f"start time is past the end of the video ({info['duration_s']:.0f} s long)")
    if end is not None and end <= start:
        raise LabelError("end time must be after start time")
    src = FrameSource(video, start=start, end=end, n_frames=n)

    frames_dir = Path(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    skip = set(skip_ids)
    counts = {"added": 0, "skipped_duplicate": 0, "skipped_existing": 0}
    new: list[dict[str, Any]] = []
    prev = None
    total = len(src)
    for k, (idx, frame) in enumerate(src, 1):
        th = _thumb(frame)
        if prev is not None and float(np.abs(th - prev).mean()) < min_change:
            counts["skipped_duplicate"] += 1
        else:
            prev = th
            fid = frame_id_for(game, idx)
            if fid in skip:
                counts["skipped_existing"] += 1
            else:
                cv2.imwrite(str(frames_dir / f"{fid}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                boxes = []
                if detect is not None:
                    for x1, y1, x2, y2, score, c in detect(frame):
                        if score < prelabel_conf:
                            continue
                        boxes.append({
                            "id": len(boxes) + 1, "cls": CLASSES[int(c)] if 0 <= int(c) < len(CLASSES) else CLASSES[0],
                            "xyxy": [round(float(v), 1) for v in (x1, y1, x2, y2)],
                            "team": None, "number": None, "visibility": None, "source": "yolo",
                            "score": round(float(score), 3),
                        })
                new.append({"id": fid, "video": game, "frame": idx, "t": round(idx / fps, 3),
                            "status": "todo", "boxes": boxes})
                skip.add(fid)
                counts["added"] += 1
        if progress:
            progress(k, total)
    video_info = {"path": str(video), **{k: info[k] for k in ("fps", "width", "height", "n_frames")}}
    return video_info, new, counts


def merge_game(project: dict[str, Any], game: str, video_info: dict[str, Any], frames: list[dict[str, Any]]) -> None:
    """Add sampled frames to a project dict in place."""
    prev = project["videos"].get(game)
    if prev and prev["path"] != video_info["path"]:
        raise LabelError(f"game {game!r} is already in the project with a different video")
    project["videos"][game] = video_info
    have = {f["id"] for f in project["frames"]}
    project["frames"].extend(f for f in frames if f["id"] not in have)
    project["frames"].sort(key=lambda f: (f["video"], f["frame"]))


def add_video(
    project_dir: str | Path,
    video: str | Path,
    game: str,
    *,
    n: int = 200,
    start_s: float = 0.0,
    end_s: Optional[float] = None,
    min_change: float = 2.0,
    detect: Optional[DetectFn] = None,
    prelabel_conf: float = 0.25,
    log: Callable[[str], None] = print,
    progress: Optional[ProgressFn] = None,
) -> dict[str, Any]:
    """Sample frames from ``video`` into the project at ``project_dir`` (command-line path)."""
    project_dir = Path(project_dir)
    check_game_name(game)
    project = load_project(project_dir)
    prev = project["videos"].get(game)
    if prev and prev["path"] != str(Path(video).resolve()):
        raise LabelError(f"game {game!r} is already in the project with a different video")
    info, frames, counts = sample_video(
        video, game, project_dir / FRAMES_DIR, n=n, start_s=start_s, end_s=end_s, min_change=min_change,
        detect=detect, prelabel_conf=prelabel_conf, skip_ids={f["id"] for f in project["frames"]},
        progress=progress)
    merge_game(project, game, info, frames)
    save_project(project_dir, project)
    summary = {"game": game, **counts, "total_frames": len(project["frames"])}
    log(f"{game}: added {counts['added']} frames ({counts['skipped_duplicate']} near-duplicates skipped, "
        f"{counts['skipped_existing']} already in project); project now has {len(project['frames'])}")
    return summary
