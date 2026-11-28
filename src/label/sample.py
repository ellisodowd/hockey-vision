"""Add a game video to a labeling project: pick frames spread over it, save them, pre-label them."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from frames import FrameSource
from label.project import CLASSES, FRAMES_DIR, LabelError, frame_id_for, load_project, save_project

# A detector maps a BGR frame to an (N, 6) array [x1, y1, x2, y2, score, cls].
DetectFn = Callable[[np.ndarray], np.ndarray]


def _thumb(frame: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(cv2.resize(frame, (64, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return g.astype(np.float32)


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
    jpeg_quality: int = 95,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Sample ``n`` frames evenly from ``[start_s, end_s)`` of ``video`` into the project.

    Frames that barely differ from the previous kept frame (mean absolute difference of a small
    grayscale thumbnail below ``min_change``, on a 0-255 scale) are skipped: these are usually
    stoppages or the empty rink. ``detect`` pre-labels each kept frame as ``player`` boxes for the
    labeler to correct; pass None to start with empty frames.
    """
    project_dir = Path(project_dir)
    video = Path(video).resolve()
    if not game.replace("_", "").replace("-", "").isalnum():
        raise LabelError("game name may only contain letters, digits, '_' and '-'")
    project = load_project(project_dir)
    if game in project["videos"] and project["videos"][game]["path"] != str(video):
        raise LabelError(f"game {game!r} is already in the project with a different video")

    probe = FrameSource(video)
    fps = probe.info.fps
    start = int(round(start_s * fps))
    end = int(round(end_s * fps)) if end_s is not None else None
    src = FrameSource(video, start=start, end=end, n_frames=n)

    project["videos"][game] = {
        "path": str(video), "fps": fps, "width": probe.info.width,
        "height": probe.info.height, "n_frames": probe.info.n_frames,
    }
    existing = {fr["id"] for fr in project["frames"]}
    out_dir = project_dir / FRAMES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    added = skipped_dup = skipped_existing = 0
    prev = None
    for idx, frame in src:
        th = _thumb(frame)
        if prev is not None and float(np.abs(th - prev).mean()) < min_change:
            skipped_dup += 1
            continue
        prev = th
        fid = frame_id_for(game, idx)
        if fid in existing:
            skipped_existing += 1
            continue
        cv2.imwrite(str(out_dir / f"{fid}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        boxes = []
        if detect is not None:
            for x1, y1, x2, y2, score, _ in detect(frame):
                if score < prelabel_conf:
                    continue
                boxes.append({
                    "id": len(boxes) + 1, "cls": CLASSES[0],
                    "xyxy": [round(float(v), 1) for v in (x1, y1, x2, y2)],
                    "team": None, "number": None, "visibility": None, "source": "yolo",
                    "score": round(float(score), 3),
                })
        project["frames"].append({
            "id": fid, "video": game, "frame": idx, "t": round(idx / fps, 3),
            "status": "todo", "boxes": boxes,
        })
        existing.add(fid)
        added += 1

    project["frames"].sort(key=lambda f: (f["video"], f["frame"]))
    save_project(project_dir, project)
    summary = {"game": game, "added": added, "skipped_duplicate": skipped_dup,
               "skipped_existing": skipped_existing, "total_frames": len(project["frames"])}
    log(f"{game}: added {added} frames ({skipped_dup} near-duplicates skipped, "
        f"{skipped_existing} already in project); project now has {len(project['frames'])}")
    return summary
