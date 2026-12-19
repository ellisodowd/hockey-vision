"""A labeling project: sampled frames from one or more game videos plus their box labels.

Layout on disk::

    <project>/
        project.json        # videos, frames, boxes (this module)
        frames/<frame_id>.jpg

Each box carries a class, a team, and a jersey number. The number is ``None`` while it has not
been labeled yet and the string ``"unknown"`` when the labeler decided it is not visible, so the
two cases never get mixed up.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

PROJECT_FILE = "project.json"
FRAMES_DIR = "frames"

CLASSES = ["player", "goalie", "referee"]  # YOLO class ids are indices into this list
TEAMS = ["home", "away", "none"]           # "none" = referee / not on a team
VISIBILITY = ["full", "partial", "guess"]
STATUSES = ["todo", "done", "removed"]  # removed = left out of progress, AI labeling and export
UNKNOWN = "unknown"
SOURCES = ("yolo", "ai", "human")  # who last set the box: YOLO pre-label, an AI agent, or a person


class LabelError(ValueError):
    pass


def frame_id_for(game: str, frame: int) -> str:
    return f"{game}_{frame:07d}"


def new_project(classes: Optional[list[str]] = None) -> dict[str, Any]:
    return {"version": 1, "classes": list(classes or CLASSES), "videos": {}, "frames": []}


def load_project(project_dir: str | Path) -> dict[str, Any]:
    p = Path(project_dir) / PROJECT_FILE
    if not p.exists():
        return new_project()
    return json.loads(p.read_text(encoding="utf-8"))


def save_project(project_dir: str | Path, project: dict[str, Any]) -> Path:
    """Write project.json atomically, so a crash mid-save never leaves a half-written file."""
    d = Path(project_dir)
    d.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".project.", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(project, f, indent=1)
        os.replace(tmp, d / PROJECT_FILE)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return d / PROJECT_FILE


def find_frame(project: dict[str, Any], frame_id: str) -> dict[str, Any]:
    for fr in project["frames"]:
        if fr["id"] == frame_id:
            return fr
    raise LabelError(f"no frame {frame_id!r}")


def clean_box(box: dict[str, Any], classes: list[str], width: int, height: int) -> dict[str, Any]:
    """Validate one box from the UI and return it in canonical form."""
    try:
        x1, y1, x2, y2 = (float(v) for v in box["xyxy"])
    except (KeyError, TypeError, ValueError):
        raise LabelError("box needs xyxy: [x1, y1, x2, y2]")
    x1, x2 = sorted((max(0.0, min(width, x1)), max(0.0, min(width, x2))))
    y1, y2 = sorted((max(0.0, min(height, y1)), max(0.0, min(height, y2))))
    if x2 - x1 < 1 or y2 - y1 < 1:
        raise LabelError("box is empty after clipping to the image")

    cls = box.get("cls")
    if cls not in classes:
        raise LabelError(f"cls must be one of {classes}, got {cls!r}")
    team = box.get("team")
    if team is not None and team not in TEAMS:
        raise LabelError(f"team must be one of {TEAMS} or null, got {team!r}")
    number = box.get("number")
    if number is not None and number != UNKNOWN:
        try:
            number = int(number)
        except (TypeError, ValueError):
            raise LabelError(f"number must be 0-99, 'unknown', or null, got {number!r}")
        if not 0 <= number <= 99:
            raise LabelError(f"number must be 0-99, got {number}")
    vis = box.get("visibility")
    if vis is not None and vis not in VISIBILITY:
        raise LabelError(f"visibility must be one of {VISIBILITY} or null, got {vis!r}")
    out = {
        "id": int(box.get("id") or 0),
        "cls": cls,
        "xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
        "team": team,
        "number": number,
        "visibility": vis,
        "source": box.get("source") if box.get("source") in SOURCES else "human",
    }
    ai = box.get("ai")
    if isinstance(ai, dict):  # the model's original suggestion, kept to measure how often reviewers change it
        out["ai"] = {k: ai[k] for k in ("model", "cls", "team", "number", "team_conf", "number_conf") if k in ai}
    return out


def ai_agreement(project: dict[str, Any]) -> dict[str, Any]:
    """How often reviewed (done) boxes kept the model's suggestion, per field."""
    fields = ("cls", "team", "number")
    n = 0
    same = {f: 0 for f in fields}
    for fr in project["frames"]:
        if fr["status"] != "done":
            continue
        for b in fr["boxes"]:
            ai = b.get("ai")
            if not ai:
                continue
            n += 1
            for f in fields:
                same[f] += ai.get(f) == b.get(f)
    return {"boxes": n, **{f: (round(same[f] / n, 3) if n else None) for f in fields}}


def incomplete_boxes(frame: dict[str, Any]) -> list[str]:
    """Reasons a frame can't be marked done yet: every box needs a team.

    A missing number is not a problem: it becomes 'unknown' when the frame is marked done.
    """
    return [f"box {i} ({b['cls']}) is missing a team" for i, b in enumerate(frame["boxes"], 1) if b.get("team") is None]


def update_frame(project: dict[str, Any], frame_id: str, boxes: list[dict], status: str,
                 labeler: Optional[str] = None) -> dict[str, Any]:
    """Replace a frame's boxes and status. A frame only becomes 'done' when every box has a team;
    boxes left without a number are saved as 'unknown' at that point."""
    fr = find_frame(project, frame_id)
    if status not in STATUSES:
        raise LabelError(f"status must be one of {STATUSES}")
    vid = project["videos"][fr["video"]]
    cleaned = [clean_box(b, project["classes"], vid["width"], vid["height"]) for b in boxes]
    for i, b in enumerate(cleaned, 1):
        b["id"] = i
    new = {**fr, "boxes": cleaned, "status": status}
    if status == "done":
        problems = incomplete_boxes(new)
        if problems:
            raise LabelError("can't mark done: " + "; ".join(problems))
        for b in cleaned:
            if b["number"] is None:
                b["number"] = UNKNOWN
    if labeler:
        new["labeled_by"] = labeler  # last person to save the frame
        if status == "done" and fr.get("status") != "done":
            new["done_by"] = labeler
    fr.update(new)
    return fr


def progress(project: dict[str, Any]) -> dict[str, Any]:
    by_game: dict[str, dict[str, int]] = {}
    for fr in project["frames"]:
        g = by_game.setdefault(fr["video"], {"done": 0, "total": 0, "removed": 0})
        if fr["status"] == "removed":
            g["removed"] += 1
            continue
        g["total"] += 1
        g["done"] += fr["status"] == "done"
    by_labeler: dict[str, int] = {}
    for fr in project["frames"]:
        if fr["status"] == "done" and fr.get("done_by"):
            by_labeler[fr["done_by"]] = by_labeler.get(fr["done_by"], 0) + 1
    return {"done": sum(g["done"] for g in by_game.values()), "by_labeler": by_labeler,
            "total": sum(g["total"] for g in by_game.values()),
            "removed": sum(g["removed"] for g in by_game.values()), "by_game": by_game}


def parse_time(s: str) -> float:
    """'90', '1:30', '1:30:00', '1:30:00.5' -> seconds."""
    parts = s.strip().split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"bad time {s!r}")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        raise ValueError(f"bad time {s!r}")
    secs = 0.0
    for v in nums:
        secs = secs * 60 + v
    return secs
