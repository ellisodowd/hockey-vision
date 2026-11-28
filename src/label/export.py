"""Export finished labels as an Ultralytics YOLO dataset plus a per-box identity CSV.

Output::

    <out>/images/{train,val,test}/<frame_id>.jpg
    <out>/labels/{train,val,test}/<frame_id>.txt   # cls x_c y_c w h, normalized to 0-1
    <out>/hockey.yaml
    <out>/identities.csv                           # team + jersey number for every box

The split is by game so frames of a test game never leak into training. Validation is either
whole games (``val_games``) or, when none are given, the last ``val_frac`` of each training game's
frames in time order (a contiguous chunk, so it leaks less than a random pick).
"""
from __future__ import annotations

import csv
import shutil
from pathlib import Path
from typing import Any, Iterable, Optional

from label.project import FRAMES_DIR, LabelError, load_project

SPLITS = ("train", "val", "test")


def assign_splits(
    frames: list[dict[str, Any]],
    test_games: Iterable[str] = (),
    val_games: Iterable[str] = (),
    val_frac: float = 0.15,
) -> dict[str, str]:
    """frame id -> split name."""
    test_games, val_games = set(test_games), set(val_games)
    if test_games & val_games:
        raise LabelError(f"games can't be both test and val: {sorted(test_games & val_games)}")
    out: dict[str, str] = {}
    train_by_game: dict[str, list[dict]] = {}
    for fr in frames:
        if fr["video"] in test_games:
            out[fr["id"]] = "test"
        elif fr["video"] in val_games:
            out[fr["id"]] = "val"
        else:
            train_by_game.setdefault(fr["video"], []).append(fr)
    for game_frames in train_by_game.values():
        game_frames.sort(key=lambda f: f["frame"])
        n_val = 0 if val_games else int(round(len(game_frames) * val_frac))
        cut = len(game_frames) - n_val
        for i, fr in enumerate(game_frames):
            out[fr["id"]] = "val" if i >= cut else "train"
    return out


def yolo_line(cls_id: int, xyxy, width: int, height: int) -> str:
    x1, y1, x2, y2 = xyxy
    xc, yc = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
    w, h = (x2 - x1) / width, (y2 - y1) / height
    return f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def merge_projects(project_dirs: Iterable[str | Path]) -> tuple[dict[str, Any], dict[str, Path]]:
    """Combine several labelers' projects into one. Returns (project, frame id -> project folder)."""
    merged: dict[str, Any] = {"classes": None, "videos": {}, "frames": []}
    where: dict[str, Path] = {}
    for d in map(Path, project_dirs):
        p = load_project(d)
        if merged["classes"] is None:
            merged["classes"] = p["classes"]
        elif p["classes"] != merged["classes"]:
            raise LabelError(f"{d} uses classes {p['classes']}, others use {merged['classes']}")
        for g, info in p["videos"].items():
            prev = merged["videos"].setdefault(g, info)
            if (prev["width"], prev["height"]) != (info["width"], info["height"]):
                raise LabelError(f"game {g!r} has different video sizes in different projects")
        for fr in p["frames"]:
            if fr["id"] in where:
                raise LabelError(f"frame {fr['id']} is in both {where[fr['id']]} and {d}; label each frame in one project")
            where[fr["id"]] = d
            merged["frames"].append(fr)
    if merged["classes"] is None:
        raise LabelError("no projects given")
    return merged, where


def export_dataset(
    project_dir: str | Path | list,
    out_dir: str | Path,
    *,
    test_games: Iterable[str] = (),
    val_games: Iterable[str] = (),
    val_frac: float = 0.15,
    include_todo: bool = False,
) -> dict[str, Any]:
    dirs = project_dir if isinstance(project_dir, (list, tuple)) else [project_dir]
    out_dir = Path(out_dir)
    project, where = merge_projects(dirs)
    test_games, val_games = list(test_games), list(val_games)
    unknown = (set(test_games) | set(val_games)) - set(project["videos"])
    if unknown:
        raise LabelError(f"unknown games: {sorted(unknown)}; project has {sorted(project['videos'])}")

    frames = [f for f in project["frames"] if include_todo or f["status"] == "done"]
    if not frames:
        raise LabelError("no finished frames to export (mark frames done in the labeler first)")
    splits = assign_splits(frames, test_games, val_games, val_frac)
    classes = project["classes"]

    for s in SPLITS:
        for kind in ("images", "labels"):
            d = out_dir / kind / s
            if d.exists():
                shutil.rmtree(d)  # re-export from scratch so removed frames don't linger
            d.mkdir(parents=True)

    counts = {s: {"frames": 0, "boxes": 0} for s in SPLITS}
    id_rows = []
    for fr in frames:
        split = splits[fr["id"]]
        vid = project["videos"][fr["video"]]
        shutil.copy2(where[fr["id"]] / FRAMES_DIR / f"{fr['id']}.jpg", out_dir / "images" / split / f"{fr['id']}.jpg")
        lines = [yolo_line(classes.index(b["cls"]), b["xyxy"], vid["width"], vid["height"]) for b in fr["boxes"]]
        # Frames with nobody in them still get an (empty) label file: that's a negative example.
        (out_dir / "labels" / split / f"{fr['id']}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        counts[split]["frames"] += 1
        counts[split]["boxes"] += len(lines)
        for b in fr["boxes"]:
            id_rows.append([fr["video"], fr["frame"], fr["t"], fr["id"], split, b["id"], b["cls"],
                            *b["xyxy"], b.get("team") or "", "" if b.get("number") is None else b["number"],
                            b.get("visibility") or ""])

    with (out_dir / "identities.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "frame", "t", "frame_id", "split", "box_id", "class",
                    "x1", "y1", "x2", "y2", "team", "number", "visibility"])
        w.writerows(id_rows)

    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
    test_line = "test: images/test\n" if counts["test"]["frames"] else ""
    (out_dir / "hockey.yaml").write_text(
        f"path: {out_dir.resolve()}\ntrain: images/train\nval: images/val\n{test_line}names:\n{names}\n"
    )
    return {"out": str(out_dir), "splits": counts, "boxes_with_identity": len(id_rows)}


def check_dataset(summary: dict[str, Any]) -> Optional[str]:
    """A warning string when the export can't be trained on as is."""
    sp = summary["splits"]
    if sp["train"]["frames"] == 0:
        return "train split is empty: hold out fewer games"
    if sp["val"]["frames"] == 0:
        return "val split is empty: pass --val-game or a larger --val-frac"
    return None
