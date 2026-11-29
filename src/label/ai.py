"""Labeling by an AI agent (e.g. Gemini in Antigravity) through the labeler server.

The agent works on the same project a person does, through the same server, so nothing is ever
overwritten by a second writer:

1. ``list_frames``: frames still needing labels.
2. ``annotated``: the frame with every current box drawn and numbered (YOLO pre-labels).
3. ``crops``: zoomed crops of chosen boxes, to read jersey numbers.
4. ``submit``: labels by box number (class, team, number, or "not on the ice"), plus boxes for people
   YOLO missed.

Agent labels are marked ``source: "ai"`` and keep the original suggestion in ``ai``; frames stay
"todo" so a person reviews and presses Done. Boxes a person already edited are never changed, and
frames already marked done are never touched.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Optional

import cv2
import numpy as np

from label.project import CLASSES, FRAMES_DIR, TEAMS, UNKNOWN, LabelError, clean_box, find_frame, save_project

if TYPE_CHECKING:  # pragma: no cover
    from label.server import LabelApp

RULES = """HOCKEY LABELING RULES

You are labeling training data for an ice hockey computer-vision project (detector + jersey-number reader).
Frames come from a fixed camera above an NHL-size rink, often a wide-angle panorama with fisheye
distortion: far boards near the top-middle, near boards and benches curving along the bottom and sides.
Far-side players can be very small.

Each frame already has numbered boxes from a person detector (YOLO). They include real players but also
people on the benches, in the penalty box, and in the stands. Your job, for EVERY numbered box:
- Someone ON THE ICE SURFACE -> give class, team, and jersey number.
- Anyone else (bench, penalty box, fans, staff, reflections) -> on_ice: false (the box is removed).
Then add a box for anyone on the ice the detector missed.

WHO IS ON THE ICE
- Skaters, goalies and officials whose skates are on the ice, including tiny, partly hidden or edge-cut people.
- A player climbing over the boards during a line change counts once their skates touch the ice.

CLASS: "player" (skater) | "goalie" (big leg pads, blocker + catching glove, near a net) | "referee" (striped official).

TEAM: "home" | "away" by jersey color (see GAME below); "none" for referees.

JERSEY NUMBER
- Read it only if every digit is clearly legible (use view_player_crops to zoom in).
- Otherwise "unknown". Never guess: a wrong number is much worse than "unknown". Integers 0-99.

NEW BOXES (people the detector missed): "box_2d": [ymin, xmin, ymax, xmax], integers 0-1000 normalized to
the image height/width. Tight from helmet to skates, without the stick; for partly hidden people, box where
the full body would be.

WORKFLOW
1. list_frames_to_label  2. view_frame (numbered boxes)  3. view_player_crops for boxes whose number you
need to read  4. submit_frame_labels with one entry per numbered box (+ any new boxes), passing the
frame_version you got from view_frame. A person reviews everything afterwards, so prefer "unknown" and
honest notes over guesses."""


def _fingerprint(frame: dict[str, Any]) -> str:
    """Changes whenever the frame's boxes change, so stale box numbers are caught on submit."""
    key = json.dumps([[b["xyxy"], b.get("cls"), b.get("team"), b.get("number"), b.get("source")] for b in frame["boxes"]])
    return hashlib.sha1(key.encode()).hexdigest()[:10]


def _hms(t: float) -> str:
    t = int(round(t))
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"


class AgentAPI:
    def __init__(self, app: "LabelApp") -> None:
        self.app = app

    # ------------------------------------------------------------------ settings / instructions
    def _settings(self) -> dict[str, str]:
        return self.app.project.get("settings", {}).get("ai", {})

    def instructions(self) -> str:
        st = self._settings()
        home, away = st.get("home"), st.get("away")
        game = ("GAME\n- Home team jerseys: " + home + "\n- Away team jerseys: " + away
                + "\n- Referees and linesmen wear black-and-white vertical stripes.") if home and away else (
            "GAME\n- Jersey colors are NOT set yet. Look at a frame, ask the user which team is home if unsure, "
            "then call set_team_jerseys(home, away) with short descriptions such as 'navy with gold numbers'.")
        return RULES + "\n\n" + game

    def set_settings(self, body: dict[str, Any]) -> dict[str, Any]:
        home, away = str(body.get("home", "")).strip(), str(body.get("away", "")).strip()
        if not home or not away:
            raise LabelError("describe both teams' jerseys, e.g. home='navy with gold numbers', away='white with blue numbers'")
        with self.app.lock:
            self.app.project.setdefault("settings", {})["ai"] = {"home": home[:200], "away": away[:200]}
            save_project(self.app.dir, self.app.project)
        return {"home": home, "away": away}

    # ------------------------------------------------------------------ reading
    def list_frames(self, *, game: Optional[str] = None, limit: int = 20, include_labeled: bool = False) -> dict[str, Any]:
        with self.app.lock:
            frames = [f for f in self.app.project["frames"] if f["status"] == "todo"
                      and (not game or f["video"] == game) and (include_labeled or "autolabel" not in f)]
            return {
                "remaining": len(frames),
                "games": sorted(self.app.project["videos"]),
                "frames": [{"frame_id": f["id"], "game": f["video"], "time": _hms(f["t"]), "boxes": len(f["boxes"]),
                            "ai_labeled": "autolabel" in f} for f in frames[:max(1, min(limit, 200))]],
            }

    def frame(self, frame_id: str) -> dict[str, Any]:
        with self.app.lock:
            fr = find_frame(self.app.project, frame_id)
            vid = self.app.project["videos"][fr["video"]]
            W, H = vid["width"], vid["height"]
            return {
                "frame_id": fr["id"], "game": fr["video"], "time": _hms(fr["t"]), "status": fr["status"],
                "width": W, "height": H, "frame_version": _fingerprint(fr),
                "boxes": [{"box_id": i, "source": b.get("source"), "cls": b["cls"], "team": b.get("team"),
                           "number": b.get("number"), "box_2d": _to_2d(b["xyxy"], W, H),
                           "editable": b.get("source") != "human"}
                          for i, b in enumerate(fr["boxes"], 1)],
            }

    def _image(self, frame_id: str) -> tuple[np.ndarray, dict[str, Any]]:
        with self.app.lock:
            fr = json.loads(json.dumps(find_frame(self.app.project, frame_id)))
        img = cv2.imread(str(self.app.dir / FRAMES_DIR / f"{frame_id}.jpg"))
        if img is None:
            raise LabelError(f"missing image for {frame_id}")
        return img, fr

    def annotated(self, frame_id: str, max_side: int = 2560) -> bytes:
        img, fr = self._image(frame_id)
        h, w = img.shape[:2]
        s = min(1.0, max_side / max(h, w))
        if s < 1:
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        colors = {"yolo": (0, 215, 255), "ai": (255, 160, 60), "human": (90, 220, 120)}
        fs = max(0.5, img.shape[1] / 2560 * 0.8)
        for i, b in enumerate(fr["boxes"], 1):
            x1, y1, x2, y2 = (int(round(v * s)) for v in b["xyxy"])
            c = colors.get(b.get("source"), (255, 255, 255))
            cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
            label = str(i)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
            ty = y1 - 4 if y1 - th - 6 > 0 else y2 + th + 4
            cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 6, ty + 3), c, -1)
            cv2.putText(img, label, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 2, cv2.LINE_AA)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return enc.tobytes()

    def crops(self, frame_id: str, box_ids: Optional[list[int]] = None, *, tile_h: int = 260, cols: int = 6) -> bytes:
        """A grid of zoomed crops (whole box, a little padding), each captioned with its box number."""
        img, fr = self._image(frame_id)
        H, W = img.shape[:2]
        ids = box_ids or list(range(1, len(fr["boxes"]) + 1))
        bad = [i for i in ids if not 1 <= i <= len(fr["boxes"])]
        if bad:
            raise LabelError(f"no box(es) {bad}; this frame has boxes 1-{len(fr['boxes'])}")
        ids = ids[:36]
        tiles = []
        for i in ids:
            x1, y1, x2, y2 = fr["boxes"][i - 1]["xyxy"]
            px, py = 0.15 * (x2 - x1), 0.08 * (y2 - y1)
            c = img[int(max(0, y1 - py)):int(min(H, y2 + py)), int(max(0, x1 - px)):int(min(W, x2 + px))]
            if c.size == 0:
                continue
            k = tile_h / c.shape[0]
            c = cv2.resize(c, (max(1, round(c.shape[1] * k)), tile_h), interpolation=cv2.INTER_CUBIC)
            c = c[:, : tile_h]  # cap width so wide boxes don't stretch the grid
            tile = np.full((tile_h + 34, tile_h, 3), 30, np.uint8)
            tile[34:34 + c.shape[0], : c.shape[1]] = c
            cv2.putText(tile, f"box {i}", (6, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(tile)
        if not tiles:
            raise LabelError("nothing to crop")
        rows = []
        for r in range(0, len(tiles), cols):
            row = tiles[r:r + cols]
            row += [np.full_like(tiles[0], 30)] * (cols - len(row)) if len(tiles) > cols else []
            rows.append(np.hstack(row))
        ok, enc = cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
        return enc.tobytes()

    # ------------------------------------------------------------------ writing
    def submit(self, frame_id: str, body: dict[str, Any]) -> dict[str, Any]:
        labels = body.get("labels")
        if not isinstance(labels, list):
            raise LabelError("labels must be a list")
        model = str(body.get("model") or "ai-agent")[:60]
        notes = str(body.get("notes") or "")[:500]
        remove_unlisted = bool(body.get("remove_unlisted", False))
        with self.app.lock:
            fr = find_frame(self.app.project, frame_id)
            if fr["status"] == "done":
                raise LabelError("this frame is already marked done by a person; skip it")
            if fr["status"] == "removed":
                raise LabelError("a person removed this frame from the dataset; skip it")
            version = body.get("frame_version")
            if version and version != _fingerprint(fr):
                raise LabelError("the frame changed since you viewed it (box numbers may differ); call view_frame again")
            vid = self.app.project["videos"][fr["video"]]
            W, H = vid["width"], vid["height"]
            boxes = [dict(b) for b in fr["boxes"]]
            keep = [True] * len(boxes)
            seen: set[int] = set()
            report = {"labeled": 0, "removed": 0, "added": 0, "skipped_human": [], "errors": []}
            new_boxes = []
            for n, lab in enumerate(labels, 1):
                if not isinstance(lab, dict):
                    report["errors"].append(f"entry {n}: not an object")
                    continue
                try:
                    if lab.get("box_id") is not None:
                        i = int(lab["box_id"])
                        if not 1 <= i <= len(boxes):
                            raise LabelError(f"no box {i} (boxes are 1-{len(boxes)})")
                        seen.add(i)
                        b = boxes[i - 1]
                        if b.get("source") == "human":
                            report["skipped_human"].append(i)
                            continue
                        if lab.get("on_ice") is False:
                            keep[i - 1] = False
                            report["removed"] += 1
                            continue
                        boxes[i - 1] = self._labeled(b["xyxy"], lab, model, W, H)
                        report["labeled"] += 1
                    elif lab.get("box_2d") is not None:
                        if lab.get("on_ice") is False:
                            continue
                        new_boxes.append(self._labeled(_from_2d(lab["box_2d"], W, H), lab, model, W, H))
                        report["added"] += 1
                    else:
                        raise LabelError("needs box_id (an existing box) or box_2d (a new one)")
                except (LabelError, ValueError, TypeError) as e:
                    report["errors"].append(f"entry {n}: {e}")
            unlisted = [i for i in range(1, len(boxes) + 1) if i not in seen and boxes[i - 1].get("source") != "human"]
            if remove_unlisted:
                for i in unlisted:
                    keep[i - 1] = False
                report["removed"] += len(unlisted)
            out = [b for b, k in zip(boxes, keep) if k] + new_boxes
            for i, b in enumerate(out, 1):
                b["id"] = i
            fr["boxes"] = out
            fr["autolabel"] = {"model": model, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "notes": notes, **{k: v for k, v in report.items() if k in ("labeled", "removed", "added")}}
            save_project(self.app.dir, self.app.project)
            self.app.rev += 1
            remaining = sum(1 for f in self.app.project["frames"] if f["status"] == "todo" and "autolabel" not in f)
        report["unlabeled_box_ids"] = [] if remove_unlisted else unlisted
        report["boxes_now"] = len(out)
        report["frames_remaining"] = remaining
        return report

    @staticmethod
    def _labeled(xyxy, lab: dict[str, Any], model: str, W: int, H: int) -> dict[str, Any]:
        cls = lab.get("cls", "player")
        if cls not in CLASSES:
            raise LabelError(f"cls must be one of {CLASSES}")
        team = lab.get("team")
        if cls == "referee":
            team = "none"
        if team not in TEAMS:
            raise LabelError(f"team must be one of {TEAMS}")
        number = lab.get("number", UNKNOWN)
        number = UNKNOWN if number in (None, "", "unknown", "?") else number
        b = clean_box({"cls": cls, "xyxy": xyxy, "team": team, "number": number,
                       "visibility": lab.get("visibility") if lab.get("visibility") in ("full", "partial") else None,
                       "source": "ai"}, CLASSES, W, H)
        b["ai"] = {"model": model, "cls": b["cls"], "team": b["team"], "number": b["number"]}
        return b


def _to_2d(xyxy, W: int, H: int) -> list[int]:
    x1, y1, x2, y2 = xyxy
    return [round(y1 / H * 1000), round(x1 / W * 1000), round(y2 / H * 1000), round(x2 / W * 1000)]


def _from_2d(box_2d, W: int, H: int) -> list[float]:
    ymin, xmin, ymax, xmax = (float(v) for v in box_2d)
    if not all(0 <= v <= 1000 for v in (ymin, xmin, ymax, xmax)):
        raise LabelError("box_2d values must be 0-1000")
    return [xmin / 1000 * W, ymin / 1000 * H, xmax / 1000 * W, ymax / 1000 * H]
