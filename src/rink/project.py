"""Stage B: put tracked players on the top-down rink.

Takes an ``hv-track`` run (``<seq>.txt`` in MOT format, and ``<seq>.ids.csv`` with team and
number when it was run with ``--identify``) and a rink calibration, and gives every box a rink
position in meters::

    foot point (bottom-center of the box) -> calibration.image_to_rink -> (x, y) meters

Positions are smoothed per track with a short centered moving average, since box bottoms jitter
by a few pixels from frame to frame. Team and number are decided per track (the most common
team over the track's frames, and the number it was locked or verified as), so a dot doesn't
flicker between labels.

``render_video`` draws the camera view with a dot under each player, and the rink below it.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np

from .calibrate import RinkCalibration, foot_points
from .draw import RinkCanvas, render_rink
from . import geometry

CLASSES = ("player", "goalie", "referee")  # detector class ids are indices into this
CSV_FIELDS = ["frame", "track_id", "cls", "x_m", "y_m", "x_smooth", "y_smooth", "on_ice", "team", "number",
              "foot_x", "foot_y"]


def read_mot(path: str | Path) -> np.ndarray:
    """MOT rows ``frame,id,x,y,w,h,score,cls,...`` -> (N, 8) float array (frame is 1-based)."""
    rows = np.loadtxt(path, delimiter=",", ndmin=2, usecols=range(8))
    return rows.reshape(-1, 8)


def read_ids(path: str | Path) -> dict[tuple[int, int], tuple[str, str, str]]:
    """``<seq>.ids.csv`` -> {(frame, track_id): (state, team, number)}."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[(int(r["frame"]), int(r["track_id"]))] = (r["state"], r["team"], r["number"])
    return out


def track_labels(mot: np.ndarray, ids: Optional[dict]) -> dict[int, dict]:
    """Per track: class (majority), team (most common non-empty), number (most common among
    frames where it was locked or being verified)."""
    cls_votes: dict[int, Counter] = defaultdict(Counter)
    team_votes: dict[int, Counter] = defaultdict(Counter)
    num_votes: dict[int, Counter] = defaultdict(Counter)
    for fr, tid, c in zip(mot[:, 0].astype(int), mot[:, 1].astype(int), mot[:, 7].astype(int)):
        cls_votes[tid][c] += 1
        if ids:
            state, team, number = ids.get((fr, tid), ("", "", ""))
            if team:
                team_votes[tid][team] += 1
            if number and state in ("locked", "verify", "confirmed"):
                num_votes[tid][number] += 1 + (state == "locked")
    out = {}
    for tid, cv in cls_votes.items():
        c = cv.most_common(1)[0][0]
        out[tid] = {
            "cls": CLASSES[c] if 0 <= c < len(CLASSES) else str(c),
            "team": team_votes[tid].most_common(1)[0][0] if team_votes[tid] else "",
            "number": num_votes[tid].most_common(1)[0][0] if num_votes[tid] else "",
        }
    return out


def _smooth(frames: np.ndarray, xy: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average over ``window`` frames (by frame number, so gaps aren't bridged),
    ignoring NaNs."""
    if window <= 1 or len(xy) < 2:
        return xy.copy()
    half = window // 2  # frames are sorted
    ok = np.isfinite(xy).all(1)
    cs = np.vstack([np.zeros((1, 2)), np.cumsum(np.where(ok[:, None], xy, 0.0), axis=0)])
    cn = np.r_[0, np.cumsum(ok)]
    lo = np.searchsorted(frames, frames - half, side="left")
    hi = np.searchsorted(frames, frames + half, side="right")
    n = cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (cs[hi] - cs[lo]) / n[:, None]
    out[n == 0] = np.nan
    return out


@dataclass
class RinkTracks:
    """Every box of a run with its rink position. Arrays are aligned, one entry per box."""

    frame: np.ndarray  # (N,) 1-based, as in the MOT file
    track_id: np.ndarray
    cls: np.ndarray  # class name per box (the track's majority class)
    foot: np.ndarray  # (N, 2) pixels
    xy: np.ndarray  # (N, 2) meters, raw
    xy_smooth: np.ndarray  # (N, 2) meters, smoothed per track
    on_ice: np.ndarray  # (N,) bool
    team: np.ndarray
    number: np.ndarray
    labels: dict = field(default_factory=dict)  # track id -> {"cls", "team", "number"}

    def at(self, frame: int) -> np.ndarray:
        """Indices of the boxes in a frame."""
        if not hasattr(self, "_by_frame"):
            order = np.argsort(self.frame, kind="stable")
            f = self.frame[order]
            starts = np.searchsorted(f, np.unique(f))
            self._by_frame = {int(k): order[s:e] for k, s, e in
                              zip(np.unique(f), starts, list(starts[1:]) + [len(f)])}
        return self._by_frame.get(int(frame), np.zeros(0, int))

    def write_csv(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        r = lambda v: "" if not np.isfinite(v) else f"{v:.3f}"  # noqa: E731
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(CSV_FIELDS)
            for i in range(len(self.frame)):
                w.writerow([int(self.frame[i]), int(self.track_id[i]), self.cls[i], r(self.xy[i, 0]), r(self.xy[i, 1]),
                            r(self.xy_smooth[i, 0]), r(self.xy_smooth[i, 1]), int(self.on_ice[i]),
                            self.team[i], self.number[i], f"{self.foot[i, 0]:.1f}", f"{self.foot[i, 1]:.1f}"])


def project_run(cal: RinkCalibration, mot: np.ndarray, ids: Optional[dict] = None, smooth_frames: int = 7,
                on_ice_margin: float = -0.5) -> RinkTracks:
    """Rink positions for every box of a run. ``on_ice_margin`` (m) is how far outside the boards
    a foot point may land and still count as on the ice (negative = must be that far inside)."""
    frame = mot[:, 0].astype(int)
    tid = mot[:, 1].astype(int)
    boxes = np.c_[mot[:, 2], mot[:, 3], mot[:, 2] + mot[:, 4], mot[:, 3] + mot[:, 5]]
    foot = foot_points(boxes)
    xy = cal.image_to_rink(foot)
    xs = np.full_like(xy, np.nan)
    for t in np.unique(tid):
        idx = np.flatnonzero(tid == t)
        idx = idx[np.argsort(frame[idx], kind="stable")]
        xs[idx] = _smooth(frame[idx], xy[idx], smooth_frames)
    labels = track_labels(mot, ids)
    return RinkTracks(
        frame=frame, track_id=tid,
        cls=np.array([labels[t]["cls"] for t in tid]),
        foot=foot, xy=xy, xy_smooth=xs,
        on_ice=geometry.on_ice(xs, margin=on_ice_margin) & np.isfinite(xs).all(1),
        team=np.array([labels[t]["team"] for t in tid]),
        number=np.array([labels[t]["number"] for t in tid]),
        labels=labels,
    )


# ---------------------------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------------------------
REF_COLOR = (150, 150, 150)
UNKNOWN_COLOR = (170, 170, 170)


def lab_to_bgr(lab) -> tuple[int, int, int]:
    """An OpenCV 8-bit Lab triple (as hv-track stores team colors) -> BGR."""
    px = np.uint8([[np.clip(np.round(lab), 0, 255)]])
    return tuple(int(v) for v in cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0, 0])


@dataclass
class Style:
    team_colors: dict = field(default_factory=lambda: {"W": (245, 245, 245), "C": (60, 140, 230)})
    trail_frames: int = 30

    def color(self, cls: str, team: str) -> tuple[int, int, int]:
        if cls == "referee":
            return REF_COLOR
        return self.team_colors.get(team, UNKNOWN_COLOR)


def _text_color(bgr) -> tuple[int, int, int]:
    return (20, 20, 20) if sum(bgr) > 400 else (255, 255, 255)


def draw_rink_frame(base: np.ndarray, canvas: RinkCanvas, tracks: RinkTracks, frame: int, style: Style,
                    history: dict) -> np.ndarray:
    """The rink with every on-ice track in ``frame`` as a dot (goalies as squares) and a short trail."""
    img = base.copy()
    r = max(4, int(round(0.7 * canvas.px_per_m)))
    idx = [i for i in tracks.at(frame) if tracks.on_ice[i]]
    for i in idx:
        t = int(tracks.track_id[i])
        h = history.setdefault(t, [])
        h.append((frame, tracks.xy_smooth[i]))
        while h and h[0][0] < frame - style.trail_frames:
            h.pop(0)
    for i in idx:
        t = int(tracks.track_id[i])
        col = style.color(tracks.cls[i], tracks.team[i])
        pts = canvas.to_px(np.array([p for _, p in history.get(t, [])]))
        if len(pts) > 1:
            cv2.polylines(img, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], False,
                          tuple(int(0.55 * c + 0.45 * 120) for c in col), max(1, r // 3), cv2.LINE_AA)
    for i in idx:
        col = style.color(tracks.cls[i], tracks.team[i])
        u, v = np.round(canvas.to_px(tracks.xy_smooth[i])[0]).astype(int)
        if tracks.cls[i] == "goalie":
            cv2.rectangle(img, (u - r, v - r), (u + r, v + r), col, -1, cv2.LINE_AA)
            cv2.rectangle(img, (u - r, v - r), (u + r, v + r), (30, 30, 30), 2, cv2.LINE_AA)
        else:
            cv2.circle(img, (u, v), r, col, -1, cv2.LINE_AA)
            cv2.circle(img, (u, v), r, (30, 30, 30), 2, cv2.LINE_AA)
        num = tracks.number[i]
        if num:
            fs = 0.032 * r
            (tw, th), _ = cv2.getTextSize(num, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
            cv2.putText(img, num, (u - tw // 2, v + th // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, _text_color(col), 2,
                        cv2.LINE_AA)
    return img


def draw_camera_frame(frame_bgr: np.ndarray, tracks: RinkTracks, frame: int, style: Style) -> np.ndarray:
    """Camera view with a ring at each tracked foot point (where the rink position comes from)."""
    img = frame_bgr
    s = max(1, img.shape[1] // 1000)
    for i in tracks.at(frame):
        col = style.color(tracks.cls[i], tracks.team[i]) if tracks.on_ice[i] else (90, 90, 90)
        x, y = np.round(tracks.foot[i]).astype(int)
        cv2.ellipse(img, (x, y), (9 * s, 4 * s), 0, 0, 360, col, 2 * s, cv2.LINE_AA)
        if tracks.number[i]:
            cv2.putText(img, tracks.number[i], (x - 8 * s, y + 18 * s), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (0, 0, 0),
                        4 * s, cv2.LINE_AA)
            cv2.putText(img, tracks.number[i], (x - 8 * s, y + 18 * s), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, col,
                        s + 1, cv2.LINE_AA)
    return img


def render_video(video: str | Path, tracks: RinkTracks, out: str | Path, start: Optional[int] = None,
                 end: Optional[int] = None, width: int = 1600, style: Optional[Style] = None,
                 progress=None) -> int:
    """Camera view (top) and rink (bottom), ``width`` px wide, for MOT frames ``start..end``
    (1-based, inclusive; default: the whole run). Returns the number of frames written."""
    style = style or Style()
    start = int(tracks.frame.min()) if start is None else start
    end = int(tracks.frame.max()) if end is None else end
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"could not open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, start - 1)
    canvas = RinkCanvas(px_per_m=width / (geometry.LENGTH + 3.0), margin_m=1.5)
    base = render_rink(canvas, landmarks=False)
    rw, rh = canvas.size
    writer = None
    history: dict = {}
    n = 0
    try:
        for f in range(start, end + 1):
            ok, img = cap.read()
            if not ok:
                break
            cam = draw_camera_frame(img, tracks, f, style)
            ch = int(round(cam.shape[0] * width / cam.shape[1]))
            cam = cv2.resize(cam, (width, ch), interpolation=cv2.INTER_AREA)
            rink = draw_rink_frame(base, canvas, tracks, f, style, history)
            if rw != width:
                rink = cv2.resize(rink, (width, int(round(rh * width / rw))))
            panel = np.vstack([cam, rink])
            cv2.putText(panel, f"frame {f}  t={(f - 1) / fps / 60:.0f}:{((f - 1) / fps) % 60:04.1f}",
                        (10, ch - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            if writer is None:
                Path(out).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (panel.shape[1], panel.shape[0]))
            writer.write(panel)
            n += 1
            if progress and n % 300 == 0:
                progress(n, end - start + 1)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    return n


def team_colors_from_summary(summary: dict) -> dict:
    """Team colors (BGR) from an hv-track ``<seq>.json`` summary, when it recorded them."""
    teams = (summary.get("identity") or {}).get("teams") or {}
    cents = teams.get("centroids_lab") or {}
    out = {}
    if "white" in cents:
        out["W"] = (245, 245, 245)
    if "color" in cents:
        out["C"] = lab_to_bgr(cents["color"])
    return out


__all__ = ["read_mot", "read_ids", "project_run", "RinkTracks", "render_video", "Style",
           "team_colors_from_summary", "track_labels"]
