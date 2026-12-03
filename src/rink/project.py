"""Stage B: put tracked players on the top-down rink.

Takes an ``hv-track`` run (``<seq>.txt`` in MOT format, and ``<seq>.ids.csv`` with team and
number when it was run with ``--identify``) and a rink calibration, and gives every box a rink
position in meters::

    foot point (bottom-center of the box) -> calibration.image_to_rink -> (x, y) meters

Positions are smoothed per track with a short centered moving average, since box bottoms jitter
by a few pixels from frame to frame. Team and number are decided per track (the most common
team over the track's frames, and the number it was locked or verified as), so a dot doesn't
flicker between labels.

``build_players`` joins track pieces that belong to one person (a player hidden behind others
often comes back with a new track id), fills the frames between sightings (and the frames that
were skipped with a frame step), and keeps a hidden player on the display for a few seconds.
``render_video`` draws the camera view with a ring under each player, and the rink below it:
filled dots for players in sight, hollow ones where we think a hidden player is.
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
              "foot_x", "foot_y", "occluded"]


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


def leg_overlap(frame: np.ndarray, boxes: np.ndarray, band: float = 0.4) -> np.ndarray:
    """For each box (xyxy), the largest share of its bottom ``band`` (the legs, where the foot point
    comes from) covered by another box in the same frame. Near 0 = a clean view of the skates."""
    out = np.zeros(len(boxes))
    order = np.argsort(frame, kind="stable")
    u, starts = np.unique(frame[order], return_index=True)
    for a, b in zip(starts, list(starts[1:]) + [len(order)]):
        idx = order[a:b]
        if len(idx) < 2:
            continue
        bx = boxes[idx]
        legs = bx.copy()
        legs[:, 1] = bx[:, 3] - band * (bx[:, 3] - bx[:, 1])
        ix = np.clip(np.minimum(legs[:, None, 2], bx[None, :, 2]) - np.maximum(legs[:, None, 0], bx[None, :, 0]), 0, None)
        iy = np.clip(np.minimum(legs[:, None, 3], bx[None, :, 3]) - np.maximum(legs[:, None, 1], bx[None, :, 1]), 0, None)
        inter = ix * iy
        np.fill_diagonal(inter, 0)
        area = np.maximum((legs[:, 2] - legs[:, 0]) * (legs[:, 3] - legs[:, 1]), 1e-9)
        out[idx] = inter.max(axis=1) / area
    return out


@dataclass
class GoalieConfig:
    """Goalies rarely leave their crease, so their position is pulled toward it, gently when the
    view of their skates is clean and strongly when another player overlaps them (the box, and so
    the foot point, is then often wrong). It's a Gaussian blend: a prior around the top of the
    crease (``crease_offset_m`` out from the goal line, spread ``prior_sigma_m``) and the
    measurement (``clean_sigma_m`` or ``occluded_sigma_m``). A clean sighting further than
    ``far_m`` from the net is left alone: then it's a goalie playing the puck, or a misclassified
    skater."""

    crease_offset_m: float = 1.2
    prior_sigma_m: float = 2.5
    clean_sigma_m: float = 0.4
    occluded_sigma_m: float = 3.0
    occluded_overlap: float = 0.15  # leg_overlap above this counts as occluded
    far_m: float = 12.0
    hold_s: float = 15.0  # a hidden goalie stays near the net this long
    max_track_m: float = 8.0  # a "goalie" track whose median position is further than this from a crease is a skater


def crease_point(side: float, cfg: GoalieConfig) -> np.ndarray:
    """Top of the crease of the net at x = side * goal line (side = +1 or -1)."""
    return np.array([np.sign(side) * (geometry.GOAL_LINE_FT * geometry.FT - cfg.crease_offset_m), 0.0])


def goalie_prior(xy: np.ndarray, occluded: np.ndarray, cfg: GoalieConfig) -> np.ndarray:
    """Pull one goalie track's positions (N, 2) toward their crease (the net on the side where most
    of the track is)."""
    ok = np.isfinite(xy).all(1)
    if not ok.any():
        return xy
    m = crease_point(np.median(xy[ok, 0]) or 1.0, cfg)
    sm = np.where(occluded, cfg.occluded_sigma_m, cfg.clean_sigma_m)
    wm, wp = 1 / sm**2, 1 / cfg.prior_sigma_m**2
    post = (xy * wm[:, None] + m * wp) / (wm + wp)[:, None]
    far_clean = ~occluded & (np.linalg.norm(xy - m, axis=1) > cfg.far_m)
    out = np.where((ok & ~far_clean)[:, None], post, xy)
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
    occluded: Optional[np.ndarray] = None  # (N,) bool: another box covers this one's legs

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
                            self.team[i], self.number[i], f"{self.foot[i, 0]:.1f}", f"{self.foot[i, 1]:.1f}",
                            int(self.occluded[i]) if self.occluded is not None else ""])


def project_run(cal: RinkCalibration, mot: np.ndarray, ids: Optional[dict] = None, smooth_frames: int = 7,
                on_ice_margin: float = -0.5, goalie: Optional[GoalieConfig] = GoalieConfig()) -> RinkTracks:
    """Rink positions for every box of a run. ``on_ice_margin`` (m) is how far outside the boards
    a foot point may land and still count as on the ice: negative lets it be that far outside
    (a player leaning on the boards), positive requires it to be that far inside. ``goalie``
    pulls goalie tracks toward their crease (see :class:`GoalieConfig`; None turns it off)."""
    frame = mot[:, 0].astype(int)
    tid = mot[:, 1].astype(int)
    boxes = np.c_[mot[:, 2], mot[:, 3], mot[:, 2] + mot[:, 4], mot[:, 3] + mot[:, 5]]
    foot = foot_points(boxes)
    xy = cal.image_to_rink(foot)
    labels = track_labels(mot, ids)
    occluded = leg_overlap(frame, boxes) > (goalie or GoalieConfig()).occluded_overlap
    xs = np.full_like(xy, np.nan)
    for t in np.unique(tid):
        idx = np.flatnonzero(tid == t)
        idx = idx[np.argsort(frame[idx], kind="stable")]
        pos = xy[idx]
        if goalie is not None and labels[int(t)]["cls"] == "goalie":
            ok = np.isfinite(pos).all(1)
            med = np.median(pos[ok], axis=0) if ok.any() else None
            if med is None or np.linalg.norm(med - crease_point(med[0] or 1.0, goalie)) > goalie.max_track_m:
                labels[int(t)]["cls"] = "player"  # the detector called a skater (or someone on the bench) a goalie
            else:
                pos = goalie_prior(pos, occluded[idx], goalie)
        xs[idx] = _smooth(frame[idx], pos, smooth_frames)
    return RinkTracks(
        frame=frame, track_id=tid,
        cls=np.array([labels[t]["cls"] for t in tid]),
        foot=foot, xy=xy, xy_smooth=xs,
        on_ice=geometry.on_ice(xs, margin=on_ice_margin) & np.isfinite(xs).all(1),
        team=np.array([labels[t]["team"] for t in tid]),
        number=np.array([labels[t]["number"] for t in tid]),
        labels=labels,
        occluded=occluded,
    )


# ---------------------------------------------------------------------------------------------
# Players: tracks joined into people, with the gaps filled
# ---------------------------------------------------------------------------------------------
SEEN, HIDDEN, HELD = "seen", "hidden", "held"


@dataclass
class LinkConfig:
    """How track pieces are joined into one player and how gaps are filled.

    A track that ends is joined to one that starts later when the new one is within reach (a
    player can't skate faster than ``max_speed``, plus ``slack_m`` for detection noise), within
    ``max_gap_s``, and not contradicted by team, number or class. Between the pieces, and between
    sampled frames, positions are interpolated. A player whose last sighting is on the ice stays
    on the display for ``hold_s`` seconds (coasting to a stop) in case they reappear; one who left
    the ice (the bench, the stands) disappears straight away."""

    max_gap_s: float = 4.0
    max_speed: float = 9.0  # m/s; a fast skater is ~8-9 m/s
    slack_m: float = 2.0
    hold_s: float = 3.0
    coast_s: float = 0.4  # how long a held player keeps drifting at their last velocity
    edge_m: float = 1.0  # tracks ending this close to the boards are assumed to have left (bench doors)
    merge_m: float = 1.5  # a held ghost ends when a visible, compatible player comes this close
    short_gap_s: float = 0.5  # gaps shorter than this are detector flicker: drawn as seen
    min_life_s: float = 1.0  # players seen for less than this aren't held (usually a false detection)
    goalie: Optional[GoalieConfig] = field(default_factory=GoalieConfig)  # hidden goalies: held longer, near the net


@dataclass
class Players:
    """One row per (frame, player) for every frame of the range, sampled or not."""

    frame: np.ndarray  # (N,) 1-based
    player: np.ndarray  # (N,) player id (index into ``info``)
    xy: np.ndarray  # (N, 2) meters
    state: np.ndarray  # (N,) SEEN (sighted, or between close sightings), HIDDEN (occluded gap), HELD (after last sighting)
    info: list  # per player: {"cls", "team", "number", "tracks": [track ids]}

    def at(self, frame: int) -> np.ndarray:
        if not hasattr(self, "_by_frame"):
            order = np.argsort(self.frame, kind="stable")
            f = self.frame[order]
            u, starts = np.unique(f, return_index=True)
            ends = list(starts[1:]) + [len(f)]
            self._by_frame = {int(k): order[a:b] for k, a, b in zip(u, starts, ends)}
        return self._by_frame.get(int(frame), np.zeros(0, int))

    def write_csv(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame", "player", "x_m", "y_m", "state", "cls", "team", "number", "tracks"])
            for i in np.argsort(self.frame * 100000 + self.player, kind="stable"):
                p = self.info[self.player[i]]
                w.writerow([int(self.frame[i]), int(self.player[i]), f"{self.xy[i, 0]:.3f}", f"{self.xy[i, 1]:.3f}",
                            self.state[i], p["cls"], p["team"], p["number"], " ".join(map(str, p["tracks"]))])


def _compatible(a: dict, b: dict) -> bool:
    if (a["cls"] == "referee") != (b["cls"] == "referee"):
        return False
    if a["team"] and b["team"] and a["team"] != b["team"]:
        return False
    return not (a["number"] and b["number"] and a["number"] != b["number"])


def build_players(tracks: RinkTracks, fps: float, start: Optional[int] = None, end: Optional[int] = None,
                  cfg: Optional[LinkConfig] = None) -> Players:
    """Join track pieces into players and fill every frame in ``start..end`` (see :class:`LinkConfig`)."""
    cfg = cfg or LinkConfig()
    start = int(tracks.frame.min()) if start is None else start
    end = int(tracks.frame.max()) if end is None else end
    # each track's on-ice sightings, in frame order
    pieces = {}
    for t in np.unique(tracks.track_id):
        idx = np.flatnonzero((tracks.track_id == t) & tracks.on_ice)
        if not len(idx):
            continue
        idx = idx[np.argsort(tracks.frame[idx], kind="stable")]
        f, keep = np.unique(tracks.frame[idx], return_index=True)
        pieces[int(t)] = {"f": f, "xy": tracks.xy_smooth[idx[keep]], **tracks.labels[int(t)]}
    if not pieces:
        return Players(np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)), np.zeros(0, "<U6"), [])
    step = int(np.median(np.concatenate([np.diff(p["f"]) for p in pieces.values() if len(p["f"]) > 1] or [[1]])))
    step = max(1, step)

    # --- join pieces: greedy, shortest gap first
    ids = sorted(pieces)
    cands = []
    for a in ids:
        pa = pieces[a]
        ea, xa = pa["f"][-1], pa["xy"][-1]
        for b in ids:
            pb = pieces[b]
            gap = pb["f"][0] - ea
            if b == a or gap <= 0 or gap > cfg.max_gap_s * fps:
                continue
            d = float(np.linalg.norm(pb["xy"][0] - xa))
            if d <= cfg.max_speed * gap / fps + cfg.slack_m and _compatible(pa, pb):
                cands.append((gap, d, a, b))
    nxt, prv = {}, {}
    for gap, d, a, b in sorted(cands):
        if a not in nxt and b not in prv:
            nxt[a], prv[b] = b, a
    chains = []
    for t in ids:
        if t in prv:
            continue
        chain = [t]
        while chain[-1] in nxt:
            chain.append(nxt[chain[-1]])
        chains.append(chain)

    # --- fill each player's frames
    rows_f, rows_p, rows_xy, rows_s, info = [], [], [], [], []
    hold = int(round(cfg.hold_s * fps))
    coast = cfg.coast_s * fps
    for pid, chain in enumerate(chains):
        f = np.concatenate([pieces[t]["f"] for t in chain])
        xy = np.vstack([pieces[t]["xy"] for t in chain])
        votes = lambda k: Counter(pieces[t][k] for t in chain for _ in range(len(pieces[t]["f"])) if pieces[t][k])  # noqa: E731
        lab = {k: (votes(k).most_common(1)[0][0] if votes(k) else "") for k in ("team", "number")}
        lab["cls"] = Counter(pieces[t]["cls"] for t in chain for _ in range(len(pieces[t]["f"]))).most_common(1)[0][0]
        info.append({**lab, "tracks": chain})
        lo, hi = max(start, int(f[0])), min(end, int(f[-1]))
        if lo <= hi:
            fr = np.arange(lo, hi + 1)
            pos = np.c_[np.interp(fr, f, xy[:, 0]), np.interp(fr, f, xy[:, 1])]
            # a frame counts as seen when the sightings around it are close together (the frame step,
            # or a short detector dropout); longer gaps are a hidden player
            j = np.searchsorted(f, fr)
            prev_f = f[np.clip(j - 1, 0, len(f) - 1)]
            next_f = f[np.clip(j, 0, len(f) - 1)]
            exact = np.isin(fr, f)
            st = np.where(exact | (next_f - prev_f <= max(step, cfg.short_gap_s * fps)), SEEN, HIDDEN)
            rows_f.append(fr); rows_p.append(np.full(len(fr), pid)); rows_xy.append(pos); rows_s.append(st)
        # hold after the last sighting, unless they were leaving the ice
        last, lxy = int(f[-1]), xy[-1]
        leaving = not geometry.on_ice(lxy[None], margin=cfg.edge_m)[0]  # within edge_m of the boards
        is_goalie = cfg.goalie is not None and lab["cls"] == "goalie"
        hold_p = int(round(cfg.goalie.hold_s * fps)) if is_goalie else hold
        if hold_p and not leaving and last < end and (f[-1] - f[0]) >= cfg.min_life_s * fps:
            k = np.searchsorted(f, last - max(step, int(0.3 * fps)))
            v = (lxy - xy[min(k, len(xy) - 1)]) / max(1, last - f[min(k, len(f) - 1)])  # m per frame
            fr = np.arange(last + 1, min(end, last + hold_p) + 1)
            fr = fr[fr >= start]
            if len(fr):
                dt = fr - last
                if is_goalie:  # settle back toward the top of the crease over ~1 s
                    c = crease_point(np.median(xy[:, 0]) or 1.0, cfg.goalie)
                    a = 1 - np.exp(-dt / fps)
                    pos = lxy + a[:, None] * (c - lxy)
                else:
                    drift = coast * (1 - np.exp(-dt / max(coast, 1e-9)))
                    pos = lxy + drift[:, None] * v
                inside = geometry.on_ice(pos, margin=0.3)
                pos[~inside] = lxy
                rows_f.append(fr); rows_p.append(np.full(len(fr), pid)); rows_xy.append(pos)
                rows_s.append(np.full(len(fr), HELD))
    if not rows_f:
        return Players(np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)), np.zeros(0, "<U6"), info)
    fr, pl = np.concatenate(rows_f), np.concatenate(rows_p)
    xy, st = np.vstack(rows_xy), np.concatenate(rows_s)
    # A held ghost that a visible, compatible player walks into is that player under a new track id
    # (or someone who replaced them): end the ghost there rather than showing both. And a hidden or
    # held player can't be somewhere else while a visible player has the same team and number.
    keep = np.ones(len(fr), bool)
    ended: dict[int, int] = {}
    order = np.argsort(fr, kind="stable")
    u, starts = np.unique(fr[order], return_index=True)
    for f_, a, b in zip(u, starts, list(starts[1:]) + [len(order)]):
        idx = order[a:b]
        seen = idx[st[idx] == SEEN]
        seen_ids = {(info[int(pl[j])]["team"], info[int(pl[j])]["number"]) for j in seen
                    if info[int(pl[j])]["number"]}
        for i in idx[st[idx] != SEEN]:
            p_ = info[int(pl[i])]
            if p_["number"] and (p_["team"], p_["number"]) in seen_ids:
                keep[i] = False
                if st[i] == HELD:
                    ended.setdefault(int(pl[i]), int(f_))
        for i in idx[(st[idx] == HELD) & keep[idx]]:
            pid = int(pl[i])
            if pid in ended:
                keep[i] = False
                continue
            near = seen[np.linalg.norm(xy[seen] - xy[i], axis=1) < cfg.merge_m] if len(seen) else seen
            if any(_compatible(info[pid], info[int(pl[j])]) for j in near):
                ended[pid] = int(f_)
                keep[i] = False
    return Players(fr[keep], pl[keep], xy[keep], st[keep], info)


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


def draw_rink_frame(base: np.ndarray, canvas: RinkCanvas, players: Players, frame: int, style: Style,
                    history: dict) -> np.ndarray:
    """The rink with every player in ``frame``: a filled dot when seen, a hollow one where we think
    they are while hidden (goalies as squares), and a short trail."""
    img = base.copy()
    r = max(4, int(round(0.7 * canvas.px_per_m)))
    idx = players.at(frame)
    for i in idx:
        h = history.setdefault(int(players.player[i]), [])
        h.append((frame, players.xy[i]))
        while h and h[0][0] < frame - style.trail_frames:
            h.pop(0)
    for i in idx:
        p = players.info[players.player[i]]
        col = style.color(p["cls"], p["team"])
        pts = canvas.to_px(np.array([q for _, q in history.get(int(players.player[i]), [])]))
        if len(pts) > 1:
            cv2.polylines(img, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], False,
                          tuple(int(0.55 * c + 0.45 * 120) for c in col), max(1, r // 3), cv2.LINE_AA)
    for i in idx:
        p = players.info[players.player[i]]
        col = style.color(p["cls"], p["team"])
        seen = players.state[i] == SEEN
        u, v = np.round(canvas.to_px(players.xy[i])[0]).astype(int)
        edge = (30, 30, 30) if seen else tuple(int(0.6 * c) for c in col)
        if p["cls"] == "goalie":
            if seen:
                cv2.rectangle(img, (u - r, v - r), (u + r, v + r), col, -1, cv2.LINE_AA)
            cv2.rectangle(img, (u - r, v - r), (u + r, v + r), edge, 2, cv2.LINE_AA)
        else:
            if seen:
                cv2.circle(img, (u, v), r, col, -1, cv2.LINE_AA)
            else:  # hidden: a hollow ring in the team color, so it reads as "about here"
                cv2.circle(img, (u, v), r, col, max(2, r // 4), cv2.LINE_AA)
            cv2.circle(img, (u, v), r, edge, 1 if not seen else 2, cv2.LINE_AA)
        if p["number"]:
            fs = 0.032 * r
            (tw, th), _ = cv2.getTextSize(p["number"], cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
            tc = _text_color(col) if seen else (60, 60, 60)
            cv2.putText(img, p["number"], (u - tw // 2, v + th // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, tc, 2, cv2.LINE_AA)
    return img


def draw_camera_frame(frame_bgr: np.ndarray, players: Players, frame: int, style: Style,
                      cal: RinkCalibration) -> np.ndarray:
    """Camera view with a ring where each player stands (dashed while hidden)."""
    img = frame_bgr
    s = max(1, img.shape[1] // 1000)
    idx = players.at(frame)
    if not len(idx):
        return img
    px = cal.rink_to_image(players.xy[idx])
    for i, (x, y) in zip(idx, px):
        if not np.isfinite([x, y]).all():
            continue
        p = players.info[players.player[i]]
        col = style.color(p["cls"], p["team"])
        x, y = int(round(x)), int(round(y))
        if players.state[i] == SEEN:
            cv2.ellipse(img, (x, y), (9 * s, 4 * s), 0, 0, 360, col, 2 * s, cv2.LINE_AA)
        else:
            for a in range(0, 360, 60):
                cv2.ellipse(img, (x, y), (9 * s, 4 * s), 0, a, a + 30, col, 2 * s, cv2.LINE_AA)
        if p["number"]:
            cv2.putText(img, p["number"], (x - 8 * s, y + 18 * s), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (0, 0, 0),
                        4 * s, cv2.LINE_AA)
            cv2.putText(img, p["number"], (x - 8 * s, y + 18 * s), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, col,
                        s + 1, cv2.LINE_AA)
    return img


def render_video(video: str | Path, players: Players, cal: RinkCalibration, out: str | Path,
                 start: int, end: int, width: int = 1600, style: Optional[Style] = None, progress=None) -> int:
    """Camera view (top) and rink (bottom), ``width`` px wide, for frames ``start..end`` (1-based,
    inclusive), every frame (positions between sampled frames are filled in by
    :func:`build_players`). Returns the number of frames written."""
    style = style or Style()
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
            cam = draw_camera_frame(img, players, f, style, cal)
            ch = int(round(cam.shape[0] * width / cam.shape[1]))
            cam = cv2.resize(cam, (width, ch), interpolation=cv2.INTER_AREA)
            rink = draw_rink_frame(base, canvas, players, f, style, history)
            if rw != width:
                rink = cv2.resize(rink, (width, int(round(rh * width / rw))))
            panel = np.vstack([cam, rink])
            t = (f - 1) / fps
            cv2.putText(panel, f"frame {f}  t={int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:04.1f}",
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


__all__ = ["read_mot", "read_ids", "project_run", "RinkTracks", "build_players", "Players", "LinkConfig",
           "GoalieConfig", "goalie_prior", "leg_overlap",
           "render_video", "Style", "team_colors_from_summary", "track_labels"]
