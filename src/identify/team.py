"""Team assignment from jersey color: a white team ("W") and an other-color team ("C").

Each track keeps a running mean of its torso color (OpenCV Lab, 0-255). Two phases:

1. **Setting the team colors.** Every ``refit_every`` frames the track means are clustered into
   two groups with k-means. The whiter centroid (high L, low chroma) is the white team. The
   fit's confidence is ``separation`` = centroid distance / RMS distance of tracks to their own
   centroid. Once ``set_stable_fits`` fits in a row clear ``set_separation`` and neither
   centroid moves more than ``set_max_drift``, the colors are **set** and never refit again.
2. **Locking tracks.** After the colors are set, a track whose mean is clearly closer to one
   centroid (``margin`` = (d_far - d_near) / (d_far + d_near) >= ``track_lock_margin``, over
   at least ``track_lock_samples`` samples) locks to that team. Locked tracks need no more color
   samples (:meth:`TeamAssigner.wants_color` is False). :meth:`forget` unlocks a track, e.g.
   after it crossed another player and the box may now be someone else.

Before the colors are set, :meth:`team_of` returns a provisional nearest-centroid label. If the
two k-means colors are closer than ``set_min_distance`` there is really only one team in view
(e.g. a huddle): every track gets that one color's label (W if it looks white, else C) and the
colors are not set until a second, distinct color shows up.

Known gaps: referees and fans/bench (COCO ``person``) are forced into one of the two teams.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

WHITE, COLOR = "W", "C"
TEAM_NAMES = {WHITE: "white", COLOR: "color"}


def kmeans(x: np.ndarray, k: int, iters: int = 20, seed: int = 0) -> np.ndarray:
    """Plain k-means (k-means++ init). Returns (k, d) centroids."""
    rng = np.random.default_rng(seed)
    c = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        d2 = np.min(((x[:, None] - np.array(c)[None]) ** 2).sum(-1), axis=1)
        c.append(x[rng.choice(len(x), p=d2 / d2.sum())] if d2.sum() > 0 else x[rng.integers(len(x))])
    c = np.array(c, dtype=np.float64)
    for _ in range(iters):
        lbl = np.argmin(((x[:, None] - c[None]) ** 2).sum(-1), axis=1)
        new = np.array([x[lbl == j].mean(0) if np.any(lbl == j) else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return c


def whiteness(lab: np.ndarray) -> float:
    """High for white: lightness minus (weighted) chroma. ``lab`` is OpenCV Lab (a, b centered at 128)."""
    chroma = float(np.hypot(lab[1] - 128.0, lab[2] - 128.0))
    return float(lab[0]) - 2.0 * chroma


@dataclass
class TeamConfig:
    min_samples: int = 5            # color samples before a track's mean is used
    min_tracks: int = 6             # tracks with enough samples before fitting team colors
    refit_every: int = 30           # frames between fits while the colors are not set
    set_separation: float = 3.0     # fit confidence needed to set the colors
    set_stable_fits: int = 3        # consecutive confident fits needed
    set_max_drift: float = 8.0      # max centroid movement (Lab units) between those fits
    set_min_distance: float = 35.0  # Lab distance between the two colors; closer = only one team in view
    white_min_whiteness: float = 90.0  # one-color case: the color counts as white above this
    track_lock_samples: int = 10    # samples before a track can lock its team
    track_lock_margin: float = 0.4  # how much closer to its own centroid than the other


class TeamAssigner:
    def __init__(self, config: Optional[TeamConfig] = None) -> None:
        self.cfg = config or TeamConfig()
        self._sum: dict[int, np.ndarray] = {}
        self._n: dict[int, int] = {}
        self.locked: dict[int, str] = {}
        self.centroids: Optional[np.ndarray] = None   # rows: [white, color]
        self.separation = 0.0
        self.single_team: Optional[str] = None        # set while only one jersey color is in view
        self.is_set = False
        self.set_at_step: Optional[int] = None
        self.fits = 0
        self._steps = 0
        self._since_fit = 0
        self._stable = 0

    # ------------------------------------------------------------------ samples
    def wants_color(self, track_id: int) -> bool:
        return track_id not in self.locked

    def observe(self, track_id: int, color: Optional[np.ndarray]) -> None:
        if color is None or track_id in self.locked:
            return
        self._sum[track_id] = self._sum.get(track_id, 0) + color.astype(np.float64)
        self._n[track_id] = self._n.get(track_id, 0) + 1

    def forget(self, track_id: int) -> None:
        """Drop a track's color history and team lock (its box may now be a different player)."""
        self._sum.pop(track_id, None)
        self._n.pop(track_id, None)
        self.locked.pop(track_id, None)

    def _feature(self, tid: int) -> Optional[np.ndarray]:
        n = self._n.get(tid, 0)
        return self._sum[tid] / n if n >= self.cfg.min_samples else None

    # ------------------------------------------------------------------ fitting
    def _fit(self) -> None:
        ready = [t for t in self._n if self._n[t] >= self.cfg.min_samples]
        if len(ready) < max(self.cfg.min_tracks, 2):
            return
        x = np.array([self._sum[t] / self._n[t] for t in ready])
        c = kmeans(x, 2)
        if whiteness(c[1]) > whiteness(c[0]):
            c = c[::-1]
        self.fits += 1
        dist = float(np.linalg.norm(c[0] - c[1]))
        if dist < self.cfg.set_min_distance:
            # Only one jersey color in view (e.g. one team's huddle): k-means would split it in
            # two. Give every track the same provisional team and keep waiting for a second color.
            mean = x.mean(0)
            self.single_team = WHITE if whiteness(mean) >= self.cfg.white_min_whiteness else COLOR
            self.centroids, self.separation, self._stable = None, 0.0, 0
            return
        self.single_team = None
        d2 = ((x[:, None] - c[None]) ** 2).sum(-1)
        spread = float(np.sqrt(d2.min(axis=1).mean()))
        sep = dist / max(spread, 1.0)
        drift = float(np.abs(c - self.centroids).max()) if self.centroids is not None else np.inf
        self._stable = self._stable + 1 if (sep >= self.cfg.set_separation and
                                            (self._stable == 0 or drift <= self.cfg.set_max_drift)) else 0
        self.centroids, self.separation = c, sep
        if self._stable >= self.cfg.set_stable_fits:
            self.is_set = True
            self.set_at_step = self._steps

    def step(self) -> None:
        """Call once per frame. Refits periodically until the team colors are set, then never again."""
        self._steps += 1
        if self.is_set:
            return
        self._since_fit += 1
        if self.fits == 0 or self._since_fit >= self.cfg.refit_every:
            self._since_fit = 0
            self._fit()

    # ------------------------------------------------------------------ queries
    def team_of(self, track_id: int) -> Optional[str]:
        if track_id in self.locked:
            return self.locked[track_id]
        f = self._feature(track_id)
        if f is None:
            return None
        if self.centroids is None:
            return self.single_team
        d = np.linalg.norm(self.centroids - f, axis=1)
        k = int(np.argmin(d))
        team = (WHITE, COLOR)[k]
        if self.is_set and self._n[track_id] >= self.cfg.track_lock_samples:
            margin = (d[1 - k] - d[k]) / max(d[0] + d[1], 1e-6)
            if margin >= self.cfg.track_lock_margin:
                self.locked[track_id] = team
                self._sum.pop(track_id, None)
                self._n.pop(track_id, None)
        return team

    def summary(self) -> dict:
        cents = None if self.centroids is None else {
            TEAM_NAMES[t]: [round(float(v), 1) for v in self.centroids[i]] for i, t in enumerate((WHITE, COLOR))}
        return {
            "labels": {WHITE: "white team", COLOR: "other-color team"},
            "colors_set": self.is_set,
            "single_color_in_view": None if self.single_team is None else TEAM_NAMES[self.single_team],
            "set_at_frame_step": self.set_at_step,
            "separation": round(self.separation, 2),
            "fits": self.fits,
            "centroids_lab": cents,
            "locked_tracks": {TEAM_NAMES[t]: sum(v == t for v in self.locked.values()) for t in (WHITE, COLOR)},
        }
