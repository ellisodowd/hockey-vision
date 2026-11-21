"""Unsupervised team assignment from jersey color.

Each track keeps a running mean of its torso color (Lab). Every ``refit_every`` frames, the
means of tracks with enough samples are clustered with k-means into ``n_teams`` groups, and
each track gets the label of its nearest centroid ("A", "B", ...). Labels are arbitrary but kept
stable across refits by matching new centroids to old ones.

Known gaps: referees (striped, gray-ish) and goalies (pads) get forced into a team; set
``n_teams=3`` to give refs their own cluster, or filter them with a detector class later.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

LABELS = "ABCDEFGH"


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


class TeamAssigner:
    def __init__(self, n_teams: int = 2, min_samples: int = 5, min_tracks: int = 4, refit_every: int = 30) -> None:
        self.k = n_teams
        self.min_samples = min_samples
        self.min_tracks = max(min_tracks, n_teams)
        self.refit_every = refit_every
        self._sum: dict[int, np.ndarray] = {}
        self._n: dict[int, int] = {}
        self.centroids: Optional[np.ndarray] = None
        self._since_fit = 0

    def observe(self, track_id: int, color: Optional[np.ndarray]) -> None:
        if color is None:
            return
        self._sum[track_id] = self._sum.get(track_id, 0) + color.astype(np.float64)
        self._n[track_id] = self._n.get(track_id, 0) + 1

    def forget(self, track_id: int) -> None:
        """Drop a track's color history (e.g. its box may now be a different player)."""
        self._sum.pop(track_id, None)
        self._n.pop(track_id, None)

    def _feature(self, tid: int) -> Optional[np.ndarray]:
        n = self._n.get(tid, 0)
        return self._sum[tid] / n if n else None

    def step(self) -> None:
        """Call once per frame; refits periodically."""
        self._since_fit += 1
        if self.centroids is not None and self._since_fit < self.refit_every:
            return
        ready = [t for t, n in self._n.items() if n >= self.min_samples]
        if len(ready) < self.min_tracks:
            return
        x = np.array([self._feature(t) for t in ready])
        new = kmeans(x, self.k)
        if self.centroids is not None:  # keep labels stable: match new centroids to old
            cost = ((self.centroids[:, None] - new[None]) ** 2).sum(-1)
            r, c = linear_sum_assignment(cost)
            new = new[c[np.argsort(r)]]
        self.centroids = new
        self._since_fit = 0

    def team_of(self, track_id: int) -> Optional[str]:
        f = self._feature(track_id)
        if f is None or self.centroids is None or self._n.get(track_id, 0) < self.min_samples:
            return None
        return LABELS[int(np.argmin(((self.centroids - f) ** 2).sum(-1)))]
