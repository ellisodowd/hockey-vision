"""Tracker interface shared by every tracker in this package."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np

EMPTY_TRACKS = np.zeros((0, 7), dtype=np.float32)


@dataclass(frozen=True)
class TrackEvent:
    """How a track got matched this frame: signals that its identity may not be the same player.

    Trackers that can report this expose ``last_events: dict[track_id, TrackEvent]`` after each
    ``update``; consumers must treat a missing attribute/entry as "no information".
    """

    reactivated: bool = False      # was LOST, re-associated by motion alone
    low_score_match: bool = False  # kept alive only by a low-confidence detection
    match_iou: float = 1.0         # IoU between the predicted box and the matched detection


class Tracker(Protocol):
    """Online tracker: fed one frame's detections at a time, in order.

    ``update`` takes dets ``(N, 6) [x1, y1, x2, y2, score, cls]`` in pixel coordinates and the
    frame itself (appearance/ReID trackers crop from it; motion-only trackers ignore it), and
    returns the tracks visible in this frame as ``(M, 7) [x1, y1, x2, y2, track_id, score, cls]``
    with ``track_id >= 1``.
    """

    def update(self, dets: np.ndarray, frame: Optional[np.ndarray] = None) -> np.ndarray: ...

    def reset(self) -> None: ...
