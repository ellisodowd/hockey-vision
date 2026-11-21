"""Name -> tracker factory. Add new trackers (SORT, DeepSORT, our own ReID tracker, ...) here."""
from __future__ import annotations

from hockey_vision.track.base import Tracker

# Trackers implemented in this repo (fed by our Detector).
NATIVE_TRACKERS = ("bytetrack",)
# Ultralytics' built-in trackers, run through model.track(). Useful as a reference baseline.
ULTRALYTICS_TRACKERS = {"ul-bytetrack": "bytetrack.yaml", "ul-botsort": "botsort.yaml"}

ALL_TRACKERS = (*NATIVE_TRACKERS, *ULTRALYTICS_TRACKERS)


def build_tracker(name: str, *, frame_rate: float, **kwargs) -> Tracker:
    if name == "bytetrack":
        from hockey_vision.track.bytetrack import ByteTracker

        return ByteTracker(frame_rate=frame_rate, **kwargs)
    raise ValueError(f"unknown tracker {name!r}; choose from {', '.join(ALL_TRACKERS)}")
