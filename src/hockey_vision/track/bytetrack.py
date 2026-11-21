"""ByteTrack (Zhang et al., ECCV 2022): motion-only tracking-by-detection.

The idea that matters for hockey: low-confidence detections are usually *real* players who are
occluded, motion-blurred, or tiny at the far boards. Instead of thrown away, they are used in a
second association pass to keep existing tracks alive (but never to start new ones).

Per frame:
  1. Kalman-predict every track.
  2. Match high-score dets to tracked + lost tracks (IoU fused with det score).
  3. Match low-score dets to the still-unmatched *tracked* tracks (plain IoU). Leftovers -> lost.
  4. Match remaining high dets to tentative tracks (born last frame). Leftovers -> removed.
  5. Start tentative tracks from remaining high dets with score >= new_track_thresh.
  6. Remove tracks lost for more than ``track_buffer`` frames (scaled by fps).

This is the baseline. Hockey-specific extensions worth trying (SoccerNet trackers do the same):
appearance/ReID embeddings in step 2 (DeepSORT/StrongSORT/BoT-SORT), camera-motion
compensation, and jersey-number/team cues to repair ID switches after line changes.
"""
from __future__ import annotations

from enum import IntEnum
from typing import Optional

import numpy as np

from hockey_vision.track.base import EMPTY_TRACKS, TrackEvent
from hockey_vision.track.kalman import KalmanFilterXYAH, xyah_to_xyxy, xyxy_to_xyah
from hockey_vision.track.matching import iou_matrix, linear_assignment


class TrackState(IntEnum):
    TENTATIVE = 0
    TRACKED = 1
    LOST = 2
    REMOVED = 3


class STrack:
    def __init__(self, det: np.ndarray, kf: KalmanFilterXYAH, frame_id: int) -> None:
        self.kf = kf
        self.mean, self.cov = kf.initiate(xyxy_to_xyah(det[:4]))
        self.score = float(det[4])
        self.cls = int(det[5])
        self.state = TrackState.TENTATIVE
        self.track_id = 0  # assigned on confirmation so ids are contiguous
        self.start_frame = self.end_frame = frame_id
        self.hits = 1
        self.event = TrackEvent()

    @property
    def xyxy(self) -> np.ndarray:
        return xyah_to_xyxy(self.mean)

    def predict(self) -> None:
        if self.state != TrackState.TRACKED:
            self.mean[7] = 0.0  # don't let a lost track's height keep growing/shrinking
        self.mean, self.cov = self.kf.predict(self.mean, self.cov)

    def update(self, det: np.ndarray, frame_id: int, *, low_score: bool = False) -> None:
        self.event = TrackEvent(
            reactivated=self.state == TrackState.LOST,
            low_score_match=low_score,
            match_iou=float(iou_matrix(self.xyxy[None], det[None, :4])[0, 0]),
        )
        self.mean, self.cov = self.kf.update(self.mean, self.cov, xyxy_to_xyah(det[:4]))
        self.score = float(det[4])
        self.cls = int(det[5])
        self.state = TrackState.TRACKED
        self.end_frame = frame_id
        self.hits += 1


class ByteTracker:
    def __init__(
        self,
        *,
        frame_rate: float = 30.0,
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.6,
        match_thresh: float = 0.8,
        second_match_thresh: float = 0.5,
        unconfirmed_match_thresh: float = 0.7,
        track_buffer: int = 30,
        fuse_score: bool = True,
        class_aware: bool = True,
    ) -> None:
        """Thresholds on matching are max *costs* (1 - IoU), as in the ByteTrack reference code.

        ``track_buffer`` is in frames at 30 fps; it is rescaled to ``frame_rate``.
        """
        self.high = track_high_thresh
        self.low = track_low_thresh
        self.new_thresh = new_track_thresh
        self.match_thresh = match_thresh
        self.second_thresh = second_match_thresh
        self.unconfirmed_thresh = unconfirmed_match_thresh
        self.max_time_lost = max(1, int(round(frame_rate / 30.0 * track_buffer)))
        self.fuse_score = fuse_score
        self.class_aware = class_aware
        self.kf = KalmanFilterXYAH()
        self.reset()

    def reset(self) -> None:
        self.tracks: list[STrack] = []
        self.last_events: dict[int, TrackEvent] = {}
        self.frame_id = 0
        self._next_id = 1

    # ------------------------------------------------------------------ helpers
    def _associate(self, tracks: list[STrack], dets: np.ndarray, thresh: float, fuse: bool):
        if not tracks or len(dets) == 0:
            return [], list(range(len(tracks))), list(range(len(dets)))
        sim = iou_matrix(np.array([t.xyxy for t in tracks]), dets[:, :4])
        if fuse:
            sim = sim * dets[None, :, 4]
        cost = 1.0 - sim
        if self.class_aware:
            tcls = np.array([t.cls for t in tracks])
            cost[tcls[:, None] != dets[None, :, 5].astype(int)] = 1e6
        return linear_assignment(cost, thresh)

    def _confirm(self, t: STrack) -> None:
        if t.track_id == 0:
            t.track_id = self._next_id
            self._next_id += 1

    # ------------------------------------------------------------------ main
    def update(self, dets: np.ndarray, frame: Optional[np.ndarray] = None) -> np.ndarray:
        self.frame_id += 1
        dets = np.asarray(dets, dtype=np.float64).reshape(-1, 6)
        s = dets[:, 4]
        high = dets[s >= self.high]
        low = dets[(s >= self.low) & (s < self.high)]

        tracked = [t for t in self.tracks if t.state == TrackState.TRACKED]
        tentative = [t for t in self.tracks if t.state == TrackState.TENTATIVE]
        lost = [t for t in self.tracks if t.state == TrackState.LOST]
        for t in self.tracks:
            t.predict()

        # 1) high dets vs tracked + lost
        pool = tracked + lost
        m1, u_trk, u_det = self._associate(pool, high, self.match_thresh, self.fuse_score)
        for ti, di in m1:
            pool[ti].update(high[di], self.frame_id)
        high_left = high[u_det]

        # 2) low dets vs still-unmatched tracks that were being tracked (not lost ones)
        r_tracked = [pool[i] for i in u_trk if pool[i].state == TrackState.TRACKED]
        m2, u_trk2, _ = self._associate(r_tracked, low, self.second_thresh, fuse=False)
        for ti, di in m2:
            r_tracked[ti].update(low[di], self.frame_id, low_score=True)
        for i in u_trk2:
            r_tracked[i].state = TrackState.LOST

        # 3) remaining high dets vs tentative tracks (confirm or drop)
        m3, u_tent, u_det3 = self._associate(tentative, high_left, self.unconfirmed_thresh, self.fuse_score)
        for ti, di in m3:
            tentative[ti].update(high_left[di], self.frame_id)
            self._confirm(tentative[ti])
        for i in u_tent:
            tentative[i].state = TrackState.REMOVED

        # 4) new tracks
        new = []
        for d in high_left[u_det3]:
            if d[4] < self.new_thresh:
                continue
            t = STrack(d, self.kf, self.frame_id)
            if self.frame_id == 1:  # nothing to confirm against on the first frame
                t.state = TrackState.TRACKED
                self._confirm(t)
            new.append(t)

        # 5) expire long-lost tracks
        for t in self.tracks:
            if t.state == TrackState.LOST and self.frame_id - t.end_frame > self.max_time_lost:
                t.state = TrackState.REMOVED

        self.tracks = [t for t in self.tracks + new if t.state != TrackState.REMOVED]

        out = [t for t in self.tracks if t.state == TrackState.TRACKED and t.end_frame == self.frame_id]
        self.last_events = {t.track_id: t.event for t in out}
        if not out:
            return EMPTY_TRACKS.copy()
        return np.array([[*t.xyxy, t.track_id, t.score, t.cls] for t in out], dtype=np.float32)
