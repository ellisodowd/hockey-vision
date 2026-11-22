"""Per-track identity state machine that runs OCR only where a number is still in doubt.

::

    UNKNOWN --enough agreeing reads--> LOCKED --suspicion trigger--> VERIFY
       ^                                  ^                          |
       |                                  +--prior re-read (cheap)---+
       |                                  +--different number read---+  (reassigned)
     new track id (incl. after leaving the frame long enough to be dropped by the tracker)

* UNKNOWN / VERIFY tracks get OCR on "clean" crops (big enough, not overlapping anyone),
  at most once every ``ocr_every`` processed frames per track.
* LOCKED tracks get no OCR at all.
* Suspicion triggers (LOCKED -> VERIFY; votes are reset in any state):
    - ``reentered``: tracker re-associated a LOST track by motion alone
    - ``low_score_match`` / ``weak_match``: tracker matched it with a low-confidence detection
      or a low IoU to the prediction
    - ``crossed``: the box overlapped another track and has now separated
    - ``duplicate``: two live tracks locked to the same (team, number)
* In VERIFY the old number is kept as a prior: ``verify_reads`` agreeing reads re-lock it, while a
  different number has to meet the full lock bar. If two players swapped ids while crossing, each
  re-locks to the other's number, which fixes the swap.

A player who leaves and comes back long after usually gets a new track id from the tracker, and
so starts in UNKNOWN. Once it locks, :meth:`IdentityManager.summary` groups all track ids that
share the same (team, number) into one player.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Optional

import numpy as np

from identify.crops import jersey_color, torso_crop
from identify.ocr import OCRBackend, OCRRead
from identify.roster import Roster
from identify.team import TeamAssigner
from track.base import TrackEvent
from track.matching import iou_matrix


class IdState(str, Enum):
    UNKNOWN = "unknown"
    LOCKED = "locked"
    VERIFY = "verify"


@dataclass
class IdentityConfig:
    ocr_every: int = 3             # min processed frames between OCR attempts on one track
    min_box_h: float = 60.0        # px; smaller boxes are too low-res to read
    clean_iou: float = 0.05        # only crop a box whose IoU with every other track is <= this
    contest_iou: float = 0.05      # IoU >= this with another track marks both as contested
    weak_match_iou: float = 0.3    # tracker match IoU below this is a suspicion trigger
    min_read_conf: float = 0.5     # ignore OCR reads below this confidence
    lock_reads: int = 3            # reads of the top number needed to lock from scratch
    lock_share: float = 0.7        # top number's share of the vote weight needed to lock
    verify_reads: int = 2          # reads of the prior number needed to re-lock in VERIFY


@dataclass
class TrackIdentity:
    track_id: int
    state: IdState = IdState.UNKNOWN
    number: Optional[int] = None   # locked number, or the prior while in VERIFY
    team: Optional[str] = None
    conf: float = 0.0
    reason: str = ""               # why it is in VERIFY
    contested: bool = False
    last_ocr_t: int = -(10**9)
    ocr_reads: int = 0
    vote_w: dict[int, float] = field(default_factory=lambda: defaultdict(float))
    vote_n: dict[int, int] = field(default_factory=lambda: defaultdict(int))

    def reset_votes(self) -> None:
        self.vote_w.clear()
        self.vote_n.clear()

    def top(self) -> tuple[Optional[int], int, float]:
        """(number, n_reads, share of vote weight) for the current leader."""
        if not self.vote_w:
            return None, 0, 0.0
        n = max(self.vote_w, key=self.vote_w.get)
        return n, self.vote_n[n], self.vote_w[n] / sum(self.vote_w.values())

    @property
    def label(self) -> str:
        team = self.team or ""
        if self.state == IdState.LOCKED:
            return f"#{self.number}{team}"
        if self.state == IdState.VERIFY and self.number is not None:
            return f"#{self.number}?{team}"
        lead, _, _ = self.top()
        return f"({lead}){team}" if lead is not None else f"?{team}"  # tentative OCR leader


class IdentityManager:
    def __init__(
        self,
        ocr: OCRBackend,
        *,
        roster: Optional[Roster] = None,
        teams: Optional[TeamAssigner] = None,
        config: Optional[IdentityConfig] = None,
    ) -> None:
        self.ocr = ocr
        self.roster = roster or Roster()
        self.teams = teams
        self.cfg = config or IdentityConfig()
        self.ids: dict[int, TrackIdentity] = {}
        self.events: list[dict] = []   # (frame, track_id, event, number, detail) log
        self.t = 0                     # processed-frame counter (independent of --stride)
        self.ocr_crops = 0
        self._frame = 0

    # ------------------------------------------------------------------ transitions
    def _log(self, ident: TrackIdentity, event: str, detail: str = "") -> None:
        self.events.append(dict(frame=self._frame, track_id=ident.track_id, event=event,
                                number=ident.number, detail=detail))

    def _suspect(self, ident: TrackIdentity, reason: str) -> None:
        ident.reset_votes()
        if self.teams is not None and reason in ("crossed", "reentered"):
            self.teams.forget(ident.track_id)  # color history may belong to someone else now
        if ident.state == IdState.LOCKED:
            ident.state = IdState.VERIFY
            ident.reason = reason
            self._log(ident, "verify", reason)

    def _lock(self, ident: TrackIdentity, number: int, share: float) -> None:
        prev_state, prev = ident.state, ident.number
        ident.state, ident.number, ident.reason = IdState.LOCKED, number, ""
        ident.conf = share * ident.vote_w[number] / max(ident.vote_n[number], 1)
        if prev_state == IdState.VERIFY and prev == number:
            self._log(ident, "confirmed")
        elif prev_state == IdState.VERIFY and prev is not None:
            self._log(ident, "reassigned", f"was #{prev}")
        else:
            self._log(ident, "locked")

    def _apply_read(self, ident: TrackIdentity, read: OCRRead) -> None:
        n = read.number
        if n is None or read.conf < self.cfg.min_read_conf or not self.roster.allows(n):
            return
        ident.vote_w[n] += read.conf
        ident.vote_n[n] += 1
        top, n_top, share = ident.top()
        if share < self.cfg.lock_share:
            return
        if ident.state == IdState.VERIFY and top == ident.number and n_top >= self.cfg.verify_reads:
            self._lock(ident, top, share)
        elif n_top >= self.cfg.lock_reads:
            self._lock(ident, top, share)

    # ------------------------------------------------------------------ main
    def step(
        self,
        frame_idx: int,
        frame: np.ndarray,
        tracks: np.ndarray,
        events: Optional[Mapping[int, TrackEvent]] = None,
    ) -> list[TrackIdentity]:
        """Update identities for this frame's tracks ``(M, 7) [x1,y1,x2,y2,id,score,cls]``.

        ``events`` comes from the tracker's ``last_events`` (None if it doesn't report them).
        Returns one :class:`TrackIdentity` per row of ``tracks``.
        """
        self.t += 1
        self._frame = frame_idx
        cfg, events = self.cfg, events or {}
        tracks = np.asarray(tracks).reshape(-1, 7)
        tids = [int(t) for t in tracks[:, 4]]  # plain ints: they become dict/JSON keys
        if len(tracks) > 1:
            ious = iou_matrix(tracks[:, :4], tracks[:, :4])
            np.fill_diagonal(ious, 0.0)
            max_iou = ious.max(axis=1)
        else:
            max_iou = np.zeros(len(tracks))

        # 1) bookkeeping + suspicion triggers
        idents = []
        for k, tid in enumerate(tids):
            ident = self.ids.get(tid)
            if ident is None:
                ident = self.ids[tid] = TrackIdentity(tid)
                self._log(ident, "new")
            ev = events.get(tid)
            if ev is not None:
                if ev.reactivated:
                    self._suspect(ident, "reentered")
                elif ev.low_score_match:
                    self._suspect(ident, "low_score_match")
                elif ev.match_iou < cfg.weak_match_iou:
                    self._suspect(ident, "weak_match")
            contested = bool(max_iou[k] >= cfg.contest_iou)
            if ident.contested and not contested:
                self._suspect(ident, "crossed")
            ident.contested = contested
            idents.append(ident)

        # 2) pick clean, readable boxes
        heights = tracks[:, 3] - tracks[:, 1]
        clean = [k for k, ident in enumerate(idents)
                 if not ident.contested and max_iou[k] <= cfg.clean_iou and heights[k] >= cfg.min_box_h]

        if self.teams is not None:  # color is cheap (a median); tracks with a locked team skip it
            wants = getattr(self.teams, "wants_color", lambda _tid: True)
            for k in clean:
                if wants(tids[k]):
                    self.teams.observe(tids[k], jersey_color(frame, tracks[k]))

        # 3) OCR only where the number is still in doubt
        todo, crops = [], []
        for k in clean:
            ident = idents[k]
            if ident.state == IdState.LOCKED or self.t - ident.last_ocr_t < cfg.ocr_every:
                continue
            crop = torso_crop(frame, tracks[k])
            if crop is not None:
                todo.append(ident)
                crops.append(crop)
        if crops:
            for ident, read in zip(todo, self.ocr.read(crops)):
                ident.last_ocr_t = self.t
                ident.ocr_reads += 1
                self._apply_read(ident, read)
            self.ocr_crops += len(crops)

        # 4) team labels
        if self.teams is not None:
            was_set = getattr(self.teams, "is_set", False)
            self.teams.step()
            if not was_set and getattr(self.teams, "is_set", False):
                self.events.append(dict(frame=frame_idx, track_id=-1, event="teams_set", number=None,
                                        detail=f"separation={self.teams.separation:.2f}"))
            for ident in idents:
                ident.team = self.teams.team_of(ident.track_id)

        # 5) one (team, number) per live track; the weaker claim goes back to VERIFY
        claims: dict[tuple[str, int], list[TrackIdentity]] = defaultdict(list)
        for ident in idents:
            if ident.state == IdState.LOCKED and ident.team is not None:
                claims[(ident.team, ident.number)].append(ident)
        for group in claims.values():
            if len(group) > 1:
                group.sort(key=lambda i: i.vote_w.get(i.number, 0.0), reverse=True)
                for loser in group[1:]:
                    self._suspect(loser, "duplicate")

        return idents

    # ------------------------------------------------------------------ reporting
    def summary(self) -> dict:
        players: dict[str, list[int]] = defaultdict(list)
        for ident in self.ids.values():
            if ident.number is not None:
                players[f"{ident.team or ''}#{ident.number}"].append(ident.track_id)
        states = defaultdict(int)
        for ident in self.ids.values():
            states[ident.state.value] += 1
        out = {
            "tracks": len(self.ids),
            "states": dict(states),
            "ocr_crops": self.ocr_crops,
            "players": {k: sorted(v) for k, v in sorted(players.items())},
            "per_track": {
                tid: {"state": i.state.value, "number": i.number, "team": i.team,
                      "conf": round(i.conf, 3), "ocr_reads": i.ocr_reads}
                for tid, i in sorted(self.ids.items())
            },
        }
        if self.teams is not None and hasattr(self.teams, "summary"):
            out["teams"] = self.teams.summary()
        return out
