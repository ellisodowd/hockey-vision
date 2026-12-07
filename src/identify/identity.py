"""Per-track identity state machine that runs OCR only where a number is still in doubt.

::

    UNKNOWN --enough agreeing reads--> LOCKED --suspicion trigger--> VERIFY
       ^                                ^ ^ |                        |
       |                                | | +--recheck: a better-    |
       |                                | |    attested number wins  |  (reassigned)
       |                                | +--prior re-read (cheap)---+
       |                                +----different number read---+  (reassigned)
     new track id (incl. after leaving the frame long enough to be dropped by the tracker)

* UNKNOWN / VERIFY tracks get OCR on "clean" crops (big enough, not overlapping anyone),
  at most once every ``ocr_every`` processed frames per track.
* Every read is weighted by OCR confidence x a view-quality score (box height x crop sharpness),
  so one big, sharp view of the back outweighs several small or blurry side views. Locking needs
  ``lock_reads`` reads of the leader *and* ``lock_weight`` of summed weight.
* LOCKED tracks are re-read every ``recheck_every`` frames, only on good views (quality >=
  ``recheck_quality``), and their votes keep accumulating. When another number outweighs the
  locked one and clears the lock bar, the track is reassigned to it: this fixes early misreads
  from side views once the number turns toward the camera. ``recheck_every=0`` turns it off.
* Class check: a track whose majority detector class over its frames is in ``skip_classes``
  (e.g. referee) goes to SKIPPED: no OCR and no team-color sampling. If its majority class later
  changes to one that is not skipped, it goes back to UNKNOWN.
* Suspicion triggers (LOCKED -> VERIFY; votes are reset in any state):
    - ``reentered``: tracker re-associated a LOST track by motion alone
    - ``low_score_match`` / ``weak_match``: tracker matched it with a low-confidence detection
      or a low IoU to the prediction
    - ``crossed``: the box overlapped another track and has now separated
    - ``duplicate``: two live tracks locked to the same (team, number)
* In VERIFY the old number is kept as a prior: ``verify_reads`` agreeing reads re-lock it, while a
  different number has to meet the full lock bar. If two players swapped ids while crossing, each
  re-locks to the other's number, which fixes the swap.
* Splits (``split``): a track that reads a *different* number in VERIFY, or whose team flips after
  the team colors are set, has most likely switched players. Its identity ends there and a new one
  starts under a new output id (``out_id``), so the number locked before the switch stays with the
  frames before it. Output ids are ``SPLIT_ID_BASE * k + tracker id`` for the k-th split. A recheck
  that overturns an early misread while LOCKED (no suspicion trigger) still relabels the track.
* Temporal support (``lock_span``, ``change_span``): a number's reads must span ``lock_span``
  processed frames before it locks, and ``change_span`` before it replaces an established number
  (a split in VERIFY or a recheck reassignment while LOCKED). Confident misreads are right about
  their one view (a hidden digit, a fold: 77 seen as 7) but come as one- or two-read blips, while
  the real number keeps coming back, so a blip can't relabel or split a player. Re-confirming the
  prior number in VERIFY is exempt.
* Unique numbers (``unique_numbers``): two tracks on screen at once can't be the same (team,
  number). When two live tracks are locked to it, the one that locked first keeps it (ties: vote
  weight) and the other goes to VERIFY; no track can lock a (team, number) that another live track
  holds.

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

from identify.crops import jersey_color, sharpness, torso_crop
from identify.ocr import OCRBackend, OCRRead
from identify.roster import Roster
from identify.team import TeamAssigner
from track.base import TrackEvent
from track.matching import iou_matrix


class IdState(str, Enum):
    UNKNOWN = "unknown"
    LOCKED = "locked"
    VERIFY = "verify"
    SKIPPED = "skipped"            # class check: e.g. a referee, never read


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
    lock_weight: float = 1.5       # summed vote weight (conf x quality) the leader needs to lock
    good_box_h: float = 150.0      # px; boxes at least this tall get full size quality
    sharp_ref: float = 0.3         # crop sharpness (crops.sharpness) that counts as fully sharp; ~median on LiveBarn 4K; 0 = ignore
    recheck_every: int = 30        # processed frames between re-reads of a LOCKED track; 0 = never
    recheck_quality: float = 0.6   # re-read a LOCKED track only on views at least this good
    skip_classes: tuple[int, ...] = ()  # detector class ids never read (e.g. referee); () = no class check
    split: bool = True             # new output id when a track switches players (see module doc)
    unique_numbers: bool = True    # a (team, number) held by a live track can't be locked by another
    lock_span: int = 10            # processed frames a number's reads must span to lock from UNKNOWN; 0 = off
    change_span: int = 30          # ... to replace an established number (VERIFY split, LOCKED recheck); 0 = off


SPLIT_ID_BASE = 1_000_000          # output id of a track's k-th split: SPLIT_ID_BASE * k + tracker id


@dataclass
class TrackIdentity:
    track_id: int                  # the tracker's id (what the tracker and team assigner use)
    out_id: int = -1               # id written to the outputs; differs from track_id after a split
    state: IdState = IdState.UNKNOWN
    number: Optional[int] = None   # locked number, or the prior while in VERIFY
    team: Optional[str] = None
    conf: float = 0.0
    reason: str = ""               # why it is in VERIFY
    contested: bool = False
    last_ocr_t: int = -(10**9)
    ocr_reads: int = 0
    rechecks: int = 0              # OCR reads made while LOCKED
    cls_n: dict[int, int] = field(default_factory=lambda: defaultdict(int))  # detector class votes
    locked_at: int = -1            # frame the current number was locked (the unique-number tiebreak)
    sure_team: Optional[str] = None  # last team the assigner locked for this track (kept through forget)

    @property
    def cls(self) -> Optional[int]:
        """Majority detector class over the frames seen so far."""
        return max(self.cls_n, key=self.cls_n.get) if self.cls_n else None
    vote_w: dict[int, float] = field(default_factory=lambda: defaultdict(float))
    vote_n: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    vote_first: dict[int, int] = field(default_factory=dict)   # number -> processed frame of its first read
    vote_last: dict[int, int] = field(default_factory=dict)    # number -> processed frame of its latest read

    def __post_init__(self) -> None:
        if self.out_id < 0:
            self.out_id = self.track_id

    def reset_votes(self) -> None:
        self.vote_w.clear()
        self.vote_n.clear()
        self.vote_first.clear()
        self.vote_last.clear()

    def span(self, number: int) -> int:
        """Processed frames between the first and latest read of ``number`` since the votes were reset."""
        return self.vote_last.get(number, 0) - self.vote_first.get(number, 0)

    def top(self) -> tuple[Optional[int], int, float]:
        """(number, n_reads, share of vote weight) for the current leader."""
        if not self.vote_w:
            return None, 0, 0.0
        n = max(self.vote_w, key=self.vote_w.get)
        total = sum(self.vote_w.values())  # 0 when every read so far had zero view quality
        return n, self.vote_n[n], (self.vote_w[n] / total if total > 0 else 0.0)

    @property
    def label(self) -> str:
        team = self.team or ""
        if self.state == IdState.SKIPPED:
            return ""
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
        self.ids: dict[int, TrackIdentity] = {}       # tracker id -> its current identity
        self.ended: list[TrackIdentity] = []          # identities closed by a split
        self._splits: dict[int, int] = defaultdict(int)
        self._held: dict[tuple[str, int], int] = {}   # (team, number) -> tracker id of the live holder
        self.events: list[dict] = []   # (frame, track_id, event, number, detail) log
        self.t = 0                     # processed-frame counter (independent of --stride)
        self.ocr_crops = 0
        self._frame = 0

    # ------------------------------------------------------------------ transitions
    def _log(self, ident: TrackIdentity, event: str, detail: str = "") -> None:
        self.events.append(dict(frame=self._frame, track_id=ident.out_id, event=event,
                                number=ident.number, detail=detail))

    def _suspect(self, ident: TrackIdentity, reason: str) -> None:
        ident.reset_votes()
        if self.teams is not None and reason in ("crossed", "reentered"):
            self.teams.forget(ident.track_id)  # color history may belong to someone else now
        if ident.state == IdState.LOCKED:
            ident.state = IdState.VERIFY
            ident.reason = reason
            self._log(ident, "verify", reason)

    def _lock(self, ident: TrackIdentity, number: int, share: float, why: str = "") -> None:
        prev_state, prev = ident.state, ident.number
        ident.state, ident.number, ident.reason = IdState.LOCKED, number, ""
        if number != prev or prev_state != IdState.VERIFY:
            ident.locked_at = self._frame
        ident.conf = share * ident.vote_w[number] / max(ident.vote_n[number], 1)
        if prev_state == IdState.VERIFY and prev == number:
            self._log(ident, "confirmed")
        elif prev_state in (IdState.VERIFY, IdState.LOCKED) and prev is not None:
            self._log(ident, "reassigned", f"was #{prev}" + (f" ({why})" if why else ""))
        else:
            self._log(ident, "locked")

    def _split(self, ident: TrackIdentity, why: str) -> TrackIdentity:
        """End ``ident`` (it keeps its out_id and number) and start a new identity on the same track."""
        tid = ident.track_id
        self._splits[tid] += 1
        new = TrackIdentity(tid, out_id=SPLIT_ID_BASE * self._splits[tid] + tid, contested=ident.contested,
                            last_ocr_t=ident.last_ocr_t)
        new.cls_n.update(ident.cls_n)
        self._log(ident, "split", f"-> {new.out_id} ({why})")
        self.ended.append(ident)
        self.ids[tid] = new
        self._log(new, "new", f"split from {ident.out_id} ({why})")
        return new

    def _blocked(self, ident: TrackIdentity, number: int) -> bool:
        """Another live track holds (team, number), so ``ident`` may not lock it."""
        if not self.cfg.unique_numbers or ident.team is None:
            return False
        holder = self._held.get((ident.team, number))
        return holder is not None and holder != ident.track_id

    def _class_check(self, ident: TrackIdentity, cls: int) -> None:
        """Move a track in or out of SKIPPED as its majority detector class changes."""
        ident.cls_n[cls] += 1
        skip = ident.cls in self.cfg.skip_classes
        if skip and ident.state != IdState.SKIPPED:
            ident.state, ident.number, ident.conf, ident.reason = IdState.SKIPPED, None, 0.0, ""
            ident.reset_votes()
            if self.teams is not None:
                self.teams.forget(ident.track_id)
            self._log(ident, "skipped", f"class {ident.cls}")
        elif not skip and ident.state == IdState.SKIPPED:
            ident.state = IdState.UNKNOWN
            self._log(ident, "unskipped", f"class {ident.cls}")

    def view_quality(self, box_h: float, crop: np.ndarray) -> float:
        """0-1 score for how readable this view should be: box height x crop sharpness."""
        cfg = self.cfg
        size_q = min(1.0, box_h / cfg.good_box_h) if cfg.good_box_h > 0 else 1.0
        sharp_q = min(1.0, sharpness(crop) / cfg.sharp_ref) if cfg.sharp_ref > 0 else 1.0
        return size_q * sharp_q

    def _apply_read(self, ident: TrackIdentity, read: OCRRead, quality: float = 1.0) -> None:
        cfg = self.cfg
        n = read.number
        if n is None or read.conf < cfg.min_read_conf or not self.roster.allows(n):
            return
        ident.vote_w[n] += read.conf * quality
        ident.vote_n[n] += 1
        ident.vote_first.setdefault(n, self.t)
        ident.vote_last[n] = self.t
        top, n_top, share = ident.top()
        if self._blocked(ident, top):
            return
        # Temporal support: a confident misread is right about that one view (a fold, a stick, a
        # hidden digit) but doesn't last, while the real number keeps coming back. A number has to
        # be read over a span of frames before it locks, and over a longer one before it replaces
        # an established number, so a short burst of misreads can't relabel or split a player.
        changing = ident.number is not None and top != ident.number
        if ident.span(top) < (cfg.change_span if changing else cfg.lock_span):
            if not (ident.state == IdState.VERIFY and top == ident.number):   # cheap re-confirm is exempt
                return
        if ident.state == IdState.LOCKED:
            # recheck: another number takes over once it outweighs the locked one and would have
            # locked on its own (share is not required: early misreads still hold weight)
            if (top != ident.number and n_top >= cfg.lock_reads and ident.vote_w[top] >= cfg.lock_weight
                    and ident.vote_w[top] > ident.vote_w.get(ident.number, 0.0)):
                self._lock(ident, top, share, "recheck")
            return
        if share < cfg.lock_share:
            return
        if ident.state == IdState.VERIFY and top == ident.number and n_top >= cfg.verify_reads:
            self._lock(ident, top, share)
        elif n_top >= cfg.lock_reads and ident.vote_w[top] >= cfg.lock_weight:
            if cfg.split and ident.state == IdState.VERIFY and ident.number is not None:
                # a different number after a suspicion trigger: the track switched players
                new = self._split(ident, f"was #{ident.number}, reads #{top}")
                new.team = ident.team if self.teams is None else None
                new.vote_w.update(ident.vote_w)   # votes since the trigger belong to the new player
                new.vote_n.update(ident.vote_n)
                new.vote_first.update(ident.vote_first)
                new.vote_last.update(ident.vote_last)
                if self.teams is not None:
                    self.teams.forget(ident.track_id)   # its color history may be the old player's
                self._lock(new, top, share)
            else:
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

        # live holders of each (team, number), from the state left by the last frame
        self._held = {}
        if cfg.unique_numbers:
            for tid in tids:
                ident = self.ids.get(tid)
                if ident is not None and ident.state == IdState.LOCKED and ident.team is not None:
                    self._held.setdefault((ident.team, ident.number), tid)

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
            if cfg.skip_classes:
                self._class_check(ident, int(tracks[k, 6]))
            idents.append(ident)

        # 2) pick clean, readable boxes
        heights = tracks[:, 3] - tracks[:, 1]
        clean = [k for k, ident in enumerate(idents)
                 if ident.state != IdState.SKIPPED and not ident.contested
                 and max_iou[k] <= cfg.clean_iou and heights[k] >= cfg.min_box_h]

        if self.teams is not None:  # color is cheap (a median); tracks with a locked team skip it
            wants = getattr(self.teams, "wants_color", lambda _tid: True)
            for k in clean:
                if wants(tids[k]):
                    self.teams.observe(tids[k], jersey_color(frame, tracks[k]))

        # 3) OCR where the number is in doubt, plus occasional rechecks of locked tracks on good views
        todo, crops, quals = [], [], []
        for k in clean:
            ident = idents[k]
            if ident.state == IdState.LOCKED:
                if cfg.recheck_every <= 0 or self.t - ident.last_ocr_t < cfg.recheck_every:
                    continue
            elif self.t - ident.last_ocr_t < cfg.ocr_every:
                continue
            crop = torso_crop(frame, tracks[k])
            if crop is None:
                continue
            q = self.view_quality(float(heights[k]), crop)
            if ident.state == IdState.LOCKED and q < cfg.recheck_quality:
                continue  # wait for a good view; the next good one is read right away
            todo.append(ident)
            crops.append(crop)
            quals.append(q)
        if crops:
            for ident, read, q in zip(todo, self.ocr.read(crops), quals):
                ident.last_ocr_t = self.t
                ident.ocr_reads += 1
                if ident.state == IdState.LOCKED:
                    ident.rechecks += 1
                self._apply_read(ident, read, q)
            self.ocr_crops += len(crops)
        idents = [self.ids[tid] for tid in tids]   # a split replaced some identities

        # 4) team labels; a team that flips once the colors are set means a different player
        if self.teams is not None:
            was_set = getattr(self.teams, "is_set", False)
            self.teams.step()
            is_set = getattr(self.teams, "is_set", False)
            if not was_set and is_set:
                self.events.append(dict(frame=frame_idx, track_id=-1, event="teams_set", number=None,
                                        detail=f"separation={self.teams.separation:.2f}"))
            locked_teams = getattr(self.teams, "locked", {})
            for k, ident in enumerate(idents):
                team = self.teams.team_of(ident.track_id)
                sure = locked_teams.get(ident.track_id)   # only confident team calls count for a split
                if cfg.split and was_set and sure is not None and ident.sure_team not in (None, sure):
                    ident = idents[k] = self._split(ident, f"team {ident.sure_team} -> {sure}")
                if sure is not None:
                    ident.sure_team = sure
                ident.team = team

        # 5) one (team, number) per live track: the first to lock it keeps it, the other goes to VERIFY
        claims: dict[tuple[str, int], list[TrackIdentity]] = defaultdict(list)
        for ident in idents:
            if ident.state == IdState.LOCKED and ident.team is not None:
                claims[(ident.team, ident.number)].append(ident)
        for group in claims.values():
            if len(group) > 1:
                group.sort(key=lambda i: (i.locked_at, -i.vote_w.get(i.number, 0.0)))
                for loser in group[1:]:
                    self._suspect(loser, "duplicate")

        return idents

    # ------------------------------------------------------------------ reporting
    def summary(self) -> dict:
        every = [*self.ended, *self.ids.values()]
        players: dict[str, list[int]] = defaultdict(list)
        for ident in every:
            if ident.number is not None:
                players[f"{ident.team or ''}#{ident.number}"].append(ident.out_id)
        states = defaultdict(int)
        for ident in self.ids.values():
            states[ident.state.value] += 1
        out = {
            "tracks": len(self.ids),
            "splits": len(self.ended),
            "states": dict(states),
            "ocr_crops": self.ocr_crops,
            "players": {k: sorted(v) for k, v in sorted(players.items())},
            "per_track": {
                i.out_id: {"state": "ended" if i in self.ended else i.state.value, "number": i.number,
                           "team": i.team, "cls": i.cls, "conf": round(i.conf, 3), "ocr_reads": i.ocr_reads,
                           "rechecks": i.rechecks, **({"tracker_id": i.track_id} if i.out_id != i.track_id else {})}
                for i in sorted(every, key=lambda i: i.out_id)
            },
        }
        if self.teams is not None and hasattr(self.teams, "summary"):
            out["teams"] = self.teams.summary()
        return out
