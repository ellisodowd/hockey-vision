"""Identity state machine tests on synthetic frames.

Each player box is painted a gray level of ``10 * number``; the fake OCR reads the number back
from the crop's center pixel, so "what OCR sees" follows the pixels, not the track id.
"""
import numpy as np

from identify.identity import SPLIT_ID_BASE, IdentityConfig, IdentityManager, IdState
from identify.ocr import CallableOCR, decode_digits, parse_number
from identify.roster import Roster
from identify.team import COLOR, WHITE, TeamAssigner, TeamConfig
from track.base import TrackEvent
from track.bytetrack import ByteTracker

H, W, BOX_W, BOX_H = 400, 1000, 40, 100


class CountingOCR(CallableOCR):
    def __init__(self):
        self.calls = 0
        super().__init__(self._read)

    def _read(self, crop):
        self.calls += 1
        n = int(round(crop[crop.shape[0] // 2, crop.shape[1] // 2].mean() / 10))
        return (n, 0.9) if n > 0 else (None, 0.0)


def scene(players):
    """players: list of (track_id, x, number) -> frame, tracks (M,7)."""
    frame = np.zeros((H, W, 3), np.uint8)
    rows = []
    for tid, x, num in players:
        frame[150:150 + BOX_H, x:x + BOX_W] = 10 * num
        rows.append([x, 150, x + BOX_W, 150 + BOX_H, tid, 0.9, 0])
    return frame, np.array(rows, np.float32)


# State-machine tests use quality 1 for every view; the quality tests below turn it back on.
NEUTRAL_QUALITY = dict(good_box_h=0, sharp_ref=0)
# Most tests are a few frames long, shorter than the temporal-support spans; the span tests turn them on.
NO_SPAN = dict(lock_span=0, change_span=0)


def mgr(ocr, **cfg):
    return IdentityManager(ocr, config=IdentityConfig(ocr_every=1, **{**NEUTRAL_QUALITY, **NO_SPAN, **cfg}))


def run(m, seq, events=None):
    out = None
    for f, players in enumerate(seq, start=1):
        frame, tracks = scene(players)
        out = m.step(f, frame, tracks, (events or {}).get(f))
    return out


def test_parse_number():
    assert parse_number("17") == 17
    assert parse_number(" #9 ") == 9
    assert parse_number("00") == 0
    assert parse_number("07") is None
    assert parse_number("123") is None
    assert parse_number("") is None


def test_locks_then_stops_ocr():
    ocr = CountingOCR()
    m = mgr(ocr)
    ids = run(m, [[(1, 100 + 3 * t, 17)] for t in range(20)])
    assert ids[0].state == IdState.LOCKED and ids[0].number == 17
    assert ocr.calls == 3  # lock_reads, then never again
    import json
    assert json.loads(json.dumps(m.summary()))["players"] == {"#17": [1]}  # JSON-safe keys


def test_ocr_retries_until_number_visible():
    ocr = CountingOCR()
    m = mgr(ocr)
    # number hidden (value 0 -> no read) for 10 frames, then visible
    seq = [[(1, 100, 0)]] * 10 + [[(1, 100, 17)]] * 10
    ids = run(m, seq)
    assert ids[0].state == IdState.LOCKED and ids[0].number == 17
    assert ocr.calls == 13


def test_ocr_every_throttles():
    ocr = CountingOCR()
    m = IdentityManager(ocr, config=IdentityConfig(**NO_SPAN, ocr_every=5, lock_reads=100))
    run(m, [[(1, 100, 17)]] * 20)
    assert ocr.calls == 4  # frames 1, 6, 11, 16


SWAP = ([[(1, 100, 17), (2, 600, 22)]] * 5             # both lock
        + [[(1, 330, 17), (2, 350, 22)]] * 5           # boxes overlap: no OCR, contested
        + [[(1, 600, 22), (2, 100, 17)]] * 5)          # tracker swapped the ids


def test_crossing_with_id_swap_splits_tracks():
    ocr = CountingOCR()
    m = mgr(ocr)
    ids = run(m, SWAP)
    by_tid = {i.track_id: i for i in ids}
    assert by_tid[1].number == 22 and by_tid[2].number == 17
    assert all(i.state == IdState.LOCKED for i in ids)
    # each track's frames before the swap keep their number; after it, a new output id
    assert by_tid[1].out_id == SPLIT_ID_BASE + 1 and by_tid[2].out_id == SPLIT_ID_BASE + 2
    kinds = [(e["track_id"], e["event"], e["number"]) for e in m.events]
    assert (1, "split", 17) in kinds and (SPLIT_ID_BASE + 1, "locked", 22) in kinds
    assert not any(k == "reassigned" for _, k, _ in kinds)
    s = m.summary()
    assert s["splits"] == 2 and s["players"] == {"#17": [1, SPLIT_ID_BASE + 2], "#22": [2, SPLIT_ID_BASE + 1]}
    assert s["per_track"][1]["state"] == "ended" and s["per_track"][SPLIT_ID_BASE + 1]["tracker_id"] == 1


def test_crossing_with_id_swap_relabels_without_split():
    ocr = CountingOCR()
    m = mgr(ocr, split=False)
    ids = run(m, SWAP)
    by_tid = {i.track_id: i for i in ids}
    assert by_tid[1].number == 22 and by_tid[2].number == 17 and by_tid[1].out_id == 1
    kinds = [(e["track_id"], e["event"]) for e in m.events]
    assert (1, "verify") in kinds and (1, "reassigned") in kinds


def test_crossing_without_swap_reconfirms_cheaply():
    ocr = CountingOCR()
    m = mgr(ocr)
    seq = [[(1, 100, 17), (2, 600, 22)]] * 5 + [[(1, 330, 17), (2, 350, 22)]] * 5 + [[(1, 100, 17), (2, 600, 22)]] * 5
    ids = run(m, seq)
    assert all(i.state == IdState.LOCKED for i in ids)
    assert ocr.calls == 3 * 2 + 2 * 2  # lock: 3 reads each; re-verify: 2 each
    assert [e["event"] for e in m.events if e["track_id"] == 1] == ["new", "locked", "verify", "confirmed"]


def test_tracker_events_trigger_verify():
    ocr = CountingOCR()
    m = mgr(ocr)
    seq = [[(1, 100, 17)]] * 8
    ids = run(m, seq, events={5: {1: TrackEvent(reactivated=True)}})
    assert ids[0].state == IdState.LOCKED
    assert [e["detail"] for e in m.events if e["event"] == "verify"] == ["reentered"]


def test_small_boxes_and_roster():
    ocr = CountingOCR()
    m = IdentityManager(ocr, roster=Roster({"home": {22}}), config=IdentityConfig(**NO_SPAN, ocr_every=1))
    ids = run(m, [[(1, 100, 17)]] * 10)  # 17 is not on the roster
    assert ids[0].state == IdState.UNKNOWN and ocr.calls == 10

    ocr2 = CountingOCR()
    m2 = IdentityManager(ocr2, config=IdentityConfig(**NO_SPAN, ocr_every=1, min_box_h=200))
    run(m2, [[(1, 100, 17)]] * 5)
    assert ocr2.calls == 0


class OneTeam:
    def observe(self, *a): pass
    def forget(self, *a): pass
    def step(self): pass
    def team_of(self, tid): return "A"


def test_number_held_by_a_live_teammate_cant_be_locked():
    ocr = CountingOCR()
    m = IdentityManager(ocr, teams=OneTeam(), config=IdentityConfig(**NO_SPAN, ocr_every=1, **NEUTRAL_QUALITY))
    # track 1 locks #17; track 2 appears later, also reading 17, while track 1 is on screen
    seq = [[(1, 100, 17)]] * 3 + [[(1, 100, 17), (2, 600, 17)]] * 6
    ids = run(m, seq)
    by_tid = {i.track_id: i for i in ids}
    assert by_tid[1].state == IdState.LOCKED and by_tid[1].number == 17
    assert by_tid[2].state == IdState.UNKNOWN
    assert not any(e["track_id"] == 2 and e["event"] == "locked" for e in m.events)
    # once track 1 is gone, track 2 may take the number
    ids = run(m, [[(2, 600, 17)]] * 3)
    assert ids[0].state == IdState.LOCKED and ids[0].number == 17


def test_duplicate_number_without_unique_rule_goes_to_verify():
    ocr = CountingOCR()
    m = IdentityManager(ocr, teams=OneTeam(),
                        config=IdentityConfig(**NO_SPAN, ocr_every=1, unique_numbers=False, **NEUTRAL_QUALITY))
    seq = [[(1, 100, 17)]] * 3 + [[(1, 100, 17), (2, 600, 17)]] * 3
    ids = run(m, seq)
    by_tid = {i.track_id: i for i in ids}
    assert by_tid[1].state == IdState.LOCKED
    assert by_tid[2].state == IdState.VERIFY and by_tid[2].reason == "duplicate"


class LateTeams:
    """No team until frame ``at``, then every track is on team A (like colors getting set)."""
    def __init__(self, at):
        self.at, self.n = at, 0
    def observe(self, *a): pass
    def forget(self, *a): pass
    def step(self): self.n += 1
    def team_of(self, tid): return "A" if self.n >= self.at else None


def test_first_to_lock_keeps_a_duplicate_number():
    ocr = CountingOCR()
    m = IdentityManager(ocr, teams=LateTeams(at=8), config=IdentityConfig(**NO_SPAN, ocr_every=1, **NEUTRAL_QUALITY))
    # both lock #17 before teams are known (track 2 two frames later); then teams arrive
    seq = [[(1, 100, 17)]] * 2 + [[(1, 100, 17), (2, 600, 17)]] * 8
    ids = run(m, seq)
    by_tid = {i.track_id: i for i in ids}
    assert by_tid[1].state == IdState.LOCKED
    assert by_tid[2].state == IdState.VERIFY and by_tid[2].reason == "duplicate"


class FlipTeam:
    """Colors set; the assigner is sure of each track's team, and track 1's flips at frame ``at``."""
    is_set = True
    def __init__(self, at):
        self.at, self.n, self.locked = at, 0, {}
    def observe(self, *a): pass
    def forget(self, *a): pass
    def step(self):
        self.n += 1
        self.locked = {1: "W" if self.n < self.at else "C", 2: "C"}
    def team_of(self, tid): return self.locked.get(tid)


def test_team_flip_splits_track():
    ocr = CountingOCR()
    m = IdentityManager(ocr, teams=FlipTeam(at=8), config=IdentityConfig(**NO_SPAN, ocr_every=1, **NEUTRAL_QUALITY))
    ids = run(m, [[(1, 100, 17), (2, 600, 22)]] * 12)
    by_tid = {i.track_id: i for i in ids}
    assert by_tid[1].out_id == SPLIT_ID_BASE + 1 and by_tid[1].team == "C" and by_tid[2].out_id == 2
    ev = [e for e in m.events if e["event"] == "split"]
    assert len(ev) == 1 and ev[0]["track_id"] == 1 and ev[0]["number"] == 17 and "team W -> C" in ev[0]["detail"]


def test_team_flip_split_can_be_turned_off():
    m = IdentityManager(CountingOCR(), teams=FlipTeam(at=8),
                        config=IdentityConfig(**NO_SPAN, ocr_every=1, split=False, **NEUTRAL_QUALITY))
    ids = run(m, [[(1, 100, 17), (2, 600, 22)]] * 12)
    assert all(i.out_id == i.track_id for i in ids) and not any(e["event"] == "split" for e in m.events)


WHITE_LAB = np.array([220, 128, 130])   # white jersey (OpenCV Lab)
NAVY_LAB = np.array([45, 135, 105])     # navy jersey


def feed(ta, frames, white=(1, 2, 3), navy=(4, 5, 6), noise=3.0, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(frames):
        for tid in white:
            if ta.wants_color(tid):
                ta.observe(tid, WHITE_LAB + rng.normal(0, noise, 3))
        for tid in navy:
            if ta.wants_color(tid):
                ta.observe(tid, NAVY_LAB + rng.normal(0, noise, 3))
        ta.step()
        for tid in (*white, *navy):
            ta.team_of(tid)


def small_cfg(**kw):
    base = dict(min_samples=2, min_tracks=4, refit_every=1, set_stable_fits=3, track_lock_samples=4)
    base.update(kw)
    return TeamConfig(**base)


def test_white_team_is_W_and_other_is_C():
    ta = TeamAssigner(small_cfg())
    feed(ta, 3)
    teams = {tid: ta.team_of(tid) for tid in range(1, 7)}
    assert teams[1] == teams[2] == teams[3] == WHITE
    assert teams[4] == teams[5] == teams[6] == COLOR


def test_colors_get_set_then_never_refit():
    ta = TeamAssigner(small_cfg())
    feed(ta, 2)
    assert not ta.is_set
    feed(ta, 3)
    assert ta.is_set and ta.separation >= ta.cfg.set_separation
    fits, cents = ta.fits, ta.centroids.copy()
    feed(ta, 20, white=(7, 8), navy=(9,))   # new tracks keep arriving
    assert ta.fits == fits and np.array_equal(ta.centroids, cents)
    assert ta.team_of(7) == WHITE and ta.team_of(9) == COLOR


def test_overlapping_colors_never_set():
    ta = TeamAssigner(small_cfg())
    # both "teams" the same gray: no confident split
    rng = np.random.default_rng(1)
    for _ in range(10):
        for tid in range(1, 7):
            ta.observe(tid, np.array([128, 128, 128]) + rng.normal(0, 15, 3))
        ta.step()
    assert not ta.is_set


def test_one_team_in_view_is_not_split():
    ta = TeamAssigner(small_cfg())
    rng = np.random.default_rng(2)
    for _ in range(10):  # a navy huddle: two shades of navy, no white team yet
        for tid, base in [(1, NAVY_LAB), (2, NAVY_LAB), (3, NAVY_LAB + [20, 0, 0]), (4, NAVY_LAB + [20, 0, 0])]:
            ta.observe(tid, base + rng.normal(0, 2, 3))
        ta.step()
    assert not ta.is_set
    assert {ta.team_of(t) for t in (1, 2, 3, 4)} == {COLOR}
    feed(ta, 10, white=(5, 6, 7), navy=(1, 2))   # the white team arrives
    assert ta.is_set and ta.team_of(5) == WHITE and ta.team_of(1) == COLOR


def test_tracks_lock_team_and_stop_sampling():
    ta = TeamAssigner(small_cfg())
    feed(ta, 10)
    assert ta.is_set
    assert set(ta.locked) == {1, 2, 3, 4, 5, 6}
    assert not ta.wants_color(1)
    ta.observe(1, NAVY_LAB)                # ignored once locked
    assert ta.team_of(1) == WHITE
    ta.forget(1)                           # e.g. crossed another player: unlock, re-sample
    assert ta.wants_color(1) and ta.team_of(1) is None
    for _ in range(4):
        ta.observe(1, NAVY_LAB)
    assert ta.team_of(1) == COLOR and ta.locked[1] == COLOR


def test_identity_skips_color_for_locked_tracks():
    class Spy(TeamAssigner):
        observed = 0
        def observe(self, tid, color):
            Spy.observed += 1
            super().observe(tid, color)
    ta = Spy(small_cfg())
    m = IdentityManager(CountingOCR(), teams=ta, config=IdentityConfig(**NO_SPAN, ocr_every=1))
    frame = np.zeros((400, 1000, 3), np.uint8)
    frame[:, :500] = 255                   # left half white, right half navy-ish (BGR)
    frame[:, 500:] = (80, 30, 20)
    boxes = np.array([[x, 50, x + 60, 300, tid, 0.9, 0] for tid, x in
                      [(1, 20), (2, 150), (3, 300), (4, 520), (5, 700), (6, 880)]], np.float32)
    for f in range(1, 20):
        ids = m.step(f, frame, boxes)
    assert ta.is_set and len(ta.locked) == 6
    before = Spy.observed
    m.step(20, frame, boxes)
    assert Spy.observed == before          # no color sampling once every team is locked
    assert [i.team for i in ids] == [WHITE] * 3 + [COLOR] * 3
    assert any(e["event"] == "teams_set" for e in m.events)


def test_bytetrack_reports_reactivation():
    trk = ByteTracker()
    flags = []
    for t in range(20):
        dets = [] if 8 <= t < 12 else [[100 + 4 * t, 200, 140 + 4 * t, 300, 0.9, 0]]
        trk.update(np.array(dets, np.float32).reshape(-1, 6))
        flags.append(trk.last_events.get(1, TrackEvent()).reactivated)
    assert flags.index(True) == 12 and sum(flags) == 1


# ---------------------------------------------------------------- view quality + rechecks

def tall_scene(players):
    """players: list of (track_id, x, number, box_h): like scene() but with a per-box height."""
    frame = np.zeros((H, W, 3), np.uint8)
    rows = []
    for tid, x, num, bh in players:
        frame[50:50 + bh, x:x + BOX_W] = 10 * num
        rows.append([x, 50, x + BOX_W, 50 + bh, tid, 0.9, 0])
    return frame, np.array(rows, np.float32)


def run_tall(m, seq):
    out = None
    for f, players in enumerate(seq, start=1):
        frame, tracks = tall_scene(players)
        out = m.step(f, frame, tracks)
    return out


def test_small_views_need_more_reads_to_lock():
    # 60 px box -> size quality 0.4 -> 0.36 weight per read: lock_weight 1.5 needs 5 reads, not 3
    ocr = CountingOCR()
    m = mgr(ocr, recheck_every=0, good_box_h=150)
    ids = run_tall(m, [[(1, 100, 17, 60)]] * 10)
    assert ids[0].state == IdState.LOCKED and ids[0].number == 17
    assert ocr.calls == 5

    ocr2 = CountingOCR()
    run_tall(mgr(ocr2, recheck_every=0, good_box_h=150), [[(1, 100, 17, 150)]] * 10)
    assert ocr2.calls == 3  # full-quality views lock at lock_reads


def test_recheck_fixes_early_misread_from_poor_views():
    ocr = CountingOCR()
    # size quality only (sharpness off): with sharpness on, the flat synthetic small crops also
    # score as blurry and #11 never locks at all; here we want it to lock and the recheck to fix it
    m = mgr(ocr, recheck_every=2, good_box_h=150)
    early = [[(1, 100, 11, 60)]] * 6      # small, side-on views: misread as 11, locks after 5
    later = [[(1, 100, 17, 150)]] * 12    # number turns to the camera, big and sharp
    ids = run_tall(m, early + later)
    assert ids[0].state == IdState.LOCKED and ids[0].number == 17
    reassigned = [e for e in m.events if e["event"] == "reassigned"]
    assert len(reassigned) == 1 and reassigned[0]["detail"] == "was #11 (recheck)"
    assert m.summary()["per_track"][1]["rechecks"] > 0


def test_recheck_waits_for_good_views_and_keeps_correct_lock():
    ocr = CountingOCR()
    m = mgr(ocr, recheck_every=2, good_box_h=150)
    lock = [[(1, 100, 17, 150)]] * 3      # locks #17 on 3 good reads
    small = [[(1, 100, 17, 60)]] * 10     # quality 0.4 < recheck_quality: no rechecks
    good = [[(1, 100, 17, 150)]] * 3      # rechecks resume on good views and agree
    run_tall(m, lock)
    assert ocr.calls == 3
    run_tall(m, small)
    assert ocr.calls == 3
    ids = run_tall(m, good)
    assert ocr.calls == 5  # recheck every 2 frames on the good views
    assert ids[0].state == IdState.LOCKED and ids[0].number == 17
    assert [e["event"] for e in m.events] == ["new", "locked"]


# ---------------------------------------------------------------- temporal support

class ScriptedOCR(CallableOCR):
    """Reads the number painted in the crop, except on frames in ``misreads`` (frame -> number),
    where it confidently reads that number instead: a misread that's right about its one view."""
    def __init__(self, m_ref, misreads):
        self.m_ref, self.misreads = m_ref, misreads
        super().__init__(self._read)

    def _read(self, crop):
        f = self.m_ref[0]._frame
        if f in self.misreads:
            return self.misreads[f], 0.99
        n = int(round(crop[crop.shape[0] // 2, crop.shape[1] // 2].mean() / 10))
        return (n, 0.9) if n > 0 else (None, 0.0)


def span_mgr(misreads, **cfg):
    ref = []
    m = IdentityManager(ScriptedOCR(ref, misreads), config=IdentityConfig(
        ocr_every=1, **{**NEUTRAL_QUALITY, "lock_span": 4, "change_span": 12, **cfg}))
    ref.append(m)
    return m


# #17 locks, then crosses another player (VERIFY), then a confident burst of "7" (a hidden digit)
CROSS_17 = ([[(1, 100, 17), (2, 600, 22)]] * 6 + [[(1, 330, 17), (2, 350, 22)]] * 3
            + [[(1, 100, 17), (2, 600, 22)]] * 20)


def test_short_burst_of_confident_misreads_cannot_split():
    m = span_mgr({f: 7 for f in range(10, 15)})       # 5 reads of "7" in a row, conf 0.99
    ids = run(m, CROSS_17)
    by_tid = {i.track_id: i for i in ids}
    assert by_tid[1].number == 17 and by_tid[1].state == IdState.LOCKED and by_tid[1].out_id == 1
    assert not any(e["event"] in ("split", "reassigned") for e in m.events)


def test_same_burst_splits_without_temporal_support():
    m = span_mgr({f: 7 for f in range(10, 15)}, lock_span=0, change_span=0)
    run(m, CROSS_17)
    assert any(e["event"] == "split" for e in m.events)   # what the span rule prevents


def test_sustained_new_number_still_splits_after_change_span():
    # a real id swap: after the crossing, track 1 is now #22 for good
    seq = ([[(1, 100, 17), (2, 600, 22)]] * 6 + [[(1, 330, 17), (2, 350, 22)]] * 3
           + [[(1, 600, 22), (2, 100, 17)]] * 20)
    m = span_mgr({})
    ids = run(m, seq)
    by_tid = {i.track_id: i for i in ids}
    assert by_tid[1].number == 22 and by_tid[2].number == 17
    split = next(e for e in m.events if e["event"] == "split" and e["track_id"] == 1)
    assert split["frame"] >= 10 + 12                    # waited for change_span, not 3 reads


def test_misread_burst_cannot_lock_a_new_track():
    # an unlocked track sees a confident burst of "7" before the real "17" shows up
    m = span_mgr({f: 7 for f in range(1, 4)})
    ids = run(m, [[(1, 100, 17)]] * 12)
    assert ids[0].number == 17 and ids[0].state == IdState.LOCKED
    assert [e["event"] for e in m.events] == ["new", "locked"]


def test_sharpness_lowers_quality_of_blurry_crops():
    import cv2
    from identify.crops import sharpness
    rng = np.random.default_rng(0)
    crisp = (rng.random((64, 48, 3)) * 255).astype(np.uint8)
    blurry = cv2.GaussianBlur(crisp, (15, 15), 5)
    assert sharpness(blurry) < 0.1 * sharpness(crisp)
    m = mgr(CountingOCR(), good_box_h=150, sharp_ref=0.3)
    assert m.view_quality(150, blurry) < m.view_quality(150, crisp) == 1.0
    assert m.view_quality(75, crisp) == 0.5


def test_blurry_small_views_alone_never_lock():
    # full quality on: small flat crops score low on both size and sharpness, so a misread
    # from them never gathers enough weight to lock, however many times it repeats
    ocr = CountingOCR()
    m = mgr(ocr, recheck_every=0, good_box_h=150, sharp_ref=0.3)
    ids = run_tall(m, [[(1, 100, 11, 60)]] * 12)
    assert ids[0].state == IdState.UNKNOWN and ocr.calls == 12


def test_sharpness_ignores_contrast():
    from identify.crops import sharpness
    rng = np.random.default_rng(1)
    base = rng.random((64, 48))
    dark = (40 + 30 * base).astype(np.uint8)
    bright = (40 + 200 * base).astype(np.uint8)
    assert abs(sharpness(dark) - sharpness(bright)) < 0.1 * sharpness(bright)


# ---------------------------------------------------------------- class check

def scene_cls(players):
    """players: list of (track_id, x, number, cls)."""
    frame, tracks = scene([(tid, x, num) for tid, x, num, _ in players])
    tracks[:, 6] = [c for *_, c in players]
    return frame, tracks


def run_cls(m, seq):
    out = None
    for f, players in enumerate(seq, start=1):
        frame, tracks = scene_cls(players)
        out = m.step(f, frame, tracks)
    return out


REF = 2


def test_class_check_never_reads_referees():
    ocr = CountingOCR()
    m = mgr(ocr, skip_classes=(REF,))
    ids = run_cls(m, [[(1, 100, 17, 0), (2, 600, 10, REF)]] * 10)
    by_tid = {i.track_id: i for i in ids}
    assert by_tid[1].state == IdState.LOCKED and by_tid[1].number == 17
    assert by_tid[2].state == IdState.SKIPPED and by_tid[2].number is None and by_tid[2].label == ""
    assert ocr.calls == 3  # only the player's 3 reads
    assert m.summary()["players"] == {"#17": [1]}
    assert m.summary()["per_track"][2]["cls"] == REF


def test_class_check_off_reads_everyone():
    ocr = CountingOCR()
    ids = run_cls(mgr(ocr), [[(1, 100, 17, 0), (2, 600, 10, REF)]] * 10)
    assert {i.track_id: i.number for i in ids} == {1: 17, 2: 10}


def test_class_check_uses_majority_class():
    # a player box misclassified as referee for 2 frames stays a player; a track that is mostly
    # referee is skipped even if a few frames say player, and loses any number it had
    ocr = CountingOCR()
    m = mgr(ocr, skip_classes=(REF,))
    seq = [[(1, 100, 17, 0)]] * 3 + [[(1, 100, 17, REF)]] * 2 + [[(1, 100, 17, 0)]] * 2
    ids = run_cls(m, seq)
    assert ids[0].state == IdState.LOCKED and ids[0].number == 17

    m2 = mgr(CountingOCR(), skip_classes=(REF,))
    seq2 = [[(1, 100, 17, 0)]] * 3 + [[(1, 100, 17, REF)]] * 8
    ids2 = run_cls(m2, seq2)
    assert ids2[0].state == IdState.SKIPPED and ids2[0].number is None
    assert [e["event"] for e in m2.events] == ["new", "locked", "skipped"]


def test_skip_class_ids_resolves_names_and_ignores_missing(capsys):
    from track.harness import skip_class_ids
    names = {0: "player", 1: "goalie", 2: "referee"}
    assert skip_class_ids("referee", names) == (2,)
    assert skip_class_ids("Referee, 1", names) == (1, 2)
    assert skip_class_ids(None, names) == ()
    assert skip_class_ids("referee", {0: "person", 32: "sports ball"}) == ()
    assert "no class 'referee'" in capsys.readouterr().out


def test_parseq_confidence_is_length_neutral():
    eos, digits = 0, list(range(1, 11))          # token 0 = end-of-text, tokens 1..10 = "0".."9"
    one = decode_digits([8, eos, eos], [0.9, 0.9, 0.5], eos, digits)          # "7"
    two = decode_digits([8, 8, eos, eos], [0.9, 0.9, 0.9, 0.5], eos, digits)  # "77"
    assert one[0] == "7" and two[0] == "77"
    assert abs(one[1] - 0.9) < 1e-9 and abs(two[1] - 0.9) < 1e-9  # same per-char certainty, same score
    assert decode_digits([8, 3, eos], [0.9, 0.4, 0.9], eos, digits)[1] < 0.9  # an unsure digit still lowers it
    assert decode_digits([8, 8, 8, eos], [0.9] * 4, eos, digits)[0] == "777"  # too long: caller rejects it
