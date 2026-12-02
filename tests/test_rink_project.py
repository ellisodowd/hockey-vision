"""Stage B: hv-track run + calibration -> rink positions, CSV, and the side-by-side video."""
import csv

import cv2
import numpy as np

from rink.calibrate import RinkCalibration, calibrate
from rink.project import (HELD, HIDDEN, SEEN, LinkConfig, RinkTracks, build_players, project_run, read_ids, read_mot,
                          render_video, team_colors_from_summary)

from test_rink import ALL_IDS, SIZE, clicks, synth_camera


def make_run(tmp_path, model, n_frames=12):
    """Two skaters and a referee walking across the ice; boxes drawn so the foot point is exact."""
    starts = {1: ((-10.0, -3.0), 0), 2: ((5.0, 6.0), 0), 3: ((0.0, 0.0), 2)}
    rows, ids = [], [("frame", "track_id", "state", "team", "number", "conf")]
    truth = {}
    for f in range(1, n_frames + 1):
        for tid, ((x, y), cls) in starts.items():
            xy = np.array([[x + 0.3 * f, y]])
            fx, fy = model.rink_to_image(xy)[0]
            w, h = 40.0, 100.0
            rows.append(f"{f},{tid},{fx - w / 2:.3f},{fy - h:.3f},{w},{h},0.9,{cls},-1,-1")
            truth[(f, tid)] = xy[0]
            team = {1: "W", 2: "C", 3: ""}[tid]
            number = {1: "17", 2: "4", 3: ""}[tid] if f > 3 else ""
            ids.append((f, tid, "locked" if number else "unknown", team, number, 0.9))
    (tmp_path / "seq.txt").write_text("\n".join(rows) + "\n")
    with open(tmp_path / "seq.ids.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(ids)
    return truth


def exact_calibration(model):
    return RinkCalibration(model, [], "k1k2")


def test_positions_labels_and_csv(tmp_path):
    m = synth_camera()
    truth = make_run(tmp_path, m)
    tracks = project_run(exact_calibration(m), read_mot(tmp_path / "seq.txt"), read_ids(tmp_path / "seq.ids.csv"),
                         smooth_frames=5)
    for i in range(len(tracks.frame)):
        t = truth[(tracks.frame[i], tracks.track_id[i])]
        np.testing.assert_allclose(tracks.xy[i], t, atol=1e-3)
        np.testing.assert_allclose(tracks.xy_smooth[i], t, atol=0.35)  # linear motion: only the ends lag
    assert tracks.labels[1] == {"cls": "player", "team": "W", "number": "17"}
    assert tracks.labels[3]["cls"] == "referee" and tracks.labels[3]["number"] == ""
    assert tracks.on_ice.all()
    assert len(tracks.at(5)) == 3 and len(tracks.at(99)) == 0
    tracks.write_csv(tmp_path / "seq.rink.csv")
    rows = list(csv.DictReader(open(tmp_path / "seq.rink.csv")))
    assert len(rows) == len(tracks.frame) and rows[0]["team"] in ("W", "C", "")


def test_works_from_a_fitted_calibration_without_ids(tmp_path):
    m = synth_camera()
    truth = make_run(tmp_path, m)
    cal = calibrate(clicks(m, [i for i in ALL_IDS if not i.startswith("hash")], noise_px=0.5), SIZE,
                    leave_one_out=False)
    tracks = project_run(cal, read_mot(tmp_path / "seq.txt"), None, smooth_frames=1)
    err = [np.linalg.norm(tracks.xy[i] - truth[(tracks.frame[i], tracks.track_id[i])]) for i in range(len(tracks.frame))]
    assert max(err) < 0.2
    assert set(tracks.team) == {""}


def test_render_video(tmp_path):
    m = synth_camera()
    make_run(tmp_path, m, n_frames=6)
    vid = tmp_path / "src.mp4"
    w, h = 960, 480
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    for _ in range(6):
        vw.write(np.full((h, w, 3), 200, np.uint8))
    vw.release()
    # scale the run's pixel coords to the small test video
    mot = read_mot(tmp_path / "seq.txt")
    mot[:, 2:6] *= w / SIZE[0]
    small = synth_camera()
    small.image_size, small.cx, small.cy, small.s = (w, h), m.cx * w / SIZE[0], m.cy * w / SIZE[0], m.s * w / SIZE[0]
    cal = exact_calibration(small)
    tracks = project_run(cal, mot, read_ids(tmp_path / "seq.ids.csv"))
    players = build_players(tracks, 30.0, 1, 6)
    n = render_video(vid, players, cal, tmp_path / "out.mp4", 1, 6, width=640)
    assert n == 6
    cap = cv2.VideoCapture(str(tmp_path / "out.mp4"))
    ok, frame = cap.read()
    assert ok and frame.shape[1] == 640 and frame.shape[0] > 320


def test_team_colors_from_summary():
    cols = team_colors_from_summary({"identity": {"teams": {"centroids_lab": {"white": [200, 128, 128],
                                                                              "color": [175.7, 135.8, 166.7]}}}})
    assert set(cols) == {"W", "C"} and cols["C"][2] > cols["C"][0]  # a warm (gold) color in BGR
    assert team_colors_from_summary({}) == {}


def synthetic_tracks(rows):
    """RinkTracks from (frame, track_id, x, y, team, number[, cls]) rows, already in rink meters."""
    rows = [r if len(r) == 7 else (*r, "player") for r in rows]
    f = np.array([r[0] for r in rows]); t = np.array([r[1] for r in rows])
    xy = np.array([[r[2], r[3]] for r in rows], float)
    labels = {}
    for r in rows:
        labels.setdefault(r[1], {"cls": r[6], "team": r[4], "number": r[5]})
    return RinkTracks(f, t, np.array([labels[i]["cls"] for i in t]), xy * 0, xy, xy.copy(), np.ones(len(f), bool),
                      np.array([labels[i]["team"] for i in t]), np.array([labels[i]["number"] for i in t]), labels)


def rows_of(players, pid):
    m = players.player == pid
    return dict(zip(players.frame[m].tolist(), zip(players.state[m].tolist(), players.xy[m].tolist())))


def test_frame_step_is_filled_in_between_samples():
    # a skater moving 0.1 m per frame, sampled every 3rd frame
    tr = synthetic_tracks([(f, 1, 0.1 * f, 0.0, "W", "7") for f in range(1, 31, 3)])
    pl = build_players(tr, 30.0, 1, 28, LinkConfig(hold_s=0))
    r = rows_of(pl, 0)
    assert sorted(r) == list(range(1, 29))
    assert all(s == SEEN for s, _ in r.values())
    np.testing.assert_allclose(r[5][1], [0.5, 0.0], atol=1e-9)  # interpolated between frames 4 and 7


def test_hidden_player_is_joined_across_a_new_track_id_and_filled():
    # track 1 disappears behind someone at frame 30, comes back as track 2 at frame 60, 2 m further on
    rows = [(f, 1, -5 + 0.05 * f, 2.0, "C", "") for f in range(1, 31)]
    rows += [(f, 2, -5 + 0.05 * f, 2.0, "C", "11") for f in range(60, 90)]
    rows += [(f, 3, 10.0, -3.0, "W", "4") for f in range(1, 90)]  # someone else, far away
    pl = build_players(synthetic_tracks(rows), 30.0, 1, 89, LinkConfig(hold_s=0))
    assert len(pl.info) == 2
    joined = next(i for i, p in enumerate(pl.info) if p["tracks"] == [1, 2])
    assert pl.info[joined]["number"] == "11"  # the number read later applies to the whole player
    r = rows_of(pl, joined)
    assert r[45][0] == HIDDEN and r[20][0] == SEEN and r[70][0] == SEEN
    np.testing.assert_allclose(r[45][1], [-5 + 0.05 * 45, 2.0], atol=1e-6)


def test_tracks_are_not_joined_beyond_skating_speed_or_across_teams():
    rows = [(f, 1, 0.0, 0.0, "W", "") for f in range(1, 31)]
    rows += [(f, 2, 25.0, 0.0, "W", "") for f in range(35, 60)]   # 25 m in 1/6 s: someone else
    rows += [(f, 3, 0.5, 0.0, "C", "") for f in range(40, 60)]    # right there, but the other team
    pl = build_players(synthetic_tracks(rows), 30.0, 1, 59, LinkConfig(hold_s=0))
    assert sorted(p["tracks"] for p in pl.info) == [[1], [2], [3]]


def test_hold_keeps_a_vanished_player_unless_they_left_the_ice():
    rows = [(f, 1, 0.0, 0.0, "W", "9") for f in range(1, 61)]                      # vanishes at center ice
    rows += [(f, 2, 20.0, -12.6, "C", "5") for f in range(1, 61)]                  # vanishes at the boards
    rows += [(f, 3, 15.0, 5.0, "C", "") for f in range(1, 10)]                     # a 0.3 s blip
    pl = build_players(synthetic_tracks(rows), 30.0, 1, 200, LinkConfig(hold_s=2.0))
    held = {p: (pl.state[pl.player == p] == HELD).sum() for p in range(3)}
    assert held[0] == 60 and held[1] == 0 and held[2] == 0
    assert pl.frame[pl.player == 0].max() == 120


def test_held_ghost_ends_when_the_player_reappears_elsewhere_with_the_same_number():
    rows = [(f, 1, 0.0, 0.0, "W", "9") for f in range(1, 61)]
    rows += [(f, 2, 20.0, 5.0, "W", "9") for f in range(70, 120)]  # #9 seen far away: the ghost can't be him
    pl = build_players(synthetic_tracks(rows), 30.0, 1, 119, LinkConfig(hold_s=3.0))
    ghost = rows_of(pl, 0)
    assert max(ghost) < 70


def test_leg_overlap_flags_boxes_covered_at_the_skates():
    from rink.project import leg_overlap
    frame = np.array([1, 1, 1, 2])
    boxes = np.array([[100, 100, 140, 200],    # goalie
                      [120, 150, 170, 260],    # skater in front, covering the goalie's legs
                      [400, 100, 440, 200],    # alone
                      [100, 100, 140, 200]], float)
    ov = leg_overlap(frame, boxes)
    assert ov[0] > 0.3 and ov[2] == 0 and ov[3] == 0


def test_goalie_prior_trusts_clean_views_and_pulls_occluded_ones_to_the_crease():
    from rink.project import GoalieConfig, crease_point, goalie_prior
    cfg = GoalieConfig()
    c = crease_point(1, cfg)
    xy = np.array([c + [-3.0, 1.0]] * 2)  # 3.2 m out from the right crease
    out = goalie_prior(xy, np.array([False, True]), cfg)
    assert np.linalg.norm(out[0] - xy[0]) < 0.1          # clean view: barely moved
    assert np.linalg.norm(out[1] - c) < 0.5 * np.linalg.norm(xy[1] - c)  # occluded: pulled most of the way in
    far = np.array([c + [-15.0, 0.0]])
    np.testing.assert_allclose(goalie_prior(far, np.array([False]), cfg), far)  # clean and far: left alone


def test_goalie_tracks_far_from_any_net_are_skaters(tmp_path):
    m = synth_camera()
    cal = exact_calibration(m)
    rows = []
    for f in range(1, 21):
        for tid, (x, y) in {1: (24.5, 0.5), 2: (2.0, 8.0)}.items():  # 1: in front of the right net; 2: center ice
            fx, fy = m.rink_to_image(np.array([[x, y]]))[0]
            rows.append([f, tid, fx - 20, fy - 100, 40, 100, 0.9, 1])  # both labeled goalie by the detector
    tracks = project_run(cal, np.array(rows, float))
    assert tracks.labels[1]["cls"] == "goalie" and tracks.labels[2]["cls"] == "player"


def test_hidden_goalie_is_held_longer_and_settles_by_the_net():
    from rink.project import GoalieConfig, crease_point
    rows = [(f, 1, 24.0, 2.0, "W", "", "goalie") for f in range(1, 61)]
    rows += [(f, 2, 0.0, 0.0, "W", "9", "player") for f in range(1, 61)]
    pl = build_players(synthetic_tracks(rows), 30.0, 1, 600, LinkConfig(hold_s=2.0))
    g = next(i for i, p in enumerate(pl.info) if p["cls"] == "goalie")
    held_g = (pl.state[pl.player == g] == HELD).sum()
    held_p = (pl.state[pl.player != g] == HELD).sum()
    assert held_p == 60 and held_g == int(GoalieConfig().hold_s * 30)
    last = pl.xy[(pl.player == g)][-1]
    assert np.linalg.norm(last - crease_point(1, GoalieConfig())) < 0.2
