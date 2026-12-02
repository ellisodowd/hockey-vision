"""Stage B: hv-track run + calibration -> rink positions, CSV, and the side-by-side video."""
import csv

import cv2
import numpy as np

from rink.calibrate import RinkCalibration, calibrate
from rink.project import project_run, read_ids, read_mot, render_video, team_colors_from_summary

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
    tracks = project_run(exact_calibration(small), mot, read_ids(tmp_path / "seq.ids.csv"))
    n = render_video(vid, tracks, tmp_path / "out.mp4", width=640)
    assert n == 6
    cap = cv2.VideoCapture(str(tmp_path / "out.mp4"))
    ok, frame = cap.read()
    assert ok and frame.shape[1] == 640 and frame.shape[0] > 320


def test_team_colors_from_summary():
    cols = team_colors_from_summary({"identity": {"teams": {"centroids_lab": {"white": [200, 128, 128],
                                                                              "color": [175.7, 135.8, 166.7]}}}})
    assert set(cols) == {"W", "C"} and cols["C"][2] > cols["C"][0]  # a warm (gold) color in BGR
    assert team_colors_from_summary({}) == {}
