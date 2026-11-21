import cv2
import numpy as np

from hockey_vision.eval.metrics import evaluate_sequence
from hockey_vision.io import FrameSource
from hockey_vision.mot_format import read_mot, write_mot
from hockey_vision.track.bytetrack import ByteTracker
from hockey_vision.track.matching import iou_matrix


def _det(x, y, w=40, h=100, s=0.9, c=0):
    return [x, y, x + w, y + h, s, c]


def _run(tracker, frames):
    """frames: list of det lists -> MOT rows (frame, id, x, y, w, h, score)."""
    rows = []
    for f, dets in enumerate(frames, start=1):
        out = tracker.update(np.array(dets, dtype=np.float32).reshape(-1, 6))
        for x1, y1, x2, y2, tid, s, c in out:
            rows.append([f, tid, x1, y1, x2 - x1, y2 - y1, s, c, -1, -1])
    return np.array(rows)


def test_iou_matrix():
    m = iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(m, [[1.0, 1 / 3, 0.0]])


def test_two_players_keep_ids():
    frames = [[_det(100 + 5 * t, 200), _det(600 - 5 * t, 220)] for t in range(40)]
    rows = _run(ByteTracker(), frames)
    ids_a = set(rows[rows[:, 2] < 350][:, 1])
    assert len(set(rows[:, 1])) == 2
    assert len(ids_a) == 1


def test_low_score_keeps_track_alive():
    # Player's score drops into the low band (occlusion) for 10 frames: same id throughout.
    frames = [[_det(100 + 4 * t, 200, s=0.9 if not 10 <= t < 20 else 0.3)] for t in range(30)]
    rows = _run(ByteTracker(), frames)
    assert set(rows[:, 1]) == {1}
    assert len(rows) == 30


def test_reacquire_after_missed_frames():
    frames = [[_det(100 + 4 * t, 200)] if not 10 <= t < 15 else [] for t in range(30)]
    rows = _run(ByteTracker(), frames)
    assert set(rows[:, 1]) == {1}


def test_lost_track_expires():
    frames = [[_det(100, 200)]] * 5 + [[]] * 50 + [[_det(100, 200)]] * 5
    rows = _run(ByteTracker(frame_rate=30, track_buffer=10), frames)
    assert len(set(rows[:, 1])) == 2


def test_metrics_perfect_and_swap():
    gt = []
    for f in range(1, 21):
        gt.append([f, 1, 100 + 5 * f, 200, 40, 100, 1, -1, -1, -1])
        gt.append([f, 2, 600 - 5 * f, 200, 40, 100, 1, -1, -1, -1])
    gt = np.array(gt, dtype=float)
    perfect = evaluate_sequence(gt, gt).summary()
    assert perfect["MOTA"] == 1.0 and perfect["IDF1"] == 1.0 and perfect["IDSW"] == 0

    swapped = gt.copy()
    late = swapped[:, 0] > 10
    swapped[late, 1] = 3 - swapped[late, 1]  # ids swap halfway
    s = evaluate_sequence(gt, swapped).summary()
    assert s["IDSW"] == 2
    assert s["IDF1"] == 0.5


def test_mot_roundtrip(tmp_path):
    p = tmp_path / "x.txt"
    write_mot(p, [(1, 3, 10.0, 20.0, 30.0, 40.0, 0.9, 0)])
    arr = read_mot(p)
    assert arr.shape == (1, 10)
    assert list(arr[0, :7]) == [1, 3, 10, 20, 30, 40, 0.9]


def test_frame_source_sampling(tmp_path):
    path = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(20):
        w.write(np.full((48, 64, 3), i * 10, np.uint8))
    w.release()

    src = FrameSource(path, n_frames=4)
    assert src.frame_ids == [0, 6, 13, 19]
    got = list(src)
    assert [i for i, _ in got] == [0, 6, 13, 19]
    assert abs(int(got[2][1].mean()) - 130) < 5  # read the right frame

    assert FrameSource(path, stride=5).frame_ids == [0, 5, 10, 15]
    assert FrameSource(path, start=3, end=9, stride=2).effective_fps == 5
