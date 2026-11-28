"""Labeling tool: project validation, frame sampling, YOLO export, server API, hv-seq."""
from __future__ import annotations

import csv
import json
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

from label.cli import parse_time
from label.export import assign_splits, export_dataset, yolo_line
from label.project import LabelError, clean_box, load_project, save_project, update_frame
from label.sample import add_video

W, H, FPS = 320, 160, 10


def make_video(path: Path, n: int = 100, static_from: int | None = None) -> Path:
    """Synthetic clip: a square moving right; frames >= static_from repeat the last image."""
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    last = None
    for i in range(n):
        if static_from is not None and i >= static_from and last is not None:
            vw.write(last)
            continue
        img = np.full((H, W, 3), 40, np.uint8)
        x = (i * 3) % (W - 20)
        cv2.rectangle(img, (x, 60), (x + 20, 100), (255, 255, 255), -1)
        cv2.putText(img, str(i), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 1)
        vw.write(img)
        last = img
    vw.release()
    return path


def fake_detect(frame):
    return np.array([[10, 20, 40, 90, 0.9, 0], [100, 30, 120, 70, 0.1, 0]], dtype=np.float32)


def box(**kw):
    b = {"cls": "player", "xyxy": [10, 20, 40, 90], "team": "home", "number": 17}
    b.update(kw)
    return b


@pytest.fixture
def project(tmp_path):
    vid = make_video(tmp_path / "g.mp4")
    add_video(tmp_path / "proj", vid, "gameA", n=10, detect=fake_detect, log=lambda s: None)
    return tmp_path / "proj"


# ---------------------------------------------------------------- project model
def test_clean_box_validates_and_clips():
    b = clean_box(box(xyxy=[-5, 10, 400, 50]), ["player"], W, H)
    assert b["xyxy"] == [0, 10, W, 50]
    assert clean_box(box(number="unknown"), ["player"], W, H)["number"] == "unknown"
    assert clean_box(box(number=None, team=None), ["player"], W, H)["number"] is None
    for bad in (box(cls="fan"), box(team="red"), box(number=123), box(number="x"), box(xyxy=[5, 5, 5, 40])):
        with pytest.raises(LabelError):
            clean_box(bad, ["player"], W, H)


def test_done_requires_team_and_number(project):
    p = load_project(project)
    fid = p["frames"][0]["id"]
    with pytest.raises(LabelError, match="missing number"):
        update_frame(p, fid, [box(number=None)], "done")
    assert p["frames"][0]["status"] == "todo"  # rejected update leaves the frame untouched
    fr = update_frame(p, fid, [box(number="unknown"), box(team="none", number=3)], "done")
    assert fr["status"] == "done" and [b["id"] for b in fr["boxes"]] == [1, 2]


def test_save_is_atomic_roundtrip(tmp_path):
    p = {"version": 1, "classes": ["player"], "videos": {}, "frames": []}
    save_project(tmp_path, p)
    assert load_project(tmp_path) == p
    assert not list(tmp_path.glob(".project.*"))


# ---------------------------------------------------------------- sampling
def test_add_video_spreads_frames_and_prelabels(project):
    p = load_project(project)
    idx = [f["frame"] for f in p["frames"]]
    assert idx[0] == 0 and idx[-1] == 99 and len(idx) == 10
    gaps = np.diff(idx)
    assert gaps.max() - gaps.min() <= 1  # evenly spread
    f0 = p["frames"][0]
    assert (project / "frames" / f"{f0['id']}.jpg").exists()
    assert len(f0["boxes"]) == 1 and f0["boxes"][0]["source"] == "yolo"  # 0.1-score box dropped
    assert f0["boxes"][0]["number"] is None and f0["t"] == 0.0


def test_add_video_time_window_dedupe_and_rerun(tmp_path):
    vid = make_video(tmp_path / "g.mp4", n=100, static_from=50)
    s = add_video(tmp_path / "p", vid, "g", n=20, start_s=2.0, log=lambda s: None)
    p = load_project(tmp_path / "p")
    assert min(f["frame"] for f in p["frames"]) == 20
    assert s["skipped_duplicate"] > 0  # the frozen second half collapses
    again = add_video(tmp_path / "p", vid, "g", n=20, start_s=2.0, log=lambda s: None)
    assert again["added"] == 0  # re-adding never duplicates frames
    with pytest.raises(LabelError):
        add_video(tmp_path / "p", make_video(tmp_path / "other.mp4"), "g", n=5, log=lambda s: None)


# ---------------------------------------------------------------- export
def test_yolo_line_normalizes():
    assert yolo_line(0, [1660, 926, 1731, 1027], 3840, 1920) == "0 0.441536 0.508594 0.018490 0.052604"


def test_assign_splits_by_game_and_time():
    frames = [{"id": f"{g}{i}", "video": g, "frame": i} for g in "ab" for i in range(10)]
    s = assign_splits(frames, test_games=["b"], val_frac=0.2)
    assert all(s[f"b{i}"] == "test" for i in range(10))
    assert [s[f"a{i}"] for i in range(10)] == ["train"] * 8 + ["val"] * 2  # last 20% of game a
    s = assign_splits(frames, val_games=["b"])
    assert all(s[f"a{i}"] == "train" for i in range(10))
    with pytest.raises(LabelError):
        assign_splits(frames, test_games=["a"], val_games=["a"])


def test_export_writes_yolo_dataset(tmp_path):
    for g in ("gameA", "gameB"):
        add_video(tmp_path / "proj", make_video(tmp_path / f"{g}.mp4"), g, n=10, detect=fake_detect, log=lambda s: None)
    p = load_project(tmp_path / "proj")
    for i, fr in enumerate(p["frames"]):
        boxes = [] if i == 0 else [box(), box(cls="referee", team="none", number="unknown", xyxy=[100, 10, 130, 80])]
        update_frame(p, fr["id"], boxes, "done")
    update_frame(p, p["frames"][-1]["id"], [box(number=None)], "todo")  # unfinished: not exported
    save_project(tmp_path / "proj", p)

    out = tmp_path / "ds"
    s = export_dataset(tmp_path / "proj", out, test_games=["gameB"])
    assert s["splits"]["test"]["frames"] == 9 and s["splits"]["train"]["frames"] + s["splits"]["val"]["frames"] == 10
    empty = out / "labels" / "train" / f"{p['frames'][0]['id']}.txt"
    assert empty.exists() and empty.read_text() == ""  # negative example kept
    lbl = (out / "labels" / "train" / f"{p['frames'][1]['id']}.txt").read_text().split("\n")
    assert lbl[0].startswith("0 ") and lbl[1].startswith("2 ")
    yaml = (out / "hockey.yaml").read_text()
    assert "train: images/train" in yaml and "2: referee" in yaml and "test: images/test" in yaml
    rows = list(csv.DictReader((out / "identities.csv").open()))
    assert {r["number"] for r in rows} == {"17", "unknown"} and {r["team"] for r in rows} == {"home", "none"}

    with pytest.raises(LabelError, match="unknown games"):
        export_dataset(tmp_path / "proj", out, test_games=["nope"])


def test_ultralytics_accepts_export(tmp_path):
    """The exported yaml/labels pass Ultralytics' own dataset check (no training)."""
    pytest.importorskip("ultralytics")
    from ultralytics.data.utils import check_det_dataset

    add_video(tmp_path / "proj", make_video(tmp_path / "g.mp4"), "g", n=10, detect=fake_detect, log=lambda s: None)
    p = load_project(tmp_path / "proj")
    for fr in p["frames"]:
        update_frame(p, fr["id"], [box()], "done")
    save_project(tmp_path / "proj", p)
    export_dataset(tmp_path / "proj", tmp_path / "ds", val_frac=0.2)
    d = check_det_dataset(str(tmp_path / "ds" / "hockey.yaml"))
    assert d["nc"] == 3 and d["names"][0] == "player"


# ---------------------------------------------------------------- server
@pytest.fixture
def server(project):
    from label.server import make_server

    httpd = make_server(project, port=0)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", project
    httpd.shutdown()
    httpd.server_close()


def _req(url, method="GET", body=None, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(r) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def test_server_api_roundtrip(server):
    url, proj = server
    st, _, body = _req(url + "/")
    assert st == 200 and b"Hockey labeler" in body
    st, _, body = _req(url + "/api/project")
    pj = json.loads(body)
    assert st == 200 and pj["classes"] == ["player", "goalie", "referee"]
    assert "path" not in pj["videos"]["gameA"]  # local paths aren't exposed
    fid = pj["frames"][0]["id"]
    st, h, body = _req(f"{url}/img/{fid}.jpg")
    assert st == 200 and h["Content-Type"] == "image/jpeg" and body[:2] == b"\xff\xd8"

    st, _, body = _req(f"{url}/api/frames/{fid}", "PUT", {"boxes": [box(number=None)], "status": "done"})
    assert st == 400 and b"missing number" in body
    st, _, body = _req(f"{url}/api/frames/{fid}", "PUT", {"boxes": [box(number="unknown")], "status": "done"})
    assert st == 200 and json.loads(body)["progress"]["done"] == 1
    assert load_project(proj)["frames"][0]["boxes"][0]["number"] == "unknown"  # persisted to disk

    assert _req(f"{url}/img/..%2Fproject.jpg")[0] == 404
    assert _req(f"{url}/api/frames/nope", "PUT", {"boxes": []})[0] == 400


def test_server_video_ranges(server):
    url, proj = server
    size = Path(load_project(proj)["videos"]["gameA"]["path"]).stat().st_size
    st, h, body = _req(url + "/video/gameA", headers={"Range": "bytes=0-99"})
    assert st == 206 and len(body) == 100 and h["Content-Range"] == f"bytes 0-99/{size}"
    st, h, body = _req(url + "/video/gameA", headers={"Range": "bytes=-10"})
    assert st == 206 and len(body) == 10
    st, h, _ = _req(url + "/video/gameA", headers={"Range": f"bytes={size}-"})
    assert st == 416
    st, h, body = _req(url + "/video/gameA")
    assert st == 200 and len(body) == size and h["Accept-Ranges"] == "bytes"
    assert _req(url + "/video/nope")[0] == 404


# ---------------------------------------------------------------- misc
def test_parse_time():
    assert parse_time("90") == 90 and parse_time("1:30") == 90 and parse_time("1:30:00") == 5400
    with pytest.raises(ValueError):
        parse_time("1:2:3:4")


def test_hv_seq_writes_sequence(tmp_path):
    from data.cli import make_sequence
    from mot_format import read_seqinfo

    seq = make_sequence(make_video(tmp_path / "g.mp4"), tmp_path / "train", start_s=2, duration_s=3, name="s1")
    assert len(list((seq / "img1").glob("*.jpg"))) == 30
    info = read_seqinfo(seq)
    assert info["seqLength"] == "30" and info["imWidth"] == str(W)
    assert (seq / "gt").is_dir() and "trackletID" in (seq / "gameinfo.ini").read_text()


def test_export_merges_projects(tmp_path):
    for g in ("gameA", "gameB"):
        add_video(tmp_path / g, make_video(tmp_path / f"{g}.mp4"), g, n=5, log=lambda s: None)
        p = load_project(tmp_path / g)
        for fr in p["frames"]:
            update_frame(p, fr["id"], [box()], "done")
        save_project(tmp_path / g, p)
    s = export_dataset([tmp_path / "gameA", tmp_path / "gameB"], tmp_path / "ds", test_games=["gameB"])
    assert s["splits"]["test"]["frames"] == 5 and s["splits"]["train"]["frames"] + s["splits"]["val"]["frames"] == 5
    with pytest.raises(LabelError, match="in both"):
        export_dataset([tmp_path / "gameA", tmp_path / "gameA"], tmp_path / "ds")
