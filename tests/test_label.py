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
    with pytest.raises(LabelError, match="missing a team"):
        update_frame(p, fid, [box(team=None)], "done")
    assert p["frames"][0]["status"] == "todo"  # rejected update leaves the frame untouched
    fr = update_frame(p, fid, [box(number=None)], "todo")
    assert fr["boxes"][0]["number"] is None  # a todo frame keeps "not labeled yet"
    fr = update_frame(p, fid, [box(number=None)], "done")
    assert fr["boxes"][0]["number"] == "unknown"  # blank number defaults to unknown on done
    fr = update_frame(p, fid, [box(number="unknown"), box(team="none", number=3)], "done")
    assert fr["status"] == "done" and [b["id"] for b in fr["boxes"]] == [1, 2]


def test_labeler_is_recorded(project):
    from label.project import progress
    p = load_project(project)
    fid = p["frames"][0]["id"]
    update_frame(p, fid, [box()], "todo", "ana")
    fr = update_frame(p, fid, [box()], "done", "ben")
    assert fr["labeled_by"] == "ben" and fr["done_by"] == "ben"
    fr = update_frame(p, fid, [box()], "done", "you")  # a later review edit keeps who finished it
    assert fr["labeled_by"] == "you" and fr["done_by"] == "ben"
    assert progress(p)["by_labeler"] == {"ben": 1}


def test_removed_frames_leave_progress_ai_and_export(project, tmp_path):
    from label.ai import AgentAPI
    from label.project import progress
    p = load_project(project)
    a, b = p["frames"][0]["id"], p["frames"][1]["id"]
    update_frame(p, a, [box()], "done")
    update_frame(p, b, [box(team=None)], "removed")  # incomplete boxes are fine on a removed frame
    pr = progress(p)
    assert (pr["done"], pr["total"], pr["removed"]) == (1, 9, 1)

    class App:  # minimal stand-in for LabelApp
        lock = threading.Lock(); dir = project; project = p; rev = 0
    api = AgentAPI(App())
    assert b not in [f["frame_id"] for f in api.list_frames(limit=50)["frames"]]
    with pytest.raises(LabelError, match="removed"):
        api.submit(b, {"labels": []})
    save_project(project, p)
    export_dataset(project, tmp_path / "ds")
    names = {f.stem for f in (tmp_path / "ds" / "images").rglob("*.jpg")}
    assert a in names and b not in names
    update_frame(p, b, [box()], "todo")  # restore
    assert progress(p)["total"] == 10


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

    st, _, body = _req(f"{url}/api/frames/{fid}", "PUT", {"boxes": [box(team=None)], "status": "done"})
    assert st == 400 and b"missing a team" in body
    st, _, body = _req(f"{url}/api/frames/{fid}", "PUT", {"boxes": [box(number=None)], "status": "done"})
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


# ---------------------------------------------------------------- one-command flow (games/export from the page)
def test_suggest_game_name():
    from label.sample import suggest_game_name

    assert suggest_game_name("data/livebarn_s536_pano_20261115_034000.mp4") == "livebarn_2026_11_14"  # UTC -> Pacific
    assert suggest_game_name("cal utex (1).mp4") == "cal_utex_1"


@pytest.fixture
def empty_server(tmp_path):
    from label.server import make_server

    data = tmp_path / "data"
    data.mkdir()
    make_video(data / "gameA.mp4")
    (data / "notes.txt").write_text("not a video")
    httpd = make_server(tmp_path / "data" / "labeling", port=0, data_dir=data, root=tmp_path,
                        detector_factory=lambda width: fake_detect)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", tmp_path
    httpd.shutdown()
    httpd.server_close()


def _wait_job(url, job_id):
    import time

    for _ in range(200):
        job = json.loads(_req(f"{url}/api/jobs/{job_id}")[2])
        if job["state"] in ("done", "error"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_add_game_and_export_from_page(empty_server):
    url, root = empty_server
    pj = json.loads(_req(url + "/api/project")[2])
    assert pj["frames"] == [] and pj["progress"]["total"] == 0  # starts with no project.json

    vids = json.loads(_req(url + "/api/videos")[2])["videos"]
    assert [v["name"] for v in vids] == ["gameA.mp4"] and vids[0]["duration_s"] == 10.0
    v = vids[0]
    body = {"video": v["path"], "game": v["suggested_game"], "n": 8, "start": "0:00:02", "end": "9", "prelabel": True}
    st, _, raw = _req(url + "/api/games", "POST", body)
    assert st == 202
    job = _wait_job(url, json.loads(raw)["id"])
    assert job["state"] == "done" and job["result"]["added"] == 8 and job["done"] == job["total"] == 8

    pj = json.loads(_req(url + "/api/project")[2])
    assert len(pj["frames"]) == 8 and min(f["frame"] for f in pj["frames"]) == 20
    assert all(len(f["boxes"]) == 1 for f in pj["frames"])  # fake detector pre-labels
    vids = json.loads(_req(url + "/api/videos")[2])["videos"]
    assert vids[0]["game"] == "gameA" and vids[0]["frames_in_project"] == 8

    # bad requests explain themselves
    for bad, msg in [({**body, "video": str(root / "elsewhere.mp4")}, b"data folder"),
                     ({**body, "game": "bad name!"}, b"game name"),
                     ({**body, "start": "soon"}, b"H:MM:SS"),
                     ({**body, "start": "1:00:00"}, b"past the end")]:
        st, _, raw = _req(url + "/api/games", "POST", bad)
        if st == 202:
            raw = json.dumps(_wait_job(url, json.loads(raw)["id"])).encode()
        assert msg in raw, (bad, raw)

    for f in pj["frames"]:
        _req(f"{url}/api/frames/{f['id']}", "PUT", {"boxes": [box()], "status": "done"})
    st, _, raw = _req(url + "/api/export", "POST", {"out": "datasets/hockey", "val_frac": 0.25})
    r = json.loads(raw)
    assert st == 200 and r["splits"]["train"]["frames"] == 6 and r["splits"]["val"]["frames"] == 2 and r["warning"] is None
    assert (root / "datasets" / "hockey" / "hockey.yaml").exists() and r["out_rel"] == "datasets/hockey"
    for out in ("../outside", ".", "data"):
        assert _req(url + "/api/export", "POST", {"out": out})[0] == 400


def test_hv_label_without_args_serves(monkeypatch):
    from typer.testing import CliRunner

    import label.cli as cli

    called = {}
    monkeypatch.setattr(cli, "serve", lambda **kw: called.update(kw))
    res = CliRunner().invoke(cli.app, [])
    assert res.exit_code == 0 and called["project"] == cli.DEFAULT_PROJECT and called["data"] == cli.DEFAULT_DATA


# ---------------------------------------------------------------- AI agent (MCP) labeling
def test_agent_api_label_by_box_number(server):
    url, proj = server
    st, _, raw = _req(url + "/api/ai/instructions")
    assert st == 200 and "NOT set yet" in json.loads(raw)["text"]
    assert _req(url + "/api/ai/settings", "POST", {"home": "navy", "away": ""})[0] == 400
    _req(url + "/api/ai/settings", "POST", {"home": "navy with gold", "away": "white with blue"})
    assert "navy with gold" in json.loads(_req(url + "/api/ai/instructions")[2])["text"]

    lst = json.loads(_req(url + "/api/ai/frames?limit=3")[2])
    assert lst["remaining"] == 10 and len(lst["frames"]) == 3
    fid = lst["frames"][0]["frame_id"]
    fr = json.loads(_req(f"{url}/api/ai/frames/{fid}")[2])
    assert fr["boxes"][0]["box_id"] == 1 and fr["boxes"][0]["box_2d"] == [125, 31, 562, 125]  # (10,20,40,90) in 320x160
    st, h, img = _req(f"{url}/api/ai/frames/{fid}/annotated.jpg")
    assert st == 200 and img[:2] == b"\xff\xd8"
    st, _, img = _req(f"{url}/api/ai/frames/{fid}/crops.jpg?ids=1")
    assert st == 200 and img[:2] == b"\xff\xd8"
    assert _req(f"{url}/api/ai/frames/{fid}/crops.jpg?ids=9")[0] == 400

    labels = [{"box_id": 1, "cls": "player", "team": "home", "number": 17},
              {"box_2d": [100, 600, 600, 700], "cls": "referee", "team": "home", "number": 99},
              {"box_id": 7, "cls": "player", "team": "home"},
              {"cls": "player", "team": "away"}]
    assert _req(f"{url}/api/ai/frames/{fid}/labels", "POST", {"labels": labels, "frame_version": "stale"})[0] == 400
    st, _, raw = _req(f"{url}/api/ai/frames/{fid}/labels", "POST",
                      {"labels": labels, "frame_version": fr["frame_version"], "model": "test"})
    r = json.loads(raw)
    assert st == 200 and r["labeled"] == 1 and r["added"] == 1 and len(r["errors"]) == 2 and r["frames_remaining"] == 9
    saved = load_project(proj)["frames"][0]
    assert saved["status"] == "todo" and saved["autolabel"]["model"] == "test"  # a person still reviews
    b1, b2 = saved["boxes"]
    assert b1["source"] == "ai" and b1["number"] == 17 and b1["ai"]["number"] == 17
    assert b2["team"] == "none" and b2["xyxy"] == [192.0, 16.0, 224.0, 96.0]  # referee forced to team none
    assert json.loads(_req(url + "/api/rev")[2])["rev"] >= 1  # open pages notice

    # remove a bench box; a person's edit is never overwritten; done frames are off limits
    fr = json.loads(_req(f"{url}/api/ai/frames/{fid}")[2])
    r = json.loads(_req(f"{url}/api/ai/frames/{fid}/labels", "POST",
                        {"labels": [{"box_id": 2, "on_ice": False}], "frame_version": fr["frame_version"]})[2])
    assert r["removed"] == 1 and r["boxes_now"] == 1
    _req(f"{url}/api/frames/{fid}", "PUT", {"boxes": [box(number=5)], "status": "todo"})
    fr = json.loads(_req(f"{url}/api/ai/frames/{fid}")[2])
    r = json.loads(_req(f"{url}/api/ai/frames/{fid}/labels", "POST",
                        {"labels": [{"box_id": 1, "on_ice": False}], "frame_version": fr["frame_version"]})[2])
    assert r["skipped_human"] == [1] and load_project(proj)["frames"][0]["boxes"][0]["number"] == 5
    _req(f"{url}/api/frames/{fid}", "PUT", {"boxes": [box()], "status": "done"})
    assert _req(f"{url}/api/ai/frames/{fid}/labels", "POST", {"labels": []})[0] == 400


def test_ai_agreement_after_review(server):
    url, proj = server
    fid = json.loads(_req(url + "/api/ai/frames")[2])["frames"][0]["frame_id"]
    fr = json.loads(_req(f"{url}/api/ai/frames/{fid}")[2])
    _req(f"{url}/api/ai/frames/{fid}/labels", "POST",
         {"labels": [{"box_id": 1, "cls": "player", "team": "home", "number": 17}], "frame_version": fr["frame_version"]})
    b = load_project(proj)["frames"][0]["boxes"][0]
    _req(f"{url}/api/frames/{fid}", "PUT", {"boxes": [{**b, "number": 71, "source": "human"}], "status": "done"})
    from label.project import ai_agreement

    a = ai_agreement(load_project(proj))
    assert a == {"boxes": 1, "cls": 1.0, "team": 1.0, "number": 0.0}


def test_mcp_server_end_to_end(server):
    """A real MCP client launches hv-label-mcp over stdio, like Antigravity does, and labels a frame."""
    import asyncio
    import os
    import sys

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    url, proj = server
    params = StdioServerParameters(command=sys.executable, args=["-m", "label.mcp_server"],
                                   env={**os.environ, "HV_LABEL_URL": url})

    async def run():
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                names = {t.name for t in (await s.list_tools()).tools}
                assert {"get_labeling_instructions", "list_frames_to_label", "view_frame",
                        "view_player_crops", "submit_frame_labels", "set_team_jerseys", "labeling_progress"} <= names
                await s.call_tool("set_team_jerseys", {"home": "navy", "away": "white"})
                lst = json.loads((await s.call_tool("list_frames_to_label", {"limit": 2})).content[0].text)
                fid = lst["frames"][0]["frame_id"]
                v = await s.call_tool("view_frame", {"frame_id": fid})
                assert v.content[0].type == "image" and v.content[0].mimeType == "image/jpeg"
                info = json.loads(v.content[1].text)
                c = await s.call_tool("view_player_crops", {"frame_id": fid, "box_ids": [1]})
                assert c.content[0].type == "image"
                res = await s.call_tool("submit_frame_labels", {
                    "frame_id": fid, "frame_version": info["frame_version"],
                    "labels": [{"box_id": 1, "cls": "goalie", "team": "away", "number": "unknown"}]})
                assert "1 labeled" in res.content[0].text and not res.isError
                bad = await s.call_tool("view_frame", {"frame_id": "nope"})
                assert bad.isError and "no frame" in bad.content[0].text
        return fid

    fid = asyncio.run(run())
    b = next(f for f in load_project(proj)["frames"] if f["id"] == fid)["boxes"][0]
    assert b["cls"] == "goalie" and b["team"] == "away" and b["source"] == "ai"


def test_mcp_reports_when_labeler_is_down(monkeypatch):
    import label.mcp_server as m

    monkeypatch.setattr(m, "BASE", "http://127.0.0.1:9")
    with pytest.raises(m.LabelerError, match="isn't running"):
        m.get_labeling_instructions()


# ---------------------------------------------------------------- OCR crops
def square_detect(frame):
    """Finds the white square of make_video's clip."""
    ys, xs = np.where(frame[:, :, 0] > 200)
    ys, xs = ys[ys > 30], xs[ys > 30]
    if not len(xs):
        return np.zeros((0, 6), np.float32)
    return np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, 0.95, 0]], np.float32)


def _ocr_project(tmp_path):
    add_video(tmp_path / "proj", make_video(tmp_path / "g.mp4"), "g", n=4, detect=fake_detect, log=lambda s: None)
    p = load_project(tmp_path / "proj")
    for fr in p["frames"]:
        x = (fr["frame"] * 3) % (W - 20)
        update_frame(p, fr["id"], [box(xyxy=[x, 60, x + 20, 100], number=17)], "done")
    save_project(tmp_path / "proj", p)
    return tmp_path / "proj", p


def test_ocr_crops_track_labeled_players(tmp_path):
    from label.ocr import export_ocr, generate_crops, load_ocr, set_label

    proj, p = _ocr_project(tmp_path)
    r = generate_crops(proj, window_s=1.0, step=2, min_box_h=10, detector_factory=lambda w: square_detect)
    crops = load_ocr(proj)["crops"]
    assert r["frames"] == 4 and r["new_crops"] == len(crops) > 4
    assert {c["suggested"] for c in crops} == {"17"} and {c["team"] for c in crops} == {"home"}
    lab = [c for c in crops if c["source"] == "label"]
    assert len(lab) == 4 and all(c["label"] == "17" and c["dt"] == 0 for c in lab)  # labeled box = already reviewed
    trk = [c for c in crops if c["source"] == "track"]
    assert trk and all(c["label"] is None and c["dt"] != 0 for c in trk)
    assert all((proj / "ocr" / "crops" / f"{c['id']}.jpg").exists() for c in crops)

    # re-running skips processed frames and keeps reviews
    data = load_ocr(proj)
    set_label(proj, data, trk[0]["id"], "u")
    assert generate_crops(proj, detector_factory=lambda w: square_detect)["new_crops"] == 0
    assert {c["id"]: c["label"] for c in load_ocr(proj)["crops"]}[trk[0]["id"]] == "unknown"
    with pytest.raises(LabelError):
        set_label(proj, data, trk[0]["id"], "123")

    s = export_ocr(proj, tmp_path / "ocr_ds", val_frac=0.25)
    rows = list(csv.DictReader((tmp_path / "ocr_ds" / "labels.csv").open()))
    assert s["crops"] == len(rows) == 5 and {r["split"] for r in rows} == {"train", "val"}
    assert all((tmp_path / "ocr_ds" / r["path"]).exists() for r in rows)
    assert export_ocr(proj, tmp_path / "ocr_ds2", include_unknown=False)["crops"] == 4


def test_ocr_review_api(tmp_path):
    from label.server import make_server

    proj, p = _ocr_project(tmp_path)
    httpd = make_server(proj, port=0, data_dir=tmp_path, root=tmp_path,
                        ocr_detector_factory=lambda w: square_detect,
                        ocr_reader_factory=lambda ckpt: FakeReader())
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(method, path, body=None):
        req = urllib.request.Request(base + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            return r.read() if path == "/ocr" or path.endswith(".jpg") else json.loads(r.read())
    try:
        assert b"Jersey numbers" in call("GET", "/ocr")
        d = call("GET", "/api/ocr")
        assert d["crops"] == [] and d["frames_waiting"] == 4
        call("POST", "/api/ocr/generate", {"model": "x.pt", "window_s": 1, "step": 2, "ocr_model": "parseq-pretrained"})
        for _ in range(100):
            d = call("GET", "/api/ocr")
            if d["job"]["state"] != "running":
                break
            import time; time.sleep(0.1)
        assert d["job"]["state"] == "done", d["job"]
        assert all(c["ocr"] == {"model": "parseq-pretrained", "number": "71", "conf": 0.8} for c in d["crops"])
        todo = [c for c in d["crops"] if c["label"] is None]
        r = call("PUT", f"/api/ocr/{todo[0]['id']}", {"label": "17"})
        assert r["crop"]["label"] == "17" and r["summary"]["reviewed"] == 5
        assert call("GET", f"/ocr/img/{todo[0]['id']}.jpg")[:2] == b"\xff\xd8"
        e = call("POST", "/api/ocr/export", {"out": "datasets/ocr"})
        assert e["crops"] == 5 and (tmp_path / "datasets" / "ocr" / "labels.csv").exists()
    finally:
        httpd.shutdown()


def test_prelabel_keeps_finetuned_classes(tmp_path):
    from label.sample import default_prelabel_model

    class FineTuned:  # a fine-tuned detector: our class names, one goalie and one referee
        names = {0: "player", 1: "goalie", 2: "referee"}

        def __call__(self, frame):
            return np.array([[10, 20, 40, 90, 0.9, 1], [100, 30, 130, 80, 0.8, 2]], np.float32)

    add_video(tmp_path / "proj", make_video(tmp_path / "g.mp4"), "g", n=2, detect=FineTuned(), log=lambda s: None)
    boxes = load_project(tmp_path / "proj")["frames"][0]["boxes"]
    assert [b["cls"] for b in boxes] == ["goalie", "referee"] and all(b["source"] == "yolo" for b in boxes)
    # a COCO-style detector without our names -> every box starts as a player
    add_video(tmp_path / "p2", make_video(tmp_path / "h.mp4"), "h", n=2, detect=fake_detect, log=lambda s: None)
    assert {b["cls"] for f in load_project(tmp_path / "p2")["frames"] for b in f["boxes"]} == {"player"}

    assert default_prelabel_model(tmp_path) == "yolo26n.pt"
    (tmp_path / "out").mkdir()
    for v in (1, 2, 10):
        (tmp_path / "out" / f"best_v{v}.pt").write_bytes(b"")
    assert default_prelabel_model(tmp_path).endswith("best_v10.pt")


def _browser_labels(video: Path, frames: list[tuple[int, float, str]], **extra) -> dict:
    """A labels file like the in-browser labeler writes: (true frame index, reported time, status)."""
    import base64

    from label.local_import import FORMAT, _thumb

    cap = cv2.VideoCapture(str(video))
    out = []
    for idx, t, status in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        assert ok
        thumb = base64.b64encode(_thumb(img).astype(np.uint8).tobytes()).decode()
        out.append({"id": f"g_t{int(t * 1000)}", "video": "g", "frame": 0, "t": t, "media_time": t, "status": status,
                    "boxes": [box(team="home", number=None, source="yolo", score=0.9)], "thumb": thumb,
                    "done_by": "ana" if status == "done" else None})
    cap.release()
    return {"format": FORMAT, "labeler": "ana", "frames": out,
            "videos": {"g": {"file_name": video.name, "file_size": video.stat().st_size, "width": W, "height": H}}, **extra}


def test_import_browser_labels(tmp_path):
    from label.local_import import import_labels

    video = make_video(tmp_path / "g.mp4", n=60)
    # The browser's time can be a frame off; the thumbnail picks the right one (frame 30, not 31).
    data = _browser_labels(video, [(10, 10 / FPS, "done"), (30, 31 / FPS, "done"), (40, 40 / FPS, "todo")])
    f = tmp_path / "labels.json"
    f.write_text(json.dumps(data))
    s = import_labels(f, tmp_path / "proj", {None: video}, log=lambda m: None)
    assert s["games"]["g"]["added"] == 2  # the todo frame is left out
    p = load_project(tmp_path / "proj")
    assert [fr["frame"] for fr in p["frames"]] == [10, 30]
    fr = p["frames"][0]
    assert fr["status"] == "done" and fr["done_by"] == "ana" and fr["boxes"][0]["number"] == "unknown"
    assert (tmp_path / "proj" / "frames" / f"{fr['id']}.jpg").exists()
    # Importing again skips frames already there.
    s = import_labels(f, tmp_path / "proj", {None: video}, log=lambda m: None)
    assert s["games"]["g"]["added"] == 0 and s["games"]["g"]["skipped_existing"] == 2


def test_import_rejects_a_different_video(tmp_path):
    from label.local_import import import_labels

    video = make_video(tmp_path / "g.mp4", n=30)
    data = _browser_labels(video, [(5, 5 / FPS, "done")])
    data["videos"]["g"]["file_size"] += 1
    f = tmp_path / "labels.json"
    f.write_text(json.dumps(data))
    with pytest.raises(LabelError, match="not the same file"):
        import_labels(f, tmp_path / "proj", {None: video}, log=lambda m: None)


def test_build_web(tmp_path):
    from label.local_import import build_web

    model = tmp_path / "m.onnx"
    model.write_bytes(b"onnx")
    d = build_web(tmp_path / "site", model)
    html = (d / "index.html").read_text()
    assert html.index('src="local.js"') < html.index('"use strict";')
    man = json.loads((d / "model.json").read_text())
    assert (d / "local.js").exists() and b"".join((d / p).read_bytes() for p in man["parts"]) == b"onnx"

def test_prelabel_keeps_detector_class(tmp_path):
    def goalie_detect(frame):
        return np.array([[10, 20, 40, 90, 0.9, 1], [50, 20, 80, 90, 0.9, 2]], dtype=np.float32)

    add_video(tmp_path / "proj", make_video(tmp_path / "g.mp4"), "g", n=3, detect=goalie_detect, log=lambda s: None)
    fr = load_project(tmp_path / "proj")["frames"][0]
    assert [b["cls"] for b in fr["boxes"]] == ["goalie", "referee"]


def test_list_and_resolve_models(tmp_path):
    from label.models import list_models, resolve_model

    (tmp_path / "models").mkdir()
    for name in ("models/ft.pt", "models/parseq_ft.pt", "yolo26n.pt"):
        (tmp_path / name).write_bytes(b"")
    found = list_models(tmp_path)
    assert set(found) == {"models/ft.pt", "yolo26n.pt"}  # OCR checkpoints are not detectors
    assert resolve_model("models/ft.pt", tmp_path) == str(tmp_path / "models" / "ft.pt")
    assert resolve_model("yolo26s.pt", tmp_path) == "yolo26s.pt"  # Ultralytics downloads bare names
    with pytest.raises(LabelError):
        resolve_model("models/missing.pt", tmp_path)


class FakeReader:
    def read(self, crops):
        from identify.ocr import OCRRead

        return [OCRRead(71, 0.8) for _ in crops]


def test_read_numbers_stores_reads_and_exports_them(tmp_path):
    from label.models import PARSEQ_PRETRAINED, list_ocr_models, resolve_ocr_model
    from label.ocr import export_ocr, generate_crops, load_ocr, read_numbers

    proj, _ = _ocr_project(tmp_path)
    generate_crops(proj, window_s=1.0, step=2, min_box_h=10, detector_factory=lambda w: square_detect)
    n = len(load_ocr(proj)["crops"])
    assert read_numbers(proj, FakeReader(), "models/parseq_ft.pt") == {"read": n, "with_number": n}
    assert read_numbers(proj, FakeReader(), "models/parseq_ft.pt")["read"] == 0  # already read by this model
    assert read_numbers(proj, FakeReader(), PARSEQ_PRETRAINED)["read"] == n      # another model reads again
    assert {c["ocr"]["number"] for c in load_ocr(proj)["crops"]} == {"71"}
    export_ocr(proj, tmp_path / "ds")
    rows = list(csv.DictReader((tmp_path / "ds" / "labels.csv").open()))
    assert {(r["ocr_number"], r["ocr_conf"]) for r in rows} == {("71", "0.8")}

    (tmp_path / "models").mkdir()
    for name in ("models/parseq_ft.pt", "models/yolo.pt"):
        (tmp_path / name).write_bytes(b"")
    assert list_ocr_models(tmp_path) == ["models/parseq_ft.pt", PARSEQ_PRETRAINED]
    assert resolve_ocr_model(PARSEQ_PRETRAINED, tmp_path) is None
    with pytest.raises(LabelError):
        resolve_ocr_model("models/nope.pt", tmp_path)
