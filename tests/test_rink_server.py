"""hv-rink verify server: API round trips on a synthetic frame, over real HTTP."""
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from rink import geometry as g
from rink.calibrate import RinkCalibration, calibrate
from rink.server import VerifyApp, make_server

from test_rink import ALL_IDS, SIZE, clicks, synth_camera


@pytest.fixture
def server(tmp_path):
    frame = np.full((SIZE[1], SIZE[0], 3), 200, np.uint8)
    app = VerifyApp(frame, tmp_path / "cal.json", source={"video": "synthetic"})
    httpd = make_server(app, port=0)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield base, app, tmp_path
    httpd.shutdown()
    httpd.server_close()


def get(url):
    with urllib.request.urlopen(url) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_page_frame_and_state(server):
    base, _, _ = server
    status, ctype, body = get(base + "/")
    assert status == 200 and "text/html" in ctype and b"Rink Calibration" in body
    status, ctype, body = get(base + "/frame.jpg")
    assert status == 200 and ctype == "image/jpeg" and body[:2] == b"\xff\xd8"
    st = json.loads(get(base + "/api/state")[2])
    assert st["image_size"] == list(SIZE)
    assert len(st["landmarks"]) == 47 and st["landmarks"][0]["n"] == 1
    assert any(m["id"] == "boards" for m in st["markings"]) and st["grid"]
    assert st["points"] == {} and st["saved"] is False


def test_fit_needs_enough_points(server):
    base, _, _ = server
    m = synth_camera()
    status, res = post(base + "/api/fit", {"points": clicks(m, ALL_IDS[:3]), "distortion": "k1k2"})
    assert status == 200 and res["ok"] is False and res["need"] > 3 and res["have"] == 3


def test_fit_returns_errors_overlay_and_predictions(server):
    base, _, tmp = server
    m = synth_camera()
    pts = clicks(m, noise_px=0.5)
    status, res = post(base + "/api/fit", {"points": pts, "distortion": "k1k2"})
    assert status == 200 and res["ok"], res
    assert res["stats"]["rms_px"] < 1.0
    assert set(res["points"]) == set(pts)
    assert set(res["predicted"]) == set(ALL_IDS)
    p = res["predicted"]["center_dot"]
    assert np.hypot(p[0] - pts["center_dot"][0], p[1] - pts["center_dot"][1]) < 3
    assert {o["id"] for o in res["overlay"]} == {mk.id for mk in g.MARKINGS}
    assert res["grid"]
    # the draft autosaves
    draft = json.loads((tmp / "cal.points.json").read_text())
    assert set(draft["points"]) == set(pts)


def test_fit_with_leave_one_out(server):
    base, _, _ = server
    m = synth_camera()
    ids = [i for i in ALL_IDS if not i.startswith("hash")][:20]
    status, res = post(base + "/api/fit", {"points": clicks(m, ids, noise_px=0.5), "loo": True})
    assert res["ok"] and all(v["loo_m"] is not None for v in res["points"].values())
    assert res["stats"]["loo_rms_m"] < 0.5


def test_bad_requests(server):
    base, _, _ = server
    assert post(base + "/api/fit", {"points": {"nope": [1, 2]}})[0] == 400
    assert post(base + "/api/fit", {"points": {"center_dot": [1]}})[0] == 400
    assert post(base + "/api/fit", {"points": {}, "distortion": "banana"})[0] == 400
    assert post(base + "/api/nothing", {})[0] == 404


def test_save_writes_calibration_and_resumes(server):
    base, app, tmp = server
    m = synth_camera()
    pts = clicks(m, [i for i in ALL_IDS if not i.startswith("hash")], noise_px=0.5)
    status, res = post(base + "/api/save", {"points": pts, "distortion": "k1k2"})
    assert status == 200 and res["stats"]["loo_rms_m"] is not None
    cal = RinkCalibration.load(tmp / "cal.json")
    assert cal.meta["video"] == "synthetic" and len(cal.points) == len(pts)
    xy = np.array([[5.0, -3.0]])
    np.testing.assert_allclose(cal.image_to_rink(m.rink_to_image(xy)), xy, atol=0.1)
    # a new session on the same output picks the points back up
    again = VerifyApp(np.zeros((SIZE[1], SIZE[0], 3), np.uint8), tmp / "cal.json")
    assert set(again.points) == set(pts)


def test_fit_and_save_with_points_along_markings(server):
    base, _, tmp = server
    m = synth_camera()
    ids = [i for i in ALL_IDS if not i.startswith("hash")][:12]
    circle = next(x for x in g.MARKINGS if x.id == "center_circle").polylines[0][::12]
    curves = {"center_circle": m.rink_to_image(circle).round(1).tolist()}
    status, res = post(base + "/api/fit", {"points": clicks(m, ids), "curves": curves})
    assert res["ok"] and len(res["curves"]["center_circle"]) == len(circle)
    assert max(c["residual_px"] for c in res["curves"]["center_circle"]) < 2
    assert post(base + "/api/fit", {"points": {}, "curves": {"nope": [[1, 2]]}})[0] == 400
    status, res = post(base + "/api/save", {"points": clicks(m, ids), "curves": curves})
    cal = RinkCalibration.load(tmp / "cal.json")
    assert len(cal.curve_points) == len(circle) and cal.stats["n_curve_points"] == len(circle)
    draft = json.loads((tmp / "cal.points.json").read_text())
    assert len(draft["curves"]["center_circle"]) == len(circle)


def test_fit_and_save_with_warp(server):
    base, app, tmp = server
    m = synth_camera()
    ids = [i for i in ALL_IDS if not i.startswith("hash")][:14]
    body = {"points": clicks(m, ids), "warp": True, "warp_smooth": 100}
    status, res = post(base + "/api/fit", body)
    assert res["ok"] and res["stats"]["warp"] and res["stats"]["warp_smooth"] == 100
    assert post(base + "/api/fit", {**body, "warp_smooth": -1})[0] == 400
    post(base + "/api/save", body)
    assert RinkCalibration.load(tmp / "cal.json").model.warp is not None
    again = VerifyApp(np.zeros((SIZE[1], SIZE[0], 3), np.uint8), tmp / "cal.json")
    assert again.state()["warp"] is True and again.state()["warp_smooth"] == 100


def test_fit_returns_drag_handles_along_markings(server):
    base, _, _ = server
    m = synth_camera()
    status, res = post(base + "/api/fit", {"points": clicks(m, ALL_IDS[:20])})
    marks = {h["marking"] for h in res["handles"]}
    assert {"center_circle", "blue_line_L", "goal_line_R", "end_circle_R_near"} <= marks
    assert all(0 <= h["px"][0] <= SIZE[0] and 0 <= h["px"][1] <= SIZE[1] for h in res["handles"])
    assert sum(h["marking"] == "center_circle" for h in res["handles"]) >= 10


def test_weights_round_trip_through_the_server(server):
    base, app, tmp = server
    m = synth_camera()
    pts = clicks(m, [i for i in ALL_IDS if not i.startswith("hash")][:14])
    circle = g.MARKINGS[[x.id for x in g.MARKINGS].index("center_circle")].polylines[0][::20]
    curves = {"center_circle": [q + [2.5] for q in m.rink_to_image(circle).round(1).tolist()]}
    body = {"points": pts, "curves": curves, "weights": {"center_dot": 4}, "curve_weight": 0.5}
    status, res = post(base + "/api/fit", body)
    assert res["ok"]
    assert post(base + "/api/fit", {**body, "weights": {"center_dot": -1}})[0] == 400
    assert post(base + "/api/fit", {**body, "curve_weight": 0})[0] == 400
    post(base + "/api/save", body)
    again = VerifyApp(np.zeros((SIZE[1], SIZE[0], 3), np.uint8), tmp / "cal.json")
    st = again.state()
    assert st["weights"] == {"center_dot": 4.0} and st["curve_weight"] == 0.5
    assert all(q[2] == 2.5 for q in st["curves"]["center_circle"])


def test_list_and_load_saved_calibrations(server):
    base, app, tmp = server
    m = synth_camera()
    pts = clicks(m, [i for i in ALL_IDS if not i.startswith("hash")][:14])
    circle = g.MARKINGS[[x.id for x in g.MARKINGS].index("center_circle")].polylines[0][::20]
    curves = {"center_circle": m.rink_to_image(circle).round(1).tolist()}
    post(base + "/api/save", {"points": pts, "curves": curves, "weights": {"center_dot": 3}, "warp": True,
                              "warp_smooth": 100})
    # a second rink's calibration in the same folder, made from a different-size frame
    other = calibrate(clicks(m, ALL_IDS[:12]), SIZE, leave_one_out=False)
    other.model.image_size = (1920, 960)
    other.save(tmp / "other_rink.json")
    (tmp / "junk.json").write_text("{}")
    lst = json.loads(get(base + "/api/calibrations")[2])
    names = {c["name"]: c for c in lst}
    assert set(names) == {"cal.json", "other_rink.json"}  # drafts and non-calibrations are left out
    assert names["cal.json"]["current"] and names["cal.json"]["same_size"] and names["cal.json"]["warp"]
    assert not names["other_rink.json"]["same_size"]
    status, d = post(base + "/api/load", {"name": "cal.json"})
    assert status == 200 and set(d["points"]) == set(pts) and len(d["curves"]["center_circle"]) == len(circle)
    assert d["weights"] == {"center_dot": 3.0} and d["warp"] and d["warp_smooth"] == 100
    for bad in ("../cal.json", "cal.points.json", "nope.json", 5):
        assert post(base + "/api/load", {"name": bad})[0] == 400
