"""Rink template and camera-calibration tests on a synthetic fisheye camera.

The synthetic camera is a pinhole camera behind the near boards (20 m back, 8 m up) plus strong
barrel distortion, so the rink fills the width of a 3840x1920 frame like the LiveBarn panorama.
Landmarks are projected through it, optionally with click noise, and the fit has to recover it.
"""
import numpy as np
import pytest

from rink import geometry as g
from rink.calibrate import CameraModel, RinkCalibration, calibrate, fit_camera, foot_points, marking_polys
from rink.draw import RinkCanvas, overlay_template, render_rink

SIZE = (3840, 1920)
ALL_IDS = [l.id for l in g.LANDMARKS]


def synth_camera(C=(0, -20, 8), look=(0, 2, 0), f=0.5, k=(-0.3, 0.03, 0.0), dc=(25, -15)) -> CameraModel:
    C = np.array(C, float)
    z = np.array(look, float) - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)  # image right
    y = np.cross(z, x)  # image down
    R = np.stack([x, y, z])
    t = -R @ C
    M = np.diag([f, f, 1.0]) @ np.c_[R[:, 0], R[:, 1], t]  # rink plane -> undistorted normalized
    H = np.linalg.inv(M)
    w, h = SIZE
    m = CameraModel(SIZE, w / 2 + dc[0], h / 2 + dc[1], max(w, h) / 2, 1.0, k, H / H[2, 2], 1.0)
    lam = (np.linalg.inv(m.H) @ np.array([0, 0, 1.0]))[2]  # depth sign of center ice
    m.w_sign = 1.0 if lam > 0 else -1.0
    return m


def clicks(model, ids=ALL_IDS, noise_px=0.0, seed=0) -> dict:
    px = model.rink_to_image(g.landmark_xy(ids))
    px += np.random.default_rng(seed).normal(0, noise_px, px.shape)
    return {i: tuple(p) for i, p in zip(ids, px)}


def random_ice_points(n=500, seed=1, margin=0.5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = rng.uniform([-g.HALF_L, -g.HALF_W], [g.HALF_L, g.HALF_W], (n * 2, 2))
    return p[g.on_ice(p, margin=margin)][:n]


# --- geometry ----------------------------------------------------------------------------------
def test_landmarks_unique_and_on_ice():
    assert len(ALL_IDS) == len(set(ALL_IDS)) == 47
    xy = g.landmark_xy(ALL_IDS)
    assert g.on_ice(xy, margin=-1e-6).all()


def test_landmarks_mirror_symmetric():
    for l in g.LANDMARKS:
        if "_L_" in l.id:
            m = g.LANDMARKS_BY_ID[l.id.replace("_L_", "_R_")]
            assert m.x == pytest.approx(-l.x) and m.y == pytest.approx(l.y)
        if "near" in l.id:
            m = g.LANDMARKS_BY_ID[l.id.replace("near", "far")]
            assert m.x == pytest.approx(l.x) and m.y == pytest.approx(-l.y)


def test_known_dimensions():
    assert g.LENGTH == pytest.approx(60.96) and g.WIDTH == pytest.approx(25.908)
    assert g.LANDMARKS_BY_ID["blue_line_R_far"].x == pytest.approx(7.62)
    assert g.LANDMARKS_BY_ID["goal_line_L_near"].x == pytest.approx(-27.127, abs=1e-3)
    assert g.LANDMARKS_BY_ID["end_dot_R_far"].xy == pytest.approx((69 * g.FT, 22 * g.FT))
    # Goal lines meet the boards inside the rounded corner, so lower than the side boards.
    assert g.LANDMARKS_BY_ID["goal_line_R_far"].y < g.HALF_W


def test_line_landmarks_sit_on_the_boards():
    for l in g.LANDMARKS:
        if l.kind == "line_boards":
            assert g.on_ice([l.xy], margin=-1e-6)[0] and not g.on_ice([l.xy], margin=1e-3)[0]


def test_on_ice():
    pts = [(0, 0), (30.0, 0), (31, 0), (0, 12.9), (0, 13.1), (30.0, 12.5), (np.nan, 0)]
    assert g.on_ice(pts).tolist() == [True, True, False, True, False, False, False]
    assert g.on_ice([(30.0, 0)], margin=1.0).tolist() == [False]  # shrunk
    assert g.on_ice([(31, 0)], margin=-1.0).tolist() == [True]  # grown


# --- camera model ------------------------------------------------------------------------------
def test_roundtrip_rink_image_rink():
    m = synth_camera()
    xy = random_ice_points()
    px = m.rink_to_image(xy)
    assert np.isfinite(px).all()
    assert (px[:, 0] > 0).all() and (px[:, 0] < SIZE[0]).all()
    np.testing.assert_allclose(m.image_to_rink(px), xy, atol=1e-6)


def test_above_horizon_is_nan_not_a_bogus_position():
    m = synth_camera()
    out = m.image_to_rink([(SIZE[0] / 2, 50.0)])  # ceiling
    assert np.isnan(out).all()
    assert not g.on_ice(out).any()


def test_plain_homography_is_exact_without_distortion():
    m = synth_camera(k=(0.0, 0.0, 0.0))
    cal = calibrate(clicks(m), SIZE, distortion="none", leave_one_out=False)
    xy = random_ice_points()
    np.testing.assert_allclose(cal.image_to_rink(m.rink_to_image(xy)), xy, atol=1e-4)


def test_distortion_fit_recovers_camera_with_click_noise():
    m = synth_camera()
    cal = calibrate(clicks(m, noise_px=1.0), SIZE, distortion="k1k2")
    xy = random_ice_points()
    err = np.linalg.norm(cal.image_to_rink(m.rink_to_image(xy)) - xy, axis=1)
    assert np.median(err) < 0.10 and err.max() < 0.5, (np.median(err), err.max())
    s = cal.stats
    assert s["rms_px"] < 1.5 and s["n_outliers"] == 0
    assert s["loo_rms_m"] < 0.5


@pytest.mark.parametrize("cam", [
    dict(),
    dict(C=(0, -19, 7), look=(0, 3, 0), f=0.45, k=(-0.35, 0.05, 0.0)),
    dict(C=(0, -18, 7), look=(0, 2, -2), f=0.42, k=(-0.4, 0.06, 0.0), dc=(-40, 30)),
    dict(C=(4, -25, 10), look=(2, 0, 0), f=0.6, k=(-0.2, 0.0, 0.0)),  # off-center, milder lens
])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fit_converges_for_different_cameras(cam, seed):
    """Guards against the optimizer settling in a bad local minimum."""
    m = synth_camera(**cam)
    cal = calibrate(clicks(m, noise_px=1.0, seed=seed), SIZE, leave_one_out=False)
    assert cal.stats["rms_px"] < 1.6, cal.stats
    xy = random_ice_points()
    err = np.linalg.norm(cal.image_to_rink(m.rink_to_image(xy)) - xy, axis=1)
    assert np.median(err) < 0.1, np.median(err)


def test_plain_homography_fails_on_fisheye():
    """The reason for the lens model: one H on the raw panorama is off by meters."""
    m = synth_camera()
    pts = clicks(m)
    xy = random_ice_points()
    truth_px = m.rink_to_image(xy)
    err = {}
    for d in ("none", "k1k2"):
        cal = calibrate(pts, SIZE, distortion=d, leave_one_out=False)
        err[d] = np.nanmax(np.linalg.norm(cal.image_to_rink(truth_px) - xy, axis=1))
    assert err["none"] > 1.0 and err["k1k2"] < 0.05, err


def test_bad_click_is_flagged_and_does_not_ruin_the_fit():
    m = synth_camera()
    pts = clicks(m, noise_px=0.5)
    x, y = pts["end_dot_R_near"]
    pts["end_dot_R_near"] = (x + 60, y - 25)
    cal = calibrate(pts, SIZE, leave_one_out=False)
    flagged = [p.id for p in cal.points if p.outlier]
    assert flagged == ["end_dot_R_near"]
    xy = random_ice_points()
    err = np.linalg.norm(cal.image_to_rink(m.rink_to_image(xy)) - xy, axis=1)
    assert np.median(err) < 0.15


def test_fit_works_from_a_subset_of_landmarks():
    """A realistic click session: ~20 points, nothing behind the near boards."""
    m = synth_camera()
    ids = [i for i in ALL_IDS if ("far" in i or i.startswith(("center", "nz_dot", "end_dot"))) and not i.startswith("hash")]
    assert 15 <= len(ids) <= 30
    cal = calibrate(clicks(m, ids, noise_px=1.0), SIZE, leave_one_out=False)
    xy = random_ice_points()
    err = np.linalg.norm(cal.image_to_rink(m.rink_to_image(xy)) - xy, axis=1)
    assert np.median(err) < 0.25, np.median(err)


def test_input_errors():
    m = synth_camera()
    with pytest.raises(ValueError, match="at least"):
        fit_camera(m.rink_to_image(g.landmark_xy(ALL_IDS[:5])), g.landmark_xy(ALL_IDS[:5]), SIZE)
    with pytest.raises(KeyError):
        calibrate({"not_a_landmark": (1, 2)}, SIZE)
    with pytest.raises(ValueError):
        fit_camera(np.zeros((10, 2)), np.zeros((10, 2)), SIZE, distortion="banana")


# --- calibration object ------------------------------------------------------------------------
def test_save_load_roundtrip(tmp_path):
    m = synth_camera()
    cal = calibrate(clicks(m, noise_px=0.5), SIZE, leave_one_out=False, meta={"video": "x.mp4"})
    path = tmp_path / "cal.json"
    cal.save(path)
    back = RinkCalibration.load(path)
    px = m.rink_to_image(random_ice_points(50))
    np.testing.assert_allclose(back.image_to_rink(px), cal.image_to_rink(px), atol=1e-9)
    assert back.meta == {"video": "x.mp4"} and len(back.points) == len(cal.points)


def test_project_boxes_uses_foot_point_and_masks_off_ice():
    m = synth_camera()
    cal = calibrate(clicks(m), SIZE, leave_one_out=False)
    target = np.array([[10.0, 5.0]])
    fx, fy = m.rink_to_image(target)[0]
    boxes = np.array([
        [fx - 15, fy - 80, fx + 15, fy],  # player standing at (10, 5)
        [SIZE[0] / 2 - 15, 200, SIZE[0] / 2 + 15, 280],  # someone in the stands
    ])
    np.testing.assert_allclose(foot_points(boxes)[0], (fx, fy))
    xy, ice = cal.project_boxes(boxes)
    np.testing.assert_allclose(xy[0], target[0], atol=1e-3)
    assert ice.tolist() == [True, False]


# --- drawing -----------------------------------------------------------------------------------
def test_render_and_overlay_run():
    c = RinkCanvas(px_per_m=8)
    img = render_rink(c, labels=True, highlight=["center_dot"])
    assert img.shape == (c.size[1], c.size[0], 3)
    np.testing.assert_allclose(c.to_rink(c.to_px([(3.0, -4.0)])), [(3.0, -4.0)])
    m = synth_camera()
    frame = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    out = overlay_template(frame, m, points=clicks(m, ALL_IDS[:5]))
    assert out.shape == frame.shape and out.any()


def test_fit_aspect_stays_bounded():
    """Fitting pixel aspect must not collapse it toward 0 (it used to reach 0.01)."""
    m = synth_camera()
    cal = calibrate(clicks(m, noise_px=1.0), SIZE, leave_one_out=False, fit_aspect=True)
    assert 1 / 1.5 - 1e-9 <= cal.model.aspect <= 1.5 + 1e-9
    xy = random_ice_points()
    err = np.linalg.norm(cal.image_to_rink(m.rink_to_image(xy)) - xy, axis=1)
    assert np.median(err) < 0.1


def test_points_along_markings_constrain_the_fit():
    """4 landmarks alone can't fit a lens; adding points along circles and lines makes it work."""
    m = synth_camera()
    ids = ["center_dot", "end_dot_L_far", "end_dot_R_far", "nz_dot_L_near", "nz_dot_R_near"]
    rng = np.random.default_rng(5)
    curves = {}
    for mid in ("end_circle_L_near", "end_circle_R_near", "center_circle", "blue_line_L", "blue_line_R", "goal_line_L"):
        pl = np.vstack(marking_polys(mid))
        sample = pl[rng.choice(len(pl), 6, replace=False)]
        px = m.rink_to_image(sample)
        curves[mid] = [tuple(p) for p in px[np.isfinite(px).all(1)] + rng.normal(0, 0.5, (np.isfinite(px).all(1).sum(), 2))]
    cal = calibrate(clicks(m, ids, noise_px=0.5), SIZE, leave_one_out=False, curve_points=curves)
    assert cal.stats["n_curve_points"] > 20 and cal.stats["curve_rms_px"] < 3
    xy = random_ice_points()
    err = np.linalg.norm(cal.image_to_rink(m.rink_to_image(xy)) - xy, axis=1)
    assert np.median(err) < 0.15, np.median(err)


def test_weights_pull_the_fit_toward_heavier_points(tmp_path):
    m = synth_camera()
    ids = [i for i in ALL_IDS if not i.startswith("hash")]
    pts = clicks(m, ids, noise_px=0.3)
    pts["nz_dot_R_near"] = (pts["nz_dot_R_near"][0] + 6, pts["nz_dot_R_near"][1] + 4)  # a click 7 px off
    res = {}
    for w in (0.2, 1.0, 10.0):
        cal = calibrate(pts, SIZE, distortion="k1k2", leave_one_out=False, weights={"nz_dot_R_near": w})
        res[w] = next(p.residual_px for p in cal.points if p.id == "nz_dot_R_near")
    assert res[0.2] > res[1.0] > res[10.0]
    # curve points take (x, y, w); weights are saved and loaded back
    circle = marking_polys("center_circle")[0][::20]
    curve = [list(q) + [3.0] for q in m.rink_to_image(circle)]
    cal = calibrate(pts, SIZE, distortion="k1k2", leave_one_out=False, weights={"center_dot": 2.0},
                    curve_points={"center_circle": curve}, curve_weight=0.5)
    cal.save(tmp_path / "c.json")
    back = RinkCalibration.load(tmp_path / "c.json")
    assert next(p.weight for p in back.points if p.id == "center_dot") == 2.0
    assert all(c.weight == 3.0 for c in back.curve_points) and back.curve_weight == 0.5
    with pytest.raises(ValueError):
        calibrate(pts, SIZE, weights={"center_dot": 0.0})
