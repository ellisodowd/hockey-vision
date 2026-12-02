"""Smooth correction warp: field mechanics, and recovering a camera no single lens explains."""
import numpy as np

from rink import geometry as g
from rink.calibrate import RinkCalibration, calibrate, marking_polys
from rink.warp import CorrectionField

from test_rink import ALL_IDS, SIZE, clicks, random_ice_points, synth_camera


def wavy_field(amp=1.0) -> CorrectionField:
    """A smooth displacement of up to ~amp meters that no radial lens can mimic (it wiggles
    across the rink), like the bends a stitched panorama leaves."""
    f = CorrectionField.zeros()
    ny, nx = f.shape
    X, Y = np.meshgrid(f.x0 + f.step * np.arange(nx), f.y0 + f.step * np.arange(ny))
    f.coef[..., 0] = amp * np.sin(X / 5.0) * np.cos(Y / 6.0)
    f.coef[..., 1] = 0.6 * amp * np.sin(X / 5.0 + 1) * np.sin(Y / 6.0)
    return f


def stitched_camera():
    m = synth_camera()
    m.warp = wavy_field()
    return m


def traced(model, every=6):
    """Clicks along the circles and lines, as a person tracing markings would give."""
    out = {}
    for mid in ["center_circle", "end_circle_L_near", "end_circle_R_near", "end_circle_L_far",
                "end_circle_R_far", "blue_line_L", "blue_line_R", "center_line", "goal_line_L", "goal_line_R"]:
        pl = np.vstack(marking_polys(mid))[::every]
        px = model.rink_to_image(pl)
        out[mid] = px[np.isfinite(px).all(1)].tolist()
    return out


def test_zero_field_is_identity_and_invert_roundtrips():
    xy = random_ice_points(200)
    np.testing.assert_allclose(CorrectionField.zeros().apply(xy), xy)
    f = wavy_field()
    np.testing.assert_allclose(f.invert(f.apply(xy)), xy, atol=1e-6)
    assert np.isnan(f(np.array([[np.nan, 0.0]]))).all()


def test_model_with_warp_roundtrips_and_serializes(tmp_path):
    m = stitched_camera()
    xy = random_ice_points(300)
    np.testing.assert_allclose(m.image_to_rink(m.rink_to_image(xy)), xy, atol=1e-4)
    d = m.to_dict()
    assert "warp" in d
    cal = calibrate(clicks(m), SIZE, distortion="k1k2", warp=True, warp_smooth=10.0, leave_one_out=False)
    cal.save(tmp_path / "c.json")
    back = RinkCalibration.load(tmp_path / "c.json")
    assert back.model.warp is not None and back.stats["warp_smooth"] == 10.0
    np.testing.assert_allclose(back.image_to_rink(m.rink_to_image(xy)), cal.image_to_rink(m.rink_to_image(xy)), atol=1e-6)


def test_warp_recovers_a_bend_the_lens_cannot():
    m = stitched_camera()
    pts = clicks(m, [i for i in ALL_IDS if not i.startswith("hash")], noise_px=0.5)
    curves = traced(m)
    plain = calibrate(pts, SIZE, distortion="k1k2", curve_points=curves, leave_one_out=False)
    warped = calibrate(pts, SIZE, distortion="k1k2", curve_points=curves, warp=True, leave_one_out=False)
    xy = random_ice_points(400)
    err = lambda cal: np.sqrt(np.nanmean(np.sum((cal.image_to_rink(m.rink_to_image(xy)) - xy) ** 2, 1)))  # noqa: E731
    assert err(plain) > 0.3
    assert err(warped) < 0.3 * err(plain)
    assert warped.stats["curve_rms_px"] < plain.stats["curve_rms_px"]


def test_auto_warp_stays_small_when_the_lens_is_enough():
    m = synth_camera()
    cal = calibrate(clicks(m, noise_px=0.5), SIZE, distortion="k1k2", curve_points=traced(m), warp=True,
                    leave_one_out=False)
    assert cal.stats["warp_max_m"] < 0.15
    xy = random_ice_points(300)
    assert np.nanmax(np.linalg.norm(cal.image_to_rink(m.rink_to_image(xy)) - xy, axis=1)) < 0.3


def test_leave_one_out_refits_the_warp():
    m = stitched_camera()
    ids = [i for i in ALL_IDS if not i.startswith("hash")]
    cal = calibrate(clicks(m, ids, noise_px=0.5), SIZE, distortion="k1k2", curve_points=traced(m),
                    warp=True, warp_smooth=10.0)
    assert all(p.loo_m is not None for p in cal.points)
    assert cal.stats["loo_rms_m"] < 0.5
