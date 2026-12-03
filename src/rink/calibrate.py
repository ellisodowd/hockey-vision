"""Fit a camera model that maps image pixels to rink meters, from landmark/pixel pairs.

Model (image -> rink), for a pixel ``(x, y)``:

1. Lens distortion (radial, division model). With distortion center ``(cx, cy)``, normalizing
   scale ``s`` (half the larger image side) and pixel aspect ``a``::

       d = ((x - cx) / s,  a * (y - cy) / s),   r2 = |d|^2
       u = d / (1 + k1 r2 + k2 r2^2 + k3 r2^3)

   ``u`` is where the point would be in an ideal, distortion-free (pinhole) image. The division
   model is closed-form in this direction and handles strong barrel ("fisheye") distortion with
   one or two terms, which is why it's used instead of OpenCV's polynomial model.
2. Homography: ``rink ~ H @ [u, 1]``. The ice is a plane, so after removing the lens distortion a
   single 3x3 ``H`` maps it to the top-down rink exactly.

``rink -> image`` inverts both steps (the radial step by bisection), for drawing the template
over a frame and for measuring fit error in pixels.

3. Optional smooth correction (``warp``, see :mod:`rink.warp`): a displacement in rink meters
   added after step 2, for footage no single lens explains (stitched panoramas). It is fitted
   after the lens model, to the residual errors, and checked by leave-one-out.

Points above the horizon (stands, ceiling) map to the far side of the camera; they come back as
NaN, never as a bogus rink position.

The fit minimizes reprojection error in pixels (where clicks are noisy) with a robust loss, so a
single bad click doesn't drag the whole model. ``distortion`` picks the model:
``"none"`` (plain homography, a baseline), ``"k1"``, ``"k1k2"`` (default), ``"k1k2k3"``.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Optional, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import geometry
from .warp import CorrectionField, fit_correction

DISTORTION_MODELS = {"none": 0, "k1": 1, "k1k2": 2, "k1k2k3": 3}
FORMAT_VERSION = 1
MAX_LOG_ASPECT = np.log(1.5)  # pixel aspect stays within [1/1.5, 1.5]


@dataclass
class CameraModel:
    """Radial (division) distortion + homography. See the module docstring."""

    image_size: tuple[int, int]  # (width, height)
    cx: float
    cy: float
    s: float
    aspect: float = 1.0
    k: tuple[float, float, float] = (0.0, 0.0, 0.0)
    H: np.ndarray = field(default_factory=lambda: np.eye(3))  # undistorted normalized -> rink (m)
    w_sign: float = 1.0  # sign of the homogeneous w for points in front of the camera
    warp: Optional[CorrectionField] = None  # smooth correction in rink meters (step 3)

    def base(self) -> "CameraModel":
        """The same camera without the correction warp."""
        return CameraModel(self.image_size, self.cx, self.cy, self.s, self.aspect, tuple(self.k),
                           np.array(self.H, dtype=np.float64), self.w_sign)

    # --- image -> rink -------------------------------------------------------------------
    def undistort(self, px) -> np.ndarray:
        """(N, 2) pixels -> (N, 2) undistorted normalized coords; NaN where the model folds over."""
        p = np.asarray(px, dtype=np.float64).reshape(-1, 2)
        d = np.stack([(p[:, 0] - self.cx) / self.s, self.aspect * (p[:, 1] - self.cy) / self.s], axis=1)
        r2 = (d**2).sum(axis=1)
        k1, k2, k3 = self.k
        L = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        u = d / L[:, None]
        # Past the radius where r_u = r_d / L(r_d) stops increasing, the mapping folds back.
        bad = (L <= 0) | (np.sqrt(r2) > self._r_valid)
        u[bad] = np.nan
        return u

    def image_to_rink(self, px) -> np.ndarray:
        """(N, 2) pixels -> (N, 2) rink meters. NaN for points that can't be on the ice plane."""
        out = self._image_to_rink_base(px)
        return out if self.warp is None else self.warp.apply(out)

    def _image_to_rink_base(self, px) -> np.ndarray:
        u = self.undistort(px)
        q = np.c_[u, np.ones(len(u))] @ self.H.T
        w = q[:, 2] * self.w_sign
        out = q[:, :2] / q[:, 2:3]
        out[~(w > 1e-12)] = np.nan
        return out

    # --- rink -> image -------------------------------------------------------------------
    def rink_to_image(self, xy, clamp: bool = False) -> np.ndarray:
        """(N, 2) rink meters -> (N, 2) pixels. NaN where the point is behind the camera, or past
        the lens model's fold (``clamp=True`` puts those at the fold edge instead, which the
        fit uses so such points still pull the model the right way)."""
        p = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        if self.warp is not None:
            p = self.warp.invert(p)
        q = np.c_[p, np.ones(len(p))] @ np.linalg.inv(self.H).T
        w = q[:, 2]
        u = q[:, :2] / w[:, None]
        # inv(H) flips the scale but not the sign test: a rink point is in front of the camera
        # when H @ [u, 1] has w_sign * w > 0, i.e. when w here has the sign of w_sign.
        front = (w * self.w_sign) > 1e-12
        ru = np.linalg.norm(u, axis=1)
        rd = self._radius_distorted(ru, clamp=clamp)
        scale = np.where(ru > 1e-15, rd / np.maximum(ru, 1e-15), 1.0)
        # Division model: a r_d = r_u * L(r_d) radius has no solution past the fold.
        d = u * scale[:, None]
        x = self.cx + self.s * d[:, 0]
        y = self.cy + self.s * d[:, 1] / self.aspect
        out = np.stack([x, y], axis=1)
        out[~front | ~np.isfinite(rd)] = np.nan
        return out

    @property
    def _r_valid(self) -> float:
        """Largest distorted radius over which r_u(r_d) is increasing (the model is one-to-one)."""
        if not any(self.k):
            return np.inf
        cache = getattr(self, "_r_valid_cache", None)
        if cache is not None and cache[0] == self.k:
            return cache[1]
        # With t = r^2, r_u = r / L stops increasing where d(r/L)/dr = 0, i.e.
        # 1 - k1 t - 3 k2 t^2 - 5 k3 t^3 = 0, or blows up where L = 1 + k1 t + k2 t^2 + k3 t^3 = 0.
        # The first positive root of either bounds the one-to-one range.
        k1, k2, k3 = self.k
        tmax = 16.0  # r = 4 normalized; the image corners are at about 1.1
        roots = []
        for poly in ([-5 * k3, -3 * k2, -k1, 1.0], [k3, k2, k1, 1.0]):
            r = np.roots(np.trim_zeros(np.array(poly), "f")) if any(poly[:-1]) else []
            roots += [x.real for x in r if abs(x.imag) < 1e-12 and 0 < x.real < tmax]
        val = float(np.sqrt(min(roots) if roots else tmax))
        self._r_valid_cache = (self.k, val)
        return val

    def _radius_distorted(self, ru: np.ndarray, clamp: bool = False) -> np.ndarray:
        """Invert r_u = r_d / L(r_d) for r_d by bisection on [0, r_valid]; NaN if out of range."""
        if not any(self.k):
            return ru.copy()
        k1, k2, k3 = self.k
        rv = self._r_valid
        f = lambda r: r / (1 + k1 * r**2 + k2 * r**4 + k3 * r**6)  # noqa: E731
        lo = np.zeros_like(ru)
        rv = rv * (1 - 1e-9)  # stay just inside the fold (L may be exactly 0 at rv)
        hi = np.full_like(ru, rv)
        reachable = ru <= f(np.float64(rv))
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            go_up = f(mid) < ru
            lo = np.where(go_up, mid, lo)
            hi = np.where(go_up, hi, mid)
        rd = 0.5 * (lo + hi)
        if not clamp:
            rd[~reachable] = np.nan
        rd[~np.isfinite(ru)] = np.nan
        return rd

    # --- (de)serialization ---------------------------------------------------------------
    def to_dict(self) -> dict:
        d = {
            "type": "radial_division_homography",
            "image_size": list(self.image_size),
            "cx": self.cx, "cy": self.cy, "s": self.s, "aspect": self.aspect,
            "k": list(self.k),
            "H": np.asarray(self.H).tolist(),
            "w_sign": self.w_sign,
        }
        if self.warp is not None:
            d["warp"] = self.warp.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: Mapping) -> "CameraModel":
        return cls(
            image_size=tuple(d["image_size"]), cx=float(d["cx"]), cy=float(d["cy"]), s=float(d["s"]),
            aspect=float(d.get("aspect", 1.0)), k=tuple(float(v) for v in d["k"]),
            H=np.array(d["H"], dtype=np.float64), w_sign=float(d.get("w_sign", 1.0)),
            warp=CorrectionField.from_dict(d["warp"]) if d.get("warp") else None,
        )


# ---------------------------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------------------------
def _pack(model: CameraModel, n_k: int, fit_center: bool, fit_aspect: bool) -> np.ndarray:
    H = model.H / model.H[2, 2]
    parts = [H.ravel()[:8]]
    if n_k:
        parts.append(np.array(model.k[:n_k]))
    if fit_center:
        parts.append(np.array([(model.cx - model.image_size[0] / 2) / model.s,
                               (model.cy - model.image_size[1] / 2) / model.s]))
    if fit_aspect:
        # aspect = exp(MAX_LOG_ASPECT * tanh(v)): smooth, and bounded so it can't collapse to 0
        a = np.clip(np.log(model.aspect) / MAX_LOG_ASPECT, -0.999, 0.999)
        parts.append(np.array([np.arctanh(a)]))
    return np.concatenate(parts)


def _unpack(v: np.ndarray, base: CameraModel, n_k: int, fit_center: bool, fit_aspect: bool) -> CameraModel:
    i = 8
    H = np.append(v[:8], 1.0).reshape(3, 3)
    k = list(base.k)
    if n_k:
        k[:n_k] = v[i:i + n_k]
        i += n_k
    cx, cy = base.cx, base.cy
    if fit_center:
        cx = base.image_size[0] / 2 + v[i] * base.s
        cy = base.image_size[1] / 2 + v[i + 1] * base.s
        i += 2
    aspect = float(np.exp(MAX_LOG_ASPECT * np.tanh(v[i]))) if fit_aspect else base.aspect
    return CameraModel(base.image_size, cx, cy, base.s, aspect, tuple(float(x) for x in k), H, base.w_sign)


@dataclass
class Curve:
    """Points clicked anywhere along one painted marking (a circle, a line, the boards), without
    knowing which spot on it each one is. The fit pulls the marking onto them."""

    marking: str
    px: np.ndarray  # (M, 2) pixels
    polys: list  # the marking's polylines in rink meters, densified (closed ones end where they start)
    weights: Optional[np.ndarray] = None  # (M,) how much each point counts; None = all 1


def marking_polys(marking_id: str, step_m: float = 0.25) -> list[np.ndarray]:
    """Densified rink polylines for a marking id from :data:`rink.geometry.MARKINGS`."""
    from .draw import densify

    for m in geometry.MARKINGS:
        if m.id == marking_id:
            return [densify(np.vstack([pl, pl[:1]]) if m.closed else pl, step_m) for pl in m.polylines]
    raise KeyError(f"unknown marking {marking_id!r}")


def dist_to_polys(p: np.ndarray, polys: list[np.ndarray]) -> np.ndarray:
    """Distance from each point (M, 2) to the nearest segment of any polyline (NaN vertices,
    e.g. parts of a marking the camera can't place, are skipped)."""
    best = np.full(len(p), np.inf)
    for pl in polys:
        a, b = pl[:-1], pl[1:]
        ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        a, b = a[ok], b[ok]
        if not len(a):
            continue
        ab = b - a
        ap = p[:, None, :] - a[None]
        t = np.clip((ap * ab[None]).sum(-1) / np.maximum((ab**2).sum(-1), 1e-18)[None], 0, 1)
        d = np.linalg.norm(ap - t[..., None] * ab[None], axis=-1)
        best = np.minimum(best, d.min(axis=1))
    return best


def _sqrt_w(w, n: int) -> np.ndarray:
    return np.ones(n) if w is None else np.sqrt(np.asarray(w, dtype=np.float64))


# A point with weight w counts like w points at the same spot: its residual is scaled by sqrt(w).
def _residuals_px(model: CameraModel, px: np.ndarray, xy: np.ndarray, penalty: float, curves=(),
                  w=None) -> np.ndarray:
    r = ((model.rink_to_image(xy, clamp=True) - px) * _sqrt_w(w, len(px))[:, None]).ravel()
    parts = [r]
    for c in curves:
        parts.append(dist_to_polys(c.px, [model.rink_to_image(pl, clamp=True) for pl in c.polys])
                     * _sqrt_w(c.weights, len(c.px)))
    r = np.concatenate(parts)
    # A point behind the camera can't be placed at all: a large constant so the optimizer backs off.
    r[~np.isfinite(r)] = penalty
    return r


def _residuals_m(model: CameraModel, px: np.ndarray, xy: np.ndarray, penalty: float, curves=(),
                 w=None) -> np.ndarray:
    parts = [((model.image_to_rink(px) - xy) * _sqrt_w(w, len(px))[:, None]).ravel()]
    for c in curves:
        parts.append(dist_to_polys(model.image_to_rink(c.px), c.polys) * _sqrt_w(c.weights, len(c.px)))
    r = np.concatenate(parts)
    r[~np.isfinite(r)] = penalty
    return r


def _init_model(px: np.ndarray, xy: np.ndarray, image_size: tuple[int, int]) -> CameraModel:
    w, h = image_size
    s = max(w, h) / 2
    base = CameraModel(image_size, w / 2, h / 2, s)
    u = base.undistort(px)  # k = 0: just normalized pixels
    H, _ = cv2.findHomography(u, xy, 0)
    if H is None:
        raise ValueError("could not fit an initial homography; check that the points aren't collinear")
    base.H = H / H[2, 2]
    q = np.c_[u, np.ones(len(u))] @ base.H.T
    base.w_sign = 1.0 if np.median(q[:, 2]) > 0 else -1.0
    return base


def min_points(n_k: int, fit_center: bool, fit_aspect: bool) -> int:
    """Landmarks needed when there are no points along markings."""
    n_params = 8 + n_k + 2 * fit_center + fit_aspect
    return max(4, int(np.ceil(n_params / 2)) + 1)


def enough_points(n_landmarks: int, n_curve: int, n_k: int, fit_center: bool, fit_aspect: bool) -> bool:
    """4 landmarks start the homography; after that each landmark gives 2 equations and each
    point along a marking 1, and we want a couple more equations than parameters."""
    if n_landmarks >= min_points(n_k, fit_center, fit_aspect):
        return True
    n_params = 8 + n_k + 2 * fit_center + fit_aspect
    return n_landmarks >= 4 and 2 * n_landmarks + n_curve >= n_params + 2


def fit_camera(
    px,
    xy,
    image_size: tuple[int, int],
    distortion: str = "k1k2",
    fit_center: Optional[bool] = None,
    fit_aspect: bool = False,
    loss: str = "soft_l1",
    f_scale_px: float = 3.0,
    init: Optional[CameraModel] = None,
    curves: Sequence[Curve] = (),
    warp: bool = False,
    warp_smooth: Optional[float] = None,
    weights=None,
) -> CameraModel:
    """Fit a :class:`CameraModel` to pixel points ``px`` (N, 2) and their rink positions ``xy``
    (N, 2, meters). ``fit_center`` defaults to True when distortion is on. ``f_scale_px`` is the
    residual (pixels) where the robust loss starts to discount a point. ``init`` (a model fitted
    to nearly the same points) skips the coarse stages and only refines it. ``curves`` adds
    points known to lie on painted markings (see :class:`Curve`). ``warp`` adds a smooth correction
    on top (see :mod:`rink.warp`), with bending penalty ``warp_smooth`` (None: picked by
    leave-one-out); the fitted model's ``warp_report`` attribute says what was chosen. With the
    warp on, the lens is fitted to the landmarks alone and only the warp sees ``curves``: the lens
    stays a camera, and whatever the markings disagree on goes into the (checked) correction.
    ``weights`` (N,) says how much each landmark counts (default 1; 3 = like three clicks there);
    each :class:`Curve` carries its own."""
    if distortion not in DISTORTION_MODELS:
        raise ValueError(f"distortion must be one of {list(DISTORTION_MODELS)}")
    px = np.asarray(px, dtype=np.float64).reshape(-1, 2)
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if len(px) != len(xy):
        raise ValueError("px and xy must have the same length")
    n_k = DISTORTION_MODELS[distortion]
    if fit_center is None:
        fit_center = n_k > 0
    warp_curves, curves = curves, (() if warp else curves)
    n_curve = sum(len(c.px) for c in curves)
    if not enough_points(len(px), n_curve, n_k, fit_center, fit_aspect):
        need = min_points(n_k, fit_center, fit_aspect)
        raise ValueError(f"distortion={distortion!r} needs at least {need} landmarks "
                         f"(or at least 4 plus points along markings), got {len(px)}")

    model = _init_model(px, xy, image_size)
    # Stages, coarse to fine:
    #   1. rink space, H + k1 (center fixed): image -> rink is closed-form and can't fold, so this
    #      gets the distortion roughly right from the plain-homography start;
    #   2. rink space, everything requested;
    #   3. pixel space, everything requested: the final answer, weighting clicks by their real
    #      (pixel) noise instead of over-weighting the far side, where a pixel is many cm.
    full = (n_k, fit_center, fit_aspect)
    if init is not None:
        model = CameraModel(init.image_size, init.cx, init.cy, init.s, init.aspect, tuple(init.k),
                            np.array(init.H, dtype=np.float64), init.w_sign)
        stages = [("px", full)]
    elif n_k == 0:
        stages = [("px", (0, False, False))]
    else:
        stages = [("m", (1, False, False)), ("m", full), ("px", full)]
    for space, (nk, fc, fa) in stages:
        if space == "m":
            fun, f_scale, penalty = _residuals_m, 0.3, 100.0
        else:
            fun, f_scale, penalty = _residuals_px, f_scale_px, 0.5 * max(image_size)
        v0 = _pack(model, nk, fc, fa)
        res = least_squares(
            lambda v: fun(_unpack(v, model, nk, fc, fa), px, xy, penalty, curves, weights),
            v0, loss=loss, f_scale=f_scale, x_scale="jac", max_nfev=4000,
        )
        model = _unpack(res.x, model, nk, fc, fa)
    if warp:
        model.warp, model.warp_report = fit_correction(
            model._image_to_rink_base, model.rink_to_image, px, xy, warp_curves, smooth=warp_smooth,
            weights=weights)
    return model


# ---------------------------------------------------------------------------------------------
# Calibration = model + the points it came from + error stats, saved as JSON
# ---------------------------------------------------------------------------------------------
@dataclass
class PointFit:
    id: str
    px: tuple[float, float]
    rink: tuple[float, float]
    residual_px: float  # |rink_to_image(rink) - px|
    residual_m: float  # |image_to_rink(px) - rink|
    loo_m: Optional[float] = None  # same, from a fit that left this point out
    outlier: bool = False
    weight: float = 1.0


@dataclass
class CurvePointFit:
    marking: str
    px: tuple[float, float]
    residual_px: float  # distance to the marking as the model draws it
    outlier: bool = False
    weight: float = 1.0


@dataclass
class RinkCalibration:
    model: CameraModel
    points: list[PointFit]
    distortion: str
    meta: dict = field(default_factory=dict)
    curve_points: list[CurvePointFit] = field(default_factory=list)
    warp_report: Optional[dict] = None
    curve_weight: float = 1.0  # multiplier on every curve point's own weight

    # The two mappings Stage B needs.
    def image_to_rink(self, px) -> np.ndarray:
        return self.model.image_to_rink(px)

    def rink_to_image(self, xy) -> np.ndarray:
        return self.model.rink_to_image(xy)

    def project_boxes(self, boxes_xyxy, on_ice_margin: float = -0.5) -> tuple[np.ndarray, np.ndarray]:
        """Boxes (N, 4) xyxy -> (rink positions (N, 2) of their foot points, on-ice mask (N,)).
        The default margin lets a player leaning on the boards still count as on the ice."""
        xy = self.image_to_rink(foot_points(boxes_xyxy))
        return xy, geometry.on_ice(xy, margin=on_ice_margin)

    @property
    def stats(self) -> dict:
        rp = np.array([p.residual_px for p in self.points])
        rm = np.array([p.residual_m for p in self.points])
        loo = np.array([p.loo_m for p in self.points if p.loo_m is not None])
        inl = np.array([not p.outlier for p in self.points])
        out = {
            "n_points": len(self.points),
            "n_outliers": int((~inl).sum()),
            "rms_px": _rms(rp[inl]),
            "max_px": float(rp.max()) if len(rp) else None,
            "rms_m": _rms(rm[inl]),
            "max_m": float(np.nanmax(rm)) if len(rm) else None,
        }
        if len(loo):
            out["loo_rms_m"] = _rms(loo)
            out["loo_max_m"] = float(np.nanmax(loo))
        if self.curve_points:
            cr = np.array([c.residual_px for c in self.curve_points])
            out["n_curve_points"] = len(cr)
            out["curve_rms_px"] = _rms(cr)
            out["n_curve_outliers"] = int(sum(c.outlier for c in self.curve_points))
        if self.model.warp is not None:
            out["warp"] = True
            out.update({f"warp_{k}": v for k, v in (self.warp_report or self.model.warp.magnitude()).items()
                        if k in ("smooth", "rms_m", "max_m")})
        return out

    def save(self, path: str | Path) -> None:
        d = {
            "version": FORMAT_VERSION,
            "rink": "nhl",
            "units": "m",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "distortion": self.distortion,
            "model": self.model.to_dict(),
            "stats": self.stats,
            "points": [asdict(p) for p in self.points],
            "curve_points": [asdict(c) for c in self.curve_points],
            "warp_report": self.warp_report,
            "curve_weight": self.curve_weight,
            "meta": self.meta,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(d, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "RinkCalibration":
        d = json.loads(Path(path).read_text())
        if d.get("version") != FORMAT_VERSION:
            raise ValueError(f"{path}: unsupported calibration version {d.get('version')}")
        pts = [PointFit(**{**p, "px": tuple(p["px"]), "rink": tuple(p["rink"])}) for p in d["points"]]
        curves = [CurvePointFit(**{**c, "px": tuple(c["px"])}) for c in d.get("curve_points", [])]
        return cls(CameraModel.from_dict(d["model"]), pts, d["distortion"], d.get("meta", {}), curves,
                   d.get("warp_report"), float(d.get("curve_weight", 1.0)))


def _rms(a: np.ndarray) -> Optional[float]:
    a = a[np.isfinite(a)]
    return float(np.sqrt((a**2).mean())) if len(a) else None


def foot_points(boxes_xyxy) -> np.ndarray:
    """Bottom-center of each box (N, 4) xyxy: where the skates meet the ice."""
    b = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    return np.stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3]], axis=1)


def calibrate(
    correspondences: Mapping[str, Sequence[float]],
    image_size: tuple[int, int],
    distortion: str = "k1k2",
    leave_one_out: bool = True,
    outlier_px: float = 8.0,
    meta: Optional[dict] = None,
    curve_points: Optional[Mapping[str, Sequence[Sequence[float]]]] = None,
    warp: bool = False,
    warp_smooth: Optional[float] = None,
    weights: Optional[Mapping[str, float]] = None,
    curve_weight: float = 1.0,
    **fit_kwargs,
) -> RinkCalibration:
    """Fit from ``{landmark_id: (x_px, y_px)}`` and return a :class:`RinkCalibration` with
    per-point errors. ``leave_one_out`` refits once per point to measure how well the model
    predicts a point it didn't see (the honest accuracy number). Points whose pixel residual
    exceeds ``outlier_px`` are flagged (not removed: removing is the person's call).
    ``curve_points`` is ``{marking_id: [(x_px, y_px), ...]}``: points anywhere along a painted
    marking (ids from :data:`rink.geometry.MARKINGS`, e.g. ``"end_circle_R_near"``).
    ``warp`` adds the smooth correction (:mod:`rink.warp`); leave-one-out then refits both the
    lens and the correction without each point.
    ``weights`` is ``{landmark_id: w}`` (missing = 1): how much a point counts, like clicking it w
    times. A curve point may be ``(x, y, w)`` for its own weight; ``curve_weight`` multiplies all
    of them (points along markings vs landmarks)."""
    ids = list(correspondences)
    unknown = [i for i in ids if i not in geometry.LANDMARKS_BY_ID]
    if unknown:
        raise KeyError(f"unknown landmark ids: {unknown}")
    px = np.array([correspondences[i] for i in ids], dtype=np.float64).reshape(-1, 2)
    xy = geometry.landmark_xy(ids)
    wts = np.array([float((weights or {}).get(i, 1.0)) for i in ids])
    if (wts <= 0).any() or curve_weight <= 0:
        raise ValueError("weights must be positive")
    curves = []
    for mid, pts in (curve_points or {}).items():
        if not len(pts):
            continue
        if any(len(q) not in (2, 3) for q in pts):
            raise ValueError(f"curve points on {mid!r} must be (x, y) or (x, y, weight)")
        cw = np.array([float(q[2]) if len(q) == 3 else 1.0 for q in pts]) * curve_weight
        if (cw <= 0).any():
            raise ValueError("weights must be positive")
        curves.append(Curve(mid, np.array([q[:2] for q in pts], dtype=np.float64).reshape(-1, 2),
                            marking_polys(mid), cw))
    model = fit_camera(px, xy, image_size, distortion=distortion, curves=curves, warp=warp,
                       warp_smooth=warp_smooth, weights=wts, **fit_kwargs)
    report = getattr(model, "warp_report", None)
    if warp:  # leave-one-out reuses the chosen smoothness rather than choosing it again
        warp_smooth = report["smooth"]

    res_px = np.linalg.norm(model.rink_to_image(xy) - px, axis=1)
    res_m = np.linalg.norm(model.image_to_rink(px) - xy, axis=1)
    loo = [None] * len(ids)
    n_k = DISTORTION_MODELS[distortion]
    fc = fit_kwargs.get("fit_center")
    fc = (n_k > 0) if fc is None else fc
    n_curve = 0 if warp else sum(len(c.px) for c in curves)
    if leave_one_out and enough_points(len(ids) - 1, n_curve, n_k, fc, fit_kwargs.get("fit_aspect", False)):
        for j in range(len(ids)):
            keep = np.arange(len(ids)) != j
            try:
                m = fit_camera(px[keep], xy[keep], image_size, distortion=distortion, init=model.base(),
                               curves=curves, warp=warp, warp_smooth=warp_smooth, weights=wts[keep],
                               **fit_kwargs)
                loo[j] = float(np.linalg.norm(m.image_to_rink(px[j:j + 1])[0] - xy[j]))
            except (ValueError, np.linalg.LinAlgError):
                loo[j] = None
    points = [
        PointFit(i, tuple(map(float, px[j])), tuple(map(float, xy[j])), float(res_px[j]), float(res_m[j]),
                 loo[j], bool(res_px[j] > outlier_px), float(wts[j]))
        for j, i in enumerate(ids)
    ]
    curve_fits = []
    for c in curves:
        d = dist_to_polys(c.px, [model.rink_to_image(pl) for pl in c.polys])
        curve_fits += [CurvePointFit(c.marking, tuple(map(float, q)), float(r), bool(not r <= outlier_px),
                                     float(w / curve_weight))
                       for q, r, w in zip(c.px, d, c.weights)]
    return RinkCalibration(model, points, distortion, dict(meta or {}), curve_fits, report, float(curve_weight))
