"""Smooth correction field on top of the lens + homography model.

Some footage (stitched panoramas such as LiveBarn) isn't a single lens: the radial model gets
the rink roughly right but leaves errors of a meter or so that change smoothly across the ice.
A :class:`CorrectionField` absorbs them. It is a displacement in rink meters, added after the
lens model::

    rink = base(px) + D(base(px))

``D`` is a cubic B-spline on a regular grid over the rink (default every 4 m), so it is smooth
everywhere and cheap to evaluate. :func:`fit_correction` fits it to the landmarks and the points
traced along markings, weighted by how many pixels a meter is at each point (so it minimizes
roughly pixel error, like the lens fit), with a bending penalty that keeps it smooth where there
is no data. The penalty strength is picked by leave-one-out over the landmarks unless given.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

import numpy as np

from . import geometry

DEFAULT_STEP_M = 4.0
# Area the field covers: the rink plus a margin (points beyond it get the edge value).
DOMAIN_X = geometry.HALF_L + 4.0
DOMAIN_Y = geometry.HALF_W + 4.0
SMOOTH_CANDIDATES = tuple(10.0 ** np.arange(0, 7))
HUBER_PX = 3.0


def _bspline_weights(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Uniform cubic B-spline: node index of the first of 4 nodes, and the 4 weights."""
    i = np.floor(t).astype(int)
    f = t - i
    w = np.stack([(1 - f) ** 3, 3 * f**3 - 6 * f**2 + 4, -3 * f**3 + 3 * f**2 + 3 * f + 1, f**3], axis=1) / 6
    return i - 1, w


@dataclass
class CorrectionField:
    """Displacement (meters) over the rink as a cubic B-spline grid. See the module docstring."""

    x0: float  # position of node 0 along x
    y0: float
    step: float
    coef: np.ndarray = field(repr=False)  # (ny, nx, 2) meters

    @classmethod
    def zeros(cls, step: float = DEFAULT_STEP_M) -> "CorrectionField":
        nx = int(np.ceil(2 * DOMAIN_X / step)) + 3
        ny = int(np.ceil(2 * DOMAIN_Y / step)) + 3
        return cls(-DOMAIN_X - step, -DOMAIN_Y - step, step, np.zeros((ny, nx, 2)))

    @property
    def shape(self) -> tuple[int, int]:
        return self.coef.shape[:2]

    def basis(self, xy) -> np.ndarray:
        """(N, ny*nx) matrix B with D(xy) = B @ coef.reshape(-1, 2). Rows of NaN inputs are 0."""
        p = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        ny, nx = self.shape
        ok = np.isfinite(p).all(1)
        q = np.where(ok[:, None], p, 0.0)
        tx = np.clip((q[:, 0] - self.x0) / self.step, 1, nx - 2 - 1e-9)
        ty = np.clip((q[:, 1] - self.y0) / self.step, 1, ny - 2 - 1e-9)
        ix, wx = _bspline_weights(tx)
        iy, wy = _bspline_weights(ty)
        B = np.zeros((len(p), ny * nx))
        rows = np.arange(len(p))
        for a in range(4):
            for b in range(4):
                np.add.at(B, (rows, (iy + a) * nx + ix + b), wy[:, a] * wx[:, b])
        B[~ok] = 0
        return B

    def __call__(self, xy) -> np.ndarray:
        """(N, 2) rink meters -> (N, 2) displacement (NaN in, NaN out)."""
        p = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        d = self.basis(p) @ self.coef.reshape(-1, 2)
        d[~np.isfinite(p).all(1)] = np.nan
        return d

    def apply(self, xy) -> np.ndarray:
        p = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        return p + self(p)

    def invert(self, xy, iters: int = 30) -> np.ndarray:
        """b with b + D(b) = xy, by fixed-point iteration (D is smooth and small, so it converges)."""
        p = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        b = p.copy()
        for _ in range(iters):
            b = p - self(b)
        return b

    def magnitude(self) -> dict:
        """Size of the correction over the ice: rms and max displacement (m)."""
        xs, ys = np.meshgrid(np.linspace(-geometry.HALF_L, geometry.HALF_L, 61),
                             np.linspace(-geometry.HALF_W, geometry.HALF_W, 27))
        pts = np.c_[xs.ravel(), ys.ravel()]
        d = np.linalg.norm(self(pts[geometry.on_ice(pts)]), axis=1)
        return {"rms_m": float(np.sqrt((d**2).mean())), "max_m": float(d.max())}

    def to_dict(self) -> dict:
        return {"type": "bspline_displacement", "x0": self.x0, "y0": self.y0, "step": self.step,
                "coef": np.round(self.coef, 6).tolist()}

    @classmethod
    def from_dict(cls, d: Mapping) -> "CorrectionField":
        return cls(float(d["x0"]), float(d["y0"]), float(d["step"]), np.array(d["coef"], dtype=np.float64))


def _bending(ny: int, nx: int) -> np.ndarray:
    """Second differences (xx, yy, and 2x xy) of a (ny, nx) grid, as rows of a matrix."""
    idx = np.arange(ny * nx).reshape(ny, nx)
    rows = []

    def add(terms):
        r = np.zeros(ny * nx)
        for i, w in terms:
            r[i] += w
        rows.append(r)

    for y in range(ny):
        for x in range(1, nx - 1):
            add([(idx[y, x - 1], 1), (idx[y, x], -2), (idx[y, x + 1], 1)])
    for y in range(1, ny - 1):
        for x in range(nx):
            add([(idx[y - 1, x], 1), (idx[y, x], -2), (idx[y + 1, x], 1)])
    s2 = np.sqrt(2.0)
    for y in range(ny - 1):
        for x in range(nx - 1):
            add([(idx[y, x], s2), (idx[y, x + 1], -s2), (idx[y + 1, x], -s2), (idx[y + 1, x + 1], s2)])
    return np.array(rows)


def _px_per_m(rink_to_image, xy: np.ndarray, eps: float = 0.05) -> np.ndarray:
    """(N, 2, 2) Jacobian d(pixel)/d(rink) of the base model, by central differences."""
    J = np.empty((len(xy), 2, 2))
    for k in range(2):
        e = np.zeros(2)
        e[k] = eps
        J[:, :, k] = (rink_to_image(xy + e) - rink_to_image(xy - e)) / (2 * eps)
    return J


def _closest_on_polys(p: np.ndarray, polys: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Nearest point on any polyline to each of p (M, 2), and the unit normal of that segment."""
    best = np.full(len(p), np.inf)
    q = np.full_like(p, np.nan)
    n = np.full_like(p, np.nan)
    for pl in polys:
        a, b = pl[:-1], pl[1:]
        ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        a, b = a[ok], b[ok]
        if not len(a):
            continue
        ab = b - a
        ap = p[:, None, :] - a[None]
        t = np.clip((ap * ab[None]).sum(-1) / np.maximum((ab**2).sum(-1), 1e-18)[None], 0, 1)
        c = a[None] + t[..., None] * ab[None]
        d = np.linalg.norm(p[:, None, :] - c, axis=-1)
        j = d.argmin(axis=1)
        better = d[np.arange(len(p)), j] < best
        best = np.where(better, d[np.arange(len(p)), j], best)
        q[better] = c[better, j[better]]
        seg = ab[j[better]]
        seg = seg / np.maximum(np.linalg.norm(seg, axis=1, keepdims=True), 1e-18)
        n[better] = np.c_[-seg[:, 1], seg[:, 0]]
    return q, n


@dataclass
class _Problem:
    """Everything the linear solve needs, precomputed from the base model."""

    B_l: np.ndarray  # (N, G) basis at landmarks' base positions
    J_l: np.ndarray  # (N, 2, 2) px per m at the landmarks
    r0_l: np.ndarray  # (N, 2) base position - true position (m)
    B_c: np.ndarray  # (M, G) basis at traced points' base positions
    p0_c: np.ndarray  # (M, 2) traced points' base positions
    J_c: np.ndarray  # (M, 2, 2) px per m at the traced points
    groups: list  # (indices into the traced points, that marking's polylines)
    R: np.ndarray  # bending rows (second differences of the grid)
    wt_l: np.ndarray  # (N,) importance of each landmark (1 = normal)
    wt_c: np.ndarray  # (M,) importance of each traced point


def _solve(prob: _Problem, field0: CorrectionField, smooth: float, keep: Optional[np.ndarray] = None,
           iters: int = 6) -> CorrectionField:
    """Gauss-Newton with point-to-line linearization for traced points and Huber weights."""
    G = prob.B_l.shape[1]
    keep = np.ones(len(prob.B_l), bool) if keep is None else keep
    c = np.zeros((G, 2))
    ridge = 1e-3 * smooth + 1e-6
    reg = smooth * (prob.R.T @ prob.R) + ridge * np.eye(G)
    regbig = np.block([[reg, np.zeros_like(reg)], [np.zeros_like(reg), reg]])
    w_l = np.ones((len(prob.B_l), 2))
    w_c = np.ones(len(prob.B_c))
    for it in range(iters):
        rows, rhs, wts = [], [], []
        # landmarks: J (p0 + D - xy), two rows each
        for k in range(2):
            Jk = prob.J_l[keep, k, :]  # (n, 2)
            Bk = prob.B_l[keep]
            rows.append(np.hstack([Jk[:, :1] * Bk, Jk[:, 1:] * Bk]))
            rhs.append(-(Jk * prob.r0_l[keep]).sum(1))
            wts.append(w_l[keep, k] * prob.wt_l[keep])
        # traced points: |J n| n . (p0 + D - q)
        if len(prob.B_c):
            p = prob.p0_c + prob.B_c @ c
            q = np.full_like(p, np.nan)
            nrm = np.full_like(p, np.nan)
            for idx, polys in prob.groups:
                q[idx], nrm[idx] = _closest_on_polys(p[idx], polys)
            good = np.isfinite(q).all(1)
            s = np.linalg.norm(np.einsum("nij,nj->ni", prob.J_c, np.nan_to_num(nrm)), axis=1)
            good &= np.isfinite(s)
            v = (s[:, None] * nrm)[good]
            Bc = prob.B_c[good]
            rows.append(np.hstack([v[:, :1] * Bc, v[:, 1:] * Bc]))
            rhs.append(-(v * (prob.p0_c[good] - q[good])).sum(1))
            wts.append(w_c[good] * prob.wt_c[good])
        A = np.vstack(rows)
        b = np.concatenate(rhs)
        w = np.concatenate(wts)
        x = np.linalg.solve(A.T @ (w[:, None] * A) + regbig, A.T @ (w * b))
        c = np.c_[x[:G], x[G:]]
        # Huber reweighting on the current residuals (pixels)
        r = A @ x - b
        new_w = np.where(np.abs(r) <= HUBER_PX, 1.0, HUBER_PX / np.maximum(np.abs(r), 1e-12))
        n_l = int(keep.sum())
        w_l[keep, 0], w_l[keep, 1] = new_w[:n_l], new_w[n_l:2 * n_l]
        if len(prob.B_c):
            w_c[np.flatnonzero(good)] = new_w[2 * n_l:]
    ny, nx = field0.shape
    return CorrectionField(field0.x0, field0.y0, field0.step, c.reshape(ny, nx, 2))


def fit_correction(
    base_image_to_rink,
    base_rink_to_image,
    px,
    xy,
    curves: Sequence = (),
    smooth: Optional[float] = None,
    step_m: float = DEFAULT_STEP_M,
    weights=None,
) -> tuple[CorrectionField, dict]:
    """Fit a :class:`CorrectionField` to landmarks (``px`` -> ``xy``) and traced points
    (``curves``: objects with ``.px`` and ``.polys``, see :class:`rink.calibrate.Curve`), given
    the base model's two mappings. ``smooth`` is the bending penalty (bigger = stiffer); None
    picks it by leave-one-out over the landmarks. ``weights`` (N,) and each curve's ``.weights``
    scale how much a point counts (2 = like two points there). Returns the field and a report."""
    px = np.asarray(px, dtype=np.float64).reshape(-1, 2)
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    field0 = CorrectionField.zeros(step_m)
    p0 = base_image_to_rink(px)
    okl = np.isfinite(p0).all(1)
    wl = np.ones(len(px)) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    p0c_list, wc_list, groups, n = [], [], [], 0
    for cv in curves:
        q = base_image_to_rink(np.asarray(cv.px, dtype=np.float64).reshape(-1, 2))
        cw = getattr(cv, "weights", None)
        cw = np.ones(len(q)) if cw is None else np.asarray(cw, dtype=np.float64)
        ok = np.isfinite(q).all(1)
        q, cw = q[ok], cw[ok]
        if len(q):
            p0c_list.append(q)
            wc_list.append(cw)
            groups.append((np.arange(n, n + len(q)), cv.polys))
            n += len(q)
    p0c = np.vstack(p0c_list) if p0c_list else np.zeros((0, 2))
    wc = np.concatenate(wc_list) if wc_list else np.zeros(0)
    prob = _Problem(
        B_l=field0.basis(p0[okl]), J_l=_px_per_m(base_rink_to_image, xy[okl]), r0_l=(p0 - xy)[okl],
        B_c=field0.basis(p0c), p0_c=p0c, J_c=_px_per_m(base_rink_to_image, p0c), groups=groups,
        R=_bending(*field0.shape), wt_l=wl[okl], wt_c=wc,
    )
    report: dict = {"step_m": step_m}
    n = len(prob.B_l)
    if smooth is None:
        scores = {}
        if n >= 5:
            for lam in SMOOTH_CANDIDATES:
                errs = []
                for j in range(n):
                    keep = np.arange(n) != j
                    f = _solve(prob, field0, lam, keep, iters=3)
                    errs.append(np.linalg.norm(p0[okl][j] + f(p0[okl][j:j + 1])[0] - xy[okl][j]))
                scores[lam] = float(np.sqrt(np.mean(np.square(errs))))
            smooth = min(scores, key=scores.get)
        else:
            smooth = SMOOTH_CANDIDATES[-1]
        report["loo_by_smooth"] = {f"{k:g}": round(v, 3) for k, v in scores.items()}
    report["smooth"] = float(smooth)
    fld = _solve(prob, field0, float(smooth))
    report.update(fld.magnitude())
    return fld, report
