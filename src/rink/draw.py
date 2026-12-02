"""Draw the NHL rink top-down, and the fitted rink template over a camera frame."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import cv2
import numpy as np

from . import geometry
from .calibrate import CameraModel

# BGR, one per marking color. Used by both views so a marking looks the same in each.
COLORS = {
    "red": (40, 40, 210),
    "blue": (200, 90, 20),
    "boards": (40, 40, 40),
    "crease": (40, 40, 210),
}
CREASE_FILL = (235, 200, 150)
ICE = (250, 248, 244)


@dataclass
class RinkCanvas:
    """Maps rink meters to pixels of a top-down image. +y (the far side) is drawn at the top, so
    the diagram reads the same way as the camera view."""

    px_per_m: float = 12.0
    margin_m: float = 1.5

    @property
    def size(self) -> tuple[int, int]:
        w = int(round((geometry.LENGTH + 2 * self.margin_m) * self.px_per_m))
        h = int(round((geometry.WIDTH + 2 * self.margin_m) * self.px_per_m))
        return w, h

    def to_px(self, xy) -> np.ndarray:
        p = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        u = (p[:, 0] + geometry.HALF_L + self.margin_m) * self.px_per_m
        v = (geometry.HALF_W + self.margin_m - p[:, 1]) * self.px_per_m
        return np.stack([u, v], axis=1)

    def to_rink(self, uv) -> np.ndarray:
        q = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        x = q[:, 0] / self.px_per_m - geometry.HALF_L - self.margin_m
        y = geometry.HALF_W + self.margin_m - q[:, 1] / self.px_per_m
        return np.stack([x, y], axis=1)


def _poly(img, pts: np.ndarray, color, thickness: int, closed: bool, filled: bool, shift: int = 4) -> None:
    ok = np.isfinite(pts).all(axis=1)
    # Split at NaNs (parts of a marking the camera can't see) and draw each visible run.
    runs, cur = [], []
    for p, good in zip(pts, ok):
        if good:
            cur.append(p)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    closed = closed and bool(ok.all())
    for run in runs:
        a = np.round(np.array(run) * (1 << shift)).astype(np.int32).reshape(-1, 1, 2)
        if filled and closed:
            cv2.fillPoly(img, [a], color, cv2.LINE_AA, shift)
        else:
            cv2.polylines(img, [a], closed, color, thickness, cv2.LINE_AA, shift)


def render_rink(
    canvas: Optional[RinkCanvas] = None,
    landmarks: bool = True,
    labels: bool = False,
    highlight: Iterable[str] = (),
) -> np.ndarray:
    """Top-down NHL rink as a BGR image. ``landmarks`` marks each landmark; ``labels`` writes its
    id; ids in ``highlight`` are drawn larger, in yellow."""
    c = canvas or RinkCanvas()
    w, h = c.size
    img = np.full((h, w, 3), 255, np.uint8)
    _poly(img, c.to_px(geometry.boards_outline()), ICE, 1, True, True)
    for m in geometry.MARKINGS:
        if m.id.startswith("crease"):
            _poly(img, c.to_px(m.polylines[0]), CREASE_FILL, 1, True, True)
    for m in geometry.MARKINGS:
        t = max(1, int(round(m.width * c.px_per_m)))
        for pl in m.polylines:
            _poly(img, c.to_px(pl), COLORS[m.color], t, m.closed, m.filled)
    if landmarks:
        hl = set(highlight)
        for lm in geometry.LANDMARKS:
            u, v = c.to_px([lm.xy])[0]
            big = lm.id in hl
            cv2.circle(img, (int(round(u)), int(round(v))), 6 if big else 3,
                       (0, 215, 255) if big else (0, 160, 0), -1 if big else 1, cv2.LINE_AA)
            if labels:
                cv2.putText(img, lm.id, (int(u) + 4, int(v) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                            0.3 * c.px_per_m / 12, (60, 60, 60), 1, cv2.LINE_AA)
    return img


def _densify(pl: np.ndarray, step_m: float) -> np.ndarray:
    """Resample a polyline so straight segments bend correctly once distorted."""
    out = [pl[0]]
    for a, b in zip(pl[:-1], pl[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step_m)))
        t = np.linspace(0, 1, n + 1)[1:, None]
        out.extend(a + t * (b - a))
    return np.array(out)


def overlay_template(
    frame: np.ndarray,
    model: CameraModel,
    thickness: int = 2,
    points: Optional[dict] = None,
    alpha: float = 0.85,
) -> np.ndarray:
    """Draw the rink markings, as the fitted model sees them, over ``frame``. With ``points``
    (``{landmark_id: (x_px, y_px)}``, e.g. the clicked ones), also draw each clicked point and an
    arrow to where the model puts that landmark: short arrows mean a good fit."""
    over = frame.copy()
    for m in geometry.MARKINGS:
        for pl in m.polylines:
            closed = m.closed and not m.filled
            dense = _densify(np.vstack([pl, pl[:1]]) if closed else pl, 0.25)
            _poly(over, model.rink_to_image(dense), COLORS[m.color], thickness, False, False)
    img = cv2.addWeighted(over, alpha, frame, 1 - alpha, 0)
    if points:
        ids = list(points)
        px = np.array([points[i] for i in ids], dtype=np.float64)
        pred = model.rink_to_image(geometry.landmark_xy(ids))
        r = max(3, thickness * 2)
        for (x, y), (qx, qy) in zip(px, pred):
            cv2.circle(img, (int(round(x)), int(round(y))), r, (0, 215, 255), -1, cv2.LINE_AA)
            if np.isfinite([qx, qy]).all():
                cv2.arrowedLine(img, (int(round(x)), int(round(y))), (int(round(qx)), int(round(qy))),
                                (255, 0, 255), max(1, thickness // 2), cv2.LINE_AA, tipLength=0.3)
    return img
