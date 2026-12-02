"""NHL rink template: dimensions, named landmarks, and painted markings.

All public values are in meters (see :mod:`rink` for the coordinate frame). Dimensions follow the
NHL rulebook, which is written in feet, so they are defined in feet here and converted once.

Landmarks are points a person (or a detector) can find in a frame: faceoff dots, where the
center/blue/goal lines meet the boards, where the end-zone hash marks touch their circles, goal
posts, and the corners of the goalie trapezoid. Their ids encode the position relative to the
main camera: ``L``/``R`` for ``x < 0`` / ``x > 0`` and ``near``/``far`` for ``y < 0`` / ``y > 0``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

FT = 0.3048  # meters per foot
INCH = FT / 12

# --- NHL dimensions (feet) -----------------------------------------------------------------
LENGTH_FT = 200.0
WIDTH_FT = 85.0
CORNER_R_FT = 28.0
GOAL_LINE_FT = 89.0          # center ice -> goal line (11 ft from the end boards)
BLUE_LINE_FT = 25.0          # center ice -> blue line (75 ft from the end boards)
CIRCLE_R_FT = 15.0           # faceoff circles
DOT_Y_FT = 22.0              # faceoff dots are 44 ft apart across the rink
NZ_DOT_X_FT = 20.0           # neutral-zone dots: 5 ft from the blue line
END_DOT_X_FT = GOAL_LINE_FT - 20.0  # end-zone dots: 20 ft from the goal line
HASH_X_FT = 2.875            # hash-mark centers: 5 ft 7 in between inside edges, 2 in wide
HASH_LEN_FT = 2.0
POST_Y_FT = 3.0              # goal is 6 ft wide
GOAL_DEPTH_FT = 40 / 12
CREASE_R_FT = 6.0
CREASE_HALF_W_FT = 4.0
TRAP_GOAL_Y_FT = 11.0        # trapezoid: 22 ft wide at the goal line ...
TRAP_END_Y_FT = 14.0         # ... and 28 ft wide at the end boards

# --- Same, in meters -----------------------------------------------------------------------
LENGTH = LENGTH_FT * FT      # 60.96
WIDTH = WIDTH_FT * FT        # 25.908
HALF_L = LENGTH / 2
HALF_W = WIDTH / 2
CORNER_R = CORNER_R_FT * FT

# Line widths (m), for drawing.
WIDE_LINE = 12 * INCH        # center and blue lines
THIN_LINE = 2 * INCH         # goal lines, circles, hash marks, crease


def boards_y(x: float) -> float:
    """|y| of the boards at length position ``x`` (meters); the rounded corners included."""
    ax = abs(x)
    if ax > HALF_L:
        raise ValueError(f"x={x} is outside the rink")
    cx = HALF_L - CORNER_R
    if ax <= cx:
        return HALF_W
    return (HALF_W - CORNER_R) + math.sqrt(CORNER_R**2 - (ax - cx) ** 2)


def boards_x(y: float) -> float:
    """|x| of the end boards at width position ``y`` (meters)."""
    ay = abs(y)
    if ay > HALF_W:
        raise ValueError(f"y={y} is outside the rink")
    cy = HALF_W - CORNER_R
    if ay <= cy:
        return HALF_L
    return (HALF_L - CORNER_R) + math.sqrt(CORNER_R**2 - (ay - cy) ** 2)


@dataclass(frozen=True)
class Landmark:
    id: str
    x: float  # meters
    y: float
    kind: str  # "dot", "line_boards", "hash", "post", "trapezoid"
    color: str  # which painted marking it sits on: "red", "blue", "boards"

    @property
    def xy(self) -> tuple[float, float]:
        return (self.x, self.y)


def _side(v: float, neg: str, pos: str) -> str:
    return neg if v < 0 else pos


def _build_landmarks() -> list[Landmark]:
    lm: list[Landmark] = [Landmark("center_dot", 0.0, 0.0, "dot", "blue")]
    for sx in (-1, 1):
        for sy in (-1, 1):
            tag = f"{_side(sx, 'L', 'R')}_{_side(sy, 'near', 'far')}"
            lm.append(Landmark(f"nz_dot_{tag}", sx * NZ_DOT_X_FT * FT, sy * DOT_Y_FT * FT, "dot", "red"))
            lm.append(Landmark(f"end_dot_{tag}", sx * END_DOT_X_FT * FT, sy * DOT_Y_FT * FT, "dot", "red"))
            # Hash marks meet each end-zone circle at four points: toward the boards ("out") and
            # toward the middle ("in"), each on the goal side ("g") and the center side ("c").
            dy = math.sqrt(CIRCLE_R_FT**2 - HASH_X_FT**2)
            for hx, hname in ((+1, "g"), (-1, "c")):  # +1 = toward the goal line (in |x|)
                for hy, vname in ((+1, "out"), (-1, "in")):  # +1 = toward the boards (in |y|)
                    x = sx * (END_DOT_X_FT + hx * HASH_X_FT) * FT
                    y = sy * (DOT_Y_FT + hy * dy) * FT
                    lm.append(Landmark(f"hash_{tag}_{vname}_{hname}", x, y, "hash", "red"))
            lm.append(Landmark(f"post_{tag}", sx * GOAL_LINE_FT * FT, sy * POST_Y_FT * FT, "post", "red"))
            lm.append(Landmark(f"trap_goal_{tag}", sx * GOAL_LINE_FT * FT, sy * TRAP_GOAL_Y_FT * FT, "trapezoid", "red"))
            lm.append(Landmark(f"trap_end_{tag}", sx * HALF_L, sy * TRAP_END_Y_FT * FT, "trapezoid", "red"))
    for sy in (-1, 1):
        side = _side(sy, "near", "far")
        lm.append(Landmark(f"center_line_{side}", 0.0, sy * HALF_W, "line_boards", "red"))
        for sx in (-1, 1):
            lr = _side(sx, "L", "R")
            bx = sx * BLUE_LINE_FT * FT
            lm.append(Landmark(f"blue_line_{lr}_{side}", bx, sy * boards_y(bx), "line_boards", "blue"))
            gx = sx * GOAL_LINE_FT * FT
            lm.append(Landmark(f"goal_line_{lr}_{side}", gx, sy * boards_y(gx), "line_boards", "red"))
    return lm


LANDMARKS: list[Landmark] = _build_landmarks()
LANDMARKS_BY_ID: dict[str, Landmark] = {l.id: l for l in LANDMARKS}


def landmark_xy(ids) -> np.ndarray:
    """(N, 2) rink coordinates for the given landmark ids (KeyError on an unknown id)."""
    return np.array([LANDMARKS_BY_ID[i].xy for i in ids], dtype=np.float64)


# --- Painted markings, as polylines --------------------------------------------------------
@dataclass
class Marking:
    """One painted feature. ``polylines`` are (N, 2) arrays in meters; ``closed`` joins the ends;
    ``filled`` is for dots."""

    id: str
    color: str  # "red", "blue", "boards", "crease"
    width: float  # painted width (m)
    polylines: list[np.ndarray] = field(default_factory=list)
    closed: bool = False
    filled: bool = False


def _arc(cx: float, cy: float, r: float, a0: float, a1: float, n: int) -> np.ndarray:
    t = np.linspace(a0, a1, n)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1)


def boards_outline(n_per_corner: int = 24) -> np.ndarray:
    """Closed outline of the boards (counter-clockwise), (N, 2) meters."""
    cx, cy = HALF_L - CORNER_R, HALF_W - CORNER_R
    parts = [
        _arc(cx, cy, CORNER_R, 0, math.pi / 2, n_per_corner),
        _arc(-cx, cy, CORNER_R, math.pi / 2, math.pi, n_per_corner),
        _arc(-cx, -cy, CORNER_R, math.pi, 1.5 * math.pi, n_per_corner),
        _arc(cx, -cy, CORNER_R, 1.5 * math.pi, 2 * math.pi, n_per_corner),
    ]
    return np.concatenate(parts, axis=0)


def _vline(x: float) -> np.ndarray:
    y = boards_y(x)
    return np.array([[x, -y], [x, y]])


def _build_markings() -> list[Marking]:
    m: list[Marking] = [Marking("boards", "boards", THIN_LINE, [boards_outline()], closed=True)]
    m.append(Marking("center_line", "red", WIDE_LINE, [_vline(0.0)]))
    for sx in (-1, 1):
        lr = _side(sx, "L", "R")
        m.append(Marking(f"blue_line_{lr}", "blue", WIDE_LINE, [_vline(sx * BLUE_LINE_FT * FT)]))
        m.append(Marking(f"goal_line_{lr}", "red", THIN_LINE, [_vline(sx * GOAL_LINE_FT * FT)]))
    m.append(Marking("center_circle", "blue", THIN_LINE, [_arc(0, 0, CIRCLE_R_FT * FT, 0, 2 * math.pi, 96)], closed=True))
    m.append(Marking("center_dot", "blue", THIN_LINE, [_arc(0, 0, 0.5 * FT, 0, 2 * math.pi, 16)], closed=True, filled=True))
    for sx in (-1, 1):
        for sy in (-1, 1):
            tag = f"{_side(sx, 'L', 'R')}_{_side(sy, 'near', 'far')}"
            ex, ey = sx * END_DOT_X_FT * FT, sy * DOT_Y_FT * FT
            m.append(Marking(f"end_circle_{tag}", "red", THIN_LINE, [_arc(ex, ey, CIRCLE_R_FT * FT, 0, 2 * math.pi, 96)], closed=True))
            m.append(Marking(f"end_dot_{tag}", "red", THIN_LINE, [_arc(ex, ey, 1.0 * FT, 0, 2 * math.pi, 16)], closed=True, filled=True))
            nx = sx * NZ_DOT_X_FT * FT
            m.append(Marking(f"nz_dot_{tag}", "red", THIN_LINE, [_arc(nx, ey, 1.0 * FT, 0, 2 * math.pi, 16)], closed=True, filled=True))
            hashes = []
            dy = math.sqrt(CIRCLE_R_FT**2 - HASH_X_FT**2)
            for hx in (-1, 1):
                for hy in (-1, 1):
                    x = ex + sx * hx * HASH_X_FT * FT
                    y0 = sy * (DOT_Y_FT + hy * dy) * FT
                    y1 = y0 + sy * hy * HASH_LEN_FT * FT
                    hashes.append(np.array([[x, y0], [x, y1]]))
            m.append(Marking(f"hashes_{tag}", "red", THIN_LINE, hashes))
    for sx in (-1, 1):
        lr = _side(sx, "L", "R")
        gx = sx * GOAL_LINE_FT * FT
        # Crease: straight sides 4 ft off center, closed by a 6 ft arc centered on the goal line.
        a = math.asin(CREASE_HALF_W_FT / CREASE_R_FT)
        arc = _arc(gx, 0, CREASE_R_FT * FT, math.pi - a, math.pi + a, 24) if sx > 0 else _arc(gx, 0, CREASE_R_FT * FT, a, -a, 24)
        crease = np.concatenate([[[gx, CREASE_HALF_W_FT * FT]], arc, [[gx, -CREASE_HALF_W_FT * FT]]])
        m.append(Marking(f"crease_{lr}", "crease", THIN_LINE, [crease]))
        ty0, ty1 = TRAP_GOAL_Y_FT * FT, TRAP_END_Y_FT * FT
        ex = sx * HALF_L
        m.append(Marking(f"trapezoid_{lr}", "red", THIN_LINE, [np.array([[gx, ty0], [ex, ty1]]), np.array([[gx, -ty0], [ex, -ty1]])]))
        d = sx * GOAL_DEPTH_FT * FT
        py = POST_Y_FT * FT
        m.append(Marking(f"goal_{lr}", "red", THIN_LINE, [np.array([[gx, py], [gx + d, py], [gx + d, -py], [gx, -py]])]))
    return m


MARKINGS: list[Marking] = _build_markings()


def on_ice(xy, margin: float = 0.0) -> np.ndarray:
    """Boolean mask: which rink points (N, 2) lie inside the boards, shrunk by ``margin`` meters
    (a negative margin grows it). NaN points are off the ice."""
    p = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    ax, ay = np.abs(p[:, 0]), np.abs(p[:, 1])
    hl, hw, r = HALF_L - margin, HALF_W - margin, CORNER_R - margin
    inside = (ax <= hl) & (ay <= hw)
    cx, cy = HALF_L - CORNER_R, HALF_W - CORNER_R
    in_corner_box = (ax > cx) & (ay > cy)
    corner_ok = (ax - cx) ** 2 + (ay - cy) ** 2 <= max(r, 0.0) ** 2
    inside &= ~in_corner_box | corner_ok
    return inside & np.isfinite(p).all(axis=1)
