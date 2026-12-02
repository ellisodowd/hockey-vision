"""Local web server for the rink calibration page (``hv-rink verify``). Standard library only;
binds to localhost.

Routes::

    GET  /              the verification page (static/verify.html)
    GET  /frame.jpg     the camera frame being calibrated
    GET  /api/state     image size, rink template (landmarks + markings, meters), saved points
    POST /api/fit       {"points": {id: [x, y]}, "curves": {marking: [[x, y] or [x, y, w]]},
                         "weights": {id: w}, "curve_weight", "distortion", "warp", "warp_smooth", "loo"}
                        -> fit result (see fit())
    POST /api/save      same body -> writes the calibration JSON
    GET  /api/calibrations          saved calibrations next to the output (name, source, size, accuracy)
    POST /api/load      {"name"} -> that calibration's points and settings, for the page to adjust

Every fit also writes the points to ``<out>.points.json`` so work survives closing the page.
"""
from __future__ import annotations

import json
import math
import threading
import traceback
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote

import cv2
import numpy as np

from . import geometry
from .calibrate import DISTORTION_MODELS, RinkCalibration, calibrate, enough_points, min_points
from .draw import densify

STATIC = Path(__file__).parent / "static"
GRID_STEP_M = 5.0


def _nan_to_none(a: np.ndarray, ndigits: int = 2) -> list:
    """(N, 2) array -> list of [x, y] or None (for points the camera can't see)."""
    return [None if not np.isfinite(p).all() else [round(float(p[0]), ndigits), round(float(p[1]), ndigits)] for p in a]


def grid_lines(step: float = GRID_STEP_M) -> list[np.ndarray]:
    """A rink-aligned grid every ``step`` meters, clipped to the boards."""
    lines = []
    for x in np.arange(-math.floor(geometry.HALF_L / step) * step, geometry.HALF_L, step):
        y = geometry.boards_y(x)
        lines.append(np.array([[x, -y], [x, y]]))
    for y in np.arange(-math.floor(geometry.HALF_W / step) * step, geometry.HALF_W, step):
        x = geometry.boards_x(y)
        lines.append(np.array([[-x, y], [x, y]]))
    return lines


MARKING_IDS = {m.id for m in geometry.MARKINGS}
# Markings that get drag handles on the page, and how far apart (m) along them.
HANDLE_STEP_M = {"center_circle": 2.4, "end_circle": 2.4, "blue_line": 2.0, "center_line": 2.0,
                 "goal_line": 1.5, "boards": 3.0}


def handle_points() -> list[tuple[str, np.ndarray]]:
    """Evenly spaced rink points along the main markings: (marking id, (K, 2) meters)."""
    out = []
    for m in geometry.MARKINGS:
        step = next((v for k, v in HANDLE_STEP_M.items() if m.id.startswith(k)), None)
        if step is None:
            continue
        pts = []
        for pl in m.polylines:
            pl = np.vstack([pl, pl[:1]]) if m.closed else pl
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pl, axis=0), axis=1))]
            n = max(2, int(round(d[-1] / step)) + (0 if m.closed else 1))
            t = np.linspace(0, d[-1], n, endpoint=not m.closed)
            pts.append(np.c_[np.interp(t, d, pl[:, 0]), np.interp(t, d, pl[:, 1])])
        out.append((m.id, np.vstack(pts)))
    return out


HANDLES = handle_points()


def _curve_result(cal: RinkCalibration) -> dict[str, list[dict]]:
    """Per marking, each point's distance (px) to the marking as the model draws it, in click order."""
    out: dict[str, list[dict]] = {}
    for c in cal.curve_points:
        out.setdefault(c.marking, []).append({"residual_px": round(c.residual_px, 2), "outlier": c.outlier})
    return out


def editable(cal: RinkCalibration) -> dict[str, Any]:
    """What the page edits, from a saved calibration: points, traced points (with their own
    weight when it isn't 1), landmark weights and fit settings."""
    curves: dict[str, list[list[float]]] = {}
    for c in cal.curve_points:
        curves.setdefault(c.marking, []).append(list(c.px) + ([c.weight] if c.weight != 1 else []))
    return {
        "points": {p.id: list(p.px) for p in cal.points},
        "curves": curves,
        "weights": {p.id: p.weight for p in cal.points if p.weight != 1},
        "curve_weight": cal.curve_weight,
        "distortion": cal.distortion,
        "warp": cal.model.warp is not None,
        "warp_smooth": (cal.warp_report or {}).get("smooth") if cal.model.warp is not None else None,
    }


class VerifyApp:
    def __init__(self, frame_bgr: np.ndarray, out_path: str | Path, source: Optional[dict] = None,
                 distortion: str = "k1k2") -> None:
        if frame_bgr is None or frame_bgr.ndim != 3:
            raise ValueError("need a color frame")
        self.h, self.w = frame_bgr.shape[:2]
        ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise ValueError("could not encode the frame")
        self.frame_jpg = buf.tobytes()
        self.out_path = Path(out_path)
        self.draft_path = self.out_path.with_suffix(".points.json")
        self.source = dict(source or {})
        self.distortion = distortion
        self.warp: dict[str, Any] = {"warp": False, "warp_smooth": None}
        self.weights: dict[str, float] = {}
        self.curve_weight = 1.0
        self.lock = threading.Lock()
        self.curves: dict[str, list[list[float]]] = {}
        self.points: dict[str, list[float]] = self._load_points()

    # ------------------------------------------------------------------ persistence
    def _load_points(self) -> dict[str, list[float]]:
        """Resume from the draft if there is one, else from a saved calibration, else empty."""
        try:
            if self.draft_path.is_file():
                d = json.loads(self.draft_path.read_text())
                self.distortion = d.get("distortion", self.distortion)
                self.warp = {"warp": bool(d.get("warp", False)), "warp_smooth": d.get("warp_smooth")}
                self.weights = {k: float(v) for k, v in d.get("weights", {}).items() if k in geometry.LANDMARKS_BY_ID}
                self.curve_weight = float(d.get("curve_weight", 1.0))
                self.curves = {k: [list(q) for q in v] for k, v in d.get("curves", {}).items() if k in MARKING_IDS}
                return {k: list(v) for k, v in d["points"].items() if k in geometry.LANDMARKS_BY_ID}
            if self.out_path.is_file():
                d = editable(RinkCalibration.load(self.out_path))
                self.distortion, self.curves, self.weights = d["distortion"], d["curves"], d["weights"]
                self.warp = {"warp": d["warp"], "warp_smooth": d["warp_smooth"]}
                self.curve_weight = d["curve_weight"]
                return d["points"]
        except (ValueError, KeyError, json.JSONDecodeError):
            pass
        return {}

    # ------------------------------------------------------------------ saved calibrations
    def list_calibrations(self) -> list[dict[str, Any]]:
        """Calibrations saved in the output's folder, newest first."""
        out = []
        for path in self.out_path.parent.glob("*.json"):
            if path.name.endswith(".points.json"):
                continue
            try:
                d = json.loads(path.read_text())
                if "model" not in d or "points" not in d:
                    continue
            except (ValueError, OSError):
                continue
            st, meta = d.get("stats", {}), d.get("meta", {})
            size = d["model"].get("image_size")
            out.append({
                "name": path.name,
                "current": path.resolve() == self.out_path.resolve(),
                "source": meta.get("video") or meta.get("image") or "",
                "time_s": meta.get("time_s"),
                "saved": meta.get("saved_at") or d.get("created"),
                "image_size": size,
                "same_size": list(size or []) == [self.w, self.h],
                "n_points": st.get("n_points", len(d["points"])),
                "n_curve_points": st.get("n_curve_points", len(d.get("curve_points", []))),
                "loo_rms_m": st.get("loo_rms_m"),
                "distortion": d.get("distortion"),
                "warp": bool(d["model"].get("warp")),
            })
        return sorted(out, key=lambda c: c["saved"] or "", reverse=True)

    def load_calibration(self, body: dict[str, Any]) -> dict[str, Any]:
        """Points and settings of a saved calibration (only from the output's folder). The page
        takes them as a starting point; nothing changes on disk until the next fit or save."""
        name = body.get("name")
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".json")                 or name.endswith(".points.json"):
            raise ValueError("name must be a calibration file name from /api/calibrations")
        path = self.out_path.parent / name
        if not path.is_file():
            raise ValueError(f"no saved calibration {name!r}")
        cal = RinkCalibration.load(path)
        d = editable(cal)
        d["name"] = name
        d["image_size"] = list(cal.model.image_size)
        d["same_size"] = d["image_size"] == [self.w, self.h]
        return d

    def _write_draft(self) -> None:
        self.draft_path.parent.mkdir(parents=True, exist_ok=True)
        self.draft_path.write_text(json.dumps(
            {"distortion": self.distortion, **self.warp, "points": self.points, "curves": self.curves,
             "weights": self.weights, "curve_weight": self.curve_weight}, indent=1))

    # ------------------------------------------------------------------ api
    def state(self) -> dict[str, Any]:
        return {
            "image_size": [self.w, self.h],
            "rink": {"half_l": geometry.HALF_L, "half_w": geometry.HALF_W},
            "landmarks": [
                {"id": l.id, "n": i + 1, "x": l.x, "y": l.y, "kind": l.kind, "color": l.color}
                for i, l in enumerate(geometry.LANDMARKS)
            ],
            "markings": [
                {"id": m.id, "color": m.color, "width": m.width, "closed": m.closed, "filled": m.filled,
                 "polylines": [np.round(p, 3).tolist() for p in m.polylines]}
                for m in geometry.MARKINGS
            ],
            "grid": [np.round(p, 3).tolist() for p in grid_lines()],
            "points": self.points,
            "curves": self.curves,
            "distortion": self.distortion,
            "distortions": list(DISTORTION_MODELS),
            **self.warp,
            "weights": self.weights,
            "curve_weight": self.curve_weight,
            "out_path": str(self.out_path),
            "saved": self.out_path.is_file(),
            "source": self.source,
        }

    def _parse(self, body: dict[str, Any]) -> tuple[dict[str, list[float]], dict[str, list[list[float]]], str, dict]:
        """-> points, curves, distortion, and the keyword options for calibrate() (warp, weights)."""
        pts = body.get("points", {})
        if not isinstance(pts, dict):
            raise ValueError("points must be an object")
        clean = {}
        for k, v in pts.items():
            if k not in geometry.LANDMARKS_BY_ID:
                raise ValueError(f"unknown landmark {k!r}")
            if not (isinstance(v, (list, tuple)) and len(v) == 2):
                raise ValueError(f"point {k!r} must be [x, y]")
            clean[k] = [float(v[0]), float(v[1])]
        curves = body.get("curves", {}) or {}
        if not isinstance(curves, dict):
            raise ValueError("curves must be an object")
        clean_c = {}
        for k, v in curves.items():
            if k not in MARKING_IDS:
                raise ValueError(f"unknown marking {k!r}")
            if not isinstance(v, list) or not all(isinstance(q, (list, tuple)) and len(q) in (2, 3) for q in v):
                raise ValueError(f"curve {k!r} must be a list of [x, y] or [x, y, weight]")
            if v:
                clean_c[k] = [[float(c) for c in q] for q in v]
        dist = body.get("distortion", self.distortion)
        if dist not in DISTORTION_MODELS:
            raise ValueError(f"distortion must be one of {list(DISTORTION_MODELS)}")
        smooth = body.get("warp_smooth")
        if smooth is not None and not (isinstance(smooth, (int, float)) and smooth > 0):
            raise ValueError("warp_smooth must be a positive number or null")
        weights = body.get("weights", {}) or {}
        if not isinstance(weights, dict):
            raise ValueError("weights must be an object")
        weights = {k: float(v) for k, v in weights.items() if k in clean}
        cw = float(body.get("curve_weight", 1.0))
        if any(w <= 0 for w in weights.values()) or cw <= 0 or any(len(q) == 3 and q[2] <= 0 for v in clean_c.values() for q in v):
            raise ValueError("weights must be positive")
        opts = {"warp": bool(body.get("warp", False)), "warp_smooth": None if smooth is None else float(smooth),
                "weights": weights, "curve_weight": cw}
        return clean, clean_c, dist, opts

    def _remember(self, pts, curves, dist, opts) -> None:
        self.points, self.curves, self.distortion = pts, curves, dist
        self.warp = {"warp": opts["warp"], "warp_smooth": opts["warp_smooth"]}
        self.weights, self.curve_weight = opts["weights"], opts["curve_weight"]

    def fit(self, body: dict[str, Any]) -> dict[str, Any]:
        """Fit the points and return what the page draws: per-point errors, where the model puts
        every landmark, and the rink markings and grid as seen through the model (pixels)."""
        pts, curves, dist, opts = self._parse(body)
        with self.lock:
            self._remember(pts, curves, dist, opts)
            self._write_draft()
        n_k = DISTORTION_MODELS[dist]
        need = min_points(n_k, n_k > 0, False)
        n_curve = 0 if opts["warp"] else sum(map(len, curves.values()))  # with the warp, the lens sees landmarks only
        if not enough_points(len(pts), n_curve, n_k, n_k > 0, False):
            return {"ok": False, "need": need, "have": len(pts),
                    "message": f"{need - len(pts)} more landmark(s) needed for the {dist!r} model"}
        try:
            cal = calibrate(pts, (self.w, self.h), distortion=dist, leave_one_out=bool(body.get("loo")),
                            curve_points=curves, **opts)
        except (ValueError, np.linalg.LinAlgError) as e:
            return {"ok": False, "need": need, "have": len(pts), "message": f"fit failed: {e}"}
        return self._result(cal)

    def _result(self, cal: RinkCalibration) -> dict[str, Any]:
        model = cal.model
        all_xy = geometry.landmark_xy([l.id for l in geometry.LANDMARKS])
        pred = _nan_to_none(model.rink_to_image(all_xy), 1)
        overlay = []
        for m in geometry.MARKINGS:
            lines = []
            for pl in m.polylines:
                closed = m.closed and not m.filled
                dense = densify(np.vstack([pl, pl[:1]]) if closed else pl, 0.25)
                lines.append(_nan_to_none(model.rink_to_image(dense), 1))
            overlay.append({"id": m.id, "color": m.color, "filled": m.filled, "polylines": lines})
        grid = [_nan_to_none(model.rink_to_image(densify(g, 0.5)), 1) for g in grid_lines()]
        handles = []
        for mid, xy in HANDLES:
            for p in _nan_to_none(model.rink_to_image(xy), 1):
                if p is not None and 0 <= p[0] <= self.w and 0 <= p[1] <= self.h:
                    handles.append({"marking": mid, "px": p})
        return {
            "ok": True,
            "stats": cal.stats,
            "points": {
                p.id: {"residual_px": round(p.residual_px, 2), "residual_m": round(p.residual_m, 3),
                       "loo_m": None if p.loo_m is None else round(p.loo_m, 3), "outlier": p.outlier}
                for p in cal.points
            },
            "predicted": {l.id: pred[i] for i, l in enumerate(geometry.LANDMARKS)},
            "curves": _curve_result(cal),
            "overlay": overlay,
            "grid": grid,
            "handles": handles,
            "model": {"k": list(model.k), "cx": model.cx, "cy": model.cy},
        }

    def save(self, body: dict[str, Any]) -> dict[str, Any]:
        pts, curves, dist, opts = self._parse(body)
        cal = calibrate(pts, (self.w, self.h), distortion=dist, leave_one_out=True, curve_points=curves, **opts,
                        meta={**self.source, "saved_by": "hv-rink verify",
                              "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        with self.lock:
            self._remember(pts, curves, dist, opts)
            cal.save(self.out_path)
            self._write_draft()
        return {"path": str(self.out_path), "stats": cal.stats}


def make_handler(app: VerifyApp):
    class Handler(BaseHTTPRequestHandler):
        server_version = "hv-rink"

        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

        def _send(self, data: bytes, ctype: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, obj: Any, status: int = 200) -> None:
            self._send(json.dumps(obj).encode(), "application/json", status)

        def _body(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("request body must be a JSON object")
            return body

        def do_GET(self):
            path = unquote(self.path.split("?", 1)[0])
            if path in ("/", "/index.html", "/verify"):
                return self._send((STATIC / "verify.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/frame.jpg":
                return self._send(app.frame_jpg, "image/jpeg")
            if path == "/api/state":
                return self._json(app.state())
            if path == "/api/calibrations":
                return self._json(app.list_calibrations())
            return self._json({"error": "not found"}, 404)

        def do_POST(self):
            path = unquote(self.path.split("?", 1)[0])
            try:
                if path == "/api/fit":
                    return self._json(app.fit(self._body()))
                if path == "/api/save":
                    return self._json(app.save(self._body()))
                if path == "/api/load":
                    return self._json(app.load_calibration(self._body()))
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                return self._json({"error": str(e)}, 400)
            except Exception as e:  # noqa: BLE001 - report, don't kill the server
                traceback.print_exc()
                return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
            return self._json({"error": "not found"}, 404)

    return Handler


def make_server(app: VerifyApp, host: str = "127.0.0.1", port: int = 8770) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    httpd.daemon_threads = True
    httpd.app = app  # type: ignore[attr-defined]
    return httpd


__all__ = ["VerifyApp", "make_server", "grid_lines"]
