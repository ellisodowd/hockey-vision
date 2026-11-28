"""Local web server for the labeler. Standard library only; binds to localhost.

Routes::

    GET  /                       the labeling page (static/index.html)
    GET  /api/project            classes, games, frames with boxes, progress
    GET  /img/<frame_id>.jpg     a sampled frame
    GET  /video/<game>           the game video, with HTTP Range support so the page can seek
    PUT  /api/frames/<frame_id>  {"boxes": [...], "status": "todo" | "done"} -> saved frame
"""
from __future__ import annotations

import json
import mimetypes
import re
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote

from label.project import (
    CLASSES, FRAMES_DIR, TEAMS, VISIBILITY, LabelError, load_project, progress, save_project, update_frame,
)

STATIC = Path(__file__).parent / "static"
CHUNK = 1 << 20
_ID = r"([A-Za-z0-9_\-]+)"


class LabelApp:
    def __init__(self, project_dir: str | Path) -> None:
        self.dir = Path(project_dir)
        if not (self.dir / "project.json").exists():
            raise LabelError(f"no project.json in {self.dir}; add a video with `hv-label add` first")
        self.lock = threading.Lock()
        self.project = load_project(self.dir)

    def public_project(self) -> dict[str, Any]:
        p = self.project
        videos = {g: {k: v for k, v in info.items() if k != "path"} for g, info in p["videos"].items()}
        return {"classes": p["classes"], "teams": TEAMS, "visibility": VISIBILITY, "videos": videos,
                "frames": p["frames"], "progress": progress(p)}

    def save_frame(self, frame_id: str, body: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            fr = update_frame(self.project, frame_id, body.get("boxes", []), body.get("status", "todo"))
            save_project(self.dir, self.project)
            return {"frame": fr, "progress": progress(self.project)}


def make_handler(app: LabelApp):
    class Handler(BaseHTTPRequestHandler):
        server_version = "hv-label"

        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

        # -------------------------------------------------------------- helpers
        def _json(self, obj: Any, status: int = 200) -> None:
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _error(self, status: int, msg: str) -> None:
            self._json({"error": msg}, status)

        def _file(self, path: Path, ctype: Optional[str] = None) -> None:
            if not path.is_file():
                return self._error(404, "not found")
            size = path.stat().st_size
            ctype = ctype or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            start, end = 0, size - 1
            rng = self.headers.get("Range")
            if rng:
                m = re.match(r"bytes=(\d*)-(\d*)$", rng.strip())
                if not m or (m.group(1) == "" and m.group(2) == ""):
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                if m.group(1) == "":  # suffix range: last N bytes
                    start = max(0, size - int(m.group(2)))
                else:
                    start = int(m.group(1))
                    end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
                if start > end or start >= size:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            try:
                with path.open("rb") as f:
                    f.seek(start)
                    left = end - start + 1
                    while left > 0:
                        chunk = f.read(min(CHUNK, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the browser cancels range requests whenever it seeks

        # -------------------------------------------------------------- routes
        def do_GET(self):
            path = unquote(self.path.split("?", 1)[0])
            if path in ("/", "/index.html"):
                return self._file(STATIC / "index.html", "text/html; charset=utf-8")
            if path == "/api/project":
                with app.lock:
                    return self._json(app.public_project())
            m = re.fullmatch(rf"/img/{_ID}\.jpg", path)
            if m:
                return self._file(app.dir / FRAMES_DIR / f"{m.group(1)}.jpg", "image/jpeg")
            m = re.fullmatch(rf"/video/{_ID}", path)
            if m:
                info = app.project["videos"].get(m.group(1))
                if not info:
                    return self._error(404, "unknown game")
                return self._file(Path(info["path"]))
            self._error(404, "not found")

        def do_PUT(self):
            m = re.fullmatch(rf"/api/frames/{_ID}", unquote(self.path))
            if not m:
                return self._error(404, "not found")
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n) or b"{}")
                return self._json(app.save_frame(m.group(1), body))
            except (LabelError, json.JSONDecodeError) as e:
                return self._error(400, str(e))

    return Handler


def make_server(project_dir: str | Path, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    app = LabelApp(project_dir)
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    httpd.daemon_threads = True
    return httpd


__all__ = ["CLASSES", "LabelApp", "make_server"]
