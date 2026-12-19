"""Local web server for the labeler. Standard library only; binds to localhost.

Routes::

    GET  /                       the labeling page (static/index.html)
    GET  /api/project            classes, games, frames with boxes, progress
    GET  /api/videos             videos found under the data folder, with suggested game names
    GET  /api/models             detector checkpoints to pre-label / track with, and the defaults
    POST /api/games              {"video", "game", "n", "start", "end", "prelabel", "model"} -> {"job": id}
    GET  /api/jobs/<id>          progress of an add-game job
    GET  /api/rev                change counter; the page polls it to pick up labels from an AI agent

AI-agent routes (used by the MCP bridge, label/mcp_server.py)::

    GET  /api/ai/instructions                labeling rules + jersey descriptions, as text
    POST /api/ai/settings                    {"home", "away"} jersey descriptions
    GET  /api/ai/frames?game=&limit=         frames still needing labels
    GET  /api/ai/frames/<id>                 one frame's boxes (numbered) and size
    GET  /api/ai/frames/<id>/annotated.jpg   the frame with numbered boxes drawn on it
    GET  /api/ai/frames/<id>/crops.jpg?ids=  zoomed crops of boxes, for reading jersey numbers
    POST /api/ai/frames/<id>/labels          {"labels": [...], "model", "notes"} -> applied labels
    POST /api/export             {"out", "test_games", "val_games", "val_frac"} -> export summary

OCR crops (label/ocr.py; the review page is /ocr)::

    GET  /ocr                    the crop review page (static/ocr.html)
    GET  /api/ocr                crops (grouped by player), review summary, generation job state
    POST /api/ocr/generate       {"model", "window_s", "step", "ocr_model"} -> starts tracking crops in the
                                 background, then (if ocr_model) reads every crop's number with PARSeq
    PUT  /api/ocr/<crop_id>      {"label": "17" | "unknown" | null}
    POST /api/ocr/export         {"out", "test_games", "val_games", "val_frac", "include_unknown"}
    GET  /ocr/img/<crop_id>.jpg  one crop
    GET  /img/<frame_id>.jpg     a sampled frame
    GET  /video/<game>           the game video, with HTTP Range support so the page can seek
    PUT  /api/frames/<frame_id>  {"boxes": [...], "status": "todo" | "done"} -> saved frame
"""
from __future__ import annotations

import json
import mimetypes
import os
import re
import threading
import traceback
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import unquote

from label.models import DEFAULT_MODEL, list_models, list_ocr_models, resolve_model, resolve_ocr_model
from label.project import (
    CLASSES, FRAMES_DIR, TEAMS, VISIBILITY, LabelError, ai_agreement, load_project, parse_time, progress, save_project,
    update_frame,
)

STATIC = Path(__file__).parent / "static"
CHUNK = 1 << 20
_ID = r"([A-Za-z0-9_\-]+)"


def _default_detector_factory(width: int, model: str = DEFAULT_MODEL):
    from label.models import ProjectDetector

    return ProjectDetector(model, width=width, conf=0.25)


def _default_ocr_reader_factory(checkpoint: Optional[str]):
    from identify.ocr import PARSeqBackend

    return PARSeqBackend(checkpoint=checkpoint)


class Job:
    def __init__(self, game: str) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.game = game
        self.state = "queued"  # queued | loading | sampling | done | error
        self.done = 0
        self.total = 0
        self.message = ""
        self.result: Optional[dict] = None

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "game": self.game, "state": self.state, "done": self.done,
                "total": self.total, "message": self.message, "result": self.result}


ACTIVE = ("queued", "loading", "sampling")


class LabelApp:
    def __init__(
        self,
        project_dir: str | Path,
        *,
        data_dir: str | Path = "data",
        root: str | Path = ".",
        detector_factory: Callable[[int], Any] = _default_detector_factory,
        ocr_detector_factory: Optional[Callable[[int], Any]] = None,
        ocr_reader_factory: Callable[[Optional[str]], Any] = _default_ocr_reader_factory,
        prelabel_model: Optional[str] = None,
    ) -> None:
        self.dir = Path(project_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.data_dir = Path(data_dir).resolve()
        self.root = Path(root).resolve()
        self.lock = threading.Lock()
        self.project = load_project(self.dir)
        self.jobs: dict[str, Job] = {}
        self.job_lock = threading.Lock()  # one add-game job at a time (it uses the GPU)
        from label.sample import default_prelabel_model

        self.prelabel_model = prelabel_model or default_prelabel_model(self.root)
        self.detector_factory = detector_factory
        self._detectors: dict[tuple[str, int], Any] = {}
        self._probe_cache: dict[tuple[str, float], dict] = {}
        self.rev = 0  # bumped on every saved change, so open pages can notice an agent's edits
        from label.ai import AgentAPI

        self.ai = AgentAPI(self)
        self.ocr_detector_factory = ocr_detector_factory
        self.ocr_reader_factory = ocr_reader_factory
        self._readers: dict[str, Any] = {}
        self.ocr_lock = threading.Lock()
        self.ocr_job: dict[str, Any] = {"state": "idle", "done": 0, "total": 0, "message": ""}
        self._ocr: Optional[dict[str, Any]] = None

    # ------------------------------------------------------------------ project
    def public_project(self) -> dict[str, Any]:
        p = self.project
        videos = {g: {k: v for k, v in info.items() if k != "path"} for g, info in p["videos"].items()}
        return {"classes": p["classes"], "teams": TEAMS, "visibility": VISIBILITY, "videos": videos,
                "frames": p["frames"], "progress": progress(p), "project_dir": str(self.dir),
                "busy": any(j.state in ACTIVE for j in self.jobs.values()),
                "ai": ai_agreement(p), "rev": self.rev, "prelabel_model": self.prelabel_model}

    def save_frame(self, frame_id: str, body: dict[str, Any], labeler: Optional[str] = None) -> dict[str, Any]:
        """labeler: the signed-in email from Cloudflare Access when hosted, else the name typed in the page."""
        name = (labeler or str(body.get("labeler") or "")).strip()[:80] or None
        with self.lock:
            fr = update_frame(self.project, frame_id, body.get("boxes", []), body.get("status", "todo"), name)
            save_project(self.dir, self.project)
            self.rev += 1
            return {"frame": fr, "progress": progress(self.project), "rev": self.rev}

    # ------------------------------------------------------------------ videos
    def videos(self) -> list[dict[str, Any]]:
        from label.sample import list_videos, probe_video, suggest_game_name

        by_path = {info["path"]: (g, info) for g, info in self.project["videos"].items()}
        counts: dict[str, int] = {}
        for fr in self.project["frames"]:
            counts[fr["video"]] = counts.get(fr["video"], 0) + 1
        out = []
        for p in list_videos(self.data_dir):
            key = (str(p), p.stat().st_mtime)
            if key not in self._probe_cache:
                try:
                    self._probe_cache[key] = probe_video(p)
                except Exception as e:  # unreadable file: show it, but disabled
                    self._probe_cache[key] = {"error": str(e)}
            game, _ = by_path.get(str(p), (None, None))
            out.append({"path": str(p), "name": p.name, "rel": str(p.relative_to(self.data_dir)),
                        "size_mb": round(p.stat().st_size / 1e6), **self._probe_cache[key],
                        "suggested_game": game or suggest_game_name(p), "game": game,
                        "frames_in_project": counts.get(game, 0) if game else 0})
        return out

    def _resolve_video(self, path: str) -> Path:
        p = Path(path).resolve()
        if p.parent != self.data_dir and self.data_dir not in p.parents:
            raise LabelError("video must be inside the data folder")
        if not p.is_file():
            raise LabelError(f"video not found: {path}")
        return p

    # ------------------------------------------------------------------ add game
    def start_add_game(self, body: dict[str, Any]) -> Job:
        from label.sample import check_game_name

        video = self._resolve_video(str(body.get("video", "")))
        game = str(body.get("game", "")).strip()
        check_game_name(game)
        prev = self.project["videos"].get(game)
        if prev and prev["path"] != str(video):
            raise LabelError(f"game name {game!r} is already used for {Path(prev['path']).name}; pick another name")
        try:
            n = int(body.get("n", 200))
            start_s = parse_time(str(body.get("start") or "0"))
            end_s = parse_time(str(body["end"])) if body.get("end") else None
        except ValueError as e:
            raise LabelError(f"{e}: use seconds or H:MM:SS")
        if not 1 <= n <= 5000:
            raise LabelError("number of frames must be between 1 and 5000")
        if any(j.state in ACTIVE for j in self.jobs.values()):
            raise LabelError("another job is still running; wait for it to finish")
        job = Job(game)
        self.jobs[job.id] = job
        prelabel = bool(body.get("prelabel", True))
        model = resolve_model(str(body.get("model") or DEFAULT_MODEL), self.root) if prelabel else None
        args = dict(video=video, game=game, n=n, start_s=start_s, end_s=end_s, prelabel=prelabel,
                    model=model)
        threading.Thread(target=self._run_add_game, args=(job, args), daemon=True).start()
        return job

    def _run_add_game(self, job: Job, a: dict[str, Any]) -> None:
        from label.sample import merge_game, probe_video, sample_video

        with self.job_lock:
            try:
                detect = None
                if a["prelabel"]:
                    job.state, job.message = "loading", f"Loading {Path(a['model']).name}…"
                    width = probe_video(a["video"])["width"]
                    key = (a["model"], width)
                    if key not in self._detectors:
                        self._detectors[key] = (self.detector_factory(width) if a["model"] == DEFAULT_MODEL
                                                else self.detector_factory(width, a["model"]))
                    detect = self._detectors[key]
                job.state, job.message = "sampling", "Sampling frames…"

                def prog(done: int, total: int) -> None:
                    job.done, job.total = done, total

                with self.lock:
                    skip = {f["id"] for f in self.project["frames"]}
                info, frames, counts = sample_video(
                    a["video"], a["game"], self.dir / FRAMES_DIR, n=a["n"], start_s=a["start_s"],
                    end_s=a["end_s"], detect=detect, skip_ids=skip, progress=prog)
                with self.lock:
                    merge_game(self.project, a["game"], info, frames)
                    save_project(self.dir, self.project)
                    self.rev += 1
                job.result = counts
                job.state = "done"
                job.message = (f"Added {counts['added']} frames"
                               + (f" ({counts['skipped_duplicate']} near-identical skipped)" if counts["skipped_duplicate"] else "")
                               + (f", {counts['skipped_existing']} were already here" if counts["skipped_existing"] else "") + ".")
            except LabelError as e:
                job.state, job.message = "error", str(e)
            except Exception as e:  # surface anything unexpected in the page instead of a silent thread death
                traceback.print_exc()
                job.state, job.message = "error", f"{type(e).__name__}: {e}"

    # ------------------------------------------------------------------ OCR crops
    def ocr_data(self) -> dict[str, Any]:
        from label.ocr import load_ocr

        if self._ocr is None:
            self._ocr = load_ocr(self.dir)
        return self._ocr

    def ocr_default_model(self) -> str:
        best = self.root / "out" / "best.pt"
        return best.relative_to(self.root).as_posix() if best.exists() else DEFAULT_MODEL

    def models(self) -> dict[str, Any]:
        return {"models": list_models(self.root), "default": self.prelabel_model, "ocr_default": self.ocr_default_model(),
                "ocr_models": list_ocr_models(self.root)}

    def ocr_public(self) -> dict[str, Any]:
        from label.ocr import sorted_crops, summary

        with self.ocr_lock:
            d = self.ocr_data()
            pending = sum(1 for f in self.project["frames"] if f["status"] == "done"
                          and f["id"] not in set(d.get("done_frames", [])))
            return {"crops": sorted_crops(d), "summary": summary(d), "job": dict(self.ocr_job),
                    "frames_waiting": pending, "default_model": self.ocr_default_model(),
                    "games": sorted(self.project["videos"])}

    def ocr_set_label(self, crop_id: str, body: dict[str, Any]) -> dict[str, Any]:
        from label.ocr import set_label, summary

        if self.ocr_job["state"] == "running":
            raise LabelError("crops are being generated; wait for it to finish before reviewing")
        with self.ocr_lock:
            c = set_label(self.dir, self.ocr_data(), crop_id, body.get("label"))
            return {"crop": c, "summary": summary(self.ocr_data())}

    def ocr_generate(self, body: dict[str, Any]) -> dict[str, Any]:
        from label.ocr import generate_crops, read_numbers

        if self.ocr_job["state"] == "running":
            raise LabelError("already generating crops")
        model = str(body.get("model") or self.ocr_default_model())
        path = resolve_model(model, self.root)
        ocr_model = str(body.get("ocr_model") or "")
        ocr_ckpt = resolve_ocr_model(ocr_model, self.root) if ocr_model else None
        try:
            window_s = float(body.get("window_s", 2.0)); step = int(body.get("step", 15))
        except (TypeError, ValueError):
            raise LabelError("window_s and step must be numbers")
        if not (0 < window_s <= 10 and 1 <= step <= 60):
            raise LabelError("window_s must be in (0, 10] and step in [1, 60]")
        with self.lock:
            save_project(self.dir, self.project)
        job = self.ocr_job = {"state": "running", "done": 0, "total": 0, "message": "loading the detector…"}

        def prog(i, n, fid):
            job.update(done=i, total=n, message=f"tracking around {fid}" if fid else "")

        def run():
            try:
                r = generate_crops(self.dir, model=path, window_s=window_s, step=step,
                                   detector_factory=self.ocr_detector_factory, progress=prog)
                done = f"Added {r['new_crops']} crops from {r['frames']} frames."
                if ocr_model:
                    name = Path(ocr_model).name
                    job.update(done=0, total=0, message=f"loading {name}…")
                    if ocr_model not in self._readers:
                        self._readers[ocr_model] = self.ocr_reader_factory(ocr_ckpt)

                    def read_prog(i, n, _):
                        job.update(done=i, total=n, message=f"reading numbers with {name}")

                    rr = read_numbers(self.dir, self._readers[ocr_model], ocr_model, progress=read_prog)
                    done += f" {name} read {rr['read']} crops ({rr['with_number']} with a number)."
                with self.ocr_lock:
                    self._ocr = None  # reload what the generator wrote
                job.update(state="done", message=done)
            except LabelError as e:
                job.update(state="error", message=str(e))
            except Exception as e:
                traceback.print_exc()
                job.update(state="error", message=f"{type(e).__name__}: {e}")

        threading.Thread(target=run, daemon=True).start()
        return dict(job)

    def ocr_export(self, body: dict[str, Any]) -> dict[str, Any]:
        from label.ocr import export_ocr

        out = (self.root / str(body.get("out") or "datasets/ocr")).resolve()
        if out != self.root and self.root not in out.parents:
            raise LabelError("export folder must be inside the repository")
        if out in (self.root, self.dir.resolve(), self.data_dir):
            raise LabelError("pick a dedicated export folder, e.g. datasets/ocr")
        with self.ocr_lock:
            s = export_ocr(self.dir, out, test_games=body.get("test_games") or [],
                           val_games=body.get("val_games") or [], val_frac=float(body.get("val_frac", 0.15)),
                           include_unknown=bool(body.get("include_unknown", True)))
        try:
            s["out_rel"] = str(out.relative_to(self.root))
        except ValueError:
            s["out_rel"] = str(out)
        return s

    # ------------------------------------------------------------------ export
    def export(self, body: dict[str, Any]) -> dict[str, Any]:
        from label.export import check_dataset, export_dataset

        out = (self.root / str(body.get("out") or "datasets/hockey")).resolve()
        if out != self.root and self.root not in out.parents:
            raise LabelError("export folder must be inside the repository")
        if out in (self.root, self.dir.resolve(), self.data_dir):
            raise LabelError("pick a dedicated export folder, e.g. datasets/hockey")
        try:
            val_frac = float(body.get("val_frac", 0.15))
        except (TypeError, ValueError):
            raise LabelError("val_frac must be a number")
        with self.lock:
            save_project(self.dir, self.project)
            s = export_dataset(self.dir, out, test_games=body.get("test_games") or [],
                               val_games=body.get("val_games") or [], val_frac=val_frac)
        s["warning"] = check_dataset(s)
        try:
            s["out_rel"] = str(out.relative_to(self.root))
        except ValueError:
            s["out_rel"] = str(out)
        return s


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

        def _body(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(body, dict):
                raise LabelError("request body must be a JSON object")
            return body

        def _file(self, path: Path, ctype: Optional[str] = None) -> None:
            if not path.is_file():
                return self._error(404, "not found")
            size = path.stat().st_size
            ctype = ctype or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            start, end = 0, size - 1
            rng = self.headers.get("Range")
            if rng:
                m = re.match(r"bytes=(\d*)-(\d*)$", rng.strip())
                bad = not m or (m.group(1) == "" and m.group(2) == "")
                if not bad:
                    if m.group(1) == "":  # suffix range: last N bytes
                        start = max(0, size - int(m.group(2)))
                    else:
                        start = int(m.group(1))
                        end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
                    bad = start > end or start >= size
                if bad:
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
            if path in ("/ocr", "/ocr.html"):
                return self._file(STATIC / "ocr.html", "text/html; charset=utf-8")
            if path == "/api/ocr":
                return self._json(app.ocr_public())
            m = re.fullmatch(rf"/ocr/img/{_ID}\.jpg", path)
            if m:
                return self._file(app.dir / "ocr" / "crops" / f"{m.group(1)}.jpg", "image/jpeg")
            if path == "/api/project":
                with app.lock:
                    return self._json(app.public_project())
            if path == "/api/rev":
                return self._json({"rev": app.rev})
            if path.startswith("/api/ai/"):
                return self._ai_get(path)
            if path == "/api/models":
                return self._json(app.models())
            if path == "/api/videos":
                with app.lock:
                    return self._json({"data_dir": str(app.data_dir), "videos": app.videos()})
            m = re.fullmatch(rf"/api/jobs/{_ID}", path)
            if m:
                job = app.jobs.get(m.group(1))
                return self._json(job.public()) if job else self._error(404, "no such job")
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

        def do_POST(self):
            path = unquote(self.path.split("?", 1)[0])
            try:
                if path == "/api/games":
                    return self._json(app.start_add_game(self._body()).public(), 202)
                if path == "/api/export":
                    return self._json(app.export(self._body()))
                if path == "/api/ocr/generate":
                    return self._json(app.ocr_generate(self._body()), 202)
                if path == "/api/ocr/export":
                    return self._json(app.ocr_export(self._body()))
                if path == "/api/ai/settings":
                    return self._json(app.ai.set_settings(self._body()))
                m = re.fullmatch(rf"/api/ai/frames/{_ID}/labels", path)
                if m:
                    return self._json(app.ai.submit(m.group(1), self._body()))
            except (LabelError, json.JSONDecodeError) as e:
                return self._error(400, str(e))
            self._error(404, "not found")

        def _ai_get(self, path: str):
            from urllib.parse import parse_qs

            q = {k: v[-1] for k, v in parse_qs(self.path.partition("?")[2]).items()}
            try:
                if path == "/api/ai/instructions":
                    return self._json({"text": app.ai.instructions()})
                if path == "/api/ai/frames":
                    return self._json(app.ai.list_frames(game=q.get("game"), limit=int(q.get("limit", 20)),
                                                          include_labeled=q.get("include_labeled") == "1"))
                m = re.fullmatch(rf"/api/ai/frames/{_ID}", path)
                if m:
                    return self._json(app.ai.frame(m.group(1)))
                m = re.fullmatch(rf"/api/ai/frames/{_ID}/(annotated|crops)\.jpg", path)
                if m:
                    if m.group(2) == "annotated":
                        data = app.ai.annotated(m.group(1), max_side=int(q.get("max", 2560)))
                    else:
                        ids = [int(x) for x in q["ids"].split(",") if x.strip()] if q.get("ids") else None
                        data = app.ai.crops(m.group(1), ids)
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
            except (LabelError, ValueError) as e:
                return self._error(400, str(e))
            self._error(404, "not found")

        def do_PUT(self):
            m = re.fullmatch(rf"/api/ocr/{_ID}", unquote(self.path))
            if m:
                try:
                    return self._json(app.ocr_set_label(m.group(1), self._body()))
                except (LabelError, json.JSONDecodeError) as e:
                    return self._error(400, str(e))
            m = re.fullmatch(rf"/api/frames/{_ID}", unquote(self.path))
            if not m:
                return self._error(404, "not found")
            try:
                email = self.headers.get("Cf-Access-Authenticated-User-Email")
                return self._json(app.save_frame(m.group(1), self._body(), labeler=email))
            except (LabelError, json.JSONDecodeError) as e:
                return self._error(400, str(e))

    return Handler


def make_server(project_dir: str | Path, host: str = "127.0.0.1", port: int = 8765, **app_kwargs) -> ThreadingHTTPServer:
    app = LabelApp(project_dir, **app_kwargs)
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    httpd.daemon_threads = True
    httpd.app = app  # type: ignore[attr-defined]
    return httpd


__all__ = ["CLASSES", "LabelApp", "make_server"]
