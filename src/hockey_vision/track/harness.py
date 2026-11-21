"""Detect + track over a source; write SoccerNet/MOT-format results, annotated video, summary.json.

Output layout (drop-in for ``hv-eval`` and for TrackEval's MOT layout)::

    <out>/<seq>.txt      # frame,id,x,y,w,h,score,cls,-1,-1   (1-based frames)
    <out>/<seq>.mp4      # annotated, colored by track id   (--save-video)
    <out>/<seq>.json     # run summary
    <out>/<seq>.ids.csv     # per frame & track: identity state, team, number   (--identify)
    <out>/<seq>.events.csv  # identity transitions: new/locked/verify/confirmed/reassigned
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Optional

from tqdm import tqdm

from hockey_vision.detect.detector import Detector
from hockey_vision.io import FrameSource
from hockey_vision.mot_format import write_mot
from hockey_vision.track.registry import ULTRALYTICS_TRACKERS, build_tracker
from hockey_vision.viz import VideoSink, draw_tracks


def run_track(
    *,
    model_path: str,
    source: str,
    out_dir: str,
    tracker: str = "bytetrack",
    seq_name: Optional[str] = None,
    imgsz: int = 1920,
    conf: float = 0.1,
    iou: float = 0.7,
    classes: Optional[str] = "person",
    device: Optional[str] = None,
    start: int = 0,
    end: Optional[int] = None,
    stride: int = 1,
    max_frames: Optional[int] = None,
    save_video: bool = True,
    video_scale: float = 0.5,
    tracker_kwargs: Optional[dict] = None,
    identify: bool = False,
    ocr: str = "none",
    roster: Optional[str] = None,
    n_teams: int = 2,
    identity_kwargs: Optional[dict] = None,
) -> dict:
    src = FrameSource(source, start=start, end=end, stride=stride, max_frames=max_frames)
    det = Detector(model_path, imgsz=imgsz, conf=conf, iou=iou, classes=classes, device=device)
    seq = seq_name or Path(source).stem
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    use_ul = tracker in ULTRALYTICS_TRACKERS
    trk = None if use_ul else build_tracker(tracker, frame_rate=src.effective_fps, **(tracker_kwargs or {}))

    mgr = None
    if identify:
        from hockey_vision.identify.identity import IdentityConfig, IdentityManager
        from hockey_vision.identify.ocr import build_ocr
        from hockey_vision.identify.roster import Roster
        from hockey_vision.identify.team import TeamAssigner

        mgr = IdentityManager(
            build_ocr(ocr),
            roster=Roster.load(roster),
            teams=TeamAssigner(n_teams=n_teams) if n_teams > 0 else None,
            config=IdentityConfig(**(identity_kwargs or {})),
        )

    rows, ids, id_rows = [], set(), []
    sink = VideoSink(out / f"{seq}.mp4", fps=src.effective_fps, scale=video_scale) if save_video else None
    t0 = time.perf_counter()
    n_done = 0
    try:
        for idx, frame in tqdm(src, total=len(src), desc=f"track[{tracker}]", unit="frame"):
            if use_ul:
                tracks = det.track_ultralytics(frame, ULTRALYTICS_TRACKERS[tracker])
            else:
                tracks = trk.update(det(frame), frame)
            n_done += 1
            for x1, y1, x2, y2, tid, s, c in tracks:
                rows.append((idx + 1, int(tid), x1, y1, x2 - x1, y2 - y1, s, int(c)))
                ids.add(int(tid))
            labels = None
            if mgr is not None:
                events = getattr(trk, "last_events", None)
                idents = mgr.step(idx + 1, frame, tracks, events)
                labels = [i.label for i in idents]
                for i in idents:
                    id_rows.append((idx + 1, i.track_id, i.state.value, i.team or "",
                                    "" if i.number is None else i.number, round(i.conf, 3)))
            if sink:
                sink.write(draw_tracks(frame, tracks, det.names, extra=labels))
    finally:
        if sink:
            sink.close()
    elapsed = time.perf_counter() - t0

    write_mot(out / f"{seq}.txt", rows)
    lengths: dict[int, int] = {}
    for r in rows:
        lengths[r[1]] = lengths.get(r[1], 0) + 1
    summary = {
        "seq": seq,
        "model": model_path,
        "tracker": tracker,
        "tracker_kwargs": tracker_kwargs or {},
        "source": str(source),
        "source_info": {"fps": src.info.fps, "width": src.info.width, "height": src.info.height, "n_frames": src.info.n_frames},
        "frames_processed": n_done,
        "boxes": len(rows),
        "unique_ids": len(ids),
        "mean_track_len": round(sum(lengths.values()) / len(lengths), 1) if lengths else 0,
        "params": {"imgsz": imgsz, "conf": conf, "iou": iou, "classes": det.classes, "stride": stride},
        "seconds": round(elapsed, 2),
        "fps": round(n_done / elapsed, 2) if elapsed else None,
    }
    if mgr is not None:
        with (out / f"{seq}.ids.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame", "track_id", "state", "team", "number", "conf"])
            w.writerows(id_rows)
        with (out / f"{seq}.events.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["frame", "track_id", "event", "number", "detail"])
            w.writeheader()
            w.writerows(mgr.events)
        summary["identity"] = {"ocr": ocr, "roster": roster, "n_teams": n_teams, **mgr.summary()}
    (out / f"{seq}.json").write_text(json.dumps(summary, indent=2))
    return summary
