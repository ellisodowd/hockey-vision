"""Detect + track over a source; write SoccerNet/MOT-format results, annotated video, summary.json.

Output layout (drop-in for ``hv-eval`` and for TrackEval's MOT layout)::

    <out>/<seq>.txt      # frame,id,x,y,w,h,score,cls,-1,-1   (1-based frames)
    <out>/<seq>.mp4      # annotated, colored by track id   (--save-video)
    <out>/<seq>.json     # run summary (incl. timing totals/averages)
    <out>/<seq>.timing.csv  # per-frame ms: read, detect, track, identify, render, total
    <out>/<seq>.ids.csv     # per frame & track: identity state, team, number   (--identify)
    <out>/<seq>.events.csv  # identity transitions: new/locked/verify/confirmed/reassigned/split
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Optional

from tqdm import tqdm

from detect.detector import Detector
from frames import FrameSource
from mot_format import write_mot
from track.registry import ULTRALYTICS_TRACKERS, build_tracker
from viz import VideoSink, draw_tracks


def skip_class_ids(spec, names: dict[int, str]) -> tuple[int, ...]:
    """Class check: 'referee' or 'referee,2' -> class ids in this model. None / '' -> () (off).

    Names the model doesn't have are skipped with a warning (the COCO model has no 'referee'),
    so the same command works with any detector."""
    if not spec:
        return ()
    by_name = {v.lower(): k for k, v in names.items()}
    out, missing = [], []
    for tok in (t.strip() for t in str(spec).split(",")):
        if tok.isdigit() and int(tok) in names:
            out.append(int(tok))
        elif tok.lower() in by_name:
            out.append(by_name[tok.lower()])
        elif tok:
            missing.append(tok)
    if missing:
        print(f"class check: model has no class {', '.join(map(repr, missing))} "
              f"(it has {', '.join(names.values()) if len(names) <= 10 else f'{len(names)} classes'}); not skipping it")
    return tuple(sorted(set(out)))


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
    ocr_weights: Optional[str] = None,
    roster: Optional[str] = None,
    teams: bool = True,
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
        from identify.identity import IdentityConfig, IdentityManager
        from identify.ocr import build_ocr
        from identify.roster import Roster
        from identify.team import TeamAssigner

        id_kw = dict(identity_kwargs or {})
        id_kw["skip_classes"] = skip_class_ids(id_kw.pop("skip_classes", None), det.names)
        mgr = IdentityManager(
            build_ocr(ocr, **({"checkpoint": ocr_weights} if ocr_weights else {})),
            roster=Roster.load(roster),
            teams=TeamAssigner() if teams else None,
            config=IdentityConfig(**id_kw),
        )

    rows, ids, id_rows, timing_rows = [], set(), [], []
    sink = VideoSink(out / f"{seq}.mp4", fps=src.effective_fps, scale=video_scale) if save_video else None
    clock = time.perf_counter
    t0 = clock()
    n_done = 0
    try:
        t_prev = clock()
        for idx, frame in tqdm(src, total=len(src), desc=f"track[{tracker}]", unit="frame"):
            t_read = clock()
            if use_ul:
                tracks = det.track_ultralytics(frame, ULTRALYTICS_TRACKERS[tracker])
                t_det = t_trk = clock()
            else:
                dets = det(frame)
                t_det = clock()
                tracks = trk.update(dets, frame)
                t_trk = clock()
            n_done += 1
            labels = None
            if mgr is not None:
                events = getattr(trk, "last_events", None)
                idents = mgr.step(idx + 1, frame, tracks, events)
                labels = [i.label for i in idents]
                for i in idents:
                    id_rows.append((idx + 1, i.out_id, i.state.value, i.team or "",
                                    "" if i.number is None else i.number, round(i.conf, 3)))
                if len(tracks) and any(i.out_id != i.track_id for i in idents):
                    tracks = tracks.copy()   # a split track continues under its new output id
                    tracks[:, 4] = [i.out_id for i in idents]
            for x1, y1, x2, y2, tid, s, c in tracks:
                rows.append((idx + 1, int(tid), x1, y1, x2 - x1, y2 - y1, s, int(c)))
                ids.add(int(tid))
            t_id = clock()
            if sink:
                sink.write(draw_tracks(frame, tracks, det.names, extra=labels))
            t_end = clock()
            ms = lambda a, b: round((b - a) * 1000, 3)  # noqa: E731
            timing_rows.append((idx + 1, ms(t_prev, t_read), ms(t_read, t_det), ms(t_det, t_trk),
                                ms(t_trk, t_id), ms(t_id, t_end), ms(t_prev, t_end)))
            t_prev = t_end
    finally:
        if sink:
            sink.close()
    elapsed = clock() - t0

    # Per-frame timing (ms). read = decode/seek; detect = YOLO incl. pre/post-processing;
    # render = drawing + writing the annotated video. Frame 1 includes CUDA warmup.
    with (out / f"{seq}.timing.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "read_ms", "detect_ms", "track_ms", "identify_ms", "render_ms", "total_ms"])
        w.writerows(timing_rows)
    totals = [r[-1] for r in timing_rows]
    timing = {
        "total_s": round(elapsed, 3),
        "mean_ms_per_frame": round(sum(totals) / len(totals), 2) if totals else None,
        "mean_ms_per_frame_excl_first": round(sum(totals[1:]) / len(totals[1:]), 2) if len(totals) > 1 else None,
        "first_frame_ms": totals[0] if totals else None,
        "max_ms": max(totals) if totals else None,
        "mean_ms_by_stage": {
            k: round(sum(r[i] for r in timing_rows) / len(timing_rows), 2) if timing_rows else None
            for i, k in enumerate(["read", "detect", "track", "identify", "render"], start=1)
        },
    }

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
        "params": {"imgsz": imgsz, "conf": conf, "iou": iou, "classes": det.classes, "stride": stride,
                   "model": model_path, "ocr": ocr if identify else None, "ocr_weights": ocr_weights if identify else None},
        "seconds": round(elapsed, 2),
        "fps": round(n_done / elapsed, 2) if elapsed else None,
        "timing": timing,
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
        summary["identity"] = {"ocr": ocr, "roster": roster, "teams_enabled": teams, **mgr.summary()}
    (out / f"{seq}.json").write_text(json.dumps(summary, indent=2))
    return summary
