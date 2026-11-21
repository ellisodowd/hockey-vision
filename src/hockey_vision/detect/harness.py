"""Run a detector over a source and write det.txt + annotated frames/video + summary.json."""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import cv2
from tqdm import tqdm

from hockey_vision.detect.detector import Detector
from hockey_vision.io import FrameSource
from hockey_vision.mot_format import write_mot
from hockey_vision.viz import VideoSink, draw_detections


def run_detect(
    *,
    model_path: str,
    source: str,
    out_dir: str,
    imgsz: int = 1920,
    conf: float = 0.25,
    iou: float = 0.7,
    classes: Optional[str] = None,
    device: Optional[str] = None,
    start: int = 0,
    end: Optional[int] = None,
    stride: int = 1,
    n_frames: Optional[int] = None,
    max_frames: Optional[int] = None,
    save_frames: bool = True,
    save_video: bool = False,
    video_scale: float = 0.5,
) -> dict:
    src = FrameSource(source, start=start, end=end, stride=stride, n_frames=n_frames, max_frames=max_frames)
    det = Detector(model_path, imgsz=imgsz, conf=conf, iou=iou, classes=classes, device=device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frames_dir = out / "frames"
    if save_frames:
        frames_dir.mkdir(exist_ok=True)

    rows, per_class, per_frame = [], Counter(), {}
    sink = VideoSink(out / "annotated.mp4", fps=src.effective_fps, scale=video_scale) if save_video else None
    t0 = time.perf_counter()
    n_done = 0
    try:
        for idx, frame in tqdm(src, total=len(src), desc="detect", unit="frame"):
            d = det(frame)
            n_done += 1
            for x1, y1, x2, y2, s, c in d:
                rows.append((idx + 1, -1, x1, y1, x2 - x1, y2 - y1, s, int(c)))
            names = [det.names[int(c)] for c in d[:, 5]]
            per_class.update(names)
            per_frame[idx] = dict(Counter(names))
            if save_frames or sink:
                vis = draw_detections(frame, d, det.names)
                if save_frames:
                    cv2.imwrite(str(frames_dir / f"{idx:06d}.jpg"), vis)
                if sink:
                    sink.write(vis)
    finally:
        if sink:
            sink.close()
    elapsed = time.perf_counter() - t0

    write_mot(out / "det.txt", rows)
    summary = {
        "model": model_path,
        "source": str(source),
        "source_info": {"fps": src.info.fps, "width": src.info.width, "height": src.info.height, "n_frames": src.info.n_frames},
        "frames_processed": n_done,
        "detections": len(rows),
        "per_class": dict(per_class),
        "per_frame": per_frame,
        "params": {"imgsz": imgsz, "conf": conf, "iou": iou, "classes": det.classes},
        "seconds": round(elapsed, 2),
        "fps": round(n_done / elapsed, 2) if elapsed else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
