"""Compare detector models on one clip: track with each, then summarize and render side by side.

    .venv/bin/python scripts/compare_clip.py --source data/cal_vs_ucsd_demo_clip.mp4 \
        --model coco=yolo26n.pt --model v1=out/best_v1.pt --model v2=out/best_v2.pt

Writes to out/compare/<clip>/:
    <name>/<clip>.{txt,mp4,json}   hv-track output per model (reused unless --force)
    compare.mp4                    every model's annotated video stacked top to bottom, labeled
    frames/frame_<n>.jpg           the same stack at a few evenly spaced frames
    report.md, stats.json          boxes per frame, track IDs, track durations, fragmentation, speed

This compares behavior, not accuracy: there are no ground-truth tracks for the clip. Fewer
boxes per frame is good when the extra boxes were the bench and fans; more short tracks means
more fragmentation (missed detections or class flicker breaking tracks).
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def model_classes(path: str) -> str:
    """COCO models: track 'person' only. Our fine-tunes: every class (player/goalie/referee)."""
    from ultralytics import YOLO

    names = [n.lower() for n in YOLO(path).names.values()]
    return "person" if "person" in names else "all"


def run_track(source: Path, path: str, out: Path, imgsz: int, force: bool) -> dict:
    seq = source.stem
    if not force and (out / f"{seq}.json").exists() and (out / f"{seq}.mp4").exists():
        return json.loads((out / f"{seq}.json").read_text())
    cmd = [sys.executable, "-c", "from track.cli import app; app()", "--source", str(source), "--out", str(out),
           "--model", path, "--classes", model_classes(path), "--imgsz", str(imgsz), "--conf", "0.1", "--iou", "0.7"]
    subprocess.run(cmd, check=True, cwd=ROOT)
    return json.loads((out / f"{seq}.json").read_text())


def track_stats(mot: Path, n_frames: int, fps: float, info: dict) -> dict:
    per_frame, per_id = Counter(), Counter()
    for line in mot.read_text().splitlines():
        f = line.split(",")
        per_frame[int(f[0])] += 1
        per_id[f[1]] += 1
    boxes = [per_frame.get(i, 0) for i in range(1, n_frames + 1)]
    dur = [n / fps for n in per_id.values()]
    return {
        "boxes_per_frame_median": st.median(boxes) if boxes else 0,
        "boxes_per_frame_min_max": [min(boxes, default=0), max(boxes, default=0)],
        "track_ids": len(per_id),
        "track_duration_median_s": round(st.median(dur), 2) if dur else 0,
        "track_duration_mean_s": round(st.mean(dur), 2) if dur else 0,
        "tracks_full_clip": sum(n >= 0.9 * n_frames for n in per_id.values()),
        "tracks_under_1s": sum(d < 1.0 for d in dur),
        "fps": info.get("fps"),
        "imgsz": info.get("params", {}).get("imgsz"),
    }


def label(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    s = max(0.6, img.shape[1] / 1400)
    cv2.rectangle(img, (0, 0), (int(len(text) * 22 * s) + 20, int(48 * s)), (0, 0, 0), -1)
    cv2.putText(img, text, (10, int(36 * s)), cv2.FONT_HERSHEY_SIMPLEX, s * 1.1, (0, 255, 255), 2, cv2.LINE_AA)
    return img


def render(videos: dict[str, Path], out: Path, width: int, n_stills: int) -> None:
    caps = {k: cv2.VideoCapture(str(v)) for k, v in videos.items()}
    n = int(min(c.get(cv2.CAP_PROP_FRAME_COUNT) for c in caps.values()))
    fps = next(iter(caps.values())).get(cv2.CAP_PROP_FPS) or 30
    stills = set(np.linspace(0, n - 1, n_stills, dtype=int).tolist()) if n_stills else set()
    (out / "frames").mkdir(parents=True, exist_ok=True)
    writer = None
    for i in range(n):
        tiles = []
        for name, c in caps.items():
            ok, img = c.read()
            if not ok:
                break
            h = int(img.shape[0] * width / img.shape[1])
            tiles.append(label(cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA), name))
        if len(tiles) != len(caps):
            break
        stack = np.vstack(tiles)
        if writer is None:
            writer = cv2.VideoWriter(str(out / "compare.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (stack.shape[1], stack.shape[0]))
        writer.write(stack)
        if i in stills:
            cv2.imwrite(str(out / "frames" / f"frame_{i:05d}.jpg"), stack, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if writer:
        writer.release()
    for c in caps.values():
        c.release()
    # OpenCV writes mp4v, which QuickTime and browsers often won't play; re-encode to H.264 if possible.
    import shutil
    if writer and shutil.which("ffmpeg"):
        tmp = out / "compare_h264.mp4"
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out / "compare.mp4"), "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(tmp)])
        if r.returncode == 0:
            tmp.replace(out / "compare.mp4")


def report(clip: str, stats: dict[str, dict]) -> str:
    rows = [
        ("Boxes per frame (median)", "boxes_per_frame_median"),
        ("Track IDs", "track_ids"),
        ("Track duration, median (s)", "track_duration_median_s"),
        ("Track duration, mean (s)", "track_duration_mean_s"),
        ("Tracks lasting the whole clip", "tracks_full_clip"),
        ("Tracks under 1 s (fragments)", "tracks_under_1s"),
        ("Input size (px)", "imgsz"),
        ("Speed (fps, this machine)", "fps"),
    ]
    names = list(stats)
    out = [f"# Clip comparison: {clip}", "", "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for title, k in rows:
        vals = [stats[n].get(k) for n in names]
        out.append(f"| {title} | " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in vals) + " |")
    out += ["", "Behavior, not accuracy: there are no ground-truth tracks for this clip. Watch `compare.mp4`."]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--model", action="append", required=True, help="name=weights, repeatable; order = stacking order")
    ap.add_argument("--out", type=Path, help="default: out/compare/<clip>")
    ap.add_argument("--imgsz", type=int, default=1280, help="inference size for every model (fine-tunes trained at 1280)")
    ap.add_argument("--width", type=int, default=1280, help="width of each video in the stack")
    ap.add_argument("--stills", type=int, default=4, help="side-by-side stills to save")
    ap.add_argument("--force", action="store_true", help="re-run tracking even if outputs exist")
    a = ap.parse_args()

    src = a.source.resolve()
    out = (a.out or ROOT / "out" / "compare" / src.stem).resolve()
    models = dict(m.split("=", 1) for m in a.model)
    for name, path in models.items():
        if path.endswith(".pt") and "/" in path and not (ROOT / path).exists():
            sys.exit(f"model {name}: {path} not found")

    stats, videos = {}, {}
    for name, path in models.items():
        print(f"== {name}: {path}")
        info = run_track(src, path, out / name, a.imgsz, a.force)
        n, fps = info["frames_processed"], info["source_info"]["fps"] or 30
        stats[name] = track_stats(out / name / f"{src.stem}.txt", n, fps, info)
        videos[name] = out / name / f"{src.stem}.mp4"
    print("== rendering side by side")
    render(videos, out, a.width, a.stills)
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    (out / "report.md").write_text(report(src.name, stats))
    print((out / "report.md").read_text())
    print(f"video: {out / 'compare.mp4'}\nstills: {out / 'frames'}")


if __name__ == "__main__":
    main()
