"""`hv-detect` console script: run a YOLO model on a video, image, or folder of images."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.callback(invoke_without_command=True)
def main(
    source: Path = typer.Option(..., "--source", help="Video file, image, or folder of images."),
    model: str = typer.Option("yolo26n.pt", "--model", help="Weights path (.pt/.onnx) or an Ultralytics model name (downloaded on first use)."),
    out: Path = typer.Option(..., "--out", help="Output directory."),
    imgsz: int = typer.Option(1920, "--imgsz", help="Inference size. 640 shrinks a 3840px LiveBarn frame so much players vanish."),
    conf: float = typer.Option(0.25, "--conf"),
    iou: float = typer.Option(0.7, "--iou", help="NMS IoU threshold."),
    classes: Optional[str] = typer.Option(None, "--classes", help="Comma-separated class names or ids, e.g. 'person,sports ball'. Default: all."),
    device: Optional[str] = typer.Option(None, "--device", help="'cpu', '0', 'mps', ... Default: Ultralytics picks."),
    start: int = typer.Option(0, "--start", help="First frame index (0-based)."),
    end: Optional[int] = typer.Option(None, "--end", help="Stop before this frame index."),
    stride: int = typer.Option(1, "--stride", help="Process every Nth frame (ignored with --n-frames)."),
    n_frames: Optional[int] = typer.Option(None, "--n-frames", help="Sample this many frames evenly across [start, end), like the explore notebook."),
    max_frames: Optional[int] = typer.Option(None, "--max-frames", help="Hard cap on frames processed."),
    save_frames: bool = typer.Option(True, "--save-frames/--no-save-frames", help="Write an annotated .jpg per processed frame."),
    save_video: bool = typer.Option(False, "--save-video", help="Also write annotated.mp4."),
    video_scale: float = typer.Option(0.5, "--video-scale", help="Downscale factor for annotated.mp4."),
) -> None:
    """Run --model over --source and write det.txt (MOT format), annotated frames/video, and summary.json."""
    if not source.exists():
        typer.echo(f"error: source not found: {source}", err=True)
        raise typer.Exit(code=2)
    # A bare name like 'yolo26n.pt' is auto-downloaded by Ultralytics; only check explicit paths.
    if ("/" in model or "\\" in model) and not Path(model).exists():
        typer.echo(f"error: model not found: {model}", err=True)
        raise typer.Exit(code=2)

    from hockey_vision.detect.harness import run_detect  # lazy: pulls ultralytics

    try:
        s = run_detect(
            model_path=model, source=str(source), out_dir=str(out),
            imgsz=imgsz, conf=conf, iou=iou, classes=classes, device=device,
            start=start, end=end, stride=stride, n_frames=n_frames, max_frames=max_frames,
            save_frames=save_frames, save_video=save_video, video_scale=video_scale,
        )
    except ValueError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=2)
    typer.echo(f"done: frames={s['frames_processed']} dets={s['detections']} {s['per_class']} ({s['fps']} fps) -> {out}")


if __name__ == "__main__":
    app()
