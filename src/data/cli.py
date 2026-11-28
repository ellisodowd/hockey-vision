"""`hv-seq`: cut a game video into a SoccerNet-style tracking sequence to annotate.

    hv-seq --video data/game.mp4 --out data/tracking/train --start-s 120 --duration 30

writes ``<out>/<name>/img1/000001.jpg ...``, ``seqinfo.ini``, a ``gameinfo.ini`` template and an
empty ``gt/`` folder. Annotate ``img1/`` in CVAT, export "MOT 1.1" into ``gt/gt.txt`` and fill in
each track id's role, team and jersey in ``gameinfo.ini``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import typer

from frames import FrameSource
from mot_format import write_seqinfo

app = typer.Typer(add_completion=False, no_args_is_help=True)

GAMEINFO_TEMPLATE = """[Sequence]
name={name}
video={video}
startSeconds={start:g}
; One line per track id after annotation:
; trackletID_<id>=<role>;<team>;<jersey>   role: player | goalie | referee | puck
; e.g. trackletID_1=player;home;17
"""


def make_sequence(video: str | Path, out: str | Path, *, start_s: float = 0.0, duration_s: float = 30.0,
                  name: Optional[str] = None, stride: int = 1, jpeg_quality: int = 95) -> Path:
    video = Path(video)
    probe = FrameSource(video)
    fps = probe.info.fps
    start = int(round(start_s * fps))
    end = start + int(round(duration_s * fps))
    if start >= probe.info.n_frames:
        raise ValueError(f"start {start_s}s is past the end of the video")
    src = FrameSource(video, start=start, end=end, stride=stride)
    name = name or f"{video.stem}_{int(start_s)}s"
    seq = Path(out) / name
    img_dir = seq / "img1"
    img_dir.mkdir(parents=True, exist_ok=True)
    (seq / "gt").mkdir(exist_ok=True)
    n = 0
    for _, frame in src:
        n += 1
        cv2.imwrite(str(img_dir / f"{n:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    write_seqinfo(seq, name=name, fps=src.effective_fps, n_frames=n,
                  width=probe.info.width, height=probe.info.height)
    (seq / "gameinfo.ini").write_text(GAMEINFO_TEMPLATE.format(name=name, video=video, start=start_s))
    return seq


@app.callback(invoke_without_command=True)
def main(
    video: Path = typer.Option(..., "--video", help="Full game video."),
    out: Path = typer.Option(..., "--out", help="Split folder, e.g. data/tracking/train."),
    start_s: float = typer.Option(0.0, "--start-s", help="Clip start, seconds into the video."),
    duration: float = typer.Option(30.0, "--duration", help="Clip length in seconds (SoccerNet uses 30)."),
    name: Optional[str] = typer.Option(None, "--name", help="Sequence name. Default: <video>_<start>s."),
    stride: int = typer.Option(1, "--stride", help="Keep every Nth frame."),
) -> None:
    """Write img1/, seqinfo.ini, a gameinfo.ini template and gt/ for one clip."""
    if not video.exists():
        typer.echo(f"error: video not found: {video}", err=True)
        raise typer.Exit(code=2)
    try:
        seq = make_sequence(video, out, start_s=start_s, duration_s=duration, name=name, stride=stride)
    except ValueError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=2)
    typer.echo(f"wrote {seq}")


if __name__ == "__main__":
    app()
