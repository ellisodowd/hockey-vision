"""`hv-rink`: calibrate a camera to the NHL rink, so pixels map to rink meters.

    hv-rink verify --video data/game.mp4 --time 0:05:00     # opens the calibration page
    hv-rink verify --image frame.jpg --out calibrations/cal_rink.json
    hv-rink info calibrations/cal_rink.json                  # fit quality of a saved calibration

On the page: click a landmark on the rink diagram, then click it in the camera frame. After ~8
points the fitted rink is drawn over the frame; drag points to fix them, then Accept & save.
"""
from __future__ import annotations

import json
import webbrowser
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(add_completion=False, help=__doc__, no_args_is_help=True)


def _fail(msg: str) -> None:
    typer.echo(f"error: {msg}", err=True)
    raise typer.Exit(code=2)


def parse_time(s: str) -> float:
    """'90', '1:30', '1:30:00', '1:30:00.5' -> seconds."""
    secs = 0.0
    parts = s.strip().split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"bad time {s!r}")
    for p in parts:
        secs = secs * 60 + float(p)
    return secs


def read_frame(video: Path, t: float):
    """The frame at ``t`` seconds (BGR)."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        _fail(f"could not open video: {video}")
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        _fail(f"could not read a frame at {t:.1f}s from {video}")
    return frame


@app.command()
def verify(
    video: Optional[Path] = typer.Option(None, "--video", help="Game video to take the frame from."),
    time: str = typer.Option("0:05:00", "--time", help="Time of the frame, seconds or H:MM:SS. Pick one with clear lines."),
    image: Optional[Path] = typer.Option(None, "--image", help="Use this image instead of a video frame."),
    out: Optional[Path] = typer.Option(None, "--out", help="Calibration JSON to write. Default: calibrations/<video name>.json"),
    distortion: str = typer.Option("k1k2", "--distortion", help="Lens model: none, k1, k1k2, k1k2k3."),
    port: int = typer.Option(8770, "--port", help="Port; the next free one is used if it's taken."),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open the page in a browser."),
) -> None:
    """Open the calibration page for one frame. Points autosave to <out>.points.json."""
    import cv2

    from rink.server import VerifyApp, make_server

    if (video is None) == (image is None):
        _fail("give exactly one of --video or --image")
    if image is not None:
        if not image.is_file():
            _fail(f"image not found: {image}")
        frame = cv2.imread(str(image))
        if frame is None:
            _fail(f"could not read image: {image}")
        source = {"image": str(image)}
        stem = image.stem
    else:
        if not video.is_file():
            _fail(f"video not found: {video}")
        try:
            t = parse_time(time)
        except ValueError as e:
            _fail(str(e))
        frame = read_frame(video, t)
        source = {"video": str(video), "time_s": t}
        stem = video.stem
    out = out or Path("calibrations") / f"{stem}.json"
    try:
        vapp = VerifyApp(frame, out, source=source, distortion=distortion)
    except ValueError as e:
        _fail(str(e))

    httpd = None
    for p in range(port, port + 20):
        try:
            httpd = make_server(vapp, port=p)
            break
        except OSError:
            continue
    if httpd is None:
        _fail(f"ports {port}-{port + 19} are all in use")
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    h, w = frame.shape[:2]
    typer.echo(f"calibrating a {w}x{h} frame -> {out}")
    if vapp.points:
        typer.echo(f"resumed {len(vapp.points)} saved point(s)")
    typer.echo(f"open {url}  (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        typer.echo("\nstopped")
    finally:
        httpd.server_close()


@app.command()
def info(calibration: Path = typer.Argument(..., help="A calibration JSON from `hv-rink verify`.")) -> None:
    """Print a saved calibration's fit quality and its worst points."""
    from rink.calibrate import RinkCalibration

    if not calibration.is_file():
        _fail(f"not found: {calibration}")
    cal = RinkCalibration.load(calibration)
    typer.echo(json.dumps({"distortion": cal.distortion, **cal.stats, "meta": cal.meta}, indent=2))
    worst = sorted(cal.points, key=lambda p: -(p.loo_m if p.loo_m is not None else p.residual_m))[:5]
    typer.echo("worst points (leave-one-out m, fit px):")
    for p in worst:
        loo = "—" if p.loo_m is None else f"{p.loo_m:.2f}"
        typer.echo(f"  {p.id:28s} {loo:>6}  {p.residual_px:6.1f}{'  OUTLIER' if p.outlier else ''}")


@app.command()
def project(
    run: Path = typer.Argument(..., help="An hv-track results file, <out>/<seq>.txt (MOT format)."),
    calibration: Path = typer.Option(..., "--cal", help="Rink calibration JSON for the camera that filmed it."),
    video: Optional[Path] = typer.Option(None, "--video", help="Source video: also render camera + rink side by side."),
    out: Optional[Path] = typer.Option(None, "--out", help="Output CSV. Default: <seq>.rink.csv next to the run."),
    start: Optional[int] = typer.Option(None, "--start", help="First frame to render (as in the MOT file, 1-based)."),
    seconds: Optional[float] = typer.Option(None, "--seconds", help="Render only this many seconds from --start."),
    width: int = typer.Option(1600, "--width", help="Rendered video width (px)."),
    smooth: int = typer.Option(7, "--smooth", help="Moving-average window (frames) for rink positions; 1 = off."),
    hold: float = typer.Option(3.0, "--hold", min=0.0, help="Seconds a hidden player stays on the rink (hollow dot); 0 = off."),
) -> None:
    """Put an hv-track run on the rink: writes <seq>.rink.csv (rink meters per box, with team and
    number), <seq>.players.csv (every player in every frame, with hidden players filled in) and,
    with --video, <seq>.rink.mp4 (camera above, top-down rink below)."""
    from rink.calibrate import RinkCalibration
    from rink.project import (LinkConfig, Style, build_players, project_run, read_ids, read_mot, render_video,
                              team_colors_from_summary)

    if not run.is_file():
        _fail(f"run not found: {run}")
    if not calibration.is_file():
        _fail(f"calibration not found: {calibration}")
    cal = RinkCalibration.load(calibration)
    seq = run.with_suffix("")
    ids_path = seq.with_suffix(".ids.csv")
    ids = read_ids(ids_path) if ids_path.is_file() else None
    tracks = project_run(cal, read_mot(run), ids, smooth_frames=smooth)
    csv_path = out or seq.with_suffix(".rink.csv")
    tracks.write_csv(csv_path)
    n_tracks = len(tracks.labels)
    typer.echo(f"{len(tracks.frame)} boxes, {n_tracks} tracks, {tracks.on_ice.mean():.0%} on the ice -> {csv_path}"
               + ("" if ids else "  (no .ids.csv: no teams or numbers)"))
    summary_path = seq.with_suffix(".json")
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    fps = float((summary.get("source_info") or {}).get("fps") or 30.0)
    if video is not None:
        import cv2

        fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS) or fps
    first = start or int(tracks.frame.min())
    last = int(tracks.frame.max())
    if seconds is not None:
        last = min(last, first + int(round(seconds * fps)) - 1)
    players = build_players(tracks, fps, first, last, LinkConfig(hold_s=hold))
    players_path = csv_path.with_name(csv_path.name.removesuffix(".csv").removesuffix(".rink") + ".players.csv")
    players.write_csv(players_path)
    typer.echo(f"{n_tracks} tracks joined into {len(players.info)} players; "
               f"{(players.state != 'seen').mean():.0%} of player-frames filled in while hidden -> {players_path}")
    if video is None:
        return
    if not video.is_file():
        _fail(f"video not found: {video}")
    style = Style()
    style.team_colors.update(team_colors_from_summary(summary))
    stem = csv_path.name.removesuffix(".csv").removesuffix(".rink")
    mp4 = csv_path.with_name(stem + ".rink.mp4")
    typer.echo(f"rendering frames {first}-{last} -> {mp4}")
    n = render_video(video, players, cal, mp4, first, last, width=width, style=style,
                     progress=lambda i, total: typer.echo(f"  {i}/{total}"))
    typer.echo(f"wrote {n} frames")


if __name__ == "__main__":
    app()
