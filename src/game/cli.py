"""`hv-game`: run the whole pipeline on part of a game, with sensible defaults.

    hv-game run data/game.mp4 --from 1:28:00 --to 1:31:00      # detect, track, read numbers, put on the rink
    hv-game run data/game.mp4 --from 1:28:00 --to 1:28:30 --rink gcu --every 1   # every frame (slower)
    hv-game rinks                                               # the saved rink calibrations
    hv-game check                                               # is everything installed and in place?

It picks the newest detector in models/ (detector_v3, then v2, then v1, then the stock model), the
fine-tuned jersey reader if it's there, and the rink calibration: --rink NAME matches a file in
calibrations/ by name (any unique part of it, e.g. "gcu"); without --rink it uses the one named
after the video, if there is one.

By default it looks at every 3rd frame (--every 3), which is about 3x faster and still smooth:
players move ~20 cm in 1/10 s, and the frames in between are filled in. Players who get hidden
behind others stay on the rink as hollow dots for a few seconds (--hold) and are re-joined when
they reappear, even if the tracker gave them a new id.

Writes to out/<video>/<from>-<to>/: <video>.players.csv (every player in every frame: rink
position, seen/hidden, team, number), .rink.mp4 (camera above, top-down rink below), .rink.csv
(raw per-detection rink positions), .txt / .ids.csv / .json (raw tracking output) and .mp4
(annotated camera view, sampled frames only).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(add_completion=False, help=__doc__, no_args_is_help=True)

DETECTORS = [Path("models/detector_v3/weights/best.pt"), Path("models/detector_v2/weights/best.pt"), Path("models/detector_v1/weights/best.pt")]
STOCK_DETECTOR = "yolo26n.pt"
OCR_DIRS = [Path("models/parseq_ft_v3"), Path("models/parseq_ft_v1")]
CAL_DIR = Path("calibrations")


def _fail(msg: str) -> None:
    typer.echo(f"error: {msg}", err=True)
    raise typer.Exit(code=2)


def parse_time(s: str) -> float:
    """'90', '1:30', '1:28:00', '1:28:00.5' -> seconds."""
    secs = 0.0
    parts = s.strip().split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"bad time {s!r}; use H:MM:SS, M:SS or seconds")
    for p in parts:
        secs = secs * 60 + float(p)
    return secs


def fmt_time(t: float) -> str:
    t = int(round(t))
    return f"{t // 3600}h{t % 3600 // 60:02d}m{t % 60:02d}s"


def find_detector() -> tuple[str, bool]:
    """(weights, is_fine_tuned)."""
    for p in DETECTORS:
        if p.is_file():
            return str(p), True
    return STOCK_DETECTOR, False


def find_ocr_weights() -> Optional[Path]:
    for d in OCR_DIRS:
        found = sorted(d.glob("*.pt")) if d.is_dir() else []
        if found:
            return found[0]
    return None


def calibrations() -> list[Path]:
    return sorted(p for p in CAL_DIR.glob("*.json") if not p.name.endswith(".points.json"))


def find_calibration(rink: Optional[str], video: Path) -> Path:
    cals = calibrations()
    names = ", ".join(p.stem for p in cals) or "none yet"
    if rink:
        p = Path(rink)
        if p.suffix == ".json" and p.is_file():
            return p
        exact = [c for c in cals if c.stem.lower() == rink.lower()]
        if exact:
            return exact[0]
        hits = [c for c in cals if rink.lower() in c.stem.lower()]
        if len(hits) == 1:
            return hits[0]
        if not hits:
            _fail(f"no calibration matches --rink {rink!r}. Saved: {names}. "
                  f"Make one with: hv-rink verify --video {video} --out calibrations/<name>.json")
        _fail(f"--rink {rink!r} matches several: {', '.join(h.stem for h in hits)}; be more specific")
    same = CAL_DIR / f"{video.stem}.json"
    if same.is_file():
        return same
    _fail(f"which rink? Pass --rink NAME (saved: {names}), or calibrate this camera first: "
          f"hv-rink verify --video {video} --out calibrations/<name>.json")


@app.command()
def run(
    video: Path = typer.Argument(..., help="The game video, e.g. data/cal_gcu_10_31_away_livebarn.mp4"),
    start: str = typer.Option("0:00", "--from", help="Where to start, H:MM:SS (or M:SS, or seconds)."),
    end: Optional[str] = typer.Option(None, "--to", help="Where to stop, H:MM:SS. Default: 1 minute after --from."),
    rink: Optional[str] = typer.Option(None, "--rink", help="Rink calibration: a name in calibrations/ (any unique part, e.g. 'gcu') or a .json path."),
    out: Optional[Path] = typer.Option(None, "--out", help="Output folder. Default: out/<video>/<from>-<to>/"),
    every: int = typer.Option(3, "--every", min=1, help="Look at every Nth frame (1 = all). The frames in between are filled in for the rink and video."),
    read_every: int = typer.Option(3, "--read-every", min=1, help="Try reading a player's number at most every N video frames (lower = more reads, slower). Rounded to a multiple of --every."),
    hold: float = typer.Option(3.0, "--hold", min=0.0, help="Seconds a hidden player stays on the rink (as a hollow dot) before disappearing; 0 = off."),
    numbers: bool = typer.Option(True, "--numbers/--no-numbers", help="Read jersey numbers (slower). --no-numbers still splits teams by color."),
    video_out: bool = typer.Option(True, "--video/--no-video", help="Render the camera + rink video (the slowest part after detection)."),
    roster: Optional[Path] = typer.Option(None, "--roster", help='JSON {"home": [..], "away": [..]}: only accept these numbers.'),
) -> None:
    """Detect, track and identify players on part of a game, and put them on the rink."""
    import cv2

    if not video.is_file():
        _fail(f"video not found: {video}")
    cal_path = find_calibration(rink, video)
    try:
        t0 = parse_time(start)
        t1 = parse_time(end) if end else t0 + 60
    except ValueError as e:
        _fail(str(e))
    if t1 <= t0:
        _fail("--to must be after --from")
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    f0, f1 = int(round(t0 * fps)), min(int(round(t1 * fps)), n_frames or 10**9)
    if f0 >= f1:
        _fail(f"--from {start} is past the end of the video ({fmt_time(n_frames / fps)})")
    out = out or Path("out") / video.stem / f"{fmt_time(t0)}-{fmt_time(f1 / fps)}"
    model, tuned = find_detector()
    ocr_w = find_ocr_weights() if numbers else None
    if roster is not None and not roster.is_file():
        _fail(f"roster not found: {roster}")

    typer.echo(f"video    {video}  {fmt_time(t0)} -> {fmt_time(f1 / fps)}  ({f1 - f0} frames at {fps:.0f} fps, "
               f"looking at every {every}{'st' if every == 1 else 'rd' if every == 3 else 'nd' if every == 2 else 'th'})")
    typer.echo(f"rink     {cal_path}")
    typer.echo(f"detector {model}" + ("" if tuned else "  (stock model: no referee class; get the team's weights into models/)"))
    typer.echo(f"numbers  " + (f"PARSeq, fine-tuned ({ocr_w})" if ocr_w else "PARSeq, pretrained" if numbers else "off"))
    typer.echo(f"output   {out}")
    typer.echo("")

    from track.harness import run_track  # lazy: pulls ultralytics

    t_start = time.time()
    typer.echo("[1/2] detecting, tracking and identifying players...")
    try:
        s = run_track(
            model_path=model, source=str(video), out_dir=str(out), seq_name=video.stem,
            imgsz=1280, classes="all" if tuned else "person", start=f0, end=f1, stride=every,
            save_video=True, video_scale=0.5,
            identify=True, ocr="parseq" if numbers else "none", ocr_weights=str(ocr_w) if ocr_w else None,
            roster=str(roster) if roster else None, teams=True,
            identity_kwargs=dict(ocr_every=max(1, round(read_every / every)), lock_reads=3, min_read_conf=0.5,
                                 min_box_h=60.0, lock_weight=1.5, good_box_h=150.0, sharp_ref=0.3,
                                 recheck_every=max(1, round(90 / every)), recheck_quality=0.6,
                                 skip_classes="referee"),
        )
    except ValueError as e:
        _fail(str(e))
    i = s.get("identity", {})
    typer.echo(f"      {s['frames_processed']} frames, {s['unique_ids']} tracks, "
               f"{len(i.get('players', {}))} numbers read, {s['fps']} fps")

    from rink.calibrate import RinkCalibration
    from rink.project import (LinkConfig, Style, build_players, project_run, read_ids, read_mot, render_video,
                              team_colors_from_summary)

    typer.echo("[2/2] putting players on the rink...")
    seq = out / video.stem
    cal = RinkCalibration.load(cal_path)
    tracks = project_run(cal, read_mot(seq.with_suffix(".txt")), read_ids(seq.with_suffix(".ids.csv")),
                         smooth_frames=max(7, 2 * every + 1))
    tracks.write_csv(seq.with_suffix(".rink.csv"))
    players = build_players(tracks, fps, f0 + 1, f1, LinkConfig(hold_s=hold))
    players.write_csv(seq.with_suffix(".players.csv"))
    n_tracks = len(tracks.labels)
    typer.echo(f"      {n_tracks} tracks joined into {len(players.info)} players; "
               f"{(players.state != 'seen').mean():.0%} of player-frames filled in while hidden")
    if video_out:
        style = Style()
        style.team_colors.update(team_colors_from_summary(json.loads(seq.with_suffix(".json").read_text())))
        render_video(video, players, cal, seq.with_suffix(".rink.mp4"), f0 + 1, f1, style=style,
                     progress=lambda n, total: typer.echo(f"      video {n}/{total} frames"))
    typer.echo("")
    typer.echo(f"done in {time.time() - t_start:.0f}s. In {out}:")
    if video_out:
        typer.echo(f"  {video.stem}.rink.mp4   camera + top-down rink")
    typer.echo(f"  {video.stem}.players.csv  every player in every frame: rink x/y (m), seen/hidden, team, number")
    typer.echo(f"  {video.stem}.rink.csv     raw rink position of every detection")
    typer.echo(f"  {video.stem}.mp4        camera view with boxes and IDs")
    typer.echo(f"  {video.stem}.ids.csv / .txt / .json   raw tracking output")


@app.command()
def rinks() -> None:
    """List the saved rink calibrations (pick one with --rink)."""
    cals = calibrations()
    if not cals:
        typer.echo("No calibrations yet. Make one with: hv-rink verify --video data/<game>.mp4 --out calibrations/<rink>.json")
        return
    for p in cals:
        try:
            d = json.loads(p.read_text())
            st, meta = d.get("stats", {}), d.get("meta", {})
            src = Path(meta.get("video") or meta.get("image") or "?").name
            loo = st.get("loo_rms_m")
            typer.echo(f"  {p.stem:40s} from {src:45s} accuracy {'%.2f m' % loo if loo else '?'}  "
                       f"saved {(meta.get('saved_at') or d.get('created') or '')[:10]}")
        except (ValueError, OSError):
            typer.echo(f"  {p.stem:40s} (unreadable)")


@app.command()
def check() -> None:
    """Check that everything the pipeline needs is installed and in place."""
    ok = True

    def line(good: bool, what: str, fix: str = "") -> None:
        nonlocal ok
        ok &= good
        typer.echo(f"  {'ok ' if good else 'NO '} {what}" + ("" if good or not fix else f"\n        fix: {fix}"))

    try:
        import torch

        mps = not torch.cuda.is_available() and torch.backends.mps.is_available()
        gpu = torch.cuda.is_available() or mps
        line(True, f"PyTorch {torch.__version__}")
        name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Apple GPU (MPS)" if mps else ""
        line(gpu, "GPU: " + (name if gpu else "not used (CPU only, ~10x slower)"),
             "run setup.ps1, which installs the GPU build when it finds an NVIDIA card")
    except ImportError:
        line(False, "PyTorch", "run setup.ps1")
    for mod, what in (("ultralytics", "detector library (ultralytics)"),
                      ("pytorch_lightning", "jersey reader dependencies (pytorch_lightning, timm, nltk)")):
        try:
            __import__(mod)
            line(True, what)
        except ImportError:
            line(False, what, "run setup.ps1")
    model, tuned = find_detector()
    line(tuned, f"detector weights: {model}", "put the team's detector in models/detector_v2/weights/best.pt")
    w = find_ocr_weights()
    line(w is not None, f"fine-tuned jersey reader: {w or 'missing (pretrained PARSeq will be used)'}",
         "put Jessica's parseq_ft_v1 .pt in models/parseq_ft_v1/")
    cals = calibrations()
    line(bool(cals), f"rink calibrations: {', '.join(p.stem for p in cals) or 'none'}",
         "hv-rink verify --video data/<game>.mp4 --out calibrations/<rink>.json")
    vids = sorted(Path("data").glob("*.mp4"))
    line(bool(vids), f"videos in data/: {len(vids)}", "put game videos in data/")
    typer.echo("ready" if ok else "some things are missing (see fix lines)")


if __name__ == "__main__":
    app()
