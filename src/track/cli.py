"""`hv-track` console script: detect + track players over a clip, SoccerNet-Tracking style."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from track.registry import ALL_TRACKERS

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.callback(invoke_without_command=True)
def main(
    source: Path = typer.Option(..., "--source", help="Video file or folder of frames (e.g. a sequence's img1/)."),
    model: str = typer.Option("yolo26n.pt", "--model", help="Detector weights path or Ultralytics model name."),
    out: Path = typer.Option(..., "--out", help="Output directory; writes <seq>.txt/.mp4/.json."),
    tracker: str = typer.Option("bytetrack", "--tracker", help=f"One of: {', '.join(ALL_TRACKERS)}. 'ul-*' run Ultralytics' built-in trackers as a baseline."),
    seq_name: Optional[str] = typer.Option(None, "--seq", help="Sequence name for output files. Default: source file stem."),
    imgsz: int = typer.Option(1920, "--imgsz"),
    conf: float = typer.Option(0.1, "--conf", help="Detector floor. Keep it low: ByteTrack uses 0.1-0.5 dets to keep occluded players alive."),
    iou: float = typer.Option(0.7, "--iou", help="NMS IoU threshold."),
    classes: Optional[str] = typer.Option("person", "--classes", help="Classes to track, names or ids. 'all' for every class."),
    device: Optional[str] = typer.Option(None, "--device"),
    start: int = typer.Option(0, "--start", help="First frame index (0-based)."),
    end: Optional[int] = typer.Option(None, "--end", help="Stop before this frame index."),
    stride: int = typer.Option(1, "--stride", help="Track every Nth frame (tracker fps is adjusted)."),
    max_frames: Optional[int] = typer.Option(None, "--max-frames", help="Cap on frames processed (quick tests)."),
    save_video: bool = typer.Option(True, "--save-video/--no-save-video"),
    video_scale: float = typer.Option(0.5, "--video-scale"),
    # ByteTrack knobs (ignored by ul-* trackers, which read their own yaml)
    track_high: float = typer.Option(0.5, "--track-high", help="ByteTrack: score splitting high/low dets."),
    track_low: float = typer.Option(0.1, "--track-low", help="ByteTrack: dets below this are dropped."),
    new_track: float = typer.Option(0.6, "--new-track", help="ByteTrack: min score to start a track."),
    match: float = typer.Option(0.8, "--match", help="ByteTrack: max 1-IoU cost in the first association."),
    buffer: int = typer.Option(30, "--buffer", help="ByteTrack: frames (at 30fps) a lost track is kept for re-association."),
    # Identity (jersey OCR + team color), see identify/identity.py
    identify: bool = typer.Option(False, "--identify", help="Run the per-track identity state machine (OCR only on tracks whose number is in doubt)."),
    ocr: str = typer.Option("none", "--ocr", help="OCR backend: none | easyocr | parseq. 'none' still runs team color + state tracking."),
    ocr_weights: Optional[Path] = typer.Option(None, "--ocr-weights", help="Fine-tuned PARSeq weights (.pt state_dict, e.g. from notebooks/03_train_ocr_colab.ipynb); needs --ocr parseq. Default: pretrained PARSeq."),
    roster: Optional[Path] = typer.Option(None, "--roster", help='JSON {"home": [..], "away": [..]}; OCR reads not on it are discarded.'),
    teams: bool = typer.Option(True, "--teams/--no-teams", help="Split players into a white team (W) and an other-color team (C) by jersey color."),
    ocr_every: int = typer.Option(3, "--ocr-every", help="Min processed frames between OCR attempts on one track."),
    lock_reads: int = typer.Option(3, "--lock-reads", help="Agreeing reads needed to lock a number."),
    min_read_conf: float = typer.Option(0.5, "--min-read-conf", help="Ignore OCR reads below this confidence."),
    min_box_h: float = typer.Option(60.0, "--min-box-h", help="Skip OCR on boxes shorter than this (px)."),
    lock_weight: float = typer.Option(1.5, "--lock-weight", help="Summed vote weight (OCR conf x view quality) a number needs to lock."),
    good_box_h: float = typer.Option(150.0, "--good-box-h", help="Boxes at least this tall (px) get full size quality; 0 ignores size."),
    sharp_ref: float = typer.Option(0.3, "--sharp-ref", help="Crop sharpness that counts as fully sharp (~median on LiveBarn 4K); 0 ignores blur."),
    recheck_every: int = typer.Option(30, "--recheck-every", help="Re-read locked tracks every N processed frames, on good views only; 0 = never."),
    recheck_quality: float = typer.Option(0.6, "--recheck-quality", help="Min view quality (0-1) for a recheck read of a locked track."),
    class_check: bool = typer.Option(True, "--class-check/--no-class-check", help="Check each track's detector class before OCR; tracks of a --skip-classes class (e.g. referee) are never read."),
    skip_classes: str = typer.Option("referee", "--skip-classes", help="Classes the class check skips, names or ids. Names the model lacks (e.g. COCO has no referee) are ignored with a warning."),
    split: bool = typer.Option(True, "--split/--no-split", help="When a track switches players (a different number after a suspicion trigger, or a confident team flip), continue it under a new id so the old number stays with the old player."),
    unique_numbers: bool = typer.Option(True, "--unique-numbers/--no-unique-numbers", help="Two tracks on screen at once can't share a team and number: the first to lock it keeps it."),
    lock_span: int = typer.Option(10, "--lock-span", help="Processed frames a number's reads must span before it locks; 0 = off."),
    change_span: int = typer.Option(30, "--change-span", help="Processed frames a different number's reads must span before it replaces a track's number (split or reassign), so short bursts of confident misreads can't; 0 = off."),
) -> None:
    """Run detector + tracker over --source and write MOT-format tracks for hv-eval."""
    if not source.exists():
        typer.echo(f"error: source not found: {source}", err=True)
        raise typer.Exit(code=2)
    if tracker not in ALL_TRACKERS:
        typer.echo(f"error: --tracker must be one of {', '.join(ALL_TRACKERS)}", err=True)
        raise typer.Exit(code=2)
    if ("/" in model or "\\" in model) and not Path(model).exists():
        typer.echo(f"error: model not found: {model}", err=True)
        raise typer.Exit(code=2)

    if ocr_weights is not None and ocr != "parseq":
        typer.echo("error: --ocr-weights needs --ocr parseq", err=True)
        raise typer.Exit(code=2)
    if ocr_weights is not None and not ocr_weights.exists():
        typer.echo(f"error: OCR weights not found: {ocr_weights}", err=True)
        raise typer.Exit(code=2)

    if roster is not None and not roster.exists():
        typer.echo(f"error: roster not found: {roster}", err=True)
        raise typer.Exit(code=2)

    from track.harness import run_track  # lazy: pulls ultralytics

    kwargs = None
    if tracker == "bytetrack":
        kwargs = dict(track_high_thresh=track_high, track_low_thresh=track_low,
                      new_track_thresh=new_track, match_thresh=match, track_buffer=buffer)
    try:
        s = run_track(
            model_path=model, source=str(source), out_dir=str(out), tracker=tracker, seq_name=seq_name,
            imgsz=imgsz, conf=conf, iou=iou, classes=classes, device=device,
            start=start, end=end, stride=stride, max_frames=max_frames,
            save_video=save_video, video_scale=video_scale, tracker_kwargs=kwargs,
            identify=identify, ocr=ocr, ocr_weights=str(ocr_weights) if ocr_weights else None,
            roster=str(roster) if roster else None, teams=teams,
            identity_kwargs=dict(ocr_every=ocr_every, lock_reads=lock_reads,
                                 min_read_conf=min_read_conf, min_box_h=min_box_h,
                                 lock_weight=lock_weight, good_box_h=good_box_h, sharp_ref=sharp_ref,
                                 recheck_every=recheck_every, recheck_quality=recheck_quality,
                                 skip_classes=skip_classes if class_check else None,
                                 split=split, unique_numbers=unique_numbers,
                                 lock_span=lock_span, change_span=change_span),
        )
    except ValueError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=2)
    typer.echo(
        f"done: seq={s['seq']} frames={s['frames_processed']} boxes={s['boxes']} "
        f"ids={s['unique_ids']} mean_len={s['mean_track_len']} ({s['fps']} fps) -> {out}"
    )
    t = s["timing"]
    typer.echo(
        f"timing: total={t['total_s']}s mean={t['mean_ms_per_frame']}ms/frame "
        f"(excl. first {t['mean_ms_per_frame_excl_first']}ms) stages={t['mean_ms_by_stage']}"
    )
    if "identity" in s:
        i = s["identity"]
        typer.echo(f"identity: states={i['states']} ocr_crops={i['ocr_crops']} players={len(i['players'])}")


if __name__ == "__main__":
    app()
