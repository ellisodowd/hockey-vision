"""`hv-label`: sample frames from game videos, label them in the browser, export a YOLO dataset.

Just run `hv-label`: it opens the labeler in your browser, where you can add games from data/,
label, and export. The subcommands below do the same things from the command line.

    hv-label add    --project data/labeling --video data/game.mp4 --game ucsd_1106 --n 200
    hv-label serve  --project data/labeling            # open http://127.0.0.1:8765
    hv-label status --project data/labeling
    hv-label export --project data/labeling --out datasets/hockey --test-game ucla_1114
    hv-label ocr-crops                                  # jersey crops for OCR, reviewed at /ocr
    hv-label ocr-export --out datasets/ocr
"""
from __future__ import annotations

import webbrowser
from pathlib import Path
from typing import Optional

import typer

from label.project import LabelError, load_project, parse_time, progress  # noqa: F401 (parse_time re-exported)

app = typer.Typer(add_completion=False, help=__doc__)

DEFAULT_PROJECT = Path("data/labeling")
DEFAULT_DATA = Path("data")


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """With no command: open the labeler (same as `hv-label serve`)."""
    if ctx.invoked_subcommand is None:
        serve(project=DEFAULT_PROJECT, data=DEFAULT_DATA, port=8765, open_browser=True)


def _fail(msg: str) -> None:
    typer.echo(f"error: {msg}", err=True)
    raise typer.Exit(code=2)


@app.command()
def add(
    project: Path = typer.Option(DEFAULT_PROJECT, "--project", help="Project folder (created if missing)."),
    video: Path = typer.Option(..., "--video", help="Game video (LiveBarn or broadcast)."),
    game: str = typer.Option(..., "--game", help="Short game name, e.g. ucsd_1106. Used for the train/test split."),
    n: int = typer.Option(200, "--n", help="Number of frames to spread evenly over the video."),
    start: str = typer.Option("0", "--start", help="Start time, seconds or H:MM:SS (skip warmups)."),
    end: Optional[str] = typer.Option(None, "--end", help="End time, seconds or H:MM:SS. Default: end of video."),
    min_change: float = typer.Option(0.3, "--min-change", help="Skip frames where under this % of pixels changed since the previous pick (0 = keep all)."),
    prelabel: bool = typer.Option(True, "--prelabel/--no-prelabel", help="Pre-fill boxes with detector boxes."),
    model: str = typer.Option("", "--model", help="Pre-label detector. Default: newest out/best_v<N>.pt, else yolo26n.pt (COCO person)."),
    conf: float = typer.Option(0.25, "--conf", help="Min detector score for a pre-labeled box."),
    imgsz: Optional[int] = typer.Option(None, "--imgsz", help="Detector input size. Default: 1280 for fine-tuned models, else the video width up to 1920."),
) -> None:
    """Sample frames from a video into the project, optionally pre-labeled by YOLO."""
    from label.sample import add_video

    if not video.exists():
        _fail(f"video not found: {video}")
    detect = None
    if prelabel:
        from label.models import ProjectDetector, resolve_model
        from label.sample import default_prelabel_model, probe_video

        model = model or default_prelabel_model()
        typer.echo(f"pre-labeling with {model}")
        try:
            detect = ProjectDetector(resolve_model(model, "."), width=imgsz or probe_video(video)["width"], conf=conf)
        except LabelError as e:
            _fail(str(e))
    try:
        add_video(project, video, game, n=n, start_s=parse_time(start),
                  end_s=parse_time(end) if end else None, min_change=min_change,
                  detect=detect, prelabel_conf=conf)
    except (LabelError, ValueError) as e:
        _fail(str(e))


@app.command()
def serve(
    project: Path = typer.Option(DEFAULT_PROJECT, "--project", help="Project folder (created if missing)."),
    data: Path = typer.Option(DEFAULT_DATA, "--data", help="Folder the page lists game videos from."),
    port: int = typer.Option(8765, "--port", help="Port; the next free one is used if it's taken."),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open the labeler in a browser."),
) -> None:
    """Run the labeling page on http://127.0.0.1:<port>. Saves to project.json as you go."""
    from label.server import make_server

    httpd = None
    for p in range(port, port + 20):
        try:
            httpd = make_server(project, port=p, data_dir=data)
            break
        except OSError:
            continue
        except LabelError as e:
            _fail(str(e))
    if httpd is None:
        _fail(f"ports {port}-{port + 19} are all in use")
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    typer.echo(f"labeling {project} at {url}  (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


@app.command()
def status(project: Path = typer.Option(DEFAULT_PROJECT, "--project")) -> None:
    """Show labeling progress per game, and how often reviewers kept AI labels."""
    from label.project import ai_agreement

    proj = load_project(project)
    p = progress(proj)
    typer.echo(f"{p['done']}/{p['total']} frames done" + (f" ({p['removed']} removed)" if p["removed"] else ""))
    for game, g in sorted(p["by_game"].items()):
        typer.echo(f"  {game}: {g['done']}/{g['total']}")
    if p["by_labeler"]:
        typer.echo("Done frames by labeler:")
        for who, n in sorted(p["by_labeler"].items(), key=lambda kv: -kv[1]):
            typer.echo(f"  {who}: {n}")
    waiting = sum(1 for f in proj["frames"] if f["status"] == "todo" and "autolabel" in f)
    a = ai_agreement(proj)
    if waiting or a["boxes"]:
        typer.echo(f"AI-labeled frames waiting for review: {waiting}")
    if a["boxes"]:
        pct = lambda v: "n/a" if v is None else f"{v:.0%}"  # noqa: E731
        typer.echo(f"Reviewed AI boxes: {a['boxes']}; kept class {pct(a['cls'])}, team {pct(a['team'])}, number {pct(a['number'])}")


@app.command("ocr-crops")
def ocr_crops(
    project: Path = typer.Option(DEFAULT_PROJECT, "--project"),
    model: str = typer.Option("", "--model", help="Detector for tracking. Default: out/best.pt if it exists, else yolo26n.pt."),
    window: float = typer.Option(2.0, "--window", help="Seconds tracked before and after each labeled frame."),
    step: int = typer.Option(15, "--step", help="Save a crop every N video frames (15 = every 0.5 s at 30 fps)."),
    game: list[str] = typer.Option([], "--game", help="Only these games (repeatable)."),
    redo: bool = typer.Option(False, "--redo", help="Re-process frames that already have crops."),
    ocr: str = typer.Option("", "--ocr", help="Also read every crop's number with PARSeq: a checkpoint path, e.g. "
                            "models/parseq_ft_v1_time.pt, or 'parseq-pretrained'. Shown next to each crop at /ocr."),
) -> None:
    """Track each labeled player around their done frame and save torso crops for OCR review (page: /ocr)."""
    from tqdm import tqdm

    from label.ocr import generate_crops

    if not model:
        model = "out/best.pt" if Path("out/best.pt").exists() else "yolo26n.pt"
    bar = tqdm(unit="frame")

    def prog(i, n, fid):
        bar.total = n
        bar.n = i
        bar.refresh()

    try:
        r = generate_crops(project, model=model, window_s=window, step=step, games=game or None,
                           redo=redo, progress=prog)
    except LabelError as e:
        _fail(str(e))
    bar.close()
    typer.echo(f"{r['new_crops']} new crops from {r['frames']} frames; {r['crops']} crops total, "
               f"{r['reviewed']} reviewed. Review them at /ocr in the labeler.")
    if ocr:
        from identify.ocr import PARSeqBackend
        from label.models import resolve_ocr_model
        from label.ocr import read_numbers

        try:
            ckpt = resolve_ocr_model(ocr, ".")
        except LabelError as e:
            _fail(str(e))
        bar = tqdm(unit="crop", desc=f"reading with {Path(ocr).name}")
        rr = read_numbers(project, PARSeqBackend(checkpoint=ckpt), ocr, progress=prog)
        bar.close()
        typer.echo(f"{Path(ocr).name} read {rr['read']} crops ({rr['with_number']} with a number).")


@app.command("ocr-export")
def ocr_export(
    project: Path = typer.Option(DEFAULT_PROJECT, "--project"),
    out: Path = typer.Option(Path("datasets/ocr"), "--out"),
    test_game: list[str] = typer.Option([], "--test-game"),
    val_game: list[str] = typer.Option([], "--val-game"),
    val_frac: float = typer.Option(0.15, "--val-frac"),
    include_unknown: bool = typer.Option(True, "--include-unknown/--readable-only"),
) -> None:
    """Write reviewed crops to <out>/<split>/ with labels.csv (path,label,...)."""
    from label.ocr import export_ocr

    try:
        s = export_ocr(project, out, test_games=test_game, val_games=val_game, val_frac=val_frac,
                       include_unknown=include_unknown)
    except LabelError as e:
        _fail(str(e))
    for split, c in s["splits"].items():
        typer.echo(f"  {split}: {c['crops']} crops ({c['readable']} readable)")
    typer.echo(f"wrote {out}/labels.csv")


@app.command("mcp-config")
def mcp_config() -> None:
    """Print the MCP server entry to paste into Antigravity (or any MCP client)."""
    import json
    import shutil
    import sys

    exe = Path(sys.executable).with_name("hv-label-mcp")
    cmd = str(exe) if exe.exists() else (shutil.which("hv-label-mcp") or "hv-label-mcp")
    typer.echo(json.dumps({"mcpServers": {"hockey-labeler": {"command": cmd}}}, indent=2))
    typer.echo("\nKeep the labeler running (./setup.sh or hv-label) while the agent works.", err=True)


@app.command()
def export(
    project: list[Path] = typer.Option([DEFAULT_PROJECT], "--project", help="Project folder; repeat to merge several labelers' projects."),
    out: Path = typer.Option(Path("datasets/hockey"), "--out", help="Dataset folder."),
    test_game: list[str] = typer.Option([], "--test-game", help="Game(s) held out for testing (repeatable)."),
    val_game: list[str] = typer.Option([], "--val-game", help="Game(s) used for validation (repeatable)."),
    val_frac: float = typer.Option(0.15, "--val-frac", help="Without --val-game: last fraction of each training game's frames used for validation."),
    include_todo: bool = typer.Option(False, "--include-todo", help="Also export frames not marked done (not recommended)."),
) -> None:
    """Write a YOLO dataset (images/, labels/, hockey.yaml) plus identities.csv."""
    from label.export import check_dataset, export_dataset

    try:
        s = export_dataset(project, out, test_games=test_game, val_games=val_game,
                           val_frac=val_frac, include_todo=include_todo)
    except LabelError as e:
        _fail(str(e))
    for split, c in s["splits"].items():
        typer.echo(f"  {split}: {c['frames']} frames, {c['boxes']} boxes")
    typer.echo(f"wrote {out}/hockey.yaml and {out}/identities.csv ({s['boxes_with_identity']} boxes)")
    warning = check_dataset(s)
    if warning:
        typer.echo(f"warning: {warning}", err=True)


@app.command("build-web")
def build_web_cmd(
    out: Path = typer.Option(Path("out/web-labeler"), "--out", help="Folder to upload to a static host."),
    model: Optional[Path] = typer.Option(None, "--model", help="Detector .pt or .onnx. Default: the newest out/best_v<N>.pt."),
) -> None:
    """Build the in-browser labeler: a static site labelers open with no install. Upload the folder anywhere."""
    from label.local_import import build_web
    from label.sample import default_prelabel_model

    m = model or Path(default_prelabel_model())
    try:
        d = build_web(out, m)
    except LabelError as e:
        _fail(str(e))
    typer.echo(f"wrote {d}/ (detector: {m.name}). Upload the folder to a static host, e.g. drag it onto app.netlify.com/drop.")
    typer.echo("Test locally first: python -m http.server -d " + str(d) + " 8800, then open http://localhost:8800")


@app.command("import")
def import_cmd(
    labels: list[Path] = typer.Argument(..., help="Labels file(s) downloaded from the in-browser labeler."),
    video: list[str] = typer.Option(..., "--video", help="The game video, or GAME=PATH when a file has several games (repeatable)."),
    project: Path = typer.Option(DEFAULT_PROJECT, "--project"),
    include_todo: bool = typer.Option(False, "--include-todo", help="Also import frames not marked done."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace frames already in the project."),
) -> None:
    """Add labels made in the in-browser labeler to the project, taking the frames from your copy of the video."""
    from label.local_import import import_labels

    vids: dict[Optional[str], str] = {}
    for v in video:
        game, sep, path = v.partition("=")
        if sep and not Path(v).exists():
            vids[game] = path
        else:
            vids[None] = v
    try:
        for f in labels:
            s = import_labels(f, project, vids, include_todo=include_todo, overwrite=overwrite, log=typer.echo)
            typer.echo(f"{f.name}: labeler {s['labeler'] or '(unnamed)'}")
    except (LabelError, OSError, ValueError) as e:
        _fail(str(e))


if __name__ == "__main__":
    app()
