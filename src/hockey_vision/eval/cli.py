"""`hv-eval` console script: score tracker output against SoccerNet-layout ground truth."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True)

_COLS = ("MOTA", "IDF1", "MOTP", "Recall", "Precision", "IDSW", "FP", "FN", "GT_IDs", "Pred_IDs")


def _fmt(d: dict) -> str:
    return "  ".join(f"{d[k]:.3f}" if isinstance(d[k], float) else f"{d[k]}" for k in _COLS)


@app.callback(invoke_without_command=True)
def main(
    gt: Path = typer.Option(..., "--gt", help="Split dir with <seq>/gt/gt.txt (SoccerNet layout), or a single gt.txt."),
    pred: Path = typer.Option(..., "--pred", help="Dir with <seq>.txt from hv-track, or a single .txt."),
    iou_thresh: float = typer.Option(0.5, "--iou-thresh"),
    out: Optional[Path] = typer.Option(None, "--out", help="Write per-sequence + combined metrics JSON here."),
) -> None:
    """Compute MOTA / IDF1 / IDSW per sequence and combined."""
    from hockey_vision.eval.metrics import Counts, evaluate_sequence
    from hockey_vision.mot_format import read_mot

    if gt.is_file():
        pairs = [(pred.stem if pred.is_file() else gt.parent.parent.name, gt, pred if pred.is_file() else None)]
    else:
        pairs = [(d.name, d / "gt" / "gt.txt", None) for d in sorted(gt.iterdir()) if (d / "gt" / "gt.txt").exists()]
    if not pairs:
        typer.echo(f"error: no <seq>/gt/gt.txt found under {gt}", err=True)
        raise typer.Exit(code=2)

    total, results = Counts(), {}
    typer.echo(f"{'seq':<24}" + "  ".join(_COLS))
    for seq, gt_path, pred_path in pairs:
        pred_path = pred_path or pred / f"{seq}.txt"
        if not pred_path.exists():
            typer.echo(f"{seq:<24}missing prediction {pred_path}", err=True)
            continue
        c = evaluate_sequence(read_mot(gt_path), read_mot(pred_path), iou_thresh)
        total += c
        results[seq] = c.summary()
        typer.echo(f"{seq:<24}" + _fmt(results[seq]))
    if not results:
        raise typer.Exit(code=1)
    results["COMBINED"] = total.summary()
    typer.echo(f"{'COMBINED':<24}" + _fmt(results["COMBINED"]))
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    app()
