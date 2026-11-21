"""MOTChallenge / SoccerNet-Tracking file formats.

SoccerNet-Tracking sequence layout (we mirror it for hockey clips)::

    <split>/<SEQ_NAME>/
        img1/000001.jpg ...      # 1-based frame numbering
        gt/gt.txt                # ground truth (from annotation, e.g. CVAT "MOT 1.1" export)
        det/det.txt              # optional public detections
        seqinfo.ini              # name, frameRate, seqLength, imWidth, imHeight, imExt, imDir
        gameinfo.ini             # tracklet id -> role/team/jersey (player, goalie, referee, puck)

Every .txt row is::

    frame, id, bb_left, bb_top, bb_width, bb_height, conf, x, y, z

* ``frame`` is 1-based. ``id`` is -1 for raw detections.
* In tracker output ``conf`` is the score; ``x, y, z`` are -1 (we store the class id in ``x``
  so multi-class runs, e.g. players + puck, can be split later).
* In gt, ``conf == 0`` marks a box to ignore.
"""
from __future__ import annotations

import configparser
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


def write_mot(path: str | Path, rows: Iterable[Sequence[float]]) -> int:
    """Write rows of (frame, id, x, y, w, h, conf[, cls]). Returns the number of rows written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            frame, tid, x, y, w, h, conf = r[:7]
            cls = int(r[7]) if len(r) > 7 else -1
            f.write(f"{int(frame)},{int(tid)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{conf:.4f},{cls},-1,-1\n")
            n += 1
    return n


def read_mot(path: str | Path) -> np.ndarray:
    """Read a MOT .txt into an (N, 10) float array (missing trailing columns padded with -1)."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return np.zeros((0, 10), dtype=np.float64)
    arr = np.loadtxt(path, delimiter=",", ndmin=2)
    if arr.shape[1] < 10:
        arr = np.hstack([arr, -np.ones((arr.shape[0], 10 - arr.shape[1]))])
    return arr[:, :10]


def write_seqinfo(
    seq_dir: str | Path,
    *,
    name: str,
    fps: float,
    n_frames: int,
    width: int,
    height: int,
    im_dir: str = "img1",
    im_ext: str = ".jpg",
) -> Path:
    seq_dir = Path(seq_dir)
    seq_dir.mkdir(parents=True, exist_ok=True)
    cp = configparser.ConfigParser()
    cp.optionxform = str  # keep camelCase keys
    cp["Sequence"] = {
        "name": name,
        "imDir": im_dir,
        "frameRate": f"{fps:g}",
        "seqLength": str(n_frames),
        "imWidth": str(width),
        "imHeight": str(height),
        "imExt": im_ext,
    }
    p = seq_dir / "seqinfo.ini"
    with p.open("w", encoding="utf-8") as f:
        cp.write(f)
    return p


def read_seqinfo(seq_dir: str | Path) -> dict[str, str]:
    cp = configparser.ConfigParser()
    cp.optionxform = str
    cp.read(Path(seq_dir) / "seqinfo.ini", encoding="utf-8")
    return dict(cp["Sequence"]) if cp.has_section("Sequence") else {}
