"""CLEAR-MOT (MOTA, MOTP, IDSW) and identity (IDF1) metrics for MOT-format tracks.

SoccerNet-Tracking ranks by HOTA (computed with TrackEval). These two are self-contained and
enough to compare tracker variants while we build ground truth; HOTA via TrackEval is a TODO
once there is a labeled split (our files already follow the layout TrackEval expects).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from hockey_vision.track.matching import iou_matrix


@dataclass
class Counts:
    n_gt: int = 0
    n_pred: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    idsw: int = 0
    iou_sum: float = 0.0
    idtp: int = 0
    n_gt_ids: int = 0
    n_pred_ids: int = 0
    frames: int = 0

    def __iadd__(self, o: "Counts") -> "Counts":
        for k in self.__dataclass_fields__:
            setattr(self, k, getattr(self, k) + getattr(o, k))
        return self

    def summary(self) -> dict:
        n_gt = max(self.n_gt, 1)
        idfn = self.n_gt - self.idtp
        idfp = self.n_pred - self.idtp
        return {
            "MOTA": 1.0 - (self.fn + self.fp + self.idsw) / n_gt,
            "MOTP": self.iou_sum / self.tp if self.tp else 0.0,
            "IDF1": 2 * self.idtp / max(2 * self.idtp + idfp + idfn, 1),
            "IDP": self.idtp / max(self.n_pred, 1),
            "IDR": self.idtp / n_gt,
            "Recall": self.tp / n_gt,
            "Precision": self.tp / max(self.tp + self.fp, 1),
            "IDSW": self.idsw,
            "FP": self.fp,
            "FN": self.fn,
            "GT_IDs": self.n_gt_ids,
            "Pred_IDs": self.n_pred_ids,
            "Frames": self.frames,
        }


def _boxes(rows: np.ndarray) -> np.ndarray:
    x, y, w, h = rows[:, 2], rows[:, 3], rows[:, 4], rows[:, 5]
    return np.stack([x, y, x + w, y + h], axis=1)


def evaluate_sequence(gt: np.ndarray, pred: np.ndarray, iou_thresh: float = 0.5) -> Counts:
    """gt/pred: (N, >=6) MOT rows. GT rows with conf == 0 are ignored.

    Frames evaluated are the union of frames that have GT or predictions, so if you track with
    ``--stride`` make sure the GT only covers the frames you tracked.
    """
    gt = gt[gt[:, 6] != 0] if len(gt) else gt
    c = Counts()
    gt_by_f: dict[int, np.ndarray] = defaultdict(lambda: np.zeros((0, 10)))
    pr_by_f: dict[int, np.ndarray] = defaultdict(lambda: np.zeros((0, 10)))
    for f in np.unique(gt[:, 0]).astype(int) if len(gt) else []:
        gt_by_f[f] = gt[gt[:, 0] == f]
    for f in np.unique(pred[:, 0]).astype(int) if len(pred) else []:
        pr_by_f[f] = pred[pred[:, 0] == f]

    last_match: dict[int, int] = {}  # gt id -> pred id it was last matched to
    pair_hits: dict[tuple[int, int], int] = defaultdict(int)

    for f in sorted(set(gt_by_f) | set(pr_by_f)):
        g, p = gt_by_f[f], pr_by_f[f]
        c.frames += 1
        c.n_gt += len(g)
        c.n_pred += len(p)
        if len(g) == 0 or len(p) == 0:
            c.fp += len(p)
            c.fn += len(g)
            continue
        ious = iou_matrix(_boxes(g), _boxes(p))
        gid, pid = g[:, 1].astype(int), p[:, 1].astype(int)

        # IDF1 bookkeeping: every (gt, pred) pair overlapping enough in this frame
        for i, j in zip(*np.nonzero(ious >= iou_thresh)):
            pair_hits[(gid[i], pid[j])] += 1

        # CLEAR-MOT: prefer keeping last frame's correspondences, then Hungarian on IoU
        cost = 1.0 - ious
        for i in range(len(g)):
            if gid[i] in last_match:
                cost[i, pid == last_match[gid[i]]] -= 1.0
        cost[ious < iou_thresh] = 1e6
        rows, cols = linear_sum_assignment(cost)
        matched = [(r, k) for r, k in zip(rows, cols) if ious[r, k] >= iou_thresh]
        for r, k in matched:
            prev = last_match.get(gid[r])
            if prev is not None and prev != pid[k]:
                c.idsw += 1
            last_match[gid[r]] = pid[k]
            c.iou_sum += ious[r, k]
        c.tp += len(matched)
        c.fp += len(p) - len(matched)
        c.fn += len(g) - len(matched)

    # IDF1: one-to-one gt-id <-> pred-id assignment maximizing co-occurring matches
    g_ids = sorted({int(i) for i in gt[:, 1]}) if len(gt) else []
    p_ids = sorted({int(i) for i in pred[:, 1]}) if len(pred) else []
    c.n_gt_ids, c.n_pred_ids = len(g_ids), len(p_ids)
    if g_ids and p_ids and pair_hits:
        gi = {v: k for k, v in enumerate(g_ids)}
        pi = {v: k for k, v in enumerate(p_ids)}
        M = np.zeros((len(g_ids), len(p_ids)))
        for (a, b), n in pair_hits.items():
            M[gi[a], pi[b]] = n
        r, k = linear_sum_assignment(-M)
        c.idtp = int(M[r, k].sum())
    return c
