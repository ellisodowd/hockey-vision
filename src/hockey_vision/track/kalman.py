"""Constant-velocity Kalman filter over boxes, as in SORT / DeepSORT / ByteTrack.

State is ``[cx, cy, a, h, vcx, vcy, va, vh]`` (center, aspect ratio w/h, height, and their
velocities). Noise scales with box height, so far-away (small) players get proportionally less
process noise than near ones.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg


def xyxy_to_xyah(b: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = b[:4]
    w, h = x2 - x1, y2 - y1
    return np.array([x1 + w / 2, y1 + h / 2, w / max(h, 1e-6), h], dtype=np.float64)


def xyah_to_xyxy(s: np.ndarray) -> np.ndarray:
    cx, cy, a, h = s[:4]
    w = a * h
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float64)


class KalmanFilterXYAH:
    def __init__(self, std_weight_position: float = 1 / 20, std_weight_velocity: float = 1 / 160) -> None:
        ndim, dt = 4, 1.0
        self._F = np.eye(2 * ndim)
        for i in range(ndim):
            self._F[i, ndim + i] = dt
        self._H = np.eye(ndim, 2 * ndim)
        self._wp = std_weight_position
        self._wv = std_weight_velocity

    def initiate(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.r_[z, np.zeros(4)]
        h = z[3]
        std = [2 * self._wp * h, 2 * self._wp * h, 1e-2, 2 * self._wp * h,
               10 * self._wv * h, 10 * self._wv * h, 1e-5, 10 * self._wv * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        std = [self._wp * h, self._wp * h, 1e-2, self._wp * h,
               self._wv * h, self._wv * h, 1e-5, self._wv * h]
        Q = np.diag(np.square(std))
        return self._F @ mean, self._F @ cov @ self._F.T + Q

    def project(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        R = np.diag(np.square([self._wp * h, self._wp * h, 1e-1, self._wp * h]))
        return self._H @ mean, self._H @ cov @ self._H.T + R

    def update(self, mean: np.ndarray, cov: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        proj_mean, proj_cov = self.project(mean, cov)
        chol = scipy.linalg.cho_factor(proj_cov, lower=True, check_finite=False)
        K = scipy.linalg.cho_solve(chol, (cov @ self._H.T).T, check_finite=False).T
        new_mean = mean + K @ (z - proj_mean)
        new_cov = cov - K @ proj_cov @ K.T
        return new_mean, new_cov
