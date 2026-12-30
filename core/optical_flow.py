"""Pyramidal Lucas-Kanade optical flow odometry fallback.

Tracks ground motion frame-to-frame when satellite feature matching temporarily
drops (e.g., motion blur, glare, clouds, or low-texture terrain).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class FlowEstimate:
    ok: bool
    dx_m: float = 0.0   # displacement in map East (+x)
    dy_m: float = 0.0   # displacement in map South (+y)
    tracked_points: int = 0
    confidence: float = 0.0


class OpticalFlowTracker:
    """Frame-to-frame visual displacement estimator in metric map coordinates."""

    def __init__(self, meters_per_px: float, max_corners: int = 160) -> None:
        self.meters_per_px = meters_per_px
        self.max_corners = max_corners
        self.prev_gray: np.ndarray | None = None
        self.prev_pts: np.ndarray | None = None

        self._feature_params = dict(
            maxCorners=max_corners,
            qualityLevel=0.025,
            minDistance=8,
            blockSize=7,
        )
        self._lk_params = dict(
            winSize=(17, 17),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )

    def reset(self) -> None:
        self.prev_gray = None
        self.prev_pts = None

    def update(self, frame_bgr: np.ndarray, heading_deg: float = 0.0) -> FlowEstimate:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr

        if self.prev_gray is None or self.prev_pts is None or len(self.prev_pts) < 18:
            self.prev_gray = gray
            self.prev_pts = cv2.goodFeaturesToTrack(gray, mask=None, **self._feature_params)
            return FlowEstimate(ok=False, tracked_points=0, confidence=0.0)

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.prev_pts, None, **self._lk_params
        )
        if next_pts is None or status is None:
            self.prev_gray = gray
            self.prev_pts = cv2.goodFeaturesToTrack(gray, mask=None, **self._feature_params)
            return FlowEstimate(ok=False, tracked_points=0, confidence=0.0)

        good_prev = self.prev_pts[status == 1]
        good_next = next_pts[status == 1]
        count = len(good_next)

        if count < 10:
            self.prev_gray = gray
            self.prev_pts = cv2.goodFeaturesToTrack(gray, mask=None, **self._feature_params)
            return FlowEstimate(ok=False, tracked_points=count, confidence=0.0)

        # Robust median pixel shift (static ground moves opposite to UAV motion)
        flow = good_next - good_prev
        cam_shift_x = -float(np.median(flow[:, 0]))
        cam_shift_y = -float(np.median(flow[:, 1]))

        # Rotate camera displacement back into map frame using heading
        # Note: cv2.getRotationMatrix2D(+heading_deg) rotates CCW in image y-down coords,
        # which maps map vector -> camera frame via R(+heading). Inverse is R(-heading).
        rad = math.radians(heading_deg)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        map_dx_px = cos_a * cam_shift_x - sin_a * cam_shift_y
        map_dy_px = sin_a * cam_shift_x + cos_a * cam_shift_y

        dx_m = map_dx_px * self.meters_per_px
        dy_m = map_dy_px * self.meters_per_px

        # Replenish features when count drops to keep tracking healthy
        self.prev_gray = gray
        if count < 55:
            self.prev_pts = cv2.goodFeaturesToTrack(gray, mask=None, **self._feature_params)
        else:
            self.prev_pts = good_next.reshape(-1, 1, 2)

        confidence = float(np.clip(count / 80.0, 0.0, 1.0))
        return FlowEstimate(ok=True, dx_m=dx_m, dy_m=dy_m, tracked_points=count, confidence=confidence)
