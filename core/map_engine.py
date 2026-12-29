"""Offline map storage, local ROI cropping, and exact coordinate conversions.

Local ENU metric frame convention:
  - Origin (0, 0) is at the map's north-west corner (pixel 0, 0).
  - +x points East (increasing pixel column).
  - +y points South (increasing pixel row) to stay aligned with image coords.
  - Geographic WGS84 (lat, lon) uses equirectangular approximation accurate to
    sub-decimeter scale across a few kilometers.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class ROICrop:
    image: np.ndarray
    gray: np.ndarray
    origin_px: tuple[int, int]  # top-left (x0, y0) in full map pixels


class MapEngine:
    """Manages a calibrated offline satellite mosaic and coordinate transforms."""

    def __init__(self, image_path: str | Path, meta_path: str | Path) -> None:
        self.image_path = Path(image_path)
        self.meta_path = Path(meta_path)

        if not self.image_path.exists():
            raise FileNotFoundError(f"Offline map image not found: {self.image_path}")
        if not self.meta_path.exists():
            raise FileNotFoundError(f"Offline map metadata not found: {self.meta_path}")

        self.meta: dict = json.loads(self.meta_path.read_text(encoding="utf-8"))
        img = cv2.imread(str(self.image_path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to decode map image: {self.image_path}")

        self.image_bgr: np.ndarray = img
        self.gray: np.ndarray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.height_px, self.width_px = img.shape[:2]

        self.meters_per_px: float = float(self.meta["meters_per_px"])
        self.width_m: float = self.width_px * self.meters_per_px
        self.height_m: float = self.height_px * self.meters_per_px

        self.center_lat: float = float(self.meta["center_lat"])
        self.center_lon: float = float(self.meta["center_lon"])
        self.nw_lat: float = float(self.meta["nw_lat"])
        self.nw_lon: float = float(self.meta["nw_lon"])

        self._m_per_deg_lat = 110574.0
        self._m_per_deg_lon = 111320.0 * math.cos(math.radians(self.center_lat))

    # --- Coordinate conversions ---

    def px_to_meters(self, px_x: float, px_y: float) -> tuple[float, float]:
        return px_x * self.meters_per_px, px_y * self.meters_per_px

    def meters_to_px(self, x_m: float, y_m: float) -> tuple[float, float]:
        return x_m / self.meters_per_px, y_m / self.meters_per_px

    def meters_to_latlon(self, x_m: float, y_m: float) -> tuple[float, float]:
        lat = self.nw_lat - (y_m / self._m_per_deg_lat)
        lon = self.nw_lon + (x_m / self._m_per_deg_lon)
        return lat, lon

    def latlon_to_meters(self, lat: float, lon: float) -> tuple[float, float]:
        x_m = (lon - self.nw_lon) * self._m_per_deg_lon
        y_m = (self.nw_lat - lat) * self._m_per_deg_lat
        return x_m, y_m

    def px_to_latlon(self, px_x: float, px_y: float) -> tuple[float, float]:
        return self.meters_to_latlon(*self.px_to_meters(px_x, px_y))

    def latlon_to_px(self, lat: float, lon: float) -> tuple[float, float]:
        return self.meters_to_px(*self.latlon_to_meters(lat, lon))

    def clamp_meters(self, x_m: float, y_m: float, margin_m: float = 0.0) -> tuple[float, float]:
        cx = max(margin_m, min(self.width_m - margin_m, x_m))
        cy = max(margin_m, min(self.height_m - margin_m, y_m))
        return cx, cy

    # --- ROI cropping ---

    def crop_roi_px(
        self, center_px_x: float, center_px_y: float, width_px: int, height_px: int
    ) -> ROICrop:
        half_w = width_px // 2
        half_h = height_px // 2

        x0 = max(0, int(round(center_px_x)) - half_w)
        y0 = max(0, int(round(center_px_y)) - half_h)
        x1 = min(self.width_px, x0 + width_px)
        y1 = min(self.height_px, y0 + height_px)

        # Keep full requested dimensions when touching right/bottom borders
        if x1 - x0 < width_px:
            x0 = max(0, x1 - width_px)
        if y1 - y0 < height_px:
            y0 = max(0, y1 - height_px)

        return ROICrop(
            image=self.image_bgr[y0:y1, x0:x1],
            gray=self.gray[y0:y1, x0:x1],
            origin_px=(x0, y0),
        )

    def crop_roi_meters(
        self, center_x_m: float, center_y_m: float, width_m: float, height_m: float
    ) -> ROICrop:
        px_x, px_y = self.meters_to_px(center_x_m, center_y_m)
        w_px = max(64, int(round(width_m / self.meters_per_px)))
        h_px = max(64, int(round(height_m / self.meters_per_px)))
        return self.crop_roi_px(px_x, px_y, w_px, h_px)

    def summary(self) -> dict:
        return {
            **self.meta,
            "width_px": self.width_px,
            "height_px": self.height_px,
            "width_m": round(self.width_m, 2),
            "height_m": round(self.height_m, 2),
        }
