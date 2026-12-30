"""Simulated downward UAV camera source over the calibrated offline map.

Generates realistic nadir camera views with heading rotation, subtle altitude
scale jitter, lighting/contrast shifts, blur, and sensor noise so visual
matching is genuinely tested without trivial pixel-copy cheating.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from core.map_engine import MapEngine


@dataclass
class CameraFrame:
    frame_bgr: np.ndarray
    timestamp_s: float
    # Ground-truth values are used ONLY for evaluation & GPS-attack simulation.
    # VisualMatcher, OpticalFlowTracker, EKF, and SpoofDetector must NEVER cheat with these.
    true_x_m: float
    true_y_m: float
    true_vx_mps: float
    true_vy_mps: float
    heading_deg: float
    altitude_m: float
    perturbed: bool = True


def default_patrol_waypoints(map_engine: MapEngine) -> list[tuple[float, float]]:
    """Default fractional patrol loop scaled to any calibrated offline map."""
    w = map_engine.width_m
    h = map_engine.height_m
    fracs = [
        (0.24, 0.36),
        (0.50, 0.30),
        (0.74, 0.42),
        (0.68, 0.70),
        (0.42, 0.72),
        (0.26, 0.56),
    ]
    return [(fx * w, fy * h) for fx, fy in fracs]


class SimulatedFlightSource:
    """Flies a virtual UAV along waypoints (or manual velocity) and renders camera frames."""

    def __init__(
        self,
        map_engine: MapEngine,
        frame_width: int = 320,
        frame_height: int = 240,
        altitude_m: float = 120.0,
        cruise_speed_mps: float = 18.0,
        seed: int = 2026,
        enable_perturbations: bool = True,
    ) -> None:
        self.map_engine = map_engine
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.altitude_m = altitude_m
        self.cruise_speed_mps = cruise_speed_mps
        self.enable_perturbations = enable_perturbations
        self._seed = seed
        self.rng = np.random.default_rng(seed)

        self.waypoints: list[tuple[float, float]] = default_patrol_waypoints(map_engine)
        self._wp_index = 1
        self.manual_target: tuple[float, float] | None = None
        self.manual_velocity: tuple[float, float] | None = None

        self.margin_m = max(frame_width, frame_height) * map_engine.meters_per_px * 0.85
        start_x, start_y = self.waypoints[0]
        self.x_m, self.y_m = map_engine.clamp_meters(start_x, start_y, self.margin_m)
        self.vx_mps = 0.0
        self.vy_mps = 0.0
        self.heading_deg = 0.0
        self.timestamp_s = 0.0
        self._step_count = 0

        # Ground sample distance (meters per camera pixel)
        self.gsd_m_per_px = map_engine.meters_per_px

    def set_waypoint(self, x_m: float, y_m: float) -> None:
        """Click-to-fly override target."""
        self.manual_target = self.map_engine.clamp_meters(x_m, y_m, self.margin_m)
        self.manual_velocity = None

    def set_manual_velocity(self, vx_mps: float, vy_mps: float) -> None:
        """Keyboard steering override (arrow keys / WASD)."""
        speed = math.hypot(vx_mps, vy_mps)
        if speed < 0.1:
            self.manual_velocity = None
            return
        scale = min(1.0, (self.cruise_speed_mps * 1.4) / speed)
        self.manual_velocity = (vx_mps * scale, vy_mps * scale)
        self.manual_target = None

    def resume_patrol(self) -> None:
        self.manual_target = None
        self.manual_velocity = None

    def reset(self) -> None:
        self._wp_index = 1
        self.manual_target = None
        self.manual_velocity = None
        self.rng = np.random.default_rng(self._seed)
        self.x_m, self.y_m = self.map_engine.clamp_meters(*self.waypoints[0], self.margin_m)
        self.vx_mps = 0.0
        self.vy_mps = 0.0
        self.heading_deg = 0.0
        self.timestamp_s = 0.0
        self._step_count = 0

    def _update_kinematics(self, dt_s: float) -> None:
        if self.manual_velocity is not None:
            target_vx, target_vy = self.manual_velocity
        else:
            if self.manual_target is not None:
                tx, ty = self.manual_target
            else:
                tx, ty = self.waypoints[self._wp_index % len(self.waypoints)]

            dx = tx - self.x_m
            dy = ty - self.y_m
            dist = math.hypot(dx, dy)
            if dist < 14.0:
                if self.manual_target is not None:
                    self.manual_target = None
                else:
                    self._wp_index = (self._wp_index + 1) % len(self.waypoints)
                tx, ty = self.waypoints[self._wp_index % len(self.waypoints)]
                dx = tx - self.x_m
                dy = ty - self.y_m
                dist = max(1e-3, math.hypot(dx, dy))

            speed = min(self.cruise_speed_mps, max(4.0, dist * 0.6))
            target_vx = (dx / dist) * speed
            target_vy = (dy / dist) * speed

        # Smooth inertia so turns look aircraft-like
        alpha = min(1.0, dt_s * 3.0)
        self.vx_mps = (1.0 - alpha) * self.vx_mps + alpha * target_vx
        self.vy_mps = (1.0 - alpha) * self.vy_mps + alpha * target_vy

        next_x = self.x_m + self.vx_mps * dt_s
        next_y = self.y_m + self.vy_mps * dt_s
        self.x_m, self.y_m = self.map_engine.clamp_meters(next_x, next_y, self.margin_m)

        speed = math.hypot(self.vx_mps, self.vy_mps)
        if speed > 0.5:
            desired_heading = math.degrees(math.atan2(self.vy_mps, self.vx_mps))
            diff = (desired_heading - self.heading_deg + 180.0) % 360.0 - 180.0
            self.heading_deg = (self.heading_deg + diff * min(1.0, dt_s * 2.5)) % 360.0

    def _render_camera_frame(self, force_blur: bool = False) -> np.ndarray:
        """Crops a rotated downward camera patch with realistic visual perturbations."""
        px_x, px_y = self.map_engine.meters_to_px(self.x_m, self.y_m)

        # Sample a square patch large enough to rotate without black corners
        diag = int(math.ceil(math.hypot(self.frame_width, self.frame_height) * 1.15))
        if diag % 2 == 1:
            diag += 1

        src_crop = self.map_engine.crop_roi_px(px_x, px_y, diag, diag)
        local_cx = px_x - src_crop.origin_px[0]
        local_cy = px_y - src_crop.origin_px[1]

        scale_jitter = 1.0
        angle_deg = self.heading_deg
        if self.enable_perturbations:
            # Gentle real-world altitude/roll breathing (+/- 4%)
            scale_jitter = 1.0 + 0.035 * math.sin(self.timestamp_s * 0.7)

        rot_mat = cv2.getRotationMatrix2D((local_cx, local_cy), angle_deg, scale_jitter)
        rot_mat[0, 2] += (self.frame_width / 2.0) - local_cx
        rot_mat[1, 2] += (self.frame_height / 2.0) - local_cy

        frame = cv2.warpAffine(
            src_crop.image,
            rot_mat,
            (self.frame_width, self.frame_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

        if self.enable_perturbations:
            # Slowly drifting lighting/exposure (clouds/sun angle)
            gain = 1.0 + 0.12 * math.sin(self.timestamp_s * 0.35 + 0.5)
            bias = 8.0 * math.cos(self.timestamp_s * 0.27)
            frame_f = frame.astype(np.float32) * gain + bias

            # Slight warm/cool atmospheric tint
            frame_f[:, :, 0] *= 1.03  # subtle haze blue channel
            # Sensor shot noise
            noise = self.rng.normal(0.0, 4.2, frame_f.shape).astype(np.float32)
            frame = np.clip(frame_f + noise, 0, 255).astype(np.uint8)

            # Mild motion softness
            if force_blur:
                frame = cv2.GaussianBlur(frame, (25, 25), 9.0)
            else:
                frame = cv2.GaussianBlur(frame, (3, 3), 0.55)
        elif force_blur:
            frame = cv2.GaussianBlur(frame, (25, 25), 9.0)

        return frame

    def step(self, dt_s: float = 0.05, force_blur: bool = False) -> CameraFrame:
        self._update_kinematics(dt_s)
        self.timestamp_s += dt_s
        self._step_count += 1
        frame = self._render_camera_frame(force_blur=force_blur)
        return CameraFrame(
            frame_bgr=frame,
            timestamp_s=self.timestamp_s,
            true_x_m=self.x_m,
            true_y_m=self.y_m,
            true_vx_mps=self.vx_mps,
            true_vy_mps=self.vy_mps,
            heading_deg=self.heading_deg,
            altitude_m=self.altitude_m,
            perturbed=self.enable_perturbations,
        )
