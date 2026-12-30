"""Interactive GPS attack injector for testing TrueFix resilience.

Only the AttackInjector reads ground-truth coordinates to synthesize a realistic
compromised GNSS receiver output. SpoofDetector NEVER sees this module's state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class GPSMeasurement:
    available: bool
    x_m: float | None
    y_m: float | None
    noise_sigma_m: float
    # Metadata strictly for evaluation logging / UI indicator of injected scenario
    active_attack: str = "NONE"


class AttackInjector:
    """Wraps ground-truth UAV position with realistic jitter and live spoof attacks."""

    VALID_MODES = ("NONE", "JUMP", "SLOW_DRIFT", "BLACKOUT", "JAM_NOISE", "MANUAL")

    def __init__(self, nominal_sigma_m: float = 2.8, seed: int = 1337) -> None:
        self.nominal_sigma_m = float(nominal_sigma_m)
        self.rng = np.random.default_rng(seed)

        self.mode: str = "NONE"
        self.attack_start_s: float | None = None
        self._jump_offset = np.zeros(2, dtype=np.float64)
        self._drift_vel = np.zeros(2, dtype=np.float64)
        self._bias_walk = np.zeros(2, dtype=np.float64)
        self._drift_accum = np.zeros(2, dtype=np.float64)

    def reset(self) -> None:
        self.mode = "NONE"
        self.attack_start_s = None
        self._jump_offset[:] = 0.0
        self._drift_vel[:] = 0.0
        self._drift_accum[:] = 0.0
        self._bias_walk[:] = 0.0

    def trigger(
        self,
        mode: str,
        timestamp_s: float,
        magnitude_m: float = 120.0,
        drift_rate_mps: float = 2.5,
        angle_deg: float = 28.0,
    ) -> None:
        m = mode.upper().strip()
        if m not in self.VALID_MODES:
            raise ValueError(f"Unknown attack mode: {mode}")

        self.mode = m
        self.attack_start_s = None if m == "NONE" else float(timestamp_s)
        self._drift_accum[:] = 0.0
        self._jump_offset[:] = 0.0
        self._drift_vel[:] = 0.0

        rad = math.radians(angle_deg)
        if m == "JUMP":
            self._jump_offset = np.array([magnitude_m * math.cos(rad), magnitude_m * math.sin(rad)])
        elif m == "SLOW_DRIFT":
            self._drift_vel = np.array([drift_rate_mps * math.cos(rad), drift_rate_mps * math.sin(rad)])

    def set_manual_offset(self, offset_x_m: float, offset_y_m: float, timestamp_s: float) -> None:
        if self.mode != "MANUAL":
            self.attack_start_s = float(timestamp_s)
        self.mode = "MANUAL"
        self._jump_offset = np.array([float(offset_x_m), float(offset_y_m)], dtype=np.float64)
        self._drift_vel[:] = 0.0
        self._drift_accum[:] = 0.0

    def apply(self, true_x_m: float, true_y_m: float, dt_s: float) -> GPSMeasurement:
        # Subtle receiver correlated random walk (realistic benign GPS wander)
        self._bias_walk = 0.96 * self._bias_walk + self.rng.normal(0.0, 0.35, size=2)
        self._bias_walk = np.clip(self._bias_walk, -4.0, 4.0)

        if self.mode == "BLACKOUT":
            return GPSMeasurement(
                available=False,
                x_m=None,
                y_m=None,
                noise_sigma_m=999.0,
                active_attack="BLACKOUT",
            )

        jitter = self.rng.normal(0.0, self.nominal_sigma_m, size=2)
        offset = self._bias_walk + jitter
        reported_sigma = self.nominal_sigma_m

        if self.mode in ("JUMP", "MANUAL"):
            offset = offset + self._jump_offset
        elif self.mode == "SLOW_DRIFT":
            self._drift_accum += self._drift_vel * max(0.0, dt_s)
            offset = offset + self._drift_accum
        elif self.mode == "JAM_NOISE":
            jam = self.rng.normal(0.0, 42.0, size=2)
            offset = offset + jam
            reported_sigma = 42.0

        return GPSMeasurement(
            available=True,
            x_m=float(true_x_m + offset[0]),
            y_m=float(true_y_m + offset[1]),
            noise_sigma_m=reported_sigma,
            active_attack=self.mode,
        )
