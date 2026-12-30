"""Blind GNSS spoof/jamming detector using EKF innovation residuals & hysteresis.

Design invariant: SpoofDetector has ZERO access to AttackInjector or ground truth.
It judges GPS integrity strictly from GPS availability and normalized residual
between reported GPS and the vision-inertial EKF state estimate.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass
class IntegrityStatus:
    state: str                 # "NORMAL" | "SUSPECT" | "GPS_COMPROMISED"
    nav_mode: str              # "GPS+VISION" | "VISION-FLOW FAILOVER"
    alert_reason: str          # "OK" | "RESIDUAL_ELEVATED" | "SPOOF_DETECTED" | "GPS_BLACKOUT"
    error_m: float
    mahalanobis_sigma: float
    window_mean_sigma: float
    state_changed: bool
    gps_trusted: bool


class SpoofDetector:
    """Sliding-window Mahalanobis innovation detector with anti-flicker hysteresis."""

    NORMAL = "NORMAL"
    SUSPECT = "SUSPECT"
    COMPROMISED = "GPS_COMPROMISED"

    def __init__(
        self,
        window_size: int = 8,
        suspect_sigma: float = 3.2,
        compromised_sigma: float = 5.0,
        suspect_hits: int = 3,
        compromised_hits: int = 5,
        recovery_hits: int = 10,
        blackout_hits: int = 4,
    ) -> None:
        self.suspect_sigma = float(suspect_sigma)
        self.compromised_sigma = float(compromised_sigma)
        self.suspect_hits = int(suspect_hits)
        self.compromised_hits = int(compromised_hits)
        self.recovery_hits = int(recovery_hits)
        self.blackout_hits = int(blackout_hits)

        self._window: deque[float] = deque(maxlen=window_size)
        self.state: str = self.NORMAL
        self.alert_reason: str = "OK"

        self._suspect_count = 0
        self._compromised_count = 0
        self._recovery_count = 0
        self._blackout_count = 0

    def reset(self) -> None:
        self._window.clear()
        self.state = self.NORMAL
        self.alert_reason = "OK"
        self._suspect_count = 0
        self._compromised_count = 0
        self._recovery_count = 0
        self._blackout_count = 0

    def update(
        self,
        gps_available: bool,
        error_m: float,
        mahalanobis_sigma: float,
    ) -> IntegrityStatus:
        prev_state = self.state

        if not gps_available:
            self._blackout_count += 1
            self._recovery_count = 0
            # Push a high marker so charts visually reflect lost integrity
            effective_sigma = max(self.compromised_sigma + 2.0, 7.5)
            self._window.append(effective_sigma)
            if self._blackout_count >= self.blackout_hits:
                self.state = self.COMPROMISED
                self.alert_reason = "GPS_BLACKOUT"
            elif self._blackout_count >= 2 and self.state == self.NORMAL:
                self.state = self.SUSPECT
                self.alert_reason = "SIGNAL_LOSS"

            return IntegrityStatus(
                state=self.state,
                nav_mode="VISION-FLOW FAILOVER" if self.state == self.COMPROMISED else "GPS+VISION",
                alert_reason=self.alert_reason,
                error_m=0.0,
                mahalanobis_sigma=effective_sigma,
                window_mean_sigma=sum(self._window) / len(self._window),
                state_changed=(self.state != prev_state),
                gps_trusted=(self.state != self.COMPROMISED),
            )

        # GPS signal present — evaluate residual blindly
        self._blackout_count = 0
        self._window.append(float(mahalanobis_sigma))
        mean_sigma = sum(self._window) / len(self._window)

        if mahalanobis_sigma >= self.compromised_sigma or mean_sigma >= self.compromised_sigma * 0.9:
            self._compromised_count = min(self.compromised_hits + 2, self._compromised_count + 1)
            self._suspect_count = min(self.suspect_hits + 2, self._suspect_count + 1)
            self._recovery_count = 0
        elif mahalanobis_sigma >= self.suspect_sigma or mean_sigma >= self.suspect_sigma * 0.9:
            self._suspect_count = min(self.suspect_hits + 2, self._suspect_count + 1)
            self._compromised_count = max(0, self._compromised_count - 1)
            self._recovery_count = 0
        else:
            self._recovery_count += 1
            self._suspect_count = max(0, self._suspect_count - 1)
            self._compromised_count = max(0, self._compromised_count - 1)

        if self._recovery_count == 0 and self._compromised_count >= self.compromised_hits:
            self.state = self.COMPROMISED
            self.alert_reason = "SPOOF_DETECTED"
        elif self.state == self.COMPROMISED:
            # Stay latched until GPS is cleanly back within tolerance for recovery_hits frames
            if self._recovery_count >= self.recovery_hits:
                self.state = self.NORMAL
                self.alert_reason = "OK"
                self._suspect_count = 0
                self._compromised_count = 0
        elif self._recovery_count == 0 and self._suspect_count >= self.suspect_hits:
            self.state = self.SUSPECT
            self.alert_reason = "RESIDUAL_ELEVATED"
        elif self._recovery_count >= max(4, self.recovery_hits // 2):
            self.state = self.NORMAL
            self.alert_reason = "OK"

        return IntegrityStatus(
            state=self.state,
            nav_mode="VISION-FLOW FAILOVER" if self.state == self.COMPROMISED else "GPS+VISION",
            alert_reason=self.alert_reason,
            error_m=float(error_m),
            mahalanobis_sigma=float(mahalanobis_sigma),
            window_mean_sigma=float(mean_sigma),
            state_changed=(self.state != prev_state),
            gps_trusted=(self.state != self.COMPROMISED),
        )
