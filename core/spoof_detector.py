"""Blind GNSS anomaly & blackout detector using Kalman innovation residuals & hysteresis.

Design invariants:
  - SpoofDetector has ZERO access to AttackInjector or ground truth.
  - A large Mahalanobis residual only proves statistical inconsistency between
    GNSS and the independent visual + optical-flow estimate (GNSS_ANOMALY_CONFIRMED).
    It does NOT prove malicious spoofing vs. severe multipath or receiver fault.
  - During signal loss (BLACKOUT), residual values are emitted as None rather
    than injecting synthetic numeric sentinel values into residual history.
  - When visual estimate covariance grows too wide (e.g., extended blur or
    featureless terrain), discrepancies are tagged VISUAL_DEGRADED instead of
    blaming GNSS.
  - No physical flight-controller takeover or real GPS+vision fusion occurs in
    this software prototype; nav_mode reports the integrity trust status only.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass
class IntegrityStatus:
    state: str                          # "NORMAL" | "SUSPECT" | "GPS_COMPROMISED" | "RECOVERY"
    nav_mode: str                       # honest trust-monitoring label
    alert_reason: str                   # "OK" | "RESIDUAL_ELEVATED" | "GNSS_ANOMALY_CONFIRMED" | "SIGNAL_LOSS" | "GPS_BLACKOUT" | "MONITORING_RECOVERY" | "VISUAL_DEGRADED"
    error_m: float | None               # None when GNSS unavailable
    mahalanobis_sigma: float | None     # None when GNSS unavailable
    window_mean_sigma: float | None     # Mean of valid numeric residuals in window
    state_changed: bool
    gps_trusted: bool


class SpoofDetector:
    """Sliding-window Mahalanobis innovation anomaly detector with explicit recovery state."""

    NORMAL = "NORMAL"
    SUSPECT = "SUSPECT"
    COMPROMISED = "GPS_COMPROMISED"
    RECOVERY = "RECOVERY"

    def __init__(
        self,
        window_size: int = 8,
        suspect_sigma: float = 3.2,
        compromised_sigma: float = 5.0,
        suspect_hits: int = 3,
        compromised_hits: int = 5,
        recovery_hits: int = 10,
        blackout_hits: int = 4,
        max_trusted_pos_std_m: float = 18.0,
    ) -> None:
        self.suspect_sigma = float(suspect_sigma)
        self.compromised_sigma = float(compromised_sigma)
        self.suspect_hits = int(suspect_hits)
        self.compromised_hits = int(compromised_hits)
        self.recovery_hits = int(recovery_hits)
        self.blackout_hits = int(blackout_hits)
        self.max_trusted_pos_std_m = float(max_trusted_pos_std_m)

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

    def _window_mean(self) -> float | None:
        if not self._window:
            return None
        return sum(self._window) / len(self._window)

    def _nav_mode_for(self, state: str) -> str:
        if state == self.COMPROMISED:
            return "VISUAL+FLOW (GPS ISOLATED)"
        if state in (self.SUSPECT, self.RECOVERY):
            return "VISUAL+FLOW (MONITORING)"
        return "VISUAL+FLOW (GPS OK)"

    def update(
        self,
        gps_available: bool,
        error_m: float | None,
        mahalanobis_sigma: float | None,
        visual_pos_std_m: float | None = None,
    ) -> IntegrityStatus:
        prev_state = self.state

        if not gps_available or mahalanobis_sigma is None or error_m is None:
            self._blackout_count += 1
            self._recovery_count = 0
            # Never push synthetic residual values into _window during signal loss.
            if self._blackout_count >= self.blackout_hits:
                self.state = self.COMPROMISED
                self.alert_reason = "GPS_BLACKOUT"
            elif self._blackout_count >= 2 and self.state in (self.NORMAL, self.RECOVERY):
                self.state = self.SUSPECT
                self.alert_reason = "SIGNAL_LOSS"

            return IntegrityStatus(
                state=self.state,
                nav_mode=self._nav_mode_for(self.state),
                alert_reason=self.alert_reason,
                error_m=None,
                mahalanobis_sigma=None,
                window_mean_sigma=self._window_mean(),
                state_changed=(self.state != prev_state),
                gps_trusted=(self.state not in (self.COMPROMISED, self.RECOVERY)),
            )

        # If visual estimate covariance has grown too wide, avoid blaming GNSS.
        self._blackout_count = 0
        if visual_pos_std_m is not None and visual_pos_std_m > self.max_trusted_pos_std_m:
            self._window.append(float(mahalanobis_sigma))
            next_state = self.SUSPECT if self.state == self.NORMAL else self.state
            return IntegrityStatus(
                state=next_state,
                nav_mode="DEGRADED VISUAL",
                alert_reason="VISUAL_DEGRADED",
                error_m=float(error_m),
                mahalanobis_sigma=float(mahalanobis_sigma),
                window_mean_sigma=self._window_mean(),
                state_changed=(next_state != prev_state),
                gps_trusted=True,
            )

        # GNSS signal present & visual reference reliable — evaluate residual blindly
        self._window.append(float(mahalanobis_sigma))
        mean_sigma = self._window_mean() or float(mahalanobis_sigma)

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
            self.alert_reason = "GNSS_ANOMALY_CONFIRMED"
        elif self.state in (self.COMPROMISED, self.RECOVERY):
            if self._recovery_count >= self.recovery_hits:
                self.state = self.NORMAL
                self.alert_reason = "OK"
                self._suspect_count = 0
                self._compromised_count = 0
            elif self._recovery_count >= 1:
                self.state = self.RECOVERY
                self.alert_reason = "MONITORING_RECOVERY"
            else:
                self.state = self.COMPROMISED
                self.alert_reason = "GNSS_ANOMALY_CONFIRMED"
        elif self._recovery_count == 0 and self._suspect_count >= self.suspect_hits:
            self.state = self.SUSPECT
            self.alert_reason = "RESIDUAL_ELEVATED"
        elif self._recovery_count >= max(4, self.recovery_hits // 2):
            self.state = self.NORMAL
            self.alert_reason = "OK"

        return IntegrityStatus(
            state=self.state,
            nav_mode=self._nav_mode_for(self.state),
            alert_reason=self.alert_reason,
            error_m=float(error_m),
            mahalanobis_sigma=float(mahalanobis_sigma),
            window_mean_sigma=float(mean_sigma),
            state_changed=(self.state != prev_state),
            gps_trusted=(self.state not in (self.COMPROMISED, self.RECOVERY)),
        )
