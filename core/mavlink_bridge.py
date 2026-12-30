"""Lightweight real MAVLink UDP telemetry & alert bridge (pymavlink).

Emits standards-compliant MAVLink frames (HEARTBEAT, GLOBAL_POSITION_INT,
STATUSTEXT) over localhost UDP so QGroundControl / Pixhawk / ArduPilot ground
tools can consume TrueFix alerts directly with zero extra hardware.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

from pymavlink import mavutil


@dataclass
class MAVLinkPacketLog:
    timestamp_s: float
    msg_type: str
    severity: str
    summary: str


class MAVLinkBridge:
    """Sends real MAVLink UDP messages and buffers decoded summaries for the UI."""

    def __init__(
        self,
        enabled: bool = True,
        udp_target: str = "127.0.0.1:14550",
        system_id: int = 1,
        component_id: int = 191,
        history_len: int = 60,
    ) -> None:
        self.enabled = enabled
        self.udp_target = udp_target
        self.system_id = system_id
        self.component_id = component_id
        self.history: deque[dict] = deque(maxlen=history_len)
        self._conn = None
        self._last_heartbeat_s = 0.0
        self._boot_time = time.monotonic()

        if self.enabled:
            try:
                self._conn = mavutil.mavlink_connection(
                    f"udpout:{udp_target}",
                    source_system=system_id,
                    source_component=component_id,
                )
            except Exception as exc:
                self.enabled = False
                self._record("ERROR", "CRITICAL", f"MAVLink init failed: {exc}")

    def _time_boot_ms(self) -> int:
        return int((time.monotonic() - self._boot_time) * 1000) & 0xFFFFFFFF

    def _record(self, msg_type: str, severity: str, summary: str) -> None:
        self.history.append(
            {
                "ts": round(time.time(), 2),
                "type": msg_type,
                "severity": severity,
                "summary": summary,
            }
        )

    def send_heartbeat(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_heartbeat_s) < 1.0:
            return
        self._last_heartbeat_s = now
        if self.enabled and self._conn is not None:
            try:
                self._conn.mav.heartbeat_send(
                    mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                    mavutil.mavlink.MAV_AUTOPILOT_INVALID,
                    0,
                    0,
                    mavutil.mavlink.MAV_STATE_ACTIVE,
                )
            except Exception:
                pass
        self._record("HEARTBEAT", "INFO", f"SYS={self.system_id} COMP={self.component_id} ACTIVE")

    def send_position(
        self, lat: float, lon: float, alt_m: float, vx_mps: float, vy_mps: float, heading_deg: float
    ) -> None:
        lat_i = int(round(lat * 1e7))
        lon_i = int(round(lon * 1e7))
        alt_mm = int(round(alt_m * 1000))
        vx_cm = int(round(vx_mps * 100))
        vy_cm = int(round(vy_mps * 100))
        hdg_cdeg = int(round((heading_deg % 360.0) * 100)) % 36000

        if self.enabled and self._conn is not None:
            try:
                self._conn.mav.global_position_int_send(
                    self._time_boot_ms(),
                    lat_i,
                    lon_i,
                    alt_mm,
                    alt_mm,
                    vx_cm,
                    vy_cm,
                    0,
                    hdg_cdeg,
                )
            except Exception:
                pass
        self._record(
            "GLOBAL_POSITION_INT",
            "INFO",
            f"lat={lat:.6f} lon={lon:.6f} alt={alt_m:.0f}m hdg={heading_deg:.0f}",
        )

    def send_alert(self, text: str, severity: str = "CRITICAL") -> None:
        sev_map = {
            "INFO": mavutil.mavlink.MAV_SEVERITY_INFO,
            "WARNING": mavutil.mavlink.MAV_SEVERITY_WARNING,
            "CRITICAL": mavutil.mavlink.MAV_SEVERITY_CRITICAL,
        }
        mav_sev = sev_map.get(severity.upper(), mavutil.mavlink.MAV_SEVERITY_WARNING)
        clipped = text[:50]  # MAVLink STATUSTEXT max payload is 50 chars

        if self.enabled and self._conn is not None:
            try:
                self._conn.mav.statustext_send(mav_sev, clipped.encode("utf-8", errors="ignore"))
            except Exception:
                pass
        self._record("STATUSTEXT", severity.upper(), clipped)

    def recent_logs(self, limit: int = 25) -> list[dict]:
        items = list(self.history)
        return items[-limit:]

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
