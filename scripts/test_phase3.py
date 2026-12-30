"""Phase 3 Verification: Full blind EKF + SpoofDetector + AttackInjector + MAVLink UDP check."""

from __future__ import annotations

import math
import socket
import sys
import time
from pathlib import Path

import numpy as np
from pymavlink import mavutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.attack_injector import AttackInjector
from core.ekf import NavigationEKF
from core.map_engine import MapEngine
from core.mavlink_bridge import MAVLinkBridge
from core.optical_flow import OpticalFlowTracker
from core.spoof_detector import SpoofDetector
from core.visual_matcher import VisualMatcher
from sources.sim_flight import SimulatedFlightSource


def run_scenario(
    name: str,
    map_engine: MapEngine,
    attack_mode: str,
    attack_at_s: float | None = None,
    recover_at_s: float | None = None,
    duration_s: float = 16.0,
    dt_s: float = 0.2,
    mav_bridge: MAVLinkBridge | None = None,
) -> dict:
    sim = SimulatedFlightSource(map_engine, enable_perturbations=True, seed=2026)
    matcher = VisualMatcher(map_engine, algorithm="orb")
    flow = OpticalFlowTracker(map_engine.meters_per_px)
    ekf = NavigationEKF(sim.x_m, sim.y_m)
    detector = SpoofDetector()
    injector = AttackInjector(nominal_sigma_m=2.8, seed=1337)

    steps = int(duration_s / dt_s)
    detected_s = None
    recovered_s = None
    false_alarms = 0
    normal_frames = 0
    ekf_errs = []

    for _ in range(steps):
        cam = sim.step(dt_s=dt_s)
        t = cam.timestamp_s

        if attack_at_s is not None and abs(t - attack_at_s) < dt_s * 0.51 and injector.mode == "NONE":
            injector.trigger(attack_mode, timestamp_s=t, magnitude_m=120.0, drift_rate_mps=3.5)
        if recover_at_s is not None and abs(t - recover_at_s) < dt_s * 0.51 and injector.mode != "NONE":
            injector.reset()

        # Pure visual-inertial EKF update (never reads ground truth or spoofed GPS!)
        ekf.predict(dt_s)
        flow_est = flow.update(cam.frame_bgr, heading_deg=cam.heading_deg)
        if flow_est.ok:
            ekf.update_flow(flow_est.dx_m, flow_est.dy_m, dt_s, confidence=flow_est.confidence)

        px, py = ekf.position
        fix = matcher.localize(cam.frame_bgr, prior_x_m=px, prior_y_m=py, enforce_jump_gate=True)
        if fix.ok:
            ekf.update_visual(fix.x_m, fix.y_m, confidence=fix.confidence)

        # Measure GPS blindly against EKF visual state
        gps = injector.apply(cam.true_x_m, cam.true_y_m, dt_s)
        if gps.available and gps.x_m is not None and gps.y_m is not None:
            err_m, sigma = ekf.gps_innovation(gps.x_m, gps.y_m, gps_sigma_m=4.5)
            status = detector.update(True, err_m, sigma, visual_pos_std_m=ekf.pos_std_m)
        else:
            status = detector.update(False, None, None, visual_pos_std_m=ekf.pos_std_m)

        ex, ey = ekf.position
        ekf_errs.append(math.hypot(ex - cam.true_x_m, ey - cam.true_y_m))

        if attack_at_s is None or t < attack_at_s - dt_s * 0.51:
            normal_frames += 1
            if status.state == SpoofDetector.COMPROMISED:
                false_alarms += 1

        if attack_at_s is not None and t >= attack_at_s and detected_s is None:
            if status.state == SpoofDetector.COMPROMISED:
                detected_s = t - attack_at_s

        if recover_at_s is not None and t >= recover_at_s and detected_s is not None and recovered_s is None:
            if status.state == SpoofDetector.NORMAL:
                recovered_s = t - recover_at_s

        if mav_bridge is not None and status.state_changed:
            mav_bridge.send_alert(f"TRUEFIX: {status.state} ({status.alert_reason})",
                                  "CRITICAL" if status.state == SpoofDetector.COMPROMISED else "INFO")

    return {
        "scenario": name,
        "false_alarm_pct": (false_alarms / max(1, normal_frames)) * 100.0,
        "detect_latency_s": detected_s,
        "recover_latency_s": recovered_s,
        "ekf_rmse_m": float(np.sqrt(np.mean(np.square(ekf_errs)))),
        "final_state": detector.state,
    }


def verify_mavlink_udp() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.settimeout(1.5)

    bridge = MAVLinkBridge(enabled=True, udp_target=f"127.0.0.1:{port}")
    bridge.send_heartbeat(force=True)
    bridge.send_position(9.585855, 77.957611, 120.0, 12.0, 5.0, 45.0)
    bridge.send_alert("TRUEFIX: GPS_COMPROMISED (SPOOF_DETECTED)", "CRITICAL")
    bridge.close()

    parser = mavutil.mavlink.MAVLink(None)
    received = []
    deadline = time.time() + 1.0
    while time.time() < deadline:
        try:
            data, _ = sock.recvfrom(4096)
            for msg in parser.parse_buffer(data) or []:
                received.append(msg.get_type())
        except socket.timeout:
            break
    sock.close()
    print(f"MAVLink UDP Loopback Received: {received}")
    return len(received)


def main() -> None:
    map_engine = MapEngine(ROOT / "assets" / "map.png", ROOT / "assets" / "map_meta.json")
    print("=== Phase 3 End-to-End Verification ===")
    mav_count = verify_mavlink_udp()
    assert mav_count >= 3, f"Expected >=3 MAVLink packets, got {mav_count}"

    results = [
        run_scenario("NORMAL_JITTER", map_engine, "NONE", None, None, duration_s=12.0),
        run_scenario("JUMP_120M", map_engine, "JUMP", attack_at_s=4.0, recover_at_s=10.0, duration_s=16.0),
        run_scenario("SLOW_DRIFT_3.5", map_engine, "SLOW_DRIFT", attack_at_s=3.0, recover_at_s=15.0, duration_s=20.0),
        run_scenario("BLACKOUT", map_engine, "BLACKOUT", attack_at_s=4.0, recover_at_s=10.0, duration_s=16.0),
        run_scenario("JAM_NOISE", map_engine, "JAM_NOISE", attack_at_s=4.0, recover_at_s=10.0, duration_s=16.0),
    ]

    print(f"\n{'Scenario':<16} {'FA%':>6} {'Detect(s)':>10} {'Recover(s)':>11} {'EKF RMSE(m)':>12} {'Final':>16}")
    print("-" * 76)
    for r in results:
        det = f"{r['detect_latency_s']:.2f}" if r["detect_latency_s"] is not None else "MISS"
        rec = f"{r['recover_latency_s']:.2f}" if r["recover_latency_s"] is not None else "-"
        print(f"{r['scenario']:<16} {r['false_alarm_pct']:>5.1f}% {det:>10} {rec:>11} {r['ekf_rmse_m']:>12.2f} {r['final_state']:>16}")

    print("\nPHASE 3 CHECK COMPLETE")


if __name__ == "__main__":
    main()
