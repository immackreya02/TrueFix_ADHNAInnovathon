"""Comprehensive 12-area automated test suite for TrueFix (software-only).

Covers:
  1. GPS measurement generation
  2. GPS disturbance injection (anomaly + benign modes)
  3. Visual matching (ORB, SIFT, low-texture & jump-gate rejection)
  4. Optical flow tracking & reset
  5. Linear 2D Kalman filter estimation & covariance stability
  6. Mahalanobis residual calculation & null blackout handling
  7. Detector state machine: NORMAL -> SUSPECT -> GPS_COMPROMISED -> RECOVERY -> NORMAL
  8. VISUAL_DEGRADED guard & recovery hysteresis
  9. FastAPI REST endpoints & invalid-input rejection (400 / 404)
 10. WebSocket telemetry stream & JSON schema
 11. Full simulation reset completeness & same-seed reproducibility
 12. Evaluation metrics & SHA-256 incident integrity digest

Usage:
    python scripts/test_all.py
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import websockets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.attack_injector import AttackInjector
from core.ekf import LinearKalmanFilter2D, NavigationEKF
from core.map_engine import MapEngine
from core.optical_flow import OpticalFlowTracker
from core.spoof_detector import SpoofDetector
from core.terrain_risk import TerrainRiskMap
from core.visual_matcher import VisualMatcher
from server.engine import TrueFixEngine
from sources.sim_flight import SimulatedFlightSource


def get_map() -> MapEngine:
    return MapEngine(ROOT / "assets" / "map.png", ROOT / "assets" / "map_meta.json")


def test_1_gps_generation() -> None:
    inj = AttackInjector(nominal_sigma_m=2.8, seed=101)
    errs = []
    for _ in range(100):
        g = inj.apply(100.0, 200.0, 0.2)
        assert g.available and g.x_m is not None and g.y_m is not None
        assert g.active_attack == "NONE"
        errs.append(math.hypot(g.x_m - 100.0, g.y_m - 200.0))
    assert np.mean(errs) < 8.0 and np.mean(errs) > 0.5
    print(f"[PASS 1/12] GPS generation (mean jitter={np.mean(errs):.2f} m)")


def test_2_disturbance_injection() -> None:
    inj = AttackInjector(nominal_sigma_m=0.5, seed=202)
    inj.trigger("JUMP", 1.0, magnitude_m=120.0, angle_deg=0.0)
    g = inj.apply(0.0, 0.0, 0.2)
    assert g.available and g.x_m is not None and abs(g.x_m - 120.0) < 10.0

    inj.trigger("SLOW_DRIFT", 2.0, drift_rate_mps=5.0, angle_deg=0.0)
    for _ in range(10):
        g = inj.apply(0.0, 0.0, 0.2)
    assert g.x_m is not None and abs(g.x_m - 10.0) < 5.0

    inj.trigger("BLACKOUT", 4.0)
    assert not inj.apply(0.0, 0.0, 0.2).available

    inj.trigger("JAM_NOISE", 5.0)
    vals = [inj.apply(0.0, 0.0, 0.2).x_m for _ in range(40)]
    assert np.std(vals) > 15.0

    inj.trigger("TRANSIENT_JUMP", 6.0)
    early = inj.apply(0.0, 0.0, 0.2)
    inj.apply(0.0, 0.0, 0.3)
    late = inj.apply(0.0, 0.0, 0.3)
    assert abs(early.x_m) > 25.0 and abs(late.x_m) < 10.0

    inj.trigger("SHORT_DROPOUT", 7.0)
    d1 = inj.apply(0.0, 0.0, 0.2)
    d2 = inj.apply(0.0, 0.0, 0.2)
    d3 = inj.apply(0.0, 0.0, 0.2)
    assert (not d1.available) and (not d2.available) and d3.available
    print("[PASS 2/12] GPS disturbance injection (anomaly + benign modes)")


def test_3_visual_matching() -> None:
    me = get_map()
    sim = SimulatedFlightSource(me, enable_perturbations=True, seed=2026)
    cam = sim.step(0.1)

    for algo in ("orb", "sift"):
        vm = VisualMatcher(me, algorithm=algo)
        fix = vm.localize(cam.frame_bgr, cam.true_x_m, cam.true_y_m, enforce_jump_gate=True)
        assert fix.ok and math.hypot(fix.x_m - cam.true_x_m, fix.y_m - cam.true_y_m) < 3.0

        # Blank frame must be rejected honestly
        blank = np.full_like(cam.frame_bgr, 128)
        bad = vm.localize(blank, cam.true_x_m, cam.true_y_m)
        assert not bad.ok and bad.reason == "low_texture"

        # Implausible jump offset prior must be gated out
        far = vm.localize(cam.frame_bgr, cam.true_x_m + 140.0, cam.true_y_m, enforce_jump_gate=True)
        assert not far.ok
    print("[PASS 3/12] Visual matching (ORB, SIFT, blank reject, jump gate)")


def test_4_optical_flow() -> None:
    me = get_map()
    sim = SimulatedFlightSource(me, enable_perturbations=False, seed=42)
    fl = OpticalFlowTracker(me.meters_per_px)
    prev = sim.step(0.1)
    first = fl.update(prev.frame_bgr, prev.heading_deg)
    assert not first.ok
    cur = sim.step(0.1)
    est = fl.update(cur.frame_bgr, cur.heading_deg)
    assert est.ok and est.tracked_points >= 10
    err = math.hypot(est.dx_m - (cur.true_x_m - prev.true_x_m), est.dy_m - (cur.true_y_m - prev.true_y_m))
    assert err < 1.5
    fl.reset()
    assert fl.prev_gray is None and fl.prev_pts is None
    print(f"[PASS 4/12] Optical flow (pts={est.tracked_points}, step_err={err:.2f} m, reset OK)")


def test_5_navigation_filter() -> None:
    assert LinearKalmanFilter2D is NavigationEKF
    kf = LinearKalmanFilter2D(10.0, 20.0, flow_vel_scale=0.25)
    p0 = kf.pos_std_m
    kf.predict(0.2)
    assert kf.pos_std_m > p0
    kf.update_flow(2.0, 0.0, 0.2, confidence=0.8)
    kf.update_visual(12.0, 20.0, confidence=0.9)
    assert abs(kf.position[0] - 12.0) < 2.5
    assert np.all(np.isfinite(kf.P)) and np.all(np.linalg.eigvals(kf.P) >= 0)
    print(f"[PASS 5/12] Linear 2D KF (pos_std={kf.pos_std_m:.2f} m, PSD covariance OK)")


def test_6_residual_calculation() -> None:
    kf = LinearKalmanFilter2D(0.0, 0.0)
    kf.P = np.diag([9.0, 9.0, 4.0, 4.0])  # var = 9.0
    err_m, sigma = kf.gps_innovation(10.0, 0.0, gps_sigma_m=4.0)  # S_xx = 9 + 16 = 25 -> sqrt(25)=5
    assert abs(err_m - 10.0) < 1e-9
    assert abs(sigma - 2.0) < 1e-9, f"Expected 2.0 sigma, got {sigma}"

    det = SpoofDetector()
    st = det.update(False, None, None)
    assert st.mahalanobis_sigma is None and st.error_m is None
    print("[PASS 6/12] Mahalanobis residual exact math & null blackout")


def test_7_and_8_detector_transitions_and_recovery() -> None:
    det = SpoofDetector(
        window_size=6,
        suspect_sigma=3.2,
        compromised_sigma=5.0,
        suspect_hits=2,
        compromised_hits=4,
        recovery_hits=5,
        max_trusted_pos_std_m=18.0,
    )
    seen = [det.state]
    # Escalate naturally with high residuals
    for _ in range(6):
        st = det.update(True, 60.0, 9.0, visual_pos_std_m=2.0)
        if st.state != seen[-1]:
            seen.append(st.state)
    # Recover naturally with clean residuals
    for _ in range(10):
        st = det.update(True, 1.5, 0.4, visual_pos_std_m=2.0)
        if st.state != seen[-1]:
            seen.append(st.state)
    expected_seq = ["NORMAL", "SUSPECT", "GPS_COMPROMISED", "RECOVERY", "NORMAL"]
    assert seen == expected_seq, f"Expected {expected_seq}, got {seen}"

    # Verify VISUAL_DEGRADED guard avoids blaming GNSS
    det.reset()
    for _ in range(6):
        st = det.update(True, 90.0, 12.0, visual_pos_std_m=25.0)
    assert st.alert_reason == "VISUAL_DEGRADED" and st.state != SpoofDetector.COMPROMISED
    print(f"[PASS 7-8/12] Detector transitions {' -> '.join(seen)} & VISUAL_DEGRADED guard")


def test_9_and_10_api_and_websocket() -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    base = f"http://127.0.0.1:{port}"
    ws_url = f"ws://127.0.0.1:{port}/ws"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "server.app:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        c = httpx.Client(timeout=5.0)
        for _ in range(35):
            try:
                if c.get(f"{base}/api/meta").status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(0.2)

        assert c.get(f"{base}/api/meta").status_code == 200
        assert c.get(f"{base}/api/terrain-risk").status_code == 200
        assert c.get(f"{base}/api/benchmarks").status_code == 200
        assert c.get(f"{base}/api/incident/export").status_code == 404

        # Invalid input handling
        assert c.post(f"{base}/api/attack", json={"mode": "INVALID_MODE"}).status_code == 400
        assert c.post(f"{base}/api/attack", json={"mode": "JUMP", "magnitude_m": -10}).status_code == 400
        assert c.post(f"{base}/api/control", json={"action": "unknown_action"}).status_code == 400
        assert c.post(
            f"{base}/api/waypoint",
            content='{"px_x": Infinity, "px_y": 100}',
            headers={"Content-Type": "application/json"},
        ).status_code in (400, 422)

        # WebSocket schema check
        async def ws_once():
            async with websockets.connect(ws_url) as ws:
                return json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))

        snap = asyncio.run(ws_once())
        for key in ("status", "positions", "trails", "residual_history", "terrain_risk", "preview_b64", "mavlink_logs"):
            assert key in snap
        assert base64.b64decode(snap["preview_b64"])[:2] == b"\xff\xd8"

        # Trigger JUMP -> confirm incident export & SHA-256 integrity digest
        assert c.post(f"{base}/api/attack", json={"mode": "JUMP", "magnitude_m": 120.0}).status_code == 200
        for _ in range(25):
            time.sleep(0.18)
            st = c.get(f"{base}/api/state").json()
            if st["has_incident"]:
                break
        r_exp = c.get(f"{base}/api/incident/export")
        assert r_exp.status_code == 200
        inc = r_exp.json()
        body = {k: v for k, v in inc.items() if k != "integrity"}
        calc = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        assert inc["integrity"]["sha256"] == calc
        assert inc["integrity"]["type"] == "integrity_digest_not_digital_signature"
        c.close()
        print("[PASS 9-10/12] API endpoints, 400/404 validation, WS schema & incident digest OK")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_11_reset_and_reproducibility() -> None:
    eng = TrueFixEngine(ROOT)
    try:
        eng.trigger_attack("JUMP", magnitude_m=120.0)
        eng._step_once(0.2)
        eng.set_control(action="reset")
        s1 = eng.get_state()
        assert s1["attack_mode"] == "NONE"
        assert s1["status"]["state"] == "NORMAL"
        assert s1["has_incident"] is False
        assert eng._mav_pos_counter == 1  # incremented once by reset's seed step
        assert eng._incident_seq == 0

        # Same-seed determinism check
        me = get_map()
        a = SimulatedFlightSource(me, enable_perturbations=True, seed=555)
        b = SimulatedFlightSource(me, enable_perturbations=True, seed=555)
        fa = a.step(0.2)
        fb = b.step(0.2)
        assert np.array_equal(fa.frame_bgr, fb.frame_bgr)
        assert fa.true_x_m == fb.true_x_m and fa.true_y_m == fb.true_y_m
        a.step(0.2)
        a.reset()
        fa2 = a.step(0.2)
        assert np.array_equal(fa.frame_bgr, fa2.frame_bgr)
        print("[PASS 11/12] Full reset completeness & same-seed reproducibility OK")
    finally:
        eng.stop()


def test_12_evaluation_artifacts() -> None:
    for fname in (
        "benchmark_summary.json",
        "reliability_summary.json",
        "robustness_summary.json",
        "geo2_validation_summary.json",
    ):
        p = ROOT / "eval" / fname
        assert p.exists(), f"Missing eval artifact: {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0

    rel = json.loads((ROOT / "eval" / "reliability_summary.json").read_text(encoding="utf-8"))
    ep = rel["episode_metrics"]
    assert ep["TP"] + ep["FP"] + ep["TN"] + ep["FN"] == len(rel["episodes"])
    print(f"[PASS 12/12] Evaluation artifacts valid (reliability episodes={len(rel['episodes'])})")


def main() -> None:
    test_1_gps_generation()
    test_2_disturbance_injection()
    test_3_visual_matching()
    test_4_optical_flow()
    test_5_navigation_filter()
    test_6_residual_calculation()
    test_7_and_8_detector_transitions_and_recovery()
    test_9_and_10_api_and_websocket()
    test_11_reset_and_reproducibility()
    test_12_evaluation_artifacts()
    print("\nALL 12/12 TEST AREAS PASSED")


if __name__ == "__main__":
    main()
