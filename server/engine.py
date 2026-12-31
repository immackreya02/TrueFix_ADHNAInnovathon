"""Thread-safe real-time simulation & navigation integrity engine for TrueFix."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from core.attack_injector import AttackInjector
from core.ekf import NavigationEKF
from core.map_engine import MapEngine
from core.mavlink_bridge import MAVLinkBridge
from core.optical_flow import OpticalFlowTracker
from core.spoof_detector import SpoofDetector
from core.terrain_risk import TerrainRiskMap
from core.visual_matcher import VisualMatcher
from sources.sim_flight import SimulatedFlightSource


class TrueFixEngine:
    """Owns the background vision + EKF + spoof-detection loop and exposes safe controls."""

    def __init__(self, project_root: Path) -> None:
        self.root = project_root
        cfg_path = project_root / "config.yaml"
        self.cfg: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

        map_cfg = self.cfg["map"]
        self.map_engine = MapEngine(
            project_root / map_cfg["image_path"],
            project_root / map_cfg["meta_path"],
        )
        self.terrain_risk = TerrainRiskMap(self.map_engine, cell_px=64)
        risk_json = project_root / "assets" / "terrain_risk.json"
        risk_png = project_root / "assets" / "terrain_risk_overlay.png"
        if not self.terrain_risk.load(risk_json) or not risk_png.exists():
            self.terrain_risk.compute(out_json=risk_json, out_overlay=risk_png)

        cam_cfg = self.cfg["camera"]
        self.sim = SimulatedFlightSource(
            self.map_engine,
            frame_width=int(cam_cfg["width"]),
            frame_height=int(cam_cfg["height"]),
            altitude_m=float(cam_cfg["default_altitude_m"]),
            cruise_speed_mps=18.0,
            enable_perturbations=True,
        )

        m_cfg = self.cfg["matcher"]
        self.matcher = VisualMatcher(
            self.map_engine,
            algorithm=str(m_cfg["algorithm"]),
            orb_features=int(m_cfg["orb_features"]),
            sift_features=int(m_cfg["sift_features"]),
            ratio_test=float(m_cfg["ratio_test"]),
            ransac_reproj_px=float(m_cfg["ransac_reproj_px"]),
            min_inliers=int(m_cfg["min_inliers"]),
            roi_scale=float(map_cfg["roi_scale"]),
            max_jump_m=float(m_cfg["max_jump_m"]),
        )
        self.flow = OpticalFlowTracker(self.map_engine.meters_per_px)

        e_cfg = self.cfg["ekf"]
        self.gps_nominal_sigma_m = float(e_cfg["gps_nominal_sigma_m"])
        self.ekf = NavigationEKF(
            self.sim.x_m,
            self.sim.y_m,
            process_noise_pos=float(e_cfg["process_noise_pos"]),
            process_noise_vel=float(e_cfg["process_noise_vel"]),
            visual_noise_m=float(e_cfg["visual_noise_m"]),
            flow_noise_m=float(e_cfg["flow_noise_m"]),
        )

        s_cfg = self.cfg["spoof_detector"]
        self.detector = SpoofDetector(
            window_size=int(s_cfg["window_size"]),
            suspect_sigma=float(s_cfg["suspect_sigma"]),
            compromised_sigma=float(s_cfg["compromised_sigma"]),
            suspect_hits=int(s_cfg["suspect_hits"]),
            compromised_hits=int(s_cfg["compromised_hits"]),
            recovery_hits=int(s_cfg["recovery_hits"]),
        )
        self.injector = AttackInjector(nominal_sigma_m=2.8, seed=1337)

        mv_cfg = self.cfg["mavlink"]
        self.mav = MAVLinkBridge(
            enabled=bool(mv_cfg["enabled"]),
            udp_target=str(mv_cfg["udp_target"]),
            system_id=int(mv_cfg["system_id"]),
            component_id=int(mv_cfg["component_id"]),
        )

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self.paused = False
        self.speed_mult = 1.0
        self.blur_test = False
        self.last_detected_latency_s: float | None = None
        self._attack_alerted = False
        self._latest_incident: dict[str, Any] | None = None
        self._incident_seq = 0
        self._fps_ema = 0.0
        self._last_wall_s = time.perf_counter()

        self.residual_history: deque[dict[str, Any]] = deque(maxlen=120)
        self.true_trail: deque[list[float]] = deque(maxlen=180)
        self.est_trail: deque[list[float]] = deque(maxlen=180)
        self.gps_trail: deque[list[float]] = deque(maxlen=180)
        self._latest_snapshot: dict[str, Any] = {}
        self._mav_pos_counter = 0

        # Seed initial snapshot immediately so GET /api/state is always populated
        self._step_once(dt_s=0.12)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._last_wall_s = time.perf_counter()
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="truefix-engine")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.mav.close()

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            if not self.paused:
                base_dt = 0.14
                dt_s = base_dt * self.speed_mult
                with self._lock:
                    self._step_once(dt_s)
                elapsed = time.perf_counter() - t0
                inst_fps = 1.0 / max(1e-3, elapsed)
                self._fps_ema = inst_fps if self._fps_ema == 0.0 else (0.85 * self._fps_ema + 0.15 * inst_fps)
                # Pace cleanly ~8-12 Hz so UI stays crisp and CPU stays calm
                target_period = 0.11 if self.matcher.algorithm == "orb" else 0.30
                sleep_s = max(0.01, target_period - elapsed)
                time.sleep(sleep_s)
            else:
                time.sleep(0.05)

    def _encode_preview_jpeg(self, img_bgr: np.ndarray | None) -> str:
        if img_bgr is None:
            return ""
        ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            return ""
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _step_once(self, dt_s: float) -> None:
        cam = self.sim.step(dt_s=dt_s, force_blur=self.blur_test)
        t = cam.timestamp_s

        # 1. Pure visual + optical-flow prediction (no IMU or GPS fused into state)
        self.ekf.predict(dt_s)
        flow_est = self.flow.update(cam.frame_bgr, heading_deg=cam.heading_deg)
        if flow_est.ok:
            self.ekf.update_flow(flow_est.dx_m, flow_est.dy_m, dt_s, confidence=flow_est.confidence)

        # 2. Offline terrain-to-satellite visual localization
        prior_x, prior_y = self.ekf.position
        fix = self.matcher.localize(
            cam.frame_bgr,
            prior_x_m=prior_x,
            prior_y_m=prior_y,
            enforce_jump_gate=True,
            render_preview=True,
        )
        if fix.ok:
            self.ekf.update_visual(fix.x_m, fix.y_m, confidence=fix.confidence)
            visual_source = "MAP_LOCK"
        elif flow_est.ok:
            visual_source = "OPTICAL_FLOW"
        else:
            visual_source = "INERTIAL_COAST"

        # 3. Synthesize GPS (benign jitter or live injected attack) & evaluate blindly
        gps = self.injector.apply(cam.true_x_m, cam.true_y_m, dt_s)
        pos_std_m = self.ekf.pos_std_m
        if gps.available and gps.x_m is not None and gps.y_m is not None:
            err_m, sigma = self.ekf.gps_innovation(gps.x_m, gps.y_m, gps_sigma_m=self.gps_nominal_sigma_m)
            status = self.detector.update(True, err_m, sigma, visual_pos_std_m=pos_std_m)
            gps_px_x, gps_px_y = self.map_engine.meters_to_px(gps.x_m, gps.y_m)
            gps_lat, gps_lon = self.map_engine.meters_to_latlon(gps.x_m, gps.y_m)
            self.gps_trail.append([round(gps_px_x, 1), round(gps_px_y, 1)])
        else:
            status = self.detector.update(False, None, None, visual_pos_std_m=pos_std_m)
            gps_px_x, gps_px_y = None, None
            gps_lat, gps_lon = None, None

        # Track real-time detection latency for judge HUD readout
        if (
            self.injector.mode != "NONE"
            and self.injector.attack_start_s is not None
            and not self._attack_alerted
            and status.state == SpoofDetector.COMPROMISED
        ):
            self.last_detected_latency_s = round(t - self.injector.attack_start_s, 2)
            self._attack_alerted = True

        # 4. MAVLink output
        est_x, est_y = self.ekf.position
        est_vx, est_vy = self.ekf.velocity
        est_px_x, est_px_y = self.map_engine.meters_to_px(est_x, est_y)
        est_lat, est_lon = self.map_engine.meters_to_latlon(est_x, est_y)
        true_px_x, true_px_y = self.map_engine.meters_to_px(cam.true_x_m, cam.true_y_m)

        self.mav.send_heartbeat()
        self._mav_pos_counter += 1
        if self._mav_pos_counter % 4 == 0:
            self.mav.send_position(est_lat, est_lon, cam.altitude_m, est_vx, est_vy, cam.heading_deg)
        if status.state_changed:
            sev = (
                "CRITICAL"
                if status.state == SpoofDetector.COMPROMISED
                else ("WARNING" if status.state == SpoofDetector.SUSPECT else "INFO")
            )
            self.mav.send_alert(f"TRUEFIX: {status.state} ({status.alert_reason})", sev)

        # Trails & rolling residual history
        self.true_trail.append([round(true_px_x, 1), round(true_px_y, 1)])
        self.est_trail.append([round(est_px_x, 1), round(est_px_y, 1)])
        self.residual_history.append(
            {
                "t": round(t, 1),
                "sigma": round(status.mahalanobis_sigma, 2) if status.mahalanobis_sigma is not None else None,
                "window_sigma": round(status.window_mean_sigma, 2) if status.window_mean_sigma is not None else None,
                "error_m": round(status.error_m, 1) if status.error_m is not None else None,
                "gps_available": gps.available,
                "state": status.state,
            }
        )

        ekf_true_err = math.hypot(est_x - cam.true_x_m, est_y - cam.true_y_m)
        terrain_now = self.terrain_risk.query_meters(est_x, est_y)
        footprint = (
            [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in fix.footprint_px]
            if fix.footprint_px is not None
            else None
        )
        manual_wp_px = (
            list(self.map_engine.meters_to_px(*self.sim.manual_target))
            if self.sim.manual_target is not None
            else None
        )

        # Capture an incident JSON bundle with SHA-256 integrity digest on GPS_COMPROMISED
        if status.state_changed and status.state == SpoofDetector.COMPROMISED:
            self._capture_incident(
                t=t,
                status=status,
                fix=fix,
                visual_source=visual_source,
                terrain_now=terrain_now,
                est_lat=est_lat,
                est_lon=est_lon,
                gps_lat=gps_lat,
                gps_lon=gps_lon,
            )

        self._latest_snapshot = {
            "t": round(t, 2),
            "paused": self.paused,
            "speed_mult": self.speed_mult,
            "blur_test": self.blur_test,
            "fps": round(self._fps_ema if self._fps_ema > 0 else 1000.0 / max(1.0, fix.latency_ms), 1),
            "matcher_algo": self.matcher.algorithm,
            "matcher_latency_ms": round(fix.latency_ms, 1),
            "visual_source": visual_source,
            "visual_ok": fix.ok,
            "visual_reason": fix.reason,
            "inliers": fix.inliers,
            "total_matches": fix.total_matches,
            "confidence": round(fix.confidence, 3),
            "flow_points": flow_est.tracked_points,
            "terrain_risk": terrain_now,
            "heading_deg": round(cam.heading_deg, 1),
            "altitude_m": round(cam.altitude_m, 1),
            "speed_mps": round(math.hypot(cam.true_vx_mps, cam.true_vy_mps), 1),
            "status": {
                "state": status.state,
                "nav_mode": status.nav_mode,
                "alert_reason": status.alert_reason,
                "gps_trusted": status.gps_trusted,
                "error_m": round(status.error_m, 1) if status.error_m is not None else None,
                "mahalanobis_sigma": (
                    round(status.mahalanobis_sigma, 2) if status.mahalanobis_sigma is not None else None
                ),
                "window_mean_sigma": (
                    round(status.window_mean_sigma, 2) if status.window_mean_sigma is not None else None
                ),
                "detect_latency_s": self.last_detected_latency_s,
                "gps_reported_sigma_m": round(gps.noise_sigma_m, 1) if gps.available else None,
            },
            "thresholds": {
                "suspect_sigma": self.detector.suspect_sigma,
                "compromised_sigma": self.detector.compromised_sigma,
            },
            "attack_mode": self.injector.mode,
            "positions": {
                "true_px": [round(true_px_x, 1), round(true_px_y, 1)],
                "est_px": [round(est_px_x, 1), round(est_px_y, 1)],
                "gps_px": [round(gps_px_x, 1), round(gps_px_y, 1)] if gps_px_x is not None else None,
                "est_lat": round(est_lat, 6),
                "est_lon": round(est_lon, 6),
                "gps_lat": round(gps_lat, 6) if gps_lat is not None else None,
                "gps_lon": round(gps_lon, 6) if gps_lon is not None else None,
                "ekf_pos_std_m": round(self.ekf.pos_std_m, 2),
                "ekf_true_err_m": round(ekf_true_err, 2),
                "footprint_px": footprint,
                "manual_wp_px": [round(manual_wp_px[0], 1), round(manual_wp_px[1], 1)] if manual_wp_px else None,
            },
            "trails": {
                "true": list(self.true_trail),
                "est": list(self.est_trail),
                "gps": list(self.gps_trail),
            },
            "residual_history": list(self.residual_history),
            "mavlink_logs": self.mav.recent_logs(limit=24),
            "preview_b64": self._encode_preview_jpeg(fix._vis_preview),
            "has_incident": self._latest_incident is not None,
            "incident_id": self._latest_incident["incident_id"] if self._latest_incident else None,
        }

    def _capture_incident(
        self,
        t: float,
        status: Any,
        fix: Any,
        visual_source: str,
        terrain_now: dict[str, Any],
        est_lat: float,
        est_lon: float,
        gps_lat: float | None,
        gps_lon: float | None,
    ) -> None:
        self._incident_seq += 1
        inc_id = f"TF-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{self._incident_seq:02d}"
        body = {
            "incident_id": inc_id,
            "captured_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "sim_time_s": round(t, 2),
            "alert_state": status.state,
            "alert_reason": status.alert_reason,
            "nav_mode": status.nav_mode,
            "detect_latency_s": self.last_detected_latency_s,
            "gps_error_m": round(status.error_m, 2) if status.error_m is not None else None,
            "mahalanobis_sigma": (
                round(status.mahalanobis_sigma, 3) if status.mahalanobis_sigma is not None else None
            ),
            "window_mean_sigma": (
                round(status.window_mean_sigma, 3) if status.window_mean_sigma is not None else None
            ),
            "visual_source": visual_source,
            "matcher_algo": self.matcher.algorithm,
            "inliers": fix.inliers,
            "confidence": round(fix.confidence, 3),
            "terrain_risk": terrain_now,
            "truefix_estimate_latlon": [round(est_lat, 7), round(est_lon, 7)],
            "reported_gps_latlon": (
                [round(gps_lat, 7), round(gps_lon, 7)] if gps_lat is not None and gps_lon is not None else None
            ),
            "residual_trace": list(self.residual_history)[-40:],
            "keyframe_jpeg_b64": self._encode_preview_jpeg(fix._vis_preview),
        }
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()
        self._latest_incident = {
            **body,
            "integrity": {
                "algorithm": "SHA-256",
                "type": "integrity_digest_not_digital_signature",
                "sha256": digest,
            },
        }

    # --- Public Thread-Safe Controls ---

    def get_meta(self) -> dict[str, Any]:
        waypoints_px = [
            [round(p[0], 1), round(p[1], 1)]
            for p in (self.map_engine.meters_to_px(x, y) for x, y in self.sim.waypoints)
        ]
        return {
            "app": self.cfg["app"],
            "map": self.map_engine.summary(),
            "waypoints_px": waypoints_px,
            "thresholds": {
                "suspect_sigma": self.detector.suspect_sigma,
                "compromised_sigma": self.detector.compromised_sigma,
            },
            "matcher_algo": self.matcher.algorithm,
            "mavlink_target": self.mav.udp_target,
            "terrain_risk": self.terrain_risk.summary,
        }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest_snapshot)

    def get_benchmarks(self) -> dict[str, Any]:
        eval_dir = self.root / "eval"
        bench_path = eval_dir / "benchmark_summary.json"
        if not bench_path.exists():
            return {"available": False, "scenarios": []}

        payload = json.loads(bench_path.read_text(encoding="utf-8"))
        rel_path = eval_dir / "reliability_summary.json"
        if rel_path.exists():
            rel = json.loads(rel_path.read_text(encoding="utf-8"))
            payload["reliability"] = {
                "episode_metrics": rel.get("episode_metrics"),
                "frame_metrics": rel.get("frame_metrics"),
                "benign_exposure_s": rel.get("benign_exposure_s"),
                "benign_false_alarm_episodes": rel.get("benign_false_alarm_episodes"),
                "chart_url": "/api/eval-chart/reliability",
            }
        rob_path = eval_dir / "robustness_summary.json"
        if rob_path.exists():
            rob = json.loads(rob_path.read_text(encoding="utf-8"))
            payload["robustness"] = {
                "failure_thresholds": rob.get("failure_thresholds"),
                "sensor_dropout_recovery": rob.get("sensor_dropout_recovery"),
                "chart_url": "/api/eval-chart/robustness",
            }
        geo_path = eval_dir / "geo2_validation_summary.json"
        if geo_path.exists():
            geo = json.loads(geo_path.read_text(encoding="utf-8"))
            payload["geo2"] = {
                "map_name": geo.get("map", {}).get("name"),
                "terrain_risk": geo.get("terrain_risk"),
                "algorithms": geo.get("algorithms"),
            }
        return payload

    def trigger_attack(
        self,
        mode: str,
        magnitude_m: float = 120.0,
        drift_rate_mps: float = 3.5,
        angle_deg: float = 28.0,
    ) -> dict[str, Any]:
        with self._lock:
            m = mode.upper().strip()
            self.injector.trigger(
                m,
                timestamp_s=self.sim.timestamp_s,
                magnitude_m=magnitude_m,
                drift_rate_mps=drift_rate_mps,
                angle_deg=angle_deg,
            )
            self._attack_alerted = False
            if m == "NONE":
                self.last_detected_latency_s = None
                self.mav.send_alert("TRUEFIX: GPS ATTACK CLEARED BY OPERATOR", "INFO")
            else:
                self.mav.send_alert(f"SIM: INJECTED {m} ATTACK", "WARNING")
        return {"ok": True, "attack_mode": m}

    def set_manual_gps_px(self, px_x: float, px_y: float) -> dict[str, Any]:
        with self._lock:
            target_x_m, target_y_m = self.map_engine.px_to_meters(px_x, px_y)
            offset_x = target_x_m - self.sim.x_m
            offset_y = target_y_m - self.sim.y_m
            offset_m = math.hypot(offset_x, offset_y)
            if offset_m < 4.0:
                if self.injector.mode == "MANUAL":
                    self.injector.reset()
                    self._attack_alerted = False
                    self.last_detected_latency_s = None
                    self.mav.send_alert("TRUEFIX: MANUAL GPS OFFSET CLEARED", "INFO")
                return {"ok": True, "offset_m": round(offset_m, 1), "attack_mode": self.injector.mode}
            was_manual = self.injector.mode == "MANUAL"
            self.injector.set_manual_offset(offset_x, offset_y, timestamp_s=self.sim.timestamp_s)
            if not was_manual:
                self._attack_alerted = False
                self.mav.send_alert("SIM: MANUAL GPS OFFSET APPLIED", "WARNING")
        return {"ok": True, "offset_m": round(offset_m, 1), "attack_mode": "MANUAL"}

    def get_latest_incident(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._latest_incident) if self._latest_incident is not None else None

    def set_waypoint_px(self, px_x: float, px_y: float) -> dict[str, Any]:
        with self._lock:
            x_m, y_m = self.map_engine.px_to_meters(px_x, px_y)
            self.sim.set_waypoint(x_m, y_m)
        return {"ok": True, "target_px": [round(px_x, 1), round(px_y, 1)]}

    def set_steer(self, vx_mps: float, vy_mps: float) -> dict[str, Any]:
        with self._lock:
            self.sim.set_manual_velocity(vx_mps, vy_mps)
        return {"ok": True}

    def set_control(
        self,
        action: str | None = None,
        matcher: str | None = None,
        speed_mult: float | None = None,
        blur_test: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if action == "pause":
                self.paused = True
            elif action == "resume":
                self.paused = False
            elif action == "toggle_pause":
                self.paused = not self.paused
            elif action == "patrol":
                self.sim.resume_patrol()
            elif action == "reset":
                self.sim.reset()
                self.flow.reset()
                self.ekf.reset(self.sim.x_m, self.sim.y_m)
                self.detector.reset()
                self.injector.reset(reseed=True)
                self.residual_history.clear()
                self.true_trail.clear()
                self.est_trail.clear()
                self.gps_trail.clear()
                self.last_detected_latency_s = None
                self._attack_alerted = False
                self._latest_incident = None
                self._incident_seq = 0
                self._mav_pos_counter = 0
                self._fps_ema = 0.0
                self.blur_test = False
                self.paused = False
                self._step_once(dt_s=0.12)

            if matcher is not None:
                self.matcher.set_algorithm(matcher)
            if speed_mult is not None:
                self.speed_mult = max(0.5, min(3.0, float(speed_mult)))
            if blur_test is not None:
                self.blur_test = bool(blur_test)

        return {
            "ok": True,
            "paused": self.paused,
            "matcher_algo": self.matcher.algorithm,
            "speed_mult": self.speed_mult,
            "blur_test": self.blur_test,
        }
