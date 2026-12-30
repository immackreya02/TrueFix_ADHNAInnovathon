"""Validation Pass 4: Independent unseen geography evaluation (zero retuning).

Downloads a distinct offline satellite mosaic (default: Rameswaram coastal +
town mixed terrain — real water, sand, roads, and sparse structures) into
eval/geo2/ and evaluates TerrainRiskMap, ORB, SIFT, and blind anomaly detection
without touching the active assets/map.png or tuning any threshold.

Usage:
    python eval/run_geo_validation.py
    python eval/run_geo_validation.py --lat 9.2876 --lon 79.3129 --name "Rameswaram Coast"
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.attack_injector import AttackInjector
from core.ekf import LinearKalmanFilter2D
from core.map_engine import MapEngine
from core.optical_flow import OpticalFlowTracker
from core.spoof_detector import SpoofDetector
from core.terrain_risk import TerrainRiskMap
from core.visual_matcher import VisualMatcher
from scripts.build_map import fetch_esri_mosaic
from sources.sim_flight import SimulatedFlightSource


def evaluate_geo(map_engine: MapEngine) -> dict:
    # 1. Terrain readiness breakdown (tests absolute floors on real water/sand!)
    risk = TerrainRiskMap(map_engine, cell_px=64)
    risk_summary = risk.compute()

    # 2. ORB vs SIFT localization + Jump spoof test across identical simulated path
    algo_stats = {}
    for algo in ("orb", "sift"):
        sim = SimulatedFlightSource(map_engine, enable_perturbations=True, seed=9001)
        matcher = VisualMatcher(map_engine, algorithm=algo)
        flow = OpticalFlowTracker(map_engine.meters_per_px)
        kf = LinearKalmanFilter2D(sim.x_m, sim.y_m)
        detector = SpoofDetector()
        injector = AttackInjector(nominal_sigma_m=2.8, seed=9002)

        locks = 0
        errs = []
        inliers = []
        lats = []
        fa_frames = 0
        normal_frames = 0
        detect_s = None
        dt_s = 0.2
        steps = 80
        attack_at_s = 6.0

        for _ in range(steps):
            cam = sim.step(dt_s=dt_s)
            t = cam.timestamp_s
            if t >= attack_at_s and injector.mode == "NONE":
                injector.trigger("JUMP", timestamp_s=t, magnitude_m=120.0)

            kf.predict(dt_s)
            fl = flow.update(cam.frame_bgr, heading_deg=cam.heading_deg)
            if fl.ok:
                kf.update_flow(fl.dx_m, fl.dy_m, dt_s, confidence=fl.confidence)

            px, py = kf.position
            fix = matcher.localize(cam.frame_bgr, prior_x_m=px, prior_y_m=py, enforce_jump_gate=True)
            lats.append(fix.latency_ms)
            if fix.ok:
                locks += 1
                errs.append(math.hypot(fix.x_m - cam.true_x_m, fix.y_m - cam.true_y_m))
                inliers.append(fix.inliers)
                kf.update_visual(fix.x_m, fix.y_m, confidence=fix.confidence)

            gps = injector.apply(cam.true_x_m, cam.true_y_m, dt_s)
            if gps.available and gps.x_m is not None and gps.y_m is not None:
                err_m, sigma = kf.gps_innovation(gps.x_m, gps.y_m, gps_sigma_m=4.5)
                status = detector.update(True, err_m, sigma, visual_pos_std_m=kf.pos_std_m)
            else:
                status = detector.update(False, None, None, visual_pos_std_m=kf.pos_std_m)

            if t < attack_at_s - 0.1:
                normal_frames += 1
                if status.state == SpoofDetector.COMPROMISED:
                    fa_frames += 1
            elif detect_s is None and status.state == SpoofDetector.COMPROMISED:
                detect_s = round(t - attack_at_s, 2)

        algo_stats[algo] = {
            "frames": steps,
            "lock_rate_pct": round((locks / steps) * 100.0, 1),
            "mean_err_m": round(float(np.mean(errs)), 2) if errs else None,
            "max_err_m": round(float(np.max(errs)), 2) if errs else None,
            "avg_inliers": round(float(np.mean(inliers)), 1) if inliers else 0.0,
            "avg_latency_ms": round(float(np.mean(lats)), 1),
            "false_alarm_pct": round((fa_frames / max(1, normal_frames)) * 100.0, 1),
            "jump_detect_latency_s": detect_s,
        }

    return {
        "terrain_risk": {k: v for k, v in risk_summary.items() if k != "map_sha256"},
        "algorithms": algo_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent unseen geography validation.")
    parser.add_argument("--lat", type=float, default=9.2876)
    parser.add_argument("--lon", type=float, default=79.3129)
    parser.add_argument("--zoom", type=int, default=17)
    parser.add_argument("--cols", type=int, default=6)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--name", type=str, default="Rameswaram Coastal Mixed Sector")
    args = parser.parse_args()

    out_dir = ROOT / "eval" / "geo2"
    out_dir.mkdir(parents=True, exist_ok=True)
    map_path = out_dir / "map.png"
    meta_path = out_dir / "map_meta.json"

    if not map_path.exists() or not meta_path.exists():
        print(f"Downloading unseen validation mosaic: {args.name} ({args.lat}, {args.lon})...")
        mosaic, meta = fetch_esri_mosaic(args.lat, args.lon, args.zoom, args.cols, args.rows, name=args.name)
        mosaic.save(map_path, format="PNG", optimize=True)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    else:
        print(f"Using cached validation mosaic at {out_dir}")

    map_engine = MapEngine(map_path, meta_path)
    report = evaluate_geo(map_engine)
    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "note": "Zero parameter retuning applied relative to primary Virudhunagar configuration.",
        "map": map_engine.summary(),
        **report,
    }
    out_json = ROOT / "eval" / "geo2_validation_summary.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Unseen Geography Terrain Breakdown ===")
    tr = report["terrain_risk"]
    print(f"  SAFE={tr['safe_pct']}% | CAUTION={tr['caution_pct']}% | BLIND_SPOT={tr['blind_spot_pct']}% | mean={tr['mean_readiness']}")
    print("\n=== Unseen Geography Localization (Zero Retuning) ===")
    for algo, st in report["algorithms"].items():
        print(
            f"  {algo.upper():<5} lock={st['lock_rate_pct']:>5.1f}% | mean_err={st['mean_err_m']}m | "
            f"inliers={st['avg_inliers']} | FA={st['false_alarm_pct']}% | jump_det={st['jump_detect_latency_s']}s | "
            f"lat={st['avg_latency_ms']}ms"
        )
    print(f"\nSaved: {out_json}")


if __name__ == "__main__":
    main()
