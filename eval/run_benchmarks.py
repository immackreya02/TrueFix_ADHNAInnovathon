"""Reproducible headless benchmark runner for TrueFix.

Runs all GNSS attack scenarios against the offline Virudhunagar mosaic and
writes real measured results to:
  - eval/benchmark_summary.json (loaded by the GCS Benchmarks tab)
  - eval/benchmark_results.csv
  - eval/benchmark_charts.png

Usage:
    python eval/run_benchmarks.py
    python eval/run_benchmarks.py --algo sift
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.attack_injector import AttackInjector
from core.ekf import NavigationEKF
from core.map_engine import MapEngine
from core.optical_flow import OpticalFlowTracker
from core.spoof_detector import SpoofDetector
from core.visual_matcher import VisualMatcher
from sources.sim_flight import SimulatedFlightSource


def evaluate_scenario(
    name: str,
    map_engine: MapEngine,
    algo: str,
    attack_mode: str,
    attack_at_s: float | None,
    recover_at_s: float | None,
    duration_s: float,
    dt_s: float = 0.2,
    magnitude_m: float = 120.0,
    drift_rate_mps: float = 3.5,
) -> dict:
    sim = SimulatedFlightSource(map_engine, enable_perturbations=True, seed=2026)
    matcher = VisualMatcher(map_engine, algorithm=algo)
    flow = OpticalFlowTracker(map_engine.meters_per_px)
    ekf = NavigationEKF(sim.x_m, sim.y_m)
    detector = SpoofDetector()
    injector = AttackInjector(nominal_sigma_m=2.8, seed=1337)

    steps = int(duration_s / dt_s)
    detected_s: float | None = None
    recovered_s: float | None = None
    drift_at_detect_m: float | None = None
    false_alarms = 0
    normal_frames = 0
    ekf_errs: list[float] = []
    match_locks = 0
    frame_times_ms: list[float] = []

    for _ in range(steps):
        t0 = time.perf_counter()
        cam = sim.step(dt_s=dt_s)
        t = cam.timestamp_s

        if attack_at_s is not None and abs(t - attack_at_s) < dt_s * 0.51 and injector.mode == "NONE":
            injector.trigger(
                attack_mode,
                timestamp_s=t,
                magnitude_m=magnitude_m,
                drift_rate_mps=drift_rate_mps,
            )
        if recover_at_s is not None and abs(t - recover_at_s) < dt_s * 0.51 and injector.mode != "NONE":
            injector.reset()

        ekf.predict(dt_s)
        flow_est = flow.update(cam.frame_bgr, heading_deg=cam.heading_deg)
        if flow_est.ok:
            ekf.update_flow(flow_est.dx_m, flow_est.dy_m, dt_s, confidence=flow_est.confidence)

        px, py = ekf.position
        fix = matcher.localize(cam.frame_bgr, prior_x_m=px, prior_y_m=py, enforce_jump_gate=True)
        if fix.ok:
            match_locks += 1
            ekf.update_visual(fix.x_m, fix.y_m, confidence=fix.confidence)

        gps = injector.apply(cam.true_x_m, cam.true_y_m, dt_s)
        if gps.available and gps.x_m is not None and gps.y_m is not None:
            err_m, sigma = ekf.gps_innovation(gps.x_m, gps.y_m, gps_sigma_m=4.5)
            status = detector.update(True, err_m, sigma, visual_pos_std_m=ekf.pos_std_m)
        else:
            err_m = None
            status = detector.update(False, None, None, visual_pos_std_m=ekf.pos_std_m)

        frame_times_ms.append((time.perf_counter() - t0) * 1000.0)
        ex, ey = ekf.position
        ekf_errs.append(math.hypot(ex - cam.true_x_m, ey - cam.true_y_m))

        if attack_at_s is None or t < attack_at_s - dt_s * 0.51:
            normal_frames += 1
            if status.state == SpoofDetector.COMPROMISED:
                false_alarms += 1

        if attack_at_s is not None and t >= attack_at_s and detected_s is None:
            if status.state == SpoofDetector.COMPROMISED:
                detected_s = round(t - attack_at_s, 2)
                if gps.available:
                    drift_at_detect_m = round(err_m, 1)

        if recover_at_s is not None and t >= recover_at_s and detected_s is not None and recovered_s is None:
            if status.state == SpoofDetector.NORMAL:
                recovered_s = round(t - recover_at_s, 2)

    avg_ms = float(np.mean(frame_times_ms))
    return {
        "scenario": name,
        "attack_mode": attack_mode,
        "frames": steps,
        "match_rate_pct": round((match_locks / max(1, steps)) * 100.0, 1),
        "false_alarm_pct": round((false_alarms / max(1, normal_frames)) * 100.0, 2),
        "detect_latency_s": detected_s,
        "drift_at_detect_m": drift_at_detect_m,
        "recover_latency_s": recovered_s,
        "ekf_rmse_m": round(float(np.sqrt(np.mean(np.square(ekf_errs)))), 2),
        "ekf_max_err_m": round(float(np.max(ekf_errs)), 2),
        "avg_fps": round(1000.0 / max(1e-3, avg_ms), 1),
        "final_state": detector.state,
    }


def save_chart(scenarios: list[dict], out_path: Path, algo: str) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0b0f14",
            "axes.facecolor": "#111720",
            "axes.edgecolor": "#233040",
            "axes.labelcolor": "#8b9bb0",
            "text.color": "#e6edf3",
            "xtick.color": "#8b9bb0",
            "ytick.color": "#8b9bb0",
            "grid.color": "#1e2937",
            "font.family": "monospace",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=150)

    attack_items = [s for s in scenarios if s["detect_latency_s"] is not None]
    names_a = [s["scenario"] for s in attack_items]
    lat_vals = [s["detect_latency_s"] for s in attack_items]
    colors_a = ["#22c55e" if v < 2.0 else "#f59e0b" for v in lat_vals]

    bars1 = ax1.barh(names_a, lat_vals, color=colors_a, height=0.52)
    ax1.set_title(f"Detection Latency ({algo.upper()})", fontsize=11, pad=10)
    ax1.set_xlabel("Seconds (lower is faster)")
    ax1.grid(axis="x", linestyle="--", linewidth=0.6)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(lat_vals) * 1.24 if lat_vals else 5)
    for bar, val in zip(bars1, lat_vals):
        ax1.text(val + 0.12, bar.get_y() + bar.get_height() / 2, f"{val:.2f}s", va="center", fontsize=9)

    names_all = [s["scenario"] for s in scenarios]
    rmse_vals = [s["ekf_rmse_m"] for s in scenarios]
    bars2 = ax2.barh(names_all, rmse_vals, color="#38bdf8", height=0.52)
    ax2.set_title("TrueFix EKF Position RMSE", fontsize=11, pad=10)
    ax2.set_xlabel("Meters (vs ground truth)")
    ax2.grid(axis="x", linestyle="--", linewidth=0.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(rmse_vals) * 1.35 if rmse_vals else 2)
    for bar, val in zip(bars2, rmse_vals):
        ax2.text(val + 0.03, bar.get_y() + bar.get_height() / 2, f"{val:.2f}m", va="center", fontsize=9)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TrueFix headless scenario benchmarks.")
    parser.add_argument("--algo", choices=["orb", "sift"], default="orb")
    args = parser.parse_args()

    map_engine = MapEngine(ROOT / "assets" / "map.png", ROOT / "assets" / "map_meta.json")
    specs = [
        ("NORMAL_JITTER", "NONE", None, None, 12.0),
        ("JUMP_120M", "JUMP", 4.0, 10.0, 16.0),
        ("SLOW_DRIFT_3.5", "SLOW_DRIFT", 3.0, 15.0, 20.0),
        ("BLACKOUT", "BLACKOUT", 4.0, 10.0, 16.0),
        ("JAM_NOISE", "JAM_NOISE", 4.0, 10.0, 16.0),
    ]

    print(f"Running TrueFix benchmarks ({args.algo.upper()}) on {map_engine.meta['name']}...")
    results = []
    for name, mode, atk_s, rec_s, dur_s in specs:
        res = evaluate_scenario(name, map_engine, args.algo, mode, atk_s, rec_s, dur_s)
        results.append(res)
        det = f"{res['detect_latency_s']:.2f}s" if res["detect_latency_s"] is not None else "-"
        rec = f"{res['recover_latency_s']:.2f}s" if res["recover_latency_s"] is not None else "-"
        print(
            f"  {name:<16} FA={res['false_alarm_pct']:>4.1f}%  "
            f"det={det:<7} rec={rec:<7} rmse={res['ekf_rmse_m']:.2f}m  "
            f"match={res['match_rate_pct']:.0f}%  fps={res['avg_fps']:.1f}"
        )

    eval_dir = ROOT / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "available": True,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "algorithm": args.algo,
        "map_name": map_engine.meta.get("name", "offline_map"),
        "meters_per_px": map_engine.meters_per_px,
        "scenarios": results,
    }
    json_path = eval_dir / "benchmark_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = eval_dir / "benchmark_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    chart_path = eval_dir / "benchmark_charts.png"
    save_chart(results, chart_path, args.algo)

    print(f"\nSaved: {json_path}")
    print(f"Saved: {csv_path}")
    print(f"Saved: {chart_path}")


if __name__ == "__main__":
    main()
