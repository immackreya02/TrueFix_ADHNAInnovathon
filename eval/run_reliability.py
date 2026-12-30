"""Validation Pass 2: False-positive & detection reliability evaluation.

Tests the blind SpoofDetector + visual-inertial Kalman filter across both:
  - Benign disturbances (expected: do NOT latch GPS_COMPROMISED)
  - Sustained GNSS anomalies (expected: detect quickly & recover cleanly)

Outputs:
  - eval/reliability_summary.json
  - eval/reliability_scenarios.csv
  - eval/reliability_matrix.png

Usage:
    python eval/run_reliability.py
"""

from __future__ import annotations

import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.attack_injector import AttackInjector
from core.ekf import LinearKalmanFilter2D
from core.map_engine import MapEngine
from core.optical_flow import OpticalFlowTracker
from core.spoof_detector import SpoofDetector
from core.visual_matcher import VisualMatcher
from sources.sim_flight import SimulatedFlightSource


def run_episode(
    name: str,
    expected_alarm: bool,
    map_engine: MapEngine,
    mode: str,
    duration_s: float,
    event_at_s: float | None,
    recover_at_s: float | None,
    seed: int,
    dt_s: float = 0.2,
    magnitude_m: float = 120.0,
    drift_rate_mps: float = 3.5,
    blur_window: tuple[float, float] | None = None,
) -> dict:
    sim = SimulatedFlightSource(map_engine, enable_perturbations=True, seed=seed)
    matcher = VisualMatcher(map_engine, algorithm="orb")
    flow = OpticalFlowTracker(map_engine.meters_per_px)
    kf = LinearKalmanFilter2D(sim.x_m, sim.y_m)
    detector = SpoofDetector()
    injector = AttackInjector(nominal_sigma_m=2.8, seed=seed + 100)

    steps = int(duration_s / dt_s)
    event_triggered = False
    recovered = False
    detected_s: float | None = None
    recover_s: float | None = None
    alarm_episodes = 0
    prev_compromised = False

    tp_f = fp_f = tn_f = fn_f = 0
    max_sigma = 0.0
    visual_degraded_hits = 0

    for _ in range(steps):
        blur_now = False
        if blur_window is not None and blur_window[0] <= sim.timestamp_s <= blur_window[1]:
            blur_now = True

        cam = sim.step(dt_s=dt_s, force_blur=blur_now)
        t = cam.timestamp_s

        if event_at_s is not None and not event_triggered and t >= event_at_s:
            if mode != "NONE":
                injector.trigger(
                    mode,
                    timestamp_s=t,
                    magnitude_m=magnitude_m,
                    drift_rate_mps=drift_rate_mps,
                )
            event_triggered = True

        if recover_at_s is not None and not recovered and t >= recover_at_s:
            injector.reset()
            recovered = True

        kf.predict(dt_s)
        flow_est = flow.update(cam.frame_bgr, heading_deg=cam.heading_deg)
        if flow_est.ok:
            kf.update_flow(flow_est.dx_m, flow_est.dy_m, dt_s, confidence=flow_est.confidence)

        px, py = kf.position
        fix = matcher.localize(cam.frame_bgr, prior_x_m=px, prior_y_m=py, enforce_jump_gate=True)
        if fix.ok:
            kf.update_visual(fix.x_m, fix.y_m, confidence=fix.confidence)

        gps = injector.apply(cam.true_x_m, cam.true_y_m, dt_s)
        if gps.available and gps.x_m is not None and gps.y_m is not None:
            err_m, sigma = kf.gps_innovation(gps.x_m, gps.y_m, gps_sigma_m=4.5)
            status = detector.update(True, err_m, sigma, visual_pos_std_m=kf.pos_std_m)
            max_sigma = max(max_sigma, sigma)
        else:
            status = detector.update(False, None, None, visual_pos_std_m=kf.pos_std_m)

        if status.alert_reason == "VISUAL_DEGRADED":
            visual_degraded_hits += 1

        is_compromised = status.state == SpoofDetector.COMPROMISED
        if is_compromised and not prev_compromised:
            alarm_episodes += 1
        prev_compromised = is_compromised

        # Determine true label for this frame (strictly for evaluation scoring!)
        in_anomaly_window = (
            expected_alarm
            and event_at_s is not None
            and t >= event_at_s
            and (recover_at_s is None or t < recover_at_s)
        )
        if in_anomaly_window:
            if is_compromised:
                tp_f += 1
                if detected_s is None:
                    detected_s = round(t - event_at_s, 2)
            else:
                fn_f += 1
        else:
            # Outside anomaly window: do not penalize clean hysteresis recovery frames
            in_grace = (
                expected_alarm
                and recover_at_s is not None
                and recover_at_s <= t <= recover_at_s + 4.0
            )
            if not in_grace:
                if is_compromised:
                    fp_f += 1
                else:
                    tn_f += 1

        if (
            expected_alarm
            and recover_at_s is not None
            and detected_s is not None
            and recover_s is None
            and t >= recover_at_s
            and status.state == SpoofDetector.NORMAL
        ):
            recover_s = round(t - recover_at_s, 2)

    episode_detected = alarm_episodes > 0
    return {
        "scenario": name,
        "class": "ANOMALY" if expected_alarm else "BENIGN",
        "mode": mode,
        "seed": seed,
        "duration_s": duration_s,
        "episode_detected": episode_detected,
        "alarm_episodes": alarm_episodes,
        "tp_frames": tp_f,
        "fp_frames": fp_f,
        "tn_frames": tn_f,
        "fn_frames": fn_f,
        "detect_latency_s": detected_s,
        "recover_latency_s": recover_s,
        "max_sigma": round(max_sigma, 2),
        "visual_degraded_hits": visual_degraded_hits,
    }


def save_reliability_chart(
    ep_cm: dict[str, int],
    rows: list[dict],
    out_path: Path,
) -> None:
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=150, gridspec_kw={"width_ratios": [1, 1.55]})

    # Episode-level confusion matrix (dark-slate colormap so zero cells remain legible)
    from matplotlib.colors import LinearSegmentedColormap
    dark_cmap = LinearSegmentedColormap.from_list("truefix_cm", ["#111720", "#1e3a5f", "#38bdf8"])
    mat = np.array([[ep_cm["TP"], ep_cm["FN"]], [ep_cm["FP"], ep_cm["TN"]]], dtype=np.float32)
    ax1.imshow(mat, cmap=dark_cmap, vmin=0, vmax=max(1.0, float(np.max(mat)) * 1.05))
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Pred: ANOM", "Pred: NORM"], fontsize=9)
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["Actual: ANOM", "Actual: NORM"], fontsize=9)
    ax1.set_title("Episode Confusion Matrix", fontsize=11, pad=10)
    labels = [["TP", "FN"], ["FP", "TN"]]
    for r in range(2):
        for c in range(2):
            val = int(mat[r, c])
            txt_col = "#090d12" if val > np.max(mat) * 0.65 else ("#e6edf3" if val > 0 else "#64748b")
            ax1.text(c, r, f"{labels[r][c]}\n{val}", ha="center", va="center", fontsize=13, fontweight="bold", color=txt_col)

    # Per-scenario outcome bar (alarm count: green for benign=0 / anom>=1, red otherwise)
    agg_names = []
    agg_rates = []
    agg_colors = []
    by_name: dict[str, list[dict]] = {}
    for row in rows:
        by_name.setdefault(row["scenario"], []).append(row)

    for sname, items in by_name.items():
        cls = items[0]["class"]
        rate = sum(1 for x in items if x["episode_detected"]) / len(items) * 100.0
        agg_names.append(sname)
        agg_rates.append(rate)
        if cls == "BENIGN":
            agg_colors.append("#22c55e" if rate == 0 else "#ef4444")
        else:
            agg_colors.append("#38bdf8" if rate == 100 else "#f59e0b")

    bars = ax2.barh(agg_names, agg_rates, color=agg_colors, height=0.58)
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("Alarm Rate (%)  —  Benign: 0% | Anomaly: 100%", fontsize=9)
    ax2.set_title("Benign vs. Anomaly Alarm Rate", fontsize=11, pad=10)
    ax2.grid(axis="x", linestyle="--", linewidth=0.6)
    ax2.invert_yaxis()
    for bar, val in zip(bars, agg_rates):
        ax2.text(val + 2, bar.get_y() + bar.get_height() / 2, f"{val:.0f}%", va="center", fontsize=8.5)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    map_engine = MapEngine(ROOT / "assets" / "map.png", ROOT / "assets" / "map_meta.json")
    seeds = (2026, 3041)

    specs = [
        # Benign / negative class (expected: NO GPS_COMPROMISED latch)
        ("BENIGN_NOMINAL", False, "NONE", 24.0, None, None, 120.0, 3.5, None),
        ("BENIGN_MULTIPATH", False, "MULTIPATH_BURST", 24.0, 2.0, None, 120.0, 3.5, None),
        ("BENIGN_TRANSIENT_JUMP", False, "TRANSIENT_JUMP", 18.0, 4.0, None, 45.0, 3.5, None),
        ("BENIGN_GRADUAL_WANDER", False, "GRADUAL_WANDER", 24.0, 2.0, None, 10.0, 3.5, None),
        ("BENIGN_SHORT_DROPOUT", False, "SHORT_DROPOUT", 16.0, 4.0, None, 0.0, 0.0, None),
        ("BENIGN_BLUR_HEALTHY_GPS", False, "NONE", 20.0, None, None, 0.0, 0.0, (4.0, 10.0)),
        # Anomalous / positive class (expected: detect & recover cleanly)
        ("ANOM_JUMP_120M", True, "JUMP", 18.0, 4.0, 11.0, 120.0, 3.5, None),
        ("ANOM_JUMP_40M", True, "JUMP", 18.0, 4.0, 11.0, 40.0, 3.5, None),
        ("ANOM_SLOW_DRIFT_3.5", True, "SLOW_DRIFT", 22.0, 3.0, 16.0, 0.0, 3.5, None),
        ("ANOM_SLOW_DRIFT_1.5", True, "SLOW_DRIFT", 32.0, 3.0, 26.0, 0.0, 1.5, None),
        ("ANOM_BLACKOUT", True, "BLACKOUT", 18.0, 4.0, 11.0, 0.0, 0.0, None),
        ("ANOM_JAM_NOISE", True, "JAM_NOISE", 18.0, 4.0, 11.0, 0.0, 0.0, None),
    ]

    print(f"Running Validation Pass 2 ({len(specs)} scenarios x {len(seeds)} seeds = {len(specs) * len(seeds)} episodes)...")
    rows: list[dict] = []
    for name, exp, mode, dur, evt, rec, mag, drift, blur_w in specs:
        for seed in seeds:
            r = run_episode(name, exp, map_engine, mode, dur, evt, rec, seed, 0.2, mag, drift, blur_w)
            rows.append(r)
        sub = [x for x in rows if x["scenario"] == name]
        alarm_n = sum(1 for x in sub if x["episode_detected"])
        dets = [x["detect_latency_s"] for x in sub if x["detect_latency_s"] is not None]
        recs = [x["recover_latency_s"] for x in sub if x["recover_latency_s"] is not None]
        det_str = f"{np.mean(dets):.2f}s" if dets else "-"
        rec_str = f"{np.mean(recs):.2f}s" if recs else "-"
        print(f"  {name:<24} [{sub[0]['class']:<7}] alarms={alarm_n}/{len(sub)}  det={det_str:<7} rec={rec_str:<7}")

    # Episode-level confusion matrix
    ep_tp = sum(1 for r in rows if r["class"] == "ANOMALY" and r["episode_detected"])
    ep_fn = sum(1 for r in rows if r["class"] == "ANOMALY" and not r["episode_detected"])
    ep_fp = sum(1 for r in rows if r["class"] == "BENIGN" and r["episode_detected"])
    ep_tn = sum(1 for r in rows if r["class"] == "BENIGN" and not r["episode_detected"])

    ep_prec = ep_tp / max(1, ep_tp + ep_fp)
    ep_rec = ep_tp / max(1, ep_tp + ep_fn)
    ep_f1 = 2 * ep_prec * ep_rec / max(1e-9, ep_prec + ep_rec)

    # Frame-level confusion matrix
    f_tp = sum(r["tp_frames"] for r in rows)
    f_fp = sum(r["fp_frames"] for r in rows)
    f_tn = sum(r["tn_frames"] for r in rows)
    f_fn = sum(r["fn_frames"] for r in rows)
    f_prec = f_tp / max(1, f_tp + f_fp)
    f_rec = f_tp / max(1, f_tp + f_fn)
    f_f1 = 2 * f_prec * f_rec / max(1e-9, f_prec + f_rec)

    benign_hours = sum(r["duration_s"] for r in rows if r["class"] == "BENIGN") / 3600.0
    benign_false_alarms = sum(r["alarm_episodes"] for r in rows if r["class"] == "BENIGN")
    fa_per_hour = benign_false_alarms / max(1e-9, benign_hours)

    summary = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "map_name": map_engine.meta.get("name", "offline_map"),
        "seeds": list(seeds),
        "benign_exposure_s": round(benign_hours * 3600.0, 1),
        "benign_false_alarm_episodes": benign_false_alarms,
        "false_alarms_per_operating_hour": round(fa_per_hour, 2),
        "episode_metrics": {
            "TP": ep_tp, "FP": ep_fp, "TN": ep_tn, "FN": ep_fn,
            "precision": round(ep_prec, 4),
            "recall": round(ep_rec, 4),
            "f1": round(ep_f1, 4),
        },
        "frame_metrics": {
            "TP": f_tp, "FP": f_fp, "TN": f_tn, "FN": f_fn,
            "precision": round(f_prec, 4),
            "recall": round(f_rec, 4),
            "f1": round(f_f1, 4),
        },
        "episodes": rows,
    }

    eval_dir = ROOT / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "reliability_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with (eval_dir / "reliability_scenarios.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    save_reliability_chart(summary["episode_metrics"], rows, eval_dir / "reliability_matrix.png")

    print("\n=== Episode-Level Summary ===")
    print(f"  TP={ep_tp} FP={ep_fp} TN={ep_tn} FN={ep_fn} | P={ep_prec:.3f} R={ep_rec:.3f} F1={ep_f1:.3f}")
    print(f"=== Frame-Level Summary ===")
    print(f"  TP={f_tp} FP={f_fp} TN={f_tn} FN={f_fn} | P={f_prec:.3f} R={f_rec:.3f} F1={f_f1:.3f}")
    print(f"=== Benign Exposure ===")
    print(f"  {benign_false_alarms} false-alarm episodes in {benign_hours*3600:.0f}s ({fa_per_hour:.1f} FA/hr)")


if __name__ == "__main__":
    main()
