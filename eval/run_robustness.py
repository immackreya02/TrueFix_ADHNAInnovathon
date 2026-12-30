"""Validation Pass 3: 10-condition robustness stress suite (ORB vs SIFT vs Optical Flow).

Systematically measures lock rate, localization error (m), inliers, latency,
and failure thresholds across 10 real-world aerial degradations using fixed
random seeds and identical frames for fair ORB vs SIFT comparison.

Outputs:
  - eval/robustness_summary.json
  - eval/robustness_results.csv
  - eval/robustness_charts.png

Usage:
    python eval/run_robustness.py
"""

from __future__ import annotations

import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.ekf import LinearKalmanFilter2D
from core.map_engine import MapEngine
from core.optical_flow import OpticalFlowTracker
from core.visual_matcher import VisualMatcher


def sample_nadir_frame(
    map_engine: MapEngine,
    x_m: float,
    y_m: float,
    fw: int = 320,
    fh: int = 240,
    angle_deg: float = 0.0,
    scale: float = 1.0,
) -> np.ndarray:
    px_x, px_y = map_engine.meters_to_px(x_m, y_m)
    diag = int(math.ceil(math.hypot(fw, fh) * max(1.25, 1.35 / max(0.4, scale))))
    if diag % 2 == 1:
        diag += 1
    crop = map_engine.crop_roi_px(px_x, px_y, diag, diag)
    lcx = px_x - crop.origin_px[0]
    lcy = px_y - crop.origin_px[1]
    mat = cv2.getRotationMatrix2D((lcx, lcy), angle_deg, scale)
    mat[0, 2] += fw / 2.0 - lcx
    mat[1, 2] += fh / 2.0 - lcy
    return cv2.warpAffine(
        crop.image, mat, (fw, fh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )


def apply_occlusion(frame: np.ndarray, frac: float) -> np.ndarray:
    if frac <= 0:
        return frame
    out = frame.copy()
    h, w = out.shape[:2]
    area_side = math.sqrt(min(0.95, frac))
    bw = int(w * area_side)
    bh = int(h * area_side)
    x0 = (w - bw) // 2
    y0 = (h - bh) // 2
    out[y0:y0 + bh, x0:x0 + bw] = 18
    return out


def apply_low_texture(frame: np.ndarray, blend: float) -> np.ndarray:
    if blend <= 0:
        return frame
    mean_col = np.full_like(frame, np.mean(frame, axis=(0, 1)).astype(np.uint8))
    return cv2.addWeighted(frame, 1.0 - blend, mean_col, blend, 0.0)


def apply_map_mismatch(frame: np.ndarray, severity: str, rng: np.random.Generator) -> np.ndarray:
    out = frame.astype(np.float32)
    if severity == "none":
        return frame
    if severity == "mild":
        # Mild seasonal color shift (green/dry) + gamma
        out[:, :, 1] *= 1.12
        out[:, :, 2] *= 0.90
        out = np.power(np.clip(out / 255.0, 0, 1), 1.15) * 255.0
    elif severity == "moderate":
        # Stronger color cast + localized new construction patch (15% of frame)
        out[:, :, 0] *= 0.80
        out[:, :, 1] *= 1.25
        out[:, :, 2] *= 0.78
        out = np.clip(out, 0, 255).astype(np.uint8)
        out[20:85, 30:130] = np.array([196, 198, 202], dtype=np.uint8)
        return out
    elif severity == "severe":
        # Heavy seasonal shift + gamma + 30% changed roofs + slight blur
        out[:, :, 0] *= 1.25
        out[:, :, 1] *= 0.70
        out[:, :, 2] *= 1.22
        out = np.power(np.clip(out / 255.0, 0, 1), 0.72) * 255.0
        out = np.clip(out, 0, 255).astype(np.uint8)
        out = cv2.GaussianBlur(out, (5, 5), 1.4)
        out[10:115, 10:145] = np.clip(180 + rng.normal(0, 6, (105, 135, 3)), 0, 255).astype(np.uint8)
        return out
    return np.clip(out, 0, 255).astype(np.uint8)


def evaluate_condition(
    map_engine: MapEngine,
    matchers: dict[str, VisualMatcher],
    test_points: list[tuple[float, float]],
    condition: str,
    level_label: str,
    make_frame,
    prior_offset_m: tuple[float, float] = (0.0, 0.0),
) -> list[dict]:
    results = []
    for algo, matcher in matchers.items():
        locks = 0
        errs = []
        inliers_list = []
        lats = []
        for idx, (x_m, y_m) in enumerate(test_points):
            frame = make_frame(idx, x_m, y_m)
            fix = matcher.localize(
                frame,
                prior_x_m=x_m + prior_offset_m[0],
                prior_y_m=y_m + prior_offset_m[1],
                enforce_jump_gate=True,
            )
            lats.append(fix.latency_ms)
            if fix.ok:
                locks += 1
                errs.append(math.hypot(fix.x_m - x_m, fix.y_m - y_m))
                inliers_list.append(fix.inliers)
        lock_pct = (locks / max(1, len(test_points))) * 100.0
        results.append(
            {
                "condition": condition,
                "level": level_label,
                "algorithm": algo,
                "trials": len(test_points),
                "lock_rate_pct": round(lock_pct, 1),
                "mean_err_m": round(float(np.mean(errs)), 2) if errs else None,
                "avg_inliers": round(float(np.mean(inliers_list)), 1) if inliers_list else 0.0,
                "avg_latency_ms": round(float(np.mean(lats)), 1),
            }
        )
    return results


def test_sensor_dropout_recovery(map_engine: MapEngine) -> dict:
    """10 sharp -> 12 total blackout frames -> 12 sharp recovery frames."""
    summary = {}
    for algo in ("orb", "sift"):
        matcher = VisualMatcher(map_engine, algorithm=algo)
        flow = OpticalFlowTracker(map_engine.meters_per_px)
        start_x = map_engine.width_m * 0.35
        start_y = map_engine.height_m * 0.48
        kf = LinearKalmanFilter2D(start_x, start_y)
        vx_mps = 16.0
        dt_s = 0.2
        cur_x, cur_y = start_x, start_y

        relock_frames = None
        max_err_during_drop = 0.0
        drop_flow_ok = 0

        for step in range(34):
            cur_x += vx_mps * dt_s
            frame = sample_nadir_frame(map_engine, cur_x, cur_y, angle_deg=0.0, scale=1.0)
            in_drop = 10 <= step < 22
            if in_drop:
                frame = np.full_like(frame, 12)  # total camera blackout

            kf.predict(dt_s)
            fl = flow.update(frame, heading_deg=0.0)
            if fl.ok:
                kf.update_flow(fl.dx_m, fl.dy_m, dt_s, confidence=fl.confidence)
                if in_drop:
                    drop_flow_ok += 1

            px, py = kf.position
            fix = matcher.localize(frame, prior_x_m=px, prior_y_m=py, enforce_jump_gate=True)
            if fix.ok:
                kf.update_visual(fix.x_m, fix.y_m, confidence=fix.confidence)
                if step >= 22 and relock_frames is None:
                    relock_frames = step - 22 + 1

            ex, ey = kf.position
            err = math.hypot(ex - cur_x, ey - cur_y)
            if in_drop:
                max_err_during_drop = max(max_err_during_drop, err)

        final_err = math.hypot(kf.position[0] - cur_x, kf.position[1] - cur_y)
        summary[algo] = {
            "drop_frames": 12,
            "drop_flow_ok": drop_flow_ok,
            "max_coast_err_m": round(max_err_during_drop, 2),
            "relock_frames_after_restore": relock_frames,
            "final_err_m": round(final_err, 2),
        }
    return summary


def save_robustness_charts(rows: list[dict], out_path: Path) -> None:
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

    plot_conds = [
        ("altitude_scale", "Altitude / Scale"),
        ("illumination", "Illumination Gain"),
        ("rotation_deg", "Rotation (deg)"),
        ("blur_kernel_px", "Blur Kernel (px)"),
        ("occlusion_pct", "Occlusion (%)"),
        ("low_texture_blend", "Low-Texture Blend"),
        ("gaussian_noise_sigma", "Noise Sigma"),
        ("sudden_jump_m", "Prior Offset Jump (m)"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.2), dpi=150)
    for ax, (cond, title) in zip(axes.flat, plot_conds):
        sub = [r for r in rows if r["condition"] == cond]
        levels = []
        for r in sub:
            if r["level"] not in levels:
                levels.append(r["level"])
        orb_y = [next((r["lock_rate_pct"] for r in sub if r["algorithm"] == "orb" and r["level"] == lv), 0) for lv in levels]
        sift_y = [next((r["lock_rate_pct"] for r in sub if r["algorithm"] == "sift" and r["level"] == lv), 0) for lv in levels]

        xs = np.arange(len(levels))
        ax.plot(xs, orb_y, marker="o", linewidth=1.8, markersize=4.5, color="#22c55e", label="ORB")
        ax.plot(xs, sift_y, marker="s", linewidth=1.8, markersize=4.0, color="#38bdf8", label="SIFT")
        ax.set_title(title, fontsize=9.5, pad=6)
        ax.set_xticks(xs)
        ax.set_xticklabels(levels, fontsize=7.5, rotation=20)
        ax.set_ylim(-6, 108)
        ax.grid(True, linestyle="--", linewidth=0.5)
        ax.axhline(50, color="#ef4444", linestyle=":", linewidth=0.8)

    axes[0, 0].set_ylabel("Lock Rate (%)")
    axes[1, 0].set_ylabel("Lock Rate (%)")
    axes[0, 0].legend(fontsize=8, loc="lower left", facecolor="#0f151d", edgecolor="#233040")

    fig.suptitle("TrueFix Robustness Sweep — ORB vs. SIFT Visual Lock Rate (Red line = 50% threshold)", fontsize=11, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94], pad=1.5)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def detect_failure_threshold(rows: list[dict], cond: str, algo: str) -> str:
    sub = [r for r in rows if r["condition"] == cond and r["algorithm"] == algo]
    for r in sub:
        if r["lock_rate_pct"] < 50.0:
            return r["level"]
    return "none_in_range"


def main() -> None:
    map_engine = MapEngine(ROOT / "assets" / "map.png", ROOT / "assets" / "map_meta.json")
    matchers = {
        "orb": VisualMatcher(map_engine, algorithm="orb"),
        "sift": VisualMatcher(map_engine, algorithm="sift"),
    }

    # 8 fixed diverse test points across the town (textured + mixed areas)
    w, h = map_engine.width_m, map_engine.height_m
    test_points = [
        (0.28 * w, 0.34 * h),
        (0.45 * w, 0.30 * h),
        (0.62 * w, 0.38 * h),
        (0.32 * w, 0.54 * h),
        (0.50 * w, 0.52 * h),
        (0.68 * w, 0.56 * h),
        (0.40 * w, 0.68 * h),
        (0.58 * w, 0.70 * h),
    ]
    rng = np.random.default_rng(2026)
    all_rows: list[dict] = []

    print("Running Validation Pass 3 — 10-condition robustness suite (ORB vs SIFT)...")

    # 1. Altitude / Scale
    for sc in (0.65, 0.80, 1.00, 1.25, 1.50, 1.80):
        all_rows += evaluate_condition(
            map_engine, matchers, test_points, "altitude_scale", f"{sc:.2f}x",
            lambda _i, x, y, s=sc: sample_nadir_frame(map_engine, x, y, scale=s),
        )
    print("  [1/10] altitude_scale done")

    # 2. Illumination
    for gain in (0.25, 0.45, 0.70, 1.00, 1.40, 1.85):
        all_rows += evaluate_condition(
            map_engine, matchers, test_points, "illumination", f"{gain:.2f}x",
            lambda _i, x, y, g=gain: np.clip(sample_nadir_frame(map_engine, x, y).astype(np.float32) * g, 0, 255).astype(np.uint8),
        )
    print("  [2/10] illumination done")

    # 3. Rotation
    for ang in (0, 45, 90, 135, 180, 270):
        all_rows += evaluate_condition(
            map_engine, matchers, test_points, "rotation_deg", f"{ang}",
            lambda _i, x, y, a=ang: sample_nadir_frame(map_engine, x, y, angle_deg=float(a)),
        )
    print("  [3/10] rotation_deg done")

    # 4. Blur
    for k in (0, 5, 9, 13, 17, 23):
        all_rows += evaluate_condition(
            map_engine, matchers, test_points, "blur_kernel_px", f"{k}",
            lambda _i, x, y, ks=k: (
                sample_nadir_frame(map_engine, x, y) if ks == 0
                else cv2.GaussianBlur(sample_nadir_frame(map_engine, x, y), (ks, ks), ks / 3.0)
            ),
        )
    print("  [4/10] blur_kernel_px done")

    # 5. Occlusion
    for occ in (0.0, 0.20, 0.35, 0.50, 0.65):
        all_rows += evaluate_condition(
            map_engine, matchers, test_points, "occlusion_pct", f"{int(occ*100)}%",
            lambda _i, x, y, f=occ: apply_occlusion(sample_nadir_frame(map_engine, x, y), f),
        )
    print("  [5/10] occlusion_pct done")

    # 6. Low texture
    for bl in (0.0, 0.40, 0.65, 0.82, 0.92):
        all_rows += evaluate_condition(
            map_engine, matchers, test_points, "low_texture_blend", f"{bl:.2f}",
            lambda _i, x, y, b=bl: apply_low_texture(sample_nadir_frame(map_engine, x, y), b),
        )
    print("  [6/10] low_texture_blend done")

    # 7. Satellite map mismatch
    for sev in ("none", "mild", "moderate", "severe"):
        local_rng = np.random.default_rng(77)
        all_rows += evaluate_condition(
            map_engine, matchers, test_points, "map_mismatch", sev,
            lambda _i, x, y, s=sev, r=local_rng: apply_map_mismatch(sample_nadir_frame(map_engine, x, y), s, r),
        )
    print("  [7/10] map_mismatch done")

    # 8. Camera Gaussian noise
    for nsig in (0, 8, 16, 28, 42, 60):
        all_rows += evaluate_condition(
            map_engine, matchers, test_points, "gaussian_noise_sigma", f"{nsig}",
            lambda idx, x, y, ns=nsig: (
                sample_nadir_frame(map_engine, x, y) if ns == 0
                else np.clip(
                    sample_nadir_frame(map_engine, x, y).astype(np.float32)
                    + np.random.default_rng(1000 + idx).normal(0, ns, (240, 320, 3)),
                    0, 255
                ).astype(np.uint8)
            ),
        )
    print("  [8/10] gaussian_noise_sigma done")

    # 9. Sudden motion jump vs EKF prior
    for jm in (10, 30, 60, 85, 110, 140):
        all_rows += evaluate_condition(
            map_engine, matchers, test_points, "sudden_jump_m", f"{jm}m",
            lambda _i, x, y: sample_nadir_frame(map_engine, x, y),
            prior_offset_m=(float(jm), 0.0),
        )
    print("  [9/10] sudden_jump_m done")

    # 10. Temporary sensor dropout & recovery sequence
    dropout_recovery = test_sensor_dropout_recovery(map_engine)
    print("  [10/10] sensor_dropout_recovery done")

    # Summarize failure thresholds (< 50% lock rate)
    conditions = sorted(set(r["condition"] for r in all_rows))
    thresholds = {
        c: {
            "orb_fail_below_50pct_at": detect_failure_threshold(all_rows, c, "orb"),
            "sift_fail_below_50pct_at": detect_failure_threshold(all_rows, c, "sift"),
        }
        for c in conditions
    }

    eval_dir = ROOT / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "map_name": map_engine.meta.get("name", "offline_map"),
        "test_points": len(test_points),
        "failure_thresholds": thresholds,
        "sensor_dropout_recovery": dropout_recovery,
        "results": all_rows,
    }
    (eval_dir / "robustness_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with (eval_dir / "robustness_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    save_robustness_charts(all_rows, eval_dir / "robustness_charts.png")

    print("\n=== Failure Thresholds (<50% Lock Rate) ===")
    for c, th in thresholds.items():
        print(f"  {c:<22} ORB: {th['orb_fail_below_50pct_at']:<15} SIFT: {th['sift_fail_below_50pct_at']}")
    print("\n=== Sensor Dropout & Recovery (12-frame total blackout) ===")
    for algo, d in dropout_recovery.items():
        print(f"  {algo.upper():<5} max_coast_err={d['max_coast_err_m']}m | relock_frames={d['relock_frames_after_restore']} | final_err={d['final_err_m']}m")


if __name__ == "__main__":
    main()
