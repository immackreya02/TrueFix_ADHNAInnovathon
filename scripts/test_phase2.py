"""Phase 2 Verification: VisualMatcher (ORB & SIFT) + OpticalFlow fallback over Virudhunagar."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.map_engine import MapEngine
from core.optical_flow import OpticalFlowTracker
from core.visual_matcher import VisualMatcher
from sources.sim_flight import SimulatedFlightSource


def run_matcher_trial(algo: str, map_engine: MapEngine, steps: int = 80, save_proof: bool = False) -> None:
    sim = SimulatedFlightSource(map_engine, enable_perturbations=True, seed=2026)
    matcher = VisualMatcher(map_engine, algorithm=algo)
    flow = OpticalFlowTracker(map_engine.meters_per_px)

    # Seed initial prior near start (like takeoff GPS before any attack)
    prior_x, prior_y = sim.x_m, sim.y_m
    errors_m: list[float] = []
    inliers_list: list[int] = []
    latencies_ms: list[float] = []
    ok_count = 0
    flow_fallback_ok = 0
    saved_preview = False

    # Inject a deliberate 12-frame heavy blur burst around step 45..56 to test fallback
    for i in range(steps):
        blur_burst = 45 <= i <= 56
        cam = sim.step(dt_s=0.1, force_blur=blur_burst)
        flow_est = flow.update(cam.frame_bgr, heading_deg=cam.heading_deg)

        # Propagate visual prior purely from flow delta (never reading true_x_m!)
        if flow_est.ok:
            prior_x += flow_est.dx_m
            prior_y += flow_est.dy_m

        render = save_proof and (not saved_preview) and i == 24
        fix = matcher.localize(
            cam.frame_bgr,
            prior_x_m=prior_x,
            prior_y_m=prior_y,
            enforce_jump_gate=True,
            render_preview=render,
        )
        latencies_ms.append(fix.latency_ms)

        if fix.ok:
            ok_count += 1
            err = math.hypot(fix.x_m - cam.true_x_m, fix.y_m - cam.true_y_m)
            errors_m.append(err)
            inliers_list.append(fix.inliers)
            # Update prior blindly with visual estimate
            prior_x, prior_y = fix.x_m, fix.y_m
            if render and fix._vis_preview is not None:
                out_dir = ROOT / "eval" / "tmp"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / "phase2_match_proof.png"
                cv2.imwrite(str(out_path), fix._vis_preview)
                saved_preview = True
                print(f"  Saved visual proof: {out_path}")
        elif blur_burst and flow_est.ok:
            flow_fallback_ok += 1

    normal_steps = steps - 12
    print(f"\n=== [{algo.upper()}] Phase 2 Trial ({steps} frames incl. 12-frame blur burst) ===")
    print(f"  Map locks:          {ok_count}/{steps} ({ok_count / max(1, normal_steps) * 100:.1f}% of sharp frames)")
    print(f"  Flow fallback OK:   {flow_fallback_ok}/12 blur frames")
    if errors_m:
        print(f"  Mean error:         {np.mean(errors_m):.2f} m")
        print(f"  Median error:       {np.median(errors_m):.2f} m")
        print(f"  Max error:          {np.max(errors_m):.2f} m")
        print(f"  Avg inliers:        {np.mean(inliers_list):.1f}")
    print(f"  Avg latency:        {np.mean(latencies_ms):.1f} ms ({1000.0 / max(1e-3, np.mean(latencies_ms)):.1f} FPS)")


def check_flow_direction(map_engine: MapEngine) -> None:
    """Verify optical flow sign & scale against ground-truth displacement over sharp frames."""
    sim = SimulatedFlightSource(map_engine, enable_perturbations=False, seed=42)
    flow = OpticalFlowTracker(map_engine.meters_per_px)
    prev = sim.step(dt_s=0.1)
    flow.update(prev.frame_bgr, prev.heading_deg)

    errs = []
    for _ in range(20):
        cur = sim.step(dt_s=0.1)
        est = flow.update(cur.frame_bgr, cur.heading_deg)
        gt_dx = cur.true_x_m - prev.true_x_m
        gt_dy = cur.true_y_m - prev.true_y_m
        if est.ok:
            errs.append(math.hypot(est.dx_m - gt_dx, est.dy_m - gt_dy))
        prev = cur
    print(f"\n=== Optical Flow Direction Check ===")
    print(f"  Tracked frames:     {len(errs)}/20")
    print(f"  Mean step error:    {np.mean(errs):.2f} m/step (GT ~1.8 m/step)")


def main() -> None:
    map_engine = MapEngine(ROOT / "assets" / "map.png", ROOT / "assets" / "map_meta.json")
    check_flow_direction(map_engine)
    run_matcher_trial("orb", map_engine, steps=80, save_proof=True)
    run_matcher_trial("sift", map_engine, steps=80, save_proof=False)
    print("\nPHASE 2 CHECK COMPLETE")


if __name__ == "__main__":
    main()
