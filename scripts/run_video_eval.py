"""Reusable CLI runner for evaluating TrueFix on recorded nadir drone video files.

Wraps sources/video_source.py without modifying the live interactive simulator.
Requires a matching offline satellite mosaic (--map + --meta) covering the
recorded flight area and a coarse initial prior (--start-lat, --start-lon).

Example:
    python scripts/run_video_eval.py ^
        --video path/to/nadir_flight.mp4 ^
        --map assets/map.png ^
        --meta assets/map_meta.json ^
        --start-lat 9.585855 --start-lon 77.957611 ^
        --algo orb --max-frames 200 --out eval/tmp/video_eval.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.ekf import LinearKalmanFilter2D
from core.map_engine import MapEngine
from core.optical_flow import OpticalFlowTracker
from core.visual_matcher import VisualMatcher
from sources.video_source import VideoFileSource


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TrueFix visual tracking on a recorded nadir video.")
    parser.add_argument("--video", required=True, help="Path to local MP4/AVI nadir drone video.")
    parser.add_argument("--map", default=str(ROOT / "assets" / "map.png"))
    parser.add_argument("--meta", default=str(ROOT / "assets" / "map_meta.json"))
    parser.add_argument("--start-lat", type=float, required=True, help="Coarse initial latitude prior.")
    parser.add_argument("--start-lon", type=float, required=True, help="Coarse initial longitude prior.")
    parser.add_argument("--heading-deg", type=float, default=0.0, help="Initial/nominal camera heading (deg).")
    parser.add_argument("--algo", choices=["orb", "sift"], default="orb")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--out", default=str(ROOT / "eval" / "tmp" / "video_eval.csv"))
    args = parser.parse_args()

    map_engine = MapEngine(args.map, args.meta)
    src = VideoFileSource(args.video, width=args.width, height=args.height)
    matcher = VisualMatcher(map_engine, algorithm=args.algo)
    flow = OpticalFlowTracker(map_engine.meters_per_px)

    start_x, start_y = map_engine.latlon_to_meters(args.start_lat, args.start_lon)
    kf = LinearKalmanFilter2D(start_x, start_y)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dt_s = 1.0 / max(1.0, src.fps)

    locks = 0
    flow_ok_count = 0
    heading = args.heading_deg
    rows = []

    try:
        for idx in range(args.max_frames):
            ok, frame, ts = src.read()
            if not ok or frame is None:
                break

            kf.predict(dt_s)
            fl = flow.update(frame, heading_deg=heading)
            if fl.ok:
                flow_ok_count += 1
                kf.update_flow(fl.dx_m, fl.dy_m, dt_s, confidence=fl.confidence)

            px, py = kf.position
            fix = matcher.localize(frame, prior_x_m=px, prior_y_m=py, enforce_jump_gate=True)
            if fix.ok:
                locks += 1
                kf.update_visual(fix.x_m, fix.y_m, confidence=fix.confidence)
                if fix.heading_deg is not None:
                    heading = fix.heading_deg

            ex, ey = kf.position
            lat, lon = map_engine.meters_to_latlon(ex, ey)
            rows.append(
                {
                    "frame": idx + 1,
                    "timestamp_s": round(ts, 3),
                    "visual_ok": fix.ok,
                    "reason": fix.reason,
                    "inliers": fix.inliers,
                    "lock_quality_q": round(fix.confidence, 3),
                    "flow_ok": fl.ok,
                    "flow_points": fl.tracked_points,
                    "est_lat": round(lat, 7),
                    "est_lon": round(lon, 7),
                    "pos_std_m": round(kf.pos_std_m, 2),
                    "latency_ms": round(fix.latency_ms, 1),
                }
            )
    finally:
        src.release()

    if rows:
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    total = len(rows)
    print(f"Processed {total} frames ({args.algo.upper()}) from {args.video}")
    print(f"  Visual map locks: {locks}/{total} ({locks / max(1, total) * 100:.1f}%)")
    print(f"  Optical flow OK:  {flow_ok_count}/{total}")
    print(f"  Saved CSV log:    {out_path}")


if __name__ == "__main__":
    main()
