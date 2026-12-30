# TrueFix

Offline GPS-spoof detection and visual navigation fallback for UAVs.

TrueFix sits between a drone's downward camera, its incoming GPS stream, and a MAVLink-compatible ground link. It matches live ground frames against locally cached satellite imagery, tracks displacement with optical flow when visual matches drop, and cross-checks reported GPS coordinates against the visual-inertial state using an innovation residual test.

Built as a solo software prototype for **ADHNA Innovathon 2026** (Defence Technology / Drone Technology). Runs locally on CPU with no cloud APIs, external CDNs, or internet connection required at runtime.

![TrueFix benchmark summary](eval/benchmark_charts.png)

## How it works

1. **Local map cropping (`core/map_engine.py`)** — Loads a pre-cached Esri satellite mosaic of Virudhunagar (`1792x1280 px`, `1.18 m/px`) and handles metric/pixel/WGS84 conversions plus bounded ROI cropping.
2. **Visual terrain matching (`core/visual_matcher.py`)** — Applies CLAHE normalization, extracts `ORB` (default) or `SIFT` keypoints, runs Lowe's ratio test and RANSAC homography, and rejects bad warps or impossible jumps before returning a position fix.
3. **Optical flow fallback (`core/optical_flow.py`)** — Runs pyramidal Lucas-Kanade tracking frame-to-frame so position estimation holds when imagery blurs or loses texture.
4. **State estimation & spoof gating (`core/ekf.py`, `core/spoof_detector.py`)** — Maintains a 2D constant-velocity Kalman filter driven strictly by visual and flow updates (never poisoned by spoofed GPS). Incoming GPS is checked with a sliding-window Mahalanobis residual and hysteresis (`NORMAL` -> `SUSPECT` -> `GPS_COMPROMISED`).
5. **Telemetry output (`core/mavlink_bridge.py`)** — Sends `HEARTBEAT`, `GLOBAL_POSITION_INT`, and `STATUSTEXT` alerts over localhost UDP via `pymavlink`.
6. **Pre-flight terrain readiness (`core/terrain_risk.py`)** — Scores the offline map across `64x64 px` cells using full-map ORB keypoint density, Laplacian texture energy, and neighborhood descriptor distinctiveness to flag low-texture blind spots (`SAFE`, `CAUTION`, `BLIND_SPOT`).
7. **Ground Control Station (`server/`, `web/`)** — FastAPI + WebSocket backend serving an offline single-page HTML5 Canvas dashboard for interactive testing.

## Quick start

```powershell
git clone https://github.com/<YOUR_USERNAME>/truefix.git
cd truefix
pip install -r requirements.txt
python run.py
```

Open `http://127.0.0.1:8000`. All map imagery, scripts, and styles are served locally.

### Swapping the offline map

`assets/map.png` and `assets/map_meta.json` are already included for Virudhunagar (`9.585855, 77.957611`). To rebuild for another area:

```powershell
python scripts/build_map.py --lat <LAT> --lon <LON> --zoom 17 --cols 7 --rows 5
```

Pass `--synthetic` to generate a procedural test map without network access.

## Interactive dashboard controls

- **Click map** — Fly the simulated UAV to a new waypoint.
- **WASD / Arrow keys** — Manual steering.
- **Mouse wheel / drag** — Zoom and pan (`FOLLOW` re-locks onto the drone).
- **Attack injector** — `Jump +120m`, `Slow Drift 3.5`, `Blackout`, `Jam Noise`, and `Clear Attack`.
- **ORB / SIFT** — Switch feature matcher at runtime.
- **BLUR** — Inject camera blur to observe automatic handoff to optical flow.
- **Drag red GPS marker** — Pull reported GPS directly off the aircraft to inject a custom spoof offset.
- **EXPORT JSON** — Appears after an incident is detected to download a SHA-256 signed forensic bundle (positions, residual trace, camera keyframe).
- **RISK MAP** — Toggle the pre-flight visual-navigation blind-spot heatmap overlay (`SAFE`, `CAUTION`, `BLIND`).
- **MAVLINK / BENCHMARKS tabs** — Inspect live UDP packets and saved benchmark results.

## Benchmarks

Generated via `python eval/run_benchmarks.py --algo orb` on CPU using the Virudhunagar mosaic with synthetic rotation, scale drift, brightness variation, blur, and sensor noise enabled.

| Scenario | False Alarms | Detect Latency | Recover Latency | EKF RMSE | Match Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `NORMAL_JITTER` | 0.0% | - | - | 0.87 m | 100% |
| `JUMP_120M` | 0.0% | 0.80 s | 3.20 s | 0.76 m | 100% |
| `SLOW_DRIFT_3.5` | 0.0% | 7.40 s | 2.80 s | 0.69 m | 100% |
| `BLACKOUT` | 0.0% | 0.60 s | 2.80 s | 0.76 m | 100% |
| `JAM_NOISE` | 0.0% | 1.80 s | 2.60 s | 0.76 m | 100% |

Raw output is stored in `eval/benchmark_summary.json` and `eval/benchmark_results.csv`.

## Verification scripts

```powershell
python scripts/test_phase2.py   # ORB, SIFT, and optical flow checks
python scripts/test_phase3.py   # Blind EKF/spoof detector + MAVLink UDP loopback
python scripts/test_phase4.py   # REST API, WebSocket stream, blur fallback, live spoof
python eval/run_benchmarks.py   # Regenerate benchmark JSON, CSV, and chart
```

## Project layout

```text
truefix/
├── assets/         # Offline satellite mosaic and calibration metadata
├── core/           # map_engine, visual_matcher, optical_flow, ekf, spoof_detector, attack_injector, terrain_risk, mavlink_bridge
├── eval/           # Headless benchmark runner, summary JSON, CSV, and plots
├── scripts/        # Map builder and phase verification scripts
├── server/         # FastAPI app and real-time engine thread
├── sources/        # Simulated flight camera and video-file adapter
├── web/            # Offline HTML/CSS/JS Ground Control Station UI
├── config.yaml
├── requirements.txt
└── run.py
```

## Known limitations

- Classical local descriptors (`ORB` / `SIFT`) assume near-nadir imagery and textured terrain; severe perspective tilt, night flights, water bodies, or major seasonal land-use changes reduce match lock rate.
- The detector validates GPS against an initialized visual-inertial state; initial takeoff lock still requires a coarse prior or starting waypoint.
- The live interactive rig uses simulated flight perturbations over real satellite tiles rather than real flight hardware. `sources/video_source.py` is included for replaying recorded nadir video.
