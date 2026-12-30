# TrueFix

Offline GNSS anomaly detection and visual-inertial navigation fallback for UAVs.

TrueFix sits between a drone's downward camera, its incoming GPS stream, and a MAVLink-compatible UDP link. It matches live ground frames against locally cached satellite imagery, tracks frame-to-frame motion with optical flow when visual locks drop, and compares reported GPS coordinates against the independent visual-inertial position estimate.

Built as a solo software prototype for **ADHNA Innovathon 2026** (Defence Technology / Drone Technology). Runs locally on CPU with zero cloud APIs, external CDNs, or internet access required at runtime.

![TrueFix benchmark summary](eval/benchmark_charts.png)

## How it works

1. **Local map engine (`core/map_engine.py`)** — Loads a calibrated offline satellite mosaic (`assets/map.png`, `assets/map_meta.json`), handles local metric / pixel / WGS84 conversions, and serves bounded ROI crops.
2. **Visual terrain matching (`core/visual_matcher.py`)** — Applies CLAHE normalization, extracts `ORB` (default) or `SIFT` features, runs Lowe's ratio test and RANSAC homography, and rejects bad geometry or implausible jumps.
3. **Optical flow fallback (`core/optical_flow.py`)** — Runs pyramidal Lucas-Kanade tracking frame-to-frame to maintain motion updates when blur or low-texture terrain degrades map locking.
4. **Independent linear 2D Kalman filter (`core/ekf.py`)** — Tracks `[x, y, vx, vy]` strictly from visual and flow updates (never poisoned by incoming GPS). Class name `NavigationEKF` is preserved for compatibility alongside `LinearKalmanFilter2D`.
5. **Blind anomaly detector (`core/spoof_detector.py`)** — Evaluates Mahalanobis innovation residuals with hysteresis (`NORMAL` -> `SUSPECT` -> `GPS_COMPROMISED`). Emits `null` residuals during signal loss (no synthetic sentinel values) and tags high visual covariance as `VISUAL_DEGRADED` instead of blaming GNSS. High residuals indicate statistical *conflict* (`GNSS_ANOMALY_CONFIRMED`), not cryptographic proof of malicious spoofing.
6. **Pre-flight terrain readiness (`core/terrain_risk.py`)** — Scores `64x64 px` cells using full-map ORB density, raw Laplacian texture variance, and neighbor distinctiveness with absolute minimum floors so blank maps remain classified as `BLIND_SPOT`. Automatically invalidates cached results via `map_sha256` when `assets/map.png` changes.
7. **Telemetry & incident export (`core/mavlink_bridge.py`, `server/engine.py`)** — Sends `HEARTBEAT`, `GLOBAL_POSITION_INT`, and `STATUSTEXT` packets via `pymavlink` UDP, and captures a SHA-256 signed JSON incident bundle on entry into `GPS_COMPROMISED`.
8. **Ground Control Station (`server/`, `web/`)** — FastAPI + WebSocket backend serving an offline single-page HTML5 Canvas interface with guided `DEMO` mode and a collapsible `HOW IT WORKS` flow panel.

## Quick start

```powershell
git clone https://github.com/<YOUR_USERNAME>/truefix.git
cd truefix
pip install -r requirements.txt
python run.py
```

Open `http://127.0.0.1:8000`. All map imagery, scripts, and styles are served locally.

### Swapping the offline map

`assets/map.png` and `assets/map_meta.json` ship pre-cached for Virudhunagar (`9.585855, 77.957611`). To switch areas:

```powershell
python scripts/build_map.py --lat <LAT> --lon <LON> --zoom 17 --cols 7 --rows 5 --name "Sector Name"
python core/terrain_risk.py
python eval/run_benchmarks.py --algo orb
```

Pass `--synthetic` to `build_map.py` to generate a procedural map without network access.

## Interactive dashboard controls

- **DEMO / HOW IT WORKS** — Optional 6-step backend-driven walkthrough and collapsible pipeline diagram.
- **Click map** — Fly the simulated UAV to a new waypoint.
- **Drag red GPS marker** — Pull simulated GPS off the aircraft to inject a custom offset (dragging back within 4 m clears it).
- **WASD / Arrow keys** — Manual steering.
- **Mouse wheel / drag** — Zoom and pan (`FOLLOW` re-locks onto the drone, `FIT` shows the full mosaic).
- **SIM DISTURBANCE** — `Jump +120m`, `Slow Drift 3.5`, `Blackout`, `Jam Noise`, and `Clear Attack` (software simulation only, no real RF signals).
- **ORB / SIFT / BLUR** — Switch matcher at runtime or inject heavy blur to observe optical-flow fallback.
- **RISK MAP** — Toggle the pre-flight visual-navigation blind-spot heatmap overlay (`SAFE`, `CAUTION`, `BLIND`).
- **EXPORT JSON** — Appears once an incident occurs to download the SHA-256 signed incident snapshot.
- **MAVLINK / BENCHMARKS tabs** — Inspect live UDP packets and saved benchmark results.

## Evaluation & Validation Summary

All metrics below are **measured locally on simulated camera frames rendered over real Esri satellite mosaics** (not real flown drone video). Exact metric formulas and caveats are documented in [docs/METRICS.md](docs/METRICS.md).

### 1. Baseline Attack Scenarios (`ORB`, Virudhunagar mosaic)

| Scenario | False Alarms | Detect Latency | Recover Latency | EKF RMSE | Match Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `NORMAL_JITTER` | 0.0% | - | - | 0.87 m | 100% |
| `JUMP_120M` | 0.0% | 0.80 s | 3.20 s | 0.76 m | 100% |
| `SLOW_DRIFT_3.5` | 0.0% | 7.40 s | 2.80 s | 0.69 m | 100% |
| `BLACKOUT` | 0.0% | 0.60 s | 2.80 s | 0.76 m | 100% |
| `JAM_NOISE` | 0.0% | 1.80 s | 2.60 s | 0.76 m | 100% |

### 2. Benign Disturbance & Reliability Suite (24 episodes, 2 seeds)

Tested 6 benign scenarios (`NOMINAL`, `MULTIPATH_BURST`, `TRANSIENT_JUMP`, `GRADUAL_WANDER`, `SHORT_DROPOUT`, `BLUR_HEALTHY_GPS`) against 6 anomaly scenarios (`JUMP_120M`, `JUMP_40M`, `SLOW_DRIFT_3.5`, `SLOW_DRIFT_1.5`, `BLACKOUT`, `JAM_NOISE`):

- **Episode-level:** `TP=12, FP=0, TN=12, FN=0` (Precision `1.000`, Recall `1.000`, F1 `1.000`).
- **Frame-level:** `TP=394, FP=0, TN=1628, FN=258` (Precision `1.000`, Recall `0.604`, F1 `0.753` — reflecting the physical buildup time of `1.5 m/s` drift before crossing `5σ`).
- **Observed benign alarms:** `0` across `252 s` simulated benign exposure (finite sample; does not claim zero false alarms over multi-hour real flights).
- Artifacts: `eval/reliability_summary.json`, `eval/reliability_scenarios.csv`, `eval/reliability_matrix.png`.

### 3. 10-Condition Robustness Limits (`<50%` lock rate, ORB vs SIFT)

- **Altitude / scale:** Both drop below 50% at `1.80x` due to the homography area-ratio gate (`[0.35, 2.6]`). `SIFT` held `100%` at `1.50x` vs `ORB` `50%`.
- **Center occlusion:** `ORB` dropped to `0%` at `35%` occlusion; `SIFT` held `100%` at `50%` and `62.5%` at `65%`.
- **Blur:** Both drop below 50% at `13 px` Gaussian blur (`0%` at `17 px`), handing off cleanly to optical flow.
- **12-frame total camera blackout recovery:** Both re-locked in `1 frame` after restoration (`0.31 m` ORB / `0.20 m` SIFT final error).
- Artifacts: `eval/robustness_summary.json`, `eval/robustness_results.csv`, `eval/robustness_charts.png`.

### 4. Unseen Geography Check (Rameswaram Coastal Sector, zero retuning)

- Terrain risk: `SAFE 68.0%`, `CAUTION 22.9%`, `BLIND_SPOT 9.1%`.
- `ORB`: `100%` lock rate, `0.28 m` mean error, `0.0%` FA, `0.8 s` jump detection (`38.8 ms` avg latency).
- `SIFT`: `100%` lock rate, `0.09 m` mean error, `0.0%` FA, `0.8 s` jump detection (`127.4 ms` avg latency).
- Artifact: `eval/geo2_validation_summary.json`.

## Reproduction commands

```powershell
python scripts/test_phase2.py             # ORB, SIFT, and optical flow checks
python scripts/test_phase3.py             # Blind detector + MAVLink UDP loopback
python scripts/test_phase4.py             # REST API, WebSocket, blur fallback, live jump
python scripts/test_validation_pass1.py   # Null residuals, VISUAL_DEGRADED, blank-map floor
python eval/run_benchmarks.py --algo orb  # Baseline scenario report
python eval/run_reliability.py            # Benign vs anomaly confusion matrix
python eval/run_robustness.py             # 10-condition ORB vs SIFT stress sweep
python eval/run_geo_validation.py         # Unseen second geography check
```

For real recorded nadir video instructions, official public UAV dataset sources, and MAVLink/hardware readiness notes, see [docs/VALIDATION_AND_HARDWARE.md](docs/VALIDATION_AND_HARDWARE.md).

## Project layout

```text
truefix/
├── assets/         # Offline satellite mosaic, metadata, and cached terrain risk overlay
├── core/           # map_engine, visual_matcher, optical_flow, ekf, spoof_detector, attack_injector, terrain_risk, mavlink_bridge
├── docs/           # METRICS.md, VALIDATION_AND_HARDWARE.md
├── eval/           # Benchmarks, reliability matrix, robustness suite, unseen geo validation
├── scripts/        # Map builder, video evaluation CLI, and automated tests
├── server/         # FastAPI app and real-time engine thread
├── sources/        # Simulated flight camera and video-file adapter
├── web/            # Offline HTML/CSS/JS Ground Control Station UI
├── config.yaml
├── requirements.txt
└── run.py
```

## Known limitations

- Classical local descriptors assume near-nadir imagery and textured terrain; oblique angles, open water, uniform desert, night flights, and heavy seasonal land-use change degrade matching.
- The detector validates GPS against an initialized visual-inertial state; takeoff still requires a coarse starting prior.
- Real flown UAV video, QGroundControl/SITL live ingestion, and physical companion-board/RF testing have not been executed yet.
