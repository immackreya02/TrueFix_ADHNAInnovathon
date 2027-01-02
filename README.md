# TrueFix

Offline visual navigation estimation and GPS anomaly monitoring for UAVs.

TrueFix matches downward camera frames against locally cached satellite imagery, tracks short-term motion with optical flow when visual locks drop, and compares incoming GPS coordinates against that independent estimate to catch persistent discrepancies and outages.

Built as a solo software prototype for **ADHNA Innovathon 2026** (Defence Technology / Drone Technology). Runs locally on CPU with zero paid APIs, external CDNs, or internet access required at runtime.

Live demo: https://truefix.onrender.com/

![TrueFix benchmark summary](eval/benchmark_charts.png)

## How it works

1. **Local map engine (`core/map_engine.py`)** — Loads a calibrated offline satellite mosaic (`assets/map.png`, `assets/map_meta.json`), handles pixel / local metric / WGS84 conversions, and serves bounded ROI crops.
2. **Visual terrain matching (`core/visual_matcher.py`)** — Applies CLAHE normalization, extracts `ORB` (default) or `SIFT` keypoints, runs Lowe's ratio test and RANSAC homography, and rejects bad warps or impossible jumps.
3. **Optical flow fallback (`core/optical_flow.py`)** — Runs pyramidal Lucas-Kanade tracking frame-to-frame so motion tracking holds during blur or low-texture frames.
4. **Independent position filter (`core/ekf.py`)** — Linear 2D constant-velocity Kalman filter (`NavigationEKF`, alias `LinearKalmanFilter2D`) updated strictly by visual and flow measurements. No IMU or GPS data is fused into this state.
5. **Blind anomaly detector (`core/spoof_detector.py`)** — Evaluates Mahalanobis innovation residuals with hysteresis (`NORMAL` -> `SUSPECT` -> `GPS_COMPROMISED` -> `RECOVERY` -> `NORMAL`). Emits `null` residuals during outages, flags high visual covariance as `VISUAL_DEGRADED` instead of blaming GPS, and reports statistical conflict (`GNSS_ANOMALY_CONFIRMED`) rather than claiming cryptographic proof of spoofing.
6. **Visual observability map (`core/terrain_risk.py`)** — Scores `64x64 px` cells using full-map ORB density, raw Laplacian variance, and neighbor distinctiveness with absolute floors and `map_sha256` cache validation. Measures visual localization suitability, not physical flight safety.
7. **Telemetry & incident export (`core/mavlink_bridge.py`, `server/engine.py`)** — Sends `HEARTBEAT`, `GLOBAL_POSITION_INT`, and `STATUSTEXT` packets via `pymavlink` over localhost UDP, and saves an incident JSON with a SHA-256 integrity digest (not a digital signature) on entry into `GPS_COMPROMISED`.
8. **Ground Control Station (`server/`, `web/`)** — FastAPI + WebSocket backend serving an offline single-page HTML5 Canvas dashboard with finite-input validation, guided `DEMO` mode, and a collapsible `HOW IT WORKS` panel.

## Quick start

```powershell
git clone https://github.com/immackreya02/TrueFix_ADHNAInnovathon.git
cd truefix
pip install -r requirements.txt
python run.py
```

Open `http://127.0.0.1:8000`. All map imagery, scripts, and styles are served locally.

### Swapping the offline map

`assets/map.png` and `assets/map_meta.json` ship pre-cached for Virudhunagar (`9.585855, 77.957611`). To switch locations:

```powershell
python scripts/build_map.py --lat <LAT> --lon <LON> --zoom 17 --cols 7 --rows 5 --name "Sector Name"
python core/terrain_risk.py
python eval/run_benchmarks.py --algo orb
```

Pass `--synthetic` to `build_map.py` to generate a procedural test map without network access.

## Interactive dashboard controls

- **DEMO / HOW IT WORKS** — Optional 7-step walkthrough driven by live backend state (`PREV`, `PAUSE`, `RESTART`, `NEXT`, `EXIT`) and a collapsible pipeline view.
- **Click map** — Fly the simulated UAV to a new waypoint.
- **Drag red GPS marker** — Pull simulated GPS off the aircraft to inject a custom offset (dragging back within `4 m` clears it).
- **WASD / Arrow keys** — Manual steering.
- **Mouse wheel / drag** — Zoom and pan (`FOLLOW` re-locks onto the drone, `FIT` shows the full mosaic).
- **SIM DISTURBANCE** — `Jump +120m`, `Slow Drift 3.5`, `Blackout`, `Jam Noise`, and `Clear Attack` (software simulation only, no RF signals transmitted).
- **ORB / SIFT / BLUR** — Switch feature matcher at runtime or inject heavy blur to observe optical-flow fallback.
- **RISK MAP** — Toggle the visual observability overlay (`HIGH OBS.`, `MOD.`, `LOW OBS.`).
- **EXPORT JSON** — Download the incident JSON with its SHA-256 integrity digest after an anomaly occurs.
- **MAVLINK / BENCHMARKS tabs** — Inspect live UDP packets and saved benchmark results.

## Benchmarks & validation

All numbers below are measured locally on simulated downward frames rendered over real Esri satellite mosaics (not real flown drone video). Exact metric formulas and caveats are in [docs/METRICS.md](docs/METRICS.md).

| Scenario (`ORB`, Virudhunagar) | False Alarms | Detect Latency | Recover Latency | Filter RMSE | Match Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `NORMAL_JITTER` | 0.0% | - | - | 0.87 m | 100% |
| `JUMP_120M` | 0.0% | 0.80 s | 3.20 s | 0.76 m | 100% |
| `SLOW_DRIFT_3.5` | 0.0% | 7.40 s | 2.80 s | 0.69 m | 100% |
| `BLACKOUT` | 0.0% | 0.60 s | 2.80 s | 0.76 m | 100% |
| `JAM_NOISE` | 0.0% | 1.80 s | 2.60 s | 0.76 m | 100% |

- **Benign disturbances & reliability (`eval/run_reliability.py`, 24 episodes):** `TP=12, FP=0, TN=12, FN=0` at episode level (`F1 1.000`); frame-level `P=1.000, R=0.604, F1=0.753` (reflecting buildup time of `1.5 m/s` drift). Zero false-alarm episodes across `252 s` simulated benign exposure.
- **Robustness sweep (`eval/run_robustness.py`, 10 conditions):** Both `ORB` and `SIFT` drop below 50% lock at `1.80x` scale and `13 px` blur; under center occlusion, `ORB` drops to `0%` at `35%` while `SIFT` holds `62.5%` at `65%`. Both re-lock in `1 frame` after a 12-frame camera blackout.
- **Unseen geography (`eval/run_geo_validation.py`, Rameswaram, zero retuning):** `ORB` `100%` lock (`0.28 m` mean error, `38.8 ms`), `SIFT` `100%` lock (`0.09 m` mean error, `127.4 ms`), `0.0%` false alarms, `0.8 s` jump detect.

## Verification scripts

```powershell
python scripts/test_all.py                # 12-area automated test suite
python scripts/test_phase2.py             # ORB, SIFT, and optical flow checks
python scripts/test_phase3.py             # Blind detector + MAVLink UDP loopback
python scripts/test_phase4.py             # REST API, WebSocket, blur fallback, live jump
python eval/run_benchmarks.py --algo orb  # Baseline scenario report
python eval/run_reliability.py            # Benign vs anomaly confusion matrix
python eval/run_robustness.py             # 10-condition ORB vs SIFT stress sweep
python eval/run_geo_validation.py         # Unseen second geography check
```

## Project layout

```text
truefix/
├── assets/         # Offline satellite mosaic, metadata, cached visual observability overlay
├── core/           # map_engine, visual_matcher, optical_flow, ekf, spoof_detector, attack_injector, terrain_risk, mavlink_bridge
├── docs/           # METRICS.md, VALIDATION_AND_HARDWARE.md
├── eval/           # Benchmarks, reliability matrix, robustness suite, unseen geo validation
├── scripts/        # Map builder, video evaluation CLI, test_all.py, phase tests
├── server/         # FastAPI app and real-time engine thread
├── sources/        # Simulated flight camera and video-file adapter
├── web/            # Offline HTML/CSS/JS Ground Control Station UI
├── config.yaml
├── requirements.txt
└── run.py
```

## Limitations & next steps

- Classical descriptors assume near-nadir imagery and textured terrain; oblique angles, open water, featureless desert, night flights, and heavy seasonal changes degrade matching.
- No IMU integration, GPS+vision sensor fusion, flight-controller takeover, asymmetric digital signatures, or GNSS `C/N0` / ephemeris checks are implemented in this software prototype.
- `scripts/run_video_eval.py` has only been smoke-tested on a synthetic MP4; real flown UAV datasets, QGroundControl / ArduPilot / PX4 SITL testing, and hardware profiling are documented in [docs/VALIDATION_AND_HARDWARE.md](docs/VALIDATION_AND_HARDWARE.md).
