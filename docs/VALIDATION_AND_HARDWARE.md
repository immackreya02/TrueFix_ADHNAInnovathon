# Validation Status, Public UAV Datasets & Hardware Readiness

This document separates **what has actually been verified locally** from **external dataset and physical hardware work that has not yet been executed**.

## 1. Verified Locally vs. Not Yet Tested

| Capability | Status | Evidence |
| :--- | :--- | :--- |
| Offline map download, calibration, ROI cropping | Verified | `core/map_engine.py`, `scripts/build_map.py` |
| ORB / SIFT matching & optical-flow fallback (simulated nadir perturbations) | Verified | `scripts/test_phase2.py`, `eval/robustness_summary.json` |
| Unseen second geography (Rameswaram, zero parameter retuning) | Verified | `eval/geo2_validation_summary.json` |
| Blind anomaly detection & benign-disturbance false-positive suite | Verified (sim) | `eval/reliability_summary.json` (`24` episodes, `2` seeds) |
| 10-condition robustness stress sweep & dropout recovery | Verified (sim) | `eval/robustness_summary.json`, `eval/robustness_charts.png` |
| Video-file adapter CLI (`scripts/run_video_eval.py`) | Smoke-tested (synthetic MP4) | Not yet tested on real flown drone MP4 |
| MAVLink UDP packet encoding/decoding (`HEARTBEAT`, `GLOBAL_POSITION_INT`, `STATUSTEXT`) | Verified (localhost loopback) | `scripts/test_phase3.py` |
| Real cross-date / cross-sensor flown UAV footage | **Not tested** | Requires external dataset download or field recording |
| QGroundControl / ArduPilot / PX4 SITL live consumption | **Not tested** | Next integration step (see Section 3) |
| Physical UAV, companion board, or RF spoofing range test | **Not tested** | Out of scope for software-only prototype |

## 2. Official Public UAV / Aerial Datasets (For Independent Real-Imagery Validation)

No real-world dataset accuracy is claimed by this repository. To run independent evaluation against real aerial imagery, download from the official sources below:

1. **OpenAerialMap** — Openly licensed (CC-BY 4.0) satellite and UAV orthomosaics for cross-date / cross-sensor map matching tests.  
   Source: https://openaerialmap.org/
2. **VisDrone** — Large-scale real drone image/video benchmark across multiple cities and lighting conditions (mostly oblique, useful to test perspective limits).  
   Source: https://github.com/VisDrone/VisDrone-Dataset
3. **UAVid** — High-resolution urban UAV video sequences (oblique view).  
   Source: https://uavid.nl/
4. **Mid-Air** — Multi-modal low-altitude unstructured drone trajectories across weather and season changes.  
   Source: https://midair.ulg.ac.be/
5. **EuRoC MAV** — Synchronized stereo imagery, IMU, and ground-truth MAV trajectories (indoor environments, useful for visual-inertial fusion validation).  
   Source: https://projects.asl.ethz.ch/datasets/doku.php?id=euroc_mav_dataset

### Running Recorded Footage Through TrueFix

1. Build a matching offline satellite mosaic covering the flight area:
   ```powershell
   python scripts/build_map.py --lat <LAT> --lon <LON> --zoom 17 --cols 7 --rows 5 --name "Flight Area"
   ```
2. Run the recorded nadir MP4 video adapter:
   ```powershell
   python scripts/run_video_eval.py `
     --video path/to/nadir_flight.mp4 `
     --map assets/map.png `
     --meta assets/map_meta.json `
     --start-lat <START_LAT> --start-lon <START_LON> `
     --algo orb --max-frames 300 --out eval/tmp/real_video_eval.csv
   ```
3. Note: Classical `ORB`/`SIFT` assumes **near-nadir** camera orientation and reasonably matching ground sample distance (GSD). Oblique footage (e.g., typical VisDrone/UAVid clips) requires homography/pitch rectification before matching against top-down satellite tiles.

## 3. Hardware & Flight-Controller Integration Path

### Measured CPU Latency (Reference Laptop, `320x240` frame)
- `ORB` local ROI matching: **`~39–97 ms/frame`** (~`10–25 Hz` ceiling before preview encoding).
- `SIFT` local ROI matching: **`~100–298 ms/frame`** (~`3–10 Hz`).
- For companion computers (e.g., Raspberry Pi 5 or Jetson Orin Nano), `ORB` with local ROI cropping and preview rendering disabled (`render_preview=False`) is the recommended starting point; actual embedded latency/thermals must be profiled on target hardware.

### MAVLink / HITL Integration Steps (Not Yet Executed on Hardware)
1. **QGroundControl / Mission Planner check:** Point `config.yaml -> mavlink.udp_target` to the ground station UDP listener port (`14550` by default) to confirm `HEARTBEAT`, `GLOBAL_POSITION_INT`, and `STATUSTEXT` reception in a real GCS client.
2. **ArduPilot / PX4 SITL bridge:** Replace `SimulatedFlightSource` inputs with frames from a SITL simulator camera and read real `GLOBAL_POSITION_INT` + `GPS_RAW_INT` (`eph`/`epv` reported receiver accuracy) + IMU/compass attitude over MAVLink instead of `AttackInjector`.
3. **Sensor health prerequisites before physical flight:**
   - Replace the idealized heading input with real magnetometer/IMU heading plus yaw-bias monitoring.
   - Fuse real barometric/rangefinder altitude so expected ground sample distance (GSD) scales dynamically—resolving the `~1.6–1.8x` fixed-scale rejection observed in Pass 3.
   - Pair visual residual checks with GNSS-native integrity signals (`C/N0`, satellite count, reported HDOP/covariance, ephemeris consistency) before treating any conflict as confirmed spoofing.
   - Ensure safe pilot override and hardware failsafes remain independent of TrueFix.
