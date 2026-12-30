"""Automated checks for Validation Pass 1 (Metric Transparency & Honest Semantics)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.ekf import LinearKalmanFilter2D, NavigationEKF
from core.map_engine import MapEngine
from core.spoof_detector import SpoofDetector
from core.terrain_risk import TerrainRiskMap


def test_blackout_emits_null_residual() -> None:
    det = SpoofDetector(blackout_hits=4)
    det.update(True, 2.0, 0.5)
    for i in range(4):
        st = det.update(False, None, None)
        assert st.mahalanobis_sigma is None, "BLACKOUT must not invent numeric sigma!"
        assert st.error_m is None, "BLACKOUT must not invent numeric error_m!"
    assert st.state == SpoofDetector.COMPROMISED
    assert st.alert_reason == "GPS_BLACKOUT"
    print("PASS: BLACKOUT emits null residual (zero synthetic sentinel)")


def test_visual_degraded_prevents_blaming_gnss() -> None:
    det = SpoofDetector(max_trusted_pos_std_m=18.0)
    for _ in range(8):
        st = det.update(True, 85.0, 10.0, visual_pos_std_m=24.0)
    assert st.alert_reason == "VISUAL_DEGRADED"
    assert st.state != SpoofDetector.COMPROMISED
    assert st.gps_trusted is True
    print("PASS: High visual uncertainty flags VISUAL_DEGRADED instead of blaming GNSS")


def test_anomaly_wording_not_confirmed_spoof() -> None:
    det = SpoofDetector(compromised_hits=5)
    for _ in range(6):
        st = det.update(True, 120.0, 12.0, visual_pos_std_m=2.0)
    assert st.state == SpoofDetector.COMPROMISED
    assert st.alert_reason == "GNSS_ANOMALY_CONFIRMED"
    print("PASS: High residual reports GNSS_ANOMALY_CONFIRMED (honest wording)")


def test_blank_map_scores_blind_spot() -> None:
    tmp_dir = ROOT / "eval" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    blank_png = tmp_dir / "blank_test_map.png"
    blank_meta = tmp_dir / "blank_test_meta.json"
    # Uniform flat low-contrast noise (simulates empty ocean / featureless desert)
    rng = np.random.default_rng(7)
    img = np.clip(110 + rng.normal(0, 1.5, (512, 512, 3)), 0, 255).astype(np.uint8)
    cv2.imwrite(str(blank_png), img)
    blank_meta.write_text(
        '{"name":"Blank Test","width_px":512,"height_px":512,"center_lat":0.0,"center_lon":0.0,"nw_lat":0.01,"nw_lon":-0.01,"se_lat":-0.01,"se_lon":0.01,"meters_per_px":1.0}',
        encoding="utf-8",
    )
    me = MapEngine(blank_png, blank_meta)
    tr = TerrainRiskMap(me, cell_px=64)
    summary = tr.compute()
    assert summary["blind_spot_pct"] == 100.0, f"Expected 100% blind spot on blank map, got {summary}"
    assert summary["score_type"] == "relative_heuristic_with_absolute_floor"
    print(f"PASS: Blank map scored 100% BLIND_SPOT (mean={summary['mean_readiness']})")


def test_filter_alias_and_flow_scale() -> None:
    assert LinearKalmanFilter2D is NavigationEKF
    kf = LinearKalmanFilter2D(0.0, 0.0, flow_vel_scale=0.3)
    assert kf.flow_vel_scale == 0.3
    print("PASS: LinearKalmanFilter2D alias & configurable flow_vel_scale verified")


def main() -> None:
    test_blackout_emits_null_residual()
    test_visual_degraded_prevents_blaming_gnss()
    test_anomaly_wording_not_confirmed_spoof()
    test_blank_map_scores_blind_spot()
    test_filter_alias_and_flow_scale()
    print("\nVALIDATION PASS 1: ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
