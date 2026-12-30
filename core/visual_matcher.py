"""Offline visual-to-satellite localization using CLAHE + ORB/SIFT + RANSAC homography.

Given a downward camera frame and a kinematics-bounded search prior (from the
EKF prediction, never raw spoofed GPS), estimates an independent position fix
on the locally cached satellite map with strict geometric sanity checks.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from core.map_engine import MapEngine


@dataclass
class VisualFix:
    ok: bool
    x_m: float = 0.0
    y_m: float = 0.0
    heading_deg: float | None = None
    inliers: int = 0
    total_matches: int = 0
    confidence: float = 0.0  # 0.0 - 1.0
    algorithm: str = "orb"
    latency_ms: float = 0.0
    reason: str = ""
    # Projected camera footprint corners in full-map pixel coords (4 x 2)
    footprint_px: np.ndarray | None = None
    # Internal visualization cache (only populated when requested)
    _vis_preview: np.ndarray | None = field(default=None, repr=False)


class VisualMatcher:
    """Matches live downward frames against local satellite ROI crops."""

    def __init__(
        self,
        map_engine: MapEngine,
        algorithm: str = "orb",
        orb_features: int = 1200,
        sift_features: int = 800,
        ratio_test: float = 0.75,
        ransac_reproj_px: float = 4.5,
        min_inliers: int = 14,
        roi_scale: float = 2.6,
        max_jump_m: float = 90.0,
    ) -> None:
        self.map_engine = map_engine
        self.orb_features = orb_features
        self.sift_features = sift_features
        self.ratio_test = ratio_test
        self.ransac_reproj_px = ransac_reproj_px
        self.min_inliers = min_inliers
        self.roi_scale = roi_scale
        self.max_jump_m = max_jump_m

        self.clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        self.algorithm = "orb"
        self.detector = None
        self.matcher = None
        self.set_algorithm(algorithm)

    def set_algorithm(self, algorithm: str) -> None:
        algo = algorithm.lower().strip()
        if algo not in ("orb", "sift"):
            raise ValueError(f"Unsupported matcher algorithm: {algorithm}")
        self.algorithm = algo
        if algo == "orb":
            self.detector = cv2.ORB_create(
                nfeatures=self.orb_features,
                scaleFactor=1.2,
                nlevels=8,
                fastThreshold=14,
            )
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        else:
            self.detector = cv2.SIFT_create(nfeatures=self.sift_features)
            self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    def _preprocess(self, img_bgr_or_gray: np.ndarray) -> np.ndarray:
        if img_bgr_or_gray.ndim == 3:
            gray = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2GRAY)
        else:
            gray = img_bgr_or_gray
        return self.clahe.apply(gray)

    def _validate_quad(self, quad: np.ndarray, frame_w: int, frame_h: int) -> bool:
        pts = quad.reshape(4, 2).astype(np.float32)
        if not np.all(np.isfinite(pts)):
            return False
        if not cv2.isContourConvex(pts.astype(np.int32)):
            return False
        area = cv2.contourArea(pts)
        expected_area = float(frame_w * frame_h)
        if expected_area <= 0:
            return False
        ratio = area / expected_area
        # Reject collapsed, exploded, or severely distorted homographies
        if ratio < 0.35 or ratio > 2.6:
            return False
        # Check aspect / edge consistency
        edges = [float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])) for i in range(4)]
        if min(edges) < 12.0 or max(edges) / max(1e-3, min(edges)) > 2.8:
            return False
        return True

    def localize(
        self,
        frame_bgr: np.ndarray,
        prior_x_m: float,
        prior_y_m: float,
        enforce_jump_gate: bool = True,
        render_preview: bool = False,
    ) -> VisualFix:
        t0 = time.perf_counter()
        fh, fw = frame_bgr.shape[:2]

        # Extract kinematics-bounded local ROI from offline map
        roi_w_px = int(max(fw * self.roi_scale, fw + 160))
        roi_h_px = int(max(fh * self.roi_scale, fh + 160))
        prior_px_x, prior_px_y = self.map_engine.meters_to_px(prior_x_m, prior_y_m)
        roi = self.map_engine.crop_roi_px(prior_px_x, prior_px_y, roi_w_px, roi_h_px)

        frame_proc = self._preprocess(frame_bgr)
        roi_proc = self._preprocess(roi.gray)

        kp_q, des_q = self.detector.detectAndCompute(frame_proc, None)
        kp_m, des_m = self.detector.detectAndCompute(roi_proc, None)

        if des_q is None or des_m is None or len(kp_q) < self.min_inliers or len(kp_m) < self.min_inliers:
            return VisualFix(
                ok=False,
                algorithm=self.algorithm,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                reason="low_texture",
                _vis_preview=self._render_failed_preview(frame_bgr, roi.image, "LOW TEXTURE")
                if render_preview
                else None,
            )

        knn = self.matcher.knnMatch(des_q, des_m, k=2)
        good: list[cv2.DMatch] = []
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < self.ratio_test * pair[1].distance:
                good.append(pair[0])

        if len(good) < self.min_inliers:
            return VisualFix(
                ok=False,
                total_matches=len(good),
                algorithm=self.algorithm,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                reason="insufficient_matches",
                _vis_preview=self._render_failed_preview(frame_bgr, roi.image, f"MATCHES {len(good)}")
                if render_preview
                else None,
            )

        src_pts = np.float32([kp_q[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp_m[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, self.ransac_reproj_px)
        if H is None or mask is None:
            return VisualFix(
                ok=False,
                total_matches=len(good),
                algorithm=self.algorithm,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                reason="homography_failed",
                _vis_preview=self._render_failed_preview(frame_bgr, roi.image, "HOMOGRAPHY FAIL")
                if render_preview
                else None,
            )

        inlier_mask = mask.ravel().astype(bool)
        inliers = int(np.sum(inlier_mask))
        if inliers < self.min_inliers:
            return VisualFix(
                ok=False,
                inliers=inliers,
                total_matches=len(good),
                algorithm=self.algorithm,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                reason="low_inliers",
                _vis_preview=self._render_failed_preview(frame_bgr, roi.image, f"INLIERS {inliers}")
                if render_preview
                else None,
            )

        # Project frame center and corners into ROI coords
        corners = np.float32([[0, 0], [fw, 0], [fw, fh], [0, fh]]).reshape(-1, 1, 2)
        proj_corners_roi = cv2.perspectiveTransform(corners, H)
        if not self._validate_quad(proj_corners_roi, fw, fh):
            return VisualFix(
                ok=False,
                inliers=inliers,
                total_matches=len(good),
                algorithm=self.algorithm,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                reason="bad_geometry",
                _vis_preview=self._render_failed_preview(frame_bgr, roi.image, "GEOMETRY REJECT")
                if render_preview
                else None,
            )

        center_pt = np.float32([[fw / 2.0, fh / 2.0]]).reshape(-1, 1, 2)
        proj_center_roi = cv2.perspectiveTransform(center_pt, H).reshape(2)

        full_px_x = float(proj_center_roi[0]) + roi.origin_px[0]
        full_px_y = float(proj_center_roi[1]) + roi.origin_px[1]
        est_x_m, est_y_m = self.map_engine.px_to_meters(full_px_x, full_px_y)

        if enforce_jump_gate:
            jump_m = math.hypot(est_x_m - prior_x_m, est_y_m - prior_y_m)
            if jump_m > self.max_jump_m:
                return VisualFix(
                    ok=False,
                    inliers=inliers,
                    total_matches=len(good),
                    algorithm=self.algorithm,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    reason=f"jump_gate_{jump_m:.1f}m",
                    _vis_preview=self._render_failed_preview(frame_bgr, roi.image, "JUMP GATE")
                    if render_preview
                    else None,
                )

        # Estimate heading from projected camera top-edge vector (frame +x axis)
        p0 = proj_corners_roi[0, 0]
        p1 = proj_corners_roi[1, 0]
        est_heading = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0])) % 360.0

        # Confidence combines inlier count & inlier ratio cleanly into [0, 1]
        inlier_ratio = inliers / max(1.0, float(len(good)))
        count_score = min(1.0, inliers / 60.0)
        confidence = float(np.clip(0.62 * count_score + 0.38 * inlier_ratio, 0.0, 1.0))

        footprint_full_px = proj_corners_roi.reshape(4, 2) + np.array(
            [roi.origin_px[0], roi.origin_px[1]], dtype=np.float32
        )

        preview = None
        if render_preview:
            preview = self._render_match_preview(
                frame_bgr,
                roi.image,
                kp_q,
                kp_m,
                good,
                inlier_mask,
                proj_corners_roi.reshape(4, 2),
                inliers,
                confidence,
            )

        return VisualFix(
            ok=True,
            x_m=est_x_m,
            y_m=est_y_m,
            heading_deg=est_heading,
            inliers=inliers,
            total_matches=len(good),
            confidence=confidence,
            algorithm=self.algorithm,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            reason="ok",
            footprint_px=footprint_full_px,
            _vis_preview=preview,
        )

    def _render_match_preview(
        self,
        frame_bgr: np.ndarray,
        roi_bgr: np.ndarray,
        kp_q: list,
        kp_m: list,
        good: list[cv2.DMatch],
        inlier_mask: np.ndarray,
        quad_roi: np.ndarray,
        inliers: int,
        confidence: float,
    ) -> np.ndarray:
        """Compact side-by-side tactical visualization: Drone View <-> Local Map Match."""
        panel_h = 210
        left_w = int(frame_bgr.shape[1] * (panel_h / frame_bgr.shape[0]))
        right_w = int(roi_bgr.shape[1] * (panel_h / roi_bgr.shape[0]))
        right_w = min(right_w, 300)

        left = cv2.resize(frame_bgr, (left_w, panel_h), interpolation=cv2.INTER_AREA)
        right = cv2.resize(roi_bgr, (right_w, panel_h), interpolation=cv2.INTER_AREA)

        sx_l = left_w / frame_bgr.shape[1]
        sy_l = panel_h / frame_bgr.shape[0]
        sx_r = right_w / roi_bgr.shape[1]
        sy_r = panel_h / roi_bgr.shape[0]

        # Draw projected camera footprint on map ROI
        poly = np.round(quad_roi * np.array([sx_r, sy_r])).astype(np.int32)
        cv2.polylines(right, [poly], True, (94, 197, 34), 2, cv2.LINE_AA)

        canvas = np.zeros((panel_h, left_w + right_w, 3), dtype=np.uint8)
        canvas[:, :left_w] = left
        canvas[:, left_w:] = right

        # Draw a crisp subset of inlier correspondences (max 28 so it stays readable)
        inlier_indices = [i for i, ok in enumerate(inlier_mask) if ok]
        step = max(1, len(inlier_indices) // 28)
        for idx in inlier_indices[::step]:
            m = good[idx]
            pt1 = (int(kp_q[m.queryIdx].pt[0] * sx_l), int(kp_q[m.queryIdx].pt[1] * sy_l))
            pt2 = (
                int(left_w + kp_m[m.trainIdx].pt[0] * sx_r),
                int(kp_m[m.trainIdx].pt[1] * sy_r),
            )
            cv2.circle(canvas, pt1, 2, (94, 197, 34), -1, cv2.LINE_AA)
            cv2.circle(canvas, pt2, 2, (94, 197, 34), -1, cv2.LINE_AA)
            cv2.line(canvas, pt1, pt2, (74, 222, 128), 1, cv2.LINE_AA)

        # Clean divider & minimal technical labels (drawn last so lines never overlap text)
        cv2.line(canvas, (left_w, 0), (left_w, panel_h), (35, 46, 61), 2)
        cv2.rectangle(canvas, (0, 0), (104, 22), (11, 15, 20), -1)
        cv2.putText(canvas, "DRONE CAM", (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 237, 243), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (left_w + 1, 0), (left_w + 128, 22), (11, 15, 20), -1)
        cv2.putText(
            canvas,
            f"MAP LOCK {int(confidence * 100)}%",
            (left_w + 8, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (94, 197, 34),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def _render_failed_preview(self, frame_bgr: np.ndarray, roi_bgr: np.ndarray, label: str) -> np.ndarray:
        panel_h = 210
        left_w = int(frame_bgr.shape[1] * (panel_h / frame_bgr.shape[0]))
        right_w = min(int(roi_bgr.shape[1] * (panel_h / roi_bgr.shape[0])), 300)

        left = cv2.resize(frame_bgr, (left_w, panel_h), interpolation=cv2.INTER_AREA)
        right = cv2.resize(roi_bgr, (right_w, panel_h), interpolation=cv2.INTER_AREA)
        # Slightly dim map ROI to indicate unlocked state
        right = (right.astype(np.float32) * 0.55).astype(np.uint8)

        canvas = np.zeros((panel_h, left_w + right_w, 3), dtype=np.uint8)
        canvas[:, :left_w] = left
        canvas[:, left_w:] = right
        cv2.line(canvas, (left_w, 0), (left_w, panel_h), (35, 46, 61), 2)
        cv2.rectangle(canvas, (0, 0), (112, 22), (11, 15, 20), -1)
        cv2.putText(canvas, "DRONE CAM", (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 237, 243), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (left_w, 0), (left_w + 150, 22), (11, 15, 20), -1)
        cv2.putText(canvas, f"FLOW: {label}", (left_w + 8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (11, 158, 245), 1, cv2.LINE_AA)
        return canvas
