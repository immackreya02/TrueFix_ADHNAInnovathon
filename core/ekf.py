"""Linear 2D constant-velocity Kalman Filter for visual-inertial state estimation.

State vector: x = [pos_x_m, pos_y_m, vel_x_mps, vel_y_mps]^T

Note on naming: This filter uses strictly linear state transition (F) and
measurement matrices (H_pos, H_vel) — it is a linear 2D Kalman Filter rather
than a nonlinear Extended Kalman Filter with Jacobians. The class name
`NavigationEKF` is retained for backward compatibility; `LinearKalmanFilter2D`
is exported as an alias.

By keeping state updates driven purely by terrain-locked visual fixes and
optical flow odometry, reported GPS can be independently checked via the
Mahalanobis innovation residual without ever poisoning the drone's true track.
"""

from __future__ import annotations

import math

import numpy as np


class NavigationEKF:
    """Linear 2D constant-velocity Kalman Filter (alias: LinearKalmanFilter2D)."""

    def __init__(
        self,
        init_x_m: float,
        init_y_m: float,
        process_noise_pos: float = 0.8,
        process_noise_vel: float = 1.5,
        visual_noise_m: float = 3.0,
        flow_noise_m: float = 5.5,
        flow_vel_scale: float = 0.25,
    ) -> None:
        self.process_noise_pos = float(process_noise_pos)
        self.process_noise_vel = float(process_noise_vel)
        self.visual_noise_m = float(visual_noise_m)
        self.flow_noise_m = float(flow_noise_m)
        self.flow_vel_scale = float(flow_vel_scale)

        self.x = np.array([init_x_m, init_y_m, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([25.0, 25.0, 16.0, 16.0]).astype(np.float64)
        self._H_pos = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self._H_vel = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
        self._I4 = np.eye(4, dtype=np.float64)

    def reset(self, init_x_m: float, init_y_m: float) -> None:
        self.x = np.array([init_x_m, init_y_m, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([25.0, 25.0, 16.0, 16.0]).astype(np.float64)

    @property
    def position(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])

    @property
    def velocity(self) -> tuple[float, float]:
        return float(self.x[2]), float(self.x[3])

    @property
    def pos_std_m(self) -> float:
        return float(math.sqrt(max(0.0, 0.5 * (self.P[0, 0] + self.P[1, 1]))))

    def predict(self, dt_s: float) -> None:
        dt = max(1e-3, min(1.0, float(dt_s)))
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        q_pos = (self.process_noise_pos ** 2) * dt
        q_vel = (self.process_noise_vel ** 2) * dt
        Q = np.diag([q_pos, q_pos, q_vel, q_vel]).astype(np.float64)

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def _kalman_update(self, z: np.ndarray, H: np.ndarray, R: np.ndarray) -> None:
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        # Joseph form keeps covariance symmetric positive semi-definite
        IKH = self._I4 - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T

    def update_visual(self, meas_x_m: float, meas_y_m: float, confidence: float = 0.8) -> None:
        conf = max(0.15, min(1.0, float(confidence)))
        sigma = self.visual_noise_m / math.sqrt(conf)
        R = np.diag([sigma ** 2, sigma ** 2]).astype(np.float64)
        z = np.array([meas_x_m, meas_y_m], dtype=np.float64)
        self._kalman_update(z, self._H_pos, R)

    def update_flow(self, dx_m: float, dy_m: float, dt_s: float, confidence: float = 0.6) -> None:
        dt = max(1e-3, min(1.0, float(dt_s)))
        conf = max(0.15, min(1.0, float(confidence)))
        vx = dx_m / dt
        vy = dy_m / dt
        sigma_v = (self.flow_noise_m / dt) * self.flow_vel_scale / math.sqrt(conf)
        R = np.diag([sigma_v ** 2, sigma_v ** 2]).astype(np.float64)
        z = np.array([vx, vy], dtype=np.float64)
        self._kalman_update(z, self._H_vel, R)

    def gps_innovation(
        self, gps_x_m: float, gps_y_m: float, gps_sigma_m: float = 4.5
    ) -> tuple[float, float]:
        """Compute Euclidean error (m) and normalized Mahalanobis residual (sigma)."""
        residual = np.array([gps_x_m - self.x[0], gps_y_m - self.x[1]], dtype=np.float64)
        err_m = float(np.linalg.norm(residual))

        P_pos = self.P[:2, :2]
        R_gps = np.diag([gps_sigma_m ** 2, gps_sigma_m ** 2]).astype(np.float64)
        S = P_pos + R_gps
        try:
            d2 = float(residual.T @ np.linalg.inv(S) @ residual)
        except np.linalg.LinAlgError:
            d2 = (err_m / max(1e-3, gps_sigma_m)) ** 2
        mahalanobis = math.sqrt(max(0.0, d2))
        return err_m, mahalanobis


LinearKalmanFilter2D = NavigationEKF
