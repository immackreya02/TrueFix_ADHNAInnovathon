"""Video-file adapter for replaying recorded nadir drone footage in TrueFix."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class VideoFileSource:
    """Loops a local aerial video file resized to the matcher working resolution."""

    def __init__(self, video_path: str | Path, width: int = 320, height: int = 240) -> None:
        self.path = Path(video_path)
        self.width = width
        self.height = height
        if not self.path.exists():
            raise FileNotFoundError(f"Video file not found: {self.path}")

        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video file: {self.path}")

        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 25.0)
        self.frame_index = 0

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        ok, frame = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.frame_index = 0
            ok, frame = self.cap.read()
            if not ok:
                return False, None, 0.0

        self.frame_index += 1
        resized = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        timestamp_s = self.frame_index / max(1.0, self.fps)
        return True, resized, timestamp_s

    def release(self) -> None:
        self.cap.release()
