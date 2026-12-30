"""Pre-flight visual navigation readiness & blind-spot risk analyzer.

Scores every cell of the offline satellite map using real computer-vision
observability metrics (no synthetic blobs):
  1. ORB keypoint density (trackable local corners)
  2. Local edge/gradient energy (Laplacian variance)
  3. Descriptor distinctiveness vs. neighboring cells (penalizes repetitive texture)

Outputs:
  - assets/terrain_risk.json         (grid scores + sector summary stats)
  - assets/terrain_risk_overlay.png  (RGBA overlay aligned 1:1 with assets/map.png)
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.map_engine import MapEngine


class TerrainRiskMap:
    """Computes, caches, and queries visual-localization readiness across the map."""

    def __init__(
        self,
        map_engine: MapEngine,
        cell_px: int = 64,
        safe_thresh: float = 0.52,
        caution_thresh: float = 0.28,
    ) -> None:
        self.map_engine = map_engine
        self.cell_px = int(cell_px)
        self.safe_thresh = float(safe_thresh)
        self.caution_thresh = float(caution_thresh)

        self.cols = 0
        self.rows = 0
        self.grid: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.summary: dict = {}

    # Absolute minimum observability floors prevent blank/low-contrast maps
    # (e.g., uniform water or desert) from normalizing noise up to SAFE.
    MIN_KP_REF = 12.0       # keypoints per 64x64 cell
    MIN_TEX_REF = 180.0     # raw (pre-CLAHE) Laplacian variance
    MIN_UNIQ_REF = 32.0     # mean Hamming distance to neighbor descriptors

    def compute(self, out_json: Path | None = None, out_overlay: Path | None = None) -> dict:
        gray = self.map_engine.gray
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        proc = clahe.apply(gray)

        h, w = proc.shape
        step = self.cell_px
        self.cols = max(1, (w + step - 1) // step)
        self.rows = max(1, (h + step - 1) // step)

        # Detect ORB features across the FULL map so cell borders never suffer ORB edgeThreshold clipping
        orb = cv2.ORB_create(nfeatures=12000, scaleFactor=1.2, nlevels=8, fastThreshold=14, edgeThreshold=15)
        all_kps, all_des = orb.detectAndCompute(proc, None)

        raw_kp = np.zeros((self.rows, self.cols), dtype=np.float32)
        raw_tex = np.zeros((self.rows, self.cols), dtype=np.float32)
        raw_uniq = np.ones((self.rows, self.cols), dtype=np.float32)
        cell_des: list[list[list[np.ndarray]]] = [[[] for _ in range(self.cols)] for _ in range(self.rows)]

        if all_kps is not None and all_des is not None:
            for kp, des in zip(all_kps, all_des):
                c = min(self.cols - 1, max(0, int(kp.pt[0] // step)))
                r = min(self.rows - 1, max(0, int(kp.pt[1] // step)))
                raw_kp[r, c] += 1.0
                if len(cell_des[r][c]) < 40:
                    cell_des[r][c].append(des)

        cell_des_arr: list[list[np.ndarray | None]] = [[None] * self.cols for _ in range(self.rows)]
        for r in range(self.rows):
            y0 = r * step
            y1 = min(h, y0 + step)
            for c in range(self.cols):
                x0 = c * step
                x1 = min(w, x0 + step)
                patch = gray[y0:y1, x0:x1]
                if patch.size < 16:
                    continue
                area_norm = float(patch.shape[0] * patch.shape[1]) / float(step * step)
                raw_kp[r, c] /= max(0.25, area_norm)
                raw_tex[r, c] = float(cv2.Laplacian(patch, cv2.CV_32F).var())
                if raw_kp[r, c] >= 6.0 and len(cell_des[r][c]) >= 6:
                    cell_des_arr[r][c] = np.vstack(cell_des[r][c])

        # Neighborhood distinctiveness: check descriptor distance vs adjacent cells
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        for r in range(self.rows):
            for c in range(self.cols):
                des = cell_des_arr[r][c]
                if des is None:
                    raw_uniq[r, c] = 0.0
                    continue
                neighbors = []
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.rows and 0 <= nc < self.cols and cell_des_arr[nr][nc] is not None:
                        neighbors.append(cell_des_arr[nr][nc])
                if not neighbors:
                    continue
                nbr_stack = np.vstack(neighbors)
                matches = bf.match(des, nbr_stack)
                if matches:
                    dists = np.array([m.distance for m in matches], dtype=np.float32)
                    raw_uniq[r, c] = float(np.mean(dists))

        # Hybrid normalization: relative percentile reference bounded below by absolute floors
        # so featureless maps remain classified as BLIND_SPOT rather than normalizing noise to 1.0.
        kp_hi = max(self.MIN_KP_REF, float(np.percentile(raw_kp, 85)))
        tx_hi = max(self.MIN_TEX_REF, float(np.percentile(raw_tex, 85)))
        uq_lo = float(np.percentile(raw_uniq, 5))
        uq_hi = max(uq_lo + 8.0, self.MIN_UNIQ_REF, float(np.percentile(raw_uniq, 95)))
        kp_norm = np.clip(raw_kp / kp_hi, 0.0, 1.0)
        tx_norm = np.clip(raw_tex / tx_hi, 0.0, 1.0)
        # Do not grant uniqueness credit to cells lacking sufficient raw keypoints
        uq_norm = np.where(
            raw_kp >= 6.0,
            np.clip((raw_uniq - uq_lo) / (uq_hi - uq_lo), 0.0, 1.0),
            0.0,
        )

        readiness = 0.55 * kp_norm + 0.30 * tx_norm + 0.15 * uq_norm
        readiness = cv2.GaussianBlur(readiness.astype(np.float32), (3, 3), 0.6)
        self.grid = np.clip(readiness, 0.0, 1.0)

        total = int(self.grid.size)
        safe_n = int(np.sum(self.grid >= self.safe_thresh))
        caution_n = int(np.sum((self.grid >= self.caution_thresh) & (self.grid < self.safe_thresh)))
        blind_n = int(np.sum(self.grid < self.caution_thresh))

        self.summary = {
            "map_sha256": self._current_map_sha256(),
            "score_type": "relative_heuristic_with_absolute_floor",
            "cell_px": self.cell_px,
            "cell_m": round(self.cell_px * self.map_engine.meters_per_px, 1),
            "rows": self.rows,
            "cols": self.cols,
            "safe_thresh": self.safe_thresh,
            "caution_thresh": self.caution_thresh,
            "safe_pct": round(safe_n / max(1, total) * 100.0, 1),
            "caution_pct": round(caution_n / max(1, total) * 100.0, 1),
            "blind_spot_pct": round(blind_n / max(1, total) * 100.0, 1),
            "mean_readiness": round(float(np.mean(self.grid)), 3),
            "min_readiness": round(float(np.min(self.grid)), 3),
            "max_readiness": round(float(np.max(self.grid)), 3),
        }

        if out_json is not None:
            payload = {
                **self.summary,
                "grid": [[round(float(v), 3) for v in row] for row in self.grid],
            }
            out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if out_overlay is not None:
            self._save_overlay_png(out_overlay)

        return self.summary

    def _save_overlay_png(self, out_path: Path) -> None:
        h, w = self.map_engine.height_px, self.map_engine.width_px
        # Upsample readiness field smoothly to full map resolution
        field = cv2.resize(self.grid, (w, h), interpolation=cv2.INTER_CUBIC)
        field = np.clip(field, 0.0, 1.0)

        rgba = np.zeros((h, w, 4), dtype=np.uint8)

        # OpenCV saves BGRA order for PNG
        blind = field < self.caution_thresh
        caution = (field >= self.caution_thresh) & (field < self.safe_thresh)
        safe = field >= self.safe_thresh

        # Blind spot: crisp crimson hazard wash
        strength_b = np.clip((self.caution_thresh - field) / max(0.05, self.caution_thresh), 0.0, 1.0)
        rgba[blind, 0] = 68    # B
        rgba[blind, 1] = 68    # G
        rgba[blind, 2] = 239   # R
        rgba[blind, 3] = np.round(75 + 95 * strength_b[blind]).astype(np.uint8)

        # Caution: restrained amber tint
        strength_c = np.clip((self.safe_thresh - field) / max(0.05, self.safe_thresh - self.caution_thresh), 0.0, 1.0)
        rgba[caution, 0] = 11   # B
        rgba[caution, 1] = 158  # G
        rgba[caution, 2] = 245  # R
        rgba[caution, 3] = np.round(28 + 62 * strength_c[caution]).astype(np.uint8)

        # Safe: very faint emerald confirmation so satellite detail stays crisp
        rgba[safe, 0] = 94   # B
        rgba[safe, 1] = 197  # G
        rgba[safe, 2] = 34   # R
        rgba[safe, 3] = 22

        # Sharp contour lines around blind spots and caution boundaries
        blind_u8 = (blind.astype(np.uint8)) * 255
        contours_b, _ = cv2.findContours(blind_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgba, contours_b, -1, (68, 68, 255, 220), 2, cv2.LINE_AA)

        caution_u8 = ((blind | caution).astype(np.uint8)) * 255
        contours_c, _ = cv2.findContours(caution_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgba, contours_c, -1, (11, 178, 255, 130), 1, cv2.LINE_AA)

        # Subtle hatching inside severe blind spots for instant accessibility/projector contrast
        hatch_mask = np.zeros((h, w), dtype=bool)
        yy, xx = np.indices((h, w))
        hatch_mask = ((xx + yy) % 14) < 2
        severe = field < (self.caution_thresh * 0.85)
        rgba[severe & hatch_mask, 3] = 175

        cv2.imwrite(str(out_path), rgba)

    def _current_map_sha256(self) -> str:
        h = hashlib.sha256()
        with self.map_engine.image_path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def load(self, json_path: Path) -> bool:
        if not json_path.exists():
            return False
        data = json.loads(json_path.read_text(encoding="utf-8"))
        if data.get("map_sha256") != self._current_map_sha256():
            return False
        self.cell_px = int(data["cell_px"])
        self.rows = int(data["rows"])
        self.cols = int(data["cols"])
        self.safe_thresh = float(data["safe_thresh"])
        self.caution_thresh = float(data["caution_thresh"])
        self.grid = np.array(data["grid"], dtype=np.float32)
        self.summary = {k: v for k, v in data.items() if k != "grid"}
        return True

    def query_meters(self, x_m: float, y_m: float) -> dict:
        if self.grid.size == 0:
            return {"score": 1.0, "zone": "UNKNOWN"}
        px_x, px_y = self.map_engine.meters_to_px(x_m, y_m)
        c = int(np.clip(px_x // self.cell_px, 0, self.cols - 1))
        r = int(np.clip(px_y // self.cell_px, 0, self.rows - 1))
        score = float(self.grid[r, c])
        if score >= self.safe_thresh:
            zone = "SAFE"
        elif score >= self.caution_thresh:
            zone = "CAUTION"
        else:
            zone = "BLIND_SPOT"
        return {"score": round(score, 2), "pct": int(round(score * 100)), "zone": zone}


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    map_engine = MapEngine(root / "assets" / "map.png", root / "assets" / "map_meta.json")
    analyzer = TerrainRiskMap(map_engine, cell_px=64)
    summary = analyzer.compute(
        out_json=root / "assets" / "terrain_risk.json",
        out_overlay=root / "assets" / "terrain_risk_overlay.png",
    )
    print("Terrain risk analysis complete:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
