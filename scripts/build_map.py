"""Download and calibrate a real offline satellite mosaic (Esri World Imagery, no API key),
with a realistic synthetic aerial ortho-map fallback for fully offline environments.

Usage:
    python scripts/build_map.py
    python scripts/build_map.py --lat 9.5851 --lon 77.9579 --zoom 17 --cols 7 --rows 5
    python scripts/build_map.py --synthetic
"""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter

DEFAULT_LAT = 9.5851   # Virudhunagar, Tamil Nadu
DEFAULT_LON = 77.9579
DEFAULT_ZOOM = 17
DEFAULT_COLS = 7       # 7 x 256 = 1792 px wide (~2.1 km)
DEFAULT_ROWS = 5       # 5 x 256 = 1280 px tall (~1.5 km)

TILE_SIZE = 256
EARTH_RADIUS_M = 6378137.0
ESRI_TILE_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{z}/{y}/{x}"
)


def latlon_to_tile_float(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return x, y


def tile_float_to_latlon(x: float, y: float, zoom: int) -> tuple[float, float]:
    n = 2.0 ** zoom
    lon = x / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n)))
    return math.degrees(lat_rad), lon


def meters_per_pixel_at_lat(lat: float, zoom: int) -> float:
    return (
        math.cos(math.radians(lat))
        * 2.0 * math.pi * EARTH_RADIUS_M
        / (TILE_SIZE * (2.0 ** zoom))
    )


def fetch_esri_mosaic(
    lat: float, lon: float, zoom: int, cols: int, rows: int, name: str | None = None
) -> tuple[Image.Image, dict]:
    cx, cy = latlon_to_tile_float(lat, lon, zoom)
    start_x = int(math.floor(cx - cols / 2.0))
    start_y = int(math.floor(cy - rows / 2.0))

    mosaic = Image.new("RGB", (cols * TILE_SIZE, rows * TILE_SIZE))
    session = requests.Session()
    session.headers.update({"User-Agent": "TrueFix-Hackathon-Prototype/1.0"})

    for r in range(rows):
        for c in range(cols):
            tx = start_x + c
            ty = start_y + r
            url = ESRI_TILE_URL.format(z=zoom, y=ty, x=tx)
            resp = session.get(url, timeout=15)
            resp.raise_for_status()
            tile = Image.open(io.BytesIO(resp.content)).convert("RGB")
            mosaic.paste(tile, (c * TILE_SIZE, r * TILE_SIZE))
            print(f"  Fetched tile z={zoom} x={tx} y={ty} ({r * cols + c + 1}/{rows * cols})")

    nw_lat, nw_lon = tile_float_to_latlon(start_x, start_y, zoom)
    se_lat, se_lon = tile_float_to_latlon(start_x + cols, start_y + rows, zoom)
    center_lat, center_lon = tile_float_to_latlon(start_x + cols / 2.0, start_y + rows / 2.0, zoom)
    mpp = meters_per_pixel_at_lat(center_lat, zoom)

    map_name = name or f"Offline Satellite Mosaic ({center_lat:.4f}, {center_lon:.4f})"
    meta = {
        "name": map_name,
        "source": "esri_world_imagery",
        "attribution": "Esri, Maxar, Earthstar Geographics, and the GIS User Community",
        "zoom": zoom,
        "width_px": mosaic.width,
        "height_px": mosaic.height,
        "center_lat": round(center_lat, 7),
        "center_lon": round(center_lon, 7),
        "nw_lat": round(nw_lat, 7),
        "nw_lon": round(nw_lon, 7),
        "se_lat": round(se_lat, 7),
        "se_lon": round(se_lon, 7),
        "meters_per_px": round(mpp, 5),
        "width_m": round(mosaic.width * mpp, 2),
        "height_m": round(mosaic.height * mpp, 2),
    }
    return mosaic, meta


def generate_synthetic_mosaic(
    lat: float, lon: float, width: int = 1792, height: int = 1280, mpp: float = 1.17
) -> tuple[Image.Image, dict]:
    """Fallback realistic top-down aerial town grid with rich ORB/SIFT texture."""
    rng = np.random.default_rng(2026)

    # Textured earthy base terrain
    base = np.zeros((height, width, 3), dtype=np.float32)
    base[:, :] = np.array([104, 110, 88], dtype=np.float32)  # muted dryland olive
    coarse = rng.normal(0, 18, (height // 16, width // 16, 3)).astype(np.float32)
    coarse_img = Image.fromarray(np.clip(coarse + 128, 0, 255).astype(np.uint8)).resize(
        (width, height), Image.Resampling.BICUBIC
    )
    base += (np.asarray(coarse_img, dtype=np.float32) - 128.0) * 0.9
    fine = rng.normal(0, 7, (height, width, 3)).astype(np.float32)
    base = np.clip(base + fine, 0, 255).astype(np.uint8)

    img = Image.fromarray(base, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Agricultural plots (varying dry/irrigated hues)
    field_colors = [(118, 124, 78), (92, 114, 68), (138, 122, 92), (79, 102, 62), (146, 130, 96)]
    for _ in range(90):
        fw = int(rng.integers(90, 240))
        fh = int(rng.integers(70, 190))
        fx = int(rng.integers(0, width - fw))
        fy = int(rng.integers(0, height - fh))
        col = field_colors[int(rng.integers(0, len(field_colors)))]
        draw.rectangle([fx, fy, fx + fw, fy + fh], fill=col, outline=(72, 78, 56), width=2)
        # Furrow lines
        step = int(rng.integers(8, 15))
        if rng.random() > 0.5:
            for yy in range(fy + 4, fy + fh - 4, step):
                draw.line([(fx + 3, yy), (fx + fw - 3, yy)], fill=(col[0] - 12, col[1] - 12, col[2] - 8), width=1)
        else:
            for xx in range(fx + 4, fx + fw - 4, step):
                draw.line([(xx, fy + 3), (xx, fy + fh - 3)], fill=(col[0] - 12, col[1] - 12, col[2] - 8), width=1)

    # Retention pond / water body (distinct landmark)
    draw.polygon([(1280, 200), (1460, 180), (1530, 310), (1410, 370), (1260, 315)], fill=(48, 76, 92), outline=(88, 92, 74))

    # Major arterial road network & roundabout
    road_color = (78, 80, 82)
    shoulder = (128, 122, 108)
    arterials = [
        [(0, 420), (width, 460)],
        [(0, 890), (width, 840)],
        [(460, 0), (520, height)],
        [(1080, 0), (1030, height)],
        [(150, 1280), (920, 620), (1792, 180)],
    ]
    for pts in arterials:
        draw.line(pts, fill=shoulder, width=34)
        draw.line(pts, fill=road_color, width=24)
        draw.line(pts, fill=(185, 182, 168), width=2)

    # Secondary urban streets
    for x in range(180, width - 100, 175):
        draw.line([(x, 220), (x + int(rng.integers(-30, 30)), 1080)], fill=(96, 95, 92), width=10)
    for y in range(250, height - 150, 150):
        draw.line([(160, y), (width - 160, y + int(rng.integers(-25, 25)))], fill=(96, 95, 92), width=10)

    # Central junction roundabout
    cx, cy = 780, 650
    draw.ellipse([cx - 56, cy - 56, cx + 56, cy + 56], fill=shoulder)
    draw.ellipse([cx - 46, cy - 46, cx + 46, cy + 46], fill=road_color)
    draw.ellipse([cx - 22, cy - 22, cx + 22, cy + 22], fill=(66, 104, 58), outline=(210, 206, 194), width=3)

    # Dense rooftop blocks with subtle drop shadows
    roof_palette = [
        (178, 172, 162), (164, 156, 148), (156, 118, 98),
        (188, 184, 176), (132, 138, 144), (172, 148, 126),
        (194, 190, 182), (120, 132, 142),
    ]
    for _ in range(420):
        bw = int(rng.integers(18, 56))
        bh = int(rng.integers(16, 48))
        bx = int(rng.integers(140, width - 180))
        by = int(rng.integers(120, height - 160))
        # Shadow
        draw.rectangle([bx + 4, by + 4, bx + bw + 4, by + bh + 4], fill=(48, 52, 46))
        # Roof
        col = roof_palette[int(rng.integers(0, len(roof_palette)))]
        draw.rectangle([bx, by, bx + bw, by + bh], fill=col, outline=(88, 84, 78), width=1)
        if rng.random() > 0.65 and bw > 26 and bh > 22:
            draw.rectangle([bx + 5, by + 5, bx + bw - 8, by + bh - 8], fill=(col[0] - 20, col[1] - 20, col[2] - 18))

    # Industrial depot / warehouse complex landmark (near center-west)
    for k in range(3):
        wx, wy = 560 + k * 92, 500
        draw.rectangle([wx + 5, wy + 5, wx + 80, wy + 125], fill=(42, 46, 42))
        draw.rectangle([wx, wy, wx + 75, wy + 120], fill=(184, 188, 194), outline=(92, 98, 108), width=2)
        for ry in range(wy + 12, wy + 114, 12):
            draw.line([(wx + 2, ry), (wx + 73, ry)], fill=(142, 148, 158), width=1)

    # Scattered tree clusters
    for _ in range(280):
        tx = int(rng.integers(20, width - 20))
        ty = int(rng.integers(20, height - 20))
        tr = int(rng.integers(5, 13))
        draw.ellipse([tx - tr + 3, ty - tr + 3, tx + tr + 3, ty + tr + 3], fill=(40, 48, 36))
        g = int(rng.integers(72, 108))
        draw.ellipse([tx - tr, ty - tr, tx + tr, ty + tr], fill=(g - 22, g, g - 34))

    img = img.filter(ImageFilter.GaussianBlur(radius=0.35))

    half_w_deg = (width * mpp / 2.0) / (111320.0 * math.cos(math.radians(lat)))
    half_h_deg = (height * mpp / 2.0) / 110574.0

    meta = {
        "name": f"Synthetic Aerial Ortho-Map ({lat:.4f}, {lon:.4f})",
        "source": "synthetic_fallback",
        "attribution": "Procedural aerial map — swap anytime with scripts/build_map.py",
        "zoom": 17,
        "width_px": width,
        "height_px": height,
        "center_lat": round(lat, 7),
        "center_lon": round(lon, 7),
        "nw_lat": round(lat + half_h_deg, 7),
        "nw_lon": round(lon - half_w_deg, 7),
        "se_lat": round(lat - half_h_deg, 7),
        "se_lon": round(lon + half_w_deg, 7),
        "meters_per_px": round(mpp, 5),
        "width_m": round(width * mpp, 2),
        "height_m": round(height * mpp, 2),
    }
    return img, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build calibrated offline map assets for TrueFix.")
    parser.add_argument("--lat", type=float, default=DEFAULT_LAT)
    parser.add_argument("--lon", type=float, default=DEFAULT_LON)
    parser.add_argument("--zoom", type=int, default=DEFAULT_ZOOM)
    parser.add_argument("--cols", type=int, default=DEFAULT_COLS)
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--name", type=str, default=None, help="Optional display name saved into map_meta.json.")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic fallback map.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    assets_dir = project_root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    map_path = assets_dir / "map.png"
    meta_path = assets_dir / "map_meta.json"

    if args.synthetic:
        print("Generating synthetic calibrated aerial ortho-map...")
        mosaic, meta = generate_synthetic_mosaic(args.lat, args.lon)
        if args.name:
            meta["name"] = args.name
    else:
        print(
            f"Downloading Esri World Imagery mosaic around ({args.lat}, {args.lon}) "
            f"zoom={args.zoom} ({args.cols}x{args.rows} tiles)..."
        )
        try:
            mosaic, meta = fetch_esri_mosaic(args.lat, args.lon, args.zoom, args.cols, args.rows, name=args.name)
        except Exception as exc:
            print(f"Tile download failed ({exc}). Falling back to synthetic aerial map.")
            mosaic, meta = generate_synthetic_mosaic(args.lat, args.lon)
            if args.name:
                meta["name"] = args.name

    mosaic.save(map_path, format="PNG", optimize=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved map:  {map_path} ({meta['width_px']}x{meta['height_px']} px, {meta['width_m']:.0f}x{meta['height_m']:.0f} m)")
    print(f"Saved meta: {meta_path} (source={meta['source']}, mpp={meta['meters_per_px']} m/px)")


if __name__ == "__main__":
    main()
