"""Phase 4 Verification: Spawns TrueFix server locally and probes REST + WebSocket live."""

from __future__ import annotations

import asyncio
import base64
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import websockets

ROOT = Path(__file__).resolve().parent.parent


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def probe_ws(url: str) -> dict:
    async with websockets.connect(url) as ws:
        raw = await asyncio.wait_for(ws.recv(), timeout=3.0)
        return json.loads(raw)


def main() -> None:
    port = find_free_port()
    base = f"http://127.0.0.1:{port}"
    ws_url = f"ws://127.0.0.1:{port}/ws"

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "server.app:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        # Wait for startup
        client = httpx.Client(timeout=5.0)
        ready = False
        for _ in range(40):
            try:
                r = client.get(f"{base}/api/meta")
                if r.status_code == 200:
                    ready = True
                    meta = r.json()
                    break
            except Exception:
                pass
            time.sleep(0.2)

        assert ready, "Server failed to become ready"
        print(f"GET /api/meta OK -> map={meta['map']['width_px']}x{meta['map']['height_px']} px, waypoints={len(meta['waypoints_px'])}")

        # Check static offline map asset loads cleanly
        r_map = client.get(f"{base}/assets/map.png")
        assert r_map.status_code == 200 and len(r_map.content) > 50_000
        print(f"GET /assets/map.png OK -> {len(r_map.content) // 1024} KB")

        # Initial WebSocket packet check
        snap0 = asyncio.run(probe_ws(ws_url))
        jpg_bytes = base64.b64decode(snap0["preview_b64"])
        assert jpg_bytes[:2] == b"\xff\xd8", "Preview is not a valid JPEG"
        print(f"WS /ws OK -> state={snap0['status']['state']} | preview={len(jpg_bytes)//1024} KB JPEG | source={snap0['visual_source']}")

        # Waypoint + Blur fallback check
        r_wp = client.post(f"{base}/api/waypoint", json={"px_x": 920, "px_y": 540})
        assert r_wp.status_code == 200
        r_blur = client.post(f"{base}/api/control", json={"blur_test": True})
        assert r_blur.status_code == 200
        time.sleep(0.6)
        snap_blur = client.get(f"{base}/api/state").json()
        print(f"BLUR TEST -> visual_source={snap_blur['visual_source']} (flow_pts={snap_blur['flow_points']})")
        client.post(f"{base}/api/control", json={"blur_test": False})

        # Trigger live JUMP spoof and watch engine catch it autonomously
        r_atk = client.post(f"{base}/api/attack", json={"mode": "JUMP", "magnitude_m": 130.0})
        assert r_atk.status_code == 200
        caught_state = None
        for _ in range(25):
            time.sleep(0.18)
            st = client.get(f"{base}/api/state").json()
            if st["status"]["state"] == "GPS_COMPROMISED":
                caught_state = st
                break
        assert caught_state is not None, "Live engine did not flag JUMP attack!"
        print(
            f"LIVE JUMP CAUGHT -> state={caught_state['status']['state']} | "
            f"error={caught_state['status']['error_m']} m | "
            f"detect_latency={caught_state['status']['detect_latency_s']} s | "
            f"mav_logs={len(caught_state['mavlink_logs'])}"
        )

        # Reset cleanly
        r_rst = client.post(f"{base}/api/control", json={"action": "reset"})
        assert r_rst.status_code == 200
        snap_rst = client.get(f"{base}/api/state").json()
        print(f"RESET OK -> state={snap_rst['status']['state']} | attack={snap_rst['attack_mode']}")

        client.close()
        print("\nPHASE 4 CHECK COMPLETE")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
