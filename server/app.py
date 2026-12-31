"""FastAPI server exposing TrueFix REST controls, static offline UI, and live WebSocket stream."""

from __future__ import annotations

import asyncio
import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from server.engine import TrueFixEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
engine = TrueFixEngine(PROJECT_ROOT)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.start()
    try:
        yield
    finally:
        engine.stop()


app = FastAPI(title="TrueFix GCS", version="1.0.0", lifespan=lifespan)

app.mount("/assets", StaticFiles(directory=str(PROJECT_ROOT / "assets")), name="assets")
app.mount("/web", StaticFiles(directory=str(PROJECT_ROOT / "web")), name="web")


class AttackRequest(BaseModel):
    mode: str
    magnitude_m: float = 120.0
    drift_rate_mps: float = 3.5
    angle_deg: float = 28.0


class WaypointRequest(BaseModel):
    px_x: float
    px_y: float


class GpsDragRequest(BaseModel):
    px_x: float
    px_y: float


class SteerRequest(BaseModel):
    vx_mps: float = 0.0
    vy_mps: float = 0.0


class ControlRequest(BaseModel):
    action: Optional[str] = None
    matcher: Optional[str] = None
    speed_mult: Optional[float] = None
    blur_test: Optional[bool] = None


@app.get("/")
def serve_index():
    return FileResponse(PROJECT_ROOT / "web" / "index.html")


@app.get("/api/meta")
def api_meta():
    return engine.get_meta()


@app.get("/api/state")
def api_state():
    return engine.get_state()


@app.get("/api/benchmarks")
def api_benchmarks():
    return engine.get_benchmarks()


ALLOWED_EVAL_CHARTS = {
    "reliability": "reliability_matrix.png",
    "robustness": "robustness_charts.png",
}


@app.get("/api/eval-chart/{chart_name}")
def api_eval_chart(chart_name: str):
    filename = ALLOWED_EVAL_CHARTS.get(chart_name)
    if filename is None:
        raise HTTPException(status_code=404, detail="Unknown chart.")
    path = PROJECT_ROOT / "eval" / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Chart not generated yet.")
    return FileResponse(path, media_type="image/png")


@app.get("/api/terrain-risk")
def api_terrain_risk():
    return engine.terrain_risk.summary


@app.get("/api/incident/export")
def api_incident_export():
    inc = engine.get_latest_incident()
    if inc is None:
        raise HTTPException(status_code=404, detail="No incident captured yet.")
    filename = f"truefix-incident-{inc['incident_id']}.json"
    return JSONResponse(
        content=inc,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


VALID_CONTROL_ACTIONS = {None, "pause", "resume", "toggle_pause", "patrol", "reset"}


def _ensure_finite(*values: float, label: str = "coordinate") -> None:
    if not all(math.isfinite(float(v)) for v in values):
        raise HTTPException(status_code=400, detail=f"Invalid non-finite {label}.")


@app.post("/api/gps-drag")
def api_gps_drag(req: GpsDragRequest):
    _ensure_finite(req.px_x, req.px_y, label="gps coordinate")
    return engine.set_manual_gps_px(req.px_x, req.px_y)


@app.post("/api/attack")
def api_attack(req: AttackRequest):
    _ensure_finite(req.magnitude_m, req.drift_rate_mps, req.angle_deg, label="attack parameter")
    if req.magnitude_m < 0 or req.drift_rate_mps < 0:
        raise HTTPException(status_code=400, detail="magnitude_m and drift_rate_mps must be non-negative.")
    try:
        return engine.trigger_attack(
            req.mode,
            magnitude_m=req.magnitude_m,
            drift_rate_mps=req.drift_rate_mps,
            angle_deg=req.angle_deg,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/waypoint")
def api_waypoint(req: WaypointRequest):
    _ensure_finite(req.px_x, req.px_y, label="waypoint coordinate")
    return engine.set_waypoint_px(req.px_x, req.px_y)


@app.post("/api/steer")
def api_steer(req: SteerRequest):
    _ensure_finite(req.vx_mps, req.vy_mps, label="velocity")
    return engine.set_steer(req.vx_mps, req.vy_mps)


@app.post("/api/control")
def api_control(req: ControlRequest):
    if req.action not in VALID_CONTROL_ACTIONS:
        raise HTTPException(status_code=400, detail=f"Unknown control action: {req.action}")
    if req.speed_mult is not None:
        _ensure_finite(req.speed_mult, label="speed_mult")
    try:
        return engine.set_control(
            action=req.action,
            matcher=req.matcher,
            speed_mult=req.speed_mult,
            blur_test=req.blur_test,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.websocket("/ws")
async def ws_stream(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            snapshot = engine.get_state()
            await websocket.send_json(snapshot)
            await asyncio.sleep(0.12)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
