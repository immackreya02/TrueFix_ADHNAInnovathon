"""FastAPI server exposing TrueFix REST controls, static offline UI, and live WebSocket stream."""

from __future__ import annotations

import asyncio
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


@app.post("/api/gps-drag")
def api_gps_drag(req: GpsDragRequest):
    return engine.set_manual_gps_px(req.px_x, req.px_y)


@app.post("/api/attack")
def api_attack(req: AttackRequest):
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
    return engine.set_waypoint_px(req.px_x, req.px_y)


@app.post("/api/steer")
def api_steer(req: SteerRequest):
    return engine.set_steer(req.vx_mps, req.vy_mps)


@app.post("/api/control")
def api_control(req: ControlRequest):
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
