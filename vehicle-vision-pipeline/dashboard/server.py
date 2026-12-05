"""Dashboard backend (FastAPI).

  POST /api/metrics   <- pipeline pushes JSON metrics (~2 Hz)
  POST /api/frame     <- pipeline pushes annotated JPEG frames (~10 Hz)
  WS   /ws            -> browsers receive every metrics update in real time
  GET  /video_feed    -> MJPEG stream of the annotated video
  GET  /api/metrics   -> latest metrics (handy for curl / debugging)
  GET  /healthz       -> liveness probe
  GET  /              -> the dashboard page

Run:  uvicorn dashboard.server:app --host 0.0.0.0 --port 8000
"""
import asyncio
import json
from pathlib import Path
from typing import Optional, Set

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="Vehicle Analytics Dashboard")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class State:
    metrics: Optional[dict] = None
    frame: Optional[bytes] = None
    frame_seq: int = 0
    clients: Set[WebSocket] = set()


state = State()


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


@app.get("/healthz")
async def healthz():
    return {"status": "ok", "has_metrics": state.metrics is not None}


@app.get("/api/metrics")
async def get_metrics():
    return JSONResponse(state.metrics or {})


@app.post("/api/metrics")
async def post_metrics(request: Request):
    state.metrics = await request.json()
    message = json.dumps(state.metrics)
    dead = []
    for ws in list(state.clients):
        try:
            await ws.send_text(message)
        except Exception:
            dead.append(ws)
    for ws in dead:
        state.clients.discard(ws)
    return {"ok": True}


@app.post("/api/frame")
async def post_frame(request: Request):
    state.frame = await request.body()
    state.frame_seq += 1
    return {"ok": True}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    state.clients.add(ws)
    try:
        if state.metrics:                              # send current state immediately
            await ws.send_text(json.dumps(state.metrics))
        while True:
            await ws.receive_text()                    # keep the socket open
    except WebSocketDisconnect:
        pass
    finally:
        state.clients.discard(ws)


async def mjpeg_frames():
    last = -1
    while True:
        if state.frame is not None and state.frame_seq != last:
            last = state.frame_seq
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n"
                   b"Content-Length: " + str(len(state.frame)).encode() + b"\r\n\r\n"
                   + state.frame + b"\r\n")
        await asyncio.sleep(0.03)


@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(mjpeg_frames(),
                             media_type="multipart/x-mixed-replace; boundary=frame")
