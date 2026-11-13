"""Serveur FastAPI : WebSocket /ws/live + API REST de configuration + frontend.

Messages WebSocket serveur -> client (JSON) :
    {"type": "frame", "seq": 812, "overlay": true, "image": "<jpeg base64>"}
    {"type": "state", "seq": 41, "state": {...vision, gto, config...}}
    {"type": "stats", "stats": {...}}
Messages client -> serveur :
    {"overlay": true}                 bascule le calque de detection
    {"config": {...patch partiel}}    meme effet que POST /api/config
"""
import asyncio
import json
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .gto_engine.ranges import POSITIONS
from .vision.screen_capture import is_minimized, list_monitors, list_windows

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
TICK = 1 / 60.0


class Region(BaseModel):
    left: int
    top: int
    width: int = Field(gt=10)
    height: int = Field(gt=10)


class CapturePatch(BaseModel):
    mode: Optional[Literal["monitor", "region", "window", "image"]] = None
    monitor: Optional[int] = Field(None, ge=0)
    region: Optional[Region] = None
    window_title: Optional[str] = None
    image_path: Optional[str] = None


class ConfigPatch(BaseModel):
    capture: Optional[CapturePatch] = None
    capture_fps: Optional[float] = Field(None, ge=1, le=60)
    analysis_hz: Optional[float] = Field(None, ge=0.2, le=10)
    diff_threshold: Optional[float] = Field(None, ge=0)
    idle_refresh_s: Optional[float] = Field(None, ge=0)
    stream_width: Optional[int] = Field(None, ge=320, le=3840)
    jpeg_quality: Optional[int] = Field(None, ge=20, le=95)
    smoothing: Optional[int] = Field(None, ge=1, le=7)
    table_size: Optional[Literal[6, 8]] = None
    hero_position: Optional[str] = None
    auto_position: Optional[bool] = None
    save_captures: Optional[bool] = None
    save_mode: Optional[Literal["street", "action"]] = None
    save_dir: Optional[str] = None
    scenario: Optional[Literal["auto", "RFI", "vs_open", "vs_3bet"]] = None
    opener: Optional[str] = None
    facing_bet_bb: Optional[float] = Field(None, ge=0)
    big_blind: Optional[float] = Field(None, gt=0)
    stack_bb: Optional[float] = Field(None, gt=0)
    mc_iterations: Optional[int] = Field(None, ge=500, le=50000)
    live_decision: Optional[bool] = None
    auto_tracking: Optional[bool] = None
    auto_bb: Optional[bool] = None


def _clean_patch(engine, data):
    patch = ConfigPatch.model_validate(data).model_dump(exclude_none=True)
    cur = engine.get_config()
    size = patch.get("table_size", cur["table_size"])
    for k in ("hero_position", "opener"):
        if k in patch and patch[k] not in POSITIONS[size]:
            raise HTTPException(422, f"{k} invalide pour {size}-max : {POSITIONS[size]}")
    # Une position qui n'existe pas dans le nouveau format est ramenee au BTN.
    if "table_size" in patch:
        for k in ("hero_position", "opener"):
            if patch.get(k, cur[k]) not in POSITIONS[size]:
                patch[k] = "BTN" if k == "hero_position" else "CO"
    cap = patch.get("capture")
    if cap and cap.get("mode") == "region" and not (cap.get("region") or cur["capture"]["region"]):
        raise HTTPException(422, "mode region : fournir capture.region")
    return patch


def create_app(engine):
    app = FastAPI(title="OpenGTO-Hero", version="1.0")

    # ------------------------------------------------------------ REST
    @app.get("/api/config")
    def get_config():
        return {"config": engine.get_config(), "positions": POSITIONS,
                "monitors": list_monitors(),
                "tesseract": engine.extractor.tesseract_available()}

    @app.post("/api/config")
    def post_config(data: dict):
        try:
            patch = _clean_patch(engine, data)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(422, str(e))
        return {"config": engine.update_config(patch)}

    @app.post("/api/config/region")
    def set_region(region: Region):
        """Raccourci : capture d'une region (coordonnees ecran absolues)."""
        return {"config": engine.update_config(
            {"capture": {"mode": "region", "region": region.model_dump()}})}

    @app.get("/api/monitors")
    def monitors():
        return list_monitors()

    @app.get("/api/windows")
    def windows():
        return [{"hwnd": h, "title": t, "minimized": is_minimized(h)} for h, t in list_windows()]

    @app.post("/api/snapshot")
    def snapshot():
        """Bouton "Capture" : enregistre l'image courante dans le dossier des captures."""
        name = engine.snapshot_now()
        if not name:
            raise HTTPException(409, "aucune image a enregistrer (capture inactive ou limite atteinte)")
        return {"file": name, "folder": engine.get_config()["save_dir"],
                "saved": engine.get_stats()["saved"]}

    @app.get("/api/state")
    def state():
        _, _, seq, st = engine.snapshot()
        return {"seq": seq, "state": st, "stats": engine.get_stats()}

    # ------------------------------------------------------------ WebSocket
    @app.websocket("/ws/live")
    async def ws_live(ws: WebSocket):
        await ws.accept()
        prefs = {"overlay": False}
        last_frame = last_state = -1
        last_stats = 0.0
        loop = asyncio.get_running_loop()

        async def receiver():
            while True:
                msg = json.loads(await ws.receive_text())
                if "overlay" in msg:
                    new = bool(msg["overlay"])
                    if new != prefs["overlay"]:
                        engine.overlay_clients += 1 if new else -1
                        prefs["overlay"] = new
                if "config" in msg:
                    try:
                        engine.update_config(_clean_patch(engine, msg["config"]))
                    except Exception as e:
                        detail = getattr(e, "detail", str(e))
                        await ws.send_text(json.dumps({"type": "error", "error": detail}))

        recv_task = asyncio.create_task(receiver())
        try:
            while not recv_task.done():
                fseq, img, sseq, st = engine.snapshot(prefs["overlay"])
                if sseq != last_state:
                    await ws.send_text(json.dumps({"type": "state", "seq": sseq, "state": st}))
                    last_state = sseq
                if img and fseq != last_frame:
                    await ws.send_text(json.dumps({"type": "frame", "seq": fseq,
                                                   "overlay": prefs["overlay"], "image": img}))
                    last_frame = fseq
                now = loop.time()
                if now - last_stats > 1.0:
                    await ws.send_text(json.dumps({"type": "stats", "stats": engine.get_stats()}))
                    last_stats = now
                await asyncio.sleep(TICK)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            recv_task.cancel()
            if prefs["overlay"]:
                engine.overlay_clients -= 1

    # ------------------------------------------------------------ frontend
    @app.get("/")
    def index():
        return FileResponse(FRONTEND / "index.html")

    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
    return app
