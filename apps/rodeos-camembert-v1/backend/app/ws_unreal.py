
import asyncio
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel


router = APIRouter()


class UnrealCommandPayload(BaseModel):
    command: str
    message: str | None = None
    marker_id: str | None = None
    position: list[float] | None = None
    data: dict[str, Any] | None = None


class UnrealSocketManager:
    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()

        async with self._lock:
            self._connections.add(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._connections.discard(websocket)

    async def broadcast_json(self, payload: dict[str, Any]) -> int:
        async with self._lock:
            targets = list(self._connections)

        stale: list[WebSocket] = []
        sent = 0

        for ws in targets:
            try:
                await ws.send_json(payload)
                sent += 1
            except Exception:
                stale.append(ws)

        if stale:
            async with self._lock:
                for ws in stale:
                    self._connections.discard(ws)

        return sent


unreal_ws_manager = UnrealSocketManager()


@router.websocket("/ws/unreal")
async def websocket_unreal_endpoint(websocket: WebSocket) -> None:
    await unreal_ws_manager.connect(websocket)

    try:
        await websocket.send_json({
            "command": "CONNECTED",
            "message": "RODEOS: Calibration WebSocket connected.",
        })

        while True:
            incoming_text = await websocket.receive_text()
            print(f"[RODEOS <- UNREAL]: {incoming_text}", flush=True)

    except WebSocketDisconnect:
        pass

    finally:
        await unreal_ws_manager.disconnect(websocket)


@router.post("/api/v1/unreal/send")
async def push_command_to_unreal(
    payload: UnrealCommandPayload,
) -> dict[str, Any]:

    message = payload.model_dump()

    delivered_count = await unreal_ws_manager.broadcast_json(message)

    print(
        f"[RODEOS -> UNREAL]: {message} | "
        f"Clients notified: {delivered_count}",
        flush=True,
    )

    return {
        "ok": True,
        "clients_notified": delivered_count,
        "payload": message,
    }
