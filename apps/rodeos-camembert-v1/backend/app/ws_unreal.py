
import asyncio
import json
import logging
import uuid
from typing import Any, Literal

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    WebSocket,
    WebSocketDisconnect,
)
from pydantic import BaseModel, Field

from .auth import require_api_key

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------

class UnrealCommandPayload(BaseModel):
    command: str
    message: str | None = None
    marker_id: str | None = None
    position: dict[str, float] | None = None
    data: dict[str, Any] | None = None


class CalibrationViewRequest(BaseModel):
    view: Literal["front", "back", "left", "right", "top"]
    run_id: str
    iteration: int
    timeout_seconds: float = Field(
        default=30.0,
        ge=1.0,
        le=120.0,
    )


# ---------------------------------------------------------------------
# Unreal WebSocket manager
# ---------------------------------------------------------------------

class UnrealSocketManager:

    def __init__(self):
        self.connections: set[WebSocket] = set()
        self.lock = asyncio.Lock()

        # Ordinary request/response commands, correlated by request_id.
        self.pending: dict[str, asyncio.Future] = {}

        # Capture operations, correlated by capture_id.
        self.capture_waiters: dict[str, asyncio.Future] = {}

    # -----------------------------------------------------------------
    # Connection management
    # -----------------------------------------------------------------

    async def connect(self, websocket: WebSocket):
        await websocket.accept()

        async with self.lock:
            self.connections.add(websocket)

        logger.info("Unreal WebSocket connected.")

    async def disconnect(self, websocket: WebSocket):
        async with self.lock:
            self.connections.discard(websocket)

            # The current manager does not associate individual pending
            # requests with a particular socket. Therefore, disconnecting
            # a socket fails all outstanding requests and captures.
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(
                        ConnectionError(
                            "Unreal WebSocket disconnected."
                        )
                    )

            for future in self.capture_waiters.values():
                if not future.done():
                    future.set_exception(
                        ConnectionError(
                            "Unreal WebSocket disconnected during capture."
                        )
                    )

        logger.warning("Unreal WebSocket disconnected.")

    # -----------------------------------------------------------------
    # Outgoing messages
    # -----------------------------------------------------------------

    async def broadcast_json(self, payload: dict):
        async with self.lock:
            connections = list(self.connections)

        disconnected = []

        for websocket in connections:
            try:
                await websocket.send_json(payload)

            except Exception:
                logger.exception(
                    "Failed to send command to Unreal."
                )
                disconnected.append(websocket)

        if disconnected:
            async with self.lock:
                for websocket in disconnected:
                    self.connections.discard(websocket)

                # Fail outstanding operations because a client may have
                # disconnected while a request or capture was pending.
                for future in self.pending.values():
                    if not future.done():
                        future.set_exception(
                            ConnectionError(
                                "Unreal WebSocket send failed."
                            )
                        )

                for future in self.capture_waiters.values():
                    if not future.done():
                        future.set_exception(
                            ConnectionError(
                                "Unreal WebSocket send failed during capture."
                            )
                        )

        return len(connections) - len(disconnected)

    # -----------------------------------------------------------------
    # Incoming messages
    # -----------------------------------------------------------------

    async def handle_message(self, message: dict):
        """
        Process messages received from Unreal.

        Supported response mechanisms:

        1. Ordinary responses:
           {
               "request_id": "...",
               "command": "...",
               ...
           }

        2. Capture completion events:
           {
               "event": "CAPTURE_COMPLETED",
               "capture_id": "...",
               "view": "front",
               "success": true
           }
        """

        # -------------------------------------------------------------
        # Capture completion event
        # -------------------------------------------------------------

        event = message.get("event")

        if event == "CAPTURE_COMPLETED":

            capture_id = message.get("capture_id")

            if not capture_id:
                logger.warning(
                    "CAPTURE_COMPLETED received without capture_id: %s",
                    message,
                )
                return

            future = self.capture_waiters.get(capture_id)

            if future is None:
                logger.warning(
                    "Received completion for unknown capture_id: %s",
                    capture_id,
                )
                return

            if not future.done():
                future.set_result(message)

                logger.info(
                    "Capture completed: capture_id=%s view=%s success=%s",
                    capture_id,
                    message.get("view"),
                    message.get("success"),
                )

            return

        # -------------------------------------------------------------
        # Ordinary request/response correlation
        # -------------------------------------------------------------

        request_id = message.get("request_id")

        if request_id:
            future = self.pending.get(request_id)

            if future is not None and not future.done():
                future.set_result(message)

                logger.info(
                    "Unreal response received: request_id=%s command=%s",
                    request_id,
                    message.get("command"),
                )

                return

        logger.info(
            "Message received from Unreal: %s",
            message,
        )

    # -----------------------------------------------------------------
    # Ordinary request/response
    # -----------------------------------------------------------------

    async def request(
        self,
        websocket: WebSocket,
        payload: dict,
        timeout_seconds: float = 30.0,
    ) -> dict:

        request_id = str(uuid.uuid4())

        # Avoid modifying the caller's original dictionary.
        outgoing_payload = dict(payload)
        outgoing_payload["request_id"] = request_id

        loop = asyncio.get_running_loop()
        future = loop.create_future()

        self.pending[request_id] = future

        try:
            await websocket.send_json(outgoing_payload)

            response = await asyncio.wait_for(
                future,
                timeout=timeout_seconds,
            )

            return response

        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504,
                detail=(
                    f"Unreal did not acknowledge "
                    f"command '{outgoing_payload.get('command')}' "
                    f"within {timeout_seconds} seconds."
                ),
            )

        except ConnectionError as exc:
            raise HTTPException(
                status_code=503,
                detail=str(exc),
            )

        except Exception:
            logger.exception("Unreal request failed.")
            raise

        finally:
            self.pending.pop(request_id, None)

    async def request_from_unreal(
        self,
        payload: dict,
        timeout_seconds: float = 30.0,
    ) -> dict:

        async with self.lock:
            connections = list(self.connections)

        if not connections:
            raise HTTPException(
                status_code=503,
                detail="No Unreal WebSocket client is connected.",
            )

        websocket = connections[0]

        return await self.request(
            websocket,
            payload,
            timeout_seconds,
        )

    # -----------------------------------------------------------------
    # Capture request / completion event
    # -----------------------------------------------------------------

    async def request_capture(
        self,
        payload: dict,
        capture_id: str,
        timeout_seconds: float = 120.0,
    ) -> dict:
        """
        Send a capture command to Unreal and wait for its
        CAPTURE_COMPLETED event.

        The capture waiter is registered before the command is sent,
        preventing a fast Unreal response from being missed.

        Expected Unreal completion event:

        {
            "event": "CAPTURE_COMPLETED",
            "capture_id": "<same capture ID>",
            "view": "front",
            "success": true
        }
        """

        if not capture_id:
            raise HTTPException(
                status_code=400,
                detail="capture_id is required.",
            )

        if capture_id in self.capture_waiters:
            raise HTTPException(
                status_code=409,
                detail=f"Capture already pending: {capture_id}",
            )

        async with self.lock:
            connections = list(self.connections)

        if not connections:
            raise HTTPException(
                status_code=503,
                detail="No Unreal WebSocket client is connected.",
            )

        websocket = connections[0]

        loop = asyncio.get_running_loop()
        future = loop.create_future()

        # Register before sending the command.
        self.capture_waiters[capture_id] = future

        outgoing_payload = dict(payload)
        outgoing_payload["capture_id"] = capture_id

        try:
            await websocket.send_json(outgoing_payload)

            logger.info(
                "Capture command sent: capture_id=%s command=%s",
                capture_id,
                outgoing_payload.get("command"),
            )

            response = await asyncio.wait_for(
                future,
                timeout=timeout_seconds,
            )

            # Confirm the response belongs to this capture.
            if response.get("capture_id") != capture_id:
                raise HTTPException(
                    status_code=502,
                    detail={
                        "message": "Unreal returned a mismatched capture_id.",
                        "expected_capture_id": capture_id,
                        "unreal_response": response,
                    },
                )

            return response

        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504,
                detail=(
                    f"Unreal did not complete capture "
                    f"'{capture_id}' within "
                    f"{timeout_seconds} seconds."
                ),
            )

        except ConnectionError as exc:
            raise HTTPException(
                status_code=503,
                detail=str(exc),
            )

        except HTTPException:
            raise

        except Exception:
            logger.exception(
                "Unreal capture request failed: capture_id=%s",
                capture_id,
            )
            raise

        finally:
            self.capture_waiters.pop(capture_id, None)


# ---------------------------------------------------------------------
# Shared Unreal manager
# ---------------------------------------------------------------------

unreal_manager = UnrealSocketManager()


# ---------------------------------------------------------------------
# WebSocket endpoint: Unreal -> RodeOS
# ---------------------------------------------------------------------

@router.websocket("/ws/unreal")
async def unreal_websocket(websocket: WebSocket):

    await unreal_manager.connect(websocket)

    try:
        await websocket.send_json({
            "command": "CONNECTED",
            "message": "RodeOS calibration WebSocket connected.",
        })

        while True:

            raw_message = await websocket.receive_text()

            try:
                message = json.loads(raw_message)

            except json.JSONDecodeError:
                logger.warning(
                    "Invalid JSON received from Unreal: %s",
                    raw_message,
                )
                continue

            if not isinstance(message, dict):
                logger.warning(
                    "Unexpected Unreal message format: %s",
                    message,
                )
                continue

            await unreal_manager.handle_message(message)

    except WebSocketDisconnect:
        logger.info(
            "Unreal WebSocket disconnected normally."
        )

    except Exception:
        logger.exception(
            "Unreal WebSocket error."
        )

    finally:
        await unreal_manager.disconnect(websocket)


# ---------------------------------------------------------------------
# Generic command endpoint: RodeOS -> Unreal
# ---------------------------------------------------------------------

@router.post(
    "/api/v1/unreal/send",
    dependencies=[Depends(require_api_key)],
)
async def send_unreal_command(payload: UnrealCommandPayload):

    message = payload.model_dump(exclude_none=True)

    clients_notified = await unreal_manager.broadcast_json(message)

    if clients_notified == 0:
        raise HTTPException(
            status_code=503,
            detail="No Unreal WebSocket client is connected.",
        )

    return {
        "ok": True,
        "clients_notified": clients_notified,
        "payload": message,
    }


# ---------------------------------------------------------------------
# Calibration: request a rat viewpoint
# ---------------------------------------------------------------------

@router.post(
    "/api/v1/calibration/unreal/set-view",
    dependencies=[Depends(require_api_key)],
)
async def set_calibration_view(request: CalibrationViewRequest):
    """
    Ask Unreal to rotate the rat to a named calibration viewpoint.

    Unreal is responsible for mapping the view name to its existing
    Calibration Change Position function.

    Expected Unreal acknowledgement:

    {
        "request_id": "<same request ID>",
        "command": "CALIBRATION_VIEW_SET",
        "success": true,
        "view": "front"
    }
    """

    command = {
        "command": "SET_CALIBRATION_VIEW",
        "run_id": request.run_id,
        "iteration": request.iteration,
        "view": request.view,
    }

    response = await unreal_manager.request_from_unreal(
        command,
        timeout_seconds=request.timeout_seconds,
    )

    if response.get("command") != "CALIBRATION_VIEW_SET":
        raise HTTPException(
            status_code=502,
            detail={
                "message": "Unexpected response from Unreal.",
                "unreal_response": response,
            },
        )

    if response.get("success") is not True:
        raise HTTPException(
            status_code=502,
            detail={
                "message": "Unreal failed to change the calibration view.",
                "unreal_response": response,
            },
        )

    if response.get("view") != request.view:
        raise HTTPException(
            status_code=502,
            detail={
                "message": "Unreal acknowledged a different viewpoint.",
                "requested_view": request.view,
                "unreal_response": response,
            },
        )

    return {
        "ok": True,
        "run_id": request.run_id,
        "iteration": request.iteration,
        "view": request.view,
        "unreal_response": response,
    }


# ---------------------------------------------------------------------
# Calibration: connection status
# ---------------------------------------------------------------------

@router.get(
    "/api/v1/calibration/unreal/connection"
)
async def unreal_connection_status():

    async with unreal_manager.lock:
        connected_clients = len(unreal_manager.connections)

    return {
        "connected": connected_clients > 0,
        "connected_clients": connected_clients,
        "pending_requests": len(unreal_manager.pending),
        "pending_captures": len(unreal_manager.capture_waiters),
    }
