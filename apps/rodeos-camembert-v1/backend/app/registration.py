
from __future__ import annotations

from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from .auth import require_api_key
from .ws_unreal import unreal_manager
from .routers.genomes import GenomeCreate, register_genome


router = APIRouter(
    prefix="/api/v1/calibration/registration",
    tags=["Calibration Registration"],
)


# ---------------------------------------------------------
# REQUEST MODEL
# ---------------------------------------------------------

class RegistrationRequest(BaseModel):
    configuration_id: str | None = None
    genome: GenomeCreate
    timeout_seconds: float = Field(
        default=60.0,
        ge=1.0,
        le=300.0,
    )


# ---------------------------------------------------------
# ACK VALIDATION
# ---------------------------------------------------------

def validate_marker_ack(
    response: dict[str, Any],
    configuration_id: str,
    marker_id: str,
    index: int,
) -> None:
    """
    Validate the MARKER_ACK returned by Unreal.

    The WebSocket manager has already correlated the response
    using request_id before returning it here.
    """

    if response.get("event") != "MARKER_ACK":
        raise ValueError(
            f"Unexpected Unreal response event: "
            f"{response.get('event')!r}"
        )

    if not response.get("request_id"):
        raise ValueError("Unreal ACK is missing request_id")

    if response.get("configuration_id") != configuration_id:
        raise ValueError("Configuration ID mismatch in Unreal ACK")

    if response.get("marker_id") != marker_id:
        raise ValueError(
            f"Marker ID mismatch: expected {marker_id}, "
            f"received {response.get('marker_id')!r}"
        )

    if response.get("index") != index:
        raise ValueError(
            f"Marker index mismatch for {marker_id}: "
            f"expected {index}, received {response.get('index')!r}"
        )

    if response.get("success") is not True:
        detail = response.get(
            "detail",
            "Unreal rejected the marker transform",
        )
        raise ValueError(str(detail))


# ---------------------------------------------------------
# REGISTRATION WORKFLOW
# ---------------------------------------------------------

@router.post(
    "",
    dependencies=[Depends(require_api_key)],
)
async def register_calibration_genome(
    request: RegistrationRequest,
):
    """
    Sequential marker registration:

    1. Generate a configuration ID.
    2. Send 33 ADJUST_MARKER_TRANSFORM commands in index order.
    3. Wait for and validate each MARKER_ACK.
    4. Stop immediately on failure.
    5. Register the genome only after all 33 ACKs succeed.
    """

    configuration_id = (
        request.configuration_id or str(uuid4())
    )

    genome_data = request.genome.model_dump(mode="json")
    markers = genome_data["markers"]

    if len(markers) != 33:
        raise HTTPException(
            status_code=422,
            detail="A calibration genome must contain exactly 33 markers.",
        )

    # Sort explicitly by marker ID so Unreal receives indices 0–32.
    markers = sorted(
        markers,
        key=lambda marker: marker["marker_id"],
    )

    acknowledged_markers: list[str] = []

    # -----------------------------------------------------
    # Apply all 33 marker transforms sequentially
    # -----------------------------------------------------

    for expected_index, marker in enumerate(markers):

        marker_id = marker["marker_id"]

        try:
            marker_index = int(marker_id.split("_")[1])
        except (IndexError, ValueError):
            raise HTTPException(
                status_code=422,
                detail=f"Invalid marker ID: {marker_id}",
            )

        if marker_index != expected_index:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Marker ordering or indexing is invalid.",
                    "marker_id": marker_id,
                    "expected_index": expected_index,
                    "actual_index": marker_index,
                },
            )

        command = {
            "command": "ADJUST_MARKER_TRANSFORM",
            "configuration_id": configuration_id,
            "marker_id": marker_id,
            "index": marker_index,
            "location": marker["location"],
            "rotation": marker["rotation"],
        }

        # Send one command and wait for its matching request_id ACK.
        try:
            response = await unreal_manager.request_from_unreal(
                command,
                timeout_seconds=request.timeout_seconds,
            )

        except HTTPException as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={
                    "status": "marker_application_failed",
                    "configuration_id": configuration_id,
                    "failed_marker": marker_id,
                    "index": marker_index,
                    "acknowledged_markers": acknowledged_markers,
                    "genome_registered": False,
                    "reason": exc.detail,
                },
            ) from exc

        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail={
                    "status": "marker_application_failed",
                    "configuration_id": configuration_id,
                    "failed_marker": marker_id,
                    "index": marker_index,
                    "acknowledged_markers": acknowledged_markers,
                    "genome_registered": False,
                    "reason": str(exc),
                },
            ) from exc

        # Validate the response before sending the next marker.
        try:
            validate_marker_ack(
                response=response,
                configuration_id=configuration_id,
                marker_id=marker_id,
                index=marker_index,
            )

        except ValueError as exc:
            raise HTTPException(
                status_code=409,
                detail={
                    "status": "marker_ack_rejected",
                    "configuration_id": configuration_id,
                    "failed_marker": marker_id,
                    "index": marker_index,
                    "acknowledged_markers": acknowledged_markers,
                    "genome_registered": False,
                    "reason": str(exc),
                    "unreal_response": response,
                },
            ) from exc

        acknowledged_markers.append(marker_id)

    # -----------------------------------------------------
    # All 33 markers acknowledged successfully
    # -----------------------------------------------------

    if len(acknowledged_markers) != 33:
        raise HTTPException(
            status_code=409,
            detail="Not all 33 marker transforms were acknowledged.",
        )

    # Register only after all 33 successful acknowledgements.
    try:
        registered_genome = register_genome(request.genome)

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "All Unreal marker transforms succeeded, "
                f"but genome registration failed: {exc}"
            ),
        ) from exc

    return {
        "status": "registered",
        "configuration_id": configuration_id,
        "genome": registered_genome,
        "unreal_configuration_validated": True,
        "acknowledged_marker_count": len(acknowledged_markers),
        "acknowledged_markers": acknowledged_markers,
    }
