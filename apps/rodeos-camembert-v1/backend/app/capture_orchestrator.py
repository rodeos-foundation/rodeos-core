
import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from .auth import require_api_key
from .ws_unreal import unreal_manager
from .routers.genomes import (
    REQUIRED_VIEWS,
    database_connection,
    get_genome_row,
    get_capture_rows,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/calibration",
    tags=["Calibration Capture"],
)


# ---------------------------------------------------------------------
# Request model
# ---------------------------------------------------------------------

class CaptureSessionRequest(BaseModel):
    iteration: int = Field(default=0, ge=0)

    timeout_seconds: float = Field(
        default=120.0,
        ge=5.0,
        le=600.0,
    )


# ---------------------------------------------------------------------
# Capture session
# ---------------------------------------------------------------------

@router.post(
    "/genomes/{genome_id}/capture-session",
    dependencies=[Depends(require_api_key)],
)
async def start_capture_session(
    genome_id: str,
    request: CaptureSessionRequest,
):
    """
    Capture all five calibration views for one registered genome.

    A view is considered complete only after:
      1. Unreal sends CAPTURE_COMPLETED.
      2. The image has been uploaded to RodeOS.
      3. RodeOS has registered the image in genome_captures.
    """

    # -------------------------------------------------------------
    # Load and validate genome
    # -------------------------------------------------------------

    with database_connection() as db:
        genome = get_genome_row(db, genome_id)

        if genome is None:
            raise HTTPException(
                status_code=404,
                detail=f"Genome not found: {genome_id}",
            )

        if genome["status"] == "evaluated":
            raise HTTPException(
                status_code=409,
                detail="This genome has already been evaluated.",
            )

        existing_captures = get_capture_rows(db, genome_id)

        existing_views = {
            capture["view"]
            for capture in existing_captures
        }

        calibration_id = genome["calibration_id"]
        generation = genome["generation"]
        population_index = genome["population_index"]

    # -------------------------------------------------------------
    # Check for missing views
    # -------------------------------------------------------------

    missing_views = [
        view
        for view in REQUIRED_VIEWS
        if view not in existing_views
    ]

    if not missing_views:
        return {
            "ok": True,
            "genome_id": genome_id,
            "status": "already_complete",
            "captured_views": list(REQUIRED_VIEWS),
            "message": "All five captures already exist.",
        }

    # -------------------------------------------------------------
    # Capture each missing view
    # -------------------------------------------------------------

    capture_results = []

    for view in missing_views:

        capture_id = str(uuid.uuid4())

        command = {
            "command": "TAKE_CAPTURE",
            "capture_id": capture_id,
            "genome_id": genome_id,
            "calibration_id": calibration_id,
            "generation": generation,
            "population_index": population_index,
            "iteration": request.iteration,
            "view": view,
            "filename": f"{genome_id}_{view}.png",
        }

        logger.info(
            "Requesting capture: genome=%s view=%s capture_id=%s",
            genome_id,
            view,
            capture_id,
        )

        # ---------------------------------------------------------
        # Send command and wait for Unreal's completion event
        # ---------------------------------------------------------

        response = await unreal_manager.request_capture(
            payload=command,
            capture_id=capture_id,
            timeout_seconds=request.timeout_seconds,
        )

        # ---------------------------------------------------------
        # Validate Unreal completion response
        # ---------------------------------------------------------

        if response.get("success") is not True:
            raise HTTPException(
                status_code=502,
                detail={
                    "message": "Unreal reported that the capture failed.",
                    "genome_id": genome_id,
                    "view": view,
                    "unreal_response": response,
                },
            )

        if response.get("view") != view:
            raise HTTPException(
                status_code=502,
                detail={
                    "message": "Unreal completed a different view.",
                    "expected_view": view,
                    "unreal_response": response,
                },
            )

        if response.get("capture_id") != capture_id:
            raise HTTPException(
                status_code=502,
                detail={
                    "message": "Unreal returned a mismatched capture ID.",
                    "expected_capture_id": capture_id,
                    "unreal_response": response,
                },
            )

        # ---------------------------------------------------------
        # Verify that RodeOS has received and registered the image
        # ---------------------------------------------------------

        with database_connection() as db:
            capture_rows = get_capture_rows(db, genome_id)

            registered_capture = next(
                (
                    capture
                    for capture in capture_rows
                    if (
                        capture["view"] == view
                        and capture["capture_id"] == capture_id
                    )
                ),
                None,
            )

        if registered_capture is None:
            raise HTTPException(
                status_code=409,
                detail={
                    "message": (
                        "Unreal reported capture completion, "
                        "but RodeOS has not registered the uploaded image."
                    ),
                    "genome_id": genome_id,
                    "view": view,
                    "capture_id": capture_id,
                },
            )

        capture_results.append({
            "view": view,
            "capture_id": capture_id,
            "uploaded": True,
            "registered": True,
        })

        logger.info(
            "Capture verified: genome=%s view=%s",
            genome_id,
            view,
        )

    # -------------------------------------------------------------
    # Final status
    # -------------------------------------------------------------

    with database_connection() as db:
        final_captures = get_capture_rows(db, genome_id)

        captured_views = sorted({
            capture["view"]
            for capture in final_captures
        })

        final_genome = get_genome_row(db, genome_id)
        final_status = final_genome["status"]

    all_views_present = all(
        view in captured_views
        for view in REQUIRED_VIEWS
    )

    if not all_views_present:
        raise HTTPException(
            status_code=409,
            detail={
                "message": "Capture session ended without all five views.",
                "captured_views": captured_views,
                "required_views": list(REQUIRED_VIEWS),
            },
        )

    return {
        "ok": True,
        "genome_id": genome_id,
        "status": final_status,
        "capture_session_complete": True,
        "captured_views": captured_views,
        "capture_results": capture_results,
    }
