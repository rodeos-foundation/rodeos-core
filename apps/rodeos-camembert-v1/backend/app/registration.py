
from __future__ import annotations

import math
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
# REQUEST MODELS
# ---------------------------------------------------------

class RegistrationRequest(BaseModel):
    configuration_id: str | None = None
    genome: GenomeCreate
    timeout_seconds: float = Field(default=60.0, ge=1.0, le=300.0)


# ---------------------------------------------------------
# CONFIGURATION VALIDATION
# ---------------------------------------------------------

def _compare_values(
    expected: Any,
    actual: Any,
    path: str = "markers",
    tolerance: float = 0.0001,
) -> None:
    """
    Compare the requested marker configuration with the
    configuration actually implemented by Unreal.

    Numeric transform values are compared using a tolerance.
    """

    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise ValueError(f"{path}: expected an object")

        for key, expected_value in expected.items():
            if key not in actual:
                raise ValueError(f"{path}.{key}: missing from Unreal report")

            _compare_values(
                expected_value,
                actual[key],
                f"{path}.{key}",
                tolerance,
            )

        return

    if isinstance(expected, list):
        if not isinstance(actual, list):
            raise ValueError(f"{path}: expected an array")

        if len(expected) != len(actual):
            raise ValueError(
                f"{path}: expected {len(expected)} items, "
                f"received {len(actual)}"
            )

        for index, (expected_item, actual_item) in enumerate(
            zip(expected, actual)
        ):
            _compare_values(
                expected_item,
                actual_item,
                f"{path}[{index}]",
                tolerance,
            )

        return

    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            raise ValueError(f"{path}: expected a numeric value")

        if not math.isclose(
            float(expected),
            float(actual),
            rel_tol=0.0,
            abs_tol=tolerance,
        ):
            raise ValueError(
                f"{path}: expected {expected}, received {actual}"
            )

        return

    if expected != actual:
        raise ValueError(
            f"{path}: expected {expected!r}, received {actual!r}"
        )


def validate_configuration_report(
    expected_markers: list[dict[str, Any]],
    report: dict[str, Any],
    configuration_id: str,
) -> None:

    if report.get("command") != "MARKER_CONFIGURATION_REPORT":
        raise ValueError("Unexpected Unreal response command")

    if report.get("configuration_id") != configuration_id:
        raise ValueError("Configuration ID mismatch")

    if report.get("success") is not True:
        raise ValueError(
            report.get("detail", "Unreal rejected the configuration")
        )

    actual_markers = report.get("markers")

    if not isinstance(actual_markers, list):
        raise ValueError("Unreal report does not contain a markers array")

    if len(expected_markers) != 33:
        raise ValueError(
            f"Expected exactly 33 configured markers; "
            f"received {len(expected_markers)}"
        )

    if len(actual_markers) != 33:
        raise ValueError(
            f"Unreal reported {len(actual_markers)} markers; expected 33"
        )

    try:
        _compare_values(expected_markers, actual_markers)
    except ValueError as exc:
        raise ValueError(f"Configuration validation failed: {exc}") from exc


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
    Two-phase genome registration:

    1. Send the requested marker configuration to Unreal.
    2. Wait for Unreal's implementation report.
    3. Validate the reported configuration.
    4. Register the genome only after successful validation.
    """

    configuration_id = request.configuration_id or str(uuid4())

    genome_data = request.genome.model_dump(mode="json")

    expected_markers = genome_data.get("markers", [])

    if len(expected_markers) != 33:
        raise HTTPException(
            status_code=422,
            detail="A calibration genome must contain exactly 33 markers.",
        )

    command = {
        "command": "APPLY_MARKER_CONFIGURATION",
        "configuration_id": configuration_id,
        "data": {
            "calibration_id": genome_data["calibration_id"],
            "generation": genome_data["generation"],
            "population_index": genome_data["population_index"],
            "parent_ids": genome_data.get("parent_ids", []),
            "markers": expected_markers,
        },
    }

    try:
        report = await unreal_manager.request_from_unreal(
            command,
            timeout_seconds=request.timeout_seconds,
        )

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Unreal configuration request failed: {exc}",
        ) from exc

    try:
        validate_configuration_report(
            expected_markers=expected_markers,
            report=report,
            configuration_id=configuration_id,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "status": "configuration_rejected",
                "configuration_id": configuration_id,
                "reason": str(exc),
                "genome_registered": False,
            },
        ) from exc

    # Registration happens only after Unreal's report
    # has passed validation.

    try:
        registered_genome = register_genome(request.genome)

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Validated configuration could not be registered: {exc}",
        ) from exc

    return {
        "status": "registered",
        "configuration_id": configuration_id,
        "genome": registered_genome,
        "unreal_configuration_validated": True,
    }
