
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..auth import require_api_key
from ..services.marker_registration import (
    create_registration_proposal,
    approve_registration,
    reject_registration,
    get_registration,
    get_active_registration,
    list_registrations,
)


router = APIRouter(
    prefix="/api/v1/calibration/marker-registrations",
    tags=["Marker-Bone Registration"],
)


EXPECTED_MARKER_IDS = {
    f"marker_{index:02d}" for index in range(33)
}


class MarkerMapping(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    marker_id: str = Field(
        pattern=r"^marker_(0[0-9]|[12][0-9]|3[0-2])$"
    )
    anatomical_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=120,
    )
    attached_bone: str = Field(min_length=1, max_length=160)
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(min_length=1, max_length=2000)
    alternative_bones: list[str] = Field(default_factory=list)


class RegistrationProposal(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    calibration_id: str = Field(min_length=1, max_length=180)
    source: Literal["qwen"] = "qwen"
    skeleton_bones: list[str] = Field(min_length=1, max_length=300)
    mappings: list[MarkerMapping] = Field(min_length=33, max_length=33)

    @model_validator(mode="after")
    def validate_registration(self):
        marker_ids = [item.marker_id for item in self.mappings]

        if len(set(marker_ids)) != 33:
            raise ValueError("Marker IDs must be unique")

        if set(marker_ids) != EXPECTED_MARKER_IDS:
            raise ValueError(
                "A registration must include marker_00 through marker_32"
            )

        if len(set(self.skeleton_bones)) != len(self.skeleton_bones):
            raise ValueError("Skeleton bone names must be unique")

        if any(not bone for bone in self.skeleton_bones):
            raise ValueError("Skeleton bone names cannot be empty")

        bone_inventory = set(self.skeleton_bones)

        for item in self.mappings:
            if item.attached_bone not in bone_inventory:
                raise ValueError(
                    f"{item.marker_id}: attached bone "
                    f"'{item.attached_bone}' is not in the skeleton inventory"
                )

            if len(set(item.alternative_bones)) != len(
                item.alternative_bones
            ):
                raise ValueError(
                    f"{item.marker_id}: alternative bones must be unique"
                )

            if any(not bone for bone in item.alternative_bones):
                raise ValueError(
                    f"{item.marker_id}: alternative bone names "
                    "cannot be empty"
                )

            invalid_alternatives = (
                set(item.alternative_bones) - bone_inventory
            )

            if invalid_alternatives:
                raise ValueError(
                    f"{item.marker_id}: alternative bones not in "
                    f"skeleton inventory: {sorted(invalid_alternatives)}"
                )

            if item.attached_bone in item.alternative_bones:
                raise ValueError(
                    f"{item.marker_id}: selected bone cannot also be "
                    "listed as an alternative"
                )

        return self


class ApprovalRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    approved_by: str = Field(
        default="local-admin",
        min_length=1,
        max_length=120,
    )


class RejectionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    rejected_by: str = Field(
        default="local-admin",
        min_length=1,
        max_length=120,
    )


@router.post(
    "/proposals",
    dependencies=[Depends(require_api_key)],
)
def post_registration_proposal(request: RegistrationProposal):
    try:
        return create_registration_proposal(
            calibration_id=request.calibration_id,
            skeleton_bones=request.skeleton_bones,
            mappings=[
                item.model_dump()
                for item in request.mappings
            ],
            source=request.source,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not save marker registration proposal: {exc}",
        ) from exc


@router.post(
    "/{registration_id}/approve",
    dependencies=[Depends(require_api_key)],
)
def post_approve_registration(
    registration_id: str,
    request: ApprovalRequest,
):
    try:
        return approve_registration(
            registration_id,
            request.approved_by,
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post(
    "/{registration_id}/reject",
    dependencies=[Depends(require_api_key)],
)
def post_reject_registration(
    registration_id: str,
    request: RejectionRequest,
):
    try:
        return reject_registration(
            registration_id,
            request.rejected_by,
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/{registration_id}")
def get_registration_detail(registration_id: str):
    registration = get_registration(registration_id)

    if registration is None:
        raise HTTPException(404, "Registration not found")

    return registration


@router.get("/active/{calibration_id}")
def get_active_registration_detail(calibration_id: str):
    registration = get_active_registration(calibration_id)

    if registration is None:
        raise HTTPException(
            404,
            "No approved marker registration exists for this calibration",
        )

    return registration


@router.get("/history/{calibration_id}")
def get_registration_history(calibration_id: str):
    return list_registrations(calibration_id)
