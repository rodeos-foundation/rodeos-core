
from __future__ import annotations

import json
import sqlite3
import uuid

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError, model_validator

from ..auth import require_api_key
from ..security.audit import write_audit


router = APIRouter(
    prefix="/api/v1/calibration/genomes",
    tags=["Calibration Genomes"],
)


# ---------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------

BACKEND_DIR = Path(__file__).resolve().parents[2]

GENOME_DATA_DIR = (
    BACKEND_DIR / "data" / "calibration" / "genomes"
)

CAPTURE_DIR = GENOME_DATA_DIR / "captures"

DATABASE_PATH = GENOME_DATA_DIR / "genomes.sqlite3"

REQUIRED_VIEWS = (
    "front",
    "back",
    "left",
    "right",
    "top",
)

EXPECTED_MARKER_IDS = {
    f"marker_{index:02d}"
    for index in range(33)
}

MAX_CAPTURE_BYTES = 50 * 1024 * 1024

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_directories() -> None:
    GENOME_DATA_DIR.mkdir(parents=True, exist_ok=True)
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------

@contextmanager
def database_connection():
    ensure_directories()

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30,
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_genome_tables() -> None:
    ensure_directories()

    with database_connection() as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS genomes (
                genome_id TEXT PRIMARY KEY,
                calibration_id TEXT NOT NULL,
                generation INTEGER NOT NULL,
                population_index INTEGER NOT NULL,
                parent_ids_json TEXT NOT NULL,
                markers_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'awaiting_captures',
                evaluation_json TEXT,
                created_at TEXT NOT NULL,
                evaluated_at TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_genomes_calibration
            ON genomes(calibration_id);

            CREATE INDEX IF NOT EXISTS idx_genomes_generation
            ON genomes(calibration_id, generation);

            CREATE TABLE IF NOT EXISTS genome_captures (
                capture_id TEXT PRIMARY KEY,
                genome_id TEXT NOT NULL,
                view TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                image_path TEXT NOT NULL,
                created_at TEXT NOT NULL,

                FOREIGN KEY(genome_id)
                    REFERENCES genomes(genome_id)
                    ON DELETE CASCADE,

                UNIQUE(genome_id, view)
            );
            """
        )


# ---------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------

class MarkerTransform(BaseModel):
    marker_id: str

    attached_bone: str | None = None

    coordinate_space: Literal[
        "bone_local",
        "world",
    ] = "bone_local"

    location: dict[str, float]

    rotation: dict[str, float]


    @model_validator(mode="after")
    def validate_transform(self):
        expected_axes = {"x", "y", "z"}

        if set(self.location.keys()) != expected_axes:
            raise ValueError(
                "location must contain exactly x, y and z"
            )

        if set(self.rotation.keys()) != expected_axes:
            raise ValueError(
                "rotation must contain exactly x, y and z"
            )

        if self.coordinate_space == "bone_local" and not self.attached_bone:
            raise ValueError(
                "attached_bone is required for bone_local coordinates"
            )

        return self


class GenomeCreate(BaseModel):
    calibration_id: str = Field(min_length=1, max_length=180)

    generation: int = Field(ge=0)

    population_index: int = Field(ge=0)

    parent_ids: list[str] = Field(default_factory=list)

    markers: list[MarkerTransform]

    @model_validator(mode="after")
    def validate_markers(self):
        if len(self.markers) != 33:
            raise ValueError(
                "A genome must contain exactly 33 markers"
            )

        marker_ids = [marker.marker_id for marker in self.markers]

        if len(set(marker_ids)) != 33:
            raise ValueError("Marker IDs must be unique")

        if set(marker_ids) != EXPECTED_MARKER_IDS:
            raise ValueError(
                "Marker IDs must be marker_00 through marker_32"
            )

        return self


class CaptureMetadata(BaseModel):
    capture_id: str = Field(min_length=1, max_length=180)

    candidate_id: str = Field(min_length=1, max_length=180)

    calibration_id: str = Field(min_length=1, max_length=180)

    generation: int = Field(ge=0)

    iteration: int = Field(ge=0)

    view: Literal[
        "front",
        "back",
        "left",
        "right",
        "top",
    ]

    width: int = Field(gt=0)

    height: int = Field(gt=0)

    projection: str | None = None

    camera_position: dict[str, float] | None = None

    camera_rotation: dict[str, float] | None = None

    marker_config_hash: str | None = None

    coordinate_space: Literal[
        "bone_local",
        "world",
    ] = "bone_local"


class GenomeEvaluation(BaseModel):
    amber_results: dict[str, Any]

    fitness: float

    fitness_details: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------

def get_genome_row(
    db: sqlite3.Connection,
    genome_id: str,
):
    return db.execute(
        """
        SELECT *
        FROM genomes
        WHERE genome_id = ?
        """,
        (genome_id,),
    ).fetchone()


def get_capture_rows(
    db: sqlite3.Connection,
    genome_id: str,
):
    return db.execute(
        """
        SELECT *
        FROM genome_captures
        WHERE genome_id = ?
        ORDER BY view
        """,
        (genome_id,),
    ).fetchall()


def genome_to_dict(
    row: sqlite3.Row,
    captures: list[sqlite3.Row] | None = None,
) -> dict[str, Any]:
    result = {
        "genome_id": row["genome_id"],
        "candidate_id": row["genome_id"],
        "calibration_id": row["calibration_id"],
        "generation": row["generation"],
        "population_index": row["population_index"],
        "parent_ids": json.loads(row["parent_ids_json"]),
        "markers": json.loads(row["markers_json"]),
        "status": row["status"],
        "evaluation": (
            json.loads(row["evaluation_json"])
            if row["evaluation_json"]
            else None
        ),
        "created_at": row["created_at"],
        "evaluated_at": row["evaluated_at"],
    }

    if captures is not None:
        result["captures"] = [
            {
                "capture_id": capture["capture_id"],
                "view": capture["view"],
                "metadata": json.loads(capture["metadata_json"]),
                "created_at": capture["created_at"],
                "image_url": (
                    f"/api/v1/calibration/genomes/"
                    f"{row['genome_id']}/captures/"
                    f"{capture['view']}/image"
                ),
            }
            for capture in captures
        ]

        captured_views = {
            capture["view"]
            for capture in captures
        }

        result["capture_status"] = {
            "required_views": list(REQUIRED_VIEWS),
            "received_views": [
                view
                for view in REQUIRED_VIEWS
                if view in captured_views
            ],
            "missing_views": [
                view
                for view in REQUIRED_VIEWS
                if view not in captured_views
            ],
            "complete": all(
                view in captured_views
                for view in REQUIRED_VIEWS
            ),
        }

    return result


# ---------------------------------------------------------------------
# Register a genome
# ---------------------------------------------------------------------

@router.post(
    "",
    dependencies=[Depends(require_api_key)],
)
def register_genome(request: GenomeCreate):
    genome_id = f"genome_{uuid.uuid4().hex}"

    with database_connection() as db:
        for parent_id in request.parent_ids:
            parent = get_genome_row(db, parent_id)

            if parent is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Parent genome not found: {parent_id}",
                )

            if parent["calibration_id"] != request.calibration_id:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Parent genome {parent_id} belongs to "
                        "a different calibration"
                    ),
                )

            if parent["generation"] >= request.generation:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "A parent genome must belong to an earlier generation"
                    ),
                )

        db.execute(
            """
            INSERT INTO genomes (
                genome_id,
                calibration_id,
                generation,
                population_index,
                parent_ids_json,
                markers_json,
                status,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                genome_id,
                request.calibration_id,
                request.generation,
                request.population_index,
                json.dumps(request.parent_ids),
                json.dumps(
                    [
                        marker.model_dump()
                        for marker in request.markers
                    ]
                ),
                "awaiting_captures",
                utc_now(),
            ),
        )

        row = get_genome_row(db, genome_id)

    write_audit(
        "calibration_genome_registered",
        actor="calibration-service",
        details={
            "genome_id": genome_id,
            "calibration_id": request.calibration_id,
            "generation": request.generation,
            "population_index": request.population_index,
        },
    )

    return genome_to_dict(row, captures=[])


# ---------------------------------------------------------------------
# List genomes
# ---------------------------------------------------------------------

@router.get("")
def list_genomes(
    calibration_id: str | None = None,
    generation: int | None = None,
):
    query = "SELECT * FROM genomes WHERE 1 = 1"
    parameters: list[Any] = []

    if calibration_id is not None:
        query += " AND calibration_id = ?"
        parameters.append(calibration_id)

    if generation is not None:
        query += " AND generation = ?"
        parameters.append(generation)

    query += " ORDER BY generation, population_index"

    with database_connection() as db:
        rows = db.execute(
            query,
            parameters,
        ).fetchall()

        return [
            genome_to_dict(row)
            for row in rows
        ]


# ---------------------------------------------------------------------
# Retrieve a genome
# ---------------------------------------------------------------------

@router.get("/{genome_id}")
def get_genome(genome_id: str):
    with database_connection() as db:
        row = get_genome_row(db, genome_id)

        if row is None:
            raise HTTPException(
                status_code=404,
                detail="Genome not found",
            )

        captures = get_capture_rows(db, genome_id)

        return genome_to_dict(row, captures)


# ---------------------------------------------------------------------
# Upload one of the five captures
# ---------------------------------------------------------------------

@router.post(
    "/{genome_id}/captures/{view}",
    dependencies=[Depends(require_api_key)],
)
async def upload_genome_capture(
    genome_id: str,
    view: Literal[
        "front",
        "back",
        "left",
        "right",
        "top",
    ],
    metadata: str = Form(...),
    image: UploadFile = File(...),
):
    try:
        capture_metadata = CaptureMetadata.model_validate(
            json.loads(metadata)
        )
    except (json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid capture metadata: {exc}",
        )

    if capture_metadata.view != view:
        raise HTTPException(
            status_code=400,
            detail="The URL view and metadata view do not match",
        )

    if capture_metadata.candidate_id != genome_id:
        raise HTTPException(
            status_code=400,
            detail="candidate_id must match the genome_id",
        )

    if image.content_type != "image/png":
        raise HTTPException(
            status_code=415,
            detail="Capture images must use image/png",
        )

    image_bytes = await image.read(MAX_CAPTURE_BYTES + 1)

    if len(image_bytes) > MAX_CAPTURE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Capture image exceeds the 50 MB limit",
        )

    if not image_bytes.startswith(PNG_SIGNATURE):
        raise HTTPException(
            status_code=415,
            detail="Uploaded file is not a valid PNG file",
        )

    with database_connection() as db:
        genome = get_genome_row(db, genome_id)

        if genome is None:
            raise HTTPException(
                status_code=404,
                detail="Genome not found",
            )

        if genome["status"] == "evaluated":
            raise HTTPException(
                status_code=409,
                detail="An evaluated genome is immutable",
            )

        if capture_metadata.calibration_id != genome["calibration_id"]:
            raise HTTPException(
                status_code=400,
                detail="Calibration ID does not match the genome",
            )

        if capture_metadata.generation != genome["generation"]:
            raise HTTPException(
                status_code=400,
                detail="Generation does not match the genome",
            )

        existing = db.execute(
            """
            SELECT capture_id
            FROM genome_captures
            WHERE genome_id = ? AND view = ?
            """,
            (genome_id, view),
        ).fetchone()

        if existing is not None:
            raise HTTPException(
                status_code=409,
                detail=f"A {view} capture already exists for this genome",
            )

        genome_capture_dir = CAPTURE_DIR / genome_id
        genome_capture_dir.mkdir(parents=True, exist_ok=True)

        final_path = genome_capture_dir / f"{view}.png"
        temporary_path = genome_capture_dir / f".{view}.tmp"

        try:
            temporary_path.write_bytes(image_bytes)
            temporary_path.replace(final_path)

            db.execute(
                """
                INSERT INTO genome_captures (
                    capture_id,
                    genome_id,
                    view,
                    metadata_json,
                    image_path,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    capture_metadata.capture_id,
                    genome_id,
                    view,
                    json.dumps(capture_metadata.model_dump()),
                    str(final_path),
                    utc_now(),
                ),
            )

            capture_count = db.execute(
                """
                SELECT COUNT(*)
                FROM genome_captures
                WHERE genome_id = ?
                """,
                (genome_id,),
            ).fetchone()[0]

            new_status = (
                "awaiting_evaluation"
                if capture_count == len(REQUIRED_VIEWS)
                else "awaiting_captures"
            )

            db.execute(
                """
                UPDATE genomes
                SET status = ?
                WHERE genome_id = ?
                """,
                (new_status, genome_id),
            )

        except sqlite3.IntegrityError as exc:
            if temporary_path.exists():
                temporary_path.unlink()

            if final_path.exists():
                final_path.unlink()

            raise HTTPException(
                status_code=409,
                detail=f"Capture registration conflict: {exc}",
            )

        except Exception:
            if temporary_path.exists():
                temporary_path.unlink()

            if final_path.exists():
                final_path.unlink()

            raise

    write_audit(
        "calibration_genome_capture_received",
        actor="calibration-service",
        details={
            "genome_id": genome_id,
            "capture_id": capture_metadata.capture_id,
            "view": view,
        },
    )

    return {
        "success": True,
        "genome_id": genome_id,
        "capture_id": capture_metadata.capture_id,
        "view": view,
        "status": new_status,
        "received_captures": capture_count,
        "required_captures": len(REQUIRED_VIEWS),
        "ready_for_evaluation": (
            capture_count == len(REQUIRED_VIEWS)
        ),
    }


# ---------------------------------------------------------------------
# Retrieve original capture image
# ---------------------------------------------------------------------

@router.get("/{genome_id}/captures/{view}/image")
def get_genome_capture_image(
    genome_id: str,
    view: Literal[
        "front",
        "back",
        "left",
        "right",
        "top",
    ],
):
    with database_connection() as db:
        row = db.execute(
            """
            SELECT image_path
            FROM genome_captures
            WHERE genome_id = ? AND view = ?
            """,
            (genome_id, view),
        ).fetchone()

    if row is None:
        raise HTTPException(
            status_code=404,
            detail="Capture not found",
        )

    image_path = Path(row["image_path"])

    if not image_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Capture image file is missing",
        )

    return FileResponse(
        image_path,
        media_type="image/png",
        filename=f"{genome_id}_{view}.png",
    )


# ---------------------------------------------------------------------
# Register evaluation after all five captures
# ---------------------------------------------------------------------

@router.post(
    "/{genome_id}/evaluation",
    dependencies=[Depends(require_api_key)],
)
def register_genome_evaluation(
    genome_id: str,
    evaluation: GenomeEvaluation,
):
    with database_connection() as db:
        genome = get_genome_row(db, genome_id)

        if genome is None:
            raise HTTPException(
                status_code=404,
                detail="Genome not found",
            )

        if genome["status"] == "evaluated":
            raise HTTPException(
                status_code=409,
                detail="This genome has already been evaluated",
            )

        captures = get_capture_rows(db, genome_id)

        received_views = {
            capture["view"]
            for capture in captures
        }

        missing_views = [
            view
            for view in REQUIRED_VIEWS
            if view not in received_views
        ]

        if missing_views:
            raise HTTPException(
                status_code=409,
                detail={
                    "message": (
                        "Genome cannot be evaluated until all five "
                        "view captures have been received"
                    ),
                    "missing_views": missing_views,
                },
            )

        evaluation_data = evaluation.model_dump()

        evaluated_at = utc_now()

        db.execute(
            """
            UPDATE genomes
            SET status = ?,
                evaluation_json = ?,
                evaluated_at = ?
            WHERE genome_id = ?
            """,
            (
                "evaluated",
                json.dumps(evaluation_data),
                evaluated_at,
                genome_id,
            ),
        )

    write_audit(
        "calibration_genome_evaluated",
        actor="calibration-service",
        details={
            "genome_id": genome_id,
            "fitness": evaluation.fitness,
        },
    )

    return {
        "success": True,
        "genome_id": genome_id,
        "status": "evaluated",
        "fitness": evaluation.fitness,
        "evaluated_at": evaluated_at,
    }
