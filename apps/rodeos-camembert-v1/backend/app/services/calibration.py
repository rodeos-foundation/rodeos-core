
"""Reference-package and calibration-run persistence for RodeOS Camembert.

Manages reference assets and calibration jobs.
Does not execute the genetic algorithm until a validated local Unreal
evaluator and visual evaluator are connected.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from fastapi import HTTPException

from ..config import settings
from ..database import connect

# New calibration packages use five independent reference views.
VIEWS = ("top", "front", "back", "left", "right")

# Retain support for packages uploaded with the previous four-view format.
LEGACY_VIEWS = ("top", "front", "back", "side")

MAX_ARCHIVE_BYTES = 100 * 1024 * 1024
MAX_FILE_BYTES = 25 * 1024 * 1024
ALLOWED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def initialize_calibration_tables() -> None:
    with connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS reference_packages (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            keypoint_count INTEGER NOT NULL,
            views_json TEXT NOT NULL,
            package_dir TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS calibration_runs (
            id TEXT PRIMARY KEY,
            reference_package_id TEXT NOT NULL,
            status TEXT NOT NULL,
            runtime TEXT NOT NULL,
            config_json TEXT NOT NULL,
            result_json TEXT NOT NULL DEFAULT '{}',
            message TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(reference_package_id) REFERENCES reference_packages(id)
        )""")


def _safe_member_name(name: str) -> str:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or not path.parts:
        raise HTTPException(400, f"Unsafe path in reference package: {name}")
    return str(path)


def create_reference_package(filename: str, archive_bytes: bytes) -> dict[str, Any]:
    if len(archive_bytes) > MAX_ARCHIVE_BYTES:
        raise HTTPException(413, "Reference package exceeds the 100 MB upload limit.")
    if not filename.lower().endswith(".zip"):
        raise HTTPException(400, "Upload a ZIP reference package.")

    import io

    try:
        zf = zipfile.ZipFile(io.BytesIO(archive_bytes))
    except zipfile.BadZipFile as exc:
        raise HTTPException(400, "The uploaded file is not a valid ZIP archive.") from exc

    infos = [i for i in zf.infolist() if not i.is_dir()]
    if len(infos) > 20:
        raise HTTPException(400, "A reference package may contain at most 20 files.")

    total = 0
    safe_files: dict[str, zipfile.ZipInfo] = {}

    for info in infos:
        safe_name = _safe_member_name(info.filename)

        if safe_name in safe_files:
            raise HTTPException(400, f"Duplicate file in reference package: {safe_name}")

        if info.file_size > MAX_FILE_BYTES:
            raise HTTPException(413, f"File {safe_name} exceeds the 25 MB file limit.")

        total += info.file_size
        if total > MAX_ARCHIVE_BYTES:
            raise HTTPException(413, "Uncompressed reference package is too large.")

        safe_files[safe_name] = info

    if "manifest.json" not in safe_files:
        raise HTTPException(400, "ZIP must contain manifest.json at its root.")

    try:
        manifest = json.loads(zf.read(safe_files["manifest.json"]))
    except Exception as exc:
        raise HTTPException(400, "manifest.json is not valid JSON.") from exc

    if not isinstance(manifest, dict):
        raise HTTPException(400, "manifest.json must contain a JSON object.")

    name = str(manifest.get("name", "")).strip()
    description = str(manifest.get("description", "")).strip()
    keypoint_count = manifest.get("keypoint_count")
    views = manifest.get("views")

    if not name or len(name) > 160:
        raise HTTPException(400, "manifest.json requires a name (maximum 160 characters).")

    if keypoint_count != 33:
        raise HTTPException(400, "This calibration workflow requires exactly 33 keypoints.")

    if not isinstance(views, dict) or set(views.keys()) != set(VIEWS):
        raise HTTPException(
            400,
            "manifest.json views must define exactly: top, front, back, left, right."
        )

    normalized_views: dict[str, str] = {}

    for view in VIEWS:
        image_name = _safe_member_name(str(views[view]))

        if image_name not in safe_files:
            raise HTTPException(400, f"Reference image for '{view}' is missing: {image_name}")

        if Path(image_name).suffix.lower() not in ALLOWED_IMAGE_SUFFIXES:
            raise HTTPException(400, f"Reference view '{view}' must be PNG, JPG or WEBP.")

        normalized_views[view] = image_name

    package_id = str(uuid.uuid4())
    package_dir = settings.data_dir / "calibration" / "reference_packages" / package_id
    package_dir.mkdir(parents=True, exist_ok=False)

    try:
        for safe_name, info in safe_files.items():
            target = package_dir.joinpath(*PurePosixPath(safe_name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info))
    except Exception:
        import shutil
        shutil.rmtree(package_dir, ignore_errors=True)
        raise
    finally:
        zf.close()

    created = now_iso()

    with connect() as db:
        db.execute(
            """INSERT INTO reference_packages
            (id,name,description,keypoint_count,views_json,package_dir,created_at)
            VALUES(?,?,?,?,?,?,?)""",
            (
                package_id,
                name,
                description,
                33,
                json.dumps(normalized_views),
                str(package_dir),
                created,
            ),
        )

    return get_reference_package(package_id)


def _package_row(row: sqlite3.Row) -> dict[str, Any]:
    views = json.loads(row["views_json"])
    return {
        "id": row["id"],
        "name": row["name"],
        "description": row["description"],
        "keypoint_count": row["keypoint_count"],
        "views": views,
        "created_at": row["created_at"],
    }


def list_reference_packages() -> list[dict[str, Any]]:
    with connect() as db:
        rows = db.execute(
            "SELECT * FROM reference_packages ORDER BY created_at DESC"
        ).fetchall()

    return [_package_row(row) for row in rows]


def get_reference_package(package_id: str) -> dict[str, Any]:
    with connect() as db:
        row = db.execute(
            "SELECT * FROM reference_packages WHERE id=?",
            (package_id,),
        ).fetchone()

    if row is None:
        raise HTTPException(404, "Reference package not found.")

    return _package_row(row)


def reference_image_path(package_id: str, view: str) -> Path:
    # Permit legacy "side" packages as well as the new five-view packages.
    if view not in VIEWS and view != "side":
        raise HTTPException(404, "Unknown reference view.")

    with connect() as db:
        row = db.execute(
            "SELECT * FROM reference_packages WHERE id=?",
            (package_id,),
        ).fetchone()

    if row is None:
        raise HTTPException(404, "Reference package not found.")

    stored_views = json.loads(row["views_json"])

    if view not in stored_views:
        raise HTTPException(404, f"Reference view '{view}' is not in this package.")

    image_name = stored_views[view]
    path = Path(row["package_dir"]).joinpath(*PurePosixPath(image_name).parts)

    if not path.is_file():
        raise HTTPException(404, "Reference image file is missing from disk.")

    return path


def create_calibration_run(package_id: str, config: dict[str, Any]) -> dict[str, Any]:
    get_reference_package(package_id)

    run_id = str(uuid.uuid4())
    created = now_iso()

    message = (
        "Run queued for the client-local calibration worker. The genetic algorithm will not "
        "start until a compatible Unreal evaluator and visual evaluator register as ready."
    )

    with connect() as db:
        db.execute(
            """INSERT INTO calibration_runs
            (id,reference_package_id,status,runtime,config_json,result_json,message,created_at,updated_at)
            VALUES(?,?,?,?,?,?,?,?,?)""",
            (
                run_id,
                package_id,
                "awaiting_worker",
                "client_local",
                json.dumps(config),
                "{}",
                message,
                created,
                created,
            ),
        )

    return get_calibration_run(run_id)


def _run_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "reference_package_id": row["reference_package_id"],
        "status": row["status"],
        "runtime": row["runtime"],
        "config": json.loads(row["config_json"]),
        "result": json.loads(row["result_json"]),
        "message": row["message"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def list_calibration_runs() -> list[dict[str, Any]]:
    with connect() as db:
        rows = db.execute(
            "SELECT * FROM calibration_runs ORDER BY created_at DESC LIMIT 100"
        ).fetchall()

    return [_run_row(row) for row in rows]


def get_calibration_run(run_id: str) -> dict[str, Any]:
    with connect() as db:
        row = db.execute(
            "SELECT * FROM calibration_runs WHERE id=?",
            (run_id,),
        ).fetchone()

    if row is None:
        raise HTTPException(404, "Calibration run not found.")

    return _run_row(row)


def update_run_status(
    run_id: str,
    status: str,
    message: str,
    result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    allowed = {"running", "completed", "failed", "awaiting_approval"}

    if status not in allowed:
        raise HTTPException(400, "Invalid calibration run status.")

    with connect() as db:
        cur = db.execute(
            """UPDATE calibration_runs
            SET status=?,message=?,result_json=?,updated_at=?
            WHERE id=?""",
            (status, message, json.dumps(result or {}), now_iso(), run_id),
        )

        if cur.rowcount == 0:
            raise HTTPException(404, "Calibration run not found.")

    return get_calibration_run(run_id)


def agent_registry() -> list[dict[str, Any]]:
    return [
        {
            "id": "amber_reference_calibration",
            "name": "AMBER Reference Calibration",
            "kind": "optimization",
            "runtime": "client_local",
            "status": "awaiting_runtime",
            "description": (
                "Genetic algorithm optimizing 33 simulated keypoint bone assignments "
                "and local transforms against five reference views: top, front, back, left and right."
            ),
            "capabilities": [
                "genetic_optimization",
                "unreal_poseable_mesh",
                "structural_marker_validation",
                "multi_view_visual_validation",
            ],
        },
        {
            "id": "amber_landmark_detector",
            "name": "AMBER Landmark Detector",
            "kind": "vision_model",
            "runtime": "client_local",
            "status": "model_registration_required",
            "description": (
                "DeepLabCut-based landmark detector. Model checkpoint and project "
                "registration are not yet connected to this workspace."
            ),
            "capabilities": ["landmark_inference", "deep_lab_cut"],
        },
        {
            "id": "workflow_coordinator",
            "name": "Workflow Coordinator",
            "kind": "coordinator",
            "runtime": "hybrid",
            "status": "not_configured",
            "description": (
                "Coordinates local and hosted agent jobs. A remote runtime connection "
                "has not yet been configured."
            ),
            "capabilities": ["job_orchestration", "hybrid_runtime"],
        },
    ]
