
from contextlib import asynccontextmanager

from fastapi import FastAPI, Depends, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import settings
from .database import initialize, create_record, list_records
from .schemas import RecordCreate, AgentRunRequest
from .security.startup_check import run_startup_check
from .security.audit import write_audit
from .auth import require_api_key

from .services.agents import submit_agent_run
from .services.unreal import unreal_status
from .services.calibration import (
    initialize_calibration_tables,
    agent_registry,
    create_reference_package,
    list_reference_packages,
    get_reference_package,
    reference_image_path,
    create_calibration_run,
    list_calibration_runs,
    get_calibration_run,
)
from .services.marker_registration import (
    initialize_marker_registration_tables,
)

from .ws_unreal import router as unreal_ws_router
from .routers.genomes import (
    router as genomes_router,
    initialize_genome_tables,
)
from .routers.vectorworld import router as vectorworld_router
from .routers.marker_registration import (
    router as marker_registration_router,
)
from .routers.agent_runtime import (
    router as agent_runtime_router,
)

from .registration import router as registration_router
from .capture_orchestrator import router as capture_orchestrator_router


security_report = None


class CalibrationRunCreate(BaseModel):
    reference_package_id: str = Field(min_length=1)
    population_size: int = Field(default=40, ge=4, le=500)
    generations: int = Field(default=100, ge=1, le=10000)
    mutation_rate: float = Field(default=0.12, ge=0.0, le=1.0)
    crossover_rate: float = Field(default=0.75, ge=0.0, le=1.0)
    seed: int | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global security_report

    security_report = run_startup_check()

    write_audit(
        "startup_security_check",
        details=security_report.model_dump(mode="json"),
    )

    if not security_report.startup_allowed:
        raise RuntimeError(
            "RodeOS startup blocked by critical security findings. "
            "Inspect /api/v1/security/status after correcting configuration."
        )

    # Initialize shared database.
    initialize()

    # Initialize existing application tables.
    initialize_calibration_tables()
    initialize_genome_tables()

    # Initialize persistent Bone-Marker registration tables.
    initialize_marker_registration_tables()

    write_audit(
        "system_started",
        details={
            "environment": settings.env,
            "modules": [
                "calibration",
                "calibration_genomes",
                "marker_bone_registration",
            ],
        },
    )

    yield

    write_audit("system_stopped")


app = FastAPI(
    title="RodeOS Camembert",
    version="1.1.0",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


# ---------------------------------------------------------
# ROUTERS
# ---------------------------------------------------------

app.include_router(unreal_ws_router)
app.include_router(genomes_router)
app.include_router(registration_router)
app.include_router(capture_orchestrator_router)
app.include_router(marker_registration_router)
app.include_router(vectorworld_router)
app.include_router(agent_runtime_router)


# ---------------------------------------------------------
# HEALTH
# ---------------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "name": "RodeOS Camembert",
        "version": "1.1.0",
    }


# ---------------------------------------------------------
# SECURITY
# ---------------------------------------------------------

@app.get("/api/v1/security/status")
def security_status():
    global security_report

    if security_report is None:
        security_report = run_startup_check()

    return security_report


@app.post(
    "/api/v1/security/recheck",
    dependencies=[Depends(require_api_key)],
)
def security_recheck():
    global security_report

    security_report = run_startup_check()

    write_audit(
        "security_recheck",
        details=security_report.model_dump(mode="json"),
    )

    return security_report


# ---------------------------------------------------------
# SYSTEM STATUS
# ---------------------------------------------------------

@app.get("/api/v1/system")
def system_status():
    return {
        "name": "RodeOS Camembert",
        "version": "1.1.0",
        "environment": settings.env,
        "spaces": [
            "preclinical_real",
            "preclinical_simulated",
            "clinical_real",
            "clinical_simulated",
        ],
        "modules": [
            "coordinators",
            "assays",
            "observations",
            "arguments",
            "flows",
            "biological_brain",
            "simulation",
            "agents",
            "calibration_genomes",
            "marker_bone_registration",
        ],
        "unreal": unreal_status(),
    }


# ---------------------------------------------------------
# RECORDS
# ---------------------------------------------------------

@app.get("/api/v1/records")
def get_records(
    category: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
):
    allowed = {"assay", "observation", "argument", "flow"}

    if category and category not in allowed:
        raise HTTPException(400, "Unknown record category")

    return list_records(category, limit)


@app.post(
    "/api/v1/records",
    dependencies=[Depends(require_api_key)],
)
def post_record(item: RecordCreate):
    record = create_record(item)

    write_audit(
        "record_created",
        actor="local-admin",
        details={
            "record_id": record["id"],
            "category": record["category"],
        },
    )

    return record


# ---------------------------------------------------------
# AGENTS - LEGACY INTERFACE
# ---------------------------------------------------------

@app.get("/api/v1/agents")
def get_agents():
    return agent_registry()


@app.post(
    "/api/v1/agents/run",
    dependencies=[Depends(require_api_key)],
)
def run_agent(request: AgentRunRequest):
    result = submit_agent_run(request)

    write_audit(
        "agent_run_requested",
        actor="local-admin",
        details={
            "run_id": result.run_id,
            "agent": result.agent,
        },
    )

    return result


# ---------------------------------------------------------
# CALIBRATION REFERENCE PACKAGES
# ---------------------------------------------------------

@app.get("/api/v1/calibration/reference-packages")
def get_reference_packages():
    return list_reference_packages()


@app.post(
    "/api/v1/calibration/reference-packages/upload",
    dependencies=[Depends(require_api_key)],
)
async def upload_reference_package(
    request: Request,
    filename: str = Query(
        default="reference-package.zip",
        max_length=180,
    ),
):
    content_type = (
        request.headers.get("content-type", "")
        .split(";")[0]
        .strip()
        .lower()
    )

    if content_type != "application/zip":
        raise HTTPException(
            415,
            "Send the ZIP file with Content-Type: application/zip.",
        )

    package = create_reference_package(
        filename,
        await request.body(),
    )

    write_audit(
        "calibration_reference_package_uploaded",
        actor="local-admin",
        details={
            "package_id": package["id"],
            "name": package["name"],
        },
    )

    return package


@app.get(
    "/api/v1/calibration/reference-packages/{package_id}/views/{view}"
)
def get_reference_view(package_id: str, view: str):
    path = reference_image_path(package_id, view)

    media_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }

    return FileResponse(
        path,
        media_type=media_types.get(
            path.suffix.lower(),
            "application/octet-stream",
        ),
    )


# ---------------------------------------------------------
# CALIBRATION RUNS
# ---------------------------------------------------------

@app.get("/api/v1/calibration/runs")
def get_calibration_runs():
    return list_calibration_runs()


@app.post(
    "/api/v1/calibration/runs",
    dependencies=[Depends(require_api_key)],
)
def post_calibration_run(request: CalibrationRunCreate):
    run = create_calibration_run(
        request.reference_package_id,
        request.model_dump(exclude={"reference_package_id"}),
    )

    write_audit(
        "calibration_run_created",
        actor="local-admin",
        details={
            "run_id": run["id"],
            "reference_package_id": request.reference_package_id,
        },
    )

    return run


@app.get("/api/v1/calibration/runs/{run_id}")
def get_calibration_run_detail(run_id: str):
    return get_calibration_run(run_id)


# ---------------------------------------------------------
# CALIBRATION RUNTIME
# ---------------------------------------------------------

@app.get("/api/v1/calibration/runtime")
def calibration_runtime_status():
    unreal = unreal_status()

    return {
        "runtime": "client_local",
        "configured": unreal.get("configured", False),
        "connection": unreal.get("connection", "unknown"),
        "ready": False,
        "message": (
            "The Unreal bridge currently reports configuration only. "
            "A live health check, PoseableMesh evaluator, and "
            "image-analysis worker must be connected before "
            "calibration can execute."
        ),
    }


# ---------------------------------------------------------
# SIMULATION
# ---------------------------------------------------------

@app.get("/api/v1/simulation/status")
def simulation_status():
    return unreal_status()
