from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from .config import settings
from .database import initialize, create_record, list_records
from .schemas import RecordCreate, AgentRunRequest
from .security.startup_check import run_startup_check
from .security.audit import write_audit
from .auth import require_api_key
from .services.agents import submit_agent_run
from .services.unreal import unreal_status

security_report = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global security_report
    security_report = run_startup_check()
    write_audit("startup_security_check", details=security_report.model_dump(mode="json"))
    if not security_report.startup_allowed:
        raise RuntimeError("RodeOS startup blocked by critical security findings. Inspect /api/v1/security/status after correcting configuration.")
    initialize()
    write_audit("system_started", details={"environment":settings.env})
    yield
    write_audit("system_stopped")

app = FastAPI(title="RodeOS Camembert", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.origins, allow_credentials=False, allow_methods=["GET","POST"], allow_headers=["Content-Type","X-API-Key"])

@app.get("/health")
def health():
    return {"status":"ok","name":"RodeOS Camembert","version":"1.0.0"}

@app.get("/api/v1/security/status")
def security_status():
    global security_report
    if security_report is None: security_report = run_startup_check()
    return security_report

@app.post("/api/v1/security/recheck", dependencies=[Depends(require_api_key)])
def security_recheck():
    global security_report
    security_report = run_startup_check()
    write_audit("security_recheck", details=security_report.model_dump(mode="json"))
    return security_report

@app.get("/api/v1/system")
def system_status():
    return {"name":"RodeOS Camembert","version":"1.0.0","environment":settings.env,
        "spaces":["preclinical_real","preclinical_simulated","clinical_real","clinical_simulated"],
        "modules":["coordinators","assays","observations","arguments","flows","biological_brain","simulation"],
        "unreal":unreal_status()}

@app.get("/api/v1/records")
def get_records(category: str | None = Query(default=None), limit: int = Query(default=100, ge=1, le=500)):
    allowed={"assay","observation","argument","flow"}
    if category and category not in allowed: raise HTTPException(400,"Unknown record category")
    return list_records(category,limit)

@app.post("/api/v1/records", dependencies=[Depends(require_api_key)])
def post_record(item: RecordCreate):
    record=create_record(item)
    write_audit("record_created",actor="local-admin",details={"record_id":record["id"],"category":record["category"]})
    return record

@app.post("/api/v1/agents/run", dependencies=[Depends(require_api_key)])
def run_agent(request: AgentRunRequest):
    result=submit_agent_run(request)
    write_audit("agent_run_requested",actor="local-admin",details={"run_id":result.run_id,"agent":result.agent})
    return result

@app.get("/api/v1/simulation/status")
def simulation_status():
    return unreal_status()
