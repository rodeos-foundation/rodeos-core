from datetime import datetime, timezone
from typing import Literal, Any
from pydantic import BaseModel, Field, ConfigDict

class Finding(BaseModel):
    id: str
    severity: Literal["critical", "high", "medium", "low", "info"]
    status: Literal["pass", "warning", "fail", "unknown"]
    title: str
    detail: str
    recommendation: str

class SecurityReport(BaseModel):
    checked_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    overall: Literal["pass", "warning", "blocked", "unknown"]
    startup_allowed: bool
    findings: list[Finding]

class RecordCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=160)
    category: Literal["assay", "observation", "argument", "flow"]
    biological_space: Literal["preclinical_real", "preclinical_simulated", "clinical_real", "clinical_simulated"]
    description: str = Field(default="", max_length=5000)
    payload: dict[str, Any] = Field(default_factory=dict)

class Record(BaseModel):
    id: int
    name: str
    category: str
    biological_space: str
    description: str
    payload: dict[str, Any]
    created_at: datetime

class AgentRunRequest(BaseModel):
    task: str = Field(min_length=1, max_length=2000)
    agent: Literal["research_assistant", "workflow_coordinator"] = "research_assistant"

class AgentRunResponse(BaseModel):
    run_id: str
    agent: str
    status: Literal["accepted", "not_configured"]
    message: str
