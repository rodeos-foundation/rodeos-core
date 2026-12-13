
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return str(uuid4())


class AgentRole(str, Enum):
    COORDINATOR = "coordinator"
    ASSAY = "assay"
    ARGUMENT = "argument"
    WORLD_BUILDER = "world_builder"
    SIMULATION_OPERATOR = "simulation_operator"
    OBSERVATION = "observation"
    VALIDATION = "validation"


class RuntimeType(str, Enum):
    LOCAL_OLLAMA = "local_ollama"
    EXTERNAL = "external"
    MANAGED_REMOTE = "managed_remote"


class AgentStatus(str, Enum):
    REGISTERED = "registered"
    READY = "ready"
    BUSY = "busy"
    DISABLED = "disabled"
    ERROR = "error"


class AgentRunStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class AgentModel(BaseModel):
    """Configuration of the language model used by an Agent."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(default="ollama", min_length=1, max_length=80)
    model_name: str = Field(min_length=1, max_length=160)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    context_window: int | None = Field(default=None, ge=1)
    parameters: dict[str, Any] = Field(default_factory=dict)


class AgentRuntimeConfig(BaseModel):
    """Execution location and connection configuration."""

    model_config = ConfigDict(extra="forbid")

    runtime_type: RuntimeType
    base_url: str | None = None
    service_id: str | None = None
    model: AgentModel | None = None

    connection_timeout_seconds: float = Field(
        default=10.0,
        gt=0,
        le=600,
    )

    inference_timeout_seconds: float = Field(
        default=300.0,
        gt=0,
        le=3600,
    )

    @model_validator(mode="after")
    def validate_runtime_configuration(self):
        if self.runtime_type == RuntimeType.LOCAL_OLLAMA:
            if not self.base_url:
                self.base_url = "http://127.0.0.1:11434"

            if self.model is None:
                raise ValueError(
                    "A model configuration is required for local Ollama runtime."
                )

        if self.runtime_type == RuntimeType.MANAGED_REMOTE:
            if not self.service_id:
                raise ValueError(
                    "A service_id is required for managed remote runtime."
                )

        return self


class AgentDefinition(BaseModel):
    """Reusable definition describing an Agent's purpose and capabilities."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=new_id)
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=4000)
    role: AgentRole
    capabilities: list[str] = Field(default_factory=list)
    version: str = Field(default="1.0.0", min_length=1, max_length=40)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class AgentInstance(BaseModel):
    """A registered and configured instance of an Agent definition."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=new_id)
    definition_id: str
    name: str = Field(min_length=1, max_length=120)
    runtime: AgentRuntimeConfig
    status: AgentStatus = AgentStatus.REGISTERED
    enabled: bool = True
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentRunRequest(BaseModel):
    """A request to execute a task through a registered Agent."""

    model_config = ConfigDict(extra="forbid")

    agent_id: str
    task: str = Field(min_length=1, max_length=20000)
    context: dict[str, Any] = Field(default_factory=dict)
    requested_by: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentRun(BaseModel):
    """A single execution record, including its result and provenance."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=new_id)
    agent_id: str
    definition_id: str
    task: str
    status: AgentRunStatus = AgentRunStatus.PENDING
    result: dict[str, Any] | None = None
    error: str | None = None
    requested_by: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    started_at: datetime | None = None
    completed_at: datetime | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
