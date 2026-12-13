
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from ..auth import require_api_key
from ..security.audit import write_audit

from ..agents.models import (
    AgentDefinition,
    AgentInstance,
    AgentRunRequest,
)
from ..agents.registry import (
    AgentAlreadyExistsError,
    AgentNotFoundError,
    AgentRegistryError,
    agent_registry,
)
from ..agents.lifecycle import (
    AgentExecutionError,
    agent_lifecycle,
)


router = APIRouter(
    prefix="/api/v1/agent-runtime",
    tags=["Agent Runtime"],
)


class AgentDefinitionCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=4000)
    role: str
    capabilities: list[str] = Field(default_factory=list)
    version: str = Field(default="1.0.0", min_length=1, max_length=40)
    metadata: dict = Field(default_factory=dict)


class AgentInstanceCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    definition_id: str = Field(min_length=1)
    name: str = Field(min_length=1, max_length=120)
    runtime: dict
    enabled: bool = True
    metadata: dict = Field(default_factory=dict)


@router.get("/definitions")
def get_agent_definitions():
    return agent_registry.list_definitions()


@router.post(
    "/definitions",
    dependencies=[Depends(require_api_key)],
)
def post_agent_definition(request: AgentDefinitionCreate):
    try:
        definition = AgentDefinition(
            **request.model_dump()
        )

        registered = agent_registry.register_definition(
            definition
        )

        write_audit(
            "agent_definition_created",
            actor="local-admin",
            details={
                "definition_id": registered.id,
                "name": registered.name,
                "role": registered.role.value,
            },
        )

        return registered

    except AgentAlreadyExistsError as exc:
        raise HTTPException(409, str(exc)) from exc

    except Exception as exc:
        raise HTTPException(
            422,
            f"Invalid Agent definition: {exc}",
        ) from exc


@router.get("/instances")
def get_agent_instances(
    include_disabled: bool = Query(default=True),
):
    return agent_registry.list_instances(
        include_disabled=include_disabled
    )


@router.post(
    "/instances",
    dependencies=[Depends(require_api_key)],
)
def post_agent_instance(request: AgentInstanceCreate):
    try:
        instance = AgentInstance(
            definition_id=request.definition_id,
            name=request.name,
            runtime=request.runtime,
            enabled=request.enabled,
            metadata=request.metadata,
        )

        registered = agent_registry.register_instance(
            instance
        )

        write_audit(
            "agent_instance_created",
            actor="local-admin",
            details={
                "agent_id": registered.id,
                "definition_id": registered.definition_id,
                "name": registered.name,
                "runtime_type": registered.runtime.runtime_type.value,
            },
        )

        return registered

    except AgentNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc

    except Exception as exc:
        raise HTTPException(
            422,
            f"Invalid Agent instance: {exc}",
        ) from exc


@router.post(
    "/runs",
    dependencies=[Depends(require_api_key)],
)
def post_agent_run(request: AgentRunRequest):
    try:
        run = agent_lifecycle.execute(request)

        write_audit(
            "agent_runtime_run_completed"
            if run.status.value == "completed"
            else "agent_runtime_run_failed",
            actor="local-admin",
            details={
                "run_id": run.id,
                "agent_id": run.agent_id,
                "status": run.status.value,
                "error": run.error,
                "model": run.provenance.get("model"),
            },
        )

        return run

    except AgentNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc

    except AgentExecutionError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/runs")
def get_agent_runs(
    agent_id: str | None = Query(default=None),
):
    return agent_lifecycle.list_runs(
        agent_id=agent_id
    )


@router.get("/runs/{run_id}")
def get_agent_run_detail(run_id: str):
    try:
        return agent_lifecycle.get_run(run_id)

    except AgentExecutionError as exc:
        raise HTTPException(404, str(exc)) from exc
