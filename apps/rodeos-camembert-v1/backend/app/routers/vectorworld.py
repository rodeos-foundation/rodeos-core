from __future__ import annotations
from typing import Any, Literal
from types import SimpleNamespace

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, ConfigDict

from ..auth import require_api_key
from ..database import create_record, list_records
from ..security.audit import write_audit
from ..services.vectorworld_runtime import runtime
from vectorworld import VectorEntity, Relation

router = APIRouter(prefix="/api/v1", tags=["VectorWorld"])
BIOLOGICAL_SPACES = {"preclinical_real", "preclinical_simulated", "clinical_real", "clinical_simulated"}
PRIMITIVES = {"coordinator", "assay", "observation", "argument", "flow"}


class PrimitiveCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=160)
    category: Literal["coordinator", "assay", "observation", "argument", "flow"]
    biological_space: Literal["preclinical_real", "preclinical_simulated", "clinical_real", "clinical_simulated"]
    description: str = Field(default="", max_length=5000)
    payload: dict[str, Any] = Field(default_factory=dict)


class WorldCreate(BaseModel):
    dimensions: int = Field(default=6, ge=1, le=512)
    biological_space: Literal["preclinical_simulated"] = "preclinical_simulated"
    coordinator_id: int | None = None
    assay_id: int
    argument_ids: list[int] = Field(default_factory=list)
    flow_id: int | None = None
    node_coords: list[tuple[int, int, int]] = Field(default_factory=lambda: [(0, 0, 0)], max_length=10000)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EntityCreate(BaseModel):
    entity_id: str = Field(min_length=1, max_length=160)
    position: tuple[int, int, int]
    features: list[int]
    metadata: dict[str, str] = Field(default_factory=dict)


class RelationCreate(BaseModel):
    source: str
    target: str
    relation_type: str = Field(min_length=1, max_length=100)
    weight: int = 1


class KernelStepRequest(BaseModel):
    # Keys are "x,y,z"; each value must contain exactly 48 integer u-values.
    u_by_node: dict[str, list[int]]


def _record_exists(record_id: int, category: str) -> bool:
    return any(r["id"] == record_id and r["category"] == category for r in list_records(category, 500))


def _parse_coord(key: str) -> tuple[int, int, int]:
    try:
        parts = tuple(int(x.strip()) for x in key.split(","))
        if len(parts) != 3:
            raise ValueError
        return parts  # type: ignore[return-value]
    except Exception:
        raise HTTPException(422, f"Invalid node key '{key}'. Use 'x,y,z'.")


@router.post("/primitives", dependencies=[Depends(require_api_key)])
def create_primitive(item: PrimitiveCreate):
    # Reuse RodeOS' canonical records table; coordinator is added as a supported category.
    record = create_record(SimpleNamespace(
        name=item.name, category=item.category,
        biological_space=item.biological_space,
        description=item.description, payload=item.payload,
    ))
    write_audit("rodeos_primitive_created", actor="api", details={"record_id": record["id"], "category": item.category})
    return record


@router.get("/primitives")
def get_primitives(category: str | None = None, limit: int = 100):
    if category is not None and category not in PRIMITIVES:
        raise HTTPException(400, "Unknown RodeOS primitive category")
    return list_records(category, max(1, min(limit, 500)))


@router.post("/vectorworld/worlds", dependencies=[Depends(require_api_key)])
def create_world(item: WorldCreate):
    if not _record_exists(item.assay_id, "assay"):
        raise HTTPException(422, f"assay_id {item.assay_id} does not identify an existing Assay")
    if item.coordinator_id is not None and not _record_exists(item.coordinator_id, "coordinator"):
        raise HTTPException(422, "coordinator_id must identify an existing Coordinator")
    if item.flow_id is not None and not _record_exists(item.flow_id, "flow"):
        raise HTTPException(422, "flow_id must identify an existing Flow")
    missing = [x for x in item.argument_ids if not _record_exists(x, "argument")]
    if missing:
        raise HTTPException(422, f"Unknown Argument record ids: {missing}")
    try:
        session = runtime.create_world(
            dimensions=item.dimensions, biological_space=item.biological_space,
            coordinator_id=item.coordinator_id, assay_id=item.assay_id,
            argument_ids=item.argument_ids, flow_id=item.flow_id,
            node_coords=item.node_coords,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    session.metadata.update(item.metadata)
    write_audit("vectorworld_created", actor="api", details={"world_id": session.world_id, "assay_id": item.assay_id})
    return session.as_dict()


@router.get("/vectorworld/worlds/{world_id}")
def get_world(world_id: str):
    try:
        return runtime.get(world_id).as_dict()
    except KeyError as exc:
        raise HTTPException(404, str(exc))


@router.post("/vectorworld/worlds/{world_id}/entities", dependencies=[Depends(require_api_key)])
def add_entity(world_id: str, item: EntityCreate):
    try:
        result = runtime.add_entity(world_id, VectorEntity(item.entity_id, item.position, tuple(item.features), item.metadata))
        write_audit("vectorworld_entity_added", actor="api", details={"world_id": world_id, "entity_id": item.entity_id})
        return result
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.post("/vectorworld/worlds/{world_id}/relations", dependencies=[Depends(require_api_key)])
def add_relation(world_id: str, item: RelationCreate):
    try:
        result = runtime.add_relation(world_id, Relation(item.source, item.target, item.relation_type, item.weight))
        return result
    except KeyError as exc:
        raise HTTPException(404, str(exc))


@router.post("/vectorworld/worlds/{world_id}/kernel/step", dependencies=[Depends(require_api_key)])
def step_world(world_id: str, item: KernelStepRequest):
    try:
        parsed = {_parse_coord(k): v for k, v in item.u_by_node.items()}
        result = runtime.step(world_id, parsed)
        world = runtime.get(world_id)
        observation = create_record(SimpleNamespace(
            name=f"VectorWorld tick {result['tick']}", category="observation",
            biological_space=world.biological_space,
            description="Kernel step output; simulation-derived, not experimental evidence.",
            payload={"world_id": world_id, **result, "assay_id": world.assay_id,
                     "coordinator_id": world.coordinator_id, "flow_id": world.flow_id,
                     "argument_ids": world.argument_ids, "provenance": "vectorworld_kernel"},
        ))
        result["observation"] = observation
        write_audit("vectorworld_step", actor="api", details={"world_id": world_id, "tick": result["tick"], "observation_id": observation["id"]})
        return result
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.post("/vectorworld/worlds/{world_id}/kernel/reverse", dependencies=[Depends(require_api_key)])
def reverse_world(world_id: str):
    try:
        result = runtime.reverse(world_id)
        write_audit("vectorworld_reverse_step", actor="api", details={"world_id": world_id, "tick": result["tick"]})
        return result
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(409, str(exc))
