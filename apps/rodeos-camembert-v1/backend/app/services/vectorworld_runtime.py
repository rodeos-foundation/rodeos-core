
"""Process-local VectorWorld runtime with versioned structural evolution."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from vectorworld import (
    Lattice3D,
    NodeState,
    ReversibleKernel,
    VectorEntity,
    Relation,
    VectorLayer,
    WorldEvolution,
)


@dataclass
class WorldSession:
    world_id: str
    dimensions: int
    biological_space: str
    coordinator_id: int | None
    assay_id: int
    argument_ids: list[int]
    flow_id: int | None
    lattice: Lattice3D
    vector_layer: VectorLayer
    kernel: ReversibleKernel
    evolution: WorldEvolution
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "world_id": self.world_id,
            "dimensions": self.dimensions,
            "biological_space": self.biological_space,
            "coordinator_id": self.coordinator_id,
            "assay_id": self.assay_id,
            "argument_ids": self.argument_ids,
            "flow_id": self.flow_id,
            "tick": self.kernel.tick,
            "evolution_version": self.evolution.version,
            "evolution_history": self.evolution.history_summary(),
            "lattice": {
                "nodes": [
                    {
                        "coord": list(coord),
                        "channels": node.as_tuples(),
                        "q": node.q,
                    }
                    for coord, node in sorted(self.lattice.nodes.items())
                ],
                "total_q": self.lattice.total_q(),
            },
            "entities": [
                {
                    "entity_id": entity.entity_id,
                    "position": list(entity.position),
                    "features": list(entity.features),
                    "metadata": entity.metadata,
                }
                for entity in self.vector_layer.entities.values()
            ],
            "relations": [
                {
                    "source": relation.source,
                    "target": relation.target,
                    "relation_type": relation.relation_type,
                    "weight": relation.weight,
                }
                for relation in sorted(
                    self.vector_layer.relations,
                    key=lambda item: (
                        item.source,
                        item.target,
                        item.relation_type,
                    ),
                )
            ],
            "metadata": self.metadata,
        }


class VectorWorldRuntime:
    def __init__(self) -> None:
        self.worlds: dict[str, WorldSession] = {}

    def create_world(
        self,
        *,
        dimensions: int,
        biological_space: str,
        coordinator_id: int | None,
        assay_id: int,
        argument_ids: list[int],
        flow_id: int | None,
        node_coords: list[tuple[int, int, int]],
    ) -> WorldSession:
        lattice = Lattice3D()

        for coord in node_coords:
            lattice.add_node(coord, NodeState.zero())

        if not lattice.nodes:
            lattice.add_node((0, 0, 0), NodeState.zero())

        world_id = str(uuid4())

        vector_layer = VectorLayer(dimensions=dimensions)
        evolution = WorldEvolution(vector_layer)

        session = WorldSession(
            world_id=world_id,
            dimensions=dimensions,
            biological_space=biological_space,
            coordinator_id=coordinator_id,
            assay_id=assay_id,
            argument_ids=argument_ids,
            flow_id=flow_id,
            lattice=lattice,
            vector_layer=vector_layer,
            kernel=ReversibleKernel(lattice=lattice),
            evolution=evolution,
        )

        self.worlds[world_id] = session
        return session

    def get(self, world_id: str) -> WorldSession:
        try:
            return self.worlds[world_id]
        except KeyError:
            raise KeyError(f"Unknown or expired world_id: {world_id}")

    def add_entity(
        self,
        world_id: str,
        entity: VectorEntity,
    ) -> dict[str, Any]:
        world = self.get(world_id)
        world.evolution.add_entity(entity)

        return {
            "entity_id": entity.entity_id,
            "position": list(entity.position),
            "features": list(entity.features),
            "metadata": entity.metadata,
            "evolution_version": world.evolution.version,
        }

    def add_relation(
        self,
        world_id: str,
        relation: Relation,
    ) -> dict[str, Any]:
        world = self.get(world_id)
        world.evolution.add_relation(relation)

        return {
            "source": relation.source,
            "target": relation.target,
            "relation_type": relation.relation_type,
            "weight": relation.weight,
            "evolution_version": world.evolution.version,
        }

    def step(
        self,
        world_id: str,
        u_by_node: dict[tuple[int, int, int], list[int]],
    ) -> dict[str, Any]:
        world = self.get(world_id)
        record = world.kernel.step(u_by_node)

        return {
            "tick": world.kernel.tick,
            "q_before": record.q_before,
            "q_after": record.q_after,
            "total_q": world.lattice.total_q(),
            "witnesses_recorded": sum(
                len(item.quotient_witnesses)
                for item in record.rule3_records.values()
            ),
        }

    def reverse(self, world_id: str) -> dict[str, Any]:
        world = self.get(world_id)
        world.kernel.reverse_step()

        return {
            "tick": world.kernel.tick,
            "total_q": world.lattice.total_q(),
            "reversed": True,
        }


# Shared process-local runtime instance.
# This must remain outside the VectorWorldRuntime class.
runtime = VectorWorldRuntime()
