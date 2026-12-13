
"""Read-only observation layer over the temporal state of VectorWorld.

TemporalObservation composes historical queries into structured observations
for agents. It does not infer relationships, assign scores, or mutate worlds.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .evolution import WorldEvolution, WorldSnapshot
from .temporal_history import TemporalHistory
from .vector_layer import Relation, VectorEntity


class TemporalObservation:
    """Build structured, read-only observations from world history."""

    def __init__(
        self,
        evolution: WorldEvolution,
        history: TemporalHistory | None = None,
    ) -> None:
        self.evolution = evolution
        self.history = history if history is not None else TemporalHistory(evolution)

    @staticmethod
    def _entity_data(entity: VectorEntity) -> dict[str, Any]:
        return {
            "entity_id": entity.entity_id,
            "position": list(entity.position),
            "features": list(entity.features),
            "metadata": deepcopy(entity.metadata),
        }

    @staticmethod
    def _relation_data(relation: Relation) -> dict[str, Any]:
        return {
            "source": relation.source,
            "target": relation.target,
            "relation_type": relation.relation_type,
            "weight": relation.weight,
        }

    @staticmethod
    def _relation_key(relation: Relation) -> tuple:
        return (
            relation.source,
            relation.target,
            relation.relation_type,
            relation.weight,
        )

    def _snapshots(self) -> list[WorldSnapshot]:
        return self.evolution.history

    def entity_observation(self, entity_id: str) -> dict[str, Any]:
        """Observe an entity and its historical neighborhood."""

        entity_history = self.history.entity_history(entity_id)
        neighborhood_history = self.history.neighborhood_history(entity_id)

        related_ids: set[str] = set()

        for record in neighborhood_history:
            for relation in record["relations"]:
                if relation["source"] == entity_id:
                    related_ids.add(relation["target"])
                elif relation["target"] == entity_id:
                    related_ids.add(relation["source"])

        related_entities = {
            related_id: self.history.entity_history(related_id)
            for related_id in sorted(related_ids)
        }

        return {
            "entity_id": entity_id,
            "versions": [
                record["version"]
                for record in entity_history
            ],
            "entity_history": deepcopy(entity_history),
            "neighborhood_history": deepcopy(neighborhood_history),
            "related_entities": deepcopy(related_entities),
        }

    def snapshot_observation(self, version: int) -> dict[str, Any]:
        """Return a complete, detached observation of one world version."""

        snapshot = self.evolution.get_snapshot(version)

        entities = {
            entity_id: self._entity_data(snapshot.entities[entity_id])
            for entity_id in sorted(snapshot.entities)
        }

        relations = [
            self._relation_data(relation)
            for relation in sorted(
                snapshot.relations,
                key=self._relation_key,
            )
        ]

        event = None

        if snapshot.event is not None:
            event = {
                "version": snapshot.event.version,
                "operation": snapshot.event.operation,
                "target_id": snapshot.event.target_id,
                "details": deepcopy(snapshot.event.details),
                "timestamp": snapshot.event.timestamp,
            }

        return {
            "version": snapshot.version,
            "timestamp": snapshot.timestamp,
            "entity_count": len(entities),
            "relation_count": len(relations),
            "entities": entities,
            "relations": relations,
            "event": event,
        }

    def world_timeline(self) -> list[dict[str, Any]]:
        """Return a chronological structural summary of world history."""

        events_by_version = {
            event["version"]: event
            for event in self.evolution.history_summary()
        }

        timeline = []

        for snapshot in self._snapshots():
            event = events_by_version.get(snapshot.version)

            timeline.append(
                {
                    "version": snapshot.version,
                    "timestamp": snapshot.timestamp,
                    "entity_count": len(snapshot.entities),
                    "relation_count": len(snapshot.relations),
                    "event": deepcopy(event),
                }
            )

        return timeline
