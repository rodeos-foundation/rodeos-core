
"""Versioned structural evolution for VectorWorld.

This module manages application-level changes to entities and relations.
It is deliberately independent of the reversible lattice kernel.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .vector_layer import Relation, VectorEntity, VectorLayer


@dataclass(frozen=True)
class EvolutionEvent:
    version: int
    operation: str
    target_id: str
    details: dict[str, Any]
    timestamp: str


@dataclass
class WorldSnapshot:
    version: int
    entities: dict[str, VectorEntity]
    relations: set[Relation]
    timestamp: str
    event: EvolutionEvent | None = None


class WorldEvolution:
    """Maintain versioned snapshots of a VectorLayer."""

    def __init__(self, layer: VectorLayer) -> None:
        self.layer = layer
        self.version = 0
        self.history: list[WorldSnapshot] = []
        self.events: list[EvolutionEvent] = []
        self._record("initialize", "world", {"dimensions": layer.dimensions})

    def _timestamp(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _record(
        self,
        operation: str,
        target_id: str,
        details: dict[str, Any],
    ) -> WorldSnapshot:
        self.version += 1
        timestamp = self._timestamp()

        event = EvolutionEvent(
            version=self.version,
            operation=operation,
            target_id=target_id,
            details=deepcopy(details),
            timestamp=timestamp,
        )

        snapshot = WorldSnapshot(
            version=self.version,
            entities=deepcopy(self.layer.entities),
            relations=deepcopy(self.layer.relations),
            timestamp=timestamp,
            event=event,
        )

        self.events.append(event)
        self.history.append(snapshot)
        return snapshot

    def _commit(
        self,
        candidate: VectorLayer,
        operation: str,
        target_id: str,
        details: dict[str, Any],
    ) -> WorldSnapshot:
        # Validate the complete candidate before changing the active layer.
        for entity in candidate.entities.values():
            entity.validate(candidate.dimensions)

        for relation in candidate.relations:
            if (
                relation.source not in candidate.entities
                or relation.target not in candidate.entities
            ):
                raise ValueError("Relation references a missing entity")

        self.layer.entities = candidate.entities
        self.layer.relations = candidate.relations

        return self._record(operation, target_id, details)

    def _candidate(self) -> VectorLayer:
        return deepcopy(self.layer)

    def add_entity(self, entity: VectorEntity) -> WorldSnapshot:
        candidate = self._candidate()
        candidate.add_entity(deepcopy(entity))
        return self._commit(
            candidate,
            "add_entity",
            entity.entity_id,
            {"entity": self._entity_data(entity)},
        )

    def update_entity(
        self,
        entity_id: str,
        *,
        position: tuple[int, int, int] | None = None,
        features: tuple[int, ...] | None = None,
        metadata: dict[str, str] | None = None,
    ) -> WorldSnapshot:
        candidate = self._candidate()

        if entity_id not in candidate.entities:
            raise KeyError(entity_id)

        entity = candidate.entities[entity_id]

        if position is not None:
            entity.position = tuple(position)
        if features is not None:
            entity.features = tuple(features)
        if metadata is not None:
            entity.metadata = deepcopy(metadata)

        entity.validate(candidate.dimensions)

        return self._commit(
            candidate,
            "update_entity",
            entity_id,
            {"entity": self._entity_data(entity)},
        )

    def remove_entity(self, entity_id: str) -> WorldSnapshot:
        candidate = self._candidate()

        if entity_id not in candidate.entities:
            raise KeyError(entity_id)

        del candidate.entities[entity_id]
        candidate.relations = {
            relation for relation in candidate.relations
            if relation.source != entity_id and relation.target != entity_id
        }

        return self._commit(
            candidate,
            "remove_entity",
            entity_id,
            {},
        )

    def add_relation(self, relation: Relation) -> WorldSnapshot:
        candidate = self._candidate()
        candidate.add_relation(deepcopy(relation))

        return self._commit(
            candidate,
            "add_relation",
            f"{relation.source}->{relation.target}",
            {"relation": self._relation_data(relation)},
        )

    def update_relation(
        self,
        source: str,
        target: str,
        relation_type: str,
        *,
        new_relation_type: str | None = None,
        weight: int | None = None,
    ) -> WorldSnapshot:
        candidate = self._candidate()

        old_relation = Relation(source, target, relation_type)
        matches = [
            relation for relation in candidate.relations
            if relation.source == source
            and relation.target == target
            and relation.relation_type == relation_type
        ]

        if not matches:
            raise KeyError((source, target, relation_type))

        old_relation = matches[0]
        candidate.relations.remove(old_relation)

        updated = Relation(
            source=source,
            target=target,
            relation_type=(
                new_relation_type
                if new_relation_type is not None
                else old_relation.relation_type
            ),
            weight=weight if weight is not None else old_relation.weight,
        )
        candidate.add_relation(updated)

        return self._commit(
            candidate,
            "update_relation",
            f"{source}->{target}",
            {
                "before": self._relation_data(old_relation),
                "after": self._relation_data(updated),
            },
        )

    def remove_relation(
        self,
        source: str,
        target: str,
        relation_type: str,
    ) -> WorldSnapshot:
        candidate = self._candidate()

        matches = {
            relation for relation in candidate.relations
            if relation.source == source
            and relation.target == target
            and relation.relation_type == relation_type
        }

        if not matches:
            raise KeyError((source, target, relation_type))

        candidate.relations.difference_update(matches)

        return self._commit(
            candidate,
            "remove_relation",
            f"{source}->{target}",
            {"removed": [self._relation_data(r) for r in matches]},
        )

    def restore_version(self, version: int) -> WorldSnapshot:
        matches = [
            snapshot for snapshot in self.history
            if snapshot.version == version
        ]

        if not matches:
            raise KeyError(f"Unknown version: {version}")

        source = matches[0]
        candidate = VectorLayer(
            dimensions=self.layer.dimensions,
            entities=deepcopy(source.entities),
            relations=deepcopy(source.relations),
        )

        # Restoring creates a new version; history is never erased.
        return self._commit(
            candidate,
            "restore_version",
            str(version),
            {"restored_from_version": version},
        )

    def get_snapshot(self, version: int) -> WorldSnapshot:
        for snapshot in self.history:
            if snapshot.version == version:
                return deepcopy(snapshot)
        raise KeyError(f"Unknown version: {version}")

    def history_summary(self) -> list[dict[str, Any]]:
        return [
            {
                "version": event.version,
                "operation": event.operation,
                "target_id": event.target_id,
                "timestamp": event.timestamp,
                "details": deepcopy(event.details),
            }
            for event in self.events
        ]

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
