
"""Read-only temporal queries over WorldEvolution snapshots.

This module exposes entity, relation, and neighborhood histories without
mutating the active world or changing the evolution version.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from .evolution import WorldEvolution, WorldSnapshot
from .vector_layer import Relation, VectorEntity


class TemporalHistory:
    """Query the historical state of a VectorWorld."""

    def __init__(self, evolution: WorldEvolution) -> None:
        self.evolution = evolution

    def _snapshots(self) -> list[WorldSnapshot]:
        return self.evolution.history

    def _get_snapshot(self, version: int) -> WorldSnapshot:
        for snapshot in self._snapshots():
            if snapshot.version == version:
                return snapshot
        raise KeyError(f"Unknown version: {version}")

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

    def entity_history(self, entity_id: str) -> list[dict[str, Any]]:
        """Return the entity state, including absence, at every version."""
        result = []

        for snapshot in self._snapshots():
            entity = snapshot.entities.get(entity_id)
            result.append({
                "version": snapshot.version,
                "exists": entity is not None,
                "entity": (
                    self._entity_data(entity)
                    if entity is not None
                    else None
                ),
            })

        return result

    def relation_history(
        self,
        source: str,
        target: str,
        relation_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Track matching relations across all snapshots.

        A relation is matched by its endpoints and, optionally, its type.
        Weight is reported as state, not used as the query identity.
        """
        result = []

        for snapshot in self._snapshots():
            matches = [
                relation
                for relation in snapshot.relations
                if relation.source == source
                and relation.target == target
                and (
                    relation_type is None
                    or relation.relation_type == relation_type
                )
            ]

            matches.sort(key=self._relation_key)

            result.append({
                "version": snapshot.version,
                "exists": bool(matches),
                "relations": [
                    self._relation_data(relation)
                    for relation in matches
                ],
            })

        return result

    def neighborhood_history(
        self,
        entity_id: str,
    ) -> list[dict[str, Any]]:
        """Return the entity's incident relations at every version."""
        result = []

        for snapshot in self._snapshots():
            exists = entity_id in snapshot.entities

            relations = [
                relation
                for relation in snapshot.relations
                if relation.source == entity_id
                or relation.target == entity_id
            ]
            relations.sort(key=self._relation_key)

            result.append({
                "version": snapshot.version,
                "exists": exists,
                "relations": [
                    self._relation_data(relation)
                    for relation in relations
                ],
            })

        return result

    def diff_versions(
        self,
        from_version: int,
        to_version: int,
    ) -> dict[str, Any]:
        """Describe structural differences between two snapshots.

        Relations are compared by their complete value
        (source, target, type, weight). A weight or type change therefore
        appears as a removal and an addition.
        """
        before = self._get_snapshot(from_version)
        after = self._get_snapshot(to_version)

        before_ids = set(before.entities)
        after_ids = set(after.entities)

        added_entities = sorted(after_ids - before_ids)
        removed_entities = sorted(before_ids - after_ids)

        updated_entities = []
        for entity_id in sorted(before_ids & after_ids):
            old_data = self._entity_data(before.entities[entity_id])
            new_data = self._entity_data(after.entities[entity_id])

            if old_data != new_data:
                updated_entities.append({
                    "entity_id": entity_id,
                    "before": old_data,
                    "after": new_data,
                })

        before_relations = {
            self._relation_key(relation): relation
            for relation in before.relations
        }
        after_relations = {
            self._relation_key(relation): relation
            for relation in after.relations
        }

        added_relation_keys = sorted(
            set(after_relations) - set(before_relations)
        )
        removed_relation_keys = sorted(
            set(before_relations) - set(after_relations)
        )

        return {
            "from_version": from_version,
            "to_version": to_version,
            "entities": {
                "added": [
                    self._entity_data(after.entities[entity_id])
                    for entity_id in added_entities
                ],
                "removed": [
                    self._entity_data(before.entities[entity_id])
                    for entity_id in removed_entities
                ],
                "updated": updated_entities,
            },
            "relations": {
                "added": [
                    self._relation_data(after_relations[key])
                    for key in added_relation_keys
                ],
                "removed": [
                    self._relation_data(before_relations[key])
                    for key in removed_relation_keys
                ],
            },
        }
