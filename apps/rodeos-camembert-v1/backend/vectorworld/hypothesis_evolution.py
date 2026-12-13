
"""Bridge between versioned world evolution and agent hypotheses.

This layer anchors each hypothesis to a real historical world version.
It records proposals but never applies them to the world.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .evolution import WorldEvolution
from .hypotheses import Hypothesis, HypothesisRegistry


class WorldHypothesisManager:
    def __init__(
        self,
        *,
        world_id: str,
        evolution: WorldEvolution,
        registry: HypothesisRegistry | None = None,
    ) -> None:
        if not world_id:
            raise ValueError("world_id is required")

        self.world_id = world_id
        self.evolution = evolution
        self.registry = registry or HypothesisRegistry()

    def submit(
        self,
        *,
        agent_id: str,
        proposal: dict[str, Any],
        created_from_version: int | None = None,
        rationale: str = "",
        evidence: list[dict[str, Any]] | None = None,
    ) -> Hypothesis:
        """Record a hypothesis anchored to an existing world version."""

        source_version = (
            self.evolution.version
            if created_from_version is None
            else created_from_version
        )

        # This also verifies that the requested historical version exists.
        self.evolution.get_snapshot(source_version)

        return self.registry.submit(
            world_id=self.world_id,
            created_from_version=source_version,
            agent_id=agent_id,
            proposal=proposal,
            rationale=rationale,
            evidence=evidence,
        )

    def get_context(self, hypothesis_id: str) -> dict[str, Any]:
        """Return a hypothesis and the exact world snapshot it references."""

        hypothesis = self.registry.get(hypothesis_id)

        if hypothesis.world_id != self.world_id:
            raise ValueError("Hypothesis belongs to a different world")

        snapshot = self.evolution.get_snapshot(
            hypothesis.created_from_version
        )

        return {
            "hypothesis": hypothesis.as_dict(),
            "source_version": hypothesis.created_from_version,
            "source_snapshot": deepcopy(snapshot),
        }

    def list_hypotheses(self) -> list[dict[str, Any]]:
        return [
            hypothesis.as_dict()
            for hypothesis in self.registry.list_for_world(self.world_id)
        ]
