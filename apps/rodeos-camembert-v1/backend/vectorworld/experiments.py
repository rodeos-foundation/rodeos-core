
"""Isolated experiment environments for VectorWorld agents.

Each experiment starts from an immutable historical source snapshot.
Mutations affect only the experiment's private world.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from .evolution import WorldEvolution
from .hypotheses import Hypothesis
from .vector_layer import VectorLayer


@dataclass
class ExperimentResult:
    experiment_id: str
    hypothesis_id: str
    world_id: str
    source_version: int
    initial_experiment_version: int
    final_experiment_version: int
    status: str
    created_at: str
    completed_at: str | None = None
    observations: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentExperiment:
    experiment_id: str
    hypothesis_id: str
    world_id: str
    source_version: int
    evolution: WorldEvolution
    created_at: str
    status: str = "running"
    observations: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def record_observation(
        self,
        observation: dict[str, Any],
    ) -> None:
        if self.status != "running":
            raise ValueError("Cannot observe a non-running experiment")

        self.observations.append(deepcopy(observation))

    def result(self) -> ExperimentResult:
        return ExperimentResult(
            experiment_id=self.experiment_id,
            hypothesis_id=self.hypothesis_id,
            world_id=self.world_id,
            source_version=self.source_version,
            initial_experiment_version=1,
            final_experiment_version=self.evolution.version,
            status=self.status,
            created_at=self.created_at,
            completed_at=(
                datetime.now(timezone.utc).isoformat()
                if self.status != "running"
                else None
            ),
            observations=deepcopy(self.observations),
            metadata=deepcopy(self.metadata),
        )


class AgentExperimentSandbox:
    """Create and manage isolated experiments from world hypotheses."""

    def __init__(self) -> None:
        self.experiments: dict[str, AgentExperiment] = {}

    def create(
        self,
        *,
        hypothesis: Hypothesis,
        source_snapshot: Any,
        dimensions: int,
    ) -> AgentExperiment:
        if hypothesis.status not in {"proposed", "testing"}:
            raise ValueError(
                "Hypothesis must be proposed or testing to start an experiment"
            )

        if source_snapshot.version != hypothesis.created_from_version:
            raise ValueError(
                "Source snapshot version does not match hypothesis version"
            )

        if dimensions < 1:
            raise ValueError("dimensions must be >= 1")

        # Construct a completely independent layer from the historical snapshot.
        layer = VectorLayer(
            dimensions=dimensions,
            entities=deepcopy(source_snapshot.entities),
            relations=deepcopy(source_snapshot.relations),
        )

        # Validate the copied source world.
        for entity in layer.entities.values():
            entity.validate(layer.dimensions)

        for relation in layer.relations:
            if (
                relation.source not in layer.entities
                or relation.target not in layer.entities
            ):
                raise ValueError("Source snapshot contains an invalid relation")

        experiment_id = str(uuid4())
        created_at = datetime.now(timezone.utc).isoformat()

        evolution = WorldEvolution(layer)

        experiment = AgentExperiment(
            experiment_id=experiment_id,
            hypothesis_id=hypothesis.hypothesis_id,
            world_id=hypothesis.world_id,
            source_version=source_snapshot.version,
            evolution=evolution,
            created_at=created_at,
        )

        self.experiments[experiment_id] = experiment
        return experiment

    def get(self, experiment_id: str) -> AgentExperiment:
        try:
            return self.experiments[experiment_id]
        except KeyError:
            raise KeyError(f"Unknown experiment: {experiment_id}")

    def complete(
        self,
        experiment_id: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> ExperimentResult:
        experiment = self.get(experiment_id)

        if experiment.status != "running":
            raise ValueError("Experiment is not running")

        experiment.status = "completed"

        if metadata is not None:
            experiment.metadata.update(deepcopy(metadata))

        return experiment.result()

    def fail(
        self,
        experiment_id: str,
        reason: str,
    ) -> ExperimentResult:
        experiment = self.get(experiment_id)

        if experiment.status != "running":
            raise ValueError("Experiment is not running")

        experiment.status = "failed"
        experiment.metadata["failure_reason"] = reason

        return experiment.result()
