
"""Comparison engine for isolated VectorWorld experiments.

Compares completed experiments that originate from the same world version.

The engine does not define a universal fitness function and does not rank
experiments. It preserves metric definitions and reports pairwise differences.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import isfinite
from typing import Any, Iterable


VALID_DIRECTIONS = {"higher", "lower", "neutral"}


@dataclass(frozen=True)
class MetricDefinition:
    name: str
    direction: str = "neutral"
    unit: str | None = None
    definition: str | None = None

    def validate(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Metric name cannot be empty")

        if self.direction not in VALID_DIRECTIONS:
            raise ValueError(
                f"Invalid metric direction: {self.direction}"
            )


@dataclass
class MetricValue:
    definition: MetricDefinition
    value: int | float
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        self.definition.validate()

        if isinstance(self.value, bool) or not isinstance(
            self.value, (int, float)
        ):
            raise ValueError(
                f"Metric '{self.definition.name}' must have a numeric value"
            )

        if not isfinite(float(self.value)):
            raise ValueError(
                f"Metric '{self.definition.name}' must be finite"
            )


@dataclass
class MetricDifference:
    metric_name: str
    baseline_experiment_id: str
    compared_experiment_id: str
    baseline_value: int | float
    compared_value: int | float
    difference: int | float
    direction: str
    unit: str | None = None


@dataclass
class ExperimentComparison:
    comparison_id: str
    world_id: str
    source_version: int
    experiment_ids: list[str]
    metrics: dict[str, dict[str, Any]]
    differences: list[MetricDifference]
    created_at: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "comparison_id": self.comparison_id,
            "world_id": self.world_id,
            "source_version": self.source_version,
            "experiment_ids": list(self.experiment_ids),
            "metrics": deepcopy(self.metrics),
            "differences": [
                {
                    "metric_name": item.metric_name,
                    "baseline_experiment_id": item.baseline_experiment_id,
                    "compared_experiment_id": item.compared_experiment_id,
                    "baseline_value": item.baseline_value,
                    "compared_value": item.compared_value,
                    "difference": item.difference,
                    "direction": item.direction,
                    "unit": item.unit,
                }
                for item in self.differences
            ],
            "created_at": self.created_at,
            "metadata": deepcopy(self.metadata),
        }


class ExperimentComparisonEngine:
    """Compare completed experiments without imposing a fitness function."""

    def compare(
        self,
        experiments: Iterable[Any],
        metrics: dict[str, list[MetricValue | dict[str, Any]]],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> ExperimentComparison:
        experiments = list(experiments)

        if len(experiments) < 2:
            raise ValueError("At least two experiments are required")

        experiment_ids = [item.experiment_id for item in experiments]

        if len(set(experiment_ids)) != len(experiment_ids):
            raise ValueError("Duplicate experiment IDs are not allowed")

        for experiment in experiments:
            if experiment.status != "completed":
                raise ValueError(
                    f"Experiment {experiment.experiment_id} is not completed"
                )

        world_ids = {item.world_id for item in experiments}
        source_versions = {item.source_version for item in experiments}

        if len(world_ids) != 1:
            raise ValueError(
                "Experiments must belong to the same world"
            )

        if len(source_versions) != 1:
            raise ValueError(
                "Experiments must originate from the same source version"
            )

        expected_ids = set(experiment_ids)

        if set(metrics) != expected_ids:
            raise ValueError(
                "Metrics must be provided for every experiment and no others"
            )

        normalized = {
            experiment_id: self._normalize_metrics(values)
            for experiment_id, values in metrics.items()
        }

        metric_names = set(normalized[experiment_ids[0]])

        for experiment_id in experiment_ids[1:]:
            if set(normalized[experiment_id]) != metric_names:
                raise ValueError(
                    "All experiments must provide the same metric names"
                )

        self._validate_compatible_definitions(normalized, metric_names)

        baseline_id = experiment_ids[0]
        baseline_metrics = normalized[baseline_id]

        metric_output: dict[str, dict[str, Any]] = {}
        differences: list[MetricDifference] = []

        for metric_name in sorted(metric_names):
            baseline = baseline_metrics[metric_name]

            values_by_experiment = {
                experiment_id: normalized[experiment_id][metric_name].value
                for experiment_id in experiment_ids
            }

            metric_output[metric_name] = {
                "definition": {
                    "name": baseline.definition.name,
                    "direction": baseline.definition.direction,
                    "unit": baseline.definition.unit,
                    "description": baseline.definition.definition,
                },
                "values": values_by_experiment,
            }

            for experiment_id in experiment_ids[1:]:
                compared = normalized[experiment_id][metric_name]

                differences.append(
                    MetricDifference(
                        metric_name=metric_name,
                        baseline_experiment_id=baseline_id,
                        compared_experiment_id=experiment_id,
                        baseline_value=baseline.value,
                        compared_value=compared.value,
                        difference=compared.value - baseline.value,
                        direction=baseline.definition.direction,
                        unit=baseline.definition.unit,
                    )
                )

        return ExperimentComparison(
            comparison_id=self._new_id(),
            world_id=next(iter(world_ids)),
            source_version=next(iter(source_versions)),
            experiment_ids=experiment_ids,
            metrics=metric_output,
            differences=differences,
            created_at=datetime.now(timezone.utc).isoformat(),
            metadata=deepcopy(metadata or {}),
        )

    @staticmethod
    def _normalize_metrics(
        values: list[MetricValue | dict[str, Any]],
    ) -> dict[str, MetricValue]:
        result: dict[str, MetricValue] = {}

        for item in values:
            if isinstance(item, MetricValue):
                metric = deepcopy(item)

            elif isinstance(item, dict):
                definition_data = item.get("definition")

                if isinstance(definition_data, MetricDefinition):
                    definition = deepcopy(definition_data)
                elif isinstance(definition_data, dict):
                    definition = MetricDefinition(**definition_data)
                else:
                    raise ValueError(
                        "Metric dictionary requires a definition object"
                    )

                metric = MetricValue(
                    definition=definition,
                    value=item.get("value"),
                    metadata=deepcopy(item.get("metadata", {})),
                )

            else:
                raise TypeError("Unsupported metric representation")

            metric.validate()
            name = metric.definition.name

            if name in result:
                raise ValueError(f"Duplicate metric: {name}")

            result[name] = metric

        return result

    @staticmethod
    def _validate_compatible_definitions(
        normalized: dict[str, dict[str, MetricValue]],
        metric_names: set[str],
    ) -> None:
        experiment_ids = list(normalized)

        for metric_name in metric_names:
            reference = normalized[experiment_ids[0]][metric_name].definition

            for experiment_id in experiment_ids[1:]:
                candidate = normalized[experiment_id][metric_name].definition

                if candidate != reference:
                    raise ValueError(
                        f"Incompatible definitions for metric '{metric_name}'"
                    )

    @staticmethod
    def _new_id() -> str:
        from uuid import uuid4
        return str(uuid4())
