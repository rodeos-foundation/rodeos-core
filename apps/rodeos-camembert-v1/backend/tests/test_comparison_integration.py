
from datetime import datetime, timezone

from vectorworld.comparison import (
    ExperimentComparisonEngine,
    MetricDefinition,
    MetricValue,
)
from vectorworld.experiments import AgentExperiment
from vectorworld.evolution import WorldEvolution
from vectorworld.vector_layer import VectorLayer


def make_experiment(experiment_id):
    evolution = WorldEvolution(VectorLayer(dimensions=2))

    return AgentExperiment(
        experiment_id=experiment_id,
        hypothesis_id="hypothesis-1",
        world_id="world-1",
        source_version=5,
        evolution=evolution,
        created_at=datetime.now(timezone.utc).isoformat(),
        status="completed",
    )


def test_comparison_accepts_real_agent_experiments():
    experiment_a = make_experiment("experiment-a")
    experiment_b = make_experiment("experiment-b")

    metrics = {
        "experiment-a": [
            MetricValue(
                MetricDefinition(
                    name="prediction_error",
                    direction="lower",
                ),
                0.30,
            )
        ],
        "experiment-b": [
            MetricValue(
                MetricDefinition(
                    name="prediction_error",
                    direction="lower",
                ),
                0.20,
            )
        ],
    }

    result = ExperimentComparisonEngine().compare(
        [experiment_a, experiment_b],
        metrics,
    )

    assert result.world_id == "world-1"
    assert result.source_version == 5
    assert len(result.differences) == 1
    assert abs(result.differences[0].difference - (-0.10)) < 1e-9


def test_comparison_does_not_mutate_experiments():
    experiment_a = make_experiment("experiment-a")
    experiment_b = make_experiment("experiment-b")

    original_versions = (
        experiment_a.evolution.version,
        experiment_b.evolution.version,
    )

    metrics = {
        "experiment-a": [
            MetricValue(MetricDefinition("score"), 10)
        ],
        "experiment-b": [
            MetricValue(MetricDefinition("score"), 12)
        ],
    }

    ExperimentComparisonEngine().compare(
        [experiment_a, experiment_b],
        metrics,
    )

    assert experiment_a.evolution.version == original_versions[0]
    assert experiment_b.evolution.version == original_versions[1]
