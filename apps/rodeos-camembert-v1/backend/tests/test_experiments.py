
import pytest

from vectorworld import (
    HypothesisRegistry,
    VectorEntity,
    VectorLayer,
    WorldEvolution,
)
from vectorworld.experiments import AgentExperimentSandbox


def create_experiment():
    layer = VectorLayer(dimensions=2)
    evolution = WorldEvolution(layer)

    evolution.add_entity(
        VectorEntity("entity-a", (0, 0, 0), (1, 2))
    )

    evolution.add_entity(
        VectorEntity("entity-b", (1, 0, 0), (3, 4))
    )

    source_version = evolution.version

    registry = HypothesisRegistry()
    hypothesis = registry.submit(
        world_id="test-world",
        created_from_version=source_version,
        agent_id="agent-1",
        proposal={"model": "candidate-a"},
    )

    sandbox = AgentExperimentSandbox()
    snapshot = evolution.get_snapshot(source_version)

    experiment = sandbox.create(
        hypothesis=hypothesis,
        source_snapshot=snapshot,
        dimensions=layer.dimensions,
    )

    return layer, evolution, hypothesis, sandbox, experiment


def test_experiment_starts_from_historical_snapshot():
    _, evolution, hypothesis, _, experiment = create_experiment()

    assert experiment.source_version == hypothesis.created_from_version
    assert experiment.evolution.version == 1
    assert "entity-a" in experiment.evolution.layer.entities
    assert "entity-b" in experiment.evolution.layer.entities


def test_experiment_mutations_do_not_change_original_world():
    original_layer, original_evolution, _, _, experiment = create_experiment()

    original_version = original_evolution.version
    original_features = original_layer.entities["entity-a"].features

    experiment.evolution.update_entity(
        "entity-a",
        features=(99, 99),
    )

    assert original_evolution.version == original_version
    assert original_layer.entities["entity-a"].features == original_features
    assert experiment.evolution.layer.entities["entity-a"].features == (99, 99)


def test_experiment_has_independent_relations():
    original_layer, _, _, _, experiment = create_experiment()

    from vectorworld import Relation

    experiment.evolution.add_relation(
        Relation("entity-a", "entity-b", "candidate-link")
    )

    assert len(experiment.evolution.layer.relations) == 1
    assert len(original_layer.relations) == 0


def test_experiment_rejects_wrong_source_version():
    _, evolution, hypothesis, sandbox, _ = create_experiment()

    wrong_snapshot = evolution.get_snapshot(1)

    with pytest.raises(ValueError):
        sandbox.create(
            hypothesis=hypothesis,
            source_snapshot=wrong_snapshot,
            dimensions=2,
        )


def test_experiment_rejects_terminal_hypothesis():
    _, _, hypothesis, sandbox, experiment = create_experiment()

    hypothesis.status = "rejected"

    with pytest.raises(ValueError):
        sandbox.create(
            hypothesis=hypothesis,
            source_snapshot=experiment.evolution.get_snapshot(1),
            dimensions=2,
        )


def test_experiment_records_observations():
    _, _, _, _, experiment = create_experiment()

    experiment.record_observation(
        {"metric": "prediction_error", "value": 0.25}
    )

    assert len(experiment.observations) == 1
    assert experiment.observations[0]["value"] == 0.25


def test_experiment_completion_returns_result():
    _, _, _, sandbox, experiment = create_experiment()

    result = sandbox.complete(
        experiment.experiment_id,
        metadata={"validation": "passed"},
    )

    assert result.status == "completed"
    assert result.source_version == experiment.source_version
    assert result.final_experiment_version == 1
    assert result.metadata["validation"] == "passed"


def test_failed_experiment_preserves_failure_reason():
    _, _, _, sandbox, experiment = create_experiment()

    result = sandbox.fail(
        experiment.experiment_id,
        "Candidate failed validation",
    )

    assert result.status == "failed"
    assert result.metadata["failure_reason"] == "Candidate failed validation"


def test_completed_experiment_cannot_be_modified():
    _, _, _, sandbox, experiment = create_experiment()

    sandbox.complete(experiment.experiment_id)

    with pytest.raises(ValueError):
        experiment.record_observation({"value": 1})

    with pytest.raises(ValueError):
        sandbox.complete(experiment.experiment_id)
