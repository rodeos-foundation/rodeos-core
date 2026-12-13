
import pytest

from vectorworld import VectorEntity, VectorLayer, WorldEvolution
from vectorworld.hypothesis_evolution import WorldHypothesisManager


def create_manager():
    layer = VectorLayer(dimensions=2)
    evolution = WorldEvolution(layer)

    manager = WorldHypothesisManager(
        world_id="test-world",
        evolution=evolution,
    )

    return layer, evolution, manager


def test_hypothesis_is_anchored_to_current_world_version():
    layer, evolution, manager = create_manager()

    evolution.add_entity(
        VectorEntity("entity-a", (0, 0, 0), (1, 2))
    )

    source_version = evolution.version

    hypothesis = manager.submit(
        agent_id="agent-1",
        proposal={"model": "candidate-a"},
    )

    assert hypothesis.created_from_version == source_version
    assert hypothesis.world_id == "test-world"


def test_hypothesis_keeps_original_snapshot_after_world_evolves():
    layer, evolution, manager = create_manager()

    evolution.add_entity(
        VectorEntity("entity-a", (0, 0, 0), (1, 2))
    )

    source_version = evolution.version
    original_snapshot = evolution.get_snapshot(source_version)

    hypothesis = manager.submit(
        agent_id="agent-1",
        proposal={"model": "candidate-a"},
    )

    evolution.update_entity(
        "entity-a",
        features=(9, 9),
    )

    context = manager.get_context(hypothesis.hypothesis_id)

    assert context["source_version"] == source_version
    assert context["source_snapshot"] == original_snapshot
    assert evolution.version > source_version


def test_submitting_hypothesis_does_not_mutate_world():
    layer, evolution, manager = create_manager()

    evolution.add_entity(
        VectorEntity("entity-a", (0, 0, 0), (1, 2))
    )

    version_before = evolution.version
    snapshot_before = evolution.get_snapshot(version_before)

    manager.submit(
        agent_id="agent-1",
        proposal={"operation": "change_vector"},
    )

    assert evolution.version == version_before
    assert evolution.get_snapshot(version_before) == snapshot_before
    assert list(layer.entities["entity-a"].features) == [1, 2]


def test_hypothesis_cannot_reference_nonexistent_version():
    _, evolution, manager = create_manager()

    with pytest.raises(KeyError):
        manager.submit(
            agent_id="agent-1",
            proposal={"model": "candidate-a"},
            created_from_version=999,
        )


def test_manager_rejects_hypothesis_from_another_world():
    _, evolution, manager = create_manager()

    other_manager = WorldHypothesisManager(
        world_id="other-world",
        evolution=evolution,
        registry=manager.registry,
    )

    hypothesis = manager.submit(
        agent_id="agent-1",
        proposal={"model": "candidate-a"},
    )

    with pytest.raises(ValueError):
        other_manager.get_context(hypothesis.hypothesis_id)


def test_multiple_competing_hypotheses_can_share_source_version():
    _, evolution, manager = create_manager()

    source_version = evolution.version

    first = manager.submit(
        agent_id="agent-1",
        proposal={"model": "model-a"},
    )

    second = manager.submit(
        agent_id="agent-2",
        proposal={"model": "model-b"},
    )

    assert first.hypothesis_id != second.hypothesis_id
    assert first.created_from_version == source_version
    assert second.created_from_version == source_version

    hypotheses = manager.list_hypotheses()

    assert len(hypotheses) == 2
