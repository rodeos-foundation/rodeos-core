
import pytest

from vectorworld import VectorEntity, Relation, VectorLayer
from vectorworld.evolution import WorldEvolution


def make_evolution():
    layer = VectorLayer(dimensions=4)
    evolution = WorldEvolution(layer)

    evolution.add_entity(
        VectorEntity("A", (0, 0, 0), (1, 2, 3, 4))
    )
    evolution.add_entity(
        VectorEntity("B", (1, 0, 0), (4, 3, 2, 1))
    )
    evolution.add_relation(
        Relation("A", "B", "initial_connection", 1)
    )

    return evolution


def test_evolution_creates_versioned_history():
    evolution = make_evolution()

    assert evolution.version == 4
    assert len(evolution.history) == 4
    assert len(evolution.events) == 4


def test_entity_update_preserves_previous_snapshot():
    evolution = make_evolution()

    evolution.update_entity(
        "A",
        features=(10, 20, 30, 40),
        position=(2, 3, 4),
    )

    assert evolution.version == 5
    assert evolution.layer.entities["A"].features == (10, 20, 30, 40)

    previous = evolution.get_snapshot(2)
    assert previous.entities["A"].features == (1, 2, 3, 4)
    assert previous.entities["A"].position == (0, 0, 0)


def test_relation_can_evolve():
    evolution = make_evolution()

    evolution.update_relation(
        "A",
        "B",
        "initial_connection",
        new_relation_type="discovered_relation",
        weight=7,
    )

    relations = evolution.layer.related_to("A")

    assert len(relations) == 1
    assert relations[0].relation_type == "discovered_relation"
    assert relations[0].weight == 7


def test_restore_creates_new_version_without_erasing_history():
    evolution = make_evolution()

    evolution.update_entity("A", features=(9, 9, 9, 9))
    evolution.restore_version(2)

    assert evolution.version == 6
    assert evolution.layer.entities["A"].features == (1, 2, 3, 4)

    assert len(evolution.history) == 6
    assert evolution.history[-1].event.operation == "restore_version"
    assert evolution.history[-1].event.details["restored_from_version"] == 2

    # The version that existed before restoration remains available.
    assert evolution.get_snapshot(5).entities["A"].features == (9, 9, 9, 9)


def test_invalid_update_does_not_change_active_world_or_version():
    evolution = make_evolution()

    original_version = evolution.version
    original_features = evolution.layer.entities["A"].features

    with pytest.raises(ValueError):
        evolution.update_entity("A", features=(1, 2))

    assert evolution.version == original_version
    assert evolution.layer.entities["A"].features == original_features


def test_removing_entity_also_removes_its_relations():
    evolution = make_evolution()

    evolution.remove_entity("A")

    assert "A" not in evolution.layer.entities
    assert len(evolution.layer.relations) == 0
