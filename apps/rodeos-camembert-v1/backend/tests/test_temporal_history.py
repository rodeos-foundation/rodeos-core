
import pytest

from vectorworld import VectorEntity, Relation, VectorLayer
from vectorworld.evolution import WorldEvolution
from vectorworld.temporal_history import TemporalHistory


def make_history():
    layer = VectorLayer(dimensions=3)
    evolution = WorldEvolution(layer)

    evolution.add_entity(VectorEntity("A", (0, 0, 0), (1, 2, 3)))
    evolution.add_entity(VectorEntity("B", (1, 0, 0), (3, 2, 1)))
    evolution.add_relation(Relation("A", "B", "connected", 1))

    return evolution, TemporalHistory(evolution)


def test_entity_history_tracks_addition_and_update():
    evolution, history = make_history()

    evolution.update_entity("A", features=(10, 20, 30))

    records = history.entity_history("A")

    assert len(records) == 5
    assert records[1]["exists"] is True
    assert records[1]["entity"]["features"] == [1, 2, 3]
    assert records[4]["entity"]["features"] == [10, 20, 30]


def test_entity_history_tracks_removal_and_restoration():
    evolution, history = make_history()

    evolution.remove_entity("A")
    evolution.restore_version(2)

    records = history.entity_history("A")

    assert records[4]["exists"] is False
    assert records[5]["exists"] is True
    assert records[5]["entity"]["features"] == [1, 2, 3]


def test_unknown_entity_returns_absence_for_every_version():
    _, history = make_history()

    records = history.entity_history("UNKNOWN")

    assert len(records) == 4
    assert all(record["exists"] is False for record in records)
    assert all(record["entity"] is None for record in records)


def test_relation_history_tracks_weight_change():
    evolution, history = make_history()

    evolution.update_relation(
        "A",
        "B",
        "connected",
        weight=7,
    )

    records = history.relation_history("A", "B", "connected")

    assert records[3]["relations"][0]["weight"] == 1
    assert records[4]["relations"][0]["weight"] == 7


def test_relation_history_tracks_removal():
    evolution, history = make_history()

    evolution.remove_relation("A", "B", "connected")

    records = history.relation_history("A", "B", "connected")

    assert records[3]["exists"] is True
    assert records[4]["exists"] is False


def test_neighborhood_history_tracks_related_entities():
    evolution, history = make_history()

    evolution.add_entity(VectorEntity("C", (2, 0, 0), (2, 2, 2)))
    evolution.add_relation(Relation("A", "C", "secondary", 2))

    records = history.neighborhood_history("A")

    assert len(records) == 6
    assert len(records[3]["relations"]) == 1
    assert len(records[5]["relations"]) == 2


def test_version_diff_detects_entity_and_relation_changes():
    evolution, history = make_history()

    evolution.update_entity("A", features=(9, 9, 9))
    evolution.update_relation(
        "A",
        "B",
        "connected",
        new_relation_type="discovered",
        weight=5,
    )

    diff = history.diff_versions(4, 6)

    assert diff["entities"]["updated"][0]["entity_id"] == "A"
    assert len(diff["relations"]["removed"]) == 1
    assert len(diff["relations"]["added"]) == 1
    assert diff["relations"]["added"][0]["relation_type"] == "discovered"


def test_version_diff_detects_entity_addition_and_removal():
    evolution, history = make_history()

    evolution.remove_entity("A")
    evolution.add_entity(VectorEntity("C", (2, 0, 0), (3, 3, 3)))

    diff = history.diff_versions(4, 6)

    assert [e["entity_id"] for e in diff["entities"]["removed"]] == ["A"]
    assert [e["entity_id"] for e in diff["entities"]["added"]] == ["C"]


def test_unknown_version_raises_key_error():
    _, history = make_history()

    with pytest.raises(KeyError):
        history.diff_versions(1, 999)


def test_temporal_queries_do_not_mutate_world():
    evolution, history = make_history()

    original_version = evolution.version
    original_history_length = len(evolution.history)

    history.entity_history("A")
    history.relation_history("A", "B")
    history.neighborhood_history("A")
    history.diff_versions(1, 4)

    assert evolution.version == original_version
    assert len(evolution.history) == original_history_length
