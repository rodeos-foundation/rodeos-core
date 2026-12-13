
import pytest

from vectorworld import (
    VectorEntity,
    Relation,
    VectorLayer,
    WorldEvolution,
    TemporalObservation,
)


def make_observation():
    layer = VectorLayer(dimensions=3)
    evolution = WorldEvolution(layer)

    evolution.add_entity(VectorEntity("A", (0, 0, 0), (1, 2, 3)))
    evolution.add_entity(VectorEntity("B", (1, 0, 0), (3, 2, 1)))
    evolution.add_relation(Relation("A", "B", "connected", 1))

    return evolution, TemporalObservation(evolution)


def test_entity_observation_includes_entity_and_neighborhood_history():
    _, observation = make_observation()

    result = observation.entity_observation("A")

    assert result["entity_id"] == "A"
    assert result["versions"] == [1, 2, 3, 4]
    assert result["entity_history"][1]["exists"] is True
    assert result["entity_history"][1]["entity"]["features"] == [1, 2, 3]
    assert result["neighborhood_history"][3]["relations"][0]["target"] == "B"


def test_entity_observation_includes_related_entity_history():
    _, observation = make_observation()

    result = observation.entity_observation("A")

    assert "B" in result["related_entities"]
    assert len(result["related_entities"]["B"]) == 4
    assert result["related_entities"]["B"][2]["entity"]["features"] == [3, 2, 1]


def test_entity_observation_tracks_neighbors_across_versions():
    evolution, observation = make_observation()

    evolution.add_entity(VectorEntity("C", (2, 0, 0), (2, 2, 2)))
    evolution.add_relation(Relation("A", "C", "secondary", 2))
    evolution.remove_relation("A", "B", "connected")

    result = observation.entity_observation("A")

    assert set(result["related_entities"]) == {"B", "C"}
    assert result["neighborhood_history"][-1]["relations"][0]["target"] == "C"


def test_unknown_entity_observation_returns_empty_neighborhood():
    _, observation = make_observation()

    result = observation.entity_observation("UNKNOWN")

    assert result["entity_id"] == "UNKNOWN"
    assert all(
        record["exists"] is False
        for record in result["entity_history"]
    )
    assert result["related_entities"] == {}
    assert all(
        record["relations"] == []
        for record in result["neighborhood_history"]
    )


def test_snapshot_observation_returns_complete_version():
    _, observation = make_observation()

    result = observation.snapshot_observation(4)

    assert result["version"] == 4
    assert result["entity_count"] == 2
    assert result["relation_count"] == 1
    assert set(result["entities"]) == {"A", "B"}
    assert result["relations"][0]["relation_type"] == "connected"
    assert result["event"]["operation"] == "add_relation"


def test_snapshot_observation_is_detached_from_world_history():
    _, observation = make_observation()

    result = observation.snapshot_observation(4)
    result["entities"]["A"]["features"][0] = 999
    result["relations"][0]["weight"] = 999

    original = observation.snapshot_observation(4)

    assert original["entities"]["A"]["features"] == [1, 2, 3]
    assert original["relations"][0]["weight"] == 1


def test_unknown_snapshot_version_raises_key_error():
    _, observation = make_observation()

    with pytest.raises(KeyError):
        observation.snapshot_observation(999)


def test_world_timeline_tracks_structural_counts_and_events():
    evolution, observation = make_observation()

    evolution.update_entity("A", features=(9, 8, 7))
    evolution.remove_relation("A", "B", "connected")

    timeline = observation.world_timeline()

    assert len(timeline) == 6
    assert timeline[0]["version"] == 1
    assert timeline[0]["entity_count"] == 0
    assert timeline[0]["relation_count"] == 0
    assert timeline[3]["entity_count"] == 2
    assert timeline[3]["relation_count"] == 1
    assert timeline[4]["event"]["operation"] == "update_entity"
    assert timeline[5]["event"]["operation"] == "remove_relation"
    assert timeline[5]["relation_count"] == 0


def test_observations_do_not_mutate_world():
    evolution, observation = make_observation()

    original_version = evolution.version
    original_history_length = len(evolution.history)

    observation.entity_observation("A")
    observation.snapshot_observation(4)
    observation.world_timeline()

    assert evolution.version == original_version
    assert len(evolution.history) == original_history_length
