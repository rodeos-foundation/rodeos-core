
from vectorworld import VectorEntity, Relation
from app.services.vectorworld_runtime import VectorWorldRuntime


def create_world(runtime):
    return runtime.create_world(
        dimensions=3,
        biological_space="preclinical_simulated",
        coordinator_id=None,
        assay_id=1,
        argument_ids=[],
        flow_id=None,
        node_coords=[(0, 0, 0)],
    )


def test_world_entity_relation_and_reversible_kernel_tick():
    runtime = VectorWorldRuntime()
    world = create_world(runtime)

    runtime.add_entity(
        world.world_id,
        VectorEntity("rat", (0, 0, 0), (1, 2, 3)),
    )
    runtime.add_entity(
        world.world_id,
        VectorEntity("marker", (1, 0, 0), (3, 2, 1)),
    )
    runtime.add_relation(
        world.world_id,
        Relation("rat", "marker", "has_marker", 1),
    )

    before = world.lattice.snapshot()
    result = runtime.step(world.world_id, {(0, 0, 0): [6] * 48})

    assert result["tick"] == 1
    assert result["witnesses_recorded"] == 48

    runtime.reverse(world.world_id)

    assert world.kernel.tick == 0
    assert world.lattice.snapshot() == before
    assert len(world.vector_layer.related_to("rat")) == 1


def test_runtime_tracks_structural_evolution():
    runtime = VectorWorldRuntime()
    world = create_world(runtime)

    assert world.evolution.version == 1

    runtime.add_entity(
        world.world_id,
        VectorEntity("A", (0, 0, 0), (1, 2, 3)),
    )
    runtime.add_entity(
        world.world_id,
        VectorEntity("B", (1, 0, 0), (3, 2, 1)),
    )
    runtime.add_relation(
        world.world_id,
        Relation("A", "B", "initial_connection", 1),
    )

    assert world.evolution.version == 4
    assert len(world.evolution.history) == 4


def test_runtime_snapshot_preserves_previous_entity_state():
    runtime = VectorWorldRuntime()
    world = create_world(runtime)

    runtime.add_entity(
        world.world_id,
        VectorEntity("A", (0, 0, 0), (1, 2, 3)),
    )

    original_snapshot = world.evolution.get_snapshot(2)

    world.evolution.update_entity(
        "A",
        features=(9, 8, 7),
        position=(2, 2, 2),
    )

    assert world.vector_layer.entities["A"].features == (9, 8, 7)
    assert original_snapshot.entities["A"].features == (1, 2, 3)
    assert original_snapshot.entities["A"].position == (0, 0, 0)


def test_world_serialization_includes_evolution_history():
    runtime = VectorWorldRuntime()
    world = create_world(runtime)

    runtime.add_entity(
        world.world_id,
        VectorEntity("A", (0, 0, 0), (1, 2, 3)),
    )

    result = world.as_dict()

    assert result["evolution_version"] == 2
    assert len(result["evolution_history"]) == 2
    assert result["evolution_history"][-1]["operation"] == "add_entity"
