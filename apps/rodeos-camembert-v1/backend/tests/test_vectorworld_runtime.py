from vectorworld import VectorEntity, Relation
from app.services.vectorworld_runtime import VectorWorldRuntime


def test_world_entity_relation_and_reversible_kernel_tick():
    runtime = VectorWorldRuntime()
    world = runtime.create_world(
        dimensions=3, biological_space="preclinical_simulated",
        coordinator_id=None, assay_id=1, argument_ids=[], flow_id=None,
        node_coords=[(0, 0, 0)],
    )
    runtime.add_entity(world.world_id, VectorEntity("rat", (0, 0, 0), (1, 2, 3)))
    runtime.add_entity(world.world_id, VectorEntity("marker", (1, 0, 0), (3, 2, 1)))
    runtime.add_relation(world.world_id, Relation("rat", "marker", "has_marker", 1))

    before = world.lattice.snapshot()
    result = runtime.step(world.world_id, {(0, 0, 0): [6] * 48})
    assert result["tick"] == 1
    assert result["witnesses_recorded"] == 48
    runtime.reverse(world.world_id)
    assert world.kernel.tick == 0
    assert world.lattice.snapshot() == before
    assert len(world.vector_layer.related_to("rat")) == 1
