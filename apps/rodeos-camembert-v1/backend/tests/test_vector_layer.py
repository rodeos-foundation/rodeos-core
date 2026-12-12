from vectorworld import VectorEntity, Relation, VectorLayer

def test_entities_and_relations():
    layer = VectorLayer(dimensions=4)
    layer.add_entity(VectorEntity("ligand", (0, 0, 0), (1, 2, 3, 4)))
    layer.add_entity(VectorEntity("protein", (1, 0, 0), (4, 3, 2, 1)))
    layer.add_relation(Relation("ligand", "protein", "binds", 1))
    assert len(layer.related_to("ligand")) == 1
