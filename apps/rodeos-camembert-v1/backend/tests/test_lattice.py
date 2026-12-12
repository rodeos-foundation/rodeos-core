from vectorworld import Lattice3D, NodeState

def test_node_has_48_channels_and_144_integers():
    node = NodeState.zero()
    assert len(node.channels) == 48
    assert sum(len(ch.as_tuple()) for ch in node.channels) == 144
    assert node.q == 0

def test_six_neighbors():
    lattice = Lattice3D()
    lattice.add_node((0, 0, 0))
    assert len(lattice.neighbors((0, 0, 0), existing_only=False)) == 6
