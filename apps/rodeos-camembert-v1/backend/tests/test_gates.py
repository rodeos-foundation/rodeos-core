from vectorworld import ChannelState, NodeState, QuartetGate

def test_quartet_gate_is_involution():
    channels = [ChannelState(1, 1, 1) for _ in range(48)]
    channels[0] = ChannelState(1, 2, 1)
    channels[2] = ChannelState(1, 2, 1)
    node = NodeState(channels)
    gate = QuartetGate((0, 1, 2, 3), (1, 0, 3, 2))
    assert gate.apply(gate.apply(node)).as_tuples() == node.as_tuples()

def test_quartet_blocked_at_three_occupied():
    channels = [ChannelState(1, 1, 1) for _ in range(48)]
    for i in (0, 1, 2):
        channels[i] = ChannelState(1, 2, 1)
    node = NodeState(channels)
    gate = QuartetGate((0, 1, 2, 3), (1, 0, 3, 2))
    assert gate.apply(node).as_tuples() == node.as_tuples()
