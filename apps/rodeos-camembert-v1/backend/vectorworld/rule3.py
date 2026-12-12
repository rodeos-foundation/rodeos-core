from .state import ChannelState, NodeState

class Rule3DomainError(ValueError):
    pass


def rule3_forward_with_witness(channel: ChannelState, u: int):
    # ell, r_next = divmod(2*u + r, 6)
    ell, r_next = divmod(2 * int(u) + channel.r, 6)
    a_next = channel.b
    b_next = ell - channel.a
    if r_next == 0 or a_next not in (1, 2) or b_next not in (1, 2):
        raise Rule3DomainError(
            f"Output outside positive sector: ({a_next}, {b_next}, {r_next}); u={u}"
        )
    return ChannelState(a_next, b_next, r_next), ell


def rule3_inverse_with_witness(channel_next: ChannelState, u: int, ell: int):
    # Inverse of Rule 3, using the recorded quotient ell.
    a_old = int(ell) - channel_next.b
    b_old = channel_next.a
    r_old = 6 * int(ell) + channel_next.r - 2 * int(u)
    return ChannelState(a_old, b_old, r_old)


def update_node_rule3(node: NodeState, u_values: list[int]):
    if len(u_values) != 48:
        raise ValueError("Exactly 48 u values are required per node")
    outputs, witnesses = [], []
    for channel, u in zip(node.channels, u_values):
        updated, ell = rule3_forward_with_witness(channel, u)
        outputs.append(updated)
        witnesses.append(ell)
    return NodeState(outputs), witnesses


def reverse_node_rule3(node_next: NodeState, u_values, witnesses):
    if len(u_values) != 48 or len(witnesses) != 48:
        raise ValueError("u_values and witnesses must each contain 48 values")
    return NodeState([
        rule3_inverse_with_witness(ch, u, ell)
        for ch, u, ell in zip(node_next.channels, u_values, witnesses)
    ])
