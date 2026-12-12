from dataclasses import dataclass
from .state import NodeState

def validate_permutation(permutation, size):
    if len(permutation) != size or set(permutation) != set(range(size)):
        raise ValueError(f"Expected permutation of range({size})")

@dataclass(frozen=True)
class ChannelPermutation:
    # old channel i moves to new channel permutation[i]
    permutation: tuple[int, ...]

    def __post_init__(self):
        validate_permutation(self.permutation, 48)

    @property
    def inverse(self):
        inv = [0] * 48
        for old, new in enumerate(self.permutation):
            inv[new] = old
        return ChannelPermutation(tuple(inv))

    def apply(self, node: NodeState):
        out = [None] * 48
        for old, new in enumerate(self.permutation):
            out[new] = node.channels[old]
        return NodeState(out)


@dataclass(frozen=True)
class QuartetGate:
    # An involutive permutation of four channel positions.
    indices: tuple[int, int, int, int]
    permutation: tuple[int, int, int, int]

    def __post_init__(self):
        if len(set(self.indices)) != 4 or any(i < 0 or i >= 48 for i in self.indices):
            raise ValueError("Quartet requires four distinct channel indices in 0..47")
        validate_permutation(self.permutation, 4)
        if any(self.permutation[self.permutation[i]] != i for i in range(4)):
            raise ValueError("Quartet permutation must be an involution")

    def apply(self, node: NodeState):
        selected = [node.channels[i] for i in self.indices]
        if sum(ch.occupation for ch in selected) == 3:
            return node.copy()
        out = list(node.channels)
        for old_local, new_local in enumerate(self.permutation):
            out[self.indices[new_local]] = selected[old_local]
        return NodeState(out)
