from dataclasses import dataclass
from typing import Iterable

@dataclass(frozen=True)
class ChannelState:
    a: int
    b: int
    r: int

    def __post_init__(self):
        if self.a not in (1, 2):
            raise ValueError(f"a must be 1 or 2, got {self.a}")
        if self.b not in (1, 2):
            raise ValueError(f"b must be 1 or 2, got {self.b}")
        if not 1 <= self.r <= 5:
            raise ValueError(f"r must be in 1..5, got {self.r}")

    @property
    def occupation(self) -> int:
        return self.b - 1

    def as_tuple(self):
        return self.a, self.b, self.r


@dataclass
class NodeState:
    channels: list[ChannelState]
    CHANNELS_PER_FACE = 8
    FACE_COUNT = 6
    CHANNEL_COUNT = 48

    def __post_init__(self):
        if len(self.channels) != self.CHANNEL_COUNT:
            raise ValueError("A node must contain exactly 48 channels")

    @classmethod
    def zero(cls):
        return cls([ChannelState(1, 1, 1) for _ in range(48)])

    @classmethod
    def from_iterable(cls, values: Iterable[tuple[int, int, int]]):
        return cls([ChannelState(*v) for v in values])

    @property
    def q(self) -> int:
        return sum(c.occupation for c in self.channels)

    def copy(self):
        return NodeState(list(self.channels))

    def as_tuples(self):
        return [c.as_tuple() for c in self.channels]
