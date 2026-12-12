from dataclasses import dataclass, field
from .state import NodeState

Coord = tuple[int, int, int]
DIRECTIONS = (
    (1, 0, 0), (-1, 0, 0),
    (0, 1, 0), (0, -1, 0),
    (0, 0, 1), (0, 0, -1),
)

@dataclass
class Lattice3D:
    nodes: dict[Coord, NodeState] = field(default_factory=dict)

    def add_node(self, coord: Coord, state: NodeState | None = None):
        if len(coord) != 3 or any(not isinstance(v, int) for v in coord):
            raise ValueError("Coordinates must be three integers")
        if coord in self.nodes:
            raise ValueError(f"Node already exists: {coord}")
        self.nodes[coord] = state.copy() if state else NodeState.zero()

    def neighbors(self, coord: Coord, existing_only=True):
        points = [
            (coord[0]+dx, coord[1]+dy, coord[2]+dz)
            for dx, dy, dz in DIRECTIONS
        ]
        return [p for p in points if p in self.nodes] if existing_only else points

    def total_q(self):
        return sum(node.q for node in self.nodes.values())

    def snapshot(self):
        return {p: n.as_tuples() for p, n in sorted(self.nodes.items())}

    def restore(self, snapshot):
        self.nodes = {p: NodeState.from_iterable(v) for p, v in snapshot.items()}
