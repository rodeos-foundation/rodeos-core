from dataclasses import dataclass, field
from .gates import ChannelPermutation, QuartetGate
from .lattice import Coord, Lattice3D
from .rule3 import update_node_rule3, reverse_node_rule3

@dataclass
class NodeRule3Record:
    u_values: list[int]
    quotient_witnesses: list[int]

@dataclass
class TickRecord:
    q_before: int
    q_after: int
    rule3_records: dict[Coord, NodeRule3Record]

@dataclass
class ReversibleKernel:
    """
    Configurable reversible scaffold.

    Current placeholder schedule:
      forward: Rule3 -> onsite permutation -> quartet gates
      reverse: quartet gates (reverse order) -> inverse onsite permutation
               -> inverse Rule3

    Replace this schedule with the exact original MODEL.md schedule before
    calling the result a faithful implementation of the source model.
    """
    lattice: Lattice3D
    onsite_permutations: dict[Coord, ChannelPermutation] = field(default_factory=dict)
    quartet_gates: dict[Coord, list[QuartetGate]] = field(default_factory=dict)
    history: list[TickRecord] = field(default_factory=list)
    tick: int = 0

    def step(self, u_by_node):
        if set(u_by_node) != set(self.lattice.nodes):
            raise ValueError("Supply exactly one 48-value u vector per lattice node")

        q_before = self.lattice.total_q()
        records, updated = {}, {}

        # Synchronous Rule 3 update.
        for coord in sorted(self.lattice.nodes):
            node, witnesses = update_node_rule3(
                self.lattice.nodes[coord], u_by_node[coord]
            )
            updated[coord] = node
            records[coord] = NodeRule3Record(list(u_by_node[coord]), witnesses)
        self.lattice.nodes = updated

        for coord, permutation in self.onsite_permutations.items():
            self.lattice.nodes[coord] = permutation.apply(self.lattice.nodes[coord])

        for coord, gates in self.quartet_gates.items():
            node = self.lattice.nodes[coord]
            for gate in gates:
                node = gate.apply(node)
            self.lattice.nodes[coord] = node

        q_after = self.lattice.total_q()
        record = TickRecord(q_before, q_after, records)
        self.history.append(record)
        self.tick += 1
        return record

    def reverse_step(self):
        if not self.history:
            raise ValueError("No recorded tick to reverse")
        record = self.history.pop()

        for coord, gates in self.quartet_gates.items():
            node = self.lattice.nodes[coord]
            for gate in reversed(gates):
                node = gate.apply(node)  # each configured quartet gate is an involution
            self.lattice.nodes[coord] = node

        for coord, permutation in self.onsite_permutations.items():
            self.lattice.nodes[coord] = permutation.inverse.apply(self.lattice.nodes[coord])

        restored = {}
        for coord in sorted(self.lattice.nodes):
            item = record.rule3_records[coord]
            restored[coord] = reverse_node_rule3(
                self.lattice.nodes[coord], item.u_values, item.quotient_witnesses
            )
        self.lattice.nodes = restored
        self.tick -= 1
