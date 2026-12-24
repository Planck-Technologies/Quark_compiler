"""Quantum circuit representation."""

import operator
from collections import Counter
from collections.abc import Iterable, Iterator

import networkx as nx

from quark_compiler.gate import Gate, GateType


class Circuit:
    """An ordered list of gates on a fixed number of qubits.

    Attributes:
        num_qubits: The number of qubits in the circuit.
        num_clbits: The number of classical bits for measurement results.
        gates: A tuple of the gates, in order.
    """

    __slots__ = ("_num_qubits", "_num_clbits", "_gates")

    def __init__(
        self, num_qubits: int, num_clbits: int = 0, gates: Iterable[Gate] = ()
    ) -> None:
        """Initializes the circuit.

        Args:
            num_qubits: The number of qubits.
            num_clbits: The number of classical bits.
            gates: Gates to add, in order.

        Raises:
            ValueError: If a size is negative.
            IndexError: If a gate does not fit in the circuit.
        """
        self._num_qubits = operator.index(num_qubits)
        self._num_clbits = operator.index(num_clbits)
        if self._num_qubits < 0 or self._num_clbits < 0:
            raise ValueError("Circuit sizes must be non-negative.")
        self._gates: list[Gate] = []
        for gate in gates:
            self.add_gate(gate)

    @property
    def num_qubits(self) -> int:
        """The number of qubits in the circuit."""
        return self._num_qubits

    @property
    def num_clbits(self) -> int:
        """The number of classical bits in the circuit."""
        return self._num_clbits

    @property
    def gates(self) -> tuple[Gate, ...]:
        """The gates in the order they were added."""
        return tuple(self._gates)

    def add_gate(self, gate: Gate) -> None:
        """Adds a gate to the end of the circuit.

        Args:
            gate: The gate to add.

        Raises:
            IndexError: If a qubit or classical bit is out of bounds.
        """
        if max(gate.all_qubits) >= self._num_qubits:
            raise IndexError("Qubit index out of bounds")
        if gate.clbit is not None and gate.clbit >= self._num_clbits:
            raise IndexError("Classical bit index out of bounds")
        self._gates.append(gate)

    def with_gates(self, gates: Iterable[Gate]) -> "Circuit":
        """Returns a circuit of the same size with different gates."""
        return Circuit(self._num_qubits, self._num_clbits, gates)

    def inverse(self) -> "Circuit":
        """Returns the circuit that undoes this one.

        Raises:
            NotImplementedError: If the circuit measures or resets a qubit.
        """
        return self.with_gates(gate.inverse for gate in reversed(self._gates))

    def count_gates(self) -> Counter[GateType]:
        """Counts the gates of each type."""
        return Counter(gate.gate_type for gate in self._gates)

    def depth(self) -> int:
        """The number of layers when gates on disjoint qubits run in parallel.

        Barriers align the qubits they cover but do not add a layer.
        """
        layers: dict[int, int] = {}
        for gate in self._gates:
            layer = max(layers.get(q, 0) for q in gate.all_qubits)
            if gate.gate_type is not GateType.BARRIER:
                layer += 1
            for qubit in gate.all_qubits:
                layers[qubit] = layer
        return max(layers.values(), default=0)

    def to_dag(self) -> nx.DiGraph:
        """Converts the circuit into a graph of gate dependencies.

        Returns:
            A networkx.DiGraph where nodes are unique (idx, gate) tuples and each
            edge's "qubits" attribute is the set of qubit wires it carries.
        """
        dag = nx.DiGraph()
        last_on_wire: dict[int, tuple[int, Gate]] = {}
        for node in enumerate(self._gates):
            dag.add_node(node)
            for qubit in node[1].all_qubits:
                previous = last_on_wire.get(qubit)
                if previous is not None:
                    if not dag.has_edge(previous, node):
                        dag.add_edge(previous, node, qubits=set())
                    dag[previous][node]["qubits"].add(qubit)
                last_on_wire[qubit] = node
        return dag

    def __len__(self) -> int:
        """The number of gates."""
        return len(self._gates)

    def __iter__(self) -> Iterator[Gate]:
        """Iterates over the gates in order."""
        return iter(self.gates)

    def __eq__(self, other: object) -> bool:
        """Whether both circuits have the same size and the same gate list."""
        if not isinstance(other, Circuit):
            return NotImplemented
        return (self._num_qubits, self._num_clbits, self._gates) == (
            other._num_qubits,
            other._num_clbits,
            other._gates,
        )

    __hash__ = None  # Circuits are mutable.

    def __repr__(self) -> str:
        """A multi-line listing of the circuit."""
        header = f"Circuit(num_qubits={self._num_qubits}, num_clbits={self._num_clbits}"
        if not self._gates:
            return header + ")"
        body = "".join(f"\n    {gate}," for gate in self._gates)
        return f"{header}, gates=[{body}\n])"
