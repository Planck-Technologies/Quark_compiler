"""Local optimization passes and the machinery to chain them.

Passes never modify their input and preserve the circuit up to global phase.
Gates that a pass does not touch keep their relative order.
"""

import math
from collections.abc import Iterable, Iterator, Sequence
from typing import Protocol

from quark_compiler.circuit import Circuit
from quark_compiler.gate import ANGLE_TOLERANCE, Gate, GateType


class Pass(Protocol):
    """Anything that turns a circuit into an equivalent circuit."""

    def optimize(self, circuit: Circuit) -> Circuit:
        """Returns an equivalent circuit without modifying the input."""
        ...


class PassManager:
    """Runs passes in order, optionally until none of them changes anything."""

    def __init__(self, passes: Sequence[Pass], repeat: bool = False) -> None:
        """Initializes the manager.

        Args:
            passes: The passes to run, in order.
            repeat: Whether to repeat the sequence until the circuit is stable.
                Only use this with passes that cannot undo each other.
        """
        self._passes = tuple(passes)
        self._repeat = repeat

    def optimize(self, circuit: Circuit) -> Circuit:
        """Applies the passes to a circuit."""
        while True:
            result = circuit
            for optimization_pass in self._passes:
                result = optimization_pass.optimize(result)
            if not self._repeat or result == circuit:
                return result
            circuit = result


class _Node:
    """A gate linked to its neighbors on each of its qubit wires."""

    __slots__ = ("gate", "previous", "following", "removed")

    def __init__(self, gate: Gate) -> None:
        self.gate = gate
        self.previous: dict[int, _Node] = {}
        self.following: dict[int, _Node] = {}
        self.removed = False


class _WireList:
    """A gate list with constant-time removal and per-wire navigation."""

    def __init__(self, gates: Iterable[Gate]) -> None:
        self._nodes = [_Node(gate) for gate in gates]
        last: dict[int, _Node] = {}
        for node in self._nodes:
            for qubit in node.gate.all_qubits:
                previous = last.get(qubit)
                if previous is not None:
                    node.previous[qubit] = previous
                    previous.following[qubit] = node
                last[qubit] = node

    def remove(self, node: _Node) -> None:
        """Removes a gate, joining its neighbors on every wire."""
        for qubit in node.gate.all_qubits:
            previous = node.previous.pop(qubit, None)
            following = node.following.pop(qubit, None)
            if previous is not None:
                del previous.following[qubit]
            if following is not None:
                del following.previous[qubit]
            if previous is not None and following is not None:
                previous.following[qubit] = following
                following.previous[qubit] = previous
        node.removed = True

    def __iter__(self) -> Iterator[_Node]:
        return (node for node in self._nodes if not node.removed)

    def gates(self) -> Iterator[Gate]:
        """The remaining gates in order."""
        return (node.gate for node in self)


class _Run:
    """Consecutive gates on one wire that are diagonal in the same basis."""

    __slots__ = ("basis", "size")

    def __init__(self, basis: str | None) -> None:
        self.basis = basis
        self.size = 0


class GateCancellationPass:
    """Cancels inverse gates and merges rotations that can be made adjacent.

    Every wire is divided into runs of gates that share a basis and therefore
    commute. A gate can be combined with an earlier one if that one is still in
    the latest run on all of its wires. The merged gate takes the later
    position. One sweep is enough, and its cost is linear in the circuit size.
    """

    def optimize(self, circuit: Circuit) -> Circuit:
        """Applies the pass.

        Args:
            circuit: The circuit to optimize.

        Returns:
            A new, equivalent circuit.
        """
        gates: list[Gate | None] = []
        # The runs on each wire, and for each gate the runs it belongs to.
        wires: dict[int, list[_Run]] = {}
        membership: list[dict[int, _Run]] = []
        # Remaining gates by site, latest last. Only the latest can be reached.
        by_site: dict[tuple, list[int]] = {}

        for gate in circuit:
            if gate.is_identity:
                continue
            site = gate.site
            candidates = by_site.setdefault(site, []) if site is not None else []
            if candidates:
                partner = candidates[-1]
                runs = membership[partner]
                if all(wires[qubit][-1] is run for qubit, run in runs.items()):
                    combined = gate.combine(gates[partner] or gate)
                    gates[partner] = None
                    candidates.pop()
                    if not combined:
                        for qubit, run in runs.items():
                            run.size -= 1
                            if run.size == 0:  # Reopens the run before it.
                                wires[qubit].pop()
                        continue
                    # The merged gate replaces its partner in the same runs.
                    candidates.append(len(gates))
                    gates.append(combined[0])
                    membership.append(runs)
                    continue

            runs = {}
            for qubit in gate.all_qubits:
                stack = wires.setdefault(qubit, [])
                basis = gate.basis(qubit)
                if not stack or basis is None or stack[-1].basis != basis:
                    stack.append(_Run(basis))
                stack[-1].size += 1
                runs[qubit] = stack[-1]
            candidates.append(len(gates))
            gates.append(gate)
            membership.append(runs)
        return circuit.with_gates(gate for gate in gates if gate is not None)


class HadamardConjugationPass:
    """Removes Hadamards that only change the basis of the gate between them.

    H X H becomes Z and H Z H becomes X, likewise for rotations, and H Y H
    becomes Y. A CNOT with Hadamards on both sides of both qubits is reversed.
    S and T are left alone because the result would not be a named gate.
    """

    def optimize(self, circuit: Circuit) -> Circuit:
        """Applies the pass and returns a new, equivalent circuit."""
        wires = _WireList(circuit)
        for node in wires:
            replacement = self._conjugate(node.gate)
            if replacement is None:
                continue
            around = [
                neighbors.get(qubit)
                for qubit in node.gate.all_qubits
                for neighbors in (node.previous, node.following)
            ]
            hadamards = [n for n in around if n is not None and self._is_hadamard(n)]
            if len(hadamards) == len(around):
                for hadamard in hadamards:
                    wires.remove(hadamard)
                node.gate = replacement
        return circuit.with_gates(wires.gates())

    @staticmethod
    def _is_hadamard(node: _Node) -> bool:
        return node.gate.gate_type is GateType.H and not node.gate.controls

    @staticmethod
    def _conjugate(gate: Gate) -> Gate | None:
        """The gate between Hadamards on all of its qubits, if it is supported."""
        targets, controls = gate.target_qubits, gate.controls
        if gate.gate_type is GateType.CNOT and len(controls) == 1:
            return Gate(GateType.CNOT, controls, targets)
        if controls:
            return None
        match gate.gate_type:
            case GateType.X:
                return Gate(GateType.Z, targets)
            case GateType.Z:
                return Gate(GateType.X, targets)
            case GateType.Y:
                return gate
            case GateType.RX:
                return Gate(GateType.RZ, targets, angle=gate.angle)
            case GateType.RZ:
                return Gate(GateType.RX, targets, angle=gate.angle)
            case GateType.RY:
                return gate.inverse
        return None


class NamedGatePass:
    """Replaces rotations by named gates where one exists, up to global phase.

    RZ angles that are multiples of pi/4 become Z, S, SDG, T or TDG, and RX(pi)
    and RY(pi) become X and Y.
    """

    _NAMED = {
        ("Z", 1): (GateType.T,),
        ("Z", 2): (GateType.S,),
        ("Z", 4): (GateType.Z,),
        ("Z", 6): (GateType.SDG,),
        ("Z", 7): (GateType.TDG,),
        ("X", 4): (GateType.X,),
        ("Y", 4): (GateType.Y,),
    }
    _SPLIT = {
        ("Z", 3): (GateType.S, GateType.T),
        ("Z", 5): (GateType.SDG, GateType.TDG),
    }

    def __init__(self, split: bool = False) -> None:
        """Initializes the pass.

        Args:
            split: Also replace RZ(3*pi/4) and RZ(5*pi/4), which need two gates
                each. This makes every RZ multiple of pi/4 a Clifford+T gate.
        """
        self._table = self._NAMED | (self._SPLIT if split else {})

    def optimize(self, circuit: Circuit) -> Circuit:
        """Applies the pass and returns a new, equivalent circuit."""
        gates: list[Gate] = []
        for gate in circuit:
            if gate.angle is None or gate.rotation is None:
                gates.append(gate)
                continue
            axis, angle = gate.rotation
            steps = round(angle / (math.pi / 4))
            exact = abs(angle - steps * math.pi / 4) < ANGLE_TOLERANCE
            names = self._table.get((axis, steps % 8)) if exact else None
            if names is None:
                gates.append(gate)
            else:
                gates.extend(Gate(name, gate.target_qubits) for name in names)
        return circuit.with_gates(gates)
