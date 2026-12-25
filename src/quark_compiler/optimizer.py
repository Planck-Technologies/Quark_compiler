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
        """Creates a node without neighbors."""
        self.gate = gate
        self.previous: dict[int, _Node] = {}
        self.following: dict[int, _Node] = {}
        self.removed = False


class _WireList:
    """A gate list with constant-time removal and per-wire navigation."""

    def __init__(self, gates: Iterable[Gate]) -> None:
        """Links the gates on every wire."""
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
        """Iterates over the remaining nodes in order."""
        return (node for node in self._nodes if not node.removed)

    def gates(self) -> Iterator[Gate]:
        """The remaining gates in order."""
        return (node.gate for node in self)


class _Run:
    """Consecutive gates on one wire that are diagonal in the same basis."""

    __slots__ = ("basis", "size")

    def __init__(self, basis: str | None) -> None:
        """Starts an empty run."""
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
        """Whether a node is an uncontrolled Hadamard."""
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


# RZ by each multiple of pi/4, up to global phase.
_Z_ROTATIONS: tuple[tuple[GateType, ...], ...] = (
    (),
    (GateType.T,),
    (GateType.S,),
    (GateType.S, GateType.T),
    (GateType.Z,),
    (GateType.SDG, GateType.TDG),
    (GateType.SDG,),
    (GateType.TDG,),
)

# Gates before and after a Z rotation that make it a rotation about another axis.
BASIS_CHANGES: dict[str, tuple[tuple[GateType, ...], tuple[GateType, ...]]] = {
    "X": ((GateType.H,), (GateType.H,)),
    "Y": ((GateType.SDG, GateType.H), (GateType.H, GateType.S)),
    "Z": ((), ()),
}


def exact_rotation(axis: str, angle: float) -> tuple[GateType, ...] | None:
    """Writes a rotation by a multiple of pi/4 with named gates.

    Args:
        axis: "X", "Y" or "Z".
        angle: The rotation angle.

    Returns:
        Clifford+T gates that are equal up to global phase, in order, or None if
        the angle is not a multiple of pi/4.
    """
    steps = round(angle / (math.pi / 4))
    if abs(angle - steps * math.pi / 4) >= ANGLE_TOLERANCE:
        return None
    if steps % 8 == 0:
        return ()
    if steps % 8 == 4:
        return (GateType(axis),)
    before, after = BASIS_CHANGES[axis]
    return (*before, *_Z_ROTATIONS[steps % 8], *after)


class NamedGatePass:
    """Replaces rotations by named gates where one exists, up to global phase.

    RZ angles that are multiples of pi/4 become Z, S, SDG, T or TDG, and RX(pi)
    and RY(pi) become X and Y.
    """

    def __init__(self, split: bool = False) -> None:
        """Initializes the pass.

        Args:
            split: Also replace rotations that need several named gates. This
                turns every rotation by a multiple of pi/4 into Clifford+T gates.
        """
        self._split = split

    def optimize(self, circuit: Circuit) -> Circuit:
        """Applies the pass and returns a new, equivalent circuit."""
        return circuit.with_gates(
            new for gate in circuit for new in gate.rewrite(self._name)
        )

    def _name(self, gate: Gate) -> list[Gate]:
        """Writes one gate with named gates, if that is possible and wanted."""
        names = None
        if gate.angle is not None and gate.rotation is not None:
            names = exact_rotation(*gate.rotation)
        if names is None or (len(names) != 1 and not self._split):
            return [gate]
        return [Gate(name, gate.target_qubits) for name in names]
