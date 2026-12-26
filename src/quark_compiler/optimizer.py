"""Local optimization passes and the machinery to chain them.

Passes never modify their input and preserve the circuit up to global phase.
Gates that a pass does not touch keep their relative order.
"""

import math
from collections.abc import Sequence
from typing import Protocol

from quark_compiler.circuit import Circuit
from quark_compiler.gate import ANGLE_TOLERANCE, Gate, GateType, shared_gate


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
        # A pass depends on nothing but its input. So once every pass in a row has
        # returned its input, another round would not change anything either.
        unchanged = 0
        while True:
            result = circuit
            for optimization_pass in self._passes:
                before = result
                result = optimization_pass.optimize(before)
                if self._repeat:
                    unchanged = unchanged + 1 if result == before else 0
                    if unchanged == len(self._passes):
                        return result
            if not self._repeat or result == circuit:
                return result
            circuit = result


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
        # This is the innermost loop for large circuits, so everything is stored in
        # lists of numbers instead of small objects.
        gates: list[Gate | None] = []
        # The basis and the number of gates of every run.
        run_basis: list[str | None] = []
        run_size: list[int] = []
        # The runs on each wire, latest last.
        wires: list[list[int]] = [[] for _ in range(circuit.num_qubits)]
        # The runs that each gate belongs to, in the order of its qubits. They start
        # at the given index of the shared list.
        members: list[int] = []
        first_member: list[int] = []
        # Remaining gates by site, latest last. Only the latest can be reached. The
        # second dictionary finds the same lists by the id of a gate, which is faster.
        # The circuit keeps its gates alive, so their ids stay unique.
        by_site: dict[tuple, list[int]] = {}
        by_gate: dict[int, list[int]] = {}

        for gate in circuit:
            is_identity, site, qubits, bases, _, _ = gate._facts or gate.facts
            if is_identity:
                continue
            candidates = by_gate.get(id(gate))
            if candidates is None and site is not None:
                candidates = by_gate[id(gate)] = by_site.setdefault(site, [])
            if candidates:
                partner = candidates[-1]
                other = gates[partner] or gate
                where = other.facts.qubits
                start = first_member[partner]
                for i, qubit in enumerate(where, start):
                    if wires[qubit][-1] != members[i]:
                        break
                else:
                    combined = gate.combine(other)
                    gates[partner] = None
                    candidates.pop()
                    if not combined:
                        for i, qubit in enumerate(where, start):
                            run = members[i]
                            run_size[run] -= 1
                            if run_size[run] == 0:  # Reopens the run before it.
                                wires[qubit].pop()
                        continue
                    # The merged gate replaces its partner in the same runs, which
                    # are the latest ones on its wires.
                    merged = combined[0]
                    candidates.append(len(gates))
                    gates.append(merged)
                    first_member.append(len(members))
                    members += [wires[qubit][-1] for qubit in merged.facts.qubits]
                    continue

            if candidates is not None:
                candidates.append(len(gates))
            gates.append(gate)
            first_member.append(len(members))
            for qubit, basis in zip(qubits, bases, strict=True):
                stack = wires[qubit]
                if stack and basis is not None and run_basis[stack[-1]] == basis:
                    run = stack[-1]
                    run_size[run] += 1
                else:
                    run = len(run_size)
                    run_basis.append(basis)
                    run_size.append(1)
                    stack.append(run)
                members.append(run)
        return circuit._with_valid_gates([gate for gate in gates if gate is not None])


class HadamardConjugationPass:
    """Removes Hadamards that only change the basis of the gate between them.

    H X H becomes Z and H Z H becomes X, likewise for rotations, and H Y H
    becomes Y. A CNOT with Hadamards on both sides of both qubits is reversed.
    S and T are left alone because the result would not be a named gate.
    """

    def optimize(self, circuit: Circuit) -> Circuit:
        """Applies the pass and returns a new, equivalent circuit."""
        gates: list[Gate | None] = list(circuit)
        # The position of the latest gate on every wire, and if it is a Hadamard.
        last = [-1] * circuit.num_qubits
        after_hadamard = [False] * circuit.num_qubits
        # Gates with Hadamards before them on all wires: the positions of these, and
        # of the Hadamards that directly follow the gate.
        candidates: dict[int, tuple[list[int], list[int]]] = {}
        for position, gate in enumerate(circuit):
            qubits = (gate._facts or gate.facts).qubits
            if gate.gate_type is GateType.H and not gate.controls:
                (qubit,) = qubits
                if last[qubit] in candidates:
                    candidates[last[qubit]][1].append(position)
                last[qubit] = position
                after_hadamard[qubit] = True
                continue
            surrounded = True
            for qubit in qubits:
                if not after_hadamard[qubit]:
                    surrounded = False
                    break
            if surrounded:
                candidates[position] = [last[qubit] for qubit in qubits], []
            for qubit in qubits:
                last[qubit] = position
                after_hadamard[qubit] = False

        for position, (before, after) in candidates.items():
            gate = gates[position]
            # An earlier gate may have used up a Hadamard before this one, but never
            # one after it.
            if (
                gate is None
                or len(after) != len(before)
                or any(gates[hadamard] is None for hadamard in before)
            ):
                continue
            replacement = self._conjugate(gate)
            if replacement is not None:
                gates[position] = replacement
                for hadamard in (*before, *after):
                    gates[hadamard] = None
        return circuit._with_valid_gates([gate for gate in gates if gate is not None])

    @staticmethod
    def _conjugate(gate: Gate) -> Gate | None:
        """The gate between Hadamards on all of its qubits, if it is supported."""
        targets, controls = gate.target_qubits, gate.controls
        if gate.gate_type is GateType.CNOT and len(controls) == 1:
            return shared_gate(GateType.CNOT, controls, targets)
        if controls:
            return None
        match gate.gate_type:
            case GateType.X:
                return shared_gate(GateType.Z, targets)
            case GateType.Z:
                return shared_gate(GateType.X, targets)
            case GateType.Y:
                return gate
            case GateType.RX:
                return shared_gate(GateType.RZ, targets, angle=gate.angle)
            case GateType.RZ:
                return shared_gate(GateType.RX, targets, angle=gate.angle)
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
        # Gate objects are often shared, so each one is only looked at once. The
        # circuit keeps them alive, so their ids stay unique.
        named: dict[int, list[Gate]] = {}
        gates: list[Gate] = []
        for gate in circuit:
            new = named.get(id(gate))
            if new is None:
                new = named[id(gate)] = gate.rewrite(self._name)
            gates += new
        return circuit._with_valid_gates(gates)

    def _name(self, gate: Gate) -> list[Gate]:
        """Writes one gate with named gates, if that is possible and wanted."""
        names = None
        if gate.angle is not None and gate.rotation is not None:
            names = exact_rotation(*gate.rotation)
        if names is None or (len(names) != 1 and not self._split):
            return [gate]
        return [shared_gate(name, gate.target_qubits) for name in names]
