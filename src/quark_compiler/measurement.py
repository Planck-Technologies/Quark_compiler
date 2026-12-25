"""Removal of gates that cannot change any measurement result."""

import enum

from quark_compiler.circuit import Circuit
from quark_compiler.gate import Gate, GateType

# Gates that map basis states to basis states, up to phases.
_PERMUTATIONS = {GateType.X, GateType.Y, GateType.CNOT, GateType.SWAP}


class _Need(enum.IntEnum):
    """What the rest of the circuit needs to know about a qubit.

    Everything that is measured later can be written as an operator on the state at
    this point. It is the identity on a qubit with NOTHING and diagonal on a qubit
    with VALUE.
    """

    NOTHING = 0
    VALUE = 1
    EVERYTHING = 2


class UnusedGatePass:
    """Removes gates that cannot change any measurement result.

    Examples are phase gates before a measurement and gates on qubits that are not
    measured. The probabilities of all results stay the same, but the final state of
    the qubits does not, so the output is not equivalent in the sense of
    `are_equivalent`. Use `outcome_probabilities` to compare small circuits.

    Barriers do not stop this pass. Measurements are always kept. A circuit without
    measurements is returned unchanged, because all of its gates would be unused.
    """

    def optimize(self, circuit: Circuit) -> Circuit:
        """Applies the pass and returns a new circuit with the same results."""
        if all(gate.written_clbit is None for gate in circuit):
            return circuit.with_gates(circuit)
        needs = [_Need.NOTHING] * circuit.num_qubits
        kept: list[Gate] = []
        for gate in reversed(circuit.gates):
            if gate.gate_type is GateType.BARRIER:
                kept.append(gate)
                continue
            after = {qubit: needs[qubit] for qubit in gate.all_qubits}
            if self._is_unused(gate.operation, after):
                continue
            kept.append(gate)
            for qubit, need in self._needs_before(gate.operation, after).items():
                # A conditional gate may also not be applied.
                needs[qubit] = max(need, after[qubit]) if gate.body else need
        return circuit.with_gates(reversed(kept))

    @staticmethod
    def _is_unused(gate: Gate, after: dict[int, _Need]) -> bool:
        """Whether nothing that is needed after a gate depends on it."""
        if gate.gate_type is GateType.MEASURE:
            return False
        return all(
            need is _Need.NOTHING or (need is _Need.VALUE and gate.basis(qubit) == "Z")
            for qubit, need in after.items()
        )

    @staticmethod
    def _needs_before(gate: Gate, after: dict[int, _Need]) -> dict[int, _Need]:
        """What is needed before a gate, given what is needed after it."""
        if gate.gate_type is GateType.RESET:
            return dict.fromkeys(after, _Need.NOTHING)
        if gate.gate_type is GateType.MEASURE:
            return dict.fromkeys(after, _Need.VALUE)
        if gate.gate_type is GateType.SWAP and not gate.controls:
            a, b = gate.target_qubits
            return {a: after[b], b: after[a]}
        exact = _Need.EVERYTHING in after.values()
        if gate.gate_type in _PERMUTATIONS and not exact:
            return dict.fromkeys(after, _Need.VALUE)
        return {
            qubit: _Need.VALUE
            if gate.basis(qubit) == "Z" and need is not _Need.EVERYTHING
            else _Need.EVERYTHING
            for qubit, need in after.items()
        }
