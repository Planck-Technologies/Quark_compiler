"""Lowering of multi-qubit gates to CNOT and single-qubit gates."""

import math

from quark_compiler.circuit import Circuit
from quark_compiler.gate import Gate, GateType, shared_gate


def _one(gate_type: GateType, qubit: int, angle: float | None = None) -> Gate:
    """Builds an uncontrolled single-qubit gate."""
    return shared_gate(gate_type, (qubit,), angle=angle)


def _cnot(control: int, target: int) -> Gate:
    """Builds a CNOT."""
    return shared_gate(GateType.CNOT, (target,), (control,))


def _controlled_phase(control: int, target: int, angle: float) -> list[Gate]:
    """Controlled phase gate, exact up to global phase."""
    return [
        _one(GateType.RZ, control, angle / 2),
        *_controlled_rotation(GateType.RZ, control, target, angle),
    ]


def _controlled_rotation(
    gate_type: GateType, control: int, target: int, angle: float
) -> list[Gate]:
    """Controlled RY or RZ, whose sign is flipped by conjugation with X."""
    return [
        _one(gate_type, target, angle / 2),
        _cnot(control, target),
        _one(gate_type, target, -angle / 2),
        _cnot(control, target),
    ]


def _toffoli(a: int, b: int, target: int) -> list[Gate]:
    """The standard decomposition with seven T gates and six CNOTs."""
    return [
        _one(GateType.H, target),
        _cnot(b, target),
        _one(GateType.TDG, target),
        _cnot(a, target),
        _one(GateType.T, target),
        _cnot(b, target),
        _one(GateType.TDG, target),
        _cnot(a, target),
        _one(GateType.T, b),
        _one(GateType.T, target),
        _one(GateType.H, target),
        _cnot(a, b),
        _one(GateType.T, a),
        _one(GateType.TDG, b),
        _cnot(a, b),
    ]


def decompose_gate(gate: Gate) -> list[Gate]:
    """Rewrites a gate with CNOTs and uncontrolled single-qubit gates.

    Args:
        gate: The gate to rewrite. Uncontrolled single-qubit gates, CNOTs,
            measurements, resets and barriers are returned unchanged. The parts
            of a conditional gate get its condition.

    Returns:
        Gates that are equivalent up to global phase, in order.

    Raises:
        NotImplementedError: If the gate has too many controls.
    """
    if gate.body is not None:
        return gate.rewrite(decompose_gate)
    controls, targets = gate.controls, gate.target_qubits
    if gate.gate_type is GateType.SWAP:
        a, b = targets
        middle = Gate(GateType.CNOT, (b,), (*controls, a))
        return [_cnot(b, a), *decompose_gate(middle), _cnot(b, a)]
    if not controls:
        return [gate]

    target = targets[0]
    flips = gate.gate_type in {GateType.CNOT, GateType.X}
    if len(controls) == 2:
        if flips:
            return _toffoli(*controls, target)
        if gate.gate_type is GateType.Z:
            basis_change = _one(GateType.H, target)
            return [basis_change, *_toffoli(*controls, target), basis_change]
    if len(controls) > 1:
        raise NotImplementedError(f"No decomposition for {gate}")

    control = controls[0]
    if flips:
        return [_cnot(control, target)]
    if gate.spec.phase:
        return _controlled_phase(control, target, gate.effective_angle or 0.0)
    match gate.gate_type:
        case GateType.Y:
            before, middle, after = GateType.SDG, [_cnot(control, target)], GateType.S
            return [_one(before, target), *middle, _one(after, target)]
        case GateType.H:  # H = RY(pi/4) Z RY(-pi/4)
            return [
                _one(GateType.RY, target, -math.pi / 4),
                _one(GateType.H, target),
                _cnot(control, target),
                _one(GateType.H, target),
                _one(GateType.RY, target, math.pi / 4),
            ]
        case GateType.RX:
            rotation = _controlled_rotation(
                GateType.RZ, control, target, gate.angle or 0.0
            )
            return [_one(GateType.H, target), *rotation, _one(GateType.H, target)]
    return _controlled_rotation(gate.gate_type, control, target, gate.angle or 0.0)


class DecomposePass:
    """Lowers a circuit to CNOT and uncontrolled single-qubit gates.

    This usually adds gates, so it is not part of the default pipeline. Run it
    first to let rotation merging see inside CU1, Toffoli and similar gates.
    """

    def optimize(self, circuit: Circuit) -> Circuit:
        """Applies the pass and returns a new, equivalent circuit."""
        # Gate objects are often shared, so each one is only decomposed once. The
        # circuit keeps them alive, so their ids stay unique.
        lowered: dict[int, list[Gate]] = {}
        gates: list[Gate] = []
        for gate in circuit:
            new = lowered.get(id(gate))
            if new is None:
                new = lowered[id(gate)] = decompose_gate(gate)
            gates += new
        return circuit._with_valid_gates(gates)
