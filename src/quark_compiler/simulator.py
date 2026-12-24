"""A small exact simulator for checking that circuits are equivalent."""

import cmath
import math

from quark_compiler.circuit import Circuit
from quark_compiler.gate import Gate, GateType

_MAX_QUBITS = 10
_Matrix = tuple[tuple[complex, complex], tuple[complex, complex]]


def gate_matrix(gate: Gate) -> _Matrix:
    """The exact 2x2 matrix a gate applies to its target when controls are 1.

    Raises:
        ValueError: If the gate has no single-qubit matrix.
    """
    angle = gate.effective_angle or 0.0
    if gate.spec.phase:
        return ((1, 0), (0, cmath.exp(1j * angle)))
    cos, sin = math.cos(angle / 2), math.sin(angle / 2)
    match gate.gate_type:
        case GateType.X | GateType.CNOT:
            return ((0, 1), (1, 0))
        case GateType.Y:
            return ((0, -1j), (1j, 0))
        case GateType.H:
            r = math.sqrt(0.5)
            return ((r, r), (r, -r))
        case GateType.RX:
            return ((cos, -1j * sin), (-1j * sin, cos))
        case GateType.RY:
            return ((cos, -sin), (sin, cos))
        case GateType.RZ:
            return ((cmath.exp(-0.5j * angle), 0), (0, cmath.exp(0.5j * angle)))
    raise ValueError(f"{gate.gate_type.value} has no single-qubit matrix")


def apply_gate(state: list[complex], gate: Gate) -> None:
    """Applies a gate to a state vector in place. Qubit 0 is the lowest bit.

    Raises:
        ValueError: If the gate is a measurement or reset.
    """
    if gate.gate_type is GateType.BARRIER:
        return
    if not gate.is_unitary:
        raise ValueError(f"Cannot simulate {gate.gate_type.value} as a unitary")
    controls = sum(1 << q for q in gate.controls)
    if gate.gate_type is GateType.SWAP:
        a, b = (1 << q for q in gate.target_qubits)
        for i in range(len(state)):
            if i & controls == controls and i & a and not i & b:
                j = i ^ a ^ b
                state[i], state[j] = state[j], state[i]
        return
    target = 1 << gate.target_qubits[0]
    (m00, m01), (m10, m11) = gate_matrix(gate)
    for low in range(len(state)):
        if low & target or low & controls != controls:
            continue
        a0, a1 = state[low], state[low | target]
        state[low] = m00 * a0 + m01 * a1
        state[low | target] = m10 * a0 + m11 * a1


def unitary_columns(circuit: Circuit) -> list[list[complex]]:
    """The circuit's unitary matrix as a list of columns.

    Raises:
        ValueError: If the circuit is too large, measures or resets.
    """
    if circuit.num_qubits > _MAX_QUBITS:
        raise ValueError(f"Only circuits up to {_MAX_QUBITS} qubits are supported")
    dimension = 2**circuit.num_qubits
    columns = []
    for basis in range(dimension):
        state = [0j] * dimension
        state[basis] = 1 + 0j
        for gate in circuit:
            apply_gate(state, gate)
        columns.append(state)
    return columns


def are_equivalent(a: Circuit, b: Circuit, tolerance: float = 1e-7) -> bool:
    """Whether two circuits have the same unitary up to global phase.

    Args:
        a: The first circuit.
        b: The second circuit.
        tolerance: The largest allowed difference in any matrix entry.
    """
    if a.num_qubits != b.num_qubits:
        return False
    flat_a = [entry for column in unitary_columns(a) for entry in column]
    flat_b = [entry for column in unitary_columns(b) for entry in column]
    overlap = sum(x.conjugate() * y for x, y in zip(flat_a, flat_b, strict=True))
    if abs(overlap) < 0.5:  # Equivalent circuits have an overlap of 2^n >= 1.
        return False
    phase = overlap / abs(overlap)
    return all(
        abs(phase * x - y) <= tolerance for x, y in zip(flat_a, flat_b, strict=True)
    )
