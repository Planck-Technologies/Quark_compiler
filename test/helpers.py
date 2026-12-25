"""Shared circuit generators."""

import itertools
import math
import random

from quark_compiler import Circuit, Gate, GateType
from quark_compiler.gate import SPECS

UNITARY_TYPES = [t for t, spec in SPECS.items() if spec.unitary]


def placements(num_qubits: int, max_controls: int) -> list[Gate]:
    """Every gate type on every choice of targets and controls."""
    gates = []
    for gate_type in UNITARY_TYPES:
        spec = SPECS[gate_type]
        for controls in range(int(spec.needs_control), max_controls + 1):
            size = (spec.num_targets or 1) + controls
            for qubits in itertools.permutations(range(num_qubits), size):
                angles = (0.7, math.pi) if spec.parametric else (None,)
                for angle in angles:
                    targets = qubits[controls:]
                    gates.append(Gate(gate_type, targets, qubits[:controls], angle))
    return gates


def non_clifford_count(circuit: Circuit) -> int:
    """The number of uncontrolled rotations that are not multiples of pi/2."""
    angles = [gate.rotation[1] for gate in circuit if gate.rotation is not None]
    return sum(abs(math.remainder(angle, math.pi / 2)) > 1e-9 for angle in angles)


def random_circuit(
    rng: random.Random, *, controlled: bool = False, num_gates: int | None = None
) -> Circuit:
    """A random circuit on two to four qubits that uses every gate type."""
    num_qubits = rng.choice([2, 3, 3, 4])
    circuit = Circuit(num_qubits)
    for _ in range(num_gates or rng.randint(2, 16)):
        # H, CNOT and T are repeated because they create the most interactions.
        gate_type = rng.choice(
            [*UNITARY_TYPES, GateType.H, GateType.H, GateType.CNOT, GateType.CNOT]
            + [GateType.CNOT, GateType.T, GateType.TDG]
        )
        spec = SPECS[gate_type]
        controls = int(spec.needs_control)
        targets = spec.num_targets or 1
        if controlled:
            controls += rng.choice([0, 0, 1, 1, 2])
        controls = min(controls, num_qubits - targets)
        qubits = rng.sample(range(num_qubits), controls + targets)
        angle = None
        if spec.parametric:
            quarter = rng.randint(-8, 8) * math.pi / 4
            angle = rng.choice([quarter, quarter, rng.uniform(-7, 7)])
        circuit.add_gate(Gate(gate_type, qubits[controls:], qubits[:controls], angle))
    return circuit
