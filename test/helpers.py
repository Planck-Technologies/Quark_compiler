"""Shared circuit generators."""

import itertools
import math
import random

from quark_compiler import (
    Circuit,
    Condition,
    Gate,
    GateType,
    outcome_probabilities,
)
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


def random_dynamic_circuit(rng: random.Random) -> Circuit:
    """A random circuit with Toffolis, measurements, resets, barriers and conditions."""
    unitary = random_circuit(rng, controlled=True)
    num_qubits, num_clbits = unitary.num_qubits, rng.randint(1, 3)
    circuit = Circuit(num_qubits, num_clbits)
    for gate in unitary:
        kind, qubit = rng.random(), rng.randrange(num_qubits)
        if kind < 0.1:
            clbit = rng.randrange(num_clbits)
            gate = Gate(GateType.MEASURE, (qubit,), clbit=clbit)
        elif kind < 0.15:
            gate = Gate(GateType.RESET, (qubit,))
        elif kind < 0.35 and num_qubits > 2:
            a, b, target = rng.sample(range(num_qubits), 3)
            gate = Gate(GateType.CNOT, (target,), (a, b))
        if rng.random() < 0.25:
            first = rng.randrange(num_clbits)
            bits = range(first, rng.randint(first + 1, num_clbits))
            gate = gate.conditioned_on(Condition(bits, rng.randrange(2 ** len(bits))))
        circuit.add_gate(gate)
        if rng.random() < 0.05:
            circuit.add_gate(Gate(GateType.BARRIER, range(num_qubits)))
    for qubit in range(num_qubits):
        if rng.random() < 0.6:
            clbit = rng.randrange(num_clbits)
            circuit.add_gate(Gate(GateType.MEASURE, (qubit,), clbit=clbit))
    return circuit


def with_final_state(circuit: Circuit, rng: random.Random) -> Circuit:
    """Adds random rotations and measurements that make the final state visible."""
    n, m = circuit.num_qubits, circuit.num_clbits
    result = Circuit(n, m + n, circuit)
    for qubit in range(n):
        for gate_type in (GateType.RY, GateType.RX):
            result.add_gate(Gate(gate_type, (qubit,), angle=rng.uniform(0.2, 1.4)))
        result.add_gate(Gate(GateType.MEASURE, (qubit,), clbit=m + qubit))
    return result


def have_equal_results(a: Circuit, b: Circuit, tolerance: float = 1e-7) -> bool:
    """Whether two circuits have the same probabilities for all results."""
    first, second = outcome_probabilities(a), outcome_probabilities(b)
    return all(
        abs(first.get(result, 0.0) - second.get(result, 0.0)) <= tolerance
        for result in first.keys() | second.keys()
    )
