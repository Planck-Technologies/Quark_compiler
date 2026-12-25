"""Tests for the resynthesis of CNOT and SWAP sections."""

import random

import pytest
from helpers import random_circuit

from quark_compiler import (
    Circuit,
    Gate,
    GateType,
    LinearSectionPass,
    are_equivalent,
    optimize,
)
from quark_compiler.blocks import cnot_cost
from quark_compiler.linear import _eliminate, _reduce


def _cnot(control: int, target: int) -> Gate:
    """Builds a CNOT."""
    return Gate(GateType.CNOT, (target,), (control,))


def _cost(circuit: Circuit) -> int:
    """The number of CNOTs a circuit needs, not counting opaque gates."""
    return sum(cnot_cost(gate) or 0 for gate in circuit)


def _random_section(num_qubits: int, size: int, swaps: float = 0.0) -> Circuit:
    """A random circuit of CNOTs and a share of SWAPs."""
    rng = random.Random(size)
    gates = []
    for _ in range(size):
        a, b = rng.sample(range(num_qubits), 2)
        swap = rng.random() < swaps
        gates.append(Gate(GateType.SWAP, (a, b)) if swap else _cnot(a, b))
    return Circuit(num_qubits, gates=gates)


def _parities(circuit: Circuit) -> list[int]:
    """Which inputs add up to each output, for circuits of any size."""
    rows = [1 << qubit for qubit in range(circuit.num_qubits)]
    for gate in circuit:
        if gate.gate_type is GateType.SWAP:
            a, b = gate.target_qubits
            rows[a], rows[b] = rows[b], rows[a]
        else:
            rows[gate.target_qubits[0]] ^= rows[gate.controls[0]]
    return rows


@pytest.mark.parametrize("controlled", [False, True], ids=["plain", "controlled"])
def test_random_circuits_are_preserved(controlled: bool) -> None:
    """The result is equivalent and never costs more."""
    rng = random.Random(1)
    changed = 0
    for _ in range(300):
        circuit = random_circuit(rng, controlled=controlled, num_gates=20)
        before = circuit.gates
        result = LinearSectionPass().optimize(circuit)
        assert circuit.gates == before, "the input was modified"
        assert are_equivalent(circuit, result), f"\n{circuit}\n{result}"
        assert (_cost(result), len(result)) <= (_cost(circuit), len(circuit))
        changed += result != circuit
    assert changed > 20


@pytest.mark.parametrize(
    ("num_qubits", "size", "swaps", "limit"),
    [(5, 500, 0.0, 12), (10, 1000, 0.0, 45), (40, 4000, 0.0, 620), (10, 300, 0.3, 55)],
)
def test_long_sections_shrink(
    num_qubits: int, size: int, swaps: float, limit: int
) -> None:
    """The size only depends on the number of qubits."""
    circuit = _random_section(num_qubits, size, swaps)
    result = LinearSectionPass().optimize(circuit)
    assert _parities(result) == _parities(circuit)
    assert _cost(result) <= limit


def test_permutations_become_swaps() -> None:
    """A permutation of n qubits needs at most n - 1 SWAPs."""
    circuit = _random_section(30, 500, swaps=1.0)
    result = LinearSectionPass().optimize(circuit)
    assert _parities(result) == _parities(circuit)
    assert set(result.count_gates()) == {GateType.SWAP}
    assert len(result) < 30
    three_cnots = Circuit(2, gates=[_cnot(0, 1), _cnot(1, 0), _cnot(0, 1)])
    assert LinearSectionPass().optimize(three_cnots).gates == (
        Gate(GateType.SWAP, (0, 1)),
    )


@pytest.mark.parametrize("width", [1, 2, 3, 6])
def test_elimination_works_for_every_width(width: int) -> None:
    """Undoing the additions gives back the matrix."""
    rows = _parities(_random_section(6, 60))
    result = [1 << i for i in range(6)]
    for control, target in reversed(_eliminate(rows, width)):
        result[target] ^= result[control]
    assert result == rows
    assert len(_reduce(rows)) <= len(_eliminate(rows, width))


def test_section_reaches_past_commuting_gates() -> None:
    """T on a control and X on a target do not separate CNOTs, but H does."""
    t, x = Gate(GateType.T, (0,)), Gate(GateType.X, (1,))
    circuit = Circuit(2, gates=[_cnot(0, 1), t, x, _cnot(0, 1), _cnot(1, 0)])
    result = LinearSectionPass().optimize(circuit)
    assert are_equivalent(circuit, result)
    assert _cost(result) == 1
    h = Gate(GateType.H, (0,))
    circuit = Circuit(2, gates=[_cnot(0, 1), h, _cnot(0, 1)])
    assert LinearSectionPass().optimize(circuit) == circuit


def test_order_of_classical_bits_is_kept() -> None:
    """The later of two measurements into one bit stays the later one."""
    early = Gate(GateType.MEASURE, (3,), clbit=0)
    late = Gate(GateType.MEASURE, (0,), clbit=0)
    pair = [_cnot(1, 2), _cnot(1, 2)]
    gates = [Gate(GateType.H, (3,)), _cnot(3, 1), early, late, *pair]
    result = LinearSectionPass().optimize(Circuit(4, 1, gates))
    assert [gate for gate in result if gate.clbit is not None] == [early, late]
    assert _cost(result) == 1


@pytest.mark.parametrize("gate_type", [GateType.RESET, GateType.BARRIER])
def test_non_unitary_gates_separate_sections(gate_type: GateType) -> None:
    """Nothing moves across a reset or barrier."""
    circuit = Circuit(2, gates=[_cnot(0, 1), Gate(gate_type, (0,)), _cnot(0, 1)])
    assert LinearSectionPass().optimize(circuit) == circuit


def test_large_sections_are_left_alone() -> None:
    """The limit on the number of qubits is respected."""
    circuit = _random_section(10, 100)
    assert LinearSectionPass(max_qubits=9).optimize(circuit) == circuit
    assert _cost(LinearSectionPass(max_qubits=10).optimize(circuit)) < 50


def test_pipeline_rewrites_sections() -> None:
    """The pass is on by default."""
    circuit = _random_section(6, 200)
    result = optimize(circuit)
    assert are_equivalent(circuit, result)
    assert _cost(result) <= 18
