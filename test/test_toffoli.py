"""Tests for the cheaper lowering of Toffoli pairs."""

import random
from collections.abc import Sequence

import pytest
from helpers import non_clifford_count, placements, random_circuit

from quark_compiler import (
    Circuit,
    Condition,
    DecomposePass,
    Gate,
    GateType,
    ToffoliPairPass,
    are_equivalent,
    optimize,
)
from quark_compiler.simulator import unitary_columns
from quark_compiler.toffoli import _toffoli_up_to_phase


def _flip(target: int, *controls: int) -> Gate:
    """A NOT, CNOT or Toffoli gate."""
    kind = GateType.CNOT if controls else GateType.X
    return Gate(kind, (target,), controls)


def _t_count(gates: Sequence[Gate], num_qubits: int = 4) -> int:
    """The number of T gates after lowering, without any other optimization."""
    circuit = Circuit(num_qubits, 2, gates)
    lowered = DecomposePass().optimize(ToffoliPairPass().optimize(circuit))
    return non_clifford_count(lowered)


def test_phases_of_the_cheap_toffoli() -> None:
    """The gate is a Toffoli gate with the documented phases, and self-inverse."""
    gates = _toffoli_up_to_phase(0, 1, 2)
    phases = [1, 1, 1, 1j, 1, -1, 1, -1j]
    images = [0, 1, 2, 7, 4, 5, 6, 3]
    for column, image, phase in zip(
        unitary_columns(Circuit(3, gates=gates)), images, phases, strict=True
    ):
        assert column[image] == pytest.approx(phase)
    assert are_equivalent(Circuit(3, gates=gates * 2), Circuit(3))
    assert sum(gate.gate_type is GateType.CNOT for gate in gates) == 3


@pytest.mark.parametrize(
    "between",
    [
        [_flip(3, 2)],
        [_flip(3, 2), Gate(GateType.H, (3,)), Gate(GateType.T, (2,))],
        [_flip(2, 3), Gate(GateType.Z, (0,), (2,)), _flip(2, 3)],
        [_flip(0, 1), _flip(3, 0, 2), _flip(0, 1)],
        [_flip(1), _flip(3, 1), _flip(1)],
        [
            Gate(GateType.SWAP, (2, 3)),
            Gate(GateType.S, (3,)),
            Gate(GateType.SWAP, (3, 2)),
        ],
        [Gate(GateType.BARRIER, (3,)), Gate(GateType.RESET, (3,))],
    ],
)
def test_pairs(between: list[Gate]) -> None:
    """Gates in between may use the qubits if they restore the values."""
    first, second = _flip(2, 0, 1), _flip(2, 1, 0)
    unpaired = 7 * sum(len(gate.controls) == 2 for gate in between)
    others = sum(gate.gate_type is GateType.T for gate in between)
    assert _t_count([first, *between, second]) == 8 + unpaired + others
    if all(gate.is_unitary for gate in between):
        circuit = Circuit(4, gates=[first, *between, second])
        assert are_equivalent(circuit, ToffoliPairPass().optimize(circuit))


@pytest.mark.parametrize(
    "between",
    [
        [_flip(2, 3)],
        [_flip(0)],
        [Gate(GateType.H, (1,)), Gate(GateType.H, (1,))],
        [Gate(GateType.SWAP, (0, 3))],
        [Gate(GateType.BARRIER, (0, 3))],
        [Gate(GateType.RESET, (2,))],
        [Gate(GateType.MEASURE, (1,), clbit=0)],
        [_flip(2).conditioned_on(Condition(range(1), 1))],
        [_flip(2, 1, 3)],
    ],
)
def test_values_that_are_not_restored(between: list[Gate]) -> None:
    """Without equal values, both gates stay exact Toffoli gates."""
    unpaired = 7 * sum(len(gate.controls) == 2 for gate in between)
    gates = [_flip(2, 0, 1), *between, _flip(2, 0, 1)]
    assert _t_count(gates) == 14 + unpaired


def test_other_qubits_and_odd_numbers() -> None:
    """Pairs need the same roles, and a third gate stays exact."""
    use = _flip(3, 2)
    toffoli = _flip(2, 0, 1)
    assert _t_count([toffoli]) == 7
    assert _t_count([toffoli, use, toffoli, use, toffoli]) == 8 + 7
    assert _t_count([toffoli, _flip(1, 0, 2)]) == 14
    assert _t_count([toffoli, use, _flip(3, 0, 1)]) == 14


def test_controlled_swaps_make_values_unknown() -> None:
    """A SWAP does not undo a controlled SWAP."""
    toffoli = _flip(2, 0, 1)
    swaps = [Gate(GateType.SWAP, (0, 1), (3,)), Gate(GateType.SWAP, (0, 1))]
    roles = [_flip(2, 0, 3), *swaps, _flip(2, 0, 3)]
    for gates in ([toffoli, *swaps, toffoli], roles):
        circuit = Circuit(4, gates=gates)
        assert ToffoliPairPass().optimize(circuit) == circuit


def test_a_gate_has_only_one_partner() -> None:
    """A third gate that sees the same values as the second one stays exact."""
    toffoli = _flip(2, 0, 1)
    # This adds the product of qubits 0 and 1 to qubit 2 in another way.
    detour = [_flip(2, 3), _flip(3, 0, 1), _flip(2, 3)]
    gates = [toffoli, _flip(3, 2), _flip(3, 2), toffoli, *detour, toffoli]
    circuit = Circuit(4, gates=gates)
    result = ToffoliPairPass().optimize(circuit)
    assert are_equivalent(circuit, result)
    assert sum(len(gate.controls) == 2 for gate in result) == 2


def test_conditional_toffolis_are_not_paired() -> None:
    """The first gate may not have been applied."""
    toffoli = _flip(2, 0, 1)
    maybe = toffoli.conditioned_on(Condition(range(1), 1))
    circuit = Circuit(4, 1, [toffoli, maybe, toffoli, maybe])
    assert ToffoliPairPass().optimize(circuit) == circuit


def test_random_circuits_are_preserved() -> None:
    """Many random circuits have pairs, and all of them stay equivalent."""
    rng = random.Random(0)
    changed = 0
    for _ in range(600):
        circuit = random_circuit(rng, controlled=True)
        n = circuit.num_qubits
        if n < 3:
            continue
        gates = [
            _flip(*rng.sample(range(n), rng.choice([2, 3, 3])))
            if rng.random() < 0.7
            else gate
            for gate in circuit
        ]
        circuit = circuit.with_gates(gates)
        result = ToffoliPairPass().optimize(circuit)
        changed += result != circuit
        assert are_equivalent(circuit, result), circuit
    assert changed > 100


def test_every_gate_type_updates_the_values() -> None:
    """A pair around any gate, applied twice or once, stays correct."""
    toffoli = _flip(2, 0, 1)
    for gate in placements(3, max_controls=2):
        for between in ([gate], [gate, gate], [gate, gate.inverse]):
            circuit = Circuit(3, gates=[toffoli, *between, toffoli])
            assert are_equivalent(circuit, ToffoliPairPass().optimize(circuit)), gate


def test_pipeline_uses_pairs_only_when_lowering() -> None:
    """Toffoli gates stay as they are unless they have to be decomposed."""
    gates = [_flip(2, 0, 1), _flip(3, 2), _flip(2, 0, 1)]
    circuit = Circuit(4, gates=gates)
    assert optimize(circuit) == circuit
    result = optimize(circuit, decompose=True)
    assert are_equivalent(circuit, result)
    assert non_clifford_count(result) == 8
    assert sum(gate.gate_type is GateType.CNOT for gate in result) == 7
