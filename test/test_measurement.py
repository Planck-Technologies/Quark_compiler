"""Tests for the removal of gates that cannot change a measurement result."""

import random

import pytest
from helpers import have_equal_results, random_dynamic_circuit

from quark_compiler import (
    Circuit,
    Condition,
    Gate,
    GateType,
    UnusedGatePass,
    are_equivalent,
    optimize,
)

H, X, Y, T = GateType.H, GateType.X, GateType.Y, GateType.T
IF_SET = Condition(range(1), 1)


def _measure(qubit: int, clbit: int = 0) -> Gate:
    """Builds a measurement."""
    return Gate(GateType.MEASURE, (qubit,), clbit=clbit)


def _cnot(control: int, target: int) -> Gate:
    """Builds a CNOT."""
    return Gate(GateType.CNOT, (target,), (control,))


def _kept(*gates: Gate) -> list[Gate]:
    """The gates that the pass keeps, on three qubits and two classical bits."""
    circuit = Circuit(3, 2, gates)
    result = UnusedGatePass().optimize(circuit)
    assert have_equal_results(circuit, result)
    return list(result)


@pytest.mark.parametrize(
    "gate",
    [
        Gate(T, (0,)),
        Gate(GateType.RZ, (0,), angle=0.3),
        Gate(GateType.CU1, (0,), (1,), angle=0.3),
        Gate(GateType.Z, (0,), (1, 2)),
        Gate(H, (1,)),
        Gate(GateType.SWAP, (1, 2)),
        _cnot(0, 1),
        Gate(H, (2,), (0,)),
        Gate(GateType.RESET, (1,)),
        Gate(T, (0,)).conditioned_on(IF_SET),
        Gate(GateType.RESET, (1,)).conditioned_on(IF_SET),
    ],
)
def test_unused_gates(gate: Gate) -> None:
    """Only qubit 0 is measured, so phases and gates on other qubits are unused."""
    start = [Gate(H, (q,)) for q in range(3)]
    barrier = Gate(GateType.BARRIER, (0, 1))
    assert _kept(*start, gate, _measure(0)) == [start[0], _measure(0)]
    assert gate not in _kept(*start, gate, barrier, _measure(0))


@pytest.mark.parametrize(
    "gate",
    [
        Gate(X, (0,)),
        Gate(H, (0,)),
        Gate(GateType.RX, (0,), angle=0.3),
        _cnot(1, 0),
        Gate(GateType.SWAP, (0, 1)),
        Gate(GateType.RESET, (0,)),
        Gate(X, (0,)).conditioned_on(IF_SET),
        _measure(0, 1),
        _measure(1, 1),
    ],
)
def test_needed_gates(gate: Gate) -> None:
    """Gates that can change the result are kept."""
    assert gate in _kept(gate, _measure(0))


def test_phases_move_through_classical_logic() -> None:
    """NOT, CNOT and SWAP gates only move values around, so phases stay unused."""
    logic = [
        Gate(X, (0,)),
        _cnot(0, 1),
        Gate(GateType.CNOT, (2,), (0, 1)),
        Gate(Y, (1,)),
        Gate(GateType.SWAP, (0, 2), (1,)),
    ]
    phases = [Gate(T, (q,)) for q in range(3)]
    measurements = [_measure(1), _measure(2, 1)]
    assert _kept(*phases, *logic, *measurements) == [*logic, *measurements]


def test_phases_matter_if_a_qubit_is_needed_exactly() -> None:
    """A later Hadamard on any of the qubits turns phases into results."""
    phase = Gate(T, (0,))
    before = Gate(H, (0,))
    assert phase in _kept(before, phase, Gate(H, (0,)), _measure(0))
    assert phase in _kept(before, phase, _cnot(1, 0), Gate(H, (1,)), _measure(1))
    swap = Gate(GateType.SWAP, (0, 1))
    assert phase in _kept(before, phase, swap, Gate(H, (1,)), _measure(1))
    assert phase not in _kept(before, phase, swap, Gate(H, (0,)), _measure(1))


def test_measurements_and_resets_in_the_middle() -> None:
    """A measurement makes earlier phases unobservable, and a reset everything."""
    h, t = Gate(H, (0,)), Gate(T, (0,))
    assert _kept(h, t, _measure(0), h, _measure(0, 1)) == [
        h,
        _measure(0),
        h,
        _measure(0, 1),
    ]
    reset = Gate(GateType.RESET, (0,))
    assert _kept(h, t, reset, h, _measure(0)) == [reset, h, _measure(0)]


def test_conditional_operations_may_not_happen() -> None:
    """A conditional measurement or reset does not make earlier gates unused."""
    h, t = Gate(H, (0,)), Gate(T, (0,))
    for operation in (_measure(0, 1), Gate(GateType.RESET, (0,))):
        maybe = operation.conditioned_on(IF_SET)
        gates = [_measure(1), h, t, maybe, h, _measure(0, 1)]
        assert _kept(*gates) == gates
    swap = Gate(GateType.SWAP, (0, 1)).conditioned_on(IF_SET)
    gates = [h, t, swap, h, _measure(0)]
    assert _kept(*gates) == gates


def test_circuits_without_measurements_are_unchanged() -> None:
    """Otherwise nothing would be left."""
    circuit = Circuit(2, gates=[Gate(H, (0,)), _cnot(0, 1), Gate(T, (1,))])
    assert UnusedGatePass().optimize(circuit) == circuit
    assert are_equivalent(circuit, optimize(circuit, results_only=True))


def test_pipeline_option() -> None:
    """The option removes whole gates before they are lowered, and is off by default."""
    phase = Gate(GateType.CU1, (1,), (0,), angle=0.3)
    gates = [Gate(H, (0,)), Gate(H, (1,)), phase, _measure(0), _measure(1, 1)]
    circuit = Circuit(2, 2, gates)
    assert optimize(circuit) == circuit
    for options in ({}, {"block_size": 2, "workers": 2}):
        result = optimize(circuit, decompose=True, results_only=True, **options)
        assert list(result) == [gate for gate in gates if gate is not phase]


def test_unused_gates_do_not_have_to_be_decomposed() -> None:
    """A Z with three controls cannot be lowered, but it is only a phase."""
    start = [Gate(H, (q,)) for q in range(4)]
    phase = Gate(GateType.Z, (3,), (0, 1, 2))
    circuit = Circuit(4, 1, [*start, phase, _measure(0)])
    with pytest.raises(NotImplementedError):
        optimize(circuit, decompose=True)
    result = optimize(circuit, decompose=True, results_only=True)
    assert list(result) == [start[0], _measure(0)]


def test_segments_keep_gates_that_are_measured_later() -> None:
    """A segment does not see later measurements, so the pass must not run in one."""
    rng = random.Random(3)
    gates = [_measure(2)]
    for _ in range(1300):
        gates.append(Gate(rng.choice([H, T, T]), (rng.randrange(2),)))
        gates.append(_cnot(*rng.sample(range(2), 2)))
    circuit = Circuit(3, 3, [*gates, _measure(0, 1), _measure(1, 2)])
    result = optimize(circuit, results_only=True, block_size=2, workers=2)
    assert len(result) < len(circuit)
    assert have_equal_results(circuit, result)


def test_random_circuits_keep_their_results() -> None:
    """Results do not change, neither for the pass nor for the pipeline."""
    rng = random.Random(0)
    shorter = 0
    for _ in range(500):
        circuit = random_dynamic_circuit(rng)
        result = UnusedGatePass().optimize(circuit)
        shorter += len(result) < len(circuit)
        assert have_equal_results(circuit, result), circuit
        assert UnusedGatePass().optimize(result) == result
        result = optimize(circuit, results_only=True)
        assert have_equal_results(circuit, result), circuit
    assert shorter > 200
