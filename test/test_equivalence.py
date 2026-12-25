"""Checks optimizer output and the gate algebra against exact matrices."""

import math
import random
from collections.abc import Callable

import pytest
from helpers import placements, random_circuit

from quark_compiler import (
    Circuit,
    DecomposePass,
    Gate,
    GateCancellationPass,
    GateType,
    HadamardConjugationPass,
    NamedGatePass,
    RotationMergingPass,
    are_equivalent,
    optimize,
)
from quark_compiler.simulator import unitary_columns

_Optimize = Callable[[Circuit], Circuit]


def _optimize_fully(circuit: Circuit) -> Circuit:
    """Runs the pipeline with the methods that are off by default."""
    return optimize(circuit, merge_rotations=True, block_size=3)


def _cnot(control: int, target: int) -> Gate:
    """Builds a CNOT."""
    return Gate(GateType.CNOT, (target,), (control,))


def _assert_preserved(circuit: Circuit, optimize_circuit: _Optimize) -> Circuit:
    """Checks that a pass keeps the circuit equivalent and its input unmodified."""
    before = circuit.gates
    result = optimize_circuit(circuit)
    assert circuit.gates == before, "the input was modified"
    assert are_equivalent(circuit, result), f"\ninput: {circuit}\noutput: {result}"
    return result


def test_cnots_do_not_cancel_across_merged_rotation() -> None:
    """Regression: a two-wire edge hid the gates between two CNOTs."""
    gates = [
        _cnot(0, 1),
        Gate(GateType.RX, (0,), angle=-math.pi / 2),
        Gate(GateType.X, (0,)),
        _cnot(0, 1),
    ]
    _assert_preserved(Circuit(2, gates=gates), GateCancellationPass().optimize)


def test_removal_keeps_dependencies_on_every_wire() -> None:
    """Regression: cancelling two CNOTs dropped the order of other gates."""
    gates = [
        Gate(GateType.RX, (1,), angle=math.pi / 2),
        _cnot(1, 0),
        Gate(GateType.S, (1,)),
        _cnot(1, 0),
        _cnot(0, 1),
    ]
    _assert_preserved(Circuit(2, gates=gates), GateCancellationPass().optimize)


@pytest.mark.parametrize("controlled", [False, True], ids=["plain", "controlled"])
@pytest.mark.parametrize(
    "optimize_circuit",
    [
        GateCancellationPass().optimize,
        RotationMergingPass().optimize,
        HadamardConjugationPass().optimize,
        NamedGatePass().optimize,
        NamedGatePass(split=True).optimize,
        optimize,
        _optimize_fully,
    ],
    ids=["cancel", "rotations", "hadamard", "named", "split", "pipeline", "all"],
)
def test_random_circuits_are_preserved(
    optimize_circuit: _Optimize, controlled: bool
) -> None:
    """Every pass keeps random circuits equivalent."""
    rng = random.Random(0)
    for _ in range(400):
        circuit = random_circuit(rng, controlled=controlled)
        _assert_preserved(circuit, optimize_circuit)


@pytest.mark.parametrize("magnitude", [1e3, 1e8, 1e16, 1e300])
def test_large_angles_keep_their_precision(magnitude: float) -> None:
    """Merging reduces huge angles exactly."""
    rng = random.Random(0)
    for _ in range(200):
        circuit = Circuit(2)
        for _ in range(6):
            gate_type = rng.choice([GateType.RZ, GateType.RX, GateType.T])
            controls = rng.choice([(), (1,)])
            angle = None
            if gate_type is not GateType.T:
                angle = magnitude * rng.uniform(-1, 1)
            circuit.add_gate(Gate(gate_type, (0,), controls, angle))
        for result in (optimize(circuit), _optimize_fully(circuit)):
            assert are_equivalent(circuit, result, tolerance=1e-9), circuit


def test_one_cancellation_sweep_is_enough() -> None:
    """A second sweep finds nothing new."""
    rng = random.Random(1)
    cancel = GateCancellationPass().optimize
    for _ in range(2000):
        once = cancel(random_circuit(rng, controlled=True))
        assert cancel(once) == once


def test_gate_algebra_is_sound() -> None:
    """Checks commutes_with and combine for every pair of gate placements."""
    # Fix one gate on the lowest qubits. Relabeling qubits covers the rest.
    seconds = placements(3, max_controls=2)
    firsts = [g for g in seconds if g.all_qubits == set(range(len(g.all_qubits)))]
    commuting = combined = 0
    for first in firsts:
        for second in seconds:
            assert first.commutes_with(second) == second.commutes_with(first)
            forward = Circuit(3, gates=[first, second])
            if first.commutes_with(second):
                commuting += 1
                backward = unitary_columns(Circuit(3, gates=[second, first]))
                for x, y in zip(unitary_columns(forward), backward, strict=True):
                    assert x == pytest.approx(y), (first, second)
            merged = first.combine(second)
            if merged is not None:
                combined += 1
                assert are_equivalent(forward, Circuit(3, gates=merged))
                assert first.commutes_with(second)
    assert commuting > 1000 and combined > 100


def test_inverse_is_exact() -> None:
    """The inverse must not introduce a phase, which would matter if controlled."""
    identity = unitary_columns(Circuit(3))
    for gate in placements(3, max_controls=2):
        product = unitary_columns(Circuit(3, gates=[gate, gate.inverse]))
        for column, expected in zip(product, identity, strict=True):
            assert column == pytest.approx(expected), gate


def test_decomposition_is_equivalent() -> None:
    """Lowered gates are equivalent and use only CNOTs as two-qubit gates."""
    supported = 0
    for gate in placements(3, max_controls=2):
        circuit = Circuit(3, gates=[gate])
        try:
            lowered = DecomposePass().optimize(circuit)
        except NotImplementedError:
            continue
        supported += 1
        assert are_equivalent(circuit, lowered), gate
        for g in lowered:
            assert not g.controls or (g.gate_type, len(g.controls)) == (
                GateType.CNOT,
                1,
            )
    assert supported > 100


def test_doubly_controlled_z_is_decomposed() -> None:
    """CCZ is lowered through a Toffoli."""
    ccz = Circuit(3, gates=[Gate(GateType.Z, (2,), (0, 1))])
    assert are_equivalent(ccz, DecomposePass().optimize(ccz))
