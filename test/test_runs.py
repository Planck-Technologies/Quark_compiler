"""Tests for shortening runs of single-qubit gates."""

import math
import random

import pytest
from helpers import non_clifford_count, random_circuit

from quark_compiler import (
    Circuit,
    Gate,
    GateType,
    SingleQubitRunPass,
    are_equivalent,
    optimize,
)

_ROTATIONS = [GateType.RX, GateType.RY, GateType.RZ]
_FIXED = [GateType.H, GateType.S, GateType.SDG, GateType.X, GateType.Y, GateType.Z]


def _random_run(rng: random.Random, size: int, angles: list[float]) -> Circuit:
    """Random gates on one qubit. No angles means Clifford gates only."""
    gates = []
    for _ in range(size):
        if angles and rng.random() < 0.5:
            angle = rng.choice(angles)
            gates.append(Gate(rng.choice(_ROTATIONS), (0,), angle=angle))
        else:
            gates.append(Gate(rng.choice(_FIXED), (0,)))
    return Circuit(1, gates=gates)


@pytest.mark.parametrize("controlled", [False, True], ids=["plain", "controlled"])
def test_random_circuits_are_preserved(controlled: bool) -> None:
    """The result is equivalent, not longer, and has no more rotations."""
    rng = random.Random(2)
    changed = 0
    for _ in range(300):
        circuit = random_circuit(rng, controlled=controlled, num_gates=25)
        before = circuit.gates
        result = SingleQubitRunPass().optimize(circuit)
        assert circuit.gates == before, "the input was modified"
        assert are_equivalent(circuit, result), f"\n{circuit}\n{result}"
        assert len(result) <= len(circuit)
        assert non_clifford_count(result) <= non_clifford_count(circuit)
        changed += result != circuit
    assert changed > 20


def test_clifford_runs_have_at_most_three_gates() -> None:
    """Every Clifford gate on one qubit has a short form."""
    rng = random.Random(3)
    for size in range(1, 60):
        circuit = _random_run(rng, size, [])
        result = SingleQubitRunPass().optimize(circuit)
        assert are_equivalent(circuit, result)
        assert len(result) <= 3
    identity = Circuit(1, gates=[Gate(GateType.H, (0,)), Gate(GateType.S, (0,))] * 300)
    assert optimize(identity).gates == ()


@pytest.mark.parametrize(
    "angles",
    [[0.3, -1.1, 2.5], [1e-6, math.pi - 1e-6, 0.4], [math.pi / 4, 0.7]],
    ids=["generic", "almost trivial", "mixed"],
)
def test_arbitrary_runs_need_three_rotations(angles: list[float]) -> None:
    """Long runs with arbitrary angles are rebuilt from their matrix."""
    rng = random.Random(4)
    for _ in range(40):
        circuit = _random_run(rng, 40, angles)
        result = SingleQubitRunPass().optimize(circuit)
        assert are_equivalent(circuit, result, tolerance=1e-9)
        assert len(result) <= 6
        assert non_clifford_count(result) <= 3


@pytest.mark.parametrize("flip", [False, True], ids=["near identity", "near flip"])
def test_almost_canceling_rotations_keep_the_precision(flip: bool) -> None:
    """A product with two tiny matrix entries does not lose accuracy."""
    rng = random.Random(6)
    h, s, t, x = (
        Gate(name, (0,)) for name in (GateType.H, GateType.S, GateType.T, GateType.X)
    )
    for _ in range(300):
        tiny = Gate(GateType.RY, (0,), angle=rng.uniform(-1e-6, 1e-6))
        # The RZ and T almost undo S.
        angle = -3 * math.pi / 4 + rng.uniform(-1e-9, 1e-9)
        almost = Gate(GateType.RZ, (0,), angle=angle)
        last = Gate(GateType.RZ, (0,), angle=rng.uniform(-3, 3))
        middle = [h, x] if flip else [h]
        circuit = Circuit(1, gates=[h, s, tiny, almost, t, *middle, last])
        result = SingleQubitRunPass().optimize(circuit)
        assert are_equivalent(circuit, result, tolerance=1e-9), circuit


def test_t_gates_do_not_become_arbitrary_rotations() -> None:
    """These would be far more expensive on error-corrected hardware."""
    rng = random.Random(5)
    circuit = _random_run(rng, 60, [math.pi / 4, -math.pi / 4])
    result = SingleQubitRunPass().optimize(circuit)
    assert are_equivalent(circuit, result)
    assert len(result) < len(circuit)
    for gate in result:
        if gate.rotation is not None:
            assert abs(math.remainder(gate.rotation[1], math.pi / 4)) < 1e-9


def test_other_gates_separate_runs() -> None:
    """Gates only move within a run, and measurements stay in place."""
    h, s = Gate(GateType.H, (0,)), Gate(GateType.S, (0,))
    for separator in (
        Gate(GateType.CNOT, (0,), (1,)),
        Gate(GateType.MEASURE, (0,), clbit=0),
        Gate(GateType.RESET, (0,)),
        Gate(GateType.BARRIER, (0, 1)),
    ):
        circuit = Circuit(2, 1, [h, s, separator, h, h, s])
        expected = Circuit(2, 1, [h, s, separator, s])
        assert SingleQubitRunPass().optimize(circuit) == expected
