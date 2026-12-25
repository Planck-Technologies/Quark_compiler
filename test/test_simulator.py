"""Unit tests for the simulator, against matrices written out by hand."""

import cmath
import math

import pytest

from quark_compiler import Circuit, Gate, GateType, are_equivalent
from quark_compiler.simulator import unitary_columns

R = math.sqrt(0.5)
W = cmath.exp(0.25j * math.pi)


@pytest.mark.parametrize(
    "gate, columns",
    [
        (Gate(GateType.H, (0,)), [[R, R], [R, -R]]),
        (Gate(GateType.X, (0,)), [[0, 1], [1, 0]]),
        (Gate(GateType.Y, (0,)), [[0, 1j], [-1j, 0]]),
        (Gate(GateType.Z, (0,)), [[1, 0], [0, -1]]),
        (Gate(GateType.S, (0,)), [[1, 0], [0, 1j]]),
        (Gate(GateType.SDG, (0,)), [[1, 0], [0, -1j]]),
        (Gate(GateType.T, (0,)), [[1, 0], [0, W]]),
        (Gate(GateType.TDG, (0,)), [[1, 0], [0, W.conjugate()]]),
        (Gate(GateType.RX, (0,), angle=math.pi / 2), [[R, -1j * R], [-1j * R, R]]),
        (Gate(GateType.RY, (0,), angle=math.pi / 2), [[R, R], [-R, R]]),
        (Gate(GateType.RZ, (0,), angle=math.pi / 2), [[W.conjugate(), 0], [0, W]]),
    ],
)
def test_single_qubit_matrices(gate: Gate, columns: list[list[complex]]) -> None:
    """Matrices match the textbook definitions, column by column."""
    for column, expected in zip(
        unitary_columns(Circuit(1, gates=[gate])), columns, strict=True
    ):
        assert column == pytest.approx(expected)


@pytest.mark.parametrize(
    "gate, images",
    [
        (Gate(GateType.CNOT, (1,), (0,)), [0, 3, 2, 1]),
        (Gate(GateType.SWAP, (0, 1)), [0, 2, 1, 3]),
        (Gate(GateType.CNOT, (2,), (0, 1)), [0, 1, 2, 7, 4, 5, 6, 3]),
        (Gate(GateType.SWAP, (1, 2), (0,)), [0, 1, 2, 5, 4, 3, 6, 7]),
    ],
)
def test_permutations(gate: Gate, images: list[int]) -> None:
    """Permutation gates send each basis state to the right one."""
    circuit = Circuit(int(math.log2(len(images))), gates=[gate])
    for column, image in zip(unitary_columns(circuit), images, strict=True):
        assert column.index(1) == image


def test_controlled_phase() -> None:
    """CU1 only changes the phase of |11>."""
    circuit = Circuit(2, gates=[Gate(GateType.CU1, (1,), (0,), angle=0.3)])
    diagonal = [column[i] for i, column in enumerate(unitary_columns(circuit))]
    assert diagonal == pytest.approx([1, 1, 1, cmath.exp(0.3j)])


def test_equivalence_ignores_only_global_phase() -> None:
    """A phase on part of the state is a difference."""
    z = Circuit(1, gates=[Gate(GateType.Z, (0,))])
    assert are_equivalent(z, Circuit(1, gates=[Gate(GateType.RZ, (0,), angle=math.pi)]))
    assert not are_equivalent(z, Circuit(1))
    assert not are_equivalent(z, Circuit(2))
    controlled = Circuit(2, gates=[Gate(GateType.Z, (1,), (0,))])
    rotation = Gate(GateType.RZ, (1,), (0,), angle=math.pi)
    assert not are_equivalent(controlled, Circuit(2, gates=[rotation]))


def test_unsupported_circuits() -> None:
    """Large circuits and measurements are rejected."""
    with pytest.raises(ValueError, match="qubits"):
        unitary_columns(Circuit(11))
    with pytest.raises(ValueError, match="MEASURE"):
        unitary_columns(Circuit(1, 1, [Gate(GateType.MEASURE, (0,), clbit=0)]))


def test_small_differences_and_barriers() -> None:
    """Tiny angle differences count, and barriers do not."""
    a, b = (Circuit(1, gates=[Gate(GateType.RX, (0,), angle=t)]) for t in (1, 1.0001))
    assert not are_equivalent(a, b)
    barrier = Gate(GateType.BARRIER, (0,))
    assert are_equivalent(a, a.with_gates([barrier, *a]))
    # Orthogonal unitaries have no overlap to take a phase from.
    assert not are_equivalent(Circuit(1), Circuit(1, gates=[Gate(GateType.X, (0,))]))
