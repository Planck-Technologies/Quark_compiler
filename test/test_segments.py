"""Tests for optimizing a circuit in segments."""

import math
import random
from concurrent.futures import ProcessPoolExecutor

import pytest
from helpers import random_circuit

from quark_compiler import (
    BlockResynthesisPass,
    Circuit,
    Gate,
    GateCancellationPass,
    GateType,
    SegmentedPass,
    are_equivalent,
    optimize,
)


@pytest.mark.parametrize("segment_size", [2, 3, 7, 50])
def test_random_circuits_are_preserved(segment_size: int) -> None:
    """Cutting at any position keeps the circuit equivalent."""
    rng = random.Random(segment_size)
    segmented = SegmentedPass(BlockResynthesisPass(), segment_size)
    for _ in range(60):
        circuit = random_circuit(rng, num_gates=30, controlled=True)
        assert are_equivalent(circuit, segmented.optimize(circuit))


def test_gates_across_a_cut_meet() -> None:
    """Nested pairs cancel completely although every pair spans a cut."""
    half = [Gate(GateType.H, (0,)), Gate(GateType.X, (0,))] * 10
    circuit = Circuit(1, gates=[*half, *reversed(half)])
    assert len(SegmentedPass(GateCancellationPass(), 4).optimize(circuit)) == 0


def test_workers_do_not_change_the_result() -> None:
    """Processes only affect speed."""
    circuit = random_circuit(random.Random(3), num_gates=300)
    serial = SegmentedPass(BlockResynthesisPass(), 40).optimize(circuit)
    parallel = SegmentedPass(BlockResynthesisPass(), 40, workers=2).optimize(circuit)
    assert parallel == serial
    assert are_equivalent(circuit, parallel)
    assert len(serial) < len(circuit)


def test_pipeline_accepts_workers() -> None:
    """The option is available in the pipeline."""
    circuit = random_circuit(random.Random(4), num_gates=80)
    assert are_equivalent(circuit, optimize(circuit, block_size=3, workers=2))


def test_merging_opaque_gates_counts_as_an_improvement() -> None:
    """Two CU1 gates have no CNOT cost, but the CZ they form has."""
    half = Gate(GateType.CU1, (1,), (0,), angle=math.pi / 2)
    circuit = Circuit(2, gates=[half, half])
    result = SegmentedPass(GateCancellationPass()).optimize(circuit)
    assert len(result) == 1
    assert are_equivalent(circuit, result)


def test_repeated_result_is_returned_without_work() -> None:
    """The pipeline relies on this to stop quickly."""
    segmented = SegmentedPass(BlockResynthesisPass(), 40)
    result = segmented.optimize(random_circuit(random.Random(5), num_gates=200))
    segmented._pass = None  # ty: ignore[invalid-assignment]
    assert segmented.optimize(result) == result


@pytest.mark.parametrize("segment_size", [2, 3, 4, 8])
def test_adjacent_gates_cancel_at_every_position(segment_size: int) -> None:
    """No position of a pair relative to the cuts is missed."""
    filler = [Gate(GateType.H, (0,)), Gate(GateType.T, (0,))] * segment_size
    x = Gate(GateType.X, (0,))
    for length in range(2 * segment_size + 1):
        for position in range(length + 1):
            gates = filler[:length]
            gates[position:position] = [x, x]
            circuit = Circuit(1, gates=gates)
            result = SegmentedPass(GateCancellationPass(), segment_size)
            assert len(result.optimize(circuit)) == length, (length, position)


def test_seams_never_share_a_gate() -> None:
    """Regression: a short segment between two seams must not be used twice."""
    h, t = Gate(GateType.H, (0,)), Gate(GateType.T, (0,))
    circuit = Circuit(1, gates=[h, t, t, t, t, h])
    result = SegmentedPass(GateCancellationPass(), 2).optimize(circuit)
    assert are_equivalent(circuit, result)

    rx, rz = (Gate(g, (0,), angle=0.1) for g in (GateType.RX, GateType.RZ))
    y, h = Gate(GateType.RY, (0,), angle=0.1), Gate(GateType.H, (0,))
    first, last = [y, h] * 7 + [y, rz], [rx, y] + [h, y] * 7
    circuit = Circuit(1, gates=[*first, *[rz] * 8, *[rx] * 8, *last])
    result = SegmentedPass(GateCancellationPass(), 16).optimize(circuit)
    assert are_equivalent(circuit, result)
    assert len(result) == 32


@pytest.mark.parametrize("workers", [1, 2])
def test_non_unitary_operations_are_kept(workers: int) -> None:
    """Classical bits, measurements, resets and barriers survive."""
    h, measure = Gate(GateType.H, (0,)), Gate(GateType.MEASURE, (0,), clbit=1)
    rest = [measure, Gate(GateType.RESET, (0,)), Gate(GateType.BARRIER, (0, 1))]
    circuit = Circuit(2, 2, [h, h, *rest])
    segmented = SegmentedPass(GateCancellationPass(), 2, workers)
    assert segmented.optimize(circuit) == Circuit(2, 2, rest)


def test_idle_workers_are_not_started(monkeypatch: pytest.MonkeyPatch) -> None:
    """There are at most as many processes as segments."""
    requested = []

    def pool(max_workers: int, **options: object) -> ProcessPoolExecutor:
        """Records the requested size and starts a small pool."""
        requested.append(max_workers)
        return ProcessPoolExecutor(1, **options)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr("quark_compiler.segments.ProcessPoolExecutor", pool)
    circuit = Circuit(1, gates=[Gate(GateType.T, (0,))] * 25)
    result = SegmentedPass(GateCancellationPass(), 10, workers=500).optimize(circuit)
    assert are_equivalent(circuit, result)
    assert requested == [3]


def test_empty_circuit() -> None:
    """There are no segments at all."""
    assert SegmentedPass(GateCancellationPass()).optimize(Circuit(2)) == Circuit(2)


def test_options_are_validated() -> None:
    """Sizes that could never work are rejected."""
    with pytest.raises(ValueError, match="segment_size"):
        SegmentedPass(GateCancellationPass(), 1)
    with pytest.raises(ValueError, match="workers"):
        optimize(Circuit(1), workers=0)
