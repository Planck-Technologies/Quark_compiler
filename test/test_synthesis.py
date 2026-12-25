"""Tests for the approximation of rotations with Clifford+T gates."""

import math
import random
import sys

import pytest
from helpers import random_circuit

from quark_compiler import (
    Circuit,
    Gate,
    GateCancellationPass,
    GateType,
    RotationSynthesisPass,
    are_equivalent,
    optimize,
)
from quark_compiler.simulator import gate_matrix, unitary_columns
from quark_compiler.synthesis import _approximate_rz

_CLIFFORD_T = {
    GateType.H,
    GateType.X,
    GateType.Y,
    GateType.Z,
    GateType.S,
    GateType.SDG,
    GateType.T,
    GateType.TDG,
    GateType.CNOT,
}
_ROTATIONS = [GateType.RX, GateType.RY, GateType.RZ]


def _error(gate: Gate, circuit: Circuit) -> float:
    """The distance between a gate and a one-qubit circuit, up to global phase.

    For a unitary W = U^-1 V with eigenvalues e^(±i*x) up to phase, the traceless
    part has norm sin(x), and the distance is 2 * sin(x / 2).
    """
    (u00, u01), (u10, u11) = gate_matrix(gate)
    (v00, v10), (v01, v11) = unitary_columns(circuit)
    u00, u01, u10, u11 = (complex(u).conjugate() for u in (u00, u01, u10, u11))
    w00, w01 = u00 * v00 + u10 * v10, u00 * v01 + u10 * v11
    w10, w11 = u01 * v00 + u11 * v10, u01 * v01 + u11 * v11
    sine = math.sqrt(abs((w00 - w11) / 2) ** 2 + (abs(w01) ** 2 + abs(w10) ** 2) / 2)
    assert abs(w00 + w11) > 1, "far from equivalent"
    return 2 * math.sin(math.asin(min(sine, 1.0)) / 2)


@pytest.mark.parametrize("gate_type", _ROTATIONS)
@pytest.mark.parametrize("precision", [1e-1, 1e-3, 1e-6, 1e-9])
def test_single_rotations_meet_the_precision(
    gate_type: GateType, precision: float
) -> None:
    """The error is within bounds and the T-count close to the known optimum."""
    pytest.importorskip("pygridsynth")
    rng = random.Random(0)
    for _ in range(5):
        gate = Gate(gate_type, (0,), angle=rng.uniform(-7, 7))
        result = RotationSynthesisPass(precision).optimize(Circuit(1, gates=[gate]))
        assert _error(gate, result) <= precision
        counts = result.count_gates()
        assert set(counts) <= _CLIFFORD_T
        t_count = counts[GateType.T] + counts[GateType.TDG]
        assert t_count <= 3 * math.log2(1 / precision) + 10


def test_whole_error_budget_is_used() -> None:
    """More accuracy than requested would cost T gates."""
    pytest.importorskip("pygridsynth")
    errors = []
    for k in range(1, 21):
        gate = Gate(GateType.RZ, (0,), angle=k / 7)
        result = RotationSynthesisPass(1e-3).optimize(Circuit(1, gates=[gate]))
        errors.append(_error(gate, result))
    assert 0.8e-3 < max(errors) <= 1e-3


def test_error_budget_is_shared() -> None:
    """The errors of many equal rotations add up, and still fit the budget."""
    pytest.importorskip("pygridsynth")
    circuit = Circuit(1, gates=[Gate(GateType.RZ, (0,), angle=0.4)] * 60)
    result = RotationSynthesisPass(1e-2).optimize(circuit)
    assert _error(Gate(GateType.RZ, (0,), angle=60 * 0.4), result) <= 1e-2


def test_almost_exact_angles_are_approximated() -> None:
    """Angles near a multiple of pi/4 are not rounded to it."""
    pytest.importorskip("pygridsynth")
    gate = Gate(GateType.RZ, (0,), angle=math.pi / 4 + 1e-4)
    result = RotationSynthesisPass(1e-6).optimize(Circuit(1, gates=[gate]))
    assert _error(gate, result) <= 1e-6


def test_global_mpmath_precision_is_ignored() -> None:
    """Regression: a low precision set by the caller gave a wrong, cached result."""
    pytest.importorskip("pygridsynth")
    import mpmath

    _approximate_rz.cache_clear()
    gate = Gate(GateType.RZ, (0,), angle=0.3)
    with mpmath.workdps(5):
        result = RotationSynthesisPass(1e-9).optimize(Circuit(1, gates=[gate]))
    assert _error(gate, result) <= 1e-9


@pytest.mark.parametrize("gate_type", _ROTATIONS)
@pytest.mark.parametrize("steps", range(-9, 10))
def test_multiples_of_an_eighth_turn_are_exact(
    gate_type: GateType, steps: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """These need no approximation, and hence no optional dependency."""
    monkeypatch.setitem(sys.modules, "pygridsynth.gridsynth", None)
    circuit = Circuit(1, gates=[Gate(gate_type, (0,), angle=steps * math.pi / 4)])
    result = RotationSynthesisPass().optimize(circuit)
    assert set(result.count_gates()) <= _CLIFFORD_T
    assert are_equivalent(circuit, result)


def test_whole_circuit_stays_within_the_precision() -> None:
    """The error budget is shared between the rotations."""
    pytest.importorskip("pygridsynth")
    rng = random.Random(1)
    for _ in range(8):
        circuit = random_circuit(rng, num_gates=20)
        result = optimize(circuit, precision=1e-4)
        assert set(result.count_gates()) <= _CLIFFORD_T
        # Entries differ by at most the operator norm, plus the phase alignment.
        assert are_equivalent(circuit, result, tolerance=2e-4)


def test_no_gates_are_left_to_cancel() -> None:
    """Expanding exact X and Y rotations creates neighbors that cancel."""
    gates = [
        Gate(GateType.CNOT, (0,), (1,)),
        Gate(GateType.RY, (0,), angle=math.pi / 4),
        Gate(GateType.CNOT, (1,), (0,)),
        Gate(GateType.S, (0,)),
    ]
    circuit = Circuit(2, gates=gates)
    result = optimize(circuit, precision=1e-3)
    assert are_equivalent(circuit, result)
    assert len(GateCancellationPass().optimize(result)) == len(result)


def test_clifford_t_option_covers_every_axis() -> None:
    """Clifford+T circuits stay Clifford+T, without the optional dependency."""
    h, t = Gate(GateType.H, (0,)), Gate(GateType.T, (0,))
    rotations = [Gate(g, (0,), angle=math.pi / 4) for g in _ROTATIONS]
    for gates in ([h, t, t, t, h], rotations):
        circuit = Circuit(1, gates=gates)
        result = optimize(circuit, clifford_t=True)
        assert are_equivalent(circuit, result)
        assert set(result.count_gates()) <= _CLIFFORD_T


def test_controlled_rotations_are_lowered_by_the_pipeline() -> None:
    """The pass alone leaves them, and the pipeline decomposes them first."""
    pytest.importorskip("pygridsynth")
    circuit = Circuit(2, gates=[Gate(GateType.CU1, (1,), (0,), angle=0.7)])
    assert RotationSynthesisPass().optimize(circuit) == circuit
    result = optimize(circuit, precision=1e-3)
    assert set(result.count_gates()) <= _CLIFFORD_T
    assert are_equivalent(circuit, result, tolerance=2e-3)


def test_missing_dependency_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    """The error says what to install."""
    monkeypatch.setitem(sys.modules, "pygridsynth.gridsynth", None)
    _approximate_rz.cache_clear()
    circuit = Circuit(1, gates=[Gate(GateType.RZ, (0,), angle=0.3)])
    with pytest.raises(ImportError, match="synthesis"):
        RotationSynthesisPass().optimize(circuit)


@pytest.mark.parametrize("precision", [0, -1e-3, 1e-10, 1, math.nan])
def test_precision_is_validated(precision: float) -> None:
    """Errors from 1 make no sense, and tiny ones are below the angle tolerance."""
    with pytest.raises(ValueError, match="precision"):
        optimize(Circuit(1), precision=precision)
