"""Unit tests for global rotation merging."""

import math
import random

import pytest

from quark_compiler import (
    Circuit,
    DecomposePass,
    Gate,
    GateType,
    RotationMergingPass,
    are_equivalent,
    optimize,
)
from quark_compiler.rotations import _Pauli, _Term, _Terms


def _merge(num_qubits: int, *gates: Gate) -> tuple[Gate, ...]:
    """Runs the rotation merging pass on some gates."""
    return RotationMergingPass().optimize(Circuit(num_qubits, 1, gates)).gates


T0, T1 = Gate(GateType.T, (0,)), Gate(GateType.T, (1,))
H0, X0 = Gate(GateType.H, (0,)), Gate(GateType.X, (0,))
CNOT = Gate(GateType.CNOT, (1,), (0,))


def test_merges_across_qubits() -> None:
    """After a SWAP the same rotation lives on the other qubit."""
    swap = Gate(GateType.SWAP, (0, 1))
    result = _merge(2, T0, swap, T1)
    assert result[0] == swap
    assert result[1].target_qubits == (1,)
    assert math.isclose(result[1].angle, math.pi / 2)


def test_merges_equal_parities() -> None:
    """The two T gates on qubit 1 both see the parity of the two qubits."""
    s0 = Gate(GateType.S, (0,))
    result = _merge(2, CNOT, T1, CNOT, s0, CNOT, T1, CNOT)
    assert sum(g.gate_type in {GateType.T, GateType.RZ} for g in result) == 1


def test_sign_flip_cancels() -> None:
    """X between two T gates turns the second into its inverse."""
    assert _merge(1, T0, X0, T0) == (X0,)


def test_anticommuting_rotation_blocks() -> None:
    """Rotations do not merge across one about another axis."""
    gates = (T0, H0, T0, H0, T0)
    assert _merge(1, *gates) == gates


@pytest.mark.parametrize(
    "blocker",
    [
        Gate(GateType.BARRIER, (0,)),
        Gate(GateType.RESET, (0,)),
        Gate(GateType.MEASURE, (0,), clbit=0),
        Gate(GateType.CU1, (1,), (0,), angle=0.3),
    ],
)
def test_opaque_operations_block(blocker: Gate) -> None:
    """Rotations do not merge across operations they do not commute with."""
    rx = Gate(GateType.RX, (0,), angle=0.3)
    assert _merge(2, rx, blocker, rx) == (rx, blocker, rx)


def test_diagonal_opaque_gate_does_not_block_diagonal_rotation() -> None:
    """Z rotations pass a controlled phase."""
    cu1 = Gate(GateType.CU1, (1,), (0,), angle=0.3)
    assert len(_merge(2, T0, cu1, T0)) == 2


def test_toffoli_pair_t_count() -> None:
    """Two Toffolis cancel after decomposition."""
    toffoli = Gate(GateType.CNOT, (2,), (0, 1))
    circuit = Circuit(3, gates=[toffoli, toffoli])
    lowered = DecomposePass().optimize(circuit)
    assert sum(g.gate_type in {GateType.T, GateType.TDG} for g in lowered) == 14
    result = optimize(lowered, merge_rotations=True)
    assert are_equivalent(result, circuit)
    assert not any(g.gate_type in {GateType.T, GateType.TDG} for g in result)


def test_controlled_z_and_x_are_tracked_as_clifford() -> None:
    """Controlled X and Z are followed, not treated as opaque."""
    cz = Gate(GateType.Z, (1,), (0,))
    cx = Gate(GateType.X, (1,), (0,))
    rx = Gate(GateType.RX, (0,), angle=0.3)
    assert len(_merge(2, rx, cz, cz, rx)) == 3
    assert len(_merge(2, T1, cx, cx, T1)) == 3
    minus_pi = Gate(GateType.CU1, (1,), (0,), angle=-math.pi)
    assert len(_merge(2, rx, minus_pi, cz, rx)) == 3


def test_removed_rotation_does_not_block() -> None:
    """The two RX cancel, which clears the way for the T gates."""
    rx = Gate(GateType.RX, (0,), angle=0.3)
    result = _merge(1, T0, rx, Gate(GateType.RX, (0,), angle=-0.3), T0)
    assert [g.gate_type for g in result] == [GateType.RZ]


def test_block_index_matches_a_plain_scan() -> None:
    """The index gives the same answers as checking every term."""
    rng = random.Random(0)
    for _ in range(20):
        terms, paulis = _Terms(), []
        for position in range(600):
            qubit = rng.randrange(40)
            pauli = _Pauli(rng.getrandbits(1) << qubit, rng.getrandbits(2) << qubit)
            terms.append(_Term((pauli,), position, removed=rng.random() < 0.2))
            paulis.append(pauli)
            start = rng.randrange(position + 1)
            probe = _Pauli(1 << rng.randrange(40), rng.getrandbits(1) << qubit)
            expected = all(
                terms[i].removed or probe.commutes_with(paulis[i])
                for i in range(start + 1, position + 1)
            )
            assert terms.commute_after(probe, start) == expected


def test_index_skips_unrelated_rotations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Layers on many qubits must not scan every rotation in between."""
    calls = 0
    original = _Pauli.commutes_with

    def counting(self: _Pauli, other: _Pauli) -> bool:
        """Counts calls and forwards them."""
        nonlocal calls
        calls += 1
        return original(self, other)

    monkeypatch.setattr(_Pauli, "commutes_with", counting)
    size = 2000
    layer = [Gate(GateType.T, (q,)) for q in range(size)]
    result = _merge(size, *layer, *layer)
    assert len(result) == size
    assert calls <= 40 * size


@pytest.mark.parametrize("turn", [GateType.S, GateType.SDG])
@pytest.mark.parametrize("angle", [0.3, -0.3])
def test_quarter_turns_track_signs(turn: GateType, angle: float) -> None:
    """S and SDG turn X into Y with opposite signs."""
    rx = Gate(GateType.RX, (0,), angle=0.5)
    gates = [rx, Gate(turn, (0,)), Gate(GateType.RY, (0,), angle=angle)]
    circuit = Circuit(1, gates=gates)
    result = RotationMergingPass().optimize(circuit)
    assert len(result) == 2
    assert are_equivalent(circuit, result)


@pytest.mark.parametrize(
    "gate",
    [
        Gate(GateType.S, (1,), (0,)),
        Gate(GateType.H, (1,), (0,)),
        Gate(GateType.RZ, (0,), angle=math.pi / 2 + 1e-4),
    ],
)
def test_near_clifford_gates_block(gate: Gate) -> None:
    """These resemble a CZ, an H and an S, but are not Clifford gates."""
    for first in (GateType.RX, GateType.RY, GateType.RZ):
        for second in (GateType.RX, GateType.RY, GateType.RZ):
            for qubit in gate.all_qubits:
                rotations = [Gate(t, (qubit,), angle=0.3) for t in (first, second)]
                circuit = Circuit(2, gates=[rotations[0], gate, rotations[1]])
                result = RotationMergingPass().optimize(circuit)
                assert are_equivalent(circuit, result), circuit


def test_controlled_s_is_not_a_controlled_z() -> None:
    """A CZ would undo it and let the rotations merge."""
    rx = Gate(GateType.RX, (0,), angle=0.3)
    cs, cz = (Gate(t, (1,), (0,)) for t in (GateType.S, GateType.Z))
    assert _merge(2, rx, cs, cz, rx) == (rx, cs, cz, rx)
