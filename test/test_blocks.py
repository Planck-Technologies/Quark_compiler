"""Tests for the resynthesis of blocks with fewer two-qubit gates."""

import math
import random

import pytest
from helpers import non_clifford_count, random_circuit

from quark_compiler import (
    BlockResynthesisPass,
    Circuit,
    DecomposePass,
    Gate,
    GateType,
    are_equivalent,
    optimize,
)
from quark_compiler.blocks import cnot_cost


def _cnot(control: int, target: int) -> Gate:
    """Builds a CNOT."""
    return Gate(GateType.CNOT, (target,), (control,))


def _cnots(circuit: Circuit) -> int:
    """The number of CNOTs a circuit needs, not counting opaque gates."""
    return sum(cnot_cost(gate) or 0 for gate in circuit)


@pytest.mark.parametrize("controlled", [False, True], ids=["plain", "controlled"])
@pytest.mark.parametrize("max_qubits", [2, 3, 4])
def test_random_circuits_are_preserved(max_qubits: int, controlled: bool) -> None:
    """The result is equivalent and never costs more."""
    rng = random.Random(max_qubits)
    resynthesis = BlockResynthesisPass(max_qubits)
    changed = 0
    for _ in range(300):
        circuit = random_circuit(rng, controlled=controlled)
        before = circuit.gates
        result = resynthesis.optimize(circuit)
        assert circuit.gates == before, "the input was modified"
        assert are_equivalent(circuit, result), f"\n{circuit}\n{result}"
        assert (_cnots(result), len(result)) <= (_cnots(circuit), len(circuit))
        assert non_clifford_count(result) <= non_clifford_count(circuit)
        changed += result != circuit
    assert changed > 20


@pytest.mark.parametrize("max_qubits", [2, 3, 4])
def test_dense_circuits_are_preserved(max_qubits: int) -> None:
    """Covers blocks with many CNOTs, SWAPs, CZs and rotations about every axis."""
    rng = random.Random(max_qubits)
    resynthesis = BlockResynthesisPass(max_qubits)
    two_qubit = [GateType.CNOT, GateType.SWAP, GateType.Z]
    one_qubit = [GateType.H, GateType.S, GateType.SDG, GateType.T, GateType.Y]
    rotations = [GateType.RX, GateType.RY, GateType.RZ]
    before = after = 0
    for _ in range(60):
        circuit = Circuit(4)
        for _ in range(40):
            a, b = rng.sample(range(4), 2)
            kind = rng.random()
            if kind < 0.4:
                gate_type = rng.choice(two_qubit)
                if gate_type is GateType.SWAP:
                    circuit.add_gate(Gate(gate_type, (a, b)))
                else:
                    circuit.add_gate(Gate(gate_type, (a,), (b,)))
            elif kind < 0.8:
                circuit.add_gate(Gate(rng.choice(one_qubit), (a,)))
            else:
                angle = rng.choice([rng.uniform(-9, 9), math.pi / 2, -math.pi / 2])
                circuit.add_gate(Gate(rng.choice(rotations), (a,), angle=angle))
        result = resynthesis.optimize(circuit)
        assert are_equivalent(circuit, result), f"\n{circuit}\n{result}"
        assert _cnots(result) <= _cnots(circuit)
        assert non_clifford_count(result) <= non_clifford_count(circuit)
        before += _cnots(circuit)
        after += _cnots(result)
    assert after < 0.85 * before


def test_two_qubit_clifford_needs_at_most_three_cnots() -> None:
    """Three CNOTs suffice for every Clifford circuit on two qubits."""
    rng = random.Random(0)
    for _ in range(50):
        gates = []
        for _ in range(8):
            gates.append(_cnot(*rng.sample(range(2), 2)))
            gates.append(
                Gate(rng.choice([GateType.H, GateType.S]), (rng.randrange(2),))
            )
        circuit = Circuit(2, gates=gates)
        result = BlockResynthesisPass(2).optimize(circuit)
        assert are_equivalent(circuit, result)
        assert _cnots(result) <= 3


def test_block_reaches_past_commuting_gates() -> None:
    """A gate that shares the control does not separate the block."""
    x_rotation = Gate(GateType.RX, (1,), angle=0.3)
    gates = [
        _cnot(0, 1),
        x_rotation,
        _cnot(0, 2),
        Gate(GateType.S, (0,)),
        _cnot(0, 1),
    ]
    result = BlockResynthesisPass(2).optimize(Circuit(3, gates=gates))
    assert are_equivalent(Circuit(3, gates=gates), result)
    assert _cnots(result) == 1


@pytest.mark.parametrize(
    "separator",
    [
        Gate(GateType.MEASURE, (0,), clbit=0),
        Gate(GateType.RESET, (0,)),
        Gate(GateType.BARRIER, (0, 1)),
    ],
)
def test_blocks_stop_at_non_unitary_gates(separator: Gate) -> None:
    """Nothing moves across a measurement, reset or barrier."""
    circuit = Circuit(2, 1, [_cnot(0, 1), separator, _cnot(0, 1)])
    assert BlockResynthesisPass(2).optimize(circuit) == circuit


def test_single_swap_and_cz_are_kept() -> None:
    """Gates are not lowered unless that saves something."""
    gates = [Gate(GateType.SWAP, (0, 1)), Gate(GateType.Z, (3,), (2,))]
    circuit = Circuit(4, gates=gates)
    assert BlockResynthesisPass().optimize(circuit) == circuit


@pytest.mark.parametrize("max_qubits", [1, 5])
def test_block_size_is_validated(max_qubits: int) -> None:
    """Only blocks of 2 to 4 qubits are supported."""
    with pytest.raises(ValueError, match="max_qubits"):
        BlockResynthesisPass(max_qubits)


def test_cache_stays_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Old entries are dropped, which must not change results."""
    circuit = random_circuit(random.Random(0), num_gates=200)
    expected = BlockResynthesisPass().optimize(circuit)
    monkeypatch.setattr(BlockResynthesisPass, "_CACHE_SIZE", 2)
    resynthesis = BlockResynthesisPass()
    assert resynthesis.optimize(circuit) == expected
    assert len(resynthesis._cache) == 2


@pytest.mark.parametrize("block_size", [1, 2, 3, 4])
def test_pipeline_block_size(block_size: int) -> None:
    """Larger blocks find savings on a Toffoli chain, and 1 finds none."""
    toffolis = [Gate(GateType.CNOT, (q + 2,), (q, q + 1)) for q in (0, 1, 2, 1, 0)]
    lowered = DecomposePass().optimize(Circuit(5, gates=toffolis))
    baseline = optimize(lowered, merge_rotations=True)
    result = optimize(lowered, merge_rotations=True, block_size=block_size)
    assert are_equivalent(lowered, result)
    assert non_clifford_count(result) <= non_clifford_count(baseline)
    if block_size > 1:
        assert _cnots(result) < _cnots(baseline)


def test_pipeline_quality_on_a_toffoli_chain() -> None:
    """Pins the results in the README, which no other test would notice."""
    down = [Gate(GateType.CNOT, (q + 2,), (q, q + 1)) for q in range(4)]
    chain = Circuit(6, gates=[*down, *reversed(down[:-1])])
    result = optimize(chain, decompose=True, merge_rotations=True, block_size=3)
    assert are_equivalent(chain, result)
    assert _cnots(result) <= 26
    assert non_clifford_count(result) <= 31


@pytest.mark.parametrize(
    "gates",
    [
        [_cnot(0, 1), Gate(GateType.RX, (1,), angle=math.pi / 2 + 1e-6), _cnot(0, 1)],
        [
            Gate(GateType.CU1, (1,), (0,), angle=math.pi + 1e-6),
            Gate(GateType.H, (1,)),
            Gate(GateType.Z, (1,), (0,)),
            Gate(GateType.H, (1,)),
            _cnot(0, 1),
        ],
    ],
    ids=["rotation", "controlled phase"],
)
def test_almost_clifford_angles_are_not_rounded(gates: list[Gate]) -> None:
    """Only angles within the tolerance count as Clifford gates."""
    circuit = Circuit(2, gates=gates)
    assert are_equivalent(circuit, BlockResynthesisPass(2).optimize(circuit))


def test_equal_cnots_with_fewer_gates_is_an_improvement() -> None:
    """The X gates only flip the angle, but a ZZ rotation needs two CNOTs."""
    x, rz = Gate(GateType.X, (1,)), Gate(GateType.RZ, (1,), angle=0.3)
    circuit = Circuit(2, gates=[_cnot(0, 1), x, rz, x, _cnot(0, 1)])
    result = BlockResynthesisPass(2).optimize(circuit)
    assert are_equivalent(circuit, result)
    assert _cnots(result) == 2
    assert len(result) < len(circuit)


def test_swap_counts_as_three_cnots() -> None:
    """The guarantee is about CNOTs, not about the number of two-qubit gates."""
    gates = [Gate(GateType.SWAP, (0, 1)), Gate(GateType.SWAP, (1, 2)), _cnot(0, 1)]
    circuit = Circuit(3, gates=gates)
    result = optimize(circuit, block_size=3)
    assert are_equivalent(circuit, result)
    assert _cnots(result) < _cnots(circuit) == 7


@pytest.mark.parametrize("block_size", [0, 5])
def test_pipeline_rejects_bad_block_size(block_size: int) -> None:
    """The option is checked before any work is done."""
    with pytest.raises(ValueError, match="block_size"):
        optimize(Circuit(1), block_size=block_size)
