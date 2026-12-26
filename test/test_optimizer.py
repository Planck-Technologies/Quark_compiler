"""Tests for the local optimization passes and the pipeline."""

import math

import pytest

from quark_compiler.circuit import Circuit
from quark_compiler.gate import Gate, GateType
from quark_compiler.optimizer import (
    GateCancellationPass,
    HadamardConjugationPass,
    NamedGatePass,
    Pass,
    PassManager,
)
from quark_compiler.pipeline import optimize


def test_baseline_optimizer_returns_copy() -> None:
    """Test that the baseline optimizer returns a new Circuit instance with identical gates."""
    circ = Circuit(2)
    circ.add_gate(Gate(GateType.H, (0,)))
    circ.add_gate(Gate(GateType.X, (1,)))
    optimizer = GateCancellationPass()
    optimized_circuit = optimizer.optimize(circ)
    assert optimized_circuit is not circ
    assert optimized_circuit.num_qubits == circ.num_qubits
    assert optimized_circuit.gates == circ.gates


def test_single_qubit_cancellation() -> None:
    """Test that two adjacent identical self-inverse gates cancel."""
    circ = Circuit(1)
    circ.add_gate(Gate(GateType.X, (0,)))
    circ.add_gate(Gate(GateType.X, (0,)))
    optimizer = GateCancellationPass()
    optimized_circuit = optimizer.optimize(circ)
    assert optimized_circuit.gates == ()


def test_single_qubit_commutation_cancellation() -> None:
    """Test that two identical self-inverse gates cancel after commuting past an intervening gate."""
    circ = Circuit(2)
    circ.add_gate(Gate(GateType.X, (0,)))
    circ.add_gate(Gate(GateType.Z, (1,)))
    circ.add_gate(Gate(GateType.X, (0,)))
    optimizer = GateCancellationPass()
    optimized_circuit = optimizer.optimize(circ)
    assert optimized_circuit.gates == (Gate(GateType.Z, (1,)),)


def test_multi_qubit_cancellation() -> None:
    """Test CNOT adjacent cancellation."""
    circ = Circuit(2)
    circ.add_gate(Gate(GateType.CNOT, (1,), (0,)))
    circ.add_gate(Gate(GateType.CNOT, (1,), (0,)))
    optimizer = GateCancellationPass()
    optimized_circuit = optimizer.optimize(circ)
    assert optimized_circuit.gates == ()


def test_multi_qubit_commutation_cancellation() -> None:
    """Test CNOT lookahead cancellation with commuting gates on target and control lines."""
    circ = Circuit(2)
    circ.add_gate(Gate(GateType.CNOT, (1,), (0,)))
    circ.add_gate(Gate(GateType.X, (1,)))
    circ.add_gate(Gate(GateType.Z, (0,)))
    circ.add_gate(Gate(GateType.CNOT, (1,), (0,)))
    optimizer = GateCancellationPass()
    optimized_circuit = optimizer.optimize(circ)
    assert optimized_circuit.gates == (
        Gate(GateType.X, (1,)),
        Gate(GateType.Z, (0,)),
    )


def test_non_cancellation_due_to_non_commutation() -> None:
    """Test that non-commuting intervening gates block cancellation."""
    circ = Circuit(1)
    circ.add_gate(Gate(GateType.X, (0,)))
    circ.add_gate(Gate(GateType.Z, (0,)))
    circ.add_gate(Gate(GateType.X, (0,)))
    optimizer = GateCancellationPass()
    optimized_circuit = optimizer.optimize(circ)
    assert optimized_circuit.gates == (
        Gate(GateType.X, (0,)),
        Gate(GateType.Z, (0,)),
        Gate(GateType.X, (0,)),
    )


def test_nested_cancellation() -> None:
    """Test that cancellations can be nested and repeated across multiple passes."""
    circ = Circuit(2)
    circ.add_gate(Gate(GateType.H, (0,)))
    circ.add_gate(Gate(GateType.CNOT, (1,), (0,)))
    circ.add_gate(Gate(GateType.CNOT, (1,), (0,)))
    circ.add_gate(Gate(GateType.H, (0,)))
    optimizer = GateCancellationPass()
    optimized_circuit = optimizer.optimize(circ)
    assert optimized_circuit.gates == ()


def test_cnot_lookahead_fails_on_second_wire() -> None:
    """Test that lookahead fails if one of the CNOT lines is blocked by a non-commuting gate."""
    circ = Circuit(2)
    circ.add_gate(Gate(GateType.CNOT, (1,), (0,)))
    circ.add_gate(Gate(GateType.Z, (1,)))
    circ.add_gate(Gate(GateType.CNOT, (1,), (0,)))
    optimizer = GateCancellationPass()
    optimized_circuit = optimizer.optimize(circ)
    assert optimized_circuit.gates == (
        Gate(GateType.CNOT, (1,), (0,)),
        Gate(GateType.Z, (1,)),
        Gate(GateType.CNOT, (1,), (0,)),
    )


def test_rewiring_intervening_gates_with_outer_neighbors() -> None:
    """Test that graph rewiring correctly bridges intervening gates when outer neighbors exist."""
    circ = Circuit(2)
    circ.add_gate(Gate(GateType.H, (0,)))
    circ.add_gate(Gate(GateType.X, (0,)))
    circ.add_gate(Gate(GateType.CNOT, (0,), (1,)))
    circ.add_gate(Gate(GateType.X, (0,)))
    circ.add_gate(Gate(GateType.H, (0,)))
    optimizer = GateCancellationPass()
    optimized_circuit = optimizer.optimize(circ)
    assert optimized_circuit.gates == (
        Gate(GateType.H, (0,)),
        Gate(GateType.CNOT, (0,), (1,)),
        Gate(GateType.H, (0,)),
    )


def test_parametric_gate_merging() -> None:
    """Test that consecutive parametric gates merge and sum their angles."""
    circ = Circuit(1)
    circ.add_gate(Gate(GateType.RZ, (0,), angle=math.pi / 2))
    circ.add_gate(Gate(GateType.RZ, (0,), angle=math.pi / 2))
    optimizer = GateCancellationPass()
    optimized_circuit = optimizer.optimize(circ)
    assert len(optimized_circuit.gates) == 1
    assert optimized_circuit.gates[0].gate_type == GateType.RZ
    assert math.isclose(optimized_circuit.gates[0].angle, math.pi)


def test_mixed_axis_gate_merging() -> None:
    """Test that S, T, and Z merge properly."""
    circ = Circuit(1)
    circ.add_gate(Gate(GateType.S, (0,)))
    circ.add_gate(Gate(GateType.S, (0,)))
    optimizer = GateCancellationPass()
    optimized_circuit = optimizer.optimize(circ)
    assert len(optimized_circuit.gates) == 1
    assert optimized_circuit.gates[0].gate_type == GateType.RZ
    assert math.isclose(optimized_circuit.gates[0].angle, math.pi)


def test_merging_cancellation_identity() -> None:
    """Test that merging resulting in an identity gate removes the gates entirely."""
    circ = Circuit(1)
    circ.add_gate(Gate(GateType.RZ, (0,), angle=math.pi))
    circ.add_gate(Gate(GateType.Z, (0,)))  # equivalent to RZ(pi)
    optimizer = GateCancellationPass()
    optimized_circuit = optimizer.optimize(circ)
    assert optimized_circuit.gates == ()


def test_x_rotation_does_not_cross_cnot_control() -> None:
    """Test that X and RX do not merge across the control line of a CNOT."""
    circ = Circuit(2)
    circ.add_gate(Gate(GateType.X, (0,)))
    circ.add_gate(Gate(GateType.CNOT, (1,), (0,)))
    circ.add_gate(Gate(GateType.RX, (0,), angle=math.pi))
    assert GateCancellationPass().optimize(circ).gates == circ.gates


def test_commutation_merging_valid() -> None:
    """Z and RZ(pi) cancel across the control of a CNOT."""
    circ = Circuit(2)
    circ.add_gate(Gate(GateType.Z, (0,)))
    circ.add_gate(Gate(GateType.CNOT, (1,), (0,)))
    circ.add_gate(Gate(GateType.RZ, (0,), angle=math.pi))
    optimizer = GateCancellationPass()
    optimized_circuit = optimizer.optimize(circ)
    assert optimized_circuit.gates == (Gate(GateType.CNOT, (1,), (0,)),)


def test_commutation_merging_non_identity() -> None:
    """Test that non-adjacent mergeable gates merge to a non-identity gate without causing DAG cycles."""
    circ = Circuit(2)
    # RZ(pi/2) on 0
    circ.add_gate(Gate(GateType.RZ, (0,), angle=math.pi / 2))
    # Intervening CNOT control on 0, target on 1 (RZ commutes with CNOT control)
    circ.add_gate(Gate(GateType.CNOT, (1,), (0,)))
    # RZ(pi/2) on 0
    circ.add_gate(Gate(GateType.RZ, (0,), angle=math.pi / 2))

    optimizer = GateCancellationPass()
    optimized_circuit = optimizer.optimize(circ)

    # Should merge the two RZ into RZ(pi), and keep CNOT
    assert len(optimized_circuit.gates) == 2

    # Due to topological sort, the exact ordering might place RZ first or CNOT first
    # depending on DAG. We just check both gates exist.
    assert any(
        g.gate_type == GateType.RZ and math.isclose(g.angle, math.pi)
        for g in optimized_circuit.gates
    )
    assert any(g.gate_type == GateType.CNOT for g in optimized_circuit.gates)


def _cancel(num_qubits: int, *gates: Gate) -> tuple[Gate, ...]:
    """Runs the cancellation pass on some gates."""
    return GateCancellationPass().optimize(Circuit(num_qubits, 1, gates)).gates


def test_symmetric_gates_cancel_in_either_order() -> None:
    """The qubit order of SWAP and CU1 is irrelevant."""
    assert _cancel(2, Gate(GateType.SWAP, (0, 1)), Gate(GateType.SWAP, (1, 0))) == ()
    cu1 = Gate(GateType.CU1, (1,), (0,), angle=0.3)
    assert _cancel(2, cu1, Gate(GateType.CU1, (0,), (1,), angle=-0.3)) == ()
    (merged,) = _cancel(2, cu1, cu1)
    assert merged == Gate(GateType.CU1, (1,), (0,), angle=0.6)


def test_controlled_named_gates_merge_exactly() -> None:
    """Controlled Z, S and T are controlled phases, not controlled RZ."""
    (merged,) = _cancel(2, Gate(GateType.S, (1,), (0,)), Gate(GateType.T, (0,), (1,)))
    assert merged.gate_type is GateType.CU1
    assert math.isclose(merged.angle, 3 * math.pi / 4)
    rz = Gate(GateType.RZ, (1,), (0,), angle=0.5)
    assert len(_cancel(2, Gate(GateType.S, (1,), (0,)), rz)) == 2


def test_lone_identity_is_removed() -> None:
    """A full turn is dropped without a partner."""
    assert _cancel(1, Gate(GateType.RZ, (0,), angle=2 * math.pi)) == ()


def test_cnots_commute_through_shared_control_or_target() -> None:
    """CNOTs cancel past one that shares a control or target."""
    a, b = Gate(GateType.CNOT, (1,), (0,)), Gate(GateType.CNOT, (2,), (0,))
    assert _cancel(3, a, b, a) == (b,)
    a, b = Gate(GateType.CNOT, (2,), (0,)), Gate(GateType.CNOT, (2,), (1,))
    assert _cancel(3, a, b, a) == (b,)


@pytest.mark.parametrize(
    "blocker",
    [
        Gate(GateType.BARRIER, (0,)),
        Gate(GateType.RESET, (0,)),
        Gate(GateType.MEASURE, (0,), clbit=0),
    ],
)
def test_non_unitary_operations_block(blocker: Gate) -> None:
    """Nothing is optimized across measurements, resets and barriers."""
    z, h = Gate(GateType.Z, (0,)), Gate(GateType.H, (0,))
    assert _cancel(1, z, blocker, z) == (z, blocker, z)
    assert _cancel(1, blocker, blocker) == (blocker, blocker)
    circuit = Circuit(1, 1, [h, blocker, h, z, h, blocker, z])
    assert optimize(circuit).gates == (h, blocker, Gate(GateType.X, (0,)), blocker, z)


def test_irreducible_circuit_keeps_its_order() -> None:
    """Gates are not shuffled when there is nothing to do."""
    gates = [
        Gate(GateType.H, (0,)),
        Gate(GateType.T, (0,)),
        Gate(GateType.H, (1,)),
        Gate(GateType.CNOT, (2,), (1,)),
        Gate(GateType.H, (0,)),
    ]
    assert _cancel(3, *gates) == tuple(gates)


@pytest.mark.parametrize("shape", ["hadamards", "alternating", "repeated"])
def test_search_work_grows_linearly(
    shape: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Counts basis lookups, which unlike a time limit is deterministic."""
    size = 1000
    cnots = [Gate(GateType.CNOT, (t,), (0,)) for t in range(1, size + 1)]
    if shape == "hadamards":
        gates = [Gate(GateType.H, (t,)) for t in range(1, size + 1)] + cnots
    elif shape == "alternating":
        rz = Gate(GateType.RZ, (0,), angle=0.001)
        gates = [g for cnot in cnots for g in (rz, cnot)]
    else:
        gates = cnots + cnots
    calls = 0
    original = Gate.basis

    def counting(self: Gate, qubit: int) -> str | None:
        """Counts calls and forwards them."""
        nonlocal calls
        calls += 1
        return original(self, qubit)

    monkeypatch.setattr(Gate, "basis", counting)
    GateCancellationPass().optimize(Circuit(size + 1, gates=gates))
    assert calls <= 2 * len(gates)


def test_cancelling_a_blocker_exposes_the_gates_around_it() -> None:
    """Nested pairs cancel in one sweep."""
    z, h = Gate(GateType.Z, (0,)), Gate(GateType.H, (0,))
    assert _cancel(1, z, h, z, z, h, z) == ()


def test_pipeline_options() -> None:
    """The options lower gates and choose named gates."""
    cu1 = Gate(GateType.CU1, (1,), (0,), angle=math.pi / 2)
    rz = Gate(GateType.RZ, (0,), angle=3 * math.pi / 4)
    circuit = Circuit(2, gates=[cu1, rz])
    assert optimize(circuit).gates == circuit.gates
    lowered = optimize(circuit, decompose=True)
    assert all(len(g.all_qubits) == 1 or g.gate_type is GateType.CNOT for g in lowered)
    assert all(g.angle is None for g in optimize(circuit, clifford_t=True).gates[1:])


def test_hadamard_conjugation() -> None:
    """H changes the axis of the gate between two of them."""
    h = Gate(GateType.H, (0,))
    cases = {
        Gate(GateType.X, (0,)): Gate(GateType.Z, (0,)),
        Gate(GateType.Z, (0,)): Gate(GateType.X, (0,)),
        Gate(GateType.Y, (0,)): Gate(GateType.Y, (0,)),
        Gate(GateType.RX, (0,), angle=0.3): Gate(GateType.RZ, (0,), angle=0.3),
        Gate(GateType.RZ, (0,), angle=0.3): Gate(GateType.RX, (0,), angle=0.3),
        Gate(GateType.RY, (0,), angle=0.3): Gate(GateType.RY, (0,), angle=-0.3),
    }
    for middle, expected in cases.items():
        circuit = Circuit(1, gates=[h, middle, h])
        assert HadamardConjugationPass().optimize(circuit).gates == (expected,)
    t = Circuit(1, gates=[h, Gate(GateType.T, (0,)), h])
    assert HadamardConjugationPass().optimize(t) == t


def test_hadamards_reverse_cnot() -> None:
    """Four Hadamards swap the control and target."""
    both = [Gate(GateType.H, (0,)), Gate(GateType.H, (1,))]
    cnot = Gate(GateType.CNOT, (1,), (0,))
    circuit = Circuit(2, gates=[*both, cnot, *both])
    reversed_cnot = Gate(GateType.CNOT, (0,), (1,))
    assert HadamardConjugationPass().optimize(circuit).gates == (reversed_cnot,)
    partial = Circuit(2, gates=[*both, cnot, both[0]])
    assert HadamardConjugationPass().optimize(partial) == partial


def test_named_gates() -> None:
    """Multiples of pi/4 get names, optionally as two gates."""

    def names(split: bool, k: int) -> list[str]:
        """The names of the gates that replace RZ(k * pi/4)."""
        rz = Gate(GateType.RZ, (0,), angle=k * math.pi / 4)
        result = NamedGatePass(split).optimize(Circuit(1, gates=[rz]))
        return [g.gate_type.value for g in result]

    singles = {1: ["T"], 2: ["S"], 4: ["Z"], 6: ["SDG"], 7: ["TDG"], -1: ["TDG"]}
    for k, expected in singles.items():
        assert names(False, k) == names(True, k) == expected
    assert names(False, 3) == names(False, 5) == ["RZ"]
    assert names(True, 3) == ["S", "T"]
    assert names(True, 5) == ["SDG", "TDG"]
    for rotation, name in ((GateType.RX, GateType.X), (GateType.RY, GateType.Y)):
        half_turn = Circuit(1, gates=[Gate(rotation, (0,), angle=math.pi)])
        assert NamedGatePass().optimize(half_turn).gates == (Gate(name, (0,)),)
    near = Circuit(1, gates=[Gate(GateType.RZ, (0,), angle=math.pi / 4 + 1e-6)])
    assert NamedGatePass().optimize(near) == near
    controlled = Circuit(2, gates=[Gate(GateType.RZ, (1,), (0,), angle=math.pi)])
    assert NamedGatePass().optimize(controlled) == controlled


def test_pass_manager_repeats_only_when_asked() -> None:
    """The first round turns the inner H Z H into X, the second the outer H X H."""
    h, z = Gate(GateType.H, (0,)), Gate(GateType.Z, (0,))
    circuit = Circuit(1, gates=[h, h, z, h, h])
    passes = [HadamardConjugationPass(), GateCancellationPass()]
    x = Gate(GateType.X, (0,))
    assert PassManager(passes).optimize(circuit).gates == (h, x, h)
    assert PassManager(passes, repeat=True).optimize(circuit).gates == (z,)


def test_hadamard_is_used_only_once() -> None:
    """H X H X H has two overlapping matches, but the middle H is shared."""
    h, x, z = (Gate(t, (0,)) for t in (GateType.H, GateType.X, GateType.Z))
    circuit = Circuit(1, gates=[h, x, h, x, h])
    assert HadamardConjugationPass().optimize(circuit).gates == (z, x, h)


def test_gates_without_a_basis_block_each_other() -> None:
    """Overlapping SWAPs and barriers do not commute."""
    swap = Gate(GateType.SWAP, (0, 1))
    for blocker in (Gate(GateType.BARRIER, (0, 1)), Gate(GateType.SWAP, (1, 2))):
        assert _cancel(3, swap, blocker, swap) == (swap, blocker, swap)


def test_pipeline_repeats_and_cancels() -> None:
    """One pass can create work for an earlier one."""
    h, z = Gate(GateType.H, (0,)), Gate(GateType.Z, (0,))
    cnot = Gate(GateType.CNOT, (1,), (0,))
    assert optimize(Circuit(2, gates=[cnot, cnot])).gates == ()
    # The X only cancels once H Z H has been rewritten to X.
    x = Gate(GateType.X, (0,))
    assert optimize(Circuit(1, gates=[h, z, h, x])).gates == ()


def test_pass_manager_stops_when_every_pass_is_done() -> None:
    """Passes that already returned their input are not run again."""
    calls: list[str] = []

    class Recorder:
        """Cancels gates or does nothing, and counts its calls."""

        def __init__(self, name: str, inner: Pass | None = None) -> None:
            """Wraps an optional pass."""
            self.name, self.inner = name, inner

        def optimize(self, circuit: Circuit) -> Circuit:
            """Applies the wrapped pass."""
            calls.append(self.name)
            return self.inner.optimize(circuit) if self.inner else circuit

    circuit = Circuit(1, gates=[Gate(GateType.H, (0,))] * 2)
    passes = [Recorder("cancel", GateCancellationPass()), Recorder("nothing")]
    assert len(PassManager(passes, repeat=True).optimize(circuit)) == 0
    assert calls == ["cancel", "nothing", "cancel"]
