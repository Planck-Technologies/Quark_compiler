"""Tests for operations that depend on classical bits."""

import math
import pickle
import random

import pytest
from helpers import have_equal_results, random_dynamic_circuit, with_final_state

from quark_compiler import (
    Circuit,
    Condition,
    DecomposePass,
    Gate,
    GateType,
    LinearSectionPass,
    QasmError,
    RotationSynthesisPass,
    from_qasm,
    optimize,
    outcome_probabilities,
    to_qasm,
)

HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
IF_SET = Condition(range(1), 1)
FLIP = Gate(GateType.X, (1,)).conditioned_on(IF_SET)
MEASURE = Gate(GateType.MEASURE, (0,), clbit=0)

TELEPORT = """qreg q[3]; creg a[1]; creg b[1]; creg out[1];
ry(1.1) q[0]; h q[1]; cx q[1], q[2];
cx q[0], q[1]; h q[0];
measure q[0] -> a[0]; measure q[1] -> b[0];
if(b==1) x q[2];
if(a==1) z q[2];
ry(-1.1) q[2];
measure q[2] -> out[0];
"""


def test_conditions_are_validated() -> None:
    """The bits must exist and be able to hold the value."""
    for bits, value in ((range(0), 0), (range(0, 4, 2), 1), (range(-1, 1), 0)):
        with pytest.raises(ValueError, match="Invalid"):
            Condition(bits, value)
    for value in (-1, 4):
        with pytest.raises(ValueError, match="cannot hold"):
            Condition(range(2), value)
    with pytest.raises(TypeError):
        Condition([0], 1)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        Condition(range(1), 0.5)  # ty: ignore[invalid-argument-type]


def test_conditional_gates_are_validated() -> None:
    """An IF gate needs a condition, and a body on the same qubits."""
    x = Gate(GateType.X, (1,))
    with pytest.raises(ValueError, match="requires"):
        Gate(GateType.IF, (1,), body=x)
    with pytest.raises(ValueError, match="requires"):
        Gate(GateType.IF, (1,), condition=IF_SET)
    with pytest.raises(ValueError, match="same qubits"):
        Gate(GateType.IF, (0,), condition=IF_SET, body=x)
    with pytest.raises(ValueError, match="does not accept"):
        Gate(GateType.X, (1,), condition=IF_SET)
    with pytest.raises(ValueError, match="does not accept"):
        Gate(GateType.X, (1,), body=x)
    for gate in (FLIP, Gate(GateType.BARRIER, (0,))):
        with pytest.raises(ValueError, match="cannot be conditional"):
            gate.conditioned_on(IF_SET)
    with pytest.raises(IndexError, match="Classical"):
        Circuit(2, gates=[FLIP])


def test_conditional_gates_are_opaque() -> None:
    """Passes that only know unitary gates leave conditional ones alone."""
    assert FLIP == Gate(GateType.X, (1,)).conditioned_on(Condition(range(1), 1))
    assert FLIP != Gate(GateType.X, (1,)).conditioned_on(Condition(range(1), 0))
    assert pickle.loads(pickle.dumps(FLIP)) == FLIP
    assert not FLIP.is_unitary and FLIP.operation == Gate(GateType.X, (1,))
    assert FLIP.basis(1) is None and FLIP.rotation is None and FLIP.site is None
    assert repr(FLIP) == "Gate(IF, c[0:1] == 1, Gate(X, targets=[1]))"
    with pytest.raises(NotImplementedError):
        _ = FLIP.inverse
    tiny = Gate(GateType.RZ, (0,), angle=0.0).conditioned_on(IF_SET)
    assert tiny.is_identity and not FLIP.is_identity
    circuit = Circuit(2, 1, [MEASURE, FLIP, FLIP, tiny])
    assert list(optimize(circuit)) == [MEASURE, FLIP, FLIP]


def test_order_of_classical_bits() -> None:
    """Operations that use the same classical bit only commute if both read it."""
    other = Gate(GateType.H, (2,)).conditioned_on(IF_SET)
    overwrite = Gate(GateType.MEASURE, (2,), clbit=0)
    unrelated = Gate(GateType.MEASURE, (2,), clbit=1)
    assert FLIP.commutes_with(other)
    for a, b in ((MEASURE, FLIP), (FLIP, overwrite), (MEASURE, overwrite)):
        assert not a.commutes_with(b) and not b.commutes_with(a)
        circuit = Circuit(3, 2, [a, b])
        assert circuit.depth() == 2
        dag = circuit.to_dag()
        assert dag.edges[(0, a), (1, b)] == {"qubits": set(), "clbits": {0}}
    for a, b in ((MEASURE, unrelated), (FLIP, other), (FLIP, unrelated)):
        assert a.commutes_with(b)
        circuit = Circuit(3, 2, [a, b])
        assert circuit.depth() == 1
        assert not circuit.to_dag().edges
    # Two readers wait for the first writer, and the second writer for both.
    dag = Circuit(3, 2, [MEASURE, FLIP, other, MEASURE]).to_dag()
    edges = {(a[0], b[0]) for a, b in dag.edges}
    assert edges == {(0, 1), (0, 2), (1, 3), (2, 3), (0, 3)}
    own = Gate(GateType.MEASURE, (1,), clbit=0).conditioned_on(IF_SET)
    assert own.written_clbit == 0 and own.all_clbits == {0}
    assert not Circuit(2, 1, [own]).to_dag().edges


def test_simulator_follows_conditions() -> None:
    """The results of small circuits are known."""
    h = Gate(GateType.H, (0,))
    result = outcome_probabilities(Circuit(2, 1, [h, MEASURE]))
    assert result == pytest.approx({(0,): 0.5, (1,): 0.5})
    read = Gate(GateType.MEASURE, (1,), clbit=1)
    result = outcome_probabilities(Circuit(2, 2, [h, MEASURE, FLIP, read]))
    assert result == pytest.approx({(0, 0): 0.5, (1, 1): 0.5})
    reset = Gate(GateType.RESET, (0,))
    result = outcome_probabilities(Circuit(2, 1, [h, reset, MEASURE]))
    assert result == pytest.approx({(0,): 1})
    two = Gate(GateType.X, (0,)).conditioned_on(Condition(range(1, 3), 2))
    x = Gate(GateType.X, (0,))
    gates = [x, Gate(GateType.MEASURE, (0,), clbit=2), two, MEASURE]
    assert outcome_probabilities(Circuit(1, 3, gates)) == pytest.approx({(0, 0, 1): 1})
    with pytest.raises(ValueError, match="qubits"):
        outcome_probabilities(Circuit(11))


def test_teleportation() -> None:
    """The third qubit gets the state of the first one, for all four results."""
    for circuit in (
        from_qasm(HEADER + TELEPORT),
        optimize(from_qasm(HEADER + TELEPORT), decompose=True, results_only=True),
    ):
        result = outcome_probabilities(circuit)
        expected = {(a, b, 0): 0.25 for a in (0, 1) for b in (0, 1)}
        assert result == pytest.approx(expected)


def test_import_of_conditions() -> None:
    """A condition applies to everything a statement stands for."""
    source = HEADER + "qreg q[2]; creg a[2]; creg b[3];\n"
    circuit = from_qasm(source + "if (b == 5) h q;")
    condition = Condition(range(2, 5), 5)
    expected = [Gate(GateType.H, (q,)).conditioned_on(condition) for q in (0, 1)]
    assert list(circuit) == expected
    bell = "gate bell x, y { h x; barrier x, y; cx x, y; } if(b==0) bell q[0], q[1];"
    first, barrier, last = from_qasm(source + bell)
    assert barrier.gate_type is GateType.BARRIER
    assert first.condition == last.condition == Condition(range(2, 5), 0)
    circuit = from_qasm(source + "if(a==1) reset q[0]; if(b==2) measure q -> a;")
    kinds = [gate.operation.gate_type for gate in circuit]
    assert kinds == [GateType.RESET, GateType.MEASURE, GateType.MEASURE]
    circuit = from_qasm(source + "if(a==1) measure q[1] -> a[0];")
    assert circuit.gates[0].written_clbit == 0
    # These registers can never have such a value.
    assert not from_qasm(source + f"if(a==4) x q[0]; if(b=={'9' * 500}) x q[0];").gates


def test_export_of_conditions() -> None:
    """Every compared range of bits becomes a register of its own."""
    a, b = Condition(range(1, 3), 2), Condition(range(4, 5), 1)
    gates = [Gate(GateType.MEASURE, (0,), clbit=i) for i in range(6)]
    gates += [Gate(GateType.X, (0,)).conditioned_on(c) for c in (b, a, b)]
    circuit = Circuit(1, 6, gates)
    text = to_qasm(circuit)
    assert "creg c0[1];\ncreg c1[2];\ncreg c2[1];\ncreg c3[1];\ncreg c4[1];" in text
    assert "measure q[0] -> c1[1];" in text and "if(c1==2) x q[0];" in text
    assert from_qasm(text) == circuit
    assert "if(c==1) x q[1];" in to_qasm(Circuit(2, 1, [FLIP]))
    overlapping = Gate(GateType.X, (0,)).conditioned_on(Condition(range(2, 4), 1))
    with pytest.raises(QasmError, match="overlapping"):
        to_qasm(circuit.with_gates([*gates, overlapping]))


def test_lowering_keeps_conditions() -> None:
    """All parts of a lowered, named or synthesized gate stay conditional."""
    toffoli = Gate(GateType.CNOT, (2,), (0, 1)).conditioned_on(IF_SET)
    lowered = DecomposePass().optimize(Circuit(3, 1, [toffoli]))
    assert len(lowered) == 15
    assert all(gate.condition == IF_SET for gate in lowered)
    turn = Gate(GateType.RZ, (0,), angle=3 * math.pi / 4).conditioned_on(IF_SET)
    circuit = Circuit(1, 1, [MEASURE, turn])
    names = [g.operation.gate_type for g in optimize(circuit, clifford_t=True)]
    assert names == [GateType.MEASURE, GateType.S, GateType.T]


def test_synthesis_of_conditional_rotations() -> None:
    """Conditional rotations are approximated too, and share the error budget."""
    pytest.importorskip("pygridsynth")
    h = Gate(GateType.H, (0,))
    turn = Gate(GateType.RX, (1,), angle=0.7).conditioned_on(IF_SET)
    read = Gate(GateType.MEASURE, (1,), clbit=1)
    circuit = Circuit(2, 2, [h, MEASURE, turn, read])
    result = RotationSynthesisPass(1e-3).optimize(circuit)
    assert len(result) > 20
    assert all(gate.operation.angle is None for gate in result)
    assert have_equal_results(circuit, result, tolerance=2e-3)
    assert not have_equal_results(circuit, result, tolerance=1e-12)
    # Each of two rotations gets half of the total error.
    twice = RotationSynthesisPass(2e-3).optimize(circuit.with_gates([turn, turn]))
    once = RotationSynthesisPass(1e-3).optimize(circuit.with_gates([turn]))
    assert list(twice) == [*once, *once]


def test_late_cnots_do_not_delay_a_measurement() -> None:
    """A measurement that waits for a later CNOT still comes before its condition."""
    phase = Gate(GateType.CU1, (1,), (0,), angle=0.7)
    measure = Gate(GateType.MEASURE, (1,), clbit=0)
    flip = Gate(GateType.X, (2,)).conditioned_on(IF_SET)
    # This commutes with the phase, so it moves to the section before it.
    late = Gate(GateType.CNOT, (3,), (0,))
    pair = [Gate(GateType.CNOT, (5,), (4,))] * 2
    circuit = Circuit(6, 1, [*pair, phase, measure, flip, late])
    result = list(LinearSectionPass().optimize(circuit))
    assert len(result) == 4
    assert result.index(measure) < result.index(flip)


def test_linear_sections_keep_classical_order() -> None:
    """Rebuilding CNOTs must not move a condition before its measurement."""
    rng = random.Random(0)
    shorter = 0
    for _ in range(600):
        circuit = Circuit(5, 2)
        measured = 0
        for _ in range(22):
            kind, (a, b) = rng.random(), rng.sample(range(5), 2)
            gate = Gate(GateType.CNOT, (a,), (b,))
            if kind < 0.1 and measured < 4:
                gate = Gate(GateType.MEASURE, (a,), clbit=rng.randrange(2))
                measured += 1
            elif kind < 0.25:
                bit = rng.randrange(2)
                condition = Condition(range(bit, bit + 1), 1)
                gate = Gate(GateType.X, (a,)).conditioned_on(condition)
            elif kind < 0.35:
                gate = Gate(GateType.CU1, (a,), (b,), angle=0.7)
            elif kind < 0.45:
                gate = Gate(GateType.H, (a,))
            circuit.add_gate(gate)
        result = LinearSectionPass().optimize(circuit)
        shorter += len(result) < len(circuit)
        order = [
            [gate for gate in c if gate.all_clbits & {bit}]
            for c in (circuit, result)
            for bit in range(2)
        ]
        assert order[:2] == order[2:], circuit
        before, after = (
            with_final_state(c, random.Random(1)) for c in (circuit, result)
        )
        if shorter % 20 == 0:
            assert have_equal_results(before, after), circuit
    assert shorter > 200


@pytest.mark.parametrize("everything", [False, True], ids=["default", "all"])
def test_random_circuits_are_preserved(everything: bool) -> None:
    """Results and the final state do not change, also after an export."""
    rng = random.Random(1)
    for _ in range(250):
        circuit = random_dynamic_circuit(rng)
        result = optimize(
            circuit, merge_rotations=everything, block_size=3 if everything else 1
        )
        seed = rng.random()
        before, after = (
            with_final_state(c, random.Random(seed)) for c in (circuit, result)
        )
        assert have_equal_results(before, after), circuit
        try:
            text = to_qasm(result)
        except QasmError:  # Overlapping conditions or too many controls.
            continue
        assert have_equal_results(result, from_qasm(text))
