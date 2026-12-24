"""Unit tests for OpenQASM import, export and the command line."""

import io
import math
import random

import pytest
from helpers import random_circuit

from quark_compiler import (
    Circuit,
    Gate,
    GateType,
    QasmError,
    are_equivalent,
    from_qasm,
    qasm,
    to_qasm,
)
from quark_compiler.__main__ import main

HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'


def _parse(body: str, qubits: int = 3) -> Circuit:
    return from_qasm(f"{HEADER}qreg q[{qubits}];\ncreg c[{qubits}];\n{body}")


def test_round_trip() -> None:
    rng = random.Random(0)
    exported = 0
    for _ in range(300):
        circuit = random_circuit(rng, controlled=True)
        try:
            text = to_qasm(circuit)
        except QasmError:
            continue
        exported += 1
        assert are_equivalent(circuit, from_qasm(text))
        assert to_qasm(from_qasm(text)) == text
    assert exported > 50


def test_non_unitary_round_trip() -> None:
    gates = [
        Gate(GateType.H, (0,)),
        Gate(GateType.BARRIER, (0, 1)),
        Gate(GateType.MEASURE, (0,), clbit=1),
        Gate(GateType.RESET, (0,)),
    ]
    circuit = Circuit(2, 2, gates)
    assert from_qasm(to_qasm(circuit)) == circuit


def test_registers_and_broadcasting() -> None:
    circuit = from_qasm(
        HEADER + "qreg a[2]; qreg b[2]; creg c[2]; // comment\n"
        "h a; cx a, b; cx a[0], b; measure b -> c; barrier a, b[1];"
    )

    def cnot(control: int, target: int) -> Gate:
        return Gate(GateType.CNOT, (target,), (control,))

    assert circuit.num_qubits == 4
    assert circuit.gates == (
        Gate(GateType.H, (0,)),
        Gate(GateType.H, (1,)),
        cnot(0, 2),
        cnot(1, 3),
        cnot(0, 2),
        cnot(0, 3),
        Gate(GateType.MEASURE, (2,), clbit=0),
        Gate(GateType.MEASURE, (3,), clbit=1),
        Gate(GateType.BARRIER, (0, 1, 3)),
    )


@pytest.mark.parametrize(
    "expression, value",
    [
        ("pi/2", math.pi / 2),
        ("-pi/4", -math.pi / 4),
        ("1 - 2 - 3", -4),
        ("8/2/2", 2),
        ("2^3^2", 512),
        ("-2^2", -4),
        ("2*(1+3e-1)", 2.6),
        ("sin(pi/2) + sqrt(4) + ln(exp(1))", 4),
        (".5", 0.5),
        ("+1", 1),
        ("cos(0) + tan(pi/4)", 2),
    ],
)
def test_expressions(expression: str, value: float) -> None:
    (gate,) = _parse(f"rx({expression}) q[0];")
    assert math.isclose(gate.angle, value)


def test_gate_definitions() -> None:
    circuit = _parse(
        "gate inner(t) a { rz(t/2) a; }\n"
        "gate outer(t) a, b { inner(-t) b; barrier a, b; cx b, a; }\n"
        "gate inner2 a { h a; }\n"
        "outer(pi) q[0], q[2];"
    )
    assert circuit.gates == (
        Gate(GateType.RZ, (2,), angle=-math.pi / 2),
        Gate(GateType.BARRIER, (0, 2)),
        Gate(GateType.CNOT, (0,), (2,)),
    )


def test_definition_uses_gates_known_at_that_point() -> None:
    circuit = _parse("gate g a { h a; } gate h a { x a; h a; } g q[0]; h q[0];")
    h, x = Gate(GateType.H, (0,)), Gate(GateType.X, (0,))
    assert circuit.gates == (h, x, h)


def test_composite_gates() -> None:
    def rotations(theta: float, phi: float, lam: float) -> Circuit:
        gates = [
            Gate(GateType.RZ, (0,), angle=lam),
            Gate(GateType.RY, (0,), angle=theta),
            Gate(GateType.RZ, (0,), angle=phi),
        ]
        return Circuit(1, 1, gates)

    assert are_equivalent(_parse("u3(1,2,3) q[0];", 1), rotations(1, 2, 3))
    assert are_equivalent(_parse("u2(0,pi) q[0];", 1), _parse("h q[0];", 1))
    assert are_equivalent(_parse("sx q[0]; sx q[0];", 1), _parse("x q[0];", 1))
    assert are_equivalent(_parse("sx q[0]; sxdg q[0];", 1), _parse("id q[0];", 1))
    rxx = _parse("rxx(pi) q[0], q[1];", 2)
    assert are_equivalent(rxx, _parse("x q[0]; x q[1];", 2))
    rzz = _parse("rzz(pi) q[0], q[1];", 2)
    assert are_equivalent(rzz, _parse("z q[0]; z q[1];", 2))


@pytest.mark.parametrize(
    "body, message",
    [
        ("nope q[0];", "unknown gate"),
        ("h q[9];", "out of range"),
        ("h r[0];", "unknown register"),
        ("cx q[0], q[0];", "repeated qubit"),
        ("cx q[0];", "wrong arguments"),
        ("rz q[0];", "wrong arguments"),
        ("rz(1/0) q[0];", "cannot evaluate"),
        ("rz((-1)^0.5) q[0];", "real"),
        ("rz(x) q[0];", "unexpected 'x'"),
        ("rz() q[0];", "wrong arguments"),
        ("rz(1,) q[0];", "missing parameter"),
        ("rz(1 q[0];", "unclosed"),
        ("h q[0]", "expected ';'"),
        ("h q[0]; $", "unexpected character"),
        ("if (c==1) x q[0];", "not supported"),
        ("opaque g a;", "not supported"),
        ("qreg q[1];", "already defined"),
        ("measure q -> c[0];", "same size"),
        ("gate g a { g a; }", "unknown gate"),
        ("gate g a { h b; }", "unknown or repeated"),
        ("gate g a { h a;", "expected a name"),
        ('include "other.inc";', "qelib1"),
        ("h q[3];", "out of range"),
        ("creg q[1];", "already defined"),
        ("qreg r[2]; cx q, r;", "same size"),
        ("barrier q[0], q[0];", "repeated qubit"),
        ("gate g a, a { }", "repeated name"),
        ("gate g a { } gate g a { }", "already defined"),
        ("rz(1 2) q[0];", "unexpected '2'"),
        ("rz(1e999) q[0];", "finite"),
        ("rz(sin((-1)^0.5)) q[0];", "cannot evaluate"),
        ("rz(((-1)^0.5)^2) q[0];", "cannot evaluate"),
        ("rz(" + "(" * 5000 + "1" + ")" * 5000 + ") q[0];", "cannot evaluate"),
        ("qreg big[999999999];", "bits"),
        ("h q[" + "9" * 5000 + "];", "too large"),
    ],
)
def test_errors(body: str, message: str) -> None:
    with pytest.raises(QasmError, match=message):
        _parse(body)


def test_expansion_is_limited(monkeypatch) -> None:
    """A few lines can define a gate that expands to billions of operations."""
    monkeypatch.setattr(qasm, "_MAX_OPERATIONS", 1000)
    doubling = "gate g0 a { h a; }" + "".join(
        f"gate g{i} a {{ g{i - 1} a; g{i - 1} a; }}" for i in range(1, 40)
    )
    with pytest.raises(QasmError, match="operations"):
        _parse(doubling + "g39 q[0];")
    nested = "gate g0 a { h a; }" + "".join(
        f"gate g{i} a {{ g{i - 1} a; }}" for i in range(1, 200)
    )
    with pytest.raises(QasmError, match="deeply"):
        _parse(nested + "g199 q[0];")


@pytest.mark.parametrize(
    "call, expected",
    [
        ("cy", Gate(GateType.Y, (1,), (0,))),
        ("ch", Gate(GateType.H, (1,), (0,))),
        ("cry(0.3)", Gate(GateType.RY, (1,), (0,), angle=0.3)),
        ("cp(0.3)", Gate(GateType.CU1, (1,), (0,), angle=0.3)),
        ("CX", Gate(GateType.CNOT, (1,), (0,))),
        ("cswap", Gate(GateType.SWAP, (1, 2), (0,))),
        ("c3x", Gate(GateType.CNOT, (3,), (0, 1, 2))),
        ("p(0.3)", Gate(GateType.RZ, (0,), angle=0.3)),
        ("u1(0.3)", Gate(GateType.RZ, (0,), angle=0.3)),
    ],
)
def test_gate_names(call: str, expected: Gate) -> None:
    arguments = ", ".join(f"q[{q}]" for q in range(len(expected.all_qubits)))
    assert _parse(f"{call} {arguments};", 4).gates == (expected,)


def test_u_aliases_and_empty_registers() -> None:
    assert _parse("U(1,2,3) q[0];") == _parse("u(1,2,3) q[0];")
    assert _parse("u(1,2,3) q[0];") == _parse("u3(1,2,3) q[0];")
    assert _parse("u0(1) q[0]; qreg none[0]; h none; barrier none;").gates == ()


def test_controlled_composites() -> None:
    controlled_x = _parse("cx q[0], q[1];", 2)
    assert are_equivalent(_parse("csx q[0], q[1]; csx q[0], q[1];", 2), controlled_x)
    assert are_equivalent(_parse("cu3(pi,0,pi) q[0], q[1];", 2), controlled_x)
    cry = _parse("cry(0.7) q[0], q[1];", 2)
    assert are_equivalent(_parse("cu3(0.7,0,0) q[0], q[1];", 2), cry)


def test_controlled_x_exports_like_cnot() -> None:
    for controls in range(1, 5):
        qubits = tuple(range(controls))
        x, cnot = (
            Circuit(5, gates=[Gate(t, (4,), qubits)])
            for t in (GateType.X, GateType.CNOT)
        )
        assert to_qasm(x) == to_qasm(cnot)


def test_angles_survive_export_exactly() -> None:
    circuit = Circuit(1, gates=[Gate(GateType.RZ, (0,), angle=1 / 3)])
    assert from_qasm(to_qasm(circuit)) == circuit


def test_errors_name_the_line() -> None:
    with pytest.raises(QasmError, match="line 6"):
        _parse("h q[0];\nbad q[0];")
    for version in ("3.0", "2.1"):
        with pytest.raises(QasmError, match="version"):
            from_qasm(f"OPENQASM {version};")


def test_export_rejects_gates_without_a_name() -> None:
    with pytest.raises(QasmError, match="decompose"):
        to_qasm(Circuit(4, gates=[Gate(GateType.H, (3,), (0, 1, 2))]))


def test_command_line(tmp_path, capsys, monkeypatch) -> None:
    source = HEADER + "qreg q[2];\nh q[0];\nh q[0];\ncu1(pi) q[0], q[1];\n"
    path, output = tmp_path / "in.qasm", tmp_path / "out.qasm"
    path.write_text(source)
    assert main([str(path), "-o", str(output), "--decompose"]) == 0
    assert are_equivalent(from_qasm(source), from_qasm(output.read_text()))
    assert "cu1" not in output.read_text()
    message = capsys.readouterr().err
    assert "before: 3 operations, 1 multi-qubit" in message
    assert "after:  1 operations" not in message

    monkeypatch.setattr("sys.stdin", io.StringIO(source))
    assert main(["-"]) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("OPENQASM 2.0;")
    assert "after:  1 operations, 1 multi-qubit" in captured.err

    path.write_text(HEADER + "qreg q[2]; barrier q;")
    assert main([str(path)]) == 0
    assert "1 operations, 0 multi-qubit" in capsys.readouterr().err

    path.write_text(HEADER + "qreg q[1]; rz(3*pi/4) q[0];")
    assert main([str(path), "--clifford-t"]) == 0
    assert "s q[0];\nt q[0];" in capsys.readouterr().out

    path.write_text(HEADER + "qreg q[4]; c3x q[0], q[1], q[2], q[3];")
    assert main([str(path), "--decompose"]) == 1
    path.write_bytes(b"\xff")
    assert main([str(path)]) == 1
    path.write_text("nonsense")
    assert main([str(path)]) == 1
    assert main([str(tmp_path / "missing.qasm")]) == 1
    assert "error:" in capsys.readouterr().err
