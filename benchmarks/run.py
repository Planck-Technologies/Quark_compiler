"""Measures the optimizer on standard circuits.

Run with `uv run python benchmarks/run.py`.
"""

import math
import random
import time

from quark_compiler import (
    Circuit,
    DecomposePass,
    Gate,
    GateType,
    are_equivalent,
    optimize,
)


def gate(gate_type: GateType, *qubits: int, angle: float | None = None) -> Gate:
    """Builds a gate from its controls followed by its target."""
    return Gate(gate_type, qubits[-1:], qubits[:-1], angle=angle)


def ghz(n: int) -> Circuit:
    cnots = [gate(GateType.CNOT, q, q + 1) for q in range(n - 1)]
    return Circuit(n, gates=[gate(GateType.H, 0), *cnots])


def qft(n: int) -> Circuit:
    circuit = Circuit(n)
    for i in reversed(range(n)):
        circuit.add_gate(gate(GateType.H, i))
        for j in reversed(range(i)):
            angle = math.pi / 2 ** (i - j)
            circuit.add_gate(gate(GateType.CU1, j, i, angle=angle))
    return circuit


def qft_round_trip(n: int) -> Circuit:
    forward = qft(n)
    return forward.with_gates([*forward, *forward.inverse()])


def toffoli_chain(n: int) -> Circuit:
    down = [gate(GateType.CNOT, q, q + 1, q + 2) for q in range(n - 2)]
    return Circuit(n, gates=[*down, *reversed(down[:-1])])


def ripple_adder(bits: int) -> Circuit:
    """The Cuccaro adder: carry, then interleaved b and a."""
    circuit = Circuit(2 * bits + 2)
    triples = [(2 * i, 2 * i + 1, 2 * i + 2) for i in range(bits)]
    for c, b, a in triples:
        circuit.add_gate(gate(GateType.CNOT, a, b))
        circuit.add_gate(gate(GateType.CNOT, a, c))
        circuit.add_gate(gate(GateType.CNOT, c, b, a))
    circuit.add_gate(gate(GateType.CNOT, 2 * bits, 2 * bits + 1))
    for c, b, a in reversed(triples):
        circuit.add_gate(gate(GateType.CNOT, c, b, a))
        circuit.add_gate(gate(GateType.CNOT, a, c))
        circuit.add_gate(gate(GateType.CNOT, c, b))
    return circuit


def random_clifford_t(n: int, size: int, seed: int = 0) -> Circuit:
    rng = random.Random(seed)
    circuit = Circuit(n)
    for _ in range(size):
        gate_type = rng.choice(
            [GateType.H, GateType.S, GateType.T, GateType.CNOT, GateType.CNOT]
        )
        size_ = 2 if gate_type is GateType.CNOT else 1
        circuit.add_gate(gate(gate_type, *rng.sample(range(n), size_)))
    return circuit


def shared_control(size: int) -> Circuit:
    """CNOTs from one control, after a Hadamard on every target."""
    targets = range(1, size + 1)
    hadamards = [gate(GateType.H, t) for t in targets]
    cnots = [gate(GateType.CNOT, 0, t) for t in targets]
    return Circuit(size + 1, gates=[*hadamards, *cnots])


def statistics(circuit: Circuit) -> tuple[int, int, int, int]:
    """Gates, multi-qubit gates, non-Clifford rotations and depth."""
    multi = sum(len(g.all_qubits) > 1 for g in circuit)
    rotations = [g.rotation[1] for g in circuit if g.rotation is not None]
    non_clifford = sum(
        abs(math.remainder(angle, math.pi / 2)) > 1e-9 for angle in rotations
    )
    return len(circuit), multi, non_clifford, circuit.depth()


def main() -> None:
    cases = {
        "ghz 8": ghz(8),
        "qft 8": qft(8),
        "qft 8 and inverse": qft_round_trip(8),
        "toffoli chain 6": toffoli_chain(6),
        "adder 3 bits": ripple_adder(3),
        "random clifford+t 6q 300": random_clifford_t(6, 300),
        "random clifford+t 20q 5000": random_clifford_t(20, 5000),
        "shared control 4000": shared_control(4000),
    }
    print("Each cell is gates/multi-qubit/non-Clifford/depth, after decomposition.\n")
    print(f"{'circuit':<28}{'before':>22}{'after':>22}{'seconds':>10}  check")
    for name, circuit in cases.items():
        lowered = DecomposePass().optimize(circuit)
        start = time.perf_counter()
        result = optimize(lowered)
        elapsed = time.perf_counter() - start
        small = circuit.num_qubits <= 8
        check = "-" if not small else str(are_equivalent(circuit, result))
        before, after = ("/".join(map(str, statistics(c))) for c in (lowered, result))
        print(f"{name:<28}{before:>22}{after:>22}{elapsed:>10.3f}  {check}")


if __name__ == "__main__":
    main()
