"""Measures the optimizer on standard circuits or on OpenQASM files.

Run with `uv run python benchmarks/run.py`, optionally followed by files or folders.
"""

import argparse
import math
import multiprocessing
import random
import time
from multiprocessing.connection import Connection
from pathlib import Path

from quark_compiler import (
    Circuit,
    DecomposePass,
    Gate,
    GateType,
    are_equivalent,
    from_qasm,
    optimize,
)


def gate(gate_type: GateType, *qubits: int, angle: float | None = None) -> Gate:
    """Builds a gate from its controls followed by its target."""
    return Gate(gate_type, qubits[-1:], qubits[:-1], angle=angle)


def ghz(n: int) -> Circuit:
    """A Hadamard and a chain of CNOTs."""
    cnots = [gate(GateType.CNOT, q, q + 1) for q in range(n - 1)]
    return Circuit(n, gates=[gate(GateType.H, 0), *cnots])


def qft(n: int) -> Circuit:
    """The quantum Fourier transform, without the final swaps."""
    circuit = Circuit(n)
    for i in reversed(range(n)):
        circuit.add_gate(gate(GateType.H, i))
        for j in reversed(range(i)):
            angle = math.pi / 2 ** (i - j)
            circuit.add_gate(gate(GateType.CU1, j, i, angle=angle))
    return circuit


def qft_round_trip(n: int) -> Circuit:
    """The Fourier transform followed by its inverse, which is the identity."""
    forward = qft(n)
    return forward.with_gates([*forward, *forward.inverse()])


def toffoli_chain(n: int) -> Circuit:
    """Toffolis on neighboring qubits, down the chain and back up."""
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
    """Random H, S, T and CNOT gates."""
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


def random_cnots(n: int, size: int) -> Circuit:
    """Random CNOTs only."""
    rng = random.Random(0)
    gates = [gate(GateType.CNOT, *rng.sample(range(n), 2)) for _ in range(size)]
    return Circuit(n, gates=gates)


def built_in_circuits() -> list[tuple[str, Circuit]]:
    """Names and circuits that are measured if no files are given."""
    cases = {
        "ghz 8": ghz(8),
        "qft 8": qft(8),
        "qft 8 and inverse": qft_round_trip(8),
        "toffoli chain 6": toffoli_chain(6),
        "adder 3 bits": ripple_adder(3),
        "adder 8 bits": ripple_adder(8),
        "random clifford+t 6q 300": random_clifford_t(6, 300),
        "random clifford+t 20q 5000": random_clifford_t(20, 5000),
        "shared control 4000": shared_control(4000),
        "random cnots 10q 1000": random_cnots(10, 1000),
    }
    return list(cases.items())


def find_files(paths: list[Path]) -> list[tuple[str, Path]]:
    """Names and paths of all given files and the QASM files in given folders.

    Files with "transpiled" in their name are left out. QASMBench uses it for
    versions of its circuits that were already optimized by another tool.
    """
    files: list[Path] = []
    for path in paths:
        files += sorted(path.rglob("*.qasm")) if path.is_dir() else [path]
    return [(path.stem, path) for path in files if "transpiled" not in path.name]


def statistics(circuit: Circuit) -> tuple[int, int, int, int]:
    """Gates, multi-qubit gates, non-Clifford rotations and depth."""
    gates = [g.operation for g in circuit if g.operation.is_unitary]
    multi = sum(len(g.all_qubits) > 1 for g in gates)
    rotations = [g.rotation[1] for g in gates if g.rotation is not None]
    non_clifford = sum(
        abs(math.remainder(angle, math.pi / 2)) > 1e-9 for angle in rotations
    )
    return len(gates), multi, non_clifford, circuit.depth()


def measure(source: Circuit | Path, results: Connection) -> None:
    """Optimizes a circuit with the default options and then with all methods.

    Args:
        source: The circuit, or the file that contains it.
        results: Receives one text for each column of the table.
    """
    try:
        if isinstance(source, Path):
            source = from_qasm(source.read_text(encoding="utf-8"))
        lowered = DecomposePass().optimize(source)
        results.send("/".join(map(str, statistics(lowered))))
        # Passes do not move gates across measurements, resets and conditional
        # gates, so the circuits have to stay equivalent without them.
        unitary = lowered.with_gates(g for g in lowered if g.is_unitary)
        small = source.num_qubits <= 8 and len(lowered) <= 2000
        for everything in (False, True):
            start = time.perf_counter()
            result = optimize(
                source,
                decompose=True,
                merge_rotations=everything,
                block_size=3 if everything else 1,
            )
            seconds = time.perf_counter() - start
            check = ""
            if small:
                optimized = result.with_gates(g for g in result if g.is_unitary)
                check = " ok" if are_equivalent(unitary, optimized) else " WRONG"
            cell = "/".join(map(str, statistics(result)))
            results.send(f"{cell} {seconds:.2f}s{check}")
    except Exception as error:  # Report it and go on with the next circuit.
        results.send(f"{type(error).__name__}: {error}")
    finally:
        results.close()


def measure_with_limit(source: Circuit | Path, limit: float) -> list[str]:
    """Runs `measure` in a process that is stopped if a step takes too long."""
    receiver, sender = multiprocessing.Pipe(duplex=False)
    process = multiprocessing.Process(target=measure, args=(source, sender))
    process.start()
    sender.close()
    cells: list[str] = []
    try:
        while len(cells) < 3:
            if not receiver.poll(limit):
                cells.append(f"over {limit:g}s")
                break
            cells.append(receiver.recv())
    except EOFError:
        pass  # An error was reported, or the process was killed.
    finally:
        process.kill()
        process.join()
    return cells or ["stopped unexpectedly"]


def main() -> None:
    """Measures all circuits, one at a time, and prints a table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, help="QASM files or folders")
    parser.add_argument(
        "--time-limit",
        type=float,
        default=300,
        metavar="SECONDS",
        help="for each circuit and setting (default: %(default)s)",
    )
    args = parser.parse_args()
    sources = find_files(args.paths) if args.paths else built_in_circuits()
    print(
        "Each cell is gates/multi-qubit/non-Clifford/depth, after decomposition.\n"
        "Results of small circuits are checked with the simulator.\n"
    )
    print(f"{'circuit':<34}{'before':<28}{'default':<36}all methods")
    for name, source in sources:
        before, *after = measure_with_limit(source, args.time_limit)
        cells = "".join(f"{cell:<36}" for cell in after)
        print(f"{name:<34}{before:<28}{cells}".rstrip(), flush=True)


if __name__ == "__main__":
    main()
