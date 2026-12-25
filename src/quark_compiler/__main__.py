"""Command line interface: optimize an OpenQASM 2.0 file."""

import argparse
import os
import sys
from concurrent.futures import BrokenExecutor
from pathlib import Path

from quark_compiler.circuit import Circuit
from quark_compiler.pipeline import optimize
from quark_compiler.qasm import from_qasm, to_qasm


def _summary(circuit: Circuit) -> str:
    """One line with the size of a circuit."""
    two_qubit = sum(len(g.all_qubits) > 1 and g.operation.is_unitary for g in circuit)
    return (
        f"{len(circuit)} operations, {two_qubit} multi-qubit, depth {circuit.depth()}"
    )


def _print_result(text: str) -> None:
    """Writes to standard output, and fails if the disk is full or a pipe closed."""
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
    except OSError:
        # Python flushes again at exit, which must not fail as well.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        raise


def main(argv: list[str] | None = None) -> int:
    """Runs the command line interface and returns the exit code."""
    parser = argparse.ArgumentParser(
        prog="quark-compiler", description="Optimize an OpenQASM 2.0 circuit."
    )
    parser.add_argument("input", help="QASM file, or - for standard input")
    parser.add_argument("-o", "--output", help="output file (default: standard output)")
    parser.add_argument(
        "--decompose", action="store_true", help="lower multi-qubit gates to CNOTs"
    )
    parser.add_argument(
        "--clifford-t",
        action="store_true",
        help="write rotations by multiples of pi/4 with named gates",
    )
    parser.add_argument(
        "--merge-rotations",
        action="store_true",
        help="merge rotations across Clifford gates, which saves T gates",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        choices=range(1, 5),
        default=1,
        help="largest block to rewrite with fewer two-qubit gates; 1 is off "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--precision",
        type=float,
        metavar="ERROR",
        help="replace all rotations by Clifford+T gates within this total error",
    )
    parser.add_argument(
        "--results-only",
        action="store_true",
        help="also remove gates that cannot change any measurement result",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="processes to use for large circuits (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    try:
        if args.input == "-":
            source = sys.stdin.read()
        else:
            source = Path(args.input).read_text(encoding="utf-8")
        circuit = from_qasm(source)
        result = optimize(
            circuit,
            decompose=args.decompose,
            clifford_t=args.clifford_t,
            merge_rotations=args.merge_rotations,
            block_size=args.block_size,
            precision=args.precision,
            results_only=args.results_only,
            workers=args.workers,
        )
        text = to_qasm(result)
        if args.output:
            Path(args.output).write_text(text, encoding="utf-8")
        else:
            _print_result(text)
    except (
        OSError,
        ValueError,
        ImportError,
        NotImplementedError,
        BrokenExecutor,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"before: {_summary(circuit)}", file=sys.stderr)
    print(f"after:  {_summary(result)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
