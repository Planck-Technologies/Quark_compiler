"""Command line interface: optimize an OpenQASM 2.0 file."""

import argparse
import sys
from pathlib import Path

from quark_compiler.circuit import Circuit
from quark_compiler.pipeline import optimize
from quark_compiler.qasm import QasmError, from_qasm, to_qasm


def _summary(circuit: Circuit) -> str:
    two_qubit = sum(len(g.all_qubits) > 1 and g.is_unitary for g in circuit)
    return (
        f"{len(circuit)} operations, {two_qubit} multi-qubit, depth {circuit.depth()}"
    )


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
        "--clifford-t", action="store_true", help="prefer named Clifford+T gates"
    )
    args = parser.parse_args(argv)
    try:
        if args.input == "-":
            source = sys.stdin.read()
        else:
            source = Path(args.input).read_text(encoding="utf-8")
        circuit = from_qasm(source)
        result = optimize(circuit, decompose=args.decompose, clifford_t=args.clifford_t)
        text = to_qasm(result)
        if args.output:
            Path(args.output).write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
            sys.stdout.flush()  # Report a full disk or closed pipe as an error.
    except (OSError, UnicodeDecodeError, QasmError, NotImplementedError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"before: {_summary(circuit)}", file=sys.stderr)
    print(f"after:  {_summary(result)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
