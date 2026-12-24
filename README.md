# Quark compiler

A small optimizing compiler for quantum circuits. It reads and writes OpenQASM
2.0, cancels and merges gates, and checks its own work with an exact simulator.

## Quick start

Requires Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```console
uv sync
uv run quark-compiler circuit.qasm -o optimized.qasm
```

`--decompose` first lowers multi-qubit gates to CNOTs, which often exposes more
rotations to merge. `--clifford-t` writes multiples of π/4 as named gates.

```python
from quark_compiler import Circuit, Gate, GateType, are_equivalent, optimize

circuit = Circuit(2)
circuit.add_gate(Gate(GateType.T, (0,)))
circuit.add_gate(Gate(GateType.CNOT, target_qubits=(1,), control_qubits=(0,)))
circuit.add_gate(Gate(GateType.T, (0,)))

result = optimize(circuit)
print(result)  # one S gate and the CNOT
assert are_equivalent(circuit, result)
```

Targets come before controls in `Gate(...)`.

## How it works

`optimize()` repeats these passes until nothing changes, then restores named
gates such as S and T:

| Pass | What it does |
|---|---|
| `GateCancellationPass` | Looks back past commuting gates for one to cancel or merge with |
| `RotationMergingPass` | Merges rotations that are equal once Clifford gates are undone, even on different qubits |
| `HadamardConjugationPass` | Turns H X H into Z and similar |
| `NamedGatePass` | Turns RZ(π/2) into S and similar |

`DecomposePass` is separate because it usually adds gates. A pass is any object
with an `optimize(circuit)` method that returns a new circuit, and `PassManager`
chains them.

| Module | Contents |
|---|---|
| `gate.py` | Gate types, and which gates commute and combine |
| `circuit.py` | The circuit container, depth and dependency graph |
| `optimizer.py`, `rotations.py`, `decompose.py` | Passes |
| `pipeline.py` | The default pipeline |
| `qasm.py`, `__main__.py` | OpenQASM and the command line |
| `simulator.py` | Exact equivalence check for up to 10 qubits |

To add a gate, add it to `GateType` and `SPECS` in `gate.py`. The tests then
check its commutation and merging rules against exact matrices. Gates that are
neither self-inverse nor described by an angle also need an `inverse` entry.

## Good to know

- **Global phase is not preserved.** RZ(π) and Z count as equal. This cannot be
  measured, but matters if you later use a whole optimized circuit as a
  controlled block.
- **Controlled Z, S and T are phases, not controlled RZ.** Controlled RX, RY and
  RZ repeat every 4π instead of 2π.
- **Measurements, resets and barriers** are never moved or optimized across.
- **Angles are compared with a tolerance of 1e-10.** Rotations that small are
  removed, so removing very many of them can add up.
- **OpenQASM files** are limited to 1,000,000 bits and 5,000,000 operations.
- **Not supported:** classical conditions, symbolic angles, qubit routing and
  decomposition of most gates with two or more controls.

## Development

```console
uv run pytest
uv run ruff check && uv run ruff format --check && uv run ty check
uv run python benchmarks/run.py
uvx pre-commit install
```
