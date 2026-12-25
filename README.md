# Quark compiler

A small optimizing compiler for quantum circuits. It reads and writes OpenQASM
2.0, saves two-qubit and T gates, and checks its own work with an exact simulator.

## Quick start

Requires Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```console
uv sync
uv run quark-compiler circuit.qasm -o optimized.qasm
```

| Option | Effect |
|---|---|
| `--decompose` | Lowers multi-qubit gates to CNOTs first, which often exposes more savings |
| `--block-size 4` | Rewrites larger blocks: fewer two-qubit gates, but several times slower. The default is 3, and 1 turns this off |
| `--clifford-t` | Writes rotations by multiples of π/4 as named Clifford+T gates |
| `--precision 1e-3` | Replaces all rotations by Clifford+T gates, within this total error |
| `--workers 4` | Uses several processes. This helps from about 10,000 gates |

`--precision` needs an optional dependency: `uv sync --extra synthesis`, or
`pip install 'quark-compiler[synthesis]'`.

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
gates such as S and T. Two-qubit gates and non-Clifford rotations come first, so
the total number of gates can grow if that saves two-qubit gates.

| Pass | What it does |
|---|---|
| `GateCancellationPass` | Looks back past commuting gates for one to cancel or merge with |
| `RotationMergingPass` | Merges rotations that are equal once Clifford gates are undone, even on different qubits |
| `HadamardConjugationPass` | Turns H X H into Z and similar |
| `BlockResynthesisPass` | Rewrites blocks of 2 to 4 qubits with fewer CNOTs |
| `NamedGatePass` | Turns RZ(π/2) into S and similar |

Three more passes are optional: `DecomposePass` lowers multi-qubit gates,
`RotationSynthesisPass` approximates rotations with Clifford+T gates, and
`SegmentedPass` runs another pass on parts of a circuit in parallel.

`BlockResynthesisPass` writes a block as Pauli rotations followed by a Clifford
circuit, and searches for a short sequence of CNOTs that makes every rotation act
on a single qubit. It uses exact arithmetic and never adds rotations.

A pass is any object with an `optimize(circuit)` method that returns a new circuit,
and `PassManager` chains them.

| Module | Contents |
|---|---|
| `gate.py` | Gate types, and which gates commute and combine |
| `circuit.py` | The circuit container, depth and dependency graph |
| `optimizer.py`, `rotations.py`, `blocks.py` | Default passes |
| `decompose.py`, `synthesis.py`, `segments.py` | Optional passes |
| `pipeline.py` | The default pipeline |
| `qasm.py`, `__main__.py` | OpenQASM and the command line |
| `simulator.py` | Exact equivalence check for up to 10 qubits |

To add a gate, add it to `GateType` and `SPECS` in `gate.py`. Gates without an
angle argument that are not self-inverse also need an entry in `_INVERSE_TYPES`, and
gates that are not a pure phase need a matrix in `simulator.gate_matrix`. The tests
then check the commutation and merging rules against these matrices.

## Good to know

- **Global phase is not preserved.** RZ(π) and Z count as equal. This cannot be
  measured, but matters if you later use a whole optimized circuit as a
  controlled block.
- **SWAP and CZ can become CNOTs** if a rewritten block contains them. A SWAP
  counts as three CNOTs, so the number of two-qubit gates can rise where your
  hardware has a native SWAP. `--block-size 1` prevents this.
- **`--precision` is an approximation.** The error is measured in operator norm and
  shared evenly between the rotations. The smallest value is 1e-9.
- **Controlled Z, S and T are phases, not controlled RZ.** Controlled RX, RY and
  RZ repeat every 4π instead of 2π.
- **Measurements, resets and barriers** are never moved or optimized across.
- **Angles are compared with a tolerance of 1e-10.** Rotations that small are
  removed, so removing very many of them can add up.
- **OpenQASM files** are limited to 1,000,000 bits and 5,000,000 operations.
- **Not supported:** classical conditions, symbolic angles, qubit routing and
  decomposition of most gates with two or more controls.

## Results

`uv run python benchmarks/run.py` prints two-qubit gates, T-like gates and more.
A selection, after lowering to CNOTs:

| Circuit | Two-qubit gates | T-like gates |
|---|---|---|
| Quantum Fourier transform, 8 qubits | 56 → 53 | 84 → 42 |
| Chain of Toffolis, 6 qubits | 42 → 26 | 49 → 31 |
| Adder, 8 bits | 129 → 81 | 112 → 64 |
| Random Clifford+T, 20 qubits, 5,000 gates | 1967 → 1833 | 989 → 569 |

## Development

```console
uv run pytest
uv run ruff check && uv run ruff format --check && uv run ty check
uv run python benchmarks/run.py
uvx pre-commit install
```
