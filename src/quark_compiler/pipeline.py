"""The default optimization pipeline."""

from quark_compiler.blocks import BlockResynthesisPass
from quark_compiler.circuit import Circuit
from quark_compiler.decompose import DecomposePass
from quark_compiler.optimizer import (
    GateCancellationPass,
    HadamardConjugationPass,
    NamedGatePass,
    Pass,
    PassManager,
)
from quark_compiler.rotations import RotationMergingPass
from quark_compiler.segments import SegmentedPass
from quark_compiler.synthesis import RotationSynthesisPass


def optimize(
    circuit: Circuit,
    *,
    decompose: bool = False,
    clifford_t: bool = False,
    block_size: int = 3,
    precision: float | None = None,
    workers: int = 1,
) -> Circuit:
    """Optimizes a circuit with all available passes.

    The first goal is fewer two-qubit gates and non-Clifford rotations. The total
    number of gates can grow if that saves two-qubit gates.

    Args:
        circuit: The circuit to optimize. It is not modified.
        decompose: Lower multi-qubit gates to CNOTs first.
        clifford_t: Write every rotation by a multiple of pi/4 with named gates,
            even where that takes several gates instead of one rotation.
        block_size: The largest number of qubits in a block that is rewritten to
            save two-qubit gates, up to 4. Larger blocks save more and take
            longer. 1 turns this off. A SWAP counts as three CNOTs, so it can be
            replaced by up to that many.
        precision: Replace all rotations by Clifford+T gates, with at most this
            error for the whole circuit, from 1e-9. This implies `decompose` and
            `clifford_t` and needs the optional `synthesis` dependency.
        workers: The number of processes for rewriting blocks. More than one
            only pays off for circuits with more than about 10,000 gates, and
            needs the usual `if __name__ == "__main__":` guard in scripts.

    Returns:
        A new circuit that is equivalent up to global phase, or approximately
        equivalent if `precision` is given.

    Raises:
        ValueError: If an option is out of range.
        NotImplementedError: If a gate cannot be decomposed.
        ImportError: If `precision` needs a dependency that is not installed.
    """
    if not 1 <= block_size <= 4:
        raise ValueError(f"block_size must be from 1 to 4, got {block_size}")
    synthesis = None if precision is None else RotationSynthesisPass(precision)
    if decompose or synthesis is not None:
        circuit = DecomposePass().optimize(circuit)

    simple: list[Pass] = [
        GateCancellationPass(),
        RotationMergingPass(),
        HadamardConjugationPass(),
    ]
    blocks: list[Pass] = [
        BlockResynthesisPass(max_qubits=size) for size in range(2, block_size + 1)
    ]
    if workers != 1:
        in_segment = PassManager([*blocks, *simple], repeat=True)
        blocks = [SegmentedPass(in_segment, workers=workers)]
    # Every change lowers the number of controlled phase gates, or else the number
    # of CNOTs, or else the number of gates. Repeating therefore ends.
    reduce = PassManager([*simple, *blocks], repeat=True)
    circuit = reduce.optimize(circuit)
    if synthesis is not None:
        circuit = reduce.optimize(synthesis.optimize(circuit))
    if not clifford_t and synthesis is None:
        return NamedGatePass().optimize(circuit)
    # Splitting rotations can put gates next to each other that cancel.
    named = NamedGatePass(split=True)
    return PassManager([named, GateCancellationPass(), named]).optimize(circuit)
