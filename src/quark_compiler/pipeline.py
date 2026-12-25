"""The default optimization pipeline."""

from quark_compiler.blocks import BlockResynthesisPass
from quark_compiler.circuit import Circuit
from quark_compiler.decompose import DecomposePass
from quark_compiler.linear import LinearSectionPass
from quark_compiler.measurement import UnusedGatePass
from quark_compiler.optimizer import (
    GateCancellationPass,
    HadamardConjugationPass,
    NamedGatePass,
    Pass,
    PassManager,
)
from quark_compiler.rotations import RotationMergingPass
from quark_compiler.runs import SingleQubitRunPass
from quark_compiler.segments import SegmentedPass
from quark_compiler.synthesis import RotationSynthesisPass
from quark_compiler.toffoli import ToffoliPairPass


def optimize(
    circuit: Circuit,
    *,
    decompose: bool = False,
    clifford_t: bool = False,
    merge_rotations: bool = False,
    block_size: int = 1,
    precision: float | None = None,
    results_only: bool = False,
    workers: int = 1,
) -> Circuit:
    """Optimizes a circuit.

    The first goal is fewer two-qubit gates and non-Clifford rotations. The total
    number of gates can grow if that saves two-qubit gates.

    `merge_rotations` and `block_size` are off by default for now. Turning both on
    gives the best results.

    Args:
        circuit: The circuit to optimize. It is not modified.
        decompose: Lower multi-qubit gates to CNOTs first. Pairs of Toffoli gates
            that compute and remove a value need fewer gates than others.
        clifford_t: Write every rotation by a multiple of pi/4 with named gates,
            even where that takes several gates instead of one rotation.
        merge_rotations: Also merge rotations across Clifford gates and qubits.
            This is the main way to save T gates.
        block_size: The largest number of qubits in a block that is rewritten to
            save two-qubit gates, up to 4. Larger blocks save more and take
            longer. 1 turns this off.
        precision: Replace all rotations by Clifford+T gates, with at most this
            error for the whole circuit, from 1e-9. This implies `decompose` and
            `clifford_t` and needs the optional `synthesis` dependency.
        results_only: Also remove gates that cannot change any measurement result,
            such as phases right before a measurement, even across barriers. The
            state of the qubits after the circuit can then be different. This has
            no effect on circuits without measurements.
        workers: The number of processes for rewriting blocks. More than one
            only pays off for circuits with more than about 10,000 gates, and
            needs the usual `if __name__ == "__main__":` guard in scripts.

    Returns:
        A new circuit that is equivalent up to global phase, approximately
        equivalent if `precision` is given, or has the same measurement results if
        `results_only` is set. A SWAP counts as three CNOTs, so it
        can be replaced by up to that many.

    Raises:
        ValueError: If an option is out of range.
        NotImplementedError: If a gate cannot be decomposed.
        ImportError: If `precision` needs a dependency that is not installed.
    """
    if not 1 <= block_size <= 4:
        raise ValueError(f"block_size must be from 1 to 4, got {block_size}")
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    synthesis = None if precision is None else RotationSynthesisPass(precision)
    # This only sees the whole circuit, never a segment without its measurements.
    unused: list[Pass] = [UnusedGatePass()] if results_only else []
    if decompose or synthesis is not None:
        # Unused gates go first, because some of them cannot be decomposed. Toffoli
        # pairs can only be found while they are still single gates.
        lower = PassManager([*unused, ToffoliPairPass(), DecomposePass()])
        circuit = lower.optimize(circuit)

    simple: list[Pass] = [GateCancellationPass(), HadamardConjugationPass()]
    if merge_rotations:
        simple.insert(1, RotationMergingPass())
    blocks: list[Pass] = [
        BlockResynthesisPass(max_qubits=size) for size in range(2, block_size + 1)
    ]
    if blocks and workers > 1:
        in_segment = PassManager([*blocks, *simple], repeat=True)
        blocks = [SegmentedPass(in_segment, workers=workers)]
    # Every change lowers the number of controlled phase gates, or else the number
    # of CNOTs, or else the number of gates. Repeating therefore ends.
    linear = LinearSectionPass()
    reduce = PassManager(
        [*unused, *simple, SingleQubitRunPass(), linear, *blocks], repeat=True
    )
    circuit = reduce.optimize(circuit)
    if synthesis is not None:
        # Synthesized runs are already short, and X or Y rotations take more gates.
        reduce = PassManager([*unused, *simple, linear, *blocks], repeat=True)
        circuit = reduce.optimize(synthesis.optimize(circuit))
    if not clifford_t and synthesis is None:
        return NamedGatePass().optimize(circuit)
    # Splitting rotations can put gates next to each other that cancel.
    named = NamedGatePass(split=True)
    return PassManager([named, GateCancellationPass(), named]).optimize(circuit)
