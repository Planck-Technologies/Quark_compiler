"""The default optimization pipeline."""

from quark_compiler.circuit import Circuit
from quark_compiler.decompose import DecomposePass
from quark_compiler.optimizer import (
    GateCancellationPass,
    HadamardConjugationPass,
    NamedGatePass,
    PassManager,
)
from quark_compiler.rotations import RotationMergingPass


def optimize(
    circuit: Circuit, *, decompose: bool = False, clifford_t: bool = False
) -> Circuit:
    """Optimizes a circuit with all available passes.

    Args:
        circuit: The circuit to optimize. It is not modified.
        decompose: Lower multi-qubit gates to CNOTs first.
        clifford_t: Write every RZ multiple of pi/4 with named gates, even where
            that takes two gates instead of one rotation.

    Returns:
        A new circuit that is equivalent up to global phase.
    """
    if decompose:
        circuit = DecomposePass().optimize(circuit)
    # Each of these passes only ever removes gates, so repeating them ends.
    reduce = PassManager(
        [GateCancellationPass(), RotationMergingPass(), HadamardConjugationPass()],
        repeat=True,
    )
    return NamedGatePass(split=clifford_t).optimize(reduce.optimize(circuit))
