"""A small optimizing compiler for quantum circuits."""

from quark_compiler.blocks import BlockResynthesisPass
from quark_compiler.circuit import Circuit
from quark_compiler.decompose import DecomposePass
from quark_compiler.gate import Gate, GateType
from quark_compiler.linear import LinearSectionPass
from quark_compiler.optimizer import (
    GateCancellationPass,
    HadamardConjugationPass,
    NamedGatePass,
    Pass,
    PassManager,
)
from quark_compiler.pipeline import optimize
from quark_compiler.qasm import QasmError, from_qasm, to_qasm
from quark_compiler.rotations import RotationMergingPass
from quark_compiler.runs import SingleQubitRunPass
from quark_compiler.segments import SegmentedPass
from quark_compiler.simulator import are_equivalent
from quark_compiler.synthesis import RotationSynthesisPass

__all__ = [
    "BlockResynthesisPass",
    "Circuit",
    "DecomposePass",
    "Gate",
    "GateCancellationPass",
    "GateType",
    "HadamardConjugationPass",
    "LinearSectionPass",
    "NamedGatePass",
    "Pass",
    "PassManager",
    "QasmError",
    "RotationMergingPass",
    "RotationSynthesisPass",
    "SegmentedPass",
    "SingleQubitRunPass",
    "are_equivalent",
    "from_qasm",
    "optimize",
    "to_qasm",
]
