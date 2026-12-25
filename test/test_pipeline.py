"""Tests for the options of the default pipeline."""

import random

import pytest
from helpers import random_circuit

from quark_compiler import are_equivalent, optimize


def test_two_methods_are_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rotation merging and block rewriting only run if they are asked for."""

    def fail(*_: object, **__: object) -> None:
        """Stands in for a pass that must not run."""
        raise AssertionError("this pass must not run by default")

    monkeypatch.setattr("quark_compiler.pipeline.RotationMergingPass", fail)
    monkeypatch.setattr("quark_compiler.pipeline.BlockResynthesisPass", fail)
    monkeypatch.setattr("quark_compiler.blocks._Search.run", fail)
    circuit = random_circuit(random.Random(6), num_gates=60)
    for workers in (1, 2):
        result = optimize(circuit, decompose=True, clifford_t=True, workers=workers)
        assert are_equivalent(circuit, result)
    with pytest.raises(AssertionError, match="by default"):
        optimize(circuit, merge_rotations=True)
    with pytest.raises(AssertionError, match="by default"):
        optimize(circuit, block_size=2)
