"""Approximation of arbitrary rotations with Clifford+T gates.

Error-corrected hardware has no direct RZ(0.3), so such rotations are built from
H, S and T gates. The number of T gates grows with about 3 * log2(1 / error).
"""

import math
from functools import lru_cache

from quark_compiler.circuit import Circuit
from quark_compiler.gate import Gate, GateType
from quark_compiler.optimizer import BASIS_CHANGES, exact_rotation

# Smaller errors would get lost in the rounding of angles, see ANGLE_TOLERANCE.
_MIN_PRECISION = 1e-9


@lru_cache(maxsize=4096)
def _approximate_rz(angle: float, error: float) -> tuple[GateType, ...]:
    """Approximates RZ up to global phase.

    Args:
        angle: The rotation angle.
        error: The largest allowed distance in operator norm.

    Returns:
        H, S, T and X gates in the order in which they are applied.

    Raises:
        ImportError: If the optional pygridsynth package is not installed.
    """
    try:
        import mpmath
        from pygridsynth.gridsynth import gridsynth_gates
    except ImportError as missing:
        raise ImportError(
            "Approximating rotations needs the optional dependency: "
            "pip install 'quark-compiler[synthesis]'"
        ) from missing
    # A rotation that is off by an angle of 2x has the distance 2 * sin(x / 2),
    # but gridsynth accepts sin(x) <= epsilon / 2. The last factor is a margin
    # for rounding.
    epsilon = 2 * math.sin(2 * math.asin(error / 2)) * (1 - 1e-9)
    # The explicit precision keeps mpmath's global setting out of the result.
    product = gridsynth_gates(
        mpmath.mpf(angle, prec=53), mpmath.mpf(epsilon, prec=53), up_to_phase=True
    )
    # The result is a matrix product, so its last factor is applied first. W is
    # a global phase.
    return tuple(GateType(name) for name in reversed(product) if name != "W")


class RotationSynthesisPass:
    """Replaces rotations by Clifford+T gates, within a total error.

    Multiples of pi/4 are exact. The error budget is divided evenly between the
    other rotations. Controlled gates are left alone, so run `DecomposePass`
    first to cover them.

    Unlike the other passes, the result is only approximately equivalent: its
    unitary is within `precision` of the original in operator norm, up to global
    phase. The general angle tolerance of 1e-10 comes on top, which can add up to
    5e-11 per rotation.
    """

    def __init__(self, precision: float = 1e-3) -> None:
        """Initializes the pass.

        Args:
            precision: The largest allowed error of the whole circuit.

        Raises:
            ValueError: If the precision is not at least 1e-9 and below 1.
        """
        if not _MIN_PRECISION <= precision < 1:
            raise ValueError(
                f"precision must be from {_MIN_PRECISION} to 1, got {precision}"
            )
        self._precision = precision

    def optimize(self, circuit: Circuit) -> Circuit:
        """Applies the pass and returns a new circuit.

        Raises:
            ImportError: If a rotation has to be approximated and the optional
                pygridsynth package is not installed.
        """
        rotations = [gate.operation.rotation for gate in circuit]
        inexact = sum(r is not None and exact_rotation(*r) is None for r in rotations)
        error = self._precision / max(inexact, 1)

        def synthesize(gate: Gate) -> list[Gate]:
            """Replaces one gate if it is a rotation."""
            if gate.angle is None or gate.rotation is None:
                return [gate]
            axis, angle = gate.rotation
            names = exact_rotation(axis, angle)
            if names is None:
                before, after = BASIS_CHANGES[axis]
                names = (*before, *_approximate_rz(angle, error), *after)
            return [Gate(name, gate.target_qubits) for name in names]

        return circuit.with_gates(
            new for gate in circuit for new in gate.rewrite(synthesize)
        )
