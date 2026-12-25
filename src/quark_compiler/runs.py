"""Shortening of runs of single-qubit gates.

However long such a run is, it equals three rotations. The formulas are the usual
Euler angles of a rotation in space. The angles are computed from the matrix of the
run, so they are rounded to floating point precision.
"""

import cmath
import math
from collections.abc import Iterable, Sequence

from quark_compiler.blocks import move_cliffords_last
from quark_compiler.circuit import Circuit
from quark_compiler.gate import ANGLE_TOLERANCE, Gate, GateType
from quark_compiler.simulator import gate_matrix

# A 2x2 matrix as a sequence of rows.
_Matrix = Sequence[Sequence[complex]]


def _multiply(a: _Matrix, b: _Matrix) -> _Matrix:
    """The matrix product a * b."""
    return [
        [row[0] * b[0][column] + row[1] * b[1][column] for column in (0, 1)]
        for row in a
    ]


def _count_rotations(gates: Iterable[Gate]) -> tuple[int, int]:
    """Rotations that are no multiples of pi/4, and of pi/2.

    The first kind has to be approximated on error-corrected hardware, so a run of
    T gates must not turn into them.
    """
    angles = [gate.rotation[1] for gate in gates if gate.rotation is not None]
    arbitrary, non_clifford = (
        sum(abs(math.remainder(angle, unit)) >= ANGLE_TOLERANCE for angle in angles)
        for unit in (math.pi / 4, math.pi / 2)
    )
    return arbitrary, non_clifford


def _euler_rotations(matrix: _Matrix, qubit: int) -> list[Gate]:
    """Writes a 2x2 unitary matrix as RZ, RY and RZ, up to global phase."""
    (a, b), (c, d) = matrix
    middle = 2 * math.atan2(abs(c), abs(a))
    # A zero entry has no phase, and then a single RZ is enough.
    if abs(c) < 1e-12:
        first, last = 0.0, cmath.phase(d * a.conjugate())
    elif abs(a) < 1e-12:
        first, last = 0.0, cmath.phase(-c * b.conjugate())
    else:
        last = cmath.phase(c * a.conjugate())
        # If an entry is small, so is the precision of its phase. The two larger
        # entries give the sum or the difference of the angles precisely.
        if abs(a) > abs(c):
            first = cmath.phase(d * a.conjugate()) - last
        else:
            first = last - cmath.phase(-c * b.conjugate())
    turns = (GateType.RZ, first), (GateType.RY, middle), (GateType.RZ, last)
    gates = [Gate(gate_type, (qubit,), angle=angle) for gate_type, angle in turns]
    return [gate for gate in gates if not gate.is_identity]


class SingleQubitRunPass:
    """Shortens runs of adjacent single-qubit gates.

    Clifford gates are moved to the end of a run and written with as few gates as
    possible. If that leaves more than three rotations, they are replaced by three,
    unless this would turn T gates into rotations by other angles.
    """

    def optimize(self, circuit: Circuit) -> Circuit:
        """Applies the pass and returns a new, equivalent circuit."""
        # Each run is a list in the output that starts out at its first gate.
        output: list[list[Gate]] = []
        open_runs: dict[int, list[Gate]] = {}
        for gate in circuit:
            if gate.is_unitary and len(gate.all_qubits) == 1:
                (qubit,) = gate.all_qubits
                if qubit not in open_runs:
                    open_runs[qubit] = []
                    output.append(open_runs[qubit])
                open_runs[qubit].append(gate)
                continue
            for qubit in gate.all_qubits:
                open_runs.pop(qubit, None)
            output.append([gate])
        return circuit.with_gates(gate for run in output for gate in self.shorten(run))

    def shorten(self, run: list[Gate]) -> list[Gate]:
        """Returns an equivalent run that is shorter, or the same one.

        Args:
            run: Gates that all act on one qubit, or a single gate.
        """
        if len(run) < 2:
            return run
        qubit = run[0].target_qubits[0]
        best = self._move_cliffords(run, qubit)
        arbitrary, non_clifford = _count_rotations(best)
        if arbitrary and non_clifford > 1:
            product: _Matrix = ((1, 0), (0, 1))
            for gate in best:
                product = _multiply(gate_matrix(gate), product)
            rotations = _euler_rotations(product, qubit)
            candidate = self._move_cliffords(rotations, qubit)
            if len(candidate) < len(best) and all(
                new <= old
                for new, old in zip(
                    _count_rotations(candidate), (arbitrary, non_clifford), strict=True
                )
            ):
                return candidate
        return best

    @staticmethod
    def _move_cliffords(run: list[Gate], qubit: int) -> list[Gate]:
        """Moves Clifford gates behind the rotations if that saves gates."""
        return min(run, move_cliffords_last(run, qubit), key=len)
