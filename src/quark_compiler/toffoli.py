"""Cheaper Toffoli gates for pairs that undo each other's phase error.

A Toffoli gate needs six CNOTs and seven T gates. Three CNOTs and four T gates are
enough if the result may have wrong phases. This is known as the Margolus gate, see
Barenco et al., "Elementary gates for quantum computation" (1995), section VI.B, and
Maslov, "Advantages of using relative-phase Toffoli gates" (2016).

Many circuits compute a value with a Toffoli gate and later remove it with a second
one. If both have the same phase error, the errors cancel.
"""

import secrets

from quark_compiler.circuit import Circuit
from quark_compiler.gate import Gate, GateType, shared_gate

_FLIPS = {GateType.X, GateType.CNOT}


def _toffoli_up_to_phase(a: int, b: int, target: int) -> list[Gate]:
    """A Toffoli gate with phase errors on some basis states. It is self-inverse.

    It multiplies |a, b, target> by -1 for |1, 0, 1>, by i for |1, 1, 0> and by -i
    for |1, 1, 1>, and then acts like a Toffoli gate.
    """
    steps = (
        (GateType.H, ()),
        (GateType.T, ()),
        (GateType.CNOT, (b,)),
        (GateType.TDG, ()),
        (GateType.CNOT, (a,)),
        (GateType.T, ()),
        (GateType.CNOT, (b,)),
        (GateType.TDG, ()),
        (GateType.H, ()),
    )
    return [
        shared_gate(gate_type, (target,), controls) for gate_type, controls in steps
    ]


class _Values:
    """Tells which qubits hold the same classical value at different times.

    A circuit acts on a sum of basis states. Each qubit has a value in each of them,
    which NOT, CNOT, SWAP and Toffoli gates compute like classical logic. A label
    stands for such a value as a function of everything that is unknown, for example
    of the input. Equal labels mean equal values.

    Unknown values and products get random 128-bit labels, and a sum modulo 2 is the
    exclusive or of labels. Different values therefore get the same label with a
    probability of about 2^-128. The labels differ between runs, so a circuit cannot
    be made to cause that.
    """

    def __init__(self, num_qubits: int) -> None:
        """Starts with an unknown input."""
        self._labels = [self._unknown() for _ in range(num_qubits)]
        self._products: dict[frozenset[int], int] = {frozenset(): self._unknown()}

    @staticmethod
    def _unknown() -> int:
        """A label for a new value."""
        return secrets.randbits(128)

    def of(self, *qubits: int) -> tuple[int, ...]:
        """The labels of some qubits."""
        return tuple(self._labels[qubit] for qubit in qubits)

    def apply(self, gate: Gate) -> None:
        """Updates the labels for the next gate in the circuit."""
        labels = self._labels
        if not gate.is_unitary:
            # This includes barriers, which gates must not be paired across.
            changed = gate.all_qubits
        elif gate.gate_type in _FLIPS:
            labels[gate.target_qubits[0]] ^= self._product(self.of(*gate.controls))
            return
        elif gate.spec.axis == "Z":
            return  # The gate is diagonal.
        elif gate.gate_type is GateType.SWAP and not gate.controls:
            a, b = gate.target_qubits
            labels[a], labels[b] = labels[b], labels[a]
            return
        else:
            changed = gate.target_qubits
        for qubit in changed:
            labels[qubit] = self._unknown()

    def _product(self, factors: tuple[int, ...]) -> int:
        """The label of a logical AND. Without factors, this is the constant 1."""
        key = frozenset(factors)
        if len(key) == 1:
            return factors[0]
        if key not in self._products:
            self._products[key] = self._unknown()
        return self._products[key]


class ToffoliPairPass:
    """Lowers pairs of Toffoli gates to six CNOTs and eight T gates in total.

    Two Toffoli gates on the same qubits form a pair if each of these qubits has the
    same value after the first gate and before the second one. The gates in between
    can use and change the qubits, as long as they restore them.

    Other gates are not changed, so run `DecomposePass` afterwards.
    """

    def optimize(self, circuit: Circuit) -> Circuit:
        """Applies the pass and returns a new, equivalent circuit."""
        paired = self._find_pairs(circuit)
        if not paired:
            return circuit._with_valid_gates(list(circuit))
        gates: list[Gate] = []
        for position, gate in enumerate(circuit):
            if position in paired:
                a, b = sorted(gate.controls)
                gates.extend(_toffoli_up_to_phase(a, b, gate.target_qubits[0]))
            else:
                gates.append(gate)
        return circuit._with_valid_gates(gates)

    @staticmethod
    def _find_pairs(circuit: Circuit) -> set[int]:
        """The positions of all Toffoli gates that belong to a pair."""
        paired: set[int] = set()
        if sum(_is_toffoli(gate) for gate in circuit) < 2:
            return paired
        values = _Values(circuit.num_qubits)
        # Toffolis without a partner, by their qubits and the values after them.
        waiting: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
        for position, gate in enumerate(circuit):
            if not _is_toffoli(gate):
                values.apply(gate)
                continue
            qubits = (*sorted(gate.controls), *gate.target_qubits)
            partner = waiting.pop((qubits, values.of(*qubits)), None)
            values.apply(gate)
            if partner is None:
                waiting[qubits, values.of(*qubits)] = position
            else:
                paired |= {partner, position}
        return paired


def _is_toffoli(gate: Gate) -> bool:
    """Whether a gate is a NOT with two controls."""
    return gate.gate_type in _FLIPS and len(gate.controls) == 2
