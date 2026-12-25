"""Resynthesis of sections that consist of CNOT and SWAP gates.

Such a section replaces the value of every qubit by the parity of some qubits, so
it is described by a matrix of bits with one row per qubit. A CNOT adds one row to
another. Reducing the matrix to the identity by row additions therefore gives an
equivalent circuit, whose size only depends on the number of qubits. See Patel,
Markov and Hayes, "Efficient synthesis of linear reversible circuits",
arXiv:quant-ph/0302002 (2003).
"""

import heapq
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from quark_compiler.blocks import cnot_cost
from quark_compiler.circuit import Circuit
from quark_compiler.gate import Gate, GateType

# A row addition: the control and the target of a CNOT.
_Addition = tuple[int, int]


def _is_linear(gate: Gate) -> bool:
    """Whether a gate is a CNOT or a SWAP without further controls."""
    if gate.gate_type is GateType.SWAP:
        return not gate.controls
    return gate.gate_type in {GateType.CNOT, GateType.X} and len(gate.controls) == 1


def _cost(gates: Iterable[Gate]) -> int:
    """The number of CNOTs that CNOT and SWAP gates need."""
    return sum(cnot_cost(gate) or 0 for gate in gates)


def _remove_ones(rows: list[int]) -> list[_Addition]:
    """Applies the addition that removes the most ones until none removes any.

    Args:
        rows: The matrix. Bit j of row i is the entry (i, j). It is modified.
    """
    size = len(rows)
    additions: list[_Addition] = []

    def gain(control: int, target: int) -> int:
        """The number of ones that an addition removes."""
        return rows[target].bit_count() - (rows[target] ^ rows[control]).bit_count()

    def best_for(target: int) -> tuple[int, int]:
        """The largest gain for a target, and its control."""
        return max((gain(c, target), c) for c in range(size) if c != target)

    best = [best_for(target) for target in range(size)]
    while True:
        largest, changed = max((entry[0], t) for t, entry in enumerate(best))
        if largest <= 0:
            return additions
        control = best[changed][1]
        rows[changed] ^= rows[control]
        additions.append((control, changed))
        # Only gains that involve the changed row are different now.
        for target in range(size):
            if target == changed or best[target][1] == changed:
                best[target] = best_for(target)
            else:
                best[target] = max(best[target], (gain(changed, target), changed))


def _clear_below_diagonal(rows: list[int], width: int) -> list[_Addition]:
    """Makes an invertible matrix upper triangular, some columns at a time.

    Rows that agree on all of these columns are cleared with a single addition
    before the usual elimination. This is the algorithm of Patel, Markov and Hayes.
    """
    size = len(rows)
    additions: list[_Addition] = []

    def add(control: int, target: int) -> None:
        """Adds one row to another."""
        rows[target] ^= rows[control]
        additions.append((control, target))

    for start in range(0, size, width):
        first_with: dict[int, int] = {}
        for row in range(start, size):
            pattern = rows[row] >> start & (1 << width) - 1
            if pattern and first_with.setdefault(pattern, row) != row:
                add(first_with[pattern], row)
        for column in range(start, min(start + width, size)):
            for row in range(column + 1, size):
                if rows[row] >> column & 1:
                    if not rows[column] >> column & 1:
                        add(row, column)
                    add(column, row)
    return additions


def _eliminate(rows: list[int], width: int) -> list[_Addition]:
    """Finds row additions that turn an invertible matrix into the identity."""
    rows = list(rows)
    below = _clear_below_diagonal(rows, width)
    # Row additions to the transpose are column additions. These can be done last
    # as row additions with both roles and the order reversed.
    size = range(len(rows))
    transpose = [sum((rows[j] >> i & 1) << j for j in size) for i in size]
    above = _clear_below_diagonal(transpose, width)
    return below + [(target, control) for control, target in reversed(above)]


def _reduce(rows: list[int]) -> list[_Addition]:
    """The shortest list of row additions found that leads to the identity."""
    widths = range(1, len(rows).bit_length() + 1)
    simplified = list(rows)
    first = _remove_ones(simplified)
    return min(
        *(_eliminate(rows, width) for width in widths),
        *(first + _eliminate(simplified, width) for width in widths),
        key=len,
    )


def _resynthesize(gates: Sequence[Gate]) -> list[Gate] | None:
    """Finds a cheaper circuit for CNOT and SWAP gates, or returns None."""
    qubits = sorted({qubit for gate in gates for qubit in gate.all_qubits})
    index = {qubit: i for i, qubit in enumerate(qubits)}
    rows = [1 << i for i in range(len(qubits))]
    for gate in gates:
        if gate.gate_type is GateType.SWAP:
            a, b = (index[qubit] for qubit in gate.target_qubits)
            rows[a], rows[b] = rows[b], rows[a]
        else:
            rows[index[gate.target_qubits[0]]] ^= rows[index[gate.controls[0]]]

    result: list[Gate] = []
    if all(row.bit_count() == 1 for row in rows):
        # The qubits are only permuted. Every SWAP puts one of them in place.
        for i in range(len(rows)):
            while rows[i] != 1 << i:
                j = rows[i].bit_length() - 1
                rows[i], rows[j] = rows[j], rows[i]
                result.append(Gate(GateType.SWAP, (qubits[i], qubits[j])))
    else:
        for control, target in _reduce(rows):
            cnot = Gate(GateType.CNOT, (qubits[target],), (qubits[control],))
            result.append(cnot)
    # These gates undo the section. All of them are self-inverse.
    result.reverse()
    if (_cost(result), len(result)) < (_cost(gates), len(gates)):
        return result
    return None


@dataclass(slots=True)
class _Layer:
    """CNOT and SWAP gates followed by other gates, as positions in a circuit."""

    linear: list[int] = field(default_factory=list)
    others: list[int] = field(default_factory=list)


def _split_into_layers(gates: Sequence[Gate]) -> list[_Layer]:
    """Moves every gate to the earliest possible layer.

    A CNOT can move past gates that are diagonal in the same basis on the qubits
    they share. Reading the layers in order gives an equivalent circuit.
    """
    layers: list[_Layer] = []
    # The layer that each wire has reached, and the basis that the other gates of
    # that layer share on this wire, or "" if there is none. Classical bits are
    # wires as well, so that measurements into the same bit stay in order.
    reached: dict[int, int] = {}
    shared: dict[int, str] = {}
    for position, gate in enumerate(gates):
        wires = (
            [*gate.all_qubits]
            if gate.clbit is None
            else [*gate.all_qubits, ~gate.clbit]
        )
        bases = {
            wire: (gate.basis(wire) if wire >= 0 else None) or "" for wire in wires
        }
        linear = _is_linear(gate)
        number = 0
        for wire in wires:
            blocked = (
                linear and wire in shared and shared[wire] != (bases[wire] or None)
            )
            number = max(number, reached.get(wire, 0) + blocked)
        while number >= len(layers):
            layers.append(_Layer())
        for wire in wires:
            if number > reached.get(wire, 0):
                shared.pop(wire, None)
            reached[wire] = number
            if not linear and shared.setdefault(wire, bases[wire]) != bases[wire]:
                shared[wire] = ""
        (layers[number].linear if linear else layers[number].others).append(position)
    return layers


def _connected(positions: Iterable[int], gates: Sequence[Gate]) -> list[list[int]]:
    """Groups gates that are linked by shared qubits, keeping their order."""
    parents: dict[int, int] = {}

    def root(qubit: int) -> int:
        """The representative of all qubits that are linked to this one."""
        while parents.setdefault(qubit, qubit) != qubit:
            parents[qubit] = parents[parents[qubit]]
            qubit = parents[qubit]
        return qubit

    positions = list(positions)
    for position in positions:
        a, b = gates[position].all_qubits
        parents[root(a)] = root(b)
    groups: dict[int, list[int]] = {}
    for position in positions:
        groups.setdefault(root(min(gates[position].all_qubits)), []).append(position)
    return list(groups.values())


def _restore_order(chunks: Sequence[tuple[int, Sequence[Gate]]]) -> list[Gate]:
    """Sorts chunks of gates by position without reordering gates on any wire."""
    followers: list[set[int]] = [set() for _ in chunks]
    waiting = [0] * len(chunks)
    last: dict[int, int] = {}
    for i, (_, gates) in enumerate(chunks):
        wires = {q for gate in gates for q in gate.all_qubits}
        wires |= {~gate.clbit for gate in gates if gate.clbit is not None}
        for wire in wires:
            previous = last.get(wire)
            if previous is not None and i not in followers[previous]:
                followers[previous].add(i)
                waiting[i] += 1
            last[wire] = i
    ready = [(chunks[i][0], i) for i, count in enumerate(waiting) if count == 0]
    heapq.heapify(ready)
    result: list[Gate] = []
    while ready:
        _, i = heapq.heappop(ready)
        result.extend(chunks[i][1])
        for follower in followers[i]:
            waiting[follower] -= 1
            if waiting[follower] == 0:
                heapq.heappush(ready, (chunks[follower][0], follower))
    return result


class LinearSectionPass:
    """Rewrites sections of CNOT and SWAP gates with fewer CNOTs.

    A SWAP counts as three CNOTs. A section that only permutes qubits becomes SWAP
    gates, any other section becomes CNOTs. Sections on more than `max_qubits`
    connected qubits are left alone, because the time grows with their square.
    """

    def __init__(self, max_qubits: int = 200) -> None:
        """Initializes the pass.

        Args:
            max_qubits: The largest number of connected qubits in a section.
        """
        self._max_qubits = max_qubits

    def optimize(self, circuit: Circuit) -> Circuit:
        """Applies the pass and returns a new, equivalent circuit."""
        gates = circuit.gates
        chunks: list[tuple[int, Sequence[Gate]]] = []
        improved = False
        for layer in _split_into_layers(gates):
            for section in _connected(layer.linear, gates):
                old = [gates[position] for position in section]
                new = self._shorten(old)
                if new is None:
                    chunks.extend(zip(section, ([gate] for gate in old), strict=True))
                else:
                    chunks.append((section[0], new))
                    improved = True
            chunks.extend((position, [gates[position]]) for position in layer.others)
        return circuit.with_gates(_restore_order(chunks) if improved else gates)

    def _shorten(self, gates: Sequence[Gate]) -> list[Gate] | None:
        """Finds a cheaper circuit for a connected section, or returns None."""
        qubits = {qubit for gate in gates for qubit in gate.all_qubits}
        # Every CNOT is needed if the connections form a tree.
        if len(gates) < len(qubits) or len(qubits) > self._max_qubits:
            return None
        return _resynthesize(gates)
