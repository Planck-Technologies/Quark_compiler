"""Resynthesis of small blocks with fewer two-qubit gates.

A block on a few qubits is written as a list of Pauli rotations followed by a
Clifford circuit. Conjugating everything by a controlled Pauli costs one CNOT,
and a rotation is free once its Pauli acts on a single qubit. A beam search looks
for a shorter sequence of controlled Paulis that frees every rotation and leaves
a Clifford circuit without entanglement.

The arithmetic is exact, and rotations are neither added nor split, so the
non-Clifford gate count never grows.
"""

import math
from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache, lru_cache
from itertools import combinations, islice
from operator import getitem, mul

from quark_compiler.circuit import Circuit
from quark_compiler.gate import ANGLE_TOLERANCE, Gate, GateType

# A Pauli operator without its sign is a number with two bits per qubit: bit 2q
# is its X part on qubit q and bit 2q + 1 its Z part.
_X, _Z, _Y = 1, 2, 3
_LETTERS = (_X, _Y, _Z)
_ROTATION_TYPES = {_X: GateType.RX, _Y: GateType.RY, _Z: GateType.RZ}

# An elementary Clifford gate: its name and its qubits, control first.
_Step = tuple[str, tuple[int, ...]]
_INVERSE_STEP = {"S": "SDG", "SDG": "S"}
_STEP_TYPES = {
    "H": GateType.H,
    "S": GateType.S,
    "SDG": GateType.SDG,
    "X": GateType.X,
    "Y": GateType.Y,
    "Z": GateType.Z,
}

# Quarter turns about each axis as elementary gates, up to global phase.
_QUARTER_TURNS: dict[tuple[str, int], tuple[str, ...]] = {
    ("Z", 1): ("S",),
    ("Z", 2): ("Z",),
    ("Z", 3): ("SDG",),
    ("X", 1): ("H", "S", "H"),
    ("X", 2): ("X",),
    ("X", 3): ("H", "SDG", "H"),
    ("Y", 1): ("SDG", "H", "S", "H", "S"),
    ("Y", 2): ("Y",),
    ("Y", 3): ("SDG", "H", "SDG", "H", "S"),
}

# Gates that turn one Pauli letter into another, ignoring the sign.
_LETTER_CHANGES: dict[tuple[int, int], tuple[str, ...]] = {
    (_X, _X): (),
    (_Y, _X): ("S",),
    (_Z, _X): ("H",),
    (_X, _Z): ("H",),
    (_Y, _Z): ("S", "H"),
    (_Z, _Z): (),
}


def _conjugate(pauli: int, negative: bool, step: _Step) -> tuple[int, bool]:
    """Conjugates a signed Pauli P by an elementary gate G, giving G P G^-1."""
    name, qubits = step
    if name == "CNOT":
        control, target = 2 * qubits[0], 2 * qubits[1]
        xc, zc = pauli >> control & 1, pauli >> control + 1 & 1
        xt, zt = pauli >> target & 1, pauli >> target + 1 & 1
        flips = xc and zt and xt == zc
        return pauli ^ xc << target ^ zt << control + 1, negative ^ bool(flips)
    shift = 2 * qubits[0]
    x, z = pauli >> shift & 1, pauli >> shift + 1 & 1
    match name:
        case "H":
            swapped = pauli ^ (x ^ z) * 3 << shift
            return swapped, negative ^ bool(x and z)
        case "S":
            return pauli ^ x << shift + 1, negative ^ bool(x and z)
        case "SDG":
            return pauli ^ x << shift + 1, negative ^ bool(x and not z)
        case "X":
            return pauli, negative ^ bool(z)
        case "Z":
            return pauli, negative ^ bool(x)
    return pauli, negative ^ bool(x ^ z)  # Y


def _clifford_steps(gate: Gate) -> list[_Step] | None:
    """Writes a Clifford gate with elementary gates, or returns None."""
    targets, controls = gate.target_qubits, gate.controls
    if gate.gate_type is GateType.H and not controls:
        return [("H", targets)]
    if gate.gate_type is GateType.SWAP and not controls:
        a, b = targets
        return [("CNOT", (a, b)), ("CNOT", (b, a)), ("CNOT", (a, b))]
    if len(controls) == 1:
        pair = (controls[0], targets[0])
        if gate.gate_type in {GateType.CNOT, GateType.X}:
            return [("CNOT", pair)]
        angle = gate.effective_angle
        if gate.spec.phase and angle is not None:
            if abs(math.remainder(angle - math.pi, 2 * math.pi)) < ANGLE_TOLERANCE:
                return [("H", targets), ("CNOT", pair), ("H", targets)]
        return None
    if gate.rotation is None:
        return None
    axis, angle = gate.rotation
    turns = round(angle / (math.pi / 2))
    if abs(angle - turns * math.pi / 2) >= ANGLE_TOLERANCE:
        return None
    names = _QUARTER_TURNS.get((axis, turns % 4), ())
    return [(name, targets) for name in names]


@lru_cache(maxsize=2**16)
def cnot_cost(gate: Gate) -> int | None:
    """The CNOTs a gate needs, or None if it cannot be part of a block.

    Blocks consist of Clifford gates and uncontrolled rotations.
    """
    steps = _clifford_steps(gate)
    if steps is not None:
        return sum(name == "CNOT" for name, _ in steps)
    return 0 if gate.rotation is not None else None


@dataclass(slots=True)
class _Program:
    """Pauli rotations followed by a Clifford circuit C, on qubits 0, 1, ...

    Attributes:
        paulis: The Pauli of each rotation, then C^-1 X C and C^-1 Z C for each
            qubit.
        negative: Whether each entry of `paulis` has a minus sign.
        angles: The rotation angles.
    """

    paulis: list[int]
    negative: list[bool]
    angles: list[float]

    @classmethod
    def from_gates(cls, gates: Sequence[Gate], qubits: Sequence[int]) -> "_Program":
        """Converts gates whose `cnot_cost` is not None."""
        index = {qubit: i for i, qubit in enumerate(qubits)}
        rows = [1 << bit for bit in range(2 * len(qubits))]
        program = cls(rows, [False] * len(rows), [])
        reversed_angles: list[float] = []
        reversed_paulis: list[tuple[int, bool]] = []
        # From last to first, so that each gate acts on everything after it.
        entries = [(row, False) for row in rows]
        for gate in reversed(gates):
            steps = _clifford_steps(gate)
            if steps is None:
                axis, angle = gate.rotation or ("Z", 0.0)
                letter = {"X": _X, "Y": _Y, "Z": _Z}[axis]
                shift = 2 * index[gate.target_qubits[0]]
                reversed_paulis.append((letter << shift, False))
                reversed_angles.append(angle)
                continue
            for name, where in reversed(steps):
                local = tuple(index[q] for q in where)
                step = (_INVERSE_STEP.get(name, name), local)
                entries = [_conjugate(p, s, step) for p, s in entries]
                reversed_paulis = [_conjugate(p, s, step) for p, s in reversed_paulis]
        entries = reversed_paulis[::-1] + entries
        program.paulis = [pauli for pauli, _ in entries]
        program.negative = [sign for _, sign in entries]
        program.angles = reversed_angles[::-1]
        return program

    def apply(self, step: _Step) -> None:
        """Moves an elementary gate from the front of the program to the output."""
        for i, pauli in enumerate(self.paulis):
            self.paulis[i], self.negative[i] = _conjugate(pauli, self.negative[i], step)


class _Tables:
    """Lookup tables for Paulis on a fixed number of qubits.

    Attributes:
        moves: For every controlled Pauli, its two (qubit, letter) sides and a
            table that maps each Pauli to its conjugate.
        extra: The number of qubits beyond the first that each Pauli acts on.
        anticommuting: For each Pauli, a bit set of those that anticommute.
        rotation_cost: Function that gives a rotation's part of the score.
        row_lookups: For each row of the Clifford part, how far each Pauli is
            from acting on the row's own qubit only.
    """

    def __init__(self, num_qubits: int) -> None:
        """Builds the tables."""
        size = 4**num_qubits
        pad = bytes(256 - size)

        def letter(pauli: int, qubit: int) -> int:
            """The part of a Pauli on one qubit."""
            return pauli >> 2 * qubit & 3

        def differs(a: int, b: int) -> bool:
            """Whether two letters anticommute."""
            return a != 0 and b != 0 and a != b

        self.moves: list[tuple[tuple[int, int], tuple[int, int], bytes]] = []
        for a, b in combinations(range(num_qubits), 2):
            for p in _LETTERS:
                for q in _LETTERS:
                    table = bytes(
                        r
                        ^ (q << 2 * b if differs(letter(r, a), p) else 0)
                        ^ (p << 2 * a if differs(letter(r, b), q) else 0)
                        for r in range(size)
                    )
                    self.moves.append(((a, p), (b, q), table + pad))
        weights = [
            sum(letter(p, q) != 0 for q in range(num_qubits)) for p in range(size)
        ]
        self.extra = [weight - 1 for weight in weights]
        self.anticommuting = [
            sum(
                1 << r
                for r in range(size)
                if sum(differs(letter(p, q), letter(r, q)) for q in range(num_qubits))
                % 2
            )
            for p in range(size)
        ]
        # The small constant keeps blocked single-qubit rotations above zero.
        self.rotation_cost = [weight - 0.99 for weight in weights].__getitem__
        self.row_lookups = [
            [
                sum((letter(p, q) != 0) != (q == row // 2) for q in range(num_qubits))
                for p in range(size)
            ]
            for row in range(2 * num_qubits)
        ]


@cache
def _tables(num_qubits: int) -> _Tables:
    """The shared tables for a number of qubits."""
    return _Tables(num_qubits)


def _free_rotations(paulis: Sequence[int], count: int, tables: _Tables) -> list[int]:
    """Indices of the rotations that can be output now as single-qubit gates.

    These act on one qubit and commute with every rotation that stays before
    them. The first `count` Paulis are rotations.
    """
    free = []
    blocked = 0
    for i in range(count):
        pauli = paulis[i]
        if tables.extra[pauli] == 0 and not blocked >> pauli & 1:
            free.append(i)
        else:
            blocked |= tables.anticommuting[pauli]
    return free


@dataclass(frozen=True, slots=True)
class _Search:
    """Settings of the beam search."""

    beam_width: int = 20
    decay: float = 0.7
    row_weight: float = 0.25

    def run(self, paulis: bytes, num_qubits: int, limit: int) -> list[int] | None:
        """Finds the moves that disentangle a program.

        Args:
            paulis: The unsigned Paulis of a `_Program`.
            num_qubits: The number of qubits.
            limit: The largest number of moves to try.

        Returns:
            Indices into the moves of `_Tables`, or None if none were found.
        """
        tables = _tables(num_qubits)
        rows = 2 * num_qubits
        start = self._strip(paulis, len(paulis) - rows, tables)
        if self._score(start, len(start) - rows, tables) == 0:
            return []
        beam: list[tuple[float, bytes, tuple[int, ...]]] = [(0.0, start, ())]
        seen = {start}
        for remaining in range(limit - 1, -1, -1):
            found: list[tuple[float, bytes, tuple[int, ...]]] = []
            for _, state, path in beam:
                for move, (_, _, table) in enumerate(tables.moves):
                    after = state.translate(table)
                    if after in seen:
                        continue
                    seen.add(after)
                    after = self._strip(after, len(after) - rows, tables)
                    count = len(after) - rows
                    score = self._score(after, count, tables)
                    if score == 0:
                        return [*path, move]
                    # Each move frees at most one qubit of a rotation.
                    if remaining and (not count or tables.extra[after[0]] <= remaining):
                        found.append((score, after, (*path, move)))
            found.sort(key=lambda entry: entry[0])
            beam = found[: self.beam_width]
        return None

    @staticmethod
    def _strip(paulis: bytes, count: int, tables: _Tables) -> bytes:
        """Removes the rotations that are free."""
        free = _free_rotations(paulis, count, tables)
        if not free:
            return paulis
        removed = set(free)
        return bytes(p for i, p in enumerate(paulis) if i not in removed)

    def _score(self, paulis: bytes, count: int, tables: _Tables) -> float:
        """Estimates the remaining work. Zero means that nothing is left."""
        # This is the innermost loop, so it runs in built-in functions.
        lookups = tables.row_lookups
        score = self.row_weight * sum(map(getitem, lookups, paulis[count:]))
        if count:
            weights = _decaying_weights(self.decay, count)
            score += sum(map(mul, weights, map(tables.rotation_cost, paulis)))
        return score


@lru_cache(maxsize=1024)
def _decaying_weights(decay: float, count: int) -> tuple[float, ...]:
    """The weight of each rotation in the score. Earlier ones matter more."""
    return tuple(decay**i for i in range(count))


def _local_words() -> dict[tuple[int, bool, int, bool], tuple[str, ...]]:
    """The shortest gates for each single-qubit Clifford, by its images of X, Z."""
    start = (_X, False, _Z, False)
    words: dict[tuple[int, bool, int, bool], tuple[str, ...]] = {start: ()}
    queue = [start]
    for state in queue:
        for name in _STEP_TYPES:
            step = (_INVERSE_STEP.get(name, name), (0,))
            following = (
                *_conjugate(state[0], state[1], step),
                *_conjugate(state[2], state[3], step),
            )
            if following not in words:
                words[following] = (name, *words[state])
                queue.append(following)
    return words


_LOCAL_WORDS = _local_words()


def _render(
    program: _Program, moves: Iterable[int], qubits: Sequence[int]
) -> list[Gate]:
    """Turns a program and the moves that disentangle it into gates."""
    tables = _tables(len(qubits))
    gates: list[Gate] = []
    # The search ignores basis changes. This maps its letters to current ones.
    letters = [{_X: _X, _Y: _Y, _Z: _Z} for _ in qubits]

    def emit(step: _Step) -> None:
        """Outputs a Clifford gate and updates the program and the letters."""
        program.apply(step)
        name, where = step
        if name == "CNOT":
            control, target = (qubits[q] for q in where)
            gates.append(Gate(GateType.CNOT, (target,), (control,)))
            return
        gates.append(Gate(_STEP_TYPES[name], (qubits[where[0]],)))
        current = letters[where[0]]
        for letter, image in current.items():
            current[letter] = _conjugate(image, False, (name, (0,)))[0]

    def emit_free_rotations() -> None:
        """Outputs the rotations that act on one qubit and are not blocked."""
        free = _free_rotations(program.paulis, len(program.angles), tables)
        for i in free:
            pauli = program.paulis[i]
            qubit = (pauli.bit_length() - 1) // 2
            angle = -program.angles[i] if program.negative[i] else program.angles[i]
            gate_type = _ROTATION_TYPES[pauli >> 2 * qubit & 3]
            gates.append(Gate(gate_type, (qubits[qubit],), angle=angle))
        for i in reversed(free):
            del program.paulis[i], program.negative[i], program.angles[i]

    emit_free_rotations()
    for move in moves:
        (a, p), (b, q), _ = tables.moves[move]
        p, q = letters[a][p], letters[b][q]
        forward = _LETTER_CHANGES[p, _Z], _LETTER_CHANGES[q, _X]
        backward = _LETTER_CHANGES[p, _X], _LETTER_CHANGES[q, _Z]
        reverse = sum(map(len, backward)) < sum(map(len, forward))
        for qubit, names in zip((a, b), backward if reverse else forward, strict=True):
            for name in names:
                emit((name, (qubit,)))
        emit(("CNOT", (b, a) if reverse else (a, b)))
        emit_free_rotations()

    for q in range(len(qubits)):
        (x, z), (x_sign, z_sign) = (
            program.paulis[2 * q : 2 * q + 2],
            program.negative[2 * q : 2 * q + 2],
        )
        for name in _LOCAL_WORDS[x >> 2 * q, x_sign, z >> 2 * q, z_sign]:
            gates.append(Gate(_STEP_TYPES[name], (qubits[q],)))
    return gates


def move_cliffords_last(run: Sequence[Gate], qubit: int) -> list[Gate]:
    """Writes a run of gates on one qubit as rotations and then Clifford gates.

    No search is involved. The Clifford part gets the shortest possible form.

    Args:
        run: Uncontrolled gates that all act on the qubit, in order.
        qubit: The qubit.
    """
    return _render(_Program.from_gates(run, (qubit,)), (), (qubit,))


class _Sweep:
    """One pass over a circuit from left to right.

    A block starts at a two-qubit gate and collects later gates that can be moved
    next to it. Its replacement takes the position of that first gate, so blocks
    never look at gates that this sweep has already replaced.
    """

    def __init__(self, circuit: Circuit, owner: "BlockResynthesisPass") -> None:
        """Indexes the gates on every wire."""
        self._gates: list[Gate | None] = list(circuit)
        self._owner = owner
        self._replacements: dict[int, list[Gate]] = {}
        self._wires: dict[int, list[int]] = {}
        for position, gate in enumerate(circuit):
            for qubit in gate.all_qubits:
                self._wires.setdefault(qubit, []).append(position)

    def run(self) -> list[Gate]:
        """Optimizes the blocks and returns the new gate list."""
        for position in range(len(self._gates)):
            gate = self._gates[position]
            if gate is None or not cnot_cost(gate):
                continue
            for qubits in self._candidates(position, gate):
                if self._try_block(position, qubits):
                    break
        result: list[Gate] = []
        for position, gate in enumerate(self._gates):
            result.extend(self._replacements.get(position, ()))
            if gate is not None:
                result.append(gate)
        return result

    def _following(self, qubit: int, position: int) -> Iterator[int]:
        """Positions of the remaining gates on a wire, from `position` on."""
        wire = self._wires[qubit]
        for i in range(bisect_left(wire, position), len(wire)):
            if self._gates[wire[i]] is not None:
                yield wire[i]

    def _candidates(self, position: int, gate: Gate) -> list[tuple[int, ...]]:
        """Qubit sets to try for a block that starts at a gate, largest first."""
        qubits = tuple(sorted(gate.all_qubits))
        result = [qubits]
        while len(qubits) < self._owner.max_qubits:
            nearest: tuple[int, int] | None = None
            for qubit in qubits:
                following = self._following(qubit, position)
                for later in islice(following, self._owner.max_gates):
                    other = self._gates[later]
                    if other is None or not cnot_cost(other):
                        continue
                    new = other.all_qubits.difference(qubits)
                    if new:
                        nearest = min(nearest or (later, min(new)), (later, min(new)))
                        break
            if nearest is None:
                break
            qubits = tuple(sorted((*qubits, nearest[1])))
            result.append(qubits)
        return result[::-1]

    def _collect(self, start: int, qubits: tuple[int, ...]) -> tuple[list[int], int]:
        """Positions of the gates in a block, and the CNOTs they need."""
        wires = [self._following(qubit, start) for qubit in qubits]
        heads = [next(wire, None) for wire in wires]
        # The basis that every skipped gate on a wire shares, or "" for none.
        skipped: dict[int, str] = {}
        block: list[int] = []
        cost = 0
        kept = kept_cost = 0
        for _ in range(self._owner.max_gates):
            position = min((h for h in heads if h is not None), default=None)
            if position is None:
                break
            for i, head in enumerate(heads):
                if head == position:
                    heads[i] = next(wires[i], None)
            gate = self._gates[position]
            if gate is None:
                continue
            gate_cost = cnot_cost(gate)
            if (
                gate_cost is not None
                and gate.all_qubits.issubset(qubits)
                and all(
                    q not in skipped or skipped[q] == gate.basis(q)
                    for q in gate.all_qubits
                )
            ):
                if cost + gate_cost > self._owner.max_cost:
                    break
                block.append(position)
                cost += gate_cost
                if gate_cost:
                    kept, kept_cost = len(block), cost
                continue
            for qubit in gate.all_qubits.intersection(qubits):
                basis = gate.basis(qubit) or ""
                if skipped.setdefault(qubit, basis) != basis:
                    skipped[qubit] = ""
            if all(skipped.get(q) == "" for q in qubits):
                break
        # Single-qubit gates after the last CNOT cannot matter.
        return block[:kept], kept_cost

    def _try_block(self, start: int, qubits: tuple[int, ...]) -> bool:
        """Replaces the block on some qubits if a cheaper one is found."""
        positions, cost = self._collect(start, qubits)
        if cost < 2:
            return False
        gates = [gate for p in positions if (gate := self._gates[p]) is not None]
        replacement = self._owner.resynthesize(gates, qubits, cost)
        if replacement is None:
            return False
        for position in positions:
            self._gates[position] = None
        self._replacements[start] = replacement
        return True


class BlockResynthesisPass:
    """Rewrites small blocks to use fewer two-qubit gates.

    The result never needs more CNOTs or more non-Clifford rotations than the
    input, but it can have more single-qubit Clifford gates. A SWAP counts as
    three CNOTs, and SWAP and CZ gates inside a rewritten block become CNOTs.
    """

    _CACHE_SIZE = 2**14

    def __init__(
        self,
        max_qubits: int = 3,
        max_cost: int = 8,
        max_gates: int = 60,
        beam_width: int = 20,
    ) -> None:
        """Initializes the pass.

        Args:
            max_qubits: The largest block size, from 2 to 4 qubits.
            max_cost: The largest number of CNOTs in a block.
            max_gates: How many gates to look at when collecting a block.
            beam_width: The number of candidates the search keeps per step.

        Raises:
            ValueError: If `max_qubits` is out of range.
        """
        if not 2 <= max_qubits <= 4:
            raise ValueError(f"max_qubits must be 2, 3 or 4, got {max_qubits}")
        self.max_qubits = max_qubits
        self.max_cost = max_cost
        self.max_gates = max_gates
        self._search = _Search(beam_width)
        self._cache: OrderedDict[tuple[bytes, int], list[int] | None] = OrderedDict()

    def optimize(self, circuit: Circuit) -> Circuit:
        """Applies one sweep and returns a new, equivalent circuit."""
        return circuit.with_gates(_Sweep(circuit, self).run())

    def resynthesize(
        self, gates: Sequence[Gate], qubits: Sequence[int], cost: int
    ) -> list[Gate] | None:
        """Finds an equivalent block with fewer CNOTs, or as many but fewer gates.

        Args:
            gates: The gates of the block, in order.
            qubits: The qubits of the block.
            cost: The number of CNOTs the block needs now.

        Returns:
            The new gates, or None if no cheaper block was found.
        """
        program = _Program.from_gates(gates, qubits)
        key = bytes(program.paulis), cost
        if key in self._cache:
            self._cache.move_to_end(key)
            moves = self._cache[key]
        else:
            moves = self._search.run(key[0], len(qubits), cost)
            self._cache[key] = moves
            if len(self._cache) > self._CACHE_SIZE:
                self._cache.popitem(last=False)
        if moves is None:
            return None
        replacement = _render(program, moves, qubits)
        if (len(moves), len(replacement)) >= (cost, len(gates)):
            return None
        return replacement
