"""Global merging of rotations across Clifford gates."""

import math
from dataclasses import dataclass

from quark_compiler.circuit import Circuit
from quark_compiler.gate import ANGLE_TOLERANCE, Gate, GateType

_ROTATIONS = {"X": GateType.RX, "Y": GateType.RY, "Z": GateType.RZ}


@dataclass(frozen=True, slots=True)
class _Pauli:
    """The operator i^phase * X^x * Z^z, with one bit of x and z per qubit."""

    x: int
    z: int
    phase: int = 0

    def times(self, other: "_Pauli", phase: int = 0) -> "_Pauli":
        """Returns i^phase * self * other."""
        # Moving other's X operators past this Z part gives a sign per overlap.
        sign = 2 * (self.z & other.x).bit_count()
        return _Pauli(
            self.x ^ other.x,
            self.z ^ other.z,
            (self.phase + other.phase + sign + phase) % 4,
        )

    def commutes_with(self, other: "_Pauli") -> bool:
        """Whether the two operators commute. The alternative is a minus sign."""
        overlap = (self.x & other.z).bit_count() + (self.z & other.x).bit_count()
        return overlap % 2 == 0


class _Frame:
    """What X and Z on each qubit look like at the start of the circuit.

    If C is the Clifford circuit so far, the image of a Pauli P is C^-1 P C. A
    rotation about P after C equals a rotation about that image before C.
    """

    def __init__(self) -> None:
        """Starts with the identity circuit."""
        self._images: dict[int, dict[str, _Pauli]] = {}

    def _on(self, qubit: int) -> dict[str, _Pauli]:
        """The images for one qubit. Bits are assigned in order of first use."""
        images = self._images.get(qubit)
        if images is None:
            bit = 1 << len(self._images)
            images = self._images[qubit] = {"X": _Pauli(bit, 0), "Z": _Pauli(0, bit)}
        return images

    def image(self, qubit: int, axis: str) -> _Pauli:
        """The image of X, Y or Z on a qubit."""
        images = self._on(qubit)
        if axis == "Y":  # Y = iXZ
            return images["X"].times(images["Z"], phase=1)
        return images[axis]

    def rotate(self, qubit: int, axis: str, quarter_turns: int) -> None:
        """Applies a rotation by a multiple of pi/2."""
        # A quarter turn about A maps an anticommuting B to iAB.
        for _ in range(quarter_turns % 4):
            about, images = self.image(qubit, axis), self._on(qubit)
            for other in {"X", "Z"} - {axis}:
                images[other] = about.times(images[other], phase=1)

    def try_clifford(self, gate: Gate) -> bool:
        """Applies H, SWAP, CNOT or CZ. Returns False for any other gate."""
        targets, controls = gate.target_qubits, gate.controls
        if gate.gate_type is GateType.H and not controls:
            images = self._on(targets[0])
            images["X"], images["Z"] = images["Z"], images["X"]
            return True
        if gate.gate_type is GateType.SWAP and not controls:
            a, b = targets
            self._images[a], self._images[b] = self._on(b), self._on(a)
            return True
        if len(controls) != 1:
            return False
        control, target = self._on(controls[0]), self._on(targets[0])
        if gate.gate_type in {GateType.CNOT, GateType.X}:
            control["X"] = control["X"].times(target["X"])
            target["Z"] = control["Z"].times(target["Z"])
            return True
        if gate.spec.phase and _quarter_turns(gate.effective_angle or 0.0) in {2, -2}:
            control["X"] = control["X"].times(target["Z"])
            target["X"] = control["Z"].times(target["X"])
            return True
        return False


@dataclass(slots=True)
class _Term:
    """A rotation or an opaque gate, expressed at the start of the circuit."""

    paulis: tuple[_Pauli, ...]
    position: int
    angle: float = 0.0
    removed: bool = False


class _Terms:
    """The terms so far, with an index that skips blocks of unrelated ones.

    Two Paulis can only anticommute if the X part of one overlaps the Z part of
    the other. Each level of the index stores the union of the X and Z parts of
    `_FANOUT` entries of the level below, so terms on other qubits are skipped
    in bulk.
    """

    _FANOUT = 16

    def __init__(self) -> None:
        """Starts without any terms."""
        self._terms: list[_Term] = []
        self._levels: list[list[tuple[int, int]]] = []

    def __len__(self) -> int:
        """The number of terms, including removed ones."""
        return len(self._terms)

    def __getitem__(self, index: int) -> _Term:
        """The term at an index."""
        return self._terms[index]

    def append(self, term: _Term) -> None:
        """Adds a term at the end."""
        index = len(self._terms)
        self._terms.append(term)
        x = z = 0
        for pauli in term.paulis:
            x, z = x | pauli.x, z | pauli.z
        level = 0
        while index:
            index //= self._FANOUT
            if level == len(self._levels):
                # A new top level starts with everything below it.
                self._levels.append([self._union_below(level)])
            unions = self._levels[level]
            if index == len(unions):
                unions.append((x, z))
            else:
                old_x, old_z = unions[index]
                unions[index] = (old_x | x, old_z | z)
            level += 1

    def _union_below(self, level: int) -> tuple[int, int]:
        """The union of the X and Z parts of everything on the level below."""
        x = z = 0
        if level:
            for below_x, below_z in self._levels[level - 1]:
                x, z = x | below_x, z | below_z
        else:
            for term in self._terms:
                for pauli in term.paulis:
                    x, z = x | pauli.x, z | pauli.z
        return x, z

    def commute_after(self, pauli: _Pauli, start: int) -> bool:
        """Whether a rotation about `pauli` commutes with all terms after start."""
        index = len(self._terms) - 1
        while index > start:
            # Skip the rest of the largest block here that cannot anticommute.
            size, position = 1, index
            for unions in self._levels:
                position //= self._FANOUT
                x, z = unions[position]
                if x & pauli.z or z & pauli.x:
                    break
                size *= self._FANOUT
            if size > 1:
                index = index // size * size - 1
                continue
            term = self._terms[index]
            if not term.removed and not all(
                pauli.commutes_with(p) for p in term.paulis
            ):
                return False
            index -= 1
        return True


def _quarter_turns(angle: float) -> int | None:
    """The angle in units of pi/2, or None if it is not a multiple."""
    turns = round(angle / (math.pi / 2))
    return turns if abs(angle - turns * math.pi / 2) < ANGLE_TOLERANCE else None


class RotationMergingPass:
    """Merges non-Clifford rotations that become equal once Cliffords are undone.

    Every rotation is written as a Pauli rotation at the start of the circuit.
    Two rotations about the same Pauli merge if everything between them
    commutes with it, even if they act on different qubits. This is the main
    way to lower the T-count; it never adds gates or moves Clifford gates.

    Gates that are neither Clifford nor rotations (multi-controlled gates, CU1,
    measurements, barriers) stay in place and block what does not commute.
    """

    def optimize(self, circuit: Circuit) -> Circuit:
        """Applies the pass and returns a new, equivalent circuit."""
        gates: list[Gate | None] = list(circuit)
        frame = _Frame()
        terms = _Terms()
        latest: dict[tuple[int, int], int] = {}  # Pauli -> index of its last term

        for position, gate in enumerate(circuit):
            if gate.rotation is None:
                if not frame.try_clifford(gate):
                    terms.append(_Term(self._generators(gate, frame), position))
                continue

            axis, angle = gate.rotation
            qubit = gate.target_qubits[0]
            turns = _quarter_turns(angle)
            if turns is not None:
                frame.rotate(qubit, axis, turns)
                continue

            pauli = frame.image(qubit, axis)
            key = (pauli.x, pauli.z)
            earlier = latest.get(key)
            if earlier is not None and terms.commute_after(pauli, earlier):
                term = terms[earlier]
                term.removed = True
                gates[term.position] = None
                # Equal Paulis can still differ in sign.
                sign = 1 if term.paulis[0].phase == pauli.phase else -1
                angle = math.fmod(angle + sign * term.angle, 2 * math.pi)
                merged = Gate(_ROTATIONS[axis], gate.target_qubits, angle=angle)
                if merged.is_identity:
                    gates[position] = None
                    del latest[key]
                    continue
                gates[position] = merged
            latest[key] = len(terms)
            terms.append(_Term((pauli,), position, angle))

        return circuit.with_gates(gate for gate in gates if gate is not None)

    @staticmethod
    def _generators(gate: Gate, frame: _Frame) -> tuple[_Pauli, ...]:
        """Paulis such that whatever commutes with all of them commutes with gate."""
        generators = []
        for qubit in gate.all_qubits:
            basis = gate.basis(qubit)
            axes = basis if basis in {"X", "Y", "Z"} else "XZ"
            generators.extend(frame.image(qubit, axis) for axis in axes)
        return tuple(generators)
