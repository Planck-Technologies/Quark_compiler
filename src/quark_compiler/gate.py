"""Quantum gate definitions and the algebra the optimization passes rely on.

What a gate type does is described in the `SPECS` table. A new gate needs an enum
member and a table entry, and possibly an inverse in `_INVERSE_TYPES` and a matrix
in `simulator.gate_matrix`.
"""

import enum
import math
import operator
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import NamedTuple

ANGLE_TOLERANCE = 1e-10


class GateType(enum.Enum):
    """Supported operation types."""

    H = "H"
    X = "X"
    Y = "Y"
    Z = "Z"
    S = "S"
    SDG = "SDG"
    T = "T"
    TDG = "TDG"
    CNOT = "CNOT"
    RZ = "RZ"
    RX = "RX"
    RY = "RY"
    CU1 = "CU1"
    SWAP = "SWAP"
    MEASURE = "MEASURE"
    RESET = "RESET"
    BARRIER = "BARRIER"
    IF = "IF"

    # Members are singletons. The default hashes their name in Python code, which is
    # slow for something that is looked up for every gate.
    __hash__ = object.__hash__


@dataclass(frozen=True)
class GateSpec:
    """Static properties of a gate type.

    Attributes:
        axis: Basis in which the gate is diagonal on its target ("X", "Y", "Z"
            or "H"), or None if there is no single-qubit basis for it.
        angle: Rotation angle of a fixed gate about its axis, up to phase.
        parametric: Whether the gate takes an angle.
        self_inverse: Whether applying the gate twice is the identity.
        phase: Whether the gate is exactly diag(1, e^(i*angle)) on its target.
            Such gates treat controls and target symmetrically when controlled.
        num_targets: Required number of targets, or None for any number.
        needs_control: Whether at least one control is required.
        unitary: False for measurements, resets, barriers and conditional gates.
    """

    axis: str | None = None
    angle: float | None = None
    parametric: bool = False
    self_inverse: bool = False
    phase: bool = False
    num_targets: int | None = 1
    needs_control: bool = False
    unitary: bool = True


SPECS: dict[GateType, GateSpec] = {
    GateType.H: GateSpec(axis="H", self_inverse=True),
    GateType.X: GateSpec(axis="X", angle=math.pi, self_inverse=True),
    GateType.Y: GateSpec(axis="Y", angle=math.pi, self_inverse=True),
    GateType.Z: GateSpec(axis="Z", angle=math.pi, self_inverse=True, phase=True),
    GateType.S: GateSpec(axis="Z", angle=math.pi / 2, phase=True),
    GateType.SDG: GateSpec(axis="Z", angle=-math.pi / 2, phase=True),
    GateType.T: GateSpec(axis="Z", angle=math.pi / 4, phase=True),
    GateType.TDG: GateSpec(axis="Z", angle=-math.pi / 4, phase=True),
    GateType.CNOT: GateSpec(axis="X", self_inverse=True, needs_control=True),
    GateType.RZ: GateSpec(axis="Z", parametric=True),
    GateType.RX: GateSpec(axis="X", parametric=True),
    GateType.RY: GateSpec(axis="Y", parametric=True),
    GateType.CU1: GateSpec(axis="Z", parametric=True, phase=True, needs_control=True),
    GateType.SWAP: GateSpec(self_inverse=True, num_targets=2),
    GateType.MEASURE: GateSpec(unitary=False),
    GateType.RESET: GateSpec(unitary=False),
    GateType.BARRIER: GateSpec(unitary=False, num_targets=None),
    GateType.IF: GateSpec(unitary=False, num_targets=None),
}

_ROTATION_FOR_AXIS = {"X": GateType.RX, "Y": GateType.RY, "Z": GateType.RZ}

_INVERSE_TYPES = {
    GateType.S: GateType.SDG,
    GateType.SDG: GateType.S,
    GateType.T: GateType.TDG,
    GateType.TDG: GateType.T,
}


def _reduce_angle(angle: float) -> float:
    """Brings a large angle within 2*pi of zero without losing precision.

    Subtracting multiples of a rounded 2*pi would add an error per turn. The
    sine and cosine are exact for any size, and halving the angle keeps the
    4*pi period of controlled rotations.
    """
    if abs(angle) <= 4 * math.pi:
        return angle
    return 2 * math.atan2(math.sin(angle / 2), math.cos(angle / 2))


def _as_qubits(qubits: object, role: str) -> tuple[int, ...]:
    """Converts an iterable of integers to a tuple of non-negative ints."""
    if isinstance(qubits, str) or not hasattr(qubits, "__iter__"):
        raise TypeError(f"{role} qubits must be a tuple of integers, got {qubits!r}")
    result = tuple(operator.index(q) for q in qubits)  # ty: ignore[not-iterable]
    if result and min(result) < 0:
        raise ValueError(f"Qubit indices must be non-negative, got {result}")
    return result


@dataclass(frozen=True, slots=True)
class Condition:
    """A comparison of neighboring classical bits with a number.

    Attributes:
        clbits: The bits to compare, with the lowest bit first.
        value: The number that they have to hold.

    Raises:
        TypeError: If the bits are not a range or the value is not an integer.
        ValueError: If the bits do not exist or cannot hold the value.
    """

    clbits: range
    value: int

    def __post_init__(self) -> None:
        """Validates the fields."""
        if not isinstance(self.clbits, range):
            raise TypeError(f"clbits must be a range, got {self.clbits!r}")
        if not self.clbits or self.clbits.step != 1 or self.clbits.start < 0:
            raise ValueError(f"Invalid classical bits {self.clbits}")
        value = operator.index(self.value)
        if value < 0 or value.bit_length() > len(self.clbits):
            raise ValueError(f"{len(self.clbits)} bit(s) cannot hold {value}")
        object.__setattr__(self, "value", value)


class GateFacts(NamedTuple):
    """Derived properties of a gate that passes need again and again.

    Attributes:
        is_identity: See `Gate.is_identity`.
        site: See `Gate.site`.
        qubits: All qubits.
        bases: The basis on each of the qubits, see `Gate.basis`.
        wires: The qubits, and every classical bit c as ~c, each with its basis or
            "" if there is none.
        is_single: Whether this is an uncontrolled, unitary single-qubit gate.
    """

    is_identity: bool
    site: tuple | None
    qubits: tuple[int, ...]
    bases: tuple[str | None, ...]
    wires: tuple[tuple[int, str], ...]
    is_single: bool


@dataclass(frozen=True, slots=True, repr=False)
class Gate:
    """A single, immutable operation in a circuit.

    Attributes:
        gate_type: The type of the gate.
        target_qubits: Qubits that the gate acts on directly.
        control_qubits: Qubits that control the gate operation.
        angle: Rotation angle in radians. Required for RZ, RX, RY and CU1 and
            rejected for every other type.
        clbit: Classical bit that receives the result. MEASURE only.
        condition: When to apply the body. IF only, see `conditioned_on`.
        body: The operation that is applied if the condition holds. IF only.
        all_qubits: All target and control qubits.

    Raises:
        TypeError: If the gate type or a qubit index has the wrong type.
        ValueError: If the qubits, angle or classical bit do not fit the type.
    """

    gate_type: GateType
    target_qubits: tuple[int, ...]
    control_qubits: tuple[int, ...] | None = ()
    angle: float | None = None
    clbit: int | None = None
    condition: Condition | None = None
    body: "Gate | None" = None
    all_qubits: frozenset[int] = field(init=False, compare=False)
    _facts: GateFacts | None = field(default=None, init=False, compare=False)

    def __post_init__(self) -> None:
        """Normalizes and validates the fields."""
        if not isinstance(self.gate_type, GateType):
            raise TypeError(f"gate_type must be a GateType, got {self.gate_type!r}")
        name, spec = self.gate_type.value, self.spec
        targets = _as_qubits(self.target_qubits, "Target")
        controls = _as_qubits(self.control_qubits or (), "Control")
        if not targets:
            raise ValueError("Gate must have at least one target qubit.")
        if spec.num_targets is not None and len(targets) != spec.num_targets:
            raise ValueError(
                f"{name} takes {spec.num_targets} target qubit(s), got {targets}"
            )
        if spec.needs_control and not controls:
            raise ValueError(f"{name} requires at least one control qubit.")
        if controls and not spec.unitary:
            raise ValueError(f"{name} cannot be controlled.")
        qubits = frozenset(targets + controls)
        if len(qubits) != len(targets) + len(controls):
            raise ValueError(
                f"Overlapping qubits found in target {targets} and control {controls}"
            )

        if spec.parametric:
            if self.angle is None:
                raise ValueError(f"Parametric gate {name} requires an angle.")
            if not math.isfinite(self.angle):
                raise ValueError(f"Gate angle must be finite, got {self.angle}")
            object.__setattr__(self, "angle", float(self.angle))
        elif self.angle is not None:
            raise ValueError(f"Non-parametric gate {name} does not accept an angle.")

        if self.gate_type is GateType.MEASURE:
            if self.clbit is None:
                raise ValueError("MEASURE requires a classical bit.")
            clbit = operator.index(self.clbit)
            if clbit < 0:
                raise ValueError("Classical bit index must be non-negative.")
            object.__setattr__(self, "clbit", clbit)
        elif self.clbit is not None:
            raise ValueError(f"{name} does not accept a classical bit.")

        if self.gate_type is GateType.IF:
            if self.condition is None or self.body is None:
                raise ValueError("IF requires a condition and a body.")
            if self.body.gate_type in {GateType.IF, GateType.BARRIER}:
                raise ValueError(f"{self.body.gate_type.value} cannot be conditional.")
            if targets != self.body.target_qubits + self.body.controls:
                raise ValueError("IF must have the same qubits as its body.")
        elif self.condition is not None or self.body is not None:
            raise ValueError(f"{name} does not accept a condition or a body.")

        object.__setattr__(self, "target_qubits", targets)
        object.__setattr__(self, "control_qubits", controls)
        object.__setattr__(self, "all_qubits", qubits)

    @property
    def spec(self) -> GateSpec:
        """The static properties of this gate's type."""
        return SPECS[self.gate_type]

    @property
    def facts(self) -> GateFacts:
        """Derived properties, which are computed once per gate object."""
        facts = self._facts
        if facts is None:
            qubits = tuple(self.all_qubits)
            bases = tuple(self.basis(qubit) for qubit in qubits)
            facts = GateFacts(
                self.is_identity,
                self.site,
                qubits,
                bases,
                (
                    *((q, basis or "") for q, basis in zip(qubits, bases, strict=True)),
                    *((~clbit, "") for clbit in self.all_clbits),
                ),
                self.is_unitary and len(qubits) == 1,
            )
            object.__setattr__(self, "_facts", facts)
        return facts

    @property
    def controls(self) -> tuple[int, ...]:
        """The control qubits, always as a tuple."""
        return self.control_qubits or ()

    @property
    def is_unitary(self) -> bool:
        """Whether this is a gate rather than a measurement, reset or barrier.

        False for conditional gates, so that they are only optimized by passes
        that know about them.
        """
        return self.spec.unitary

    @property
    def operation(self) -> "Gate":
        """What this gate does if its condition holds. Usually the gate itself."""
        return self.body or self

    @property
    def read_clbits(self) -> range:
        """The classical bits this operation depends on."""
        return self.condition.clbits if self.condition is not None else range(0)

    @property
    def written_clbit(self) -> int | None:
        """The classical bit this operation can change."""
        return self.operation.clbit

    @property
    def all_clbits(self) -> frozenset[int]:
        """The classical bits this operation reads or writes."""
        written = self.written_clbit
        return frozenset(
            self.read_clbits if written is None else (*self.read_clbits, written)
        )

    @property
    def is_self_inverse(self) -> bool:
        """Whether applying this gate twice is the identity.

        Rotations are not self-inverse in general, so they report False.
        """
        return self.spec.self_inverse

    @property
    def effective_angle(self) -> float | None:
        """The rotation angle, including the implied angle of X, Y, Z, S and T.

        Angles beyond 4*pi are reduced to an equivalent one within 2*pi of zero.
        """
        return self.spec.angle if self.angle is None else _reduce_angle(self.angle)

    @property
    def rotation(self) -> tuple[str, float] | None:
        """The (axis, angle) of an uncontrolled single-qubit rotation.

        Fixed gates count as rotations up to global phase, so Z is ("Z", pi).
        None for controlled gates and gates that are not X, Y or Z rotations.
        """
        axis, angle = self.spec.axis, self.effective_angle
        if self.controls or axis is None or angle is None:
            return None
        return axis, angle

    @property
    def period(self) -> float:
        """The angle after which a rotation repeats.

        This is 2*pi, except for controlled RX, RY and RZ. A 2*pi rotation is
        -1, which is a global phase on its own but not when it is controlled.
        """
        if self.controls and not self.spec.phase:
            return 4 * math.pi
        return 2 * math.pi

    @property
    def is_identity(self) -> bool:
        """Whether a parametric gate is a no-op, up to global phase.

        Non-parametric gates are never the identity.
        """
        if self.body is not None:
            return self.body.is_identity
        angle = self.effective_angle
        if self.angle is None or angle is None:
            return False
        return abs(math.remainder(angle, self.period)) < ANGLE_TOLERANCE

    @property
    def inverse(self) -> "Gate":
        """The exact inverse of this gate.

        A barrier is its own inverse.

        Raises:
            NotImplementedError: For measurements, resets and conditional gates.
        """
        if self.is_self_inverse or self.gate_type is GateType.BARRIER:
            return self
        if not self.is_unitary:
            raise NotImplementedError(
                f"Inverse not implemented for {self.gate_type.value}"
            )
        if self.angle is not None:
            return Gate(self.gate_type, self.target_qubits, self.controls, -self.angle)
        return Gate(_INVERSE_TYPES[self.gate_type], self.target_qubits, self.controls)

    def conditioned_on(self, condition: Condition) -> "Gate":
        """This operation, applied only if a classical condition holds.

        Args:
            condition: The condition, which is checked before the operation.

        Raises:
            ValueError: If this is a barrier or already conditional.
        """
        qubits = self.target_qubits + self.controls
        return Gate(GateType.IF, qubits, condition=condition, body=self)

    def rewrite(self, rule: "Callable[[Gate], Iterable[Gate]]") -> "list[Gate]":
        """Replaces this gate by others, which keep its condition if it has one.

        Args:
            rule: Returns gates that are equivalent to a gate without a condition,
                up to global phase.
        """
        if self.body is None or self.condition is None:
            return list(rule(self))
        # The global phase then depends on the classical bits, but not on any
        # qubit, so it still cannot be observed.
        return [gate.conditioned_on(self.condition) for gate in rule(self.body)]

    def basis(self, qubit: int) -> str | None:
        """The basis in which this gate is diagonal on one of its qubits.

        Args:
            qubit: A qubit this gate acts on.

        Returns:
            "X", "Y", "Z" or "H", or None if there is no such basis.
        """
        return "Z" if qubit in self.controls else self.spec.axis

    def commutes_with(self, other: "Gate") -> bool:
        """Whether this gate is known to commute with another.

        Gates commute if they share no qubits, if they are the same operation,
        or if both are diagonal in the same basis on every shared qubit. An
        operation never commutes with one that writes a classical bit it uses.
        The rule is sound but not complete: False means "not known to commute".

        Args:
            other: The other gate.

        Returns:
            True if the order of the two gates does not matter.
        """
        if (
            self.written_clbit in other.all_clbits
            or other.written_clbit in self.all_clbits
        ):
            return False
        shared = self.all_qubits & other.all_qubits
        if not shared:
            return True
        if all(
            (basis := self.basis(q)) is not None and basis == other.basis(q)
            for q in shared
        ):
            return True
        return self.site is not None and self.site == other.site

    @property
    def _family(self) -> str | None:
        """Label shared by gates that combine into one gate on the same qubits."""
        spec = self.spec
        if not spec.unitary:
            return None
        if self.controls:
            if spec.phase:
                return "phase"
            if spec.parametric:
                return f"controlled-R{spec.axis}"
        elif self.rotation is not None:
            return f"R{spec.axis}"
        # The rest are self-inverse. The axis identifies CNOT with controlled X.
        return f"self-inverse-{spec.axis}"

    @property
    def site(self) -> tuple | None:
        """A key shared by exactly the gates that `combine` accepts with this one.

        It ignores qubit orderings that do not change the gate. None if the
        gate combines with nothing.
        """
        family = self._family
        if family is None:
            return None
        if family == "phase":
            return family, self.all_qubits
        return family, frozenset(self.controls), frozenset(self.target_qubits)

    def combine(self, other: "Gate") -> "tuple[Gate, ...] | None":
        """Combines this gate with another one applied directly before or after.

        The result is equal to the pair up to global phase.

        Args:
            other: The adjacent gate.

        Returns:
            An empty tuple if the gates cancel, a one-element tuple with the
            merged gate, or None if they cannot be combined.
        """
        if self._family is None or self.site != other.site:
            return None
        mine, theirs = self.effective_angle, other.effective_angle
        if self._family.startswith("self-inverse") or mine is None or theirs is None:
            return ()
        if self._family == "phase":
            gate_type = GateType.CU1
        else:
            gate_type = _ROTATION_FOR_AXIS[self.spec.axis or ""]
        merged = shared_gate(
            gate_type,
            self.target_qubits,
            self.controls,
            math.fmod(mine + theirs, self.period),
        )
        return () if merged.is_identity else (merged,)

    def merge_with(self, other: "Gate") -> "Gate | None":
        """Merges this gate with a compatible gate, or raises.

        Use `combine` when incompatible gates are an expected case.

        Args:
            other: The adjacent gate.

        Returns:
            The merged gate, or None if the two gates cancel.

        Raises:
            ValueError: If the gates act on different qubits or axes.
        """
        combined = self.combine(other)
        if combined is None:
            if self._family == other._family or self.all_qubits != other.all_qubits:
                raise ValueError("Gates must act on the same qubits to be merged.")
            raise ValueError("Gates must be on the same rotation axis to be merged.")
        return combined[0] if combined else None

    def __repr__(self) -> str:
        """A compact, readable description of the gate."""
        if self.condition is not None:
            bits = self.condition.clbits
            test = f"c[{bits.start}:{bits.stop}] == {self.condition.value}"
            return f"Gate(IF, {test}, {self.body!r})"
        parts = [self.gate_type.value, f"targets={list(self.target_qubits)}"]
        if self.controls:
            parts.append(f"ctrl={list(self.controls)}")
        if self.angle is not None:
            parts.append(f"angle={self.angle}")
        if self.clbit is not None:
            parts.append(f"clbit={self.clbit}")
        return f"Gate({', '.join(parts)})"


_cached_gate = lru_cache(maxsize=1 << 14)(Gate)


def shared_gate(
    gate_type: GateType,
    targets: tuple[int, ...],
    controls: tuple[int, ...] = (),
    angle: float | None = None,
) -> Gate:
    """Like `Gate`, but returns the same object for the same recent arguments.

    Large circuits repeat a small number of different gates. Sharing them saves
    memory, validation and the computation of `Gate.facts`.
    """
    if angle == 0:  # The cache cannot tell 0.0 from -0.0.
        return Gate(gate_type, targets, controls, angle)
    return _cached_gate(gate_type, targets, controls, angle)
