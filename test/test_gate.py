"""Unit tests for the Gate class."""

import math
import pickle

import pytest

from quark_compiler.gate import SPECS, Gate, GateType, shared_gate


def test_valid_gate_creation() -> None:
    """Tests that a valid gate sets up properties correctly."""
    gate = Gate(GateType.CNOT, target_qubits=(1,), control_qubits=(0,))
    # Write assertions to verify gate_type, target_qubits, and control_qubits match
    assert gate.gate_type == GateType.CNOT
    assert gate.target_qubits == (1,)
    assert gate.control_qubits == (0,)
    assert gate.all_qubits == {0, 1}
    # Add assertions for targets, controls, and all_qubits here...


def test_overlapping_qubits_raises_error() -> None:
    """Tests that a non-physical gate triggers a ValueError."""
    with pytest.raises(expected_exception=ValueError):
        Gate(GateType.CNOT, target_qubits=(0,), control_qubits=(0,))
        # Instantiate a gate where a qubit is both target and control


def test_gate_immutability() -> None:
    """Tests that public properties cannot be overwritten."""
    gate = Gate(GateType.X, target_qubits=(0,))
    with pytest.raises(expected_exception=AttributeError):
        gate.gate_type = GateType.H
        # Try to manually change gate.gate_type to GateType.H

    with pytest.raises(expected_exception=AttributeError):
        gate.target_qubits = (1,)
        # Try to manually change gate.target_qubits to (1,)

    with pytest.raises(expected_exception=AttributeError):
        gate.control_qubits = (1,)
        # Try to manually change gate.control_qubits to (1,)

    with pytest.raises(expected_exception=AttributeError):
        gate.all_qubits = {
            1,
        }
        # Try to manually change gate.all_qubits to {1,}


def test_invalid_gate_no_target_qubits() -> None:
    """Tests that creating a gate with no target qubits raises ValueError."""
    with pytest.raises(expected_exception=ValueError):
        Gate(GateType.H, target_qubits=(), control_qubits=None)
        # Instantiate a gate with no target qubits


def test_gate_is_self_inverse() -> None:
    """Tests the is_self_inverse property for self-inverse and non-self-inverse gates."""
    self_inverse_gates = [
        Gate(GateType.X, target_qubits=(0,)),
        Gate(GateType.Z, target_qubits=(0,)),
        Gate(GateType.H, target_qubits=(0,)),
        Gate(GateType.CNOT, target_qubits=(1,), control_qubits=(0,)),
    ]
    non_self_inverse_gates = [
        Gate(GateType.T, target_qubits=(0,)),
        Gate(GateType.S, target_qubits=(0,)),
    ]
    for gate in self_inverse_gates:
        assert gate.is_self_inverse
    for gate in non_self_inverse_gates:
        assert not gate.is_self_inverse


def test_gate_equality_and_hashing() -> None:
    """Verifies that gate equality (__eq__) and hashing (__hash__) behave correctly."""
    two_identical_gates = [
        Gate(GateType.X, target_qubits=(0,)),
        Gate(GateType.X, target_qubits=(0,)),
    ]
    two_different_gates = [
        Gate(GateType.X, target_qubits=(0,)),
        Gate(GateType.T, target_qubits=(0,)),
    ]
    for gate in two_identical_gates:
        assert gate == two_identical_gates[0]
        assert hash(gate) == hash(two_identical_gates[0])

    assert two_different_gates[1] != two_different_gates[0]
    assert hash(two_different_gates[1]) != hash(two_different_gates[0])

    assert "GateType.T, target_qubits=(0,)" != Gate(GateType.T, target_qubits=(0,))
    assert hash("GateType.T, target_qubits=(0,)") != hash(
        Gate(GateType.T, target_qubits=(0,))
    )


def test_gate_repr() -> None:
    """Verifies that __repr__ outputs the correct readable representation."""
    gate = Gate(GateType.H, target_qubits=(0,))
    assert repr(gate) == "Gate(H, targets=[0])"
    gate = Gate(GateType.CNOT, target_qubits=(1,), control_qubits=(0,))
    assert repr(gate) == "Gate(CNOT, targets=[1], ctrl=[0])"


@pytest.mark.parametrize(
    argnames="gate_a, gate_b, expected_commute",
    argvalues=[
        # --- CASE 1: Completely disjoint qubits ---
        (
            Gate(GateType.X, target_qubits=(0,)),
            Gate(GateType.Z, target_qubits=(1,)),
            True,
        ),
        # --- CASE 2: Same qubit, non-commuting Pauli operators ---
        (
            Gate(GateType.X, target_qubits=(0,)),
            Gate(GateType.Z, target_qubits=(0,)),
            False,
        ),
        # --- CASE 3: Rule 3 (X gate on CNOT control line) ---
        (
            Gate(GateType.X, target_qubits=(0,)),
            Gate(GateType.CNOT, target_qubits=(1,), control_qubits=(0,)),
            False,
        ),
        # --- CASE 4: Rule 4 (Z gate on CNOT target line) ---
        (
            Gate(GateType.Z, target_qubits=(1,)),
            Gate(GateType.CNOT, target_qubits=(1,), control_qubits=(0,)),
            False,
        ),
        # --- CASE 5: X gate on CNOT target line ---
        (
            Gate(GateType.X, target_qubits=(1,)),
            Gate(GateType.CNOT, target_qubits=(1,), control_qubits=(0,)),
            True,
        ),
        # --- CASE 6: Z gate on CNOT control line ---
        (
            Gate(GateType.Z, target_qubits=(0,)),
            Gate(GateType.CNOT, target_qubits=(1,), control_qubits=(0,)),
            True,
        ),
        # CASE 7: Rule 1 (Identical single-qubit gates on the same qubit commute)
        (
            Gate(GateType.H, target_qubits=(0,)),
            Gate(GateType.H, target_qubits=(0,)),
            True,
        ),
        # CASE 8: Rule 2 (Z-basis gates on the same qubit commute)
        (
            Gate(GateType.S, target_qubits=(0,)),
            Gate(GateType.T, target_qubits=(0,)),
            True,
        ),
    ],
)
def test_gate_commutation_rules(
    gate_a: Gate, gate_b: Gate, expected_commute: bool
) -> None:
    """Verifies that commutation rules resolve correctly across different gate layouts.

    Args:
        gate_a: The first gate to compare.
        gate_b: The second gate to compare.
        expected_commute: True if they are expected to commute, False otherwise.
    """
    assert gate_a.commutes_with(other=gate_b) == expected_commute
    # Commutation is symmetric (A commutes with B implies B commutes with A)
    assert gate_b.commutes_with(other=gate_a) == expected_commute


def test_parametric_gate_validation() -> None:
    """Angles are required for rotations and rejected elsewhere."""
    with pytest.raises(ValueError, match="requires an angle"):
        Gate(GateType.RZ, target_qubits=(0,))

    with pytest.raises(ValueError, match="does not accept an angle"):
        Gate(GateType.X, target_qubits=(0,), angle=math.pi)

    gate = Gate(GateType.RZ, target_qubits=(0,), angle=math.pi)
    assert gate.angle == math.pi


def test_is_identity() -> None:
    """Full turns are the identity, and fixed gates never are."""
    gate_not_id = Gate(GateType.RZ, target_qubits=(0,), angle=math.pi)
    assert not gate_not_id.is_identity

    gate_id_1 = Gate(GateType.RZ, target_qubits=(0,), angle=0.0)
    assert gate_id_1.is_identity

    gate_id_2 = Gate(GateType.RZ, target_qubits=(0,), angle=2 * math.pi)
    assert gate_id_2.is_identity

    gate_id_3 = Gate(GateType.RZ, target_qubits=(0,), angle=-2 * math.pi)
    assert gate_id_3.is_identity

    gate_x = Gate(GateType.X, target_qubits=(0,))
    assert not gate_x.is_identity


def test_inverse() -> None:
    """Inverses have the expected type and undo each other."""
    gate_x = Gate(GateType.X, target_qubits=(0,))
    inv_x = gate_x.inverse
    assert inv_x.gate_type == GateType.X
    assert inv_x.target_qubits == (0,)

    gate_s = Gate(GateType.S, target_qubits=(0,))
    inv_s = gate_s.inverse
    assert inv_s.gate_type == GateType.SDG
    assert inv_s.inverse == gate_s

    gate_t = Gate(GateType.T, target_qubits=(0,))
    inv_t = gate_t.inverse
    assert inv_t.gate_type == GateType.TDG
    assert inv_t.inverse == gate_t

    gate_rz = Gate(GateType.RZ, target_qubits=(0,), angle=math.pi / 3)
    inv_rz = gate_rz.inverse
    assert inv_rz.gate_type == GateType.RZ
    assert math.isclose(inv_rz.angle, -math.pi / 3)


def test_merge_with() -> None:
    """Rotations about one axis add up or cancel."""
    gate_z = Gate(GateType.Z, target_qubits=(0,))
    gate_s = Gate(GateType.S, target_qubits=(0,))

    merged_z_s = gate_z.merge_with(gate_s)
    assert merged_z_s is not None
    assert merged_z_s.gate_type == GateType.RZ
    assert math.isclose(merged_z_s.angle, math.pi + math.pi / 2)

    gate_x = Gate(GateType.X, target_qubits=(0,))
    gate_rx = Gate(GateType.RX, target_qubits=(0,), angle=-math.pi)
    merged_x_rx = gate_x.merge_with(gate_rx)
    assert merged_x_rx is None  # Identity because pi - pi = 0

    with pytest.raises(ValueError, match="same qubits"):
        gate_x.merge_with(Gate(GateType.X, target_qubits=(1,)))

    with pytest.raises(ValueError, match="same rotation axis"):
        gate_x.merge_with(gate_z)


def test_commutation_rules_extended() -> None:
    """Gates commute with rotations about the same axis."""
    gate_x = Gate(GateType.X, target_qubits=(0,))
    gate_rx = Gate(GateType.RX, target_qubits=(0,), angle=math.pi / 2)
    assert gate_x.commutes_with(gate_rx)
    assert gate_rx.commutes_with(gate_x)

    gate_rx2 = Gate(GateType.RX, target_qubits=(0,), angle=math.pi / 4)
    assert gate_rx.commutes_with(gate_rx2)

    gate_y = Gate(GateType.Y, target_qubits=(0,))
    gate_ry = Gate(GateType.RY, target_qubits=(0,), angle=math.pi / 2)
    assert gate_y.commutes_with(gate_ry)
    assert gate_ry.commutes_with(gate_y)

    gate_ry2 = Gate(GateType.RY, target_qubits=(0,), angle=math.pi / 4)
    assert gate_ry.commutes_with(gate_ry2)

    # Cross axes shouldn't commute
    assert not gate_x.commutes_with(gate_y)
    assert not gate_rx.commutes_with(gate_ry)
    assert not gate_rx.commutes_with(
        Gate(GateType.RZ, target_qubits=(0,), angle=math.pi)
    )


def test_inverse_of_non_unitary_operations() -> None:
    """Measurements and resets cannot be undone; a barrier is its own inverse."""
    for gate in (Gate(GateType.MEASURE, (0,), clbit=0), Gate(GateType.RESET, (0,))):
        with pytest.raises(NotImplementedError, match="Inverse not implemented"):
            _ = gate.inverse
    barrier = Gate(GateType.BARRIER, (0, 1))
    assert barrier.inverse == barrier


@pytest.mark.parametrize(
    "arguments, error",
    [
        (("H", (0,)), TypeError),
        ((GateType.H, 0), TypeError),
        ((GateType.H, "01"), TypeError),
        ((GateType.H, (0.5,)), TypeError),
        ((GateType.H, (-1,)), ValueError),
        ((GateType.H, (0, 1)), ValueError),
        ((GateType.SWAP, (0,)), ValueError),
        ((GateType.CNOT, (0,)), ValueError),
        ((GateType.CU1, (0,), None, 0.5), ValueError),
        ((GateType.CU1, (1,), (0,)), ValueError),
        ((GateType.RZ, (0,), None, math.nan), ValueError),
        ((GateType.RZ, (0,), None, math.inf), ValueError),
        ((GateType.MEASURE, (0,)), ValueError),
        ((GateType.MEASURE, (0,), None, None, -1), ValueError),
        ((GateType.H, (0,), None, None, 0), ValueError),
        ((GateType.BARRIER, (0,), (1,)), ValueError),
    ],
)
def test_invalid_arguments(arguments: tuple, error: type[Exception]) -> None:
    """Malformed gates are rejected."""
    with pytest.raises(error):
        Gate(*arguments)


def test_every_gate_type_has_a_spec() -> None:
    """The table covers the whole enum."""
    assert set(SPECS) == set(GateType)


@pytest.mark.parametrize(
    "angle, expected", [(1e-3, False), (-1e-3, False), (1e-12, True), (-1e-12, True)]
)
def test_identity_tolerance(angle: float, expected: bool) -> None:
    """Only tiny angles count as no rotation."""
    assert Gate(GateType.RZ, (0,), angle=angle).is_identity is expected


def test_controlled_rotation_period() -> None:
    """A controlled 2*pi rotation is a Z on the control, not the identity."""
    for gate_type in (GateType.RX, GateType.RY, GateType.RZ):
        assert not Gate(gate_type, (1,), (0,), angle=2 * math.pi).is_identity
        assert Gate(gate_type, (1,), (0,), angle=4 * math.pi).is_identity
    assert Gate(GateType.CU1, (1,), (0,), angle=2 * math.pi).is_identity


def test_equality_uses_angle_and_controls() -> None:
    """Gates that differ in any field are different."""
    rz = Gate(GateType.RZ, (0,), angle=0.1)
    assert rz != Gate(GateType.RZ, (0,), angle=0.2)
    assert Gate(GateType.CNOT, (2,), (0,)) != Gate(GateType.CNOT, (2,), (1,))
    assert "angle=0.1" in repr(rz)
    assert "clbit=3" in repr(Gate(GateType.MEASURE, (0,), clbit=3))


def test_merge_requires_same_controls() -> None:
    """Controlled rotations only merge if their controls match."""
    gate = Gate(GateType.RX, (2,), (0,), angle=0.1)
    with pytest.raises(ValueError, match="same qubits"):
        gate.merge_with(Gate(GateType.RX, (2,), (1,), angle=0.1))
    assert gate.merge_with(gate) == Gate(GateType.RX, (2,), (0,), angle=0.2)


def test_merged_angle_stays_within_one_period() -> None:
    """Merged angles do not grow without bound."""
    gate = Gate(GateType.RZ, (0,), angle=1.5 * math.pi)
    merged = gate.merge_with(gate)
    assert merged is not None and math.isclose(merged.angle, math.pi)


def test_values_are_normalized() -> None:
    """Fields are stored as built-in types."""

    class Index:
        """An integer-like object, such as a numpy integer."""

        def __index__(self) -> int:
            """Returns the integer."""
            return 1

    measure = Gate(GateType.MEASURE, (Index(),), clbit=Index())
    assert measure == Gate(GateType.MEASURE, (1,), clbit=1)
    assert type(measure.clbit) is int
    assert type(Gate(GateType.RZ, (0,), angle=1).angle) is float


def test_axis_errors_and_control_order() -> None:
    """The order of controls does not matter, but their role does."""
    a = Gate(GateType.CNOT, (2,), (0, 1))
    assert a.merge_with(Gate(GateType.CNOT, (2,), (1, 0))) is None
    with pytest.raises(ValueError, match="same qubits"):
        Gate(GateType.CNOT, (1,), (0,)).merge_with(Gate(GateType.CNOT, (0,), (1,)))
    h = Gate(GateType.H, (1,))
    assert h.commutes_with(Gate(GateType.H, (1,), (0,)))
    assert not Gate(GateType.RZ, (0,), angle=1e-7).is_identity


@pytest.mark.parametrize("angle", [13.0, -50.0, 1e6, 1e22, -1e300])
def test_large_angles_are_reduced_exactly(angle: float) -> None:
    """Half the angle must stay the same rotation, as controlled gates need."""
    reduced = Gate(GateType.RX, (1,), (0,), angle=angle).effective_angle
    assert abs(reduced) <= 2 * math.pi
    assert math.isclose(math.cos(reduced / 2), math.cos(angle / 2), abs_tol=1e-12)
    assert math.isclose(math.sin(reduced / 2), math.sin(angle / 2), abs_tol=1e-12)


def test_shared_gate_keeps_sign_of_zero() -> None:
    """Equal angles with different signs are not mixed up."""
    for angle in (0.0, -0.0, 0.0):
        gate = shared_gate(GateType.RZ, (0,), (), angle)
        assert math.copysign(1, gate.angle) == math.copysign(1, angle)


def test_shared_gate_validates() -> None:
    """Sharing does not skip the checks."""
    for _ in range(2):
        with pytest.raises(ValueError, match="Overlapping"):
            shared_gate(GateType.CNOT, (0,), (0,))


def test_facts_do_not_change_gate() -> None:
    """Computed facts are invisible and survive pickling."""
    gate, fresh = (Gate(GateType.CNOT, (0,), (1,)) for _ in range(2))
    assert gate.facts.site == gate.site
    assert gate.facts is gate.facts
    assert gate == fresh and hash(gate) == hash(fresh) and repr(gate) == repr(fresh)
    assert pickle.loads(pickle.dumps(gate)) == fresh
