"""Unit tests for the Circuit class."""

import networkx as nx
import pytest

from quark_compiler.circuit import Circuit
from quark_compiler.gate import Gate, GateType


def test_circuit_creation() -> None:
    """Tests that a Circuit can be initialized with the correct number of qubits."""
    circuit = Circuit(3)
    assert circuit.num_qubits == 3
    assert circuit.gates == ()


def test_add_gate_in_bounds() -> None:
    """Tests adding valid gates to the circuit within qubit bounds."""
    circuit = Circuit(3)
    gate = Gate(GateType.CNOT, (1,), (0,))
    circuit.add_gate(gate)
    assert circuit.gates == (gate,)


def test_add_gate_out_of_bounds() -> None:
    """Tests that adding a gate with out-of-bounds qubits raises IndexError."""
    circuit = Circuit(2)
    gate = Gate(GateType.H, (2,))
    with pytest.raises(IndexError):
        circuit.add_gate(gate)


def test_to_dag_topological_sort() -> None:
    """Test that to_dag creates a DAG that topologically sorts in causal order."""
    circ = Circuit(3)
    h_gate = Gate(GateType.H, (0,))
    cnot_gate = Gate(GateType.CNOT, (1,), (0,))
    x_gate = Gate(GateType.X, (1,))
    circ.add_gate(h_gate)
    circ.add_gate(cnot_gate)
    circ.add_gate(x_gate)
    dag = circ.to_dag()
    sorted_nodes = list(nx.topological_sort(dag))
    assert len(sorted_nodes) == 3
    assert (0, h_gate) in sorted_nodes
    assert (1, cnot_gate) in sorted_nodes
    assert (2, x_gate) in sorted_nodes
    assert sorted_nodes.index((0, h_gate)) < sorted_nodes.index((1, cnot_gate))
    assert sorted_nodes.index((1, cnot_gate)) < sorted_nodes.index((2, x_gate))


def test_dag_edges_record_their_wires() -> None:
    """An edge between two gates lists all qubits they share."""
    cnot, x = Gate(GateType.CNOT, (1,), (0,)), Gate(GateType.X, (1,))
    dag = Circuit(2, gates=[cnot, cnot, x]).to_dag()
    assert dag.edges[(0, cnot), (1, cnot)]["qubits"] == {0, 1}
    assert dag.edges[(1, cnot), (2, x)]["qubits"] == {1}


def test_invalid_sizes() -> None:
    """Sizes must be non-negative integers."""
    with pytest.raises(ValueError):
        Circuit(-1)
    with pytest.raises(ValueError):
        Circuit(1, -1)
    with pytest.raises(TypeError):
        Circuit(2.5)
    with pytest.raises(TypeError):
        Circuit(1, 0.5)
    with pytest.raises(IndexError, match="Classical"):
        Circuit(1, gates=[Gate(GateType.MEASURE, (0,), clbit=0)])


def test_container_behavior() -> None:
    """Circuits support len, iteration, equality and repr."""
    h, x = Gate(GateType.H, (0,)), Gate(GateType.X, (0,))
    circuit = Circuit(1, gates=[h, x])
    assert len(circuit) == 2
    assert list(circuit) == [h, x]
    assert circuit == Circuit(1, gates=[h, x])
    assert circuit != Circuit(2, gates=[h, x])
    assert circuit != Circuit(1, 1, gates=[h, x])
    assert circuit != "circuit"
    assert circuit.count_gates() == {GateType.H: 1, GateType.X: 1}
    assert repr(h) in repr(circuit)
    assert repr(Circuit(1)) == "Circuit(num_qubits=1, num_clbits=0)"
    with pytest.raises(TypeError):
        hash(circuit)


def test_depth() -> None:
    """Barriers align qubits without adding a layer."""
    h0, h1 = Gate(GateType.H, (0,)), Gate(GateType.H, (1,))
    barrier = Gate(GateType.BARRIER, (0, 1))
    assert Circuit(0).depth() == 0
    assert Circuit(2, gates=[h0, h1]).depth() == 1
    assert Circuit(2, gates=[h0, barrier, h1]).depth() == 2


def test_inverse() -> None:
    """The inverse reverses the order and inverts each gate."""
    gates = [Gate(GateType.H, (0,)), Gate(GateType.S, (0,))]
    assert Circuit(1, gates=gates).inverse().gates == (
        Gate(GateType.SDG, (0,)),
        Gate(GateType.H, (0,)),
    )


def test_iteration_uses_a_snapshot() -> None:
    """Adding gates while iterating does not loop forever."""
    circuit = Circuit(1, gates=[Gate(GateType.H, (0,))])
    for gate in circuit:
        circuit.add_gate(gate)
    assert len(circuit) == 2
