from qiskit import QuantumCircuit
from qiskit.quantum_info import (
    Statevector,
    state_fidelity,
    Operator
)

from simulator import simulate

def evaluate_state_preparation(circuit : QuantumCircuit, targetvector : Statevector) -> dict:

    actualstate = simulate(circuit)

    if not actualstate or not targetvector:
        raise ValueError(
            "Actual state or target vector is missing"
        )

    if actualstate.data.shape != targetvector.data.shape:
        raise ValueError(
            "Die Dimension des Zielzustands stimmt nicht mit dem simulierten Zustand überein."
        )

    fidelity = state_fidelity(actualstate, targetvector)

    gatecounts = circuit.count_ops()

    gatecount = sum(gatecounts.values())

    two_qubit_gate_count  = (
        gatecounts.get("cx", 0) +
        gatecounts.get("cz", 0)
    )

    circuit_depth = circuit.depth()

    return {
        "task": "state_preparation",
        "functional": fidelity >= 0.999,
        "fidelity": fidelity,
        "num_qubits": circuit.num_qubits,
        "gate_count": gatecount,
        "two_qubit_gate_count": two_qubit_gate_count,
        "circuit_depth": circuit_depth,
        "gate_counts": dict(gatecounts)
    }


def evaluate_circuit_optimization(original_circuit: QuantumCircuit, optimized_circuit: QuantumCircuit) -> dict:

    if optimized_circuit.num_qubits != original_circuit.num_qubits:
        raise ValueError(
            "Die Schaltkreise besitzen unterschiedliche Qubit-Anzahlen."
        )

    