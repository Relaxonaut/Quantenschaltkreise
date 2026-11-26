from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

def simulate(circuit : QuantumCircuit) -> Statevector:

    state = Statevector.from_instruction(circuit)

    return state

