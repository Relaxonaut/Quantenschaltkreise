from math import sqrt

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from evaluator import evaluate_state_preparation

qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)

#qc.h(0)

targetvektor = Statevector([
    1 / sqrt(2),
    0,
    0,
    1 / sqrt(2)
])

result = evaluate_state_preparation(qc, targetvektor)

print("Schaltkreis:")
print(qc.draw())

print(result)