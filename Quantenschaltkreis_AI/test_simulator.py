
from qiskit import QuantumCircuit

from simulator import simulate


qc = QuantumCircuit(1)

qc.h(0)
qc.x(0)
qc.h(0)

result = simulate(qc)
result_dict = result.probabilities_dict()
print(result)
for i, v in result_dict.items():
    print(i, v)

