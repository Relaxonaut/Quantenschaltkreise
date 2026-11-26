from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

qc = QuantumCircuit(1)
qc.x(0)
state = Statevector.from_instruction(qc)
state_dic = state.probabilities_dict()
print(state)
for i, v in state_dic.items():
    print(i, v)

qc.x(0)
state = Statevector.from_instruction(qc)
state_dic = state.probabilities_dict()
print(state)
for i, v in state_dic.items():
    print(i, v)
qc.h(0)
state = Statevector.from_instruction(qc)
state_dic = state.probabilities_dict()
print(state)
for i, v in state_dic.items():
    print(i, v)



print(qc.draw(output='text'))


