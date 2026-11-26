from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

# Erster Schaltkreis
#qc1 = QuantumCircuit(1)
#.h(0)

# Zweiter Schaltkreis
qc2 = QuantumCircuit(1)
qc2.h(0)
state2 = Statevector.from_instruction(qc2)
state_dic = state2.probabilities_dict()
print(state2)
for i, v in state_dic.items():
    print(i, v)
qc2.y(0)
state2 = Statevector.from_instruction(qc2)
state_dic = state2.probabilities_dict()
print(state2)
for i, v in state_dic.items():
    print(i, v)

qc2.h(0)
state2 = Statevector.from_instruction(qc2)
state_dic = state2.probabilities_dict()
for i, v in state_dic.items():
    print(i, v)


print("X und anschließend H:")
print(state2)

qc2.z(0)

state2 = Statevector.from_instruction(qc2)
state_dic = state2.probabilities_dict()
for i, v in state_dic.items():
    print(i, v)
print(state2)

print(qc2.draw(output='text'))