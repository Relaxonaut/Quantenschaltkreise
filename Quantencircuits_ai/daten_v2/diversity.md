# Diversitätsbericht

Merkmale: Originalschaltung (Optimierung) bzw. gewählte Lösung (sonst).

| Verfahren | Aufgaben | versch. Strukturen | Qubits min–max | Gates Median / max | Tiefe Median / max | 2Q-Anteil | Graphdichte |
|---|---|---|---|---|---|---|---|
| algorithmic:circuit_optimization | 11 | 11 | 4–9 | 15 / 242 | 8 / 133 | 0.61 | 0.45 |
| algorithmic:gate_synthesis | 8 | 8 | 2–7 | 41 / 161 | 27 / 115 | 0.41 | 0.79 |
| algorithmic:state_preparation | 10 | 10 | 2–13 | 19 / 342 | 13 / 199 | 0.34 | 0.82 |
| ancilla_oracle | 7 | 7 | 4–12 | 24 / 34 | 18 / 25 | 0.39 | 0.22 |
| hierarchical_grammar | 14 | 14 | 2–8 | 50.5 / 466 | 40 / 272 | 0.48 | 0.75 |
| pauli_gadgets | 15 | 15 | 2–9 | 50 / 370 | 33 / 232 | 0.31 | 0.78 |
| phase_reversible | 20 | 20 | 2–10 | 18 / 272 | 9 / 157 | 0.25 | 0.64 |
| topology_random | 20 | 20 | 2–11 | 12.5 / 113 | 7 / 61 | 0.52 | 0.55 |

## Kandidatenverfahren

| Verfahren | Kandidaten | funktional | Optimierungsziel erfüllt | als Lösung gewählt |
|---|---|---|---|---|
| reference | 105 | 105 | 35 | 46 |
| identity padding (H^2) | 105 | 105 | 29 | 0 |
| qiskit_level1 | 101 | 101 | 32 | 0 |
| alternative_decomposition_0 | 98 | 98 | 14 | 0 |
| alternative_decomposition_1 | 96 | 96 | 13 | 0 |
| single_qubit_resynthesis | 95 | 95 | 34 | 4 |
| depth_scheduling | 95 | 95 | 27 | 3 |
| negative:truncated_circuit | 72 | 0 | 0 | 0 |
| negative:missing_gate | 65 | 0 | 0 | 0 |
| combined_fixed_point | 60 | 60 | 17 | 32 |
| negative:reversed_cnot | 59 | 0 | 0 | 0 |
| negative:missing_entangler | 58 | 0 | 0 | 0 |
| phase_polynomial_folding | 56 | 56 | 24 | 8 |
| qiskit_level3 | 50 | 50 | 24 | 1 |
| commutation_cancel_merge | 44 | 44 | 24 | 8 |
| negative:wrong_phase_sign | 43 | 0 | 0 | 0 |
| initial_state_phase | 35 | 35 | 0 | 0 |
| unoptimized_original | 35 | 35 | 0 | 0 |
| clifford_tableau_full | 17 | 17 | 4 | 0 |
| hadamard_templates | 9 | 9 | 3 | 0 |
| cnot_block_gf2 | 8 | 8 | 6 | 2 |
| clifford_tableau_greedy | 6 | 6 | 1 | 1 |
| negative:incomplete_uncompute | 4 | 0 | 0 | 0 |

## Optimierung (Generator-Referenz gegen Original)

- Aufgaben: 35
- Mittlere Gate-Reduktion: 32.8%
- Mittlere Tiefen-Reduktion: 36.0%

## Splits

- Aufgaben je Split: {'train': 77, 'test': 18, 'validation': 10}
- Abstammungsschlüssel in mehr als einem Split: 0
