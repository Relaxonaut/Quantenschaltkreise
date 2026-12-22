# Diversitätsbericht

Merkmale: Originalschaltung (Optimierung) bzw. gewählte Lösung (sonst).

| Verfahren | Aufgaben | versch. Strukturen | Qubits min–max | Gates Median / max | Tiefe Median / max | 2Q-Anteil | Graphdichte |
|---|---|---|---|---|---|---|---|
| algorithmic:circuit_optimization | 47 | 46 | 2–9 | 15 / 177 | 8 / 32 | 0.53 | 0.54 |
| algorithmic:gate_synthesis | 33 | 33 | 1–9 | 41 / 266 | 29 / 152 | 0.37 | 0.63 |
| algorithmic:state_preparation | 46 | 45 | 1–16 | 19 / 607 | 13.5 / 366 | 0.38 | 0.52 |
| ancilla_oracle | 29 | 29 | 4–16 | 25 / 98 | 23 / 62 | 0.32 | 0.23 |
| hierarchical_grammar | 84 | 82 | 2–10 | 28 / 2793 | 18 / 1804 | 0.35 | 0.60 |
| pauli_gadgets | 77 | 77 | 2–9 | 28 / 440 | 20 / 229 | 0.30 | 0.69 |
| phase_reversible | 77 | 77 | 2–12 | 21 / 650 | 12 / 359 | 0.32 | 0.70 |
| topology_random | 81 | 79 | 2–12 | 12 / 273 | 7 / 96 | 0.38 | 0.52 |

## Kandidatenverfahren

| Verfahren | Kandidaten | funktional | Optimierungsziel erfüllt | als Lösung gewählt |
|---|---|---|---|---|
| reference | 474 | 474 | 158 | 218 |
| identity padding (H^2) | 474 | 474 | 135 | 0 |
| qiskit_level1 | 455 | 455 | 192 | 3 |
| single_qubit_resynthesis | 447 | 447 | 197 | 35 |
| alternative_decomposition_0 | 427 | 427 | 67 | 0 |
| alternative_decomposition_1 | 422 | 422 | 67 | 0 |
| depth_scheduling | 410 | 410 | 140 | 22 |
| negative:truncated_circuit | 326 | 0 | 0 | 0 |
| negative:missing_gate | 282 | 0 | 0 | 0 |
| negative:wrong_phase_sign | 281 | 0 | 0 | 0 |
| phase_polynomial_folding | 270 | 270 | 137 | 29 |
| negative:reversed_cnot | 247 | 0 | 0 | 0 |
| combined_fixed_point | 240 | 240 | 82 | 110 |
| qiskit_level3 | 237 | 237 | 113 | 2 |
| negative:missing_entangler | 206 | 0 | 0 | 0 |
| commutation_cancel_merge | 189 | 189 | 118 | 19 |
| initial_state_phase | 158 | 158 | 0 | 0 |
| unoptimized_original | 158 | 158 | 0 | 0 |
| clifford_tableau_full | 97 | 97 | 16 | 14 |
| hadamard_templates | 44 | 44 | 7 | 2 |
| clifford_tableau_greedy | 33 | 33 | 5 | 12 |
| negative:incomplete_uncompute | 31 | 0 | 0 | 0 |
| cnot_block_gf2 | 30 | 30 | 14 | 8 |

## Optimierung (Generator-Referenz gegen Original)

- Aufgaben: 158
- Mittlere Gate-Reduktion: 32.4%
- Mittlere Tiefen-Reduktion: 37.3%

## Splits

- Aufgaben je Split: {'train': 355, 'test': 63, 'validation': 56}
- Abstammungsschlüssel in mehr als einem Split: 0
