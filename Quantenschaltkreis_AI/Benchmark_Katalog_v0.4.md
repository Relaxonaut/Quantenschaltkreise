# Benchmark-Katalog v0.4 – modulare Quantenschaltkreis-Bausteine

## Zweck

Das Benchmark-System prüft nicht, ob ein LLM hunderte oder tausende Qubits in einem einzigen Schritt erzeugen kann. Es prüft, ob das Modell kleinere, wiederverwendbare Quantenbausteine korrekt synthetisieren, optimieren und später zusammensetzen kann.

Der Katalog trennt ausführbare Aufgaben von späteren Erweiterungen und bewusst unrealistischen Zielsetzungen.

## Status-System

| Status | Bedeutung | Verwendung |
|---|---|---|
| `sanity` | Einfache Kontrollaufgabe | Regressionstest; zählt nicht als Forschungsergebnis |
| `core` | Realistische Hauptaufgabe | Kern-Evaluation |
| `stretch` | Anspruchsvoll, aber als Kleinbaustein plausibel | Separat auswerten; nicht mit Core vermischen |
| `future_extension` | Benötigt Evaluator-Funktionen, die noch fehlen | Nicht im aktuellen Lauf verwenden |
| `unrealistic_current_scope` | Außerhalb des aktuellen Projektumfangs | Nur als dokumentierte Scope-Grenze führen |

`get_public_benchmarks()` liefert standardmäßig nur `sanity`, `core` und `stretch`.
`get_benchmark_catalog()` enthält zusätzlich alle zurückgestellten und unrealistischen Aufgaben.
Die unrealistischen Einträge dürfen nicht versehentlich als Trainings- oder Testaufgaben ausgeführt werden.

## Gate-Satz

Die ausführbaren unitären Benchmarks verwenden:

- H, X, Y, Z
- S, T, T† (`tdg` in Qiskit)
- CNOT (`cx`), CZ (`cz`)

T† wurde aufgenommen, weil die exakte Clifford+T-Toffoli-Zerlegung T† benötigt.

## Gemeinsame Qubit-Konvention

- `logical_num_qubits`: Zahl der Qubits der eigentlichen Aufgabenoperation.
- `circuit_num_qubits`: Zahl aller Qubits im Kandidaten.
- `ancilla_count`: `circuit_num_qubits - logical_num_qubits`.
- Logische Qubits liegen in `q0 ... q[n-1]`.
- Ancillas liegen danach.
- Ancillas starten in |0> und müssen bei diesen unitären Building-Block-Benchmarks in |0> zurückkehren.
- `max_ancilla_qubits` ist ein Ressourcenlimit, keine vorgeschriebene Anzahl.

Qiskit verwendet Little Endian: `q0` ist das niederwertigste Bit des Basisindex. Alle Zielzustände, Matrizen und Wahrheitstabellen im Katalog nennen diese Konvention ausdrücklich.

## Ausführbare Benchmarks

### A. Kontroll- und Entwicklungsaufgaben

| ID | Typ | Logische Qubits | Status | Zweck |
|---|---|---:|---|---|
| `ghz_state_2q_sanity` | State preparation | 2 | sanity | Kleine Regression für Zustandspräparation |
| `ghz_state_3q_sanity` | State preparation | 3 | sanity | GHZ-Grundfall |

Diese Aufgaben prüfen den Evaluator, zählen aber nicht als anspruchsvolle Forschungsleistung.

### B. Haupt-Benchmarks – State Preparation

| ID | Logische Qubits | Status | Relevanz |
|---|---:|---|---|
| `ghz_state_4q` | 4 | core | Größerer GHZ-Baustein |
| `ghz_state_5q` | 5 | core | Skalierung der GHZ-Struktur |
| `linear_cluster_state_4q` | 4 | core | Graph-/Clusterzustand mit linearer Kopplung |
| `linear_cluster_state_5q` | 5 | core | Skalierung des Cluster-Bausteins |

### C. Haupt-Benchmarks – Gate Synthesis

| ID | Logische Qubits | Status | Relevanz |
|---|---:|---|---|
| `toffoli_synthesis_3q` | 3 | core | Reversible Logik; Toffoli wird aus dem erlaubten Gate-Satz aufgebaut |
| `grover_diffuser_2q` | 2 | core | Kleine Amplitudenverstärkungs-Komponente |
| `grover_diffuser_3q` | 3 | core | Mehr kontrollierte Phasenstruktur |
| `qft_synthesis_3q` | 3 | core | QFT-Baustein mit kontrollierten Phasen |
| `fredkin_synthesis_3q` | 3 | stretch | Controlled-SWAP; Grundlage für SWAP-Test |
| `qft_synthesis_4q` | 4 | stretch | Skalierung des QFT-Bausteins |
| `grover_diffuser_4q` | 4 | stretch | Größerer Multi-Controlled-Phase-Baustein |
| `reversible_full_adder_4q` | 4 | stretch | Reversible arithmetische Operation |
| `multi_controlled_z_4q` | 4 | stretch | Mehrfach kontrollierte Phase |

Der Vier-Qubit-Volladdierer ist ausdrücklich als reversible In-place-Operation definiert:

- q0 = a, bleibt erhalten.
- q1 = b, bleibt erhalten.
- q2 = cin, wird mit `a XOR b XOR cin` überschrieben.
- q3 = carry accumulator, wird mit `majority(a,b,cin)` XOR-verknüpft.

Das ist eine Bijektion auf allen 16 Basiszuständen und damit eine gültige unitäre Zieloperation. Für q3=0 steht q3 nach der Operation für den Carry-out.

### D. Haupt-Benchmarks – Circuit Optimization

| ID | Logische Qubits | Status | Relevanz |
|---|---:|---|---|
| `entangling_layer_optimization_4q` | 4 | core | Optimierung eines zusammengesetzten Entanglement-Layers |
| `toffoli_block_optimization_3q` | 3 | core | Optimierung eines Toffoli-Bausteins mit eingefügten Identitätsfolgen |

Bei Optimierungsaufgaben sieht das LLM den Eingabeschaltkreis. Es bekommt keine fertige optimierte Lösung. Der Evaluator vergleicht den Kandidaten mit der ursprünglichen Operation.

## Zurückgestellte, aber interessante Aufgaben

Diese Aufgaben sollen ausdrücklich im Projektkatalog bleiben. Sie sind jedoch nicht mit dem aktuellen unitären Evaluator ausführbar.

| ID | Qubits | Status | Warum zurückgestellt? |
|---|---:|---|---|
| `swap_test_3q` | 3 | future_extension | Benötigt Messverteilung und klassische Auswertung; Controlled-SWAP wird separat als Fredkin-Benchmark geprüft |
| `bit_flip_syndrome_5q` | 5 | future_extension | Benötigt Ancilla-Messungen, Syndrome-Auswertung und Rauschmodell |
| `phase_flip_syndrome_5q` | 5 | future_extension | Benötigt Messungen und Fehlerkanäle |
| `magic_state_distillation_15_to_1` | 15 | future_extension | Benötigt verrauschte Eingabezustände und Protokollbewertung mit Syndrom-/Akzeptanzlogik oder kohärenter Rückkopplung |

15-to-1-Destillation ist nicht allein wegen der 15 Qubits zurückgestellt. Der Hauptunterschied zum aktuellen Evaluator ist, dass dieser ideale reine Zustände und unitäre Operationen bewertet, während die Destillation die Güte verrauschter Zustände und Protokollerfolg bewerten muss.

## Bewusst unrealistische Aufgaben für den aktuellen Umfang

| ID | Qubits | Status | Begründung |
|---|---:|---|---|
| `surface_code_patch_1000q` | ca. 1000 | unrealistic_current_scope | Wiederholte Syndrome-Zyklen, 2D-Topologie, Noise und Decoder fehlen; vollständige Statevector-Simulation ist ungeeignet |
| `shor_full_algorithm_500q` | ca. 500 | unrealistic_current_scope | Vollständige modulare Exponentiation und fehlertolerante Ausführung sind weit über dem aktuellen Modell- und Evaluatorumfang |
| `large_algorithm_1000q_end_to_end` | 1000 | unrealistic_current_scope | Statevector hätte 2^1000 Amplituden; nicht praktikabel im aktuellen Ansatz |

Diese Aufgaben sind Scope-Grenzen, keine Ziele für das aktuelle Training.

## Datenfluss und Schutz der Referenzdaten

`get_public_benchmarks()` enthält ausschließlich die Aufgaben, die das LLM sehen darf:

- State preparation: Zielzustand ist Teil der Aufgabenstellung.
- Gate synthesis: Zielmatrix bzw. Wahrheitstabelle ist Teil der Aufgabenstellung.
- Circuit optimization: Eingabeschaltkreis ist Teil der Aufgabenstellung.

`get_evaluation_data()` enthält die privaten Qiskit-Objekte für den Evaluator:

- Ziel-Statevector.
- Ziel-Operator.
- Originalschaltkreis für Optimierungsaufgaben.
- Referenzschaltkreise zur internen Validierung.

Private Daten dürfen niemals in den Prompt oder das Tool-Ergebnis für das LLM kopiert werden. Insbesondere wird bei Gate synthesis kein Referenzschaltkreis ausgegeben und bei Optimization keine fertige optimierte Referenzlösung.

## Empfohlener Ablauf

1. `python test_benchmarks_v0_4.py` ausführen.
2. Die `sanity`-Aufgaben als Regressionstests verwenden.
3. Die `core`-Aufgaben als erste Haupt-Evaluation verwenden.
4. `stretch` separat auswerten und Ergebnisse nicht mit Core vermischen.
5. `future_extension` erst nach Implementierung messungs-/rauschfähiger Evaluation aktivieren.
6. `unrealistic_current_scope` nur dokumentieren.

## Fachliche Referenzpunkte

- Die QFT wird mit Hadamard-Gates, kontrollierten Phasenoperationen und einer optionalen Bit-Reversal-SWAP-Schicht aufgebaut. Siehe die [IBM Quantum QFT-Dokumentation](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.QFT) und die [IBM Quantum-Erklärung kontrollierter Phasen](https://qiskit.qotlabs.org/learning/courses/fundamentals-of-quantum-algorithms/phase-estimation-and-factoring/phase-estimation-procedure).
- Eine übliche ancilla-freie Clifford+T-Toffoli-Zerlegung umfasst 6 CNOT, 7 T/T† und 2 H-Gates.
- 15-to-1-Magic-State-Destillation basiert auf dem [[15,1,3]]-Code. Neben klassischen Syndrome-/Akzeptanzvarianten gibt es auch kohärente, messungsfreie Rückkopplungsvarianten; deshalb ist der Eintrag als spätere Protokollerweiterung und nicht als grundsätzlich unmöglich markiert.

## Wichtige Einschränkung

Die Benchmarks sind derzeit eine kuratierte Start-Suite, kein statistisch ausreichender Testdatensatz. Für die spätere wissenschaftliche Evaluation müssen zusätzliche Varianten mit verschiedenen Seeds, Topologien, Gate-Reihenfolgen und Schwierigkeitsgraden erzeugt werden. Training, Validation und abschließender Test müssen getrennt bleiben.
