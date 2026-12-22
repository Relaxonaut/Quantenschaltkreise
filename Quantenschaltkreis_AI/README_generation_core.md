# `generation_core.py` – Version 1.0.2

Dieses Modul enthält den wissenschaftlichen Aufgabengenerator für die drei
Aufgabentypen des Projekts. Es passt direkt zu `ContinuousGenerator` aus der
bestehenden Pipeline.

```python
from generation_core import TASK_GENERATORS

continuous = ContinuousGenerator(
    task_generators=TASK_GENERATORS,
    store=store,
    evaluation_pipeline=evaluation_pipeline,
)
```

Jede Generatorfunktion hat die vereinbarte Signatur

```python
def generate_state_preparation_case(rng, difficulty): ...
def generate_gate_synthesis_case(rng, difficulty): ...
def generate_circuit_optimization_case(rng, difficulty): ...
```

und liefert `{"task": ..., "reference_candidate": ...}`. Die Referenzlösung
wird getrennt gehalten und nicht in den Modellprompt aufgenommen.

## Vollständige Aufgabenfamilien

### State Preparation

- Produktzustände mit Zuständen aus der Clifford- und T-Basis.
- GHZ-Zustände mit Stern- und Kettenstruktur.
- Graphen- und Clusterzustände mit Pfad-, Zyklus- und dünn besetzten zufälligen Graphen.
- Mehrschichtige, verschränkte Clifford+T-Zustände.
- Fourier-Zustände aus einer korrekt little-endian aufgebauten nearest-neighbour-trunkierten QFT.
- Grover-Suchzustände nach einer Phasenoracle und Diffusoriteration.
- Approximative Phasenschätzungszustände für den Eigenzustand `|1>` des S-Gates; die inverse QFT ist bei mehr als zwei Zählqubits nearest-neighbour-trunkiert.
- Superpositionen aus reversibler modularer Addition.

### Gate Synthesis

- Einzelne erlaubte Ein- und Zwei-Qubit-Gates.
- Mehrschichtige Clifford+T-Operationen.
- Reversible Netzwerke aus exakt zerlegten Toffoli- und Fredkin-Operationen.
- Multi-Controlled-X mit sauberen Ancillas, die vollständig zurückgesetzt werden.
- Reversibler modularer Ripple-Carry-Addierer.
- Nearest-neighbour-trunkierte QFT.
- Grover-Iterationsoperator aus Phasenoracle und Diffusor.
- Approximative Phasenschätzungsoperationen; bei mehr als zwei Zählqubits wird die inverse QFT nearest-neighbour-trunkiert.

### Circuit Optimization

- Scheduling kommutierender CZ-Gates in Pfad-Graphenzuständen.
- Scheduling kommutierender kontrollierter-S-Phasenoperationen.
- GF(2)-Resynthese linear reversibler CNOT-Netzwerke durch Gauß-Elimination.
- Compilerbasierte Resynthese echter algorithmischer Schaltkreise aus Clifford+T,
  approximativer QFT, Grover-Oracle/Diffusor, approximativer Phasenschätzung und
  reversibler Ripple-Carry-Arithmetik. Verglichen werden Qiskit-Compilerpfade
  mit Optimierungslevel 0 und 3; nur nachgewiesene Äquivalenz und eine strikte
  Verbesserung von Gate-Anzahl oder Tiefe werden akzeptiert.
- Eine zusätzliche Qiskit-Compilerverfeinerung wird nur übernommen, wenn die
  Operation äquivalent bleibt und das angegebene Primärziel strikt verbessert.

Die Optimierungsaufgaben basieren auf algorithmischen Strukturen und
mathematisch äquivalenten Synthesewegen. Das Einfügen künstlicher Identitäten
ist keine Aufgabenquelle dieses Generators.

## Keine künstlichen Größenlimits

Im Generator existiert keine fest codierte maximale logische Qubit-Zahl, keine
feste maximale Circuit-Tiefe und keine feste Anzahl von Syntheseversuchen.
Die Größenverteilung `easy` / `medium` / `hard` ändert die Auswahlverteilung,
nicht einen festgelegten Qubit-Bereich. Alle Aufgabenfamilien können in jeder
Schwierigkeitsstufe ausgewählt werden.

Die einzige Größenbegrenzung kommt zur Laufzeit aus
`simulation_resources.check_simulation_resources()`. Der Generator verwendet
den im Ressourcenmodul konfigurierten Safety-Factor und reserviert drei
gleichzeitig benötigte Simulations-/Serialisierungsobjekte. Das ist notwendig,
weil Schema 1.0 Zielzustände als dichte Statevectors und Zieloperationen als
dichte Matrizen speichert. Deren Speicherbedarf wächst exponentiell. Eine vom
Ressourcenprüfer abgelehnte Instanz wird als Ressourcenproblem behandelt, nicht
als mathematisch falsche Lösung.

Die dichten Zieloperatoren können außerdem sehr lange Modellprompts ergeben.
Das aktuelle `TrainingInterface` besitzt bewusst keine Tokenizer- oder
Modellkontextlogik; die endgültige Tokenlängenprüfung bleibt daher Aufgabe des
Modell-/Trainingscodes. Eine kompakte symbolische Operatorrepräsentation würde
eine Erweiterung des Task-Schemas und des `TrainingInterface` erfordern.

## QFT-Hinweis

Die erlaubte Gate-Basis enthält keine beliebigen kontrollierten
Phasenrotationen. Die QFT-Familie verwendet deshalb ausdrücklich eine
nearest-neighbour-trunkierte QFT mit exakt darstellbaren kontrollierten-S-
Rotationen. Für zwei Qubits ist diese QFT exakt; bei mehr Qubits werden die
weiter entfernten kontrollierten Rotationen ausgelassen. Die inverse Version
ist der exakte adjungierte Schaltkreis dieser Trunkierung.

## Ancillas und Gate-Basis

- Logische Qubits stehen im Kandidaten vor den Ancillas.
- Verwendete Ancillas sind sauber und werden uncomputed.
- Ausschließlich `h`, `x`, `y`, `z`, `s`, `t`, `tdg`, `cx`, `cz` werden ausgegeben.
- Keine Messungen, klassischen Bits oder dirty Ancillas.

## Dateien installieren

Die Dateien neben die vorhandenen Projektmodule kopieren:

- `generation_core.py`
- `test_generation_core.py`
- `README_generation_core.md`

Keine vorhandenen Projektdateien ersetzen. Insbesondere bleiben
`evaluator.py`, `training_interface.py`, `simulator.py`,
`simulation_resources.py`, `dataset_schema.py`, `model.py` und die
Trainingsskripte unverändert.

## Tests

```powershell
python -m unittest -v test_generation_core
python -m unittest -v test_training_interface test_simulator_noise test_simulation_resources test_dataset_schema test_generation test_generation_core
```

Die neuen Tests prüfen die echte QFT-Matrix für zwei Qubits, die approximative QPE-Phase,
Toffoli/Fredkin, sauberes Ancilla-Uncomputing, den modularen Addierer, beide
Phasennetzwerk-Optimierer, GF(2)-Resynthese, Task-Schema und den vollständigen
Evaluator-/Simulatorpfad.

## GPU und Laufzeit

Der Generator nutzt Qiskit und NumPy entsprechend den bestehenden CPU-Pfaden.
Er behauptet keine automatische GPU-Beschleunigung. Die GPU wird separat mit
repräsentativen Aufgaben gegen CPU-Ausführung profiliert; eine GPU-Implementierung
wird nur eingesetzt, wenn sie messbar schneller und numerisch korrekt ist.
ROCm und PyTorch bleiben unverändert.
