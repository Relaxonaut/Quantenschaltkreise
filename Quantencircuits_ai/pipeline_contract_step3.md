# Datenvertrag – `generation_core.py` 1.0.2

## Rückgabe und Modellgrenze

Alle Generatoren liefern:

```python
{
    "task": { ... },
    "reference_candidate": {
        "circuit_num_qubits": 3,
        "gates": [ ... ]
    }
}
```

Die Referenzlösung ist kein Teil der Task und darf nicht in den Modellprompt
übernommen werden. Modellprompts werden weiterhin über
`TrainingInterface.build_prompt()` erstellt.

## Gemeinsames Task-Schema

`schema_version="1.0"`; die drei `task_type`-Werte bleiben
`state_preparation`, `gate_synthesis` und `circuit_optimization`.
Jede Task hat `task_id`, `description`, `logical_num_qubits`, `constraints`,
`input` und `metadata`. `metadata` enthält mindestens `family_id` und einen
eigenständigen `split_group_id`.

- `state_preparation`: `input.type="target_state"`; Statevector in
  `complex_pairs`, Qiskit little-endian.
- `gate_synthesis`: `input.type="target_operator"`; unitäre Matrix in
  `complex_pairs`, Qiskit little-endian.
- `circuit_optimization`: `input.type="original_circuit"`; ursprünglicher
  Kandidat plus `optimization_target` mit Primär-/Sekundärmetrik und
  `require_improvement=true`.

## Größen und Ressourcen

Es gibt keine hardcodierte maximale Qubit-Zahl, Tiefe oder feste
Syntheseversuchszahl. `easy`, `medium` und `hard` verändern die Verteilung der
Stichproben. Die maximale zulässige Größe einer konkreten Darstellung wird
zur Laufzeit durch den Ressourcenprüfer bestimmt. Der Generator verwendet
einen im Ressourcenmodul konfigurierten Safety-Factor und reserviert drei gleichzeitig
benötigte Simulations-, Matrix- und `complex_pairs`-Serialisierungsobjekte.

Die dichten Statevector- und Operatorrepräsentationen wachsen exponentiell.
Ressourcenlimits sind deshalb reale Grenzen der aktuellen Simulation und des
Schemas. Sie werden nicht in einen mathematischen Funktionsfehler umgedeutet.
Die Prompt-Tokenlänge muss im Modell-/Trainingscode geprüft werden, da das
TrainingInterface absichtlich kein Modell oder Tokenizer importiert.

## Gate- und Ancilla-Vertrag

Erlaubt: `h`, `x`, `y`, `z`, `s`, `t`, `tdg`, `cx`, `cz`. Logische Qubits
stehen vor sauberen Ancillas. Alle verwendeten Ancillas müssen am Ende auf
`|0>` zurückkehren. Messungen und klassische Bits werden nicht erzeugt.

## Aufgabenfamilien

- State Preparation: Produkt-, GHZ-, Graph-/Cluster-, Clifford+T-,
  approximative QFT-, Grover-, approximative Phasenschätzungs- und reversible
  Additionszustände.
- Gate Synthesis: primitive Gates, Clifford+T-Netzwerke, Toffoli/Fredkin,
  Multi-Controlled-X, modularer Ripple-Carry-Addierer, approximative QFT,
  Grover-Iteration und approximative Phasenschätzung.
- Circuit Optimization: CZ-Pfad-Scheduling, kontrollierte-S-Phasennetzwerk-
  Scheduling, GF(2)-Resynthese und compilerbasierte Resynthese von Clifford+T-,
  QFT-, Grover-, Phasenschätzungs- und Ripple-Carry-Arithmetikschaltungen.
  Compileroptimierung wird nur bei nachgewiesener Äquivalenz und strikt
  besserem Primärziel übernommen.

Der Generator nimmt keine GPU-Beschleunigung von Qiskit an. CPU- und GPU-Pfade
werden separat profiliert; ROCm und PyTorch bleiben unangetastet.

## Geschützte Module

Der Generator verändert weder `evaluator.py` noch `training_interface.py`,
`simulator.py`, `simulation_resources.py`, `dataset_schema.py`, `model.py`
oder Trainingsskripte.
