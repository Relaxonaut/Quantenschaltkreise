# Datenvertrag der Quantenschaltkreis-Trainingspipeline

## Geltungsbereich

Diese Dateien ergänzen `training_interface.py`, `dataset_schema.py`, `simulator.py` und `evaluator.py`. Sie ersetzen keine dieser Dateien. `evaluator.py`, `model.py` und Trainingsskripte werden nicht verändert.

`generation_core.py` bleibt das gemeinsam entwickelte wissenschaftliche Modul und ist absichtlich noch nicht enthalten.

## Kanonische Task-Struktur

Jede Aufgabe entspricht `training_interface.validate_task()` und trägt zusätzlich in `metadata`:

```json
{
  "family_id": "state_ghz",
  "split_group_id": "state_ghz_0001"
}
```

Die vollständige Task enthält `schema_version`, `task_id`, `task_type`, `description`, `logical_num_qubits`, `constraints`, `input` und `metadata`. Der Modellprompt wird ausschließlich über `TrainingInterface.build_prompt()` erstellt; IDs und Metadaten bleiben intern.

## Kandidatenfluss

`candidate_factory.py` liefert `CandidateProposal(raw_output, source, variant_name)`. Der Referenzkandidat kommt zuerst. Transformationen tauschen ausschließlich benachbarte Gates mit disjunkten Qubit-Mengen oder fügen eine mathematisch exakte Identität ein. Identitätseinfügungen sind Zusatz-/Negativbeispiele und dürfen keine Hauptquelle der Optimierungsaufgaben werden.

`evaluation_pipeline.py` führt die Stufen Parse → Validierung → ideale Evaluation → optionale Rauschprofile aus. Die Kandidatenrecords entsprechen exakt dem vorhandenen `dataset_schema.validate_candidate()`.

## Ressourcenabbrüche in Schema 1.0

Das vorhandene Schema kennt in `candidate.processing.status` keinen separaten `resource_limit_exceeded`-Wert. Ein Kandidat, der syntaktisch und strukturell validiert ist, aber wegen des Simulationsbudgets nicht bewertet werden konnte, wird deshalb mit `processing.status="validated"` und `evaluation=null` gespeichert. `metadata.evaluation_outcome.status` enthält `resource_limit_exceeded`, die Fehlermeldung und den Ressourcenbericht. Das ist ausdrücklich **keine** Aussage über funktionale Korrektheit.

Evaluator-Ausnahmen werden als `processing.status="evaluation_error"` gespeichert. Normale Evaluationsergebnisse – auch funktional falsche Ergebnisse – erhalten `processing.status="evaluated"` und die Messwerte unter `evaluation.ideal`.

## Robustheit

Jedes konfigurierte Rauschprofil wird unabhängig ausgewertet. Für abgeschlossene Profile werden Rauschparameter und Robustheitsmetriken gespeichert. Nicht abgeschlossene Profile stehen als `status="error"` samt konkreter Begründung im Datensatz. Bei gar nicht konfigurierter Robustheitsbewertung bleibt `robustness.status="not_evaluated"`.

## Splits und Leckageschutz

`DatasetStore` weist jede `split_group_id` deterministisch genau einem Split zu. Grundlage ist SHA-256 aus `seed` und `split_group_id`. Alle Aufgaben derselben Gruppe erben denselben Split. Eine `split_group_id` darf nur zu einer `family_id` gehören.

## Präferenzen

Präferenzpaare werden nur aus denselben Aufgaben gebildet. Korrektheit und Gültigkeit haben Vorrang. Bei Effizienz werden nur ein striktes Pareto-Dominanzverhältnis (State-/Gate-Synthesis) oder das deklarierte Primärziel (Circuit Optimization) verwendet. Robustheitspräferenzen verlangen gemeinsame Rauschprofile und keine Verschlechterung der verglichenen Effizienzmetriken. Bei Zielkonflikten wird kein Paar erzeugt.

## Export

`DatasetExporter` erzeugt bewusst generische JSONL-Formate:

- SFT: `task_id`, `task_type`, `split`, `messages`, `completion`
- Preference: `preference_pair_id`, `task_id`, `task_type`, `split`, `preference_type`, `messages`, `chosen`, `rejected`, `comparison`

Tokenisierung, Chat-Template, Modellformat und Trainingslogik bleiben in den Trainingsskripten.

## Einbindung

Die Generatorfunktionen aus `generation_core.py` werden später als Mapping an `ContinuousGenerator` übergeben:

```python
{
    "state_preparation": generate_state_preparation_case,
    "gate_synthesis": generate_gate_synthesis_case,
    "circuit_optimization": generate_circuit_optimization_case,
}
```

Jede Funktion erhält `(rng, difficulty)` und gibt `{"task": ..., "reference_candidate": ...}` zurück.
