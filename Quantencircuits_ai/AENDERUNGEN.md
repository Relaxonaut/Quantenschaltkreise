# Änderungen an der Datengenerierung

## Start
    python -m pytest -q                      # braucht pytest, qiskit, numpy
    python run_generation.py --out daten_v2 --max-tasks 100
    python diversity_report.py daten_v2
    python gpu_benchmark.py                  # in der ROCm-Umgebung mit torch und qiskit

Derselbe `--out`-Ordner mit demselben `--seed` setzt einen Lauf fort. Strg+C ist erlaubt.
Für den neuen Split-Schutz mit einem leeren Ordner beginnen.

## Dateien
Geändert: generation_core.py, candidate_factory.py, continuous_generator.py, dataset_store.py
Neu: open_generator.py, resynthesis.py, circuit_ops.py, leakage.py, run_generation.py,
diversity_report.py, gpu_benchmark.py, test_open_generation.py
Alle übrigen Dateien (auch evaluator.py und das Datenschema) sind unverändert.

## Budgets (alle abschaltbar, keine festen Qubit-Grenzen im Code)
| Option | Standard | Wirkung |
|---|---|---|
| --record-budget-kib | 128 | Größe von dichtem Ziel bzw. Schaltung je Aufgabe |
| --verify-budget-mib | 4 | Operatorgröße und Schaltungslänge je Verifikation |
| Speicherbudget (simulation_resources.py) | 2 GiB | unverändert |

`0` schaltet ein Budget ab; einzelne Aufgaben können dann Minuten bis Stunden dauern.

## Grenzen
- Benchmark-Filter erkennt gleiche Funktion, gleichen Zustand und umbenannte Referenzschaltungen,
  aber nicht jede Qubit-Permutation eines Benchmark-Ziels.
- max_seconds wird zwischen Aufgaben geprüft, nicht innerhalb einer Aufgabe.
- DatasetStore hält alle Datensätze im RAM, splits.json wird je neuer Gruppe komplett neu
  geschrieben. Bei sehr großen Datensätzen besser auf mehrere Ordner verteilen; dann gilt der
  Leakage-Schutz aber nur innerhalb eines Ordners.
- pipeline_contract_step3.md beschreibt noch den alten Stand (zufällige split_group_id).

## Hinweise zu evaluator.py (nicht geändert)
- Die Schwelle 0.999 kann bei großen Registern falsche Schaltungen akzeptieren.
- Rausch-Bewertung für State Preparation mit Ancillas: laut Codelektüre passen die
  Dimensionen nicht zusammen (nicht gezielt getestet).
