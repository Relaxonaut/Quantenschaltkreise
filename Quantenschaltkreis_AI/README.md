# Quantenschaltkreis-AI: Pipeline-Infrastruktur (Schritt 2)

Enthaltene neue Module:

- `candidate_factory.py`
- `evaluation_pipeline.py`
- `dataset_store.py`
- `preference_builder.py`
- `continuous_generator.py`
- `dataset_export.py`
- `dataset_report.py`
- `test_generation.py`
- `pipeline_contract.md`

Die Module setzen voraus, dass die bestehenden Dateien `training_interface.py`, `dataset_schema.py`, `evaluator.py`, `simulator.py` und `simulation_resources.py` im selben Projektimportpfad liegen.

`generation_core.py` wird absichtlich nicht vorweggenommen: Das ist der wissenschaftliche Teil, den wir gemeinsam entwickeln.

## Installation

Alle neuen `.py`-Dateien in den Ordner `Quantenschaltkreis_AI` kopieren. Keine bestehenden Dateien ersetzen. `pipeline_contract.md` kann bei den Obsidian-/Projektunterlagen liegen.

## Test

Im PyCharm-Terminal mit dem Projekt-`.venv`:

```powershell
python -m unittest -v test_generation
```

Danach können wir `generation_core.py` gemeinsam erstellen und die Generatorfunktionen in `ContinuousGenerator` einhängen.
