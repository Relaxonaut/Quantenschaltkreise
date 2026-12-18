"""Schemas and lightweight dataset utilities for the quantum-circuit LLM project.

This module deliberately does not import Qiskit, a model, a benchmark catalogue,
or any training algorithm. Task validation is delegated to the project's
model-facing task schema in ``training_interface.py`` so both modules use the
same task definition.
"""

from __future__ import annotations

import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from training_interface import (
    ALLOWED_GATE_NAMES,
    CandidateFormatError,
    GATE_ARITY,
    TaskFormatError,
    TrainingInterface,
    validate_task as validate_model_task,
)

SCHEMA_VERSION = "1.0"
SPLIT_NAMES = {"train", "validation", "test"}
PREFERENCE_TYPES = {
    "correctness",
    "validity",
    "efficiency",
    "robustness",
    "multi_objective",
}
CANDIDATE_SOURCE_TYPES = {
    "algorithmic_generator",
    "transformation",
    "model",
    "reference",
    "manual",
    "imported",
}
CANDIDATE_PROCESSING_STATUSES = {
    "received",
    "parse_error",
    "validation_error",
    "validated",
    "evaluated",
    "evaluation_error",
}


class DatasetSchemaError(ValueError):
    """Base exception for invalid dataset records or relationships."""


class DuplicateRecordError(DatasetSchemaError):
    """Raised when a dataset contains a duplicate record ID."""


class DatasetRelationshipError(DatasetSchemaError):
    """Raised when records refer to missing or inconsistent records."""


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise DatasetSchemaError(f"{label} muss ein JSON-Objekt sein.")
    return value


def _string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DatasetSchemaError(f"{label} muss eine nichtleere Zeichenkette sein.")
    return value


def _bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise DatasetSchemaError(f"{label} muss boolesch sein.")
    return value


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DatasetSchemaError(f"{label} muss eine Zahl sein.")
    result = float(value)
    if result != result or result in (float("inf"), float("-inf")):
        raise DatasetSchemaError(f"{label} muss endlich sein.")
    return result


def _check_keys(
    obj: Mapping[str, Any],
    *,
    required: set[str],
    optional: set[str],
    label: str,
) -> None:
    missing = required - set(obj)
    unexpected = set(obj) - required - optional
    if missing:
        raise DatasetSchemaError(
            f"{label}: Pflichtfelder fehlen: {', '.join(sorted(missing))}."
        )
    if unexpected:
        raise DatasetSchemaError(
            f"{label}: Unbekannte Felder: {', '.join(sorted(unexpected))}."
        )


def _check_schema_version(obj: Mapping[str, Any], label: str) -> None:
    if obj.get("schema_version") != SCHEMA_VERSION:
        raise DatasetSchemaError(
            f"{label}.schema_version muss {SCHEMA_VERSION!r} sein."
        )


def _json_object(value: Any, label: str) -> dict[str, Any]:
    obj = _mapping(value, label)
    # Ensure it is JSON-compatible and detach it from caller-owned objects.
    try:
        encoded = json.dumps(obj, ensure_ascii=False, allow_nan=False)
        decoded = json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise DatasetSchemaError(f"{label} enthält keine gültigen JSON-Daten: {exc}") from exc
    return decoded


def validate_task_record(task: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a task using training_interface's schema plus dataset grouping.

    ``family_id`` and ``split_group_id`` are required in metadata for dataset
    tasks. The split itself is stored only in splits.json, never in the task.
    """
    try:
        normalized = validate_model_task(task)
    except (TaskFormatError, CandidateFormatError) as exc:
        raise DatasetSchemaError(f"Ungültige Task-Datei: {exc}") from exc

    metadata = _mapping(normalized.get("metadata", {}), "task.metadata")
    _string(metadata.get("family_id"), "task.metadata.family_id")
    _string(metadata.get("split_group_id"), "task.metadata.split_group_id")
    return normalized


def validate_solution(solution: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a curated solution record that points to a candidate."""
    obj = _mapping(solution, "solution")
    _check_keys(
        obj,
        required={"schema_version", "solution_id", "task_id", "candidate_id", "acceptance"},
        optional={"metadata"},
        label="solution",
    )
    _check_schema_version(obj, "solution")
    result = _json_object(obj, "solution")
    _string(result["solution_id"], "solution.solution_id")
    _string(result["task_id"], "solution.task_id")
    _string(result["candidate_id"], "solution.candidate_id")

    acceptance = _mapping(result["acceptance"], "solution.acceptance")
    _check_keys(
        acceptance,
        required={"verification_status", "functional"},
        optional={"objective_satisfied"},
        label="solution.acceptance",
    )
    if acceptance["verification_status"] != "completed":
        raise DatasetSchemaError("solution.acceptance.verification_status muss 'completed' sein.")
    if _bool(acceptance["functional"], "solution.acceptance.functional") is not True:
        raise DatasetSchemaError("Eine Solution muss funktional korrekt sein.")
    if "objective_satisfied" in acceptance:
        _bool(acceptance["objective_satisfied"], "solution.acceptance.objective_satisfied")

    if "metadata" in result:
        _mapping(result["metadata"], "solution.metadata")
    return result


def _validate_ideal_evaluation(ideal: Any) -> dict[str, Any]:
    obj = _mapping(ideal, "candidate.evaluation.ideal")
    _check_keys(
        obj,
        required={"evaluation_status", "valid", "functional", "metrics", "errors"},
        optional={"optimization"},
        label="candidate.evaluation.ideal",
    )
    result = _json_object(obj, "candidate.evaluation.ideal")
    status = result["evaluation_status"]
    if status not in {"completed", "evaluation_error", "not_evaluated"}:
        raise DatasetSchemaError("Unbekannter ideal.evaluation_status.")

    for field in ("valid", "functional"):
        if result[field] is not None:
            _bool(result[field], f"candidate.evaluation.ideal.{field}")
    if result["metrics"] is not None:
        _mapping(result["metrics"], "candidate.evaluation.ideal.metrics")
    if not isinstance(result["errors"], list) or any(not isinstance(item, str) for item in result["errors"]):
        raise DatasetSchemaError("candidate.evaluation.ideal.errors muss eine Liste von Zeichenketten sein.")
    if status == "completed" and (result["valid"] is None or result["functional"] is None):
        raise DatasetSchemaError("Eine abgeschlossene ideale Bewertung braucht valid und functional.")
    if "optimization" in result:
        optimization = _mapping(result["optimization"], "candidate.evaluation.ideal.optimization")
        if "objective_satisfied" in optimization and optimization["objective_satisfied"] is not None:
            _bool(
                optimization["objective_satisfied"],
                "candidate.evaluation.ideal.optimization.objective_satisfied",
            )
    return result


def _validate_robustness_evaluation(robustness: Any) -> dict[str, Any]:
    obj = _mapping(robustness, "candidate.evaluation.robustness")
    _check_keys(
        obj,
        required={"status", "profiles"},
        optional=set(),
        label="candidate.evaluation.robustness",
    )
    result = _json_object(obj, "candidate.evaluation.robustness")
    if result["status"] not in {"not_evaluated", "completed", "error"}:
        raise DatasetSchemaError("Unbekannter robustness.status.")
    if not isinstance(result["profiles"], list):
        raise DatasetSchemaError("candidate.evaluation.robustness.profiles muss eine Liste sein.")

    profile_ids: set[str] = set()
    completed_profiles = 0
    for index, profile in enumerate(result["profiles"]):
        label = f"candidate.evaluation.robustness.profiles[{index}]"
        item = _mapping(profile, label)
        _check_keys(
            item,
            required={"noise_profile_id", "status", "parameters", "metrics", "errors"},
            optional=set(),
            label=label,
        )
        profile_id = _string(item["noise_profile_id"], f"{label}.noise_profile_id")
        if profile_id in profile_ids:
            raise DatasetSchemaError(f"Doppelte noise_profile_id: {profile_id!r}.")
        profile_ids.add(profile_id)
        if item["status"] not in {"completed", "error"}:
            raise DatasetSchemaError(f"{label}.status muss 'completed' oder 'error' sein.")
        _mapping(item["parameters"], f"{label}.parameters")
        if item["metrics"] is not None:
            _mapping(item["metrics"], f"{label}.metrics")
        if not isinstance(item["errors"], list) or any(not isinstance(error, str) for error in item["errors"]):
            raise DatasetSchemaError(f"{label}.errors muss eine Liste von Zeichenketten sein.")
        if item["status"] == "completed":
            if item["metrics"] is None:
                raise DatasetSchemaError(f"{label}.metrics darf bei completed nicht null sein.")
            completed_profiles += 1

    if result["status"] == "not_evaluated" and result["profiles"]:
        raise DatasetSchemaError("Bei not_evaluated muss profiles leer sein.")
    if result["status"] == "completed" and completed_profiles == 0:
        raise DatasetSchemaError("Bei robustness.status=completed wird mindestens ein fertiges Profil benötigt.")
    if result["status"] == "error" and not result["profiles"]:
        raise DatasetSchemaError("Bei robustness.status=error muss mindestens ein Fehlerprofil vorliegen.")
    return result



def _validate_candidate_circuit_structure(candidate: Any) -> dict[str, Any]:
    """Check generic gate-list structure without knowing a task's constraints."""
    obj = _mapping(candidate, "candidate.parsed_candidate")
    _check_keys(
        obj,
        required={"circuit_num_qubits", "gates"},
        optional=set(),
        label="candidate.parsed_candidate",
    )
    qubit_count = obj["circuit_num_qubits"]
    if isinstance(qubit_count, bool) or not isinstance(qubit_count, int) or qubit_count < 1:
        raise DatasetSchemaError("candidate.parsed_candidate.circuit_num_qubits muss eine positive ganze Zahl sein.")
    gates = obj["gates"]
    if not isinstance(gates, list):
        raise DatasetSchemaError("candidate.parsed_candidate.gates muss eine Liste sein.")
    normalized_gates: list[dict[str, Any]] = []
    for index, raw_gate in enumerate(gates):
        gate = _mapping(raw_gate, f"candidate.parsed_candidate.gates[{index}]")
        _check_keys(gate, required={"gate", "qubits"}, optional=set(), label=f"gate[{index}]")
        name = gate["gate"]
        if not isinstance(name, str) or name.lower() not in ALLOWED_GATE_NAMES:
            raise DatasetSchemaError(f"Gate {index}: unbekanntes oder nicht unterstütztes Gate {name!r}.")
        name = name.lower()
        qubits = gate["qubits"]
        if (
            not isinstance(qubits, list)
            or len(qubits) != GATE_ARITY[name]
            or any(isinstance(q, bool) or not isinstance(q, int) for q in qubits)
        ):
            raise DatasetSchemaError(
                f"Gate {index} ({name}) benötigt {GATE_ARITY[name]} ganzzahlige Qubit-Indizes."
            )
        if len(set(qubits)) != len(qubits):
            raise DatasetSchemaError(f"Gate {index} ({name}) verwendet ein Qubit mehrfach.")
        if any(q < 0 or q >= qubit_count for q in qubits):
            raise DatasetSchemaError(f"Gate {index} ({name}) verwendet einen ungültigen Qubit-Index.")
        normalized_gates.append({"gate": name, "qubits": list(qubits)})
    return {"circuit_num_qubits": qubit_count, "gates": normalized_gates}

def validate_candidate(candidate: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a candidate record, including its raw/parsed processing state."""
    obj = _mapping(candidate, "candidate")
    _check_keys(
        obj,
        required={
            "schema_version", "candidate_id", "task_id", "source",
            "raw_output", "parsed_candidate", "processing", "evaluation",
        },
        optional={"metadata"},
        label="candidate",
    )
    _check_schema_version(obj, "candidate")
    result = _json_object(obj, "candidate")
    _string(result["candidate_id"], "candidate.candidate_id")
    _string(result["task_id"], "candidate.task_id")

    source = _mapping(result["source"], "candidate.source")
    if "type" not in source:
        raise DatasetSchemaError("candidate.source.type fehlt.")
    if source["type"] not in CANDIDATE_SOURCE_TYPES:
        raise DatasetSchemaError(f"Unbekannter candidate.source.type: {source['type']!r}.")
    for key in set(source) - {"type", "model_checkpoint", "generation_id", "generator_version", "notes"}:
        raise DatasetSchemaError(f"Unbekanntes candidate.source-Feld: {key}.")
    for key in ("model_checkpoint", "generation_id", "generator_version", "notes"):
        if key in source:
            _string(source[key], f"candidate.source.{key}")

    raw_output = result["raw_output"]
    if raw_output is not None and not isinstance(raw_output, str):
        raise DatasetSchemaError("candidate.raw_output muss Text oder null sein.")

    processing = _mapping(result["processing"], "candidate.processing")
    _check_keys(
        processing,
        required={"status", "parse_success", "validation_success"},
        optional=set(),
        label="candidate.processing",
    )
    status = processing["status"]
    if status not in CANDIDATE_PROCESSING_STATUSES:
        raise DatasetSchemaError(f"Unbekannter candidate.processing.status: {status!r}.")
    parse_success = processing["parse_success"]
    validation_success = processing["validation_success"]
    if parse_success is not None:
        _bool(parse_success, "candidate.processing.parse_success")
    if validation_success is not None:
        _bool(validation_success, "candidate.processing.validation_success")

    parsed = result["parsed_candidate"]
    if status == "received":
        if parse_success is not None or validation_success is not None or parsed is not None:
            raise DatasetSchemaError("received benötigt parse_success=null, validation_success=null und parsed_candidate=null.")
    elif status == "parse_error":
        if parse_success is not False or validation_success is not None or parsed is not None:
            raise DatasetSchemaError("parse_error benötigt parse_success=false und parsed_candidate=null.")
    elif status == "validation_error":
        if parse_success is not True or validation_success is not False or not isinstance(parsed, Mapping):
            raise DatasetSchemaError("validation_error benötigt geparste JSON-Daten und validation_success=false.")
        # Preserve the parsed object for error analysis, even if its circuit
        # structure is malformed. The task-aware validation is recorded as failed.
    else:
        if parse_success is not True or validation_success is not True or not isinstance(parsed, Mapping):
            raise DatasetSchemaError(f"{status} benötigt parse_success=true, validation_success=true und parsed_candidate.")
        result["parsed_candidate"] = _validate_candidate_circuit_structure(parsed)

    evaluation = result["evaluation"]
    if evaluation is not None:
        eval_obj = _mapping(evaluation, "candidate.evaluation")
        _check_keys(eval_obj, required={"ideal", "robustness"}, optional=set(), label="candidate.evaluation")
        ideal = _validate_ideal_evaluation(eval_obj["ideal"])
        robustness = _validate_robustness_evaluation(eval_obj["robustness"])
        result["evaluation"] = {"ideal": ideal, "robustness": robustness}

    if status == "evaluated":
        if evaluation is None or evaluation["ideal"]["evaluation_status"] != "completed":
            raise DatasetSchemaError("evaluated benötigt eine abgeschlossene ideale Bewertung.")
    elif status == "evaluation_error":
        if evaluation is None or evaluation["ideal"]["evaluation_status"] != "evaluation_error":
            raise DatasetSchemaError("evaluation_error benötigt evaluation.ideal.evaluation_status='evaluation_error'.")
    elif status in {"received", "parse_error", "validation_error", "validated"} and evaluation is not None:
        raise DatasetSchemaError(f"{status} darf noch keine Evaluator-Ergebnisse enthalten.")

    if "metadata" in result:
        _mapping(result["metadata"], "candidate.metadata")
    return result


def validate_preference_pair(pair: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one preference relation; references are checked at bundle level."""
    obj = _mapping(pair, "preference_pair")
    _check_keys(
        obj,
        required={
            "schema_version", "preference_pair_id", "task_id",
            "chosen_candidate_id", "rejected_candidate_id",
            "preference_type", "comparison", "provenance",
        },
        optional=set(),
        label="preference_pair",
    )
    _check_schema_version(obj, "preference_pair")
    result = _json_object(obj, "preference_pair")
    for field in ("preference_pair_id", "task_id", "chosen_candidate_id", "rejected_candidate_id"):
        _string(result[field], f"preference_pair.{field}")
    if result["chosen_candidate_id"] == result["rejected_candidate_id"]:
        raise DatasetSchemaError("chosen_candidate_id und rejected_candidate_id müssen verschieden sein.")
    if result["preference_type"] not in PREFERENCE_TYPES:
        raise DatasetSchemaError(f"Unbekannter preference_type: {result['preference_type']!r}.")

    comparison = _mapping(result["comparison"], "preference_pair.comparison")
    if "reason" not in comparison:
        raise DatasetSchemaError("preference_pair.comparison.reason fehlt.")
    _string(comparison["reason"], "preference_pair.comparison.reason")
    allowed_comparison_fields = {"primary_metric", "chosen_value", "rejected_value", "reason"}
    unexpected = set(comparison) - allowed_comparison_fields
    if unexpected:
        raise DatasetSchemaError(f"Unbekannte comparison-Felder: {', '.join(sorted(unexpected))}.")
    if "primary_metric" in comparison:
        _string(comparison["primary_metric"], "preference_pair.comparison.primary_metric")
    for field in ("chosen_value", "rejected_value"):
        if field in comparison and comparison[field] is not None:
            _number(comparison[field], f"preference_pair.comparison.{field}")

    provenance = _mapping(result["provenance"], "preference_pair.provenance")
    _check_keys(
        provenance,
        required={"method", "policy_version"},
        optional=set(),
        label="preference_pair.provenance",
    )
    _string(provenance["method"], "preference_pair.provenance.method")
    _string(provenance["policy_version"], "preference_pair.provenance.policy_version")
    return result


def validate_split_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the explicit group-to-split mapping stored in splits.json."""
    obj = _mapping(manifest, "split_manifest")
    _check_keys(
        obj,
        required={"schema_version", "strategy", "seed", "assignments"},
        optional=set(),
        label="split_manifest",
    )
    _check_schema_version(obj, "split_manifest")
    result = _json_object(obj, "split_manifest")
    if result["strategy"] != "group_holdout":
        raise DatasetSchemaError("In Version 1.0 wird ausschließlich strategy='group_holdout' unterstützt.")
    seed = result["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise DatasetSchemaError("split_manifest.seed muss eine nichtnegative ganze Zahl sein.")
    assignments = _mapping(result["assignments"], "split_manifest.assignments")
    if not assignments:
        raise DatasetSchemaError("split_manifest.assignments darf nicht leer sein.")
    normalized_assignments: dict[str, str] = {}
    for group_id, split_name in assignments.items():
        _string(group_id, "split_group_id")
        if split_name not in SPLIT_NAMES:
            raise DatasetSchemaError(
                f"Ungültiger Split {split_name!r} für Gruppe {group_id!r}; erlaubt sind {sorted(SPLIT_NAMES)}."
            )
        normalized_assignments[group_id] = split_name
    result["assignments"] = normalized_assignments
    return result


def resolve_task_split(task: Mapping[str, Any], manifest: Mapping[str, Any]) -> str:
    """Return the split assigned to a task's split_group_id."""
    normalized_task = validate_task_record(task)
    normalized_manifest = validate_split_manifest(manifest)
    group_id = normalized_task["metadata"]["split_group_id"]
    try:
        return normalized_manifest["assignments"][group_id]
    except KeyError as exc:
        raise DatasetRelationshipError(
            f"Für split_group_id {group_id!r} gibt es keine Split-Zuordnung."
        ) from exc


def _index_records(
    records: Iterable[Mapping[str, Any]],
    *,
    validator: Callable[[Mapping[str, Any]], dict[str, Any]],
    id_field: str,
    label: str,
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for raw in records:
        record = validator(raw)
        record_id = record[id_field]
        if record_id in indexed:
            raise DuplicateRecordError(f"Doppelte {label}-ID: {record_id!r}.")
        indexed[record_id] = record
    return indexed


def validate_dataset_bundle(
    *,
    tasks: Iterable[Mapping[str, Any]],
    solutions: Iterable[Mapping[str, Any]],
    candidates: Iterable[Mapping[str, Any]],
    preferences: Iterable[Mapping[str, Any]],
    split_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate records and all references between tasks/candidates/solutions/preferences.

    Returns normalized dictionaries indexed by their IDs plus a summary.
    No circuit simulation or Qiskit import is performed here.
    """
    task_index = _index_records(tasks, validator=validate_task_record, id_field="task_id", label="task")
    candidate_index = _index_records(candidates, validator=validate_candidate, id_field="candidate_id", label="candidate")
    solution_index = _index_records(solutions, validator=validate_solution, id_field="solution_id", label="solution")
    preference_index = _index_records(preferences, validator=validate_preference_pair, id_field="preference_pair_id", label="preference_pair")
    manifest = validate_split_manifest(split_manifest)

    # Each split group must belong to exactly one family.
    group_families: dict[str, str] = {}
    for task in task_index.values():
        task_id = task["task_id"]
        metadata = task["metadata"]
        family_id = metadata["family_id"]
        group_id = metadata["split_group_id"]
        previous_family = group_families.setdefault(group_id, family_id)
        if previous_family != family_id:
            raise DatasetRelationshipError(
                f"split_group_id {group_id!r} ist mehreren family_id-Werten zugeordnet."
            )
        if group_id not in manifest["assignments"]:
            raise DatasetRelationshipError(
                f"Task {task_id!r}: split_group_id {group_id!r} fehlt in splits.json."
            )

    interface = TrainingInterface()
    for candidate in candidate_index.values():
        task_id = candidate["task_id"]
        if task_id not in task_index:
            raise DatasetRelationshipError(
                f"Candidate {candidate['candidate_id']!r} verweist auf unbekannte task_id {task_id!r}."
            )
        if candidate["processing"]["validation_success"] is True:
            try:
                interface.validate_candidate(candidate["parsed_candidate"], task_index[task_id])
            except CandidateFormatError as exc:
                raise DatasetRelationshipError(
                    f"Candidate {candidate['candidate_id']!r} verletzt die Vorgaben seiner Task: {exc}"
                ) from exc

    for solution in solution_index.values():
        task_id = solution["task_id"]
        candidate_id = solution["candidate_id"]
        if task_id not in task_index:
            raise DatasetRelationshipError(
                f"Solution {solution['solution_id']!r} verweist auf unbekannte task_id {task_id!r}."
            )
        if candidate_id not in candidate_index:
            raise DatasetRelationshipError(
                f"Solution {solution['solution_id']!r} verweist auf unbekannte candidate_id {candidate_id!r}."
            )
        candidate = candidate_index[candidate_id]
        if candidate["task_id"] != task_id:
            raise DatasetRelationshipError(
                f"Solution {solution['solution_id']!r} und Candidate gehören nicht zur selben Aufgabe."
            )
        ideal = (candidate.get("evaluation") or {}).get("ideal")
        if not ideal or ideal["evaluation_status"] != "completed" or not ideal["valid"] or not ideal["functional"]:
            raise DatasetRelationshipError(
                f"Solution {solution['solution_id']!r} verweist nicht auf einen erfolgreich geprüften Candidate."
            )
        if task_index[task_id]["task_type"] == "circuit_optimization":
            optimization = ideal.get("optimization") or {}
            if optimization.get("objective_satisfied") is not True:
                raise DatasetRelationshipError(
                    f"Optimierungs-Solution {solution['solution_id']!r} erfüllt das Optimierungsziel nicht nachweislich."
                )

    for pair in preference_index.values():
        task_id = pair["task_id"]
        chosen_id = pair["chosen_candidate_id"]
        rejected_id = pair["rejected_candidate_id"]
        if task_id not in task_index:
            raise DatasetRelationshipError(
                f"Preference {pair['preference_pair_id']!r} verweist auf unbekannte task_id {task_id!r}."
            )
        if chosen_id not in candidate_index or rejected_id not in candidate_index:
            raise DatasetRelationshipError(
                f"Preference {pair['preference_pair_id']!r} verweist auf einen unbekannten Candidate."
            )
        chosen = candidate_index[chosen_id]
        rejected = candidate_index[rejected_id]
        if chosen["task_id"] != task_id or rejected["task_id"] != task_id:
            raise DatasetRelationshipError(
                f"Preference {pair['preference_pair_id']!r}: Chosen und Rejected müssen zur selben task_id gehören."
            )
        # Both candidates inherit the split from the same task. This explicit
        # check protects the invariant if the record format is extended later.
        if resolve_task_split(task_index[chosen["task_id"]], manifest) != resolve_task_split(
            task_index[rejected["task_id"]], manifest
        ):
            raise DatasetRelationshipError(
                f"Preference {pair['preference_pair_id']!r} verbindet unterschiedliche Splits."
            )

    return {
        "tasks": task_index,
        "solutions": solution_index,
        "candidates": candidate_index,
        "preferences": preference_index,
        "split_manifest": manifest,
        "summary": {
            "task_count": len(task_index),
            "solution_count": len(solution_index),
            "candidate_count": len(candidate_index),
            "preference_pair_count": len(preference_index),
            "split_group_count": len(group_families),
            "split_counts": {
                split_name: sum(
                    1
                    for group_id in group_families
                    if manifest["assignments"][group_id] == split_name
                )
                for split_name in sorted(SPLIT_NAMES)
            },
        },
    }


def read_jsonl(
    path: str | Path,
    *,
    validator: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Read a JSONL file, optionally validating and normalizing each object."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"JSONL-Datei nicht gefunden: {source}")
    records: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetSchemaError(
                    f"Ungültiges JSON in {source}, Zeile {line_number}: {exc.msg}."
                ) from exc
            if not isinstance(value, Mapping):
                raise DatasetSchemaError(
                    f"{source}, Zeile {line_number}: jeder JSONL-Eintrag muss ein Objekt sein."
                )
            try:
                record = validator(value) if validator else _json_object(value, f"{source}:{line_number}")
            except DatasetSchemaError as exc:
                raise DatasetSchemaError(f"{source}, Zeile {line_number}: {exc}") from exc
            records.append(record)
    return records


def write_jsonl(
    path: str | Path,
    records: Iterable[Mapping[str, Any]],
    *,
    validator: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
) -> int:
    """Atomically write JSONL records; returns the number of records written."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temp_path = Path(file.name)
            for raw in records:
                if validator:
                    record = validator(raw)
                else:
                    record = _json_object(raw, "JSONL record")
                file.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
                file.write("\n")
                count += 1
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp_path, destination)
        temp_path = None
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return count


__all__ = [
    "SCHEMA_VERSION",
    "SPLIT_NAMES",
    "PREFERENCE_TYPES",
    "DatasetSchemaError",
    "DuplicateRecordError",
    "DatasetRelationshipError",
    "validate_task_record",
    "validate_solution",
    "validate_candidate",
    "validate_preference_pair",
    "validate_split_manifest",
    "resolve_task_split",
    "validate_dataset_bundle",
    "read_jsonl",
    "write_jsonl",
]
