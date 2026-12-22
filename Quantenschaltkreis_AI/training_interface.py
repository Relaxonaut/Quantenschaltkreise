"""Model-agnostic task, circuit-candidate and evaluation interface.

This module has no dependency on the benchmark catalogue and does not load,
configure, tokenize inputs for, or generate with a language model. Training
scripts own all model and training-procedure logic.

The interface handles task JSON, the shared model-facing prompt structure,
candidate parsing/validation, Qiskit conversion, evaluator calls and
structured evaluation feedback.
"""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from simulation_resources import SimulationResourceError, check_simulation_resources


SCHEMA_VERSION = "1.0"
TASK_TYPES = {
    "state_preparation",
    "gate_synthesis",
    "circuit_optimization",
}

GATE_ARITY = {
    "h": 1,
    "x": 1,
    "y": 1,
    "z": 1,
    "s": 1,
    "t": 1,
    "tdg": 1,
    "cx": 2,
    "cz": 2,
}
ALLOWED_GATE_NAMES = frozenset(GATE_ARITY)
OPTIMIZATION_METRICS = {"gate_count", "depth"}

DEFAULT_SYSTEM_PROMPT = """Du bist ein Assistent zur Erzeugung und Optimierung von Quantenschaltkreisen.

Du erhältst genau eine Aufgabe als JSON-Objekt. Die äußere Aufgabenstruktur ist
für alle Aufgabentypen gleich. Der Wert von `task_type` und `input.type` erklärt,
welche Art von Aufgabe vorliegt.

Erzeuge genau einen Quantenschaltkreis. Antworte ausschließlich mit einem
JSON-Objekt in diesem Format:
{
  \"circuit_num_qubits\": 2,
  \"gates\": [
    {\"gate\": \"h\", \"qubits\": [0]},
    {\"gate\": \"cx\", \"qubits\": [0, 1]}
  ]
}

Regeln:
- Verwende ausschließlich die in `constraints.allowed_gates` erlaubten Gates.
- Qubit-Indizes beginnen bei 0.
- Die ersten `logical_num_qubits` Qubits sind die logischen Qubits; zusätzliche
  Qubits sind Ancillas und müssen gemäß `constraints.ancilla_policy` behandelt
  werden.
- `circuit_num_qubits` zählt logische Qubits und Ancillas zusammen.
- Die Gate-Liste steht in Ausführungsreihenfolge.
- Bei `cx` ist `qubits` in der Reihenfolge [control, target] anzugeben.
- Gib keine Erklärung, Markdown-Codeblöcke oder zusätzlichen Felder aus.
"""


class TrainingInterfaceError(Exception):
    """Base exception for errors raised by this interface."""


class TaskFormatError(TrainingInterfaceError):
    """A task JSON object does not conform to schema version 1.0."""


class CandidateFormatError(TrainingInterfaceError):
    """A model candidate is not valid circuit JSON."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TaskFormatError(f"{label} muss ein JSON-Objekt sein.")
    return value


def _require_nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TaskFormatError(f"{label} muss eine nichtleere Zeichenkette sein.")
    return value


def _read_complex_pairs(values: Any, label: str) -> list[complex]:
    if not isinstance(values, list) or not values:
        raise TaskFormatError(f"{label} muss eine nichtleere Liste sein.")
    result: list[complex] = []
    for index, pair in enumerate(values):
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(not isinstance(part, (int, float)) or isinstance(part, bool) for part in pair)
        ):
            raise TaskFormatError(
                f"{label}[{index}] muss [Realteil, Imaginärteil] enthalten."
            )
        real, imag = float(pair[0]), float(pair[1])
        if not math.isfinite(real) or not math.isfinite(imag):
            raise TaskFormatError(f"{label}[{index}] enthält keinen endlichen Wert.")
        result.append(complex(real, imag))
    return result


def _validate_gate_list(
    circuit_data: Any,
    *,
    label: str,
    logical_num_qubits: int,
    allowed_gates: Sequence[str],
    allow_ancillas: bool,
    max_ancilla_qubits: int,
) -> dict[str, Any]:
    """Validate the common circuit JSON representation without importing Qiskit."""
    circuit = _require_mapping(circuit_data, label)
    if set(circuit) != {"circuit_num_qubits", "gates"}:
        raise CandidateFormatError(
            f"{label} muss genau 'circuit_num_qubits' und 'gates' enthalten."
        )

    qubit_count = circuit["circuit_num_qubits"]
    if not _is_int(qubit_count) or qubit_count < logical_num_qubits:
        raise CandidateFormatError(
            f"{label}.circuit_num_qubits muss eine ganze Zahl >= {logical_num_qubits} sein."
        )

    max_total_qubits = logical_num_qubits + (max_ancilla_qubits if allow_ancillas else 0)
    if qubit_count > max_total_qubits:
        raise CandidateFormatError(
            f"{label} verwendet {qubit_count} Qubits; erlaubt sind höchstens {max_total_qubits}."
        )

    gates = circuit["gates"]
    if not isinstance(gates, list):
        raise CandidateFormatError(f"{label}.gates muss eine Liste sein.")

    allowed = set(allowed_gates)
    normalized_gates: list[dict[str, Any]] = []
    for index, item in enumerate(gates):
        gate_item = _require_mapping(item, f"{label}.gates[{index}]")
        if set(gate_item) != {"gate", "qubits"}:
            raise CandidateFormatError(
                f"{label}.gates[{index}] muss genau 'gate' und 'qubits' enthalten."
            )

        gate_name = gate_item["gate"]
        if not isinstance(gate_name, str):
            raise CandidateFormatError(f"Gate {index}: 'gate' muss eine Zeichenkette sein.")
        gate_name = gate_name.lower()
        if gate_name not in ALLOWED_GATE_NAMES:
            raise CandidateFormatError(f"Gate {index}: unbekanntes Gate '{gate_name}'.")
        if gate_name not in allowed:
            raise CandidateFormatError(f"Gate {index}: '{gate_name}' ist für diese Aufgabe nicht erlaubt.")

        qubits = gate_item["qubits"]
        expected_arity = GATE_ARITY[gate_name]
        if (
            not isinstance(qubits, list)
            or len(qubits) != expected_arity
            or any(not _is_int(q) for q in qubits)
        ):
            raise CandidateFormatError(
                f"Gate {index} ({gate_name}) benötigt genau {expected_arity} ganzzahlige Qubit-Indizes."
            )
        if len(set(qubits)) != len(qubits):
            raise CandidateFormatError(f"Gate {index} ({gate_name}) darf dasselbe Qubit nicht mehrfach verwenden.")
        if any(q < 0 or q >= qubit_count for q in qubits):
            raise CandidateFormatError(f"Gate {index} ({gate_name}) verwendet einen ungültigen Qubit-Index.")

        normalized_gates.append({"gate": gate_name, "qubits": list(qubits)})

    return {"circuit_num_qubits": qubit_count, "gates": normalized_gates}


def validate_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize one task JSON object.

    The normalized task has one shared outer structure for all three task types:
    task_type, description, logical_num_qubits, constraints and input.
    Internal metadata is retained for the caller but is never sent to the model.
    """
    source = _require_mapping(task, "task")
    required = {
        "schema_version",
        "task_id",
        "task_type",
        "description",
        "logical_num_qubits",
        "constraints",
        "input",
    }
    allowed_top_level = required | {"metadata"}
    unexpected = set(source) - allowed_top_level
    if unexpected:
        raise TaskFormatError(f"Unbekannte Task-Felder: {', '.join(sorted(unexpected))}.")
    missing = required - set(source)
    if missing:
        raise TaskFormatError(f"Pflichtfelder fehlen: {', '.join(sorted(missing))}.")

    if source["schema_version"] != SCHEMA_VERSION:
        raise TaskFormatError(
            f"Nicht unterstützte schema_version {source['schema_version']!r}; erwartet wird {SCHEMA_VERSION!r}."
        )

    task_id = _require_nonempty_string(source["task_id"], "task_id")
    task_type = source["task_type"]
    if not isinstance(task_type, str) or task_type not in TASK_TYPES:
        raise TaskFormatError(f"Unbekannter task_type: {task_type!r}.")
    description = _require_nonempty_string(source["description"], "description")

    logical_num_qubits = source["logical_num_qubits"]
    if not _is_int(logical_num_qubits) or logical_num_qubits < 1:
        raise TaskFormatError("logical_num_qubits muss eine positive ganze Zahl sein.")

    constraints_source = _require_mapping(source["constraints"], "constraints")
    unexpected_constraints = set(constraints_source) - {"allowed_gates", "ancilla_policy", "resource_limits"}
    if unexpected_constraints:
        raise TaskFormatError(
            f"Unbekannte constraints-Felder: {', '.join(sorted(unexpected_constraints))}."
        )
    allowed_gates = constraints_source.get("allowed_gates")
    if not isinstance(allowed_gates, list) or not allowed_gates:
        raise TaskFormatError("constraints.allowed_gates muss eine nichtleere Liste sein.")
    if any(not isinstance(gate, str) or gate.lower() not in ALLOWED_GATE_NAMES for gate in allowed_gates):
        raise TaskFormatError(
            f"constraints.allowed_gates darf nur diese Gates enthalten: {', '.join(sorted(ALLOWED_GATE_NAMES))}."
        )
    normalized_allowed_gates = [gate.lower() for gate in allowed_gates]
    if len(set(normalized_allowed_gates)) != len(normalized_allowed_gates):
        raise TaskFormatError("constraints.allowed_gates enthält doppelte Gate-Namen.")

    ancilla_source = _require_mapping(
        constraints_source.get("ancilla_policy", {}),
        "constraints.ancilla_policy",
    )
    unexpected_ancilla_fields = set(ancilla_source) - {
        "allow_ancillas", "max_ancilla_qubits", "must_return_to_zero"
    }
    if unexpected_ancilla_fields:
        raise TaskFormatError(
            f"Unbekannte ancilla_policy-Felder: {', '.join(sorted(unexpected_ancilla_fields))}."
        )
    allow_ancillas = ancilla_source.get("allow_ancillas", False)
    max_ancilla_qubits = ancilla_source.get("max_ancilla_qubits", 0)
    must_return_to_zero = ancilla_source.get("must_return_to_zero", True)
    if not isinstance(allow_ancillas, bool):
        raise TaskFormatError("ancilla_policy.allow_ancillas muss boolesch sein.")
    if not _is_int(max_ancilla_qubits) or max_ancilla_qubits < 0:
        raise TaskFormatError("ancilla_policy.max_ancilla_qubits muss eine nichtnegative ganze Zahl sein.")
    if not allow_ancillas and max_ancilla_qubits != 0:
        raise TaskFormatError("Bei allow_ancillas=false muss max_ancilla_qubits=0 sein.")
    if not isinstance(must_return_to_zero, bool):
        raise TaskFormatError("ancilla_policy.must_return_to_zero muss boolesch sein.")
    if not must_return_to_zero:
        raise TaskFormatError(
            "Diese Interface-Version unterstützt nur saubere Ancillas, die zu |0⟩ zurückkehren."
        )

    resource_source = _require_mapping(
        constraints_source.get("resource_limits", {}),
        "constraints.resource_limits",
    )
    unexpected_resource_fields = set(resource_source) - {"max_gate_count", "max_depth"}
    if unexpected_resource_fields:
        raise TaskFormatError(
            f"Unbekannte resource_limits-Felder: {', '.join(sorted(unexpected_resource_fields))}."
        )
    resource_limits: dict[str, int | None] = {}
    for field in ("max_gate_count", "max_depth"):
        value = resource_source.get(field)
        if value is not None and (not _is_int(value) or value < 0):
            raise TaskFormatError(f"constraints.resource_limits.{field} muss null oder eine nichtnegative ganze Zahl sein.")
        resource_limits[field] = value

    input_source = _require_mapping(source["input"], "input")
    if set(input_source) != {"type", "data"}:
        raise TaskFormatError("input muss genau 'type' und 'data' enthalten.")
    expected_input_type = {
        "state_preparation": "target_state",
        "gate_synthesis": "target_operator",
        "circuit_optimization": "original_circuit",
    }[task_type]
    if input_source.get("type") != expected_input_type:
        raise TaskFormatError(
            f"Für {task_type} muss input.type={expected_input_type!r} sein."
        )
    input_data = _require_mapping(input_source.get("data"), "input.data")

    if task_type == "state_preparation":
        check_simulation_resources(logical_num_qubits, "statevector")
        unexpected_input_fields = set(input_data) - {
            "encoding", "qubit_order", "global_phase_irrelevant", "amplitudes"
        }
        if unexpected_input_fields:
            raise TaskFormatError(
                f"Unbekannte target_state-Felder: {', '.join(sorted(unexpected_input_fields))}."
            )
        if input_data.get("encoding") != "complex_pairs":
            raise TaskFormatError("target_state.encoding muss 'complex_pairs' sein.")
        if input_data.get("qubit_order") != "qiskit_little_endian":
            raise TaskFormatError("target_state.qubit_order muss 'qiskit_little_endian' sein.")
        if input_data.get("global_phase_irrelevant", True) is not True:
            raise TaskFormatError("Der aktuelle Evaluator behandelt globale Phasen als irrelevant.")
        amplitudes = _read_complex_pairs(input_data.get("amplitudes"), "target_state.amplitudes")
        expected_size = 2 ** logical_num_qubits
        if len(amplitudes) != expected_size:
            raise TaskFormatError(
                f"target_state benötigt {expected_size} Amplituden, erhalten wurden {len(amplitudes)}."
            )
        norm = sum(abs(amplitude) ** 2 for amplitude in amplitudes)
        if not math.isclose(norm, 1.0, rel_tol=1e-7, abs_tol=1e-7):
            raise TaskFormatError(f"target_state ist nicht normiert (Normquadrat: {norm:.12g}).")
        normalized_input_data = {
            "encoding": "complex_pairs",
            "qubit_order": "qiskit_little_endian",
            "global_phase_irrelevant": True,
            "amplitudes": deepcopy(input_data["amplitudes"]),
        }

    elif task_type == "gate_synthesis":
        unexpected_input_fields = set(input_data) - {
            "encoding", "basis_order", "global_phase_irrelevant", "matrix"
        }
        if unexpected_input_fields:
            raise TaskFormatError(
                f"Unbekannte target_operator-Felder: {', '.join(sorted(unexpected_input_fields))}."
            )
        if input_data.get("encoding") != "complex_pairs":
            raise TaskFormatError("target_operator.encoding muss 'complex_pairs' sein.")
        if input_data.get("basis_order") != "qiskit_little_endian":
            raise TaskFormatError("target_operator.basis_order muss 'qiskit_little_endian' sein.")
        if input_data.get("global_phase_irrelevant", True) is not True:
            raise TaskFormatError("Der aktuelle Evaluator behandelt globale Phasen als irrelevant.")
        raw_matrix = input_data.get("matrix")
        if not isinstance(raw_matrix, list):
            raise TaskFormatError("target_operator.matrix muss eine Liste von Zeilen sein.")
        dimension = 2 ** logical_num_qubits
        if len(raw_matrix) != dimension:
            raise TaskFormatError(f"target_operator.matrix muss {dimension} Zeilen enthalten.")
        check_simulation_resources(logical_num_qubits, "operator")
        matrix: list[list[complex]] = []
        for row_index, row in enumerate(raw_matrix):
            if not isinstance(row, list) or len(row) != dimension:
                raise TaskFormatError(
                    f"target_operator.matrix[{row_index}] muss {dimension} Einträge enthalten."
                )
            matrix.append(_read_complex_pairs(row, f"target_operator.matrix[{row_index}]"))
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover - numpy is a Qiskit dependency
            raise TrainingInterfaceError("NumPy wird für die Operatorprüfung benötigt.") from exc
        matrix_array = np.asarray(matrix, dtype=complex)
        identity = np.eye(dimension, dtype=complex)
        if not np.allclose(matrix_array.conj().T @ matrix_array, identity, atol=1e-7, rtol=1e-7):
            raise TaskFormatError("target_operator.matrix ist nicht unitär.")
        normalized_input_data = {
            "encoding": "complex_pairs",
            "basis_order": "qiskit_little_endian",
            "global_phase_irrelevant": True,
            "matrix": deepcopy(raw_matrix),
        }

    else:
        unexpected_input_fields = set(input_data) - {"original_circuit", "optimization_target"}
        if unexpected_input_fields:
            raise TaskFormatError(
                f"Unbekannte original_circuit-Felder: {', '.join(sorted(unexpected_input_fields))}."
            )
        original_circuit = _validate_gate_list(
            input_data.get("original_circuit"),
            label="input.data.original_circuit",
            logical_num_qubits=logical_num_qubits,
            allowed_gates=normalized_allowed_gates,
            allow_ancillas=allow_ancillas,
            max_ancilla_qubits=max_ancilla_qubits,
        )
        optimization_target = _require_mapping(
            input_data.get("optimization_target"),
            "input.data.optimization_target",
        )
        unexpected_optimization_fields = set(optimization_target) - {
            "primary_metric", "secondary_metric", "require_improvement"
        }
        if unexpected_optimization_fields:
            raise TaskFormatError(
                f"Unbekannte optimization_target-Felder: {', '.join(sorted(unexpected_optimization_fields))}."
            )
        primary_metric = optimization_target.get("primary_metric")
        secondary_metric = optimization_target.get("secondary_metric")
        require_improvement = optimization_target.get("require_improvement", True)
        if primary_metric not in OPTIMIZATION_METRICS:
            raise TaskFormatError("optimization_target.primary_metric muss 'gate_count' oder 'depth' sein.")
        if secondary_metric is not None and secondary_metric not in OPTIMIZATION_METRICS:
            raise TaskFormatError("optimization_target.secondary_metric muss null, 'gate_count' oder 'depth' sein.")
        if secondary_metric == primary_metric:
            raise TaskFormatError("primary_metric und secondary_metric müssen unterschiedlich sein.")
        if not isinstance(require_improvement, bool):
            raise TaskFormatError("optimization_target.require_improvement muss boolesch sein.")
        normalized_input_data = {
            "original_circuit": original_circuit,
            "optimization_target": {
                "primary_metric": primary_metric,
                "secondary_metric": secondary_metric,
                "require_improvement": require_improvement,
            },
        }

    normalized = {
        "schema_version": SCHEMA_VERSION,
        "task_id": task_id,
        "task_type": task_type,
        "description": description,
        "logical_num_qubits": logical_num_qubits,
        "constraints": {
            "allowed_gates": normalized_allowed_gates,
            "ancilla_policy": {
                "allow_ancillas": allow_ancillas,
                "max_ancilla_qubits": max_ancilla_qubits,
                "must_return_to_zero": True,
            },
            "resource_limits": resource_limits,
        },
        "input": {"type": expected_input_type, "data": normalized_input_data},
        "metadata": deepcopy(source.get("metadata", {})),
    }
    if not isinstance(normalized["metadata"], Mapping):
        raise TaskFormatError("metadata muss ein JSON-Objekt sein.")
    return normalized


class TrainingInterface:
    """Shared task/candidate/evaluation API for all training scripts.

    This class deliberately does not own model loading, tokenization,
    generation, training examples, loss functions, rewards or optimizers.
    Those responsibilities remain in the individual training scripts and
    the user's model.py.
    """

    def __init__(
        self,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        evaluator_fn: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt muss eine nichtleere Zeichenkette sein.")
        self.system_prompt = system_prompt
        self._evaluator_fn = evaluator_fn

    # ------------------------------------------------------------------
    # Task loading and model-facing representation
    # ------------------------------------------------------------------
    def load_task(self, source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
        """Load one task from a JSON file or validate an already loaded mapping."""
        if isinstance(source, Mapping):
            return validate_task(source)
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Task-Datei nicht gefunden: {path}")
        if path.suffix.lower() != ".json":
            raise TaskFormatError(f"Erwartet wird eine .json-Datei, erhalten: {path.suffix!r}.")
        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except json.JSONDecodeError as exc:
            raise TaskFormatError(f"Ungültiges JSON in {path}: {exc}") from exc
        return validate_task(data)

    def load_tasks(
        self,
        source: str | Path | Iterable[str | Path],
        *,
        recursive: bool = True,
    ) -> list[dict[str, Any]]:
        """Load every ``*.json`` task from a directory or an explicit file list."""
        if isinstance(source, (str, Path)):
            path = Path(source)
            if path.is_file():
                paths = [path]
            elif path.is_dir():
                paths = sorted(path.rglob("*.json") if recursive else path.glob("*.json"))
            else:
                raise FileNotFoundError(f"Task-Pfad nicht gefunden: {path}")
        else:
            paths = [Path(item) for item in source]

        tasks = [self.load_task(path) for path in paths]
        seen: set[str] = set()
        for task in tasks:
            task_id = task["task_id"]
            if task_id in seen:
                raise TaskFormatError(f"Doppelte task_id im geladenen Satz: {task_id!r}.")
            seen.add(task_id)
        return tasks

    @staticmethod
    def task_for_model(task: Mapping[str, Any]) -> dict[str, Any]:
        """Return only the shared public input structure; omit IDs and metadata."""
        normalized = validate_task(task)
        return {
            "task_type": normalized["task_type"],
            "description": normalized["description"],
            "logical_num_qubits": normalized["logical_num_qubits"],
            "constraints": deepcopy(normalized["constraints"]),
            "input": deepcopy(normalized["input"]),
        }

    def build_prompt(self, task: Mapping[str, Any]) -> list[dict[str, str]]:
        """Build the same two-message chat structure for all three task types."""
        model_task = self.task_for_model(task)
        task_json = json.dumps(model_task, ensure_ascii=False, indent=2)
        user_content = (
            "Löse die folgende Quantenschaltkreis-Aufgabe. "
            "Die Aufgabendaten liegen in der vereinbarten einheitlichen JSON-Struktur vor.\n\n"
            f"{task_json}"
        )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]

    # ------------------------------------------------------------------
    # Candidate parsing, validation and Qiskit conversion
    # ------------------------------------------------------------------
    @staticmethod
    def parse_candidate(model_output: str | Mapping[str, Any]) -> dict[str, Any]:
        """Parse one model response into the strict circuit JSON structure.

        Plain JSON and a single surrounding Markdown JSON code fence are
        accepted. Explanatory prose or multiple objects are intentionally not.
        """
        if isinstance(model_output, Mapping):
            candidate = deepcopy(dict(model_output))
        elif isinstance(model_output, str):
            text = model_output.strip()
            fence_match = re.fullmatch(
                r"```(?:json)?\s*(.*?)\s*```",
                text,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if fence_match:
                text = fence_match.group(1).strip()
            try:
                candidate = json.loads(text)
            except json.JSONDecodeError as exc:
                raise CandidateFormatError(
                    f"Modellantwort ist kein gültiges einzelnes JSON-Objekt: {exc.msg} (Zeile {exc.lineno})."
                ) from exc
        else:
            raise CandidateFormatError("Modellantwort muss JSON-Text oder ein JSON-Objekt sein.")

        if not isinstance(candidate, dict):
            raise CandidateFormatError("Die Modellantwort muss ein JSON-Objekt sein.")
        return candidate

    def validate_candidate(
        self,
        candidate: Mapping[str, Any],
        task: Mapping[str, Any],
    ) -> dict[str, Any]:
        normalized_task = validate_task(task)
        constraints = normalized_task["constraints"]
        policy = constraints["ancilla_policy"]
        try:
            return _validate_gate_list(
                candidate,
                label="candidate",
                logical_num_qubits=normalized_task["logical_num_qubits"],
                allowed_gates=constraints["allowed_gates"],
                allow_ancillas=policy["allow_ancillas"],
                max_ancilla_qubits=policy["max_ancilla_qubits"],
            )
        except CandidateFormatError:
            raise
        except TaskFormatError as exc:
            raise CandidateFormatError(str(exc)) from exc

    def candidate_to_circuit(
        self,
        candidate: Mapping[str, Any],
        task: Mapping[str, Any],
    ) -> Any:
        """Convert a validated gate-list candidate into a Qiskit QuantumCircuit."""
        normalized_task = validate_task(task)
        normalized_candidate = self.validate_candidate(candidate, normalized_task)
        QuantumCircuit = self._qiskit_quantum_circuit()
        circuit = QuantumCircuit(normalized_candidate["circuit_num_qubits"])
        for instruction in normalized_candidate["gates"]:
            gate_name = instruction["gate"]
            qubits = instruction["qubits"]
            if gate_name == "cx":
                circuit.cx(qubits[0], qubits[1])
            elif gate_name == "cz":
                circuit.cz(qubits[0], qubits[1])
            else:
                getattr(circuit, gate_name)(qubits[0])
        return circuit

    @staticmethod
    def _qiskit_quantum_circuit() -> Any:
        try:
            from qiskit import QuantumCircuit
        except ImportError as exc:
            raise TrainingInterfaceError(
                "Qiskit ist nicht verfügbar. Aktiviere deine Qiskit-Projektumgebung."
            ) from exc
        return QuantumCircuit

    # ------------------------------------------------------------------
    # Evaluation and feedback
    # ------------------------------------------------------------------
    def evaluate_candidate(
        self,
        task: Mapping[str, Any],
        candidate: str | Mapping[str, Any],
    ) -> dict[str, Any]:
        """Evaluate one candidate using evaluator.evaluate(), independently of the benchmark catalogue.

        Returns a stable result object. Invalid model JSON is distinguished from
        a mathematically wrong but structurally valid circuit and from evaluator
        failures.
        """
        try:
            normalized_task = validate_task(task)
        except SimulationResourceError as exc:
            result = self._failed_result(
                task,
                status="resource_limit_exceeded",
                error=str(exc),
            )
            result["resource_estimate"] = exc.report
            return result

        try:
            parsed = self.parse_candidate(candidate)
            normalized_candidate = self.validate_candidate(parsed, normalized_task)
            circuit = self.candidate_to_circuit(normalized_candidate, normalized_task)
        except CandidateFormatError as exc:
            return self._failed_result(
                normalized_task,
                status="invalid_output",
                error=str(exc),
            )

        try:
            evaluator_fn = self._evaluator_fn or self._load_evaluator()
            task_type = normalized_task["task_type"]
            task_input = normalized_task["input"]["data"]
            constraints = normalized_task["constraints"]
            policy = constraints["ancilla_policy"]

            evaluator_kwargs: dict[str, Any] = {
                "logical_num_qubits": normalized_task["logical_num_qubits"],
                "allow_ancillas": policy["allow_ancillas"],
                "max_ancilla_qubits": policy["max_ancilla_qubits"],
                "allowed_gates": tuple(constraints["allowed_gates"]),
            }

            if task_type == "state_preparation":
                Statevector = self._qiskit_quantum_info_type("Statevector")
                amplitudes = _read_complex_pairs(
                    task_input["amplitudes"], "target_state.amplitudes"
                )
                evaluator_kwargs["target_state"] = Statevector(amplitudes)
            elif task_type == "gate_synthesis":
                Operator = self._qiskit_quantum_info_type("Operator")
                import numpy as np
                matrix = [
                    _read_complex_pairs(row, f"target_operator.matrix[{index}]")
                    for index, row in enumerate(task_input["matrix"])
                ]
                evaluator_kwargs["target_operator"] = Operator(np.asarray(matrix, dtype=complex))
            else:
                evaluator_kwargs["original_circuit"] = self.candidate_to_circuit(
                    task_input["original_circuit"], normalized_task
                )

            raw_result = evaluator_fn(task_type, circuit, **evaluator_kwargs)
            if not isinstance(raw_result, Mapping):
                raise TypeError("evaluator.evaluate() muss ein Dictionary zurückgeben.")
        except SimulationResourceError as exc:
            result = self._failed_result(
                normalized_task,
                status="resource_limit_exceeded",
                error=str(exc),
            )
            result["resource_estimate"] = exc.report
            return result
        except Exception as exc:
            return self._failed_result(
                normalized_task,
                status="evaluation_error",
                error=f"{type(exc).__name__}: {exc}",
            )

        raw = dict(raw_result)
        evaluator_valid = bool(raw.get("valid", False))
        functional_value = raw.get("functional")
        if functional_value is None and "function_preserved" in raw:
            functional_value = raw.get("function_preserved")
        functional = bool(functional_value) if functional_value is not None else False

        metrics = self._extract_metrics(raw)
        resource_errors = self._check_resource_limits(normalized_task, metrics)
        resource_compliant = not resource_errors
        errors = list(raw.get("errors") or []) + resource_errors
        valid = evaluator_valid and resource_compliant

        result: dict[str, Any] = {
            "evaluation_status": "completed",
            "task_id": normalized_task["task_id"],
            "task_type": normalized_task["task_type"],
            "valid": valid,
            "evaluator_valid": evaluator_valid,
            "resource_compliant": resource_compliant,
            "functional": functional,
            "metrics": metrics,
            "errors": errors,
            "details": raw,
        }

        if normalized_task["task_type"] == "circuit_optimization":
            objective = self._optimization_result(normalized_task, raw)
            result["optimization"] = objective

        return result

    @staticmethod
    def _load_evaluator() -> Callable[..., dict[str, Any]]:
        try:
            from evaluator import evaluate
        except ImportError as exc:
            raise TrainingInterfaceError(
                "evaluator.py konnte nicht importiert werden. Lege die Datei in den Projektpfad "
                "oder stelle sicher, dass sie importierbar ist."
            ) from exc
        return evaluate

    @staticmethod
    def _qiskit_quantum_info_type(name: str) -> Any:
        try:
            import qiskit.quantum_info as quantum_info
            return getattr(quantum_info, name)
        except (ImportError, AttributeError) as exc:
            raise TrainingInterfaceError(
                f"Qiskit quantum_info.{name} ist nicht verfügbar."
            ) from exc

    @staticmethod
    def _extract_metrics(raw: Mapping[str, Any]) -> dict[str, Any]:
        fidelity = raw.get("fidelity")
        isometry_fidelity = raw.get("isometry_fidelity")
        if fidelity is None:
            fidelity = isometry_fidelity
        return {
            "logical_num_qubits": raw.get("logical_num_qubits"),
            "circuit_num_qubits": raw.get("circuit_num_qubits", raw.get("num_qubits")),
            "ancilla_count": raw.get("ancilla_count"),
            "fidelity": fidelity,
            "isometry_fidelity": isometry_fidelity,
            "gate_count": raw.get("gate_count", raw.get("gatecount")),
            "one_qubit_gate_count": raw.get("one_qubit_gate_count"),
            "two_qubit_gate_count": raw.get("two_qubit_gate_count"),
            "circuit_depth": raw.get("circuit_depth", raw.get("depth")),
            "gate_counts": raw.get("gate_counts", {}),
        }

    @staticmethod
    def _check_resource_limits(
        task: Mapping[str, Any],
        metrics: Mapping[str, Any],
    ) -> list[str]:
        limits = task["constraints"]["resource_limits"]
        errors: list[str] = []
        gate_limit = limits["max_gate_count"]
        depth_limit = limits["max_depth"]
        gate_count = metrics.get("gate_count")
        depth = metrics.get("circuit_depth")
        if gate_limit is not None and gate_count is not None and gate_count > gate_limit:
            errors.append(f"Ressourcenlimit überschritten: gate_count={gate_count}, erlaubt={gate_limit}.")
        if depth_limit is not None and depth is not None and depth > depth_limit:
            errors.append(f"Ressourcenlimit überschritten: circuit_depth={depth}, erlaubt={depth_limit}.")
        return errors

    @staticmethod
    def _optimization_result(
        task: Mapping[str, Any],
        raw: Mapping[str, Any],
    ) -> dict[str, Any]:
        target = task["input"]["data"]["optimization_target"]
        primary = target["primary_metric"]
        secondary = target["secondary_metric"]
        metric_fields = {
            "gate_count": ("original_gate_count", "optimized_gate_count"),
            "depth": ("original_depth", "optimized_depth"),
        }

        def compare(metric: str | None) -> int | None:
            """Return -1 when better, 0 when equal, +1 when worse."""
            if metric is None:
                return None
            original_key, optimized_key = metric_fields[metric]
            original_value = raw.get(original_key)
            optimized_value = raw.get(optimized_key)
            if original_value is None or optimized_value is None:
                return None
            if optimized_value < original_value:
                return -1
            if optimized_value > original_value:
                return 1
            return 0

        primary_comparison = compare(primary)
        secondary_comparison = compare(secondary)
        primary_improved = primary_comparison == -1
        secondary_improved = secondary_comparison == -1 if secondary is not None else None

        # The secondary metric only breaks a tie. It cannot compensate for a
        # regression in the primary metric.
        if primary_comparison == -1:
            metric_improved: bool | None = True
        elif primary_comparison == 1:
            metric_improved = False
        elif primary_comparison == 0 and secondary is not None:
            metric_improved = secondary_comparison == -1
        else:
            metric_improved = None if primary_comparison is None else False

        function_preserved = bool(raw.get("function_preserved", raw.get("functional", False)))
        require_improvement = target["require_improvement"]
        objective_satisfied = (
            function_preserved
            and (metric_improved is True or not require_improvement)
        )

        return {
            "primary_metric": primary,
            "primary_improved": primary_improved if primary_comparison is not None else None,
            "secondary_metric": secondary,
            "secondary_improved": secondary_improved,
            "require_improvement": require_improvement,
            "metric_improved": metric_improved,
            "function_preserved": function_preserved,
            "objective_satisfied": objective_satisfied,
        }

    @staticmethod
    def _failed_result(
        task: Mapping[str, Any],
        *,
        status: str,
        error: str,
    ) -> dict[str, Any]:
        return {
            "evaluation_status": status,
            "task_id": task.get("task_id"),
            "task_type": task.get("task_type"),
            "valid": False if status == "invalid_output" else None,
            "evaluator_valid": None,
            "resource_compliant": None,
            "functional": False if status == "invalid_output" else None,
            "metrics": None,
            "errors": [error],
            "details": None,
        }

    def build_feedback(
        self,
        task: Mapping[str, Any],
        evaluation: Mapping[str, Any],
    ) -> dict[str, str]:
        """Turn an evaluation result into a user-role message for another attempt."""
        normalized_task = validate_task(task)
        status = evaluation.get("evaluation_status")
        lines = ["Bewertung deines Quantenschaltkreises:"]
        if status == "invalid_output":
            lines.append("Die Ausgabe hat nicht das geforderte JSON-Schaltkreisformat.")
        elif status == "evaluation_error":
            lines.append("Der Evaluator konnte den Kandidaten nicht bewerten. Dies ist kein bestätigtes mathematisches Feedback.")
        elif status == "resource_limit_exceeded":
            lines.append("Die Bewertung wurde vor der Simulation abgebrochen, weil der geschätzte Speicherbedarf das konfigurierte Ressourcenbudget überschreitet.")
            estimate = evaluation.get("resource_estimate") or {}
            if estimate:
                lines.append(f"Bewertungsmethode: {estimate.get('method')}")
                lines.append(f"Geschätzter Speicherbedarf: {estimate.get('estimated_memory_bytes')} Bytes")
                lines.append(f"Speicherbudget: {estimate.get('memory_budget_bytes')} Bytes")
        else:
            lines.append(f"Formal gültig: {evaluation.get('valid')}")
            lines.append(f"Funktion erfüllt: {evaluation.get('functional')}")
            metrics = evaluation.get("metrics") or {}
            for field in ("fidelity", "isometry_fidelity", "gate_count", "circuit_depth", "ancilla_count"):
                value = metrics.get(field)
                if value is not None:
                    lines.append(f"{field}: {value}")
            optimization = evaluation.get("optimization")
            if optimization and optimization.get("require_improvement"):
                lines.append(
                    f"Optimierungsziel erfüllt: {optimization.get('objective_satisfied')} "
                    f"(primär: {optimization['primary_metric']}, "
                    f"Verbesserung: {optimization.get('metric_improved')})"
                )
        errors = evaluation.get("errors") or []
        if errors:
            lines.append("Probleme:")
            lines.extend(f"- {error}" for error in errors)
        if status == "resource_limit_exceeded":
            lines.append("Es liegt keine Aussage zur mathematischen Korrektheit des Kandidaten vor, da die Bewertung nicht ausgeführt wurde.")
        else:
            lines.append("Überarbeite den Schaltkreis. Gib ausschließlich das vereinbarte JSON-Objekt zurück.")
        return {"role": "user", "content": "\n".join(lines)}


__all__ = [
    "SCHEMA_VERSION",
    "TASK_TYPES",
    "ALLOWED_GATE_NAMES",
    "DEFAULT_SYSTEM_PROMPT",
    "TrainingInterface",
    "TrainingInterfaceError",
    "TaskFormatError",
    "CandidateFormatError",
    "validate_task",
]
