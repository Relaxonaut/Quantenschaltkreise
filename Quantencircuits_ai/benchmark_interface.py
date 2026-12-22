"""Public benchmark access and private candidate evaluation interface.

The LLM-facing functions only return public task specifications.
Private Qiskit reference objects are accessed internally by evaluate_candidate.
"""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from typing import Any, Iterable, Mapping

from qiskit import QuantumCircuit

from benchmarks import (
    BENCHMARK_VERSION,
    DEFAULT_RUN_STATUSES,
    get_benchmark_catalog,
    get_evaluation_data,
    get_public_benchmarks,
)
from evaluator import evaluate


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


class CandidateFormatError(ValueError):
    """Raised when a structured candidate does not match the gate-list schema."""


@lru_cache(maxsize=1)
def _load_active_registry() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    public_tasks = get_public_benchmarks(statuses=DEFAULT_RUN_STATUSES)
    private_data = get_evaluation_data(statuses=DEFAULT_RUN_STATUSES)

    public_by_id = {task["id"]: task for task in public_tasks}

    if len(public_by_id) != len(public_tasks):
        raise RuntimeError("Benchmark catalog contains duplicate public IDs.")

    if set(public_by_id) != set(private_data):
        missing_private = sorted(set(public_by_id) - set(private_data))
        missing_public = sorted(set(private_data) - set(public_by_id))
        raise RuntimeError(
            "Public/private benchmark registry mismatch. "
            f"Missing private data: {missing_private}; "
            f"missing public tasks: {missing_public}."
        )

    return public_by_id, private_data


def list_public_tasks(
    statuses: Iterable[str] = DEFAULT_RUN_STATUSES,
) -> list[dict[str, Any]]:
    """Return executable JSON-compatible task specs, never private references."""
    selected_statuses = set(statuses)
    unsupported_statuses = selected_statuses - set(DEFAULT_RUN_STATUSES)
    if unsupported_statuses:
        raise ValueError(
            "Only executable benchmark statuses can be requested here: "
            + ", ".join(sorted(unsupported_statuses))
        )
    return deepcopy(get_public_benchmarks(statuses=selected_statuses))


def get_task_for_llm(benchmark_id: str) -> dict[str, Any]:
    """Return one active public task. Future/unrealistic catalog entries are rejected."""
    public_by_id, _ = _load_active_registry()

    if benchmark_id in public_by_id:
        return deepcopy(public_by_id[benchmark_id])

    catalog_by_id = {
        item["id"]: item for item in get_benchmark_catalog()
    }

    if benchmark_id in catalog_by_id:
        status = catalog_by_id[benchmark_id]["status"]
        raise ValueError(
            f"Benchmark '{benchmark_id}' has status '{status}' and is not "
            "supported by the current executable evaluator."
        )

    raise KeyError(f"Unknown benchmark ID: {benchmark_id}")


def candidate_to_circuit(
    candidate: QuantumCircuit | Mapping[str, Any],
    allowed_gates: Iterable[str],
) -> QuantumCircuit:
    """Convert a JSON gate-list candidate into a Qiskit circuit safely.

    Expected schema:
        {
            "circuit_num_qubits": 3,
            "gates": [
                {"gate": "h", "qubits": [0]},
                {"gate": "cx", "qubits": [0, 1]}
            ]
        }

    No Python source is executed. A QuantumCircuit may also be supplied directly
    by local tests or trusted Python code.
    """
    if isinstance(candidate, QuantumCircuit):
        return candidate

    if not isinstance(candidate, Mapping):
        raise CandidateFormatError(
            "Candidate must be a QuantumCircuit or a gate-list dictionary."
        )

    allowed_keys = {"circuit_num_qubits", "gates"}
    unexpected_keys = set(candidate.keys()) - allowed_keys
    missing_keys = allowed_keys - set(candidate.keys())

    if unexpected_keys:
        raise CandidateFormatError(
            f"Unexpected candidate fields: {sorted(unexpected_keys)}"
        )
    if missing_keys:
        raise CandidateFormatError(
            f"Missing candidate fields: {sorted(missing_keys)}"
        )

    num_qubits = candidate["circuit_num_qubits"]
    if isinstance(num_qubits, bool) or not isinstance(num_qubits, int):
        raise CandidateFormatError("circuit_num_qubits must be an integer.")
    if num_qubits < 1:
        raise CandidateFormatError("circuit_num_qubits must be at least 1.")

    gates = candidate["gates"]
    if not isinstance(gates, list):
        raise CandidateFormatError("gates must be a list.")

    allowed = set(allowed_gates)
    circuit = QuantumCircuit(num_qubits)

    for gate_index, gate_entry in enumerate(gates):
        if not isinstance(gate_entry, Mapping):
            raise CandidateFormatError(
                f"Gate entry {gate_index} must be an object."
            )

        if set(gate_entry.keys()) != {"gate", "qubits"}:
            raise CandidateFormatError(
                f"Gate entry {gate_index} must contain exactly 'gate' and 'qubits'."
            )

        gate_name = gate_entry["gate"]
        if not isinstance(gate_name, str):
            raise CandidateFormatError(
                f"Gate name at entry {gate_index} must be a string."
            )
        gate_name = gate_name.lower()

        if gate_name not in allowed or gate_name not in GATE_ARITY:
            raise CandidateFormatError(
                f"Unsupported gate at entry {gate_index}: {gate_name}"
            )

        qubits = gate_entry["qubits"]
        if not isinstance(qubits, list):
            raise CandidateFormatError(
                f"Qubit indices at entry {gate_index} must be a list."
            )

        if len(qubits) != GATE_ARITY[gate_name]:
            raise CandidateFormatError(
                f"Gate '{gate_name}' expects {GATE_ARITY[gate_name]} qubit(s), "
                f"got {len(qubits)} at entry {gate_index}."
            )

        for qubit_index in qubits:
            if isinstance(qubit_index, bool) or not isinstance(qubit_index, int):
                raise CandidateFormatError(
                    f"Qubit indices at entry {gate_index} must be integers."
                )
            if not 0 <= qubit_index < num_qubits:
                raise CandidateFormatError(
                    f"Qubit index {qubit_index} is out of range at entry {gate_index}."
                )

        if len(set(qubits)) != len(qubits):
            raise CandidateFormatError(
                f"Gate '{gate_name}' cannot use the same qubit more than once."
            )

        if gate_name == "cx":
            circuit.cx(qubits[0], qubits[1])
        elif gate_name == "cz":
            circuit.cz(qubits[0], qubits[1])
        else:
            getattr(circuit, gate_name)(qubits[0])

    return circuit


def _normalise_result(
    raw_result: Mapping[str, Any],
    task_spec: Mapping[str, Any],
    circuit: QuantumCircuit,
) -> dict[str, Any]:
    """Return one stable result schema for all supported task types."""
    logical_num_qubits = task_spec["logical_num_qubits"]
    functional = raw_result.get(
        "functional",
        raw_result.get("function_preserved"),
    )

    result = {
        "benchmark_id": task_spec["id"],
        "benchmark_version": BENCHMARK_VERSION,
        "benchmark_status": task_spec["status"],
        "benchmark_role": task_spec["benchmark_role"],
        "count_in_main_results": task_spec["count_in_main_results"],
        "task": task_spec["task"],
        "valid": bool(raw_result.get("valid", True)),
        "functional": None if functional is None else bool(functional),
        "errors": list(raw_result.get("errors", [])),
        "logical_num_qubits": logical_num_qubits,
        "circuit_num_qubits": raw_result.get(
            "circuit_num_qubits",
            raw_result.get("num_qubits", circuit.num_qubits),
        ),
        "ancilla_count": raw_result.get(
            "ancilla_count",
            circuit.num_qubits - logical_num_qubits,
        ),
        "fidelity": raw_result.get("fidelity"),
        "process_fidelity": raw_result.get("process_fidelity"),
        "isometry_fidelity": raw_result.get("isometry_fidelity"),
        "function_preserved": raw_result.get("function_preserved"),
        "original_ancilla_leakage": raw_result.get("original_ancilla_leakage"),
        "optimized_ancilla_leakage": raw_result.get("optimized_ancilla_leakage"),
        "original_ancilla_clean": raw_result.get("original_ancilla_clean"),
        "optimized_ancilla_clean": raw_result.get("optimized_ancilla_clean"),
        "gate_count": raw_result.get("gate_count", raw_result.get("gatecount")),
        "one_qubit_gate_count": raw_result.get("one_qubit_gate_count"),
        "two_qubit_gate_count": raw_result.get("two_qubit_gate_count"),
        "circuit_depth": raw_result.get("circuit_depth"),
        "gate_counts": dict(raw_result.get("gate_counts", {})),
        "original_gate_count": raw_result.get("original_gate_count"),
        "optimized_gate_count": raw_result.get("optimized_gate_count"),
        "gate_reduction": raw_result.get("gate_reduction"),
        "original_two_qubit_gate_count": raw_result.get("original_two_qubit_gate_count"),
        "optimized_two_qubit_gate_count": raw_result.get("optimized_two_qubit_gate_count"),
        "two_qubit_gate_reduction": raw_result.get("two_qubit_gate_reduction"),
        "original_depth": raw_result.get("original_depth"),
        "optimized_depth": raw_result.get("optimized_depth"),
        "depth_reduction": raw_result.get("depth_reduction"),
    }

    if not result["valid"]:
        result["functional"] = False

    return result


def _rejected_candidate_result(
    benchmark_id: str,
    task_spec: Mapping[str, Any],
    candidate: Any,
    error: str,
) -> dict[str, Any]:
    candidate_num_qubits = None
    if isinstance(candidate, Mapping):
        raw_num_qubits = candidate.get("circuit_num_qubits")
        if isinstance(raw_num_qubits, int) and not isinstance(raw_num_qubits, bool):
            candidate_num_qubits = raw_num_qubits

    return {
        "benchmark_id": benchmark_id,
        "benchmark_version": BENCHMARK_VERSION,
        "benchmark_status": task_spec["status"],
        "benchmark_role": task_spec["benchmark_role"],
        "count_in_main_results": task_spec["count_in_main_results"],
        "task": task_spec["task"],
        "valid": False,
        "functional": False,
        "errors": [error],
        "logical_num_qubits": task_spec["logical_num_qubits"],
        "circuit_num_qubits": candidate_num_qubits,
        "ancilla_count": (
            candidate_num_qubits - task_spec["logical_num_qubits"]
            if candidate_num_qubits is not None
            else None
        ),
        "fidelity": None,
        "process_fidelity": None,
        "isometry_fidelity": None,
        "function_preserved": None,
        "original_ancilla_leakage": None,
        "optimized_ancilla_leakage": None,
        "original_ancilla_clean": None,
        "optimized_ancilla_clean": None,
        "gate_count": None,
        "one_qubit_gate_count": None,
        "two_qubit_gate_count": None,
        "circuit_depth": None,
        "gate_counts": {},
        "original_gate_count": None,
        "optimized_gate_count": None,
        "gate_reduction": None,
        "original_two_qubit_gate_count": None,
        "optimized_two_qubit_gate_count": None,
        "two_qubit_gate_reduction": None,
        "original_depth": None,
        "optimized_depth": None,
        "depth_reduction": None,
    }


def evaluate_candidate(
    benchmark_id: str,
    candidate: QuantumCircuit | Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate one candidate without exposing private reference objects."""
    public_by_id, private_by_id = _load_active_registry()

    if benchmark_id not in public_by_id:
        get_task_for_llm(benchmark_id)
        raise KeyError(f"Unknown active benchmark ID: {benchmark_id}")

    task_spec = public_by_id[benchmark_id]

    try:
        circuit = candidate_to_circuit(
            candidate,
            allowed_gates=task_spec["allowed_gates"],
        )
    except CandidateFormatError as exc:
        return _rejected_candidate_result(
            benchmark_id, task_spec, candidate, str(exc)
        )

    private = private_by_id[benchmark_id]

    evaluation_kwargs: dict[str, Any] = {
        "task": task_spec["task"],
        "circuit": circuit,
        "logical_num_qubits": task_spec["logical_num_qubits"],
        "allow_ancillas": task_spec["allow_ancillas"],
        "max_ancilla_qubits": task_spec["max_ancilla_qubits"],
        "allowed_gates": tuple(task_spec["allowed_gates"]),
        "benchmark_id": benchmark_id,
    }

    if task_spec["task"] == "state_preparation":
        evaluation_kwargs["target_state"] = private["target_state"]
    elif task_spec["task"] == "gate_synthesis":
        evaluation_kwargs["target_operator"] = private["target_operator"]
    elif task_spec["task"] == "circuit_optimization":
        evaluation_kwargs["original_circuit"] = private["original_circuit"]
    else:
        raise ValueError(f"Unsupported benchmark task type: {task_spec['task']}")

    raw_result = evaluate(**evaluation_kwargs)
    return _normalise_result(raw_result, task_spec, circuit)
