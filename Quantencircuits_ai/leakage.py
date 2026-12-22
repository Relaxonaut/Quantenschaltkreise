"""Lineage keys that keep related tasks in one split and benchmarks out of the data."""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Mapping

import numpy as np

from circuit_ops import array_key, circuit_key, from_qiskit, isometry, statevector, to_gates


def _state_key(state: np.ndarray) -> list[str]:
    # Basis states are shared by countless unrelated circuits and carry no lineage.
    return [] if np.max(np.abs(state)) > 1 - 1e-9 else ["s:" + array_key(state)]


def _function_keys(gates, total: int, logical: int) -> list[str]:
    keys: list[str] = []
    try:
        keys += _state_key(statevector(gates, total)[: 1 << logical])
        matrix = isometry(gates, total, logical)[: 1 << logical]
        keys.append("u:" + array_key(matrix))
    except MemoryError:  # too large for a functional fingerprint: structure keys remain
        pass
    return keys


def lineage_keys(task: Mapping[str, Any], reference: Mapping[str, Any] | None) -> list[str]:
    logical = task["logical_num_qubits"]
    data = task["input"]["data"]
    keys: list[str] = []
    circuits = [reference] if reference else []
    if task["task_type"] == "circuit_optimization":
        circuits.append(data["original_circuit"])
    elif task["task_type"] == "state_preparation":
        keys += _state_key(np.array([complex(*p) for p in data["amplitudes"]]))
    else:
        matrix = np.array([[complex(*p) for p in row] for row in data["matrix"]])
        keys.append("u:" + array_key(matrix))
        keys += _state_key(matrix[:, 0])
    for circuit in circuits:
        gates = to_gates(circuit)
        keys.append("c:" + circuit_key(gates))
        # A state-preparation reference only fixes the state, not the whole unitary.
        if task["task_type"] != "state_preparation":
            keys += _function_keys(gates, circuit["circuit_num_qubits"], logical)
    return sorted(set(keys))


@lru_cache(maxsize=1)
def benchmark_keys() -> frozenset[str]:
    from benchmarks import get_evaluation_data

    keys: set[str] = set()
    for entry in get_evaluation_data(None).values():
        try:
            if "target_state" in entry:
                keys.update(_state_key(np.asarray(entry["target_state"].data)))
            operator = entry.get("target_operator") or entry.get("original_operator")
            if operator is not None:
                matrix = np.asarray(operator.data)
                keys.add("u:" + array_key(matrix))
                keys.update(_state_key(matrix[:, 0]))
            for name in ("reference_circuit", "original_circuit"):
                circuit = entry.get(name)
                if circuit is not None and all(i.operation.name in
                                               ("h", "x", "y", "z", "s", "t", "tdg", "cx", "cz") for i in circuit.data):
                    keys.add("c:" + circuit_key(from_qiskit(circuit)))
        except MemoryError:
            continue
    return frozenset(keys)


__all__ = ["lineage_keys", "benchmark_keys"]
