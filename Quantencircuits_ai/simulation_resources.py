from __future__ import annotations

from math import ceil, isfinite
from typing import Any

DEFAULT_SIMULATION_MEMORY_BUDGET_BYTES = 2 * 1024**3
DEFAULT_ESTIMATE_SAFETY_FACTOR = 4.0
BYTES_PER_COMPLEX128 = 16

_METHODS = {
    "statevector": lambda n: 2**n,
    "density_matrix": lambda n: 4**n,
    "operator": lambda n: 4**n,
    "superop": lambda n: 16**n,
}


class SimulationResourceError(MemoryError):
    def __init__(self, report: dict[str, Any]):
        self.report = report
        method = report["method"]
        qubits = report["num_qubits"]
        estimated = report["estimated_memory_bytes"]
        budget = report["memory_budget_bytes"]
        super().__init__(
            f"Ressourcenbudget für {method} überschritten: "
            f"geschätzt {format_bytes(estimated)}, "
            f"Budget {format_bytes(budget)} bei {qubits} Qubits."
        )


def format_bytes(value: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB", "PiB")
    amount = value
    unit_index = 0
    remainder = 0
    while amount >= 1024 and unit_index < len(units) - 1:
        amount, remainder = divmod(amount, 1024)
        unit_index += 1
    if unit_index == len(units) - 1 and amount >= 1024:
        return f"{amount} {units[unit_index]}"
    return f"{amount + remainder / 1024:.2f} {units[unit_index]}"


def estimate_simulation_resources(
    num_qubits: int,
    method: str,
    *,
    safety_factor: float = DEFAULT_ESTIMATE_SAFETY_FACTOR,
    simultaneous_objects: int = 1,
) -> dict[str, Any]:
    if isinstance(num_qubits, bool) or not isinstance(num_qubits, int) or num_qubits < 1:
        raise ValueError("num_qubits muss eine positive ganze Zahl sein.")
    if method not in _METHODS:
        raise ValueError(f"Unbekannte Simulationsmethode: {method!r}.")
    if isinstance(simultaneous_objects, bool) or not isinstance(simultaneous_objects, int) or simultaneous_objects < 1:
        raise ValueError("simultaneous_objects muss eine positive ganze Zahl sein.")
    if (
        isinstance(safety_factor, bool)
        or not isinstance(safety_factor, (int, float))
        or not isfinite(float(safety_factor))
        or safety_factor < 1
    ):
        raise ValueError("safety_factor muss eine endliche Zahl mindestens 1 sein.")

    raw_bytes = BYTES_PER_COMPLEX128 * _METHODS[method](num_qubits)
    estimated_bytes = ceil(raw_bytes * float(safety_factor) * simultaneous_objects)
    return {
        "method": method,
        "num_qubits": num_qubits,
        "raw_memory_bytes": raw_bytes,
        "estimated_memory_bytes": estimated_bytes,
        "safety_factor": float(safety_factor),
        "simultaneous_objects": simultaneous_objects,
    }


def check_simulation_resources(
    num_qubits: int,
    method: str,
    *,
    memory_budget_bytes: int | None = None,
    safety_factor: float = DEFAULT_ESTIMATE_SAFETY_FACTOR,
    simultaneous_objects: int = 1,
) -> dict[str, Any]:
    budget = DEFAULT_SIMULATION_MEMORY_BUDGET_BYTES if memory_budget_bytes is None else memory_budget_bytes
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError("memory_budget_bytes muss eine positive ganze Zahl sein.")

    report = estimate_simulation_resources(
        num_qubits,
        method,
        safety_factor=safety_factor,
        simultaneous_objects=simultaneous_objects,
    )
    report["memory_budget_bytes"] = budget
    report["within_budget"] = report["estimated_memory_bytes"] <= budget
    if not report["within_budget"]:
        raise SimulationResourceError(report)
    return report
