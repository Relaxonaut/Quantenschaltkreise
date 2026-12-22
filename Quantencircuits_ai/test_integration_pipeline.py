"""Final integration smoke test for TrainingInterface + evaluator + simulator.

Run from the project directory with its normal Python environment:
    python test_integration_pipeline.py

This test does not modify evaluator.py or any project module.
"""

from __future__ import annotations

from functools import partial
import math
import json
import sys
import traceback
from typing import Any

from evaluator import evaluate
from training_interface import TrainingInterface


NOISE_PROFILE = {
    "profile_id": "integration_smoke_test",
    "p_1q": 0.001,
    "p_2q": 0.01,
}

ALLOWED_GATES = ["h", "x", "y", "z", "s", "t", "tdg", "cx", "cz"]


def make_task(
    *,
    task_id: str,
    task_type: str,
    description: str,
    input_type: str,
    input_data: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "task_id": task_id,
        "task_type": task_type,
        "description": description,
        "logical_num_qubits": 1,
        "constraints": {
            "allowed_gates": ALLOWED_GATES,
            "ancilla_policy": {
                "allow_ancillas": False,
                "max_ancilla_qubits": 0,
                "must_return_to_zero": True,
            },
            "resource_limits": {
                "max_gate_count": None,
                "max_depth": None,
            },
        },
        "input": {"type": input_type, "data": input_data},
        "metadata": {
            "family_id": "integration_smoke_test",
            "split_group_id": f"integration_smoke_test_{task_type}",
        },
    }


def build_cases() -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    inv_sqrt_2 = 1.0 / math.sqrt(2.0)

    state_task = make_task(
        task_id="integration_state_plus",
        task_type="state_preparation",
        description="Präpariere den Ein-Qubit-Zustand |+>.",
        input_type="target_state",
        input_data={
            "encoding": "complex_pairs",
            "qubit_order": "qiskit_little_endian",
            "global_phase_irrelevant": True,
            "amplitudes": [[inv_sqrt_2, 0.0], [inv_sqrt_2, 0.0]],
        },
    )
    state_candidate = {
        "circuit_num_qubits": 1,
        "gates": [{"gate": "h", "qubits": [0]}],
    }

    gate_task = make_task(
        task_id="integration_gate_x",
        task_type="gate_synthesis",
        description="Synthetisiere die Ein-Qubit-X-Operation.",
        input_type="target_operator",
        input_data={
            "encoding": "complex_pairs",
            "basis_order": "qiskit_little_endian",
            "global_phase_irrelevant": True,
            "matrix": [
                [[0.0, 0.0], [1.0, 0.0]],
                [[1.0, 0.0], [0.0, 0.0]],
            ],
        },
    )
    gate_candidate = {
        "circuit_num_qubits": 1,
        "gates": [{"gate": "x", "qubits": [0]}],
    }

    optimization_task = make_task(
        task_id="integration_optimization_hh",
        task_type="circuit_optimization",
        description="Optimiere H gefolgt von H zu einer äquivalenten Schaltung.",
        input_type="original_circuit",
        input_data={
            "original_circuit": {
                "circuit_num_qubits": 1,
                "gates": [
                    {"gate": "h", "qubits": [0]},
                    {"gate": "h", "qubits": [0]},
                ],
            },
            "optimization_target": {
                "primary_metric": "gate_count",
                "secondary_metric": "depth",
                "require_improvement": True,
            },
        },
    )
    optimization_candidate = {
        "circuit_num_qubits": 1,
        "gates": [],
    }

    return [
        ("state_preparation", state_task, state_candidate),
        ("gate_synthesis", gate_task, gate_candidate),
        ("circuit_optimization", optimization_task, optimization_candidate),
    ]


def require(condition: bool, message: str, result: dict[str, Any]) -> None:
    if not condition:
        print("\nFEHLER:", message)
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
        raise AssertionError(message)


def run() -> None:
    # Ideal path: TrainingInterface loads evaluator.evaluate normally.
    ideal_interface = TrainingInterface()

    # Noise path: inject the existing evaluator with a fixed noise profile.
    # evaluate_candidate itself currently has no noise_profile parameter.
    noisy_evaluator = partial(evaluate, noise_profile=NOISE_PROFILE)
    noisy_interface = TrainingInterface(evaluator_fn=noisy_evaluator)

    cases = build_cases()
    print("Finaler Integrationstest: TrainingInterface + evaluator + simulator")
    print(f"Rauschprofil: {NOISE_PROFILE}")

    for label, task, candidate in cases:
        print(f"\n--- {label}: ideale Bewertung ---")
        ideal_result = ideal_interface.evaluate_candidate(task, candidate)
        require(
            ideal_result.get("evaluation_status") == "completed",
            f"{label}: ideale Evaluation nicht abgeschlossen",
            ideal_result,
        )
        require(
            ideal_result.get("valid") is True,
            f"{label}: Kandidat wurde nicht als gültig bewertet",
            ideal_result,
        )
        require(
            ideal_result.get("functional") is True,
            f"{label}: Kandidat wurde nicht als funktional korrekt bewertet",
            ideal_result,
        )
        ideal_metrics = ideal_result.get("metrics") or {}
        fidelity = ideal_metrics.get("fidelity")
        if fidelity is None:
            fidelity = ideal_metrics.get("isometry_fidelity")
        require(
            fidelity is not None and fidelity >= 0.999,
            f"{label}: Fidelity fehlt oder liegt unter 0.999",
            ideal_result,
        )
        print(
            "IDEAL OK | fidelity=", fidelity,
            "| gates=", ideal_metrics.get("gate_count"),
            "| depth=", ideal_metrics.get("circuit_depth"),
        )

        print(f"--- {label}: Robustheitsbewertung ---")
        noisy_result = noisy_interface.evaluate_candidate(task, candidate)
        require(
            noisy_result.get("evaluation_status") == "completed",
            f"{label}: Evaluation mit Rauschprofil nicht abgeschlossen",
            noisy_result,
        )
        require(
            noisy_result.get("valid") is True and noisy_result.get("functional") is True,
            f"{label}: Kandidat ist im idealen Teil der Rauschbewertung nicht gültig/funktional",
            noisy_result,
        )
        robustness = (noisy_result.get("details") or {}).get("robustness")
        require(
            isinstance(robustness, dict),
            f"{label}: Evaluator lieferte kein Robustheitsergebnis",
            noisy_result,
        )
        require(
            robustness.get("status") == "completed",
            f"{label}: Robustheitsbewertung hat Status {robustness.get('status')!r}",
            noisy_result,
        )
        require(
            robustness.get("noise_profile_id") == NOISE_PROFILE["profile_id"],
            f"{label}: noise_profile_id fehlt oder ist falsch",
            noisy_result,
        )
        print("ROBUSTHEIT OK |", json.dumps(robustness, ensure_ascii=False, default=str))

    print("\nALLE 6 INTEGRATIONSPRÜFUNGEN ERFOLGREICH.")
    print("Alle drei Aufgabentypen bestehen Ideal- und Robustheitsbewertung.")


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
