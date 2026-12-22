"""Tests for training_interface.py.

The tests cover task JSON, shared prompts, candidate parsing/validation,
evaluation routing and feedback. Qiskit integration tests are skipped when
Qiskit is unavailable.
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

from simulation_resources import SimulationResourceError

from training_interface import (
    CandidateFormatError,
    TaskFormatError,
    TrainingInterface,
    validate_task,
)


SQRT_HALF = 1 / math.sqrt(2)


def state_task() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "task_id": "state_plus_1q",
        "task_type": "state_preparation",
        "description": "Erzeuge den Zustand |+>.",
        "logical_num_qubits": 1,
        "constraints": {
            "allowed_gates": ["h", "x", "y", "z", "s", "t", "tdg", "cx", "cz"],
            "ancilla_policy": {
                "allow_ancillas": False,
                "max_ancilla_qubits": 0,
                "must_return_to_zero": True,
            },
            "resource_limits": {"max_gate_count": None, "max_depth": None},
        },
        "input": {
            "type": "target_state",
            "data": {
                "encoding": "complex_pairs",
                "qubit_order": "qiskit_little_endian",
                "global_phase_irrelevant": True,
                "amplitudes": [[SQRT_HALF, 0.0], [SQRT_HALF, 0.0]],
            },
        },
        "metadata": {"difficulty": "sanity", "split": "train"},
    }


def gate_task() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "task_id": "x_synthesis_1q",
        "task_type": "gate_synthesis",
        "description": "Synthetisiere das Pauli-X-Gate.",
        "logical_num_qubits": 1,
        "constraints": {
            "allowed_gates": ["x", "h", "z"],
            "ancilla_policy": {"allow_ancillas": False, "max_ancilla_qubits": 0, "must_return_to_zero": True},
            "resource_limits": {"max_gate_count": None, "max_depth": None},
        },
        "input": {
            "type": "target_operator",
            "data": {
                "encoding": "complex_pairs",
                "basis_order": "qiskit_little_endian",
                "global_phase_irrelevant": True,
                "matrix": [
                    [[0.0, 0.0], [1.0, 0.0]],
                    [[1.0, 0.0], [0.0, 0.0]],
                ],
            },
        },
    }


def optimization_task() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "task_id": "cancel_h_1q",
        "task_type": "circuit_optimization",
        "description": "Vereinfache H gefolgt von H.",
        "logical_num_qubits": 1,
        "constraints": {
            "allowed_gates": ["h", "x", "z"],
            "ancilla_policy": {"allow_ancillas": False, "max_ancilla_qubits": 0, "must_return_to_zero": True},
            "resource_limits": {"max_gate_count": None, "max_depth": None},
        },
        "input": {
            "type": "original_circuit",
            "data": {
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
        },
    }


class TestTaskHandling(unittest.TestCase):
    def setUp(self):
        self.interface = TrainingInterface()

    def test_validate_three_task_types(self):
        self.assertEqual(validate_task(state_task())["task_type"], "state_preparation")
        self.assertEqual(validate_task(gate_task())["task_type"], "gate_synthesis")
        self.assertEqual(validate_task(optimization_task())["task_type"], "circuit_optimization")

    def test_evaluate_candidate_returns_resource_status_for_large_dense_task(self):
        task = gate_task()
        task["logical_num_qubits"] = 13
        task["input"]["data"]["matrix"] = [[] for _ in range(2**13)]

        result = self.interface.evaluate_candidate(
            task,
            {"circuit_num_qubits": 13, "gates": []},
        )

        self.assertEqual(result["evaluation_status"], "resource_limit_exceeded")
        self.assertEqual(result["resource_estimate"]["method"], "operator")

    def test_large_dense_gate_target_is_stopped_by_memory_estimate(self):
        task = gate_task()
        task["logical_num_qubits"] = 13
        task["input"]["data"]["matrix"] = [[] for _ in range(2**13)]

        with self.assertRaises(SimulationResourceError):
            validate_task(task)

    def test_task_and_candidate_allow_twenty_logical_and_twenty_ancilla_qubits(self):
        task = optimization_task()
        task["logical_num_qubits"] = 20
        task["constraints"]["ancilla_policy"] = {
            "allow_ancillas": True,
            "max_ancilla_qubits": 20,
            "must_return_to_zero": True,
        }
        task["input"]["data"]["original_circuit"] = {
            "circuit_num_qubits": 20,
            "gates": [],
        }
        candidate = {
            "circuit_num_qubits": 40,
            "gates": [{"gate": "h", "qubits": [39]}],
        }

        normalized_task = validate_task(task)
        normalized_candidate = self.interface.validate_candidate(candidate, normalized_task)

        self.assertEqual(normalized_task["logical_num_qubits"], 20)
        self.assertEqual(normalized_candidate["circuit_num_qubits"], 40)

    def test_model_input_has_same_outer_keys_and_hides_internal_fields(self):
        expected = {"task_type", "description", "logical_num_qubits", "constraints", "input"}
        model_tasks = [
            self.interface.task_for_model(state_task()),
            self.interface.task_for_model(gate_task()),
            self.interface.task_for_model(optimization_task()),
        ]
        for model_task in model_tasks:
            self.assertEqual(set(model_task), expected)
            self.assertNotIn("task_id", model_task)
            self.assertNotIn("metadata", model_task)

    def test_build_prompt_uses_same_message_roles(self):
        for task in (state_task(), gate_task(), optimization_task()):
            messages = self.interface.build_prompt(task)
            self.assertEqual([message["role"] for message in messages], ["system", "user"])
            payload = json.loads(messages[1]["content"].split("\n\n", 1)[1])
            self.assertEqual(set(payload), {"task_type", "description", "logical_num_qubits", "constraints", "input"})

    def test_load_task_and_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "one.json"
            path.write_text(json.dumps(state_task()), encoding="utf-8")
            self.assertEqual(self.interface.load_task(path)["task_id"], "state_plus_1q")
            self.assertEqual(len(self.interface.load_tasks(temp_dir)), 1)

    def test_duplicate_task_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            for name in ("a.json", "b.json"):
                Path(temp_dir, name).write_text(json.dumps(state_task()), encoding="utf-8")
            with self.assertRaises(TaskFormatError):
                self.interface.load_tasks(temp_dir)

    def test_task_rejects_unexpected_top_level_fields(self):
        task = state_task()
        task["solution"] = {"circuit_num_qubits": 1, "gates": []}
        with self.assertRaises(TaskFormatError):
            validate_task(task)

    def test_task_rejects_non_normalized_state(self):
        task = state_task()
        task["input"]["data"]["amplitudes"] = [[1.0, 0.0], [1.0, 0.0]]
        with self.assertRaises(TaskFormatError):
            validate_task(task)

    def test_task_rejects_non_unitary_operator(self):
        task = gate_task()
        task["input"]["data"]["matrix"] = [
            [[1.0, 0.0], [1.0, 0.0]],
            [[0.0, 0.0], [0.0, 0.0]],
        ]
        with self.assertRaises(TaskFormatError):
            validate_task(task)


class TestCandidateHandlingAndEvaluation(unittest.TestCase):
    def setUp(self):
        self.interface = TrainingInterface()

    def test_parse_plain_json_and_code_fence(self):
        candidate = {"circuit_num_qubits": 1, "gates": [{"gate": "h", "qubits": [0]}]}
        self.assertEqual(self.interface.parse_candidate(json.dumps(candidate)), candidate)
        self.assertEqual(self.interface.parse_candidate("```json\n" + json.dumps(candidate) + "\n```"), candidate)

    def test_parse_rejects_explanatory_text(self):
        with self.assertRaises(CandidateFormatError):
            self.interface.parse_candidate("Hier ist die Lösung: {\"circuit_num_qubits\":1,\"gates\":[]}")

    def test_candidate_checks_gate_allowlist_and_arity(self):
        task = gate_task()
        with self.assertRaises(CandidateFormatError):
            self.interface.validate_candidate(
                {"circuit_num_qubits": 1, "gates": [{"gate": "t", "qubits": [0]}]}, task
            )
        with self.assertRaises(CandidateFormatError):
            self.interface.validate_candidate(
                {"circuit_num_qubits": 1, "gates": [{"gate": "cx", "qubits": [0]}]}, task
            )

    def test_candidate_rejects_extra_fields_and_bad_qubit_index(self):
        with self.assertRaises(CandidateFormatError):
            self.interface.validate_candidate(
                {"circuit_num_qubits": 1, "gates": [], "python": "bad"}, state_task()
            )
        with self.assertRaises(CandidateFormatError):
            self.interface.validate_candidate(
                {"circuit_num_qubits": 1, "gates": [{"gate": "h", "qubits": [1]}]}, state_task()
            )

    def test_interface_excludes_training_algorithm_and_model_helpers(self):
        forbidden = (
            "build_sft_messages",
            "format_preference_example",
            "render_messages",
            "tokenize_messages",
            "generate",
        )
        for name in forbidden:
            self.assertFalse(hasattr(self.interface, name), name)

    def test_optimization_secondary_metric_only_breaks_primary_tie(self):
        task = optimization_task()
        raw = {
            "function_preserved": True,
            "original_gate_count": 4,
            "optimized_gate_count": 4,
            "original_depth": 3,
            "optimized_depth": 2,
        }
        result = TrainingInterface._optimization_result(task, raw)
        self.assertTrue(result["metric_improved"])
        self.assertTrue(result["objective_satisfied"])

        raw["optimized_gate_count"] = 5
        result = TrainingInterface._optimization_result(task, raw)
        self.assertFalse(result["metric_improved"])
        self.assertFalse(result["objective_satisfied"])

    def test_optimization_improvement_requires_function_preservation(self):
        task = optimization_task()
        raw = {
            "function_preserved": False,
            "original_gate_count": 4,
            "optimized_gate_count": 1,
            "original_depth": 3,
            "optimized_depth": 1,
        }
        result = TrainingInterface._optimization_result(task, raw)
        self.assertTrue(result["metric_improved"])
        self.assertFalse(result["objective_satisfied"])

    def test_bad_output_returns_structured_invalid_result_without_qiskit(self):
        result = self.interface.evaluate_candidate(state_task(), "Das ist kein JSON")
        self.assertEqual(result["evaluation_status"], "invalid_output")
        self.assertFalse(result["valid"])
        self.assertFalse(result["functional"])

    def test_build_feedback_uses_generic_evaluation_result(self):
        interface = TrainingInterface()
        feedback = interface.build_feedback(
            state_task(),
            {
                "evaluation_status": "completed",
                "valid": True,
                "functional": False,
                "metrics": {"fidelity": 0.8, "gate_count": 3},
                "errors": [],
            },
        )
        self.assertEqual(feedback["role"], "user")
        self.assertIn("Funktion erfüllt: False", feedback["content"])
        self.assertIn("fidelity: 0.8", feedback["content"])

    def test_evaluator_is_called_without_benchmark_dependencies(self):
        captured = {}

        class FakeCircuit:
            pass

        def fake_evaluator(task_type, circuit, **kwargs):
            captured["task_type"] = task_type
            captured["circuit"] = circuit
            captured["kwargs"] = kwargs
            return {
                "task": "circuit_optimization",
                "valid": True,
                "function_preserved": True,
                "logical_num_qubits": 1,
                "circuit_num_qubits": 1,
                "ancilla_count": 0,
                "gate_count": 0,
                "one_qubit_gate_count": 0,
                "two_qubit_gate_count": 0,
                "circuit_depth": 0,
                "gate_counts": {},
                "original_gate_count": 2,
                "optimized_gate_count": 0,
                "gate_reduction": 2,
                "original_depth": 2,
                "optimized_depth": 0,
                "depth_reduction": 2,
                "errors": [],
            }

        interface = TrainingInterface(evaluator_fn=fake_evaluator)
        interface.candidate_to_circuit = lambda candidate, task: FakeCircuit()
        candidate = {"circuit_num_qubits": 1, "gates": []}
        result = interface.evaluate_candidate(optimization_task(), candidate)

        self.assertEqual(result["evaluation_status"], "completed")
        self.assertTrue(result["valid"])
        self.assertTrue(result["functional"])
        self.assertTrue(result["optimization"]["objective_satisfied"])
        self.assertEqual(captured["task_type"], "circuit_optimization")
        self.assertIsInstance(captured["kwargs"]["original_circuit"], FakeCircuit)
        self.assertNotIn("benchmark_id", captured["kwargs"])


try:
    import qiskit  # noqa: F401
    HAS_QISKIT = True
except ImportError:
    HAS_QISKIT = False


class TestResourceFeedback(unittest.TestCase):
    def test_build_feedback_explains_resource_limit(self):
        feedback = TrainingInterface().build_feedback(
            state_task(),
            {
                "evaluation_status": "resource_limit_exceeded",
                "resource_estimate": {
                    "method": "superop",
                    "estimated_memory_bytes": 4096,
                    "memory_budget_bytes": 1024,
                },
                "errors": ["budget exceeded"],
            },
        )
        self.assertIn("Speicherbedarf", feedback["content"])
        self.assertIn("superop", feedback["content"])


@unittest.skipUnless(HAS_QISKIT, "Qiskit ist in dieser Python-Umgebung nicht installiert.")
class TestQiskitIntegration(unittest.TestCase):
    def setUp(self):
        self.interface = TrainingInterface()

    def test_state_preparation_evaluation(self):
        candidate = {"circuit_num_qubits": 1, "gates": [{"gate": "h", "qubits": [0]}]}
        result = self.interface.evaluate_candidate(state_task(), candidate)
        self.assertEqual(result["evaluation_status"], "completed")
        self.assertTrue(result["valid"])
        self.assertTrue(result["functional"])
        self.assertAlmostEqual(result["metrics"]["fidelity"], 1.0, places=8)

    def test_gate_synthesis_evaluation(self):
        candidate = {"circuit_num_qubits": 1, "gates": [{"gate": "x", "qubits": [0]}]}
        result = self.interface.evaluate_candidate(gate_task(), candidate)
        self.assertEqual(result["evaluation_status"], "completed")
        self.assertTrue(result["valid"])
        self.assertTrue(result["functional"])

    def test_circuit_optimization_evaluation(self):
        candidate = {"circuit_num_qubits": 1, "gates": []}
        result = self.interface.evaluate_candidate(optimization_task(), candidate)
        self.assertEqual(result["evaluation_status"], "completed")
        self.assertTrue(result["valid"])
        self.assertTrue(result["functional"])
        self.assertTrue(result["optimization"]["objective_satisfied"])

    def test_simulation_resource_error_has_own_status(self):
        def limited_evaluator(*args, **kwargs):
            raise SimulationResourceError({
                "method": "statevector",
                "num_qubits": 30,
                "raw_memory_bytes": 1 << 34,
                "estimated_memory_bytes": 1 << 36,
                "safety_factor": 4.0,
                "simultaneous_objects": 1,
                "memory_budget_bytes": 1 << 30,
                "within_budget": False,
            })

        interface = TrainingInterface(evaluator_fn=limited_evaluator)
        candidate = {"circuit_num_qubits": 1, "gates": [{"gate": "h", "qubits": [0]}]}
        result = interface.evaluate_candidate(state_task(), candidate)
        self.assertEqual(result["evaluation_status"], "resource_limit_exceeded")
        self.assertEqual(result["resource_estimate"]["method"], "statevector")

    def test_resource_limit_is_enforced_by_interface(self):
        task = state_task()
        task["constraints"]["resource_limits"]["max_gate_count"] = 0
        candidate = {"circuit_num_qubits": 1, "gates": [{"gate": "h", "qubits": [0]}]}
        result = self.interface.evaluate_candidate(task, candidate)
        self.assertFalse(result["valid"])
        self.assertTrue(result["evaluator_valid"])
        self.assertTrue(result["functional"])
        self.assertFalse(result["resource_compliant"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
