"""Unit tests for dataset_schema.py. No Qiskit or model runtime is required."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from dataset_schema import (
    DatasetRelationshipError,
    DatasetSchemaError,
    DuplicateRecordError,
    read_jsonl,
    resolve_task_split,
    validate_candidate,
    validate_dataset_bundle,
    validate_preference_pair,
    validate_solution,
    validate_split_manifest,
    validate_task_record,
    write_jsonl,
)


def make_task(
    task_id: str = "task_state_001",
    *,
    task_type: str = "state_preparation",
    family_id: str = "simple_states",
    split_group_id: str = "simple_states_group_1",
) -> dict:
    if task_type == "state_preparation":
        input_data = {
            "type": "target_state",
            "data": {
                "encoding": "complex_pairs",
                "qubit_order": "qiskit_little_endian",
                "global_phase_irrelevant": True,
                "amplitudes": [[1.0, 0.0], [0.0, 0.0]],
            },
        }
        logical_qubits = 1
    elif task_type == "gate_synthesis":
        input_data = {
            "type": "target_operator",
            "data": {
                "encoding": "complex_pairs",
                "basis_order": "qiskit_little_endian",
                "global_phase_irrelevant": True,
                "matrix": [
                    [[1.0, 0.0], [0.0, 0.0]],
                    [[0.0, 0.0], [1.0, 0.0]],
                ],
            },
        }
        logical_qubits = 1
    else:
        input_data = {
            "type": "original_circuit",
            "data": {
                "original_circuit": {
                    "circuit_num_qubits": 1,
                    "gates": [{"gate": "h", "qubits": [0]}],
                },
                "optimization_target": {
                    "primary_metric": "gate_count",
                    "secondary_metric": "depth",
                    "require_improvement": True,
                },
            },
        }
        logical_qubits = 1

    return {
        "schema_version": "1.0",
        "task_id": task_id,
        "task_type": task_type,
        "description": "Test task.",
        "logical_num_qubits": logical_qubits,
        "constraints": {
            "allowed_gates": ["h", "x", "y", "z", "s", "t", "tdg", "cx", "cz"],
            "ancilla_policy": {
                "allow_ancillas": False,
                "max_ancilla_qubits": 0,
                "must_return_to_zero": True,
            },
            "resource_limits": {"max_gate_count": None, "max_depth": None},
        },
        "input": input_data,
        "metadata": {
            "difficulty": "easy",
            "family_id": family_id,
            "split_group_id": split_group_id,
            "generator_version": "test-1",
        },
    }


def make_candidate(
    candidate_id: str,
    task_id: str,
    *,
    gates: list | None = None,
    functional: bool = True,
    gate_count: int = 1,
    source_type: str = "algorithmic_generator",
) -> dict:
    candidate = {
        "schema_version": "1.0",
        "candidate_id": candidate_id,
        "task_id": task_id,
        "source": {"type": source_type, "generator_version": "test-1"},
        "raw_output": None,
        "parsed_candidate": {
            "circuit_num_qubits": 1,
            "gates": gates if gates is not None else [{"gate": "h", "qubits": [0]}],
        },
        "processing": {
            "status": "evaluated",
            "parse_success": True,
            "validation_success": True,
        },
        "evaluation": {
            "ideal": {
                "evaluation_status": "completed",
                "valid": True,
                "functional": functional,
                "metrics": {"gate_count": gate_count, "circuit_depth": gate_count},
                "errors": [],
            },
            "robustness": {"status": "not_evaluated", "profiles": []},
        },
    }
    return candidate


def make_solution(solution_id: str, task_id: str, candidate_id: str) -> dict:
    return {
        "schema_version": "1.0",
        "solution_id": solution_id,
        "task_id": task_id,
        "candidate_id": candidate_id,
        "acceptance": {"verification_status": "completed", "functional": True},
    }


def make_preference(pair_id: str, task_id: str, chosen: str, rejected: str) -> dict:
    return {
        "schema_version": "1.0",
        "preference_pair_id": pair_id,
        "task_id": task_id,
        "chosen_candidate_id": chosen,
        "rejected_candidate_id": rejected,
        "preference_type": "efficiency",
        "comparison": {
            "primary_metric": "gate_count",
            "chosen_value": 1,
            "rejected_value": 2,
            "reason": "Beide Kandidaten sind korrekt; chosen benötigt weniger Gates.",
        },
        "provenance": {"method": "automatic_evaluator", "policy_version": "0.1"},
    }


def make_manifest(**assignments: str) -> dict:
    if not assignments:
        assignments = {"simple_states_group_1": "train"}
    return {
        "schema_version": "1.0",
        "strategy": "group_holdout",
        "seed": 42,
        "assignments": assignments,
    }


class TestTaskAndSplitValidation(unittest.TestCase):
    def test_valid_task_requires_group_metadata(self):
        task = make_task()
        self.assertEqual(validate_task_record(task)["task_id"], "task_state_001")

    def test_task_without_split_group_is_rejected(self):
        task = make_task()
        del task["metadata"]["split_group_id"]
        with self.assertRaises(DatasetSchemaError):
            validate_task_record(task)

    def test_resolve_group_split(self):
        task = make_task()
        manifest = make_manifest(simple_states_group_1="validation")
        self.assertEqual(resolve_task_split(task, manifest), "validation")

    def test_missing_group_assignment_is_rejected(self):
        with self.assertRaises(DatasetRelationshipError):
            resolve_task_split(make_task(), make_manifest(other_group="train"))

    def test_invalid_split_name_is_rejected(self):
        with self.assertRaises(DatasetSchemaError):
            validate_split_manifest(make_manifest(simple_states_group_1="dev"))


class TestCandidateValidation(unittest.TestCase):
    def test_valid_evaluated_candidate(self):
        candidate = make_candidate("cand_1", "task_state_001")
        self.assertEqual(validate_candidate(candidate)["candidate_id"], "cand_1")

    def test_parse_error_preserves_raw_output(self):
        candidate = {
            "schema_version": "1.0",
            "candidate_id": "cand_bad_json",
            "task_id": "task_state_001",
            "source": {"type": "model", "model_checkpoint": "checkpoint_sft"},
            "raw_output": "{not valid json",
            "parsed_candidate": None,
            "processing": {"status": "parse_error", "parse_success": False, "validation_success": None},
            "evaluation": None,
        }
        self.assertEqual(validate_candidate(candidate)["processing"]["status"], "parse_error")

    def test_invalid_gate_is_rejected(self):
        candidate = make_candidate("cand_bad_gate", "task_state_001", gates=[{"gate": "ccx", "qubits": [0, 1, 2]}])
        with self.assertRaises(DatasetSchemaError):
            validate_candidate(candidate)

    def test_completed_robustness_profile(self):
        candidate = make_candidate("cand_robust", "task_state_001")
        candidate["evaluation"]["robustness"] = {
            "status": "completed",
            "profiles": [{
                "noise_profile_id": "depolarizing_v1",
                "status": "completed",
                "parameters": {"p1": 0.001, "p2": 0.01},
                "metrics": {"noisy_fidelity": 0.98, "fidelity_drop": 0.02},
                "errors": [],
            }],
        }
        self.assertEqual(validate_candidate(candidate)["evaluation"]["robustness"]["status"], "completed")

    def test_not_evaluated_robustness_cannot_have_profiles(self):
        candidate = make_candidate("cand_robust_bad", "task_state_001")
        candidate["evaluation"]["robustness"]["profiles"] = [{"noise_profile_id": "p"}]
        with self.assertRaises(DatasetSchemaError):
            validate_candidate(candidate)


class TestSolutionAndPreferenceValidation(unittest.TestCase):
    def test_valid_solution(self):
        self.assertEqual(
            validate_solution(make_solution("sol_1", "task_state_001", "cand_1"))["solution_id"],
            "sol_1",
        )

    def test_nonfunctional_solution_is_rejected(self):
        solution = make_solution("sol_bad", "task_state_001", "cand_1")
        solution["acceptance"]["functional"] = False
        with self.assertRaises(DatasetSchemaError):
            validate_solution(solution)

    def test_valid_preference_pair(self):
        pair = make_preference("pref_1", "task_state_001", "cand_1", "cand_2")
        self.assertEqual(validate_preference_pair(pair)["preference_type"], "efficiency")

    def test_same_candidate_cannot_be_chosen_and_rejected(self):
        pair = make_preference("pref_bad", "task_state_001", "cand_1", "cand_1")
        with self.assertRaises(DatasetSchemaError):
            validate_preference_pair(pair)


class TestDatasetRelationships(unittest.TestCase):
    def setUp(self):
        self.task = make_task()
        self.candidate_good = make_candidate("cand_good", self.task["task_id"], gate_count=1)
        self.candidate_less_good = make_candidate("cand_less_good", self.task["task_id"], gate_count=2)
        self.manifest = make_manifest(simple_states_group_1="train")


    def test_large_circuit_structure_has_no_global_qubit_cap(self):
        task = make_task(
            "task_large_40q",
            task_type="circuit_optimization",
            family_id="large_registers",
            split_group_id="large_registers_group",
        )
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
        candidate = make_candidate("cand_40q", "task_large_40q", gates=[])
        candidate["parsed_candidate"]["circuit_num_qubits"] = 40
        manifest = make_manifest(large_registers_group="train")

        bundle = validate_dataset_bundle(
            tasks=[task],
            solutions=[],
            candidates=[candidate],
            preferences=[],
            split_manifest=manifest,
        )

        self.assertEqual(bundle["candidates"]["cand_40q"]["parsed_candidate"]["circuit_num_qubits"], 40)

    def test_valid_bundle(self):
        bundle = validate_dataset_bundle(
            tasks=[self.task],
            solutions=[make_solution("sol_1", self.task["task_id"], "cand_good")],
            candidates=[self.candidate_good, self.candidate_less_good],
            preferences=[make_preference("pref_1", self.task["task_id"], "cand_good", "cand_less_good")],
            split_manifest=self.manifest,
        )
        self.assertEqual(bundle["summary"]["task_count"], 1)
        self.assertEqual(bundle["summary"]["candidate_count"], 2)
        self.assertEqual(bundle["summary"]["split_counts"]["train"], 1)

    def test_duplicate_task_id_is_rejected(self):
        with self.assertRaises(DuplicateRecordError):
            validate_dataset_bundle(
                tasks=[self.task, self.task], solutions=[], candidates=[], preferences=[], split_manifest=self.manifest
            )

    def test_candidate_cannot_reference_unknown_task(self):
        candidate = make_candidate("cand_orphan", "missing_task")
        with self.assertRaises(DatasetRelationshipError):
            validate_dataset_bundle(
                tasks=[self.task], solutions=[], candidates=[candidate], preferences=[], split_manifest=self.manifest
            )

    def test_candidate_must_obey_its_task_allowed_gates(self):
        restricted_task = make_task()
        restricted_task["constraints"]["allowed_gates"] = ["h"]
        candidate = make_candidate(
            "cand_disallowed", restricted_task["task_id"],
            gates=[{"gate": "x", "qubits": [0]}],
        )
        with self.assertRaises(DatasetRelationshipError):
            validate_dataset_bundle(
                tasks=[restricted_task],
                solutions=[],
                candidates=[candidate],
                preferences=[],
                split_manifest=self.manifest,
            )

    def test_solution_must_reference_functionally_verified_candidate(self):
        bad = make_candidate("cand_wrong", self.task["task_id"], functional=False)
        with self.assertRaises(DatasetRelationshipError):
            validate_dataset_bundle(
                tasks=[self.task],
                solutions=[make_solution("sol_bad", self.task["task_id"], "cand_wrong")],
                candidates=[bad], preferences=[], split_manifest=self.manifest,
            )

    def test_preference_candidates_must_share_task(self):
        other_task = make_task("task_other", family_id="other_family", split_group_id="other_group")
        other_candidate = make_candidate("cand_other", "task_other")
        manifest = make_manifest(simple_states_group_1="train", other_group="test")
        with self.assertRaises(DatasetRelationshipError):
            validate_dataset_bundle(
                tasks=[self.task, other_task],
                solutions=[],
                candidates=[self.candidate_good, other_candidate],
                preferences=[make_preference("pref_cross", self.task["task_id"], "cand_good", "cand_other")],
                split_manifest=manifest,
            )

    def test_split_group_cannot_mix_families(self):
        other_task = make_task("task_other", family_id="different_family", split_group_id="simple_states_group_1")
        with self.assertRaises(DatasetRelationshipError):
            validate_dataset_bundle(
                tasks=[self.task, other_task], solutions=[], candidates=[], preferences=[], split_manifest=self.manifest
            )

    def test_optimization_solution_needs_objective_satisfied(self):
        opt_task = make_task("opt_task", task_type="circuit_optimization", family_id="opt", split_group_id="opt_group")
        candidate = make_candidate("opt_candidate", "opt_task")
        with self.assertRaises(DatasetRelationshipError):
            validate_dataset_bundle(
                tasks=[opt_task],
                solutions=[make_solution("opt_solution", "opt_task", "opt_candidate")],
                candidates=[candidate], preferences=[], split_manifest=make_manifest(opt_group="train"),
            )


class TestJsonlIO(unittest.TestCase):
    def test_write_and_read_jsonl(self):
        records = [
            {"id": "one", "value": 1},
            {"id": "two", "value": 2},
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "nested" / "records.jsonl"
            written = write_jsonl(path, records)
            loaded = read_jsonl(path)
        self.assertEqual(written, 2)
        self.assertEqual(loaded, records)

    def test_invalid_jsonl_line_reports_line_number(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "bad.jsonl"
            path.write_text('{"ok": true}\n{bad json}\n', encoding="utf-8")
            with self.assertRaisesRegex(DatasetSchemaError, "Zeile 2"):
                read_jsonl(path)

    def test_nan_is_rejected_when_writing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "nan.jsonl"
            with self.assertRaises(DatasetSchemaError):
                write_jsonl(path, [{"value": float("nan")}])
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
