"""Focused tests for storage, candidate transformations and preference rules."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from candidate_factory import CandidateFactory
from dataset_store import DatasetStore
from preference_builder import PreferenceBuilder
from evaluation_pipeline import EvaluationPipeline
from continuous_generator import ContinuousGenerator
from dataset_export import DatasetExporter
from dataset_report import DatasetReporter


ALLOWED = ["h", "x", "y", "z", "s", "t", "tdg", "cx", "cz"]


def make_task(task_id: str, group_id: str) -> dict:
    return {
        "schema_version": "1.0",
        "task_id": task_id,
        "task_type": "state_preparation",
        "description": "Prepare the zero state.",
        "logical_num_qubits": 1,
        "constraints": {
            "allowed_gates": ALLOWED,
            "ancilla_policy": {"allow_ancillas": False, "max_ancilla_qubits": 0, "must_return_to_zero": True},
            "resource_limits": {"max_gate_count": None, "max_depth": None},
        },
        "input": {"type": "target_state", "data": {
            "encoding": "complex_pairs", "qubit_order": "qiskit_little_endian",
            "global_phase_irrelevant": True, "amplitudes": [[1.0, 0.0], [0.0, 0.0]],
        }},
        "metadata": {"family_id": "state_zero", "split_group_id": group_id},
    }


def make_candidate(candidate_id: str, task_id: str, gate_count: int, *, functional: bool = True) -> dict:
    gates = [{"gate": "h", "qubits": [0]} for _ in range(gate_count)]
    return {
        "schema_version": "1.0",
        "candidate_id": candidate_id,
        "task_id": task_id,
        "source": {"type": "reference" if candidate_id.endswith("good") else "transformation", "notes": "test candidate"},
        "raw_output": '{"circuit_num_qubits":1,"gates":[]}',
        "parsed_candidate": {"circuit_num_qubits": 1, "gates": gates},
        "processing": {"status": "evaluated", "parse_success": True, "validation_success": True},
        "evaluation": {
            "ideal": {"evaluation_status": "completed", "valid": True, "functional": functional,
                      "metrics": {"gate_count": gate_count, "two_qubit_gate_count": 0,
                                  "circuit_depth": gate_count, "ancilla_count": 0}, "errors": []},
            "robustness": {"status": "not_evaluated", "profiles": []},
        },
    }


class CandidateFactoryTests(unittest.TestCase):
    def test_reference_is_first_and_variants_are_valid_shape(self):
        task = make_task("task_1", "group_1")
        reference = {"circuit_num_qubits": 1, "gates": [{"gate": "h", "qubits": [0]}]}
        proposals = CandidateFactory(max_candidates=4).generate_candidates(task, reference)
        self.assertEqual(proposals[0].variant_name, "reference")
        self.assertGreaterEqual(len(proposals), 2)
        for proposal in proposals:
            self.assertIsInstance(proposal.raw_output, str)

    def test_t_gate_identity_uses_eight_repetitions(self):
        task = make_task("task_1", "group_1")
        reference = {"circuit_num_qubits": 1, "gates": []}
        factory = CandidateFactory(max_candidates=2)
        proposals = factory.generate_candidates(task, reference)
        import json
        transformed = json.loads(proposals[1].raw_output)
        if "T^8 identity" in proposals[1].variant_name:
            self.assertEqual(len(transformed["gates"]), 8)


class StoreAndPreferenceTests(unittest.TestCase):
    def test_group_split_persists_and_reopens(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = DatasetStore(tmp, seed=7)
            task = store.add_task(make_task("task_1", "shared_group"))
            assigned = store.split_for_task(task)
            reopened = DatasetStore(tmp, seed=999)
            self.assertEqual(reopened.split_for_task(task), assigned)
            self.assertEqual(reopened.split_manifest["seed"], 7)

    def test_bundle_and_strict_efficiency_preference(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = DatasetStore(tmp, seed=42)
            task = store.add_task(make_task("task_1", "group_1"))
            good = store.add_candidate(make_candidate("candidate_good", "task_1", 1))
            less_good = store.add_candidate(make_candidate("candidate_other", "task_1", 2))
            solution = {
                "schema_version": "1.0", "solution_id": "solution_1", "task_id": "task_1",
                "candidate_id": good["candidate_id"],
                "acceptance": {"verification_status": "completed", "functional": True},
            }
            store.add_solution(solution)
            pairs = PreferenceBuilder().build_for_task(task, [good, less_good])
            efficiency = [pair for pair in pairs if pair["preference_type"] == "efficiency"]
            self.assertEqual(len(efficiency), 1)
            self.assertEqual(efficiency[0]["chosen_candidate_id"], "candidate_good")
            store.add_preference(efficiency[0])
            summary = store.validate_all()["summary"]
            self.assertEqual(summary["task_count"], 1)
            self.assertEqual(summary["candidate_count"], 2)
            self.assertEqual(summary["solution_count"], 1)
            self.assertEqual(summary["preference_pair_count"], 1)


class EvaluationPipelineTests(unittest.TestCase):
    def test_noise_profile_is_captured_in_schema_record(self):
        calls = []

        def fake_evaluator(task_name, circuit, **kwargs):
            calls.append(task_name)
            result = {
                "valid": True,
                "functional": True,
                "fidelity": 1.0,
                "logical_num_qubits": 1,
                "circuit_num_qubits": 1,
                "ancilla_count": 0,
                "gate_count": 0,
                "one_qubit_gate_count": 0,
                "two_qubit_gate_count": 0,
                "circuit_depth": 0,
                "gate_counts": {},
                "errors": [],
            }
            if "noise_profile" in kwargs:
                result["robustness"] = {
                    "status": "completed",
                    "p_1q": kwargs["noise_profile"]["p_1q"],
                    "p_2q": kwargs["noise_profile"]["p_2q"],
                    "noisy_fidelity": 0.99,
                    "fidelity_drop": 0.01,
                    "noise_profile_id": kwargs["noise_profile"]["profile_id"],
                }
            return result

        pipeline = EvaluationPipeline(
            evaluator_fn=fake_evaluator,
            noise_profiles=[{"profile_id": "test_noise", "p_1q": 0.001, "p_2q": 0.01}],
        )
        task = make_task("task_eval", "group_eval")
        record, outcome = pipeline.process_candidate(
            task,
            {"circuit_num_qubits": 1, "gates": []},
            candidate_id="candidate_eval",
            source={"type": "reference", "notes": "pipeline test"},
        )
        self.assertEqual(record["processing"]["status"], "evaluated")
        self.assertEqual(record["evaluation"]["robustness"]["status"], "completed")
        self.assertEqual(record["evaluation"]["robustness"]["profiles"][0]["noise_profile_id"], "test_noise")
        self.assertTrue(outcome["functional"])
        self.assertEqual(len(calls), 2)  # ideal plus one profile-specific evaluator call


class ContinuousPipelineTests(unittest.TestCase):
    def test_three_task_types_store_export_and_report(self):
        def task_base(task_id, task_type, input_type, input_data, family, group):
            return {
                "schema_version": "1.0", "task_id": task_id, "task_type": task_type,
                "description": f"Test task: {task_type}", "logical_num_qubits": 1,
                "constraints": {
                    "allowed_gates": ALLOWED,
                    "ancilla_policy": {"allow_ancillas": False, "max_ancilla_qubits": 0, "must_return_to_zero": True},
                    "resource_limits": {"max_gate_count": None, "max_depth": None},
                },
                "input": {"type": input_type, "data": input_data},
                "metadata": {"family_id": family, "split_group_id": group},
            }

        def state_generator(rng, difficulty):
            task = make_task("loop_state", "loop_state_group")
            return {"task": task, "reference_candidate": {"circuit_num_qubits": 1, "gates": []}}

        def gate_generator(rng, difficulty):
            matrix = [[[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]]]
            task = task_base(
                "loop_gate", "gate_synthesis", "target_operator",
                {"encoding": "complex_pairs", "basis_order": "qiskit_little_endian",
                 "global_phase_irrelevant": True, "matrix": matrix},
                "loop_gate_family", "loop_gate_group",
            )
            return {"task": task, "reference_candidate": {"circuit_num_qubits": 1, "gates": []}}

        def optimization_generator(rng, difficulty):
            task = task_base(
                "loop_optimization", "circuit_optimization", "original_circuit",
                {"original_circuit": {"circuit_num_qubits": 1, "gates": [
                    {"gate": "h", "qubits": [0]}, {"gate": "h", "qubits": [0]},
                ]}, "optimization_target": {"primary_metric": "gate_count", "secondary_metric": "depth", "require_improvement": True}},
                "loop_opt_family", "loop_opt_group",
            )
            return {"task": task, "reference_candidate": {"circuit_num_qubits": 1, "gates": []}}

        def fake_evaluator(task_name, circuit, **kwargs):
            count = len(circuit.data)
            result = {
                "valid": True, "functional": True, "function_preserved": True,
                "fidelity": 1.0, "isometry_fidelity": 1.0,
                "logical_num_qubits": 1, "circuit_num_qubits": 1, "ancilla_count": 0,
                "gate_count": count, "one_qubit_gate_count": count,
                "two_qubit_gate_count": 0, "circuit_depth": count,
                "gate_counts": {}, "errors": [],
            }
            if task_name == "circuit_optimization":
                original_count = len(kwargs["original_circuit"].data)
                result.update({"original_gate_count": original_count, "optimized_gate_count": count,
                               "original_depth": original_count, "optimized_depth": count})
            if "noise_profile" in kwargs:
                result["robustness"] = {
                    "status": "completed", "p_1q": kwargs["noise_profile"]["p_1q"],
                    "p_2q": kwargs["noise_profile"]["p_2q"], "noisy_fidelity": 0.99,
                    "fidelity_drop": 0.01, "noise_profile_id": kwargs["noise_profile"]["profile_id"],
                }
            return result

        with tempfile.TemporaryDirectory() as tmp:
            store = DatasetStore(Path(tmp) / "dataset")
            evaluator = EvaluationPipeline(
                evaluator_fn=fake_evaluator,
                noise_profiles=[{"profile_id": "test_profile", "p_1q": 0.001, "p_2q": 0.01}],
            )
            generator = ContinuousGenerator(
                task_generators={
                    "state_preparation": state_generator,
                    "gate_synthesis": gate_generator,
                    "circuit_optimization": optimization_generator,
                },
                store=store,
                evaluation_pipeline=evaluator,
                candidate_factory=CandidateFactory(max_candidates=2),
                preference_builder=PreferenceBuilder(),
                seed=11,
            )
            result = generator.run(max_tasks=3)
            self.assertEqual(result["tasks_generated"], 3)
            self.assertEqual(result["tasks_by_type"], {
                "state_preparation": 1, "gate_synthesis": 1, "circuit_optimization": 1,
            })
            bundle = store.validate_all()["summary"]
            self.assertEqual(bundle["task_count"], 3)
            self.assertEqual(bundle["solution_count"], 3)
            exported = DatasetExporter(store).export_all(Path(tmp) / "exports")
            self.assertEqual(sum(value for key, value in exported.items() if key.startswith("sft_")), 3)
            report = DatasetReporter(store).build()
            self.assertEqual(sum(report["task_type_counts"].values()), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
