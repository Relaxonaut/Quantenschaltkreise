"""Checks for the open generator, resynthesis, diversity, resume, leakage and resources."""
from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from qiskit.quantum_info import Operator

import generation_core
from candidate_factory import CandidateFactory
from circuit_ops import circuit_key, isometry, same_up_to_phase, to_gates, to_qiskit
from continuous_generator import ContinuousGenerator
from dataset_store import DatasetStore
from evaluation_pipeline import EvaluationPipeline
from leakage import benchmark_keys, lineage_keys
from open_generator import METHODS, MixedTaskGenerator, OpenTaskGenerator
from resynthesis import BASIS, portfolio
from simulation_resources import SimulationResourceError, check_simulation_resources


def build(root, seed=5, factory=None):
    source = MixedTaskGenerator(open_fraction=0.7)
    store = DatasetStore(root, seed=seed)
    return store, ContinuousGenerator(
        task_generators=source.task_generators, store=store, observer=source.observe,
        evaluation_pipeline=EvaluationPipeline(), candidate_factory=factory, seed=seed)


class Resynthesis(unittest.TestCase):
    def test_every_route_preserves_the_unitary(self):
        rng = random.Random(3)
        for _ in range(150):
            n = rng.randint(2, 4)
            gates = []
            for _ in range(rng.randint(1, 30)):
                name = rng.choice(BASIS)
                gates.append((name, tuple(rng.sample(range(n), 2 if name in ("cx", "cz") else 1))))
            target = isometry(gates, n, n)
            self.assertTrue(np.allclose(target, Operator(to_qiskit(gates, n)).data))
            for route, result in portfolio(gates, n):
                self.assertTrue(same_up_to_phase(target, isometry(result, n, n)), route)


class OpenGenerator(unittest.TestCase):
    def test_methods_give_distinct_structures(self):
        rng = random.Random(1)
        for name, method in METHODS.items():
            keys = {circuit_key(method(rng, 4, "medium")[0]) for _ in range(30)}
            self.assertGreaterEqual(len(keys), 27, name)

    def test_all_task_types_pass_the_real_evaluator(self):
        generator = OpenTaskGenerator()
        pipeline = EvaluationPipeline()
        for task_type, function in generator.task_generators.items():
            done = seed = 0
            while done < 12:
                seed += 1
                try:
                    case = function(random.Random(seed), ("easy", "medium", "hard")[seed % 3])
                except generation_core.GenerationError:
                    continue
                record, _ = pipeline.process_candidate(case["task"], json.dumps(case["reference_candidate"]))
                ideal = record["evaluation"]["ideal"]
                self.assertTrue(ideal["functional"], (task_type, seed))
                if task_type == "circuit_optimization":
                    self.assertTrue(ideal["optimization"]["objective_satisfied"])
                done += 1


class Factory(unittest.TestCase):
    def test_diverse_positive_and_real_negative_candidates(self):
        case = generation_core.generate_gate_synthesis_case(
            type("R", (random.Random,), {"choice": lambda self, s: "clifford_t" if "clifford_t" in s
                                         else random.Random.choice(self, s)})(4), "medium")
        proposals = CandidateFactory().generate_candidates(
            case["task"], case["reference_candidate"], rng=random.Random(1))
        pipeline = EvaluationPipeline()
        good, bad = set(), 0
        for proposal in proposals:
            record, _ = pipeline.process_candidate(case["task"], proposal.raw_output)
            if proposal.variant_name.startswith("negative:"):
                self.assertFalse(record["evaluation"]["ideal"]["functional"], proposal.variant_name)
                bad += 1
            else:
                self.assertTrue(record["evaluation"]["ideal"]["functional"], proposal.variant_name)
                good.add(circuit_key(to_gates(json.loads(proposal.raw_output))))
        self.assertGreaterEqual(len(good), 4)
        self.assertGreaterEqual(bad, 1)


class ResumeAndLeakage(unittest.TestCase):
    def test_resume_after_crash_continues_without_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, generator = build(tmp)
            generator.run(max_tasks=4)
            original = store.add_candidate
            calls = []

            def crash(record):
                calls.append(1)
                if len(calls) == 3:
                    raise SystemExit("simulierter Absturz")
                return original(record)

            store.add_candidate = crash
            with self.assertRaises(SystemExit):
                generator.run(max_tasks=4)
            with (Path(tmp) / "candidates.jsonl").open("a") as file:
                file.write('{"abgeschnitten')
            store, generator = build(tmp)
            result = generator.run(max_tasks=3)
            self.assertEqual(result["recovered_tasks"], 1)
            self.assertEqual(result["generation_errors"], 0, result["generation_error_messages"])
            self.assertEqual(len(store.tasks), 8)
            contents = {generator._content_key(t) for t in store.tasks.values()}
            self.assertEqual(len(contents), 8)
            self.assertEqual({t["metadata"]["generation"]["index"] for t in store.tasks.values()}, set(range(8)))
            self.assertEqual(set(store.solutions and [s["task_id"] for s in store.solutions.values()]), set(store.tasks))
            store.validate_all()

    def test_shared_lineage_never_crosses_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, generator = build(tmp, seed=9)
            generator.run(max_tasks=45)
            seen = {}
            for task in store.tasks.values():
                for key in task["metadata"]["lineage_keys"]:
                    seen.setdefault(key, set()).add(store.split_for_task(task))
            self.assertTrue(all(len(v) == 1 for v in seen.values()))
            self.assertFalse(benchmark_keys() & set(seen))
            store.validate_all()

    def test_benchmark_target_is_recognised(self):
        from benchmarks import get_evaluation_data
        entry = get_evaluation_data(None)["qft_synthesis_3q"]
        task = {"task_type": "gate_synthesis", "logical_num_qubits": 3, "input": {"data": {
            "matrix": [[[v.real, v.imag] for v in row] for row in np.asarray(entry["target_operator"].data)]}}}
        self.assertTrue(benchmark_keys() & set(lineage_keys(task, None)))


class Resources(unittest.TestCase):
    def test_resource_skip_is_not_a_generation_error(self):
        def too_large(rng, difficulty):
            check_simulation_resources(60, "operator")

        with tempfile.TemporaryDirectory() as tmp:
            generator = ContinuousGenerator(
                task_generators={name: too_large for name in ContinuousGenerator.TASK_ORDER},
                store=DatasetStore(tmp), evaluation_pipeline=EvaluationPipeline())
            result = generator.run(max_tasks=1, max_consecutive_skips=3)
            self.assertEqual(result["generation_errors"], 0)
            self.assertEqual(result["skipped"]["resource_skips"], 3)
            with self.assertRaises(SimulationResourceError):
                too_large(None, None)

    def test_record_budget_is_configurable(self):
        class High:
            def random(self):
                return 0.999999999999

        with mock.patch.object(generation_core, "RECORD_BYTE_BUDGET", 256 * 1024):
            small = generation_core._sample_resource_feasible_size(High(), "hard", minimum=2, method="operator")
        with mock.patch.object(generation_core, "RECORD_BYTE_BUDGET", None):
            large = generation_core._sample_resource_feasible_size(High(), "hard", minimum=2, method="operator")
        self.assertLess(small, large)


if __name__ == "__main__":
    unittest.main(verbosity=2)
