"""Integration and mathematical checks for generation_core.py v1.0.2."""
from __future__ import annotations

import json
import random
import unittest
from unittest import mock

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

from evaluation_pipeline import EvaluationPipeline
from generation_core import (
    ALLOWED_GATES,
    CIRCUIT_OPTIMIZATION_FAMILIES,
    GATE_SYNTHESIS_FAMILIES,
    STATE_PREPARATION_FAMILIES,
    TASK_GENERATORS,
    _append_approx_qft,
    _append_controlled_phase,
    _append_fredkin,
    _append_grover_iteration,
    _append_mcx_clean_ancillas,
    _append_phase_estimation,
    _append_toffoli,
    _build_grover_operator,
    _build_modular_adder,
    _build_phase_graph_optimization,
    _cnot_sequence_matrix,
    _gaussian_synthesize_cnot_matrix,
    _sample_resource_feasible_size,
    generate_circuit_optimization_case,
)
from training_interface import validate_task


class _HighRandom:
    @staticmethod
    def random() -> float:
        return 0.999999


class _FamilyRandom(random.Random):
    """Use a requested top-level family, then resume normal seeded sampling."""

    def __init__(self, seed: int, family: str) -> None:
        super().__init__(seed)
        self.family = family
        self._family_selected = False

    def choice(self, sequence):
        if not self._family_selected and self.family in sequence:
            self._family_selected = True
            return self.family
        return super().choice(sequence)


class GenerationCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = EvaluationPipeline()

    def _evaluate_reference(self, generator, difficulty: str, seed: int, *, rng=None) -> tuple[dict, dict]:
        case = generator(rng or random.Random(seed), difficulty)
        task = validate_task(case["task"])
        record, result = self.pipeline.process_candidate(
            task,
            json.dumps(case["reference_candidate"], ensure_ascii=False),
            candidate_id=f"test_{task['task_type']}_{difficulty}_{seed}",
            source={"type": "reference", "generator_version": "test"},
        )
        self.assertEqual(record["processing"]["status"], "evaluated")
        self.assertTrue(record["evaluation"]["ideal"]["valid"])
        self.assertTrue(record["evaluation"]["ideal"]["functional"])
        self.assertEqual(result["evaluation_status"], "completed")
        return task, record

    def test_all_task_types_and_difficulties_validate_and_evaluate(self) -> None:
        # Exercise every family-selection path without making the unit suite
        # allocate a near-budget dense matrix.  The separate size test verifies
        # that production generation has no fixed qubit ceiling.
        with mock.patch(
            "generation_core._sample_resource_feasible_size",
            side_effect=lambda rng, difficulty, *, minimum, **kwargs: minimum,
        ):
            seed = 1200
            for task_type, generator in TASK_GENERATORS.items():
                for difficulty in ("easy", "medium", "hard"):
                    with self.subTest(task_type=task_type, difficulty=difficulty):
                        task, record = self._evaluate_reference(generator, difficulty, seed)
                        seed += 1
                        self.assertEqual(task["task_type"], task_type)
                        self.assertTrue(task["metadata"]["family_id"])
                        self.assertTrue(task["metadata"]["split_group_id"])
                        self.assertTrue(task["constraints"]["ancilla_policy"]["must_return_to_zero"])
                        if task_type == "circuit_optimization":
                            self.assertTrue(record["evaluation"]["ideal"]["optimization"]["objective_satisfied"])

    def test_generators_are_reproducible_for_equal_rng_seeds(self) -> None:
        with mock.patch(
            "generation_core._sample_resource_feasible_size",
            side_effect=lambda rng, difficulty, *, minimum, **kwargs: minimum,
        ):
            for generator in TASK_GENERATORS.values():
                first = generator(random.Random(99173), "medium")
                second = generator(random.Random(99173), "medium")
                self.assertEqual(first, second)

    def test_every_registered_scientific_family_runs_through_the_pipeline(self) -> None:
        family_sets = (
            ("state_preparation", TASK_GENERATORS["state_preparation"], (
                "product", "ghz", "graph", "clifford_t", "approximate_qft", "grover",
                "phase_estimation", "reversible_addition",
            )),
            ("gate_synthesis", TASK_GENERATORS["gate_synthesis"], (
                "primitive", "clifford_t", "reversible", "multi_controlled_x",
                "ripple_carry_adder", "approximate_qft", "grover_iteration", "phase_estimation",
            )),
            ("circuit_optimization", TASK_GENERATORS["circuit_optimization"], (
                "cz_schedule", "controlled_s_schedule", "linear_resynthesis", "algorithmic_compiler",
            )),
        )
        with mock.patch(
            "generation_core._sample_resource_feasible_size",
            side_effect=lambda rng, difficulty, *, minimum, **kwargs: minimum,
        ):
            seed = 6200
            for task_type, generator, families in family_sets:
                for family in families:
                    with self.subTest(task_type=task_type, family=family):
                        task, record = self._evaluate_reference(
                            generator, "medium", seed, rng=_FamilyRandom(seed, family)
                        )
                        seed += 1
                        self.assertEqual(task["task_type"], task_type)
                        self.assertTrue(record["evaluation"]["ideal"]["functional"])

    def test_size_sampler_has_no_fixed_qubit_ceiling(self) -> None:
        # Runtime resource checker determines 12; the sampler must be able to
        # return that value rather than stopping at a generator constant.
        with mock.patch("generation_core._resource_fits", side_effect=lambda size, **_: size <= 12):
            selected = _sample_resource_feasible_size(
                _HighRandom(), "hard", minimum=6, method="operator"
            )
        self.assertEqual(selected, 12)

    def test_toffoli_and_fredkin_decompositions_are_exact(self) -> None:
        toffoli = QuantumCircuit(3)
        _append_toffoli(toffoli, 0, 1, 2)
        expected_toffoli = QuantumCircuit(3)
        expected_toffoli.ccx(0, 1, 2)
        self.assertTrue(Operator(toffoli).equiv(Operator(expected_toffoli)))
        self.assertEqual(len(toffoli.data), 15)

        fredkin = QuantumCircuit(3)
        _append_fredkin(fredkin, 0, 1, 2)
        expected_fredkin = QuantumCircuit(3)
        expected_fredkin.cswap(0, 1, 2)
        self.assertTrue(Operator(fredkin).equiv(Operator(expected_fredkin)))

    def test_multi_controlled_x_uses_and_uncomputes_clean_ancilla(self) -> None:
        logical_qubits = 4
        circuit = QuantumCircuit(logical_qubits + 1)
        _append_mcx_clean_ancillas(circuit, [0, 1, 2], 3, [4])
        actual = Operator(circuit).data
        logical_dimension = 1 << logical_qubits
        expected = np.zeros((logical_dimension, logical_dimension), dtype=complex)
        for source in range(logical_dimension):
            all_controls_set = all((source >> control) & 1 for control in (0, 1, 2))
            target = source ^ (1 << 3) if all_controls_set else source
            expected[target, source] = 1.0
        self.assertTrue(np.allclose(actual[:logical_dimension, :logical_dimension], expected))
        self.assertTrue(np.allclose(actual[logical_dimension:, :logical_dimension], 0.0))

    def test_ripple_carry_adder_matches_modular_addition_and_cleans_ancilla(self) -> None:
        for width in (1, 2, 3):
            with self.subTest(width=width):
                circuit, ancilla_count, target = _build_modular_adder(width)
                self.assertEqual(ancilla_count, max(0, width - 2))
                self.assertIsNotNone(target)
                actual = Operator(circuit).data
                logical_dimension = 1 << (2 * width)
                self.assertTrue(np.allclose(actual[:logical_dimension, :logical_dimension], target))
                self.assertTrue(np.allclose(actual[logical_dimension:, :logical_dimension], 0.0))

    def test_controlled_s_decomposition_and_two_qubit_qft_are_exact(self) -> None:
        controlled_s = QuantumCircuit(2)
        _append_controlled_phase(controlled_s, 0, 1, np.pi / 2)
        expected_controlled_s = np.diag([1.0, 1.0, 1.0, 1.0j])
        self.assertTrue(np.allclose(Operator(controlled_s).data, expected_controlled_s))

        qft = QuantumCircuit(2)
        _append_approx_qft(qft, [0, 1])
        dimension = 4
        exact_fourier = np.array(
            [[np.exp(2j * np.pi * row * column / dimension) / np.sqrt(dimension)
              for column in range(dimension)] for row in range(dimension)],
            dtype=complex,
        )
        self.assertTrue(Operator(qft).equiv(Operator(exact_fourier)))

        qft_round_trip = QuantumCircuit(4)
        _append_approx_qft(qft_round_trip, [0, 1, 2, 3])
        _append_approx_qft(qft_round_trip, [0, 1, 2, 3], inverse=True)
        self.assertTrue(Operator(qft_round_trip).equiv(Operator(QuantumCircuit(4))))

    def test_grover_iteration_isometry_is_correct_and_ancilla_is_clean(self) -> None:
        logical = 4
        ancilla_count = logical - 3
        circuit = QuantumCircuit(logical + ancilla_count)
        logical_qubits = list(range(logical))
        ancillas = list(range(logical, logical + ancilla_count))
        marked_state = 0b1010
        _append_grover_iteration(circuit, logical_qubits, marked_state, ancillas)
        target = _build_grover_operator(logical, marked_state)
        actual = Operator(circuit).data[:, : (1 << logical)]
        expected = np.zeros_like(actual)
        expected[: (1 << logical), :] = target
        overlap = np.trace(expected.conj().T @ actual)
        fidelity = abs(overlap) ** 2 / ((1 << logical) ** 2)
        self.assertAlmostEqual(float(fidelity), 1.0, places=9)
        self.assertTrue(np.allclose(actual[(1 << logical):, :], 0.0, atol=1e-10))

    def test_phase_estimation_resolves_s_gate_eigenphase(self) -> None:
        circuit = QuantumCircuit(3)
        _append_phase_estimation(circuit, [0, 1], 2)
        state = Statevector.from_instruction(circuit).data
        probabilities = np.abs(state) ** 2
        # Counting register stores phase 1/4 as q0=1,q1=0; target remains |1>.
        self.assertAlmostEqual(float(probabilities[5]), 1.0, places=9)
        self.assertAlmostEqual(float(np.sum(probabilities) - probabilities[5]), 0.0, places=9)

    def test_both_phase_network_optimizers_preserve_operation_and_reduce_depth(self) -> None:
        for gate_family in ("cz", "controlled_s"):
            with self.subTest(gate_family=gate_family):
                with mock.patch(
                    "generation_core._sample_resource_feasible_size",
                    side_effect=lambda rng, difficulty, *, minimum, **kwargs: minimum,
                ):
                    generated = _build_phase_graph_optimization(
                        random.Random(2026), "easy", gate_family=gate_family
                    )
                original = generated["original"]
                optimized = generated["optimized"]
                self.assertTrue(Operator(original).equiv(Operator(optimized)))
                self.assertLess(optimized.depth(), original.depth())

    def test_linear_resynthesis_preserves_map_and_reduces_gate_count(self) -> None:
        rng = random.Random(2027)
        n = 7
        matrix = np.eye(n, dtype=np.uint8)
        sequence = []
        for _ in range(24):
            control, target = rng.sample(range(n), 2)
            sequence.append((control, target))
            matrix[target] ^= matrix[control]
        synthesized = _gaussian_synthesize_cnot_matrix(matrix)
        self.assertTrue(np.array_equal(_cnot_sequence_matrix(n, synthesized), matrix))
        self.assertLessEqual(len(synthesized), n * n * 2)

        with mock.patch(
            "generation_core._sample_resource_feasible_size",
            side_effect=lambda rng, difficulty, *, minimum, **kwargs: minimum,
        ):
            case = generate_circuit_optimization_case(random.Random(5), "hard")
        metadata = case["task"]["metadata"]
        self.assertEqual(metadata["optimization_family"], "linear_reversible_cnot_resynthesis")
        self.assertGreater(metadata["original_gate_count"], metadata["reference_gate_count"])

    def test_full_family_catalogue_is_available(self) -> None:
        self.assertIn("approximate_qft_fourier_states", STATE_PREPARATION_FAMILIES)
        self.assertIn("grover_search_states", STATE_PREPARATION_FAMILIES)
        self.assertIn("approximate_phase_estimation_states", STATE_PREPARATION_FAMILIES)
        self.assertIn("reversible_addition_superposition", STATE_PREPARATION_FAMILIES)
        self.assertIn("ripple_carry_modular_addition", GATE_SYNTHESIS_FAMILIES)
        self.assertIn("multi_controlled_x_with_clean_ancillas", GATE_SYNTHESIS_FAMILIES)
        self.assertIn("gf2_linear_reversible_resynthesis", CIRCUIT_OPTIMIZATION_FAMILIES)
        self.assertIn(
            "algorithmic_compiler_resynthesis_for_clifford_t_qft_grover_qpe_arithmetic",
            CIRCUIT_OPTIMIZATION_FAMILIES,
        )
        self.assertEqual(set(ALLOWED_GATES), {"h", "x", "y", "z", "s", "t", "tdg", "cx", "cz"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
