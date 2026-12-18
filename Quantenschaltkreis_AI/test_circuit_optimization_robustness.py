import unittest

from qiskit import QuantumCircuit

from evaluator import evaluate_circuit_optimization_robustness


class TestCircuitOptimizationRobustness(unittest.TestCase):

    def setUp(self):
        # Both circuits act on the same three-qubit register.
        # The extra gate pairs in the original cancel ideally, but each gate
        # still receives its own noise channel during noisy simulation.
        self.original_circuit = QuantumCircuit(3)
        self.original_circuit.h(0)
        self.original_circuit.h(0)
        self.original_circuit.cx(0, 1)
        self.original_circuit.x(2)
        self.original_circuit.x(2)
        self.original_circuit.cz(1, 2)
        self.original_circuit.cz(1, 2)

        self.optimized_circuit = QuantumCircuit(3)
        self.optimized_circuit.cx(0, 1)

        self.logical_num_qubits = 3

    def evaluate_robustness(self, p_1q=0.001, p_2q=0.01):
        return evaluate_circuit_optimization_robustness(
            original_circuit=self.original_circuit,
            optimized_circuit=self.optimized_circuit,
            logical_num_qubits=self.logical_num_qubits,
            p_1q=p_1q,
            p_2q=p_2q,
        )

    def test_zero_noise_produces_zero_fidelity_drop(self):
        result = self.evaluate_robustness(p_1q=0.0, p_2q=0.0)

        self.assertEqual(result["status"], "completed")
        self.assertAlmostEqual(result["original_noisy_fidelity"], 1.0, places=10)
        self.assertAlmostEqual(result["optimized_noisy_fidelity"], 1.0, places=10)
        self.assertAlmostEqual(result["original_fidelity_drop"], 0.0, places=10)
        self.assertAlmostEqual(result["optimized_fidelity_drop"], 0.0, places=10)
        self.assertAlmostEqual(result["robustness_improvement"], 0.0, places=10)

    def test_optimized_circuit_is_more_robust(self):
        result = self.evaluate_robustness(p_1q=0.001, p_2q=0.01)

        self.assertEqual(result["status"], "completed")
        self.assertLess(
            result["original_noisy_fidelity"],
            result["optimized_noisy_fidelity"],
        )
        self.assertGreater(result["robustness_improvement"], 0.0)

    def test_function_not_preserved_returns_status(self):
        wrong_optimized_circuit = QuantumCircuit(3)

        result = evaluate_circuit_optimization_robustness(
            original_circuit=self.optimized_circuit,
            optimized_circuit=wrong_optimized_circuit,
            logical_num_qubits=3,
            p_1q=0.001,
            p_2q=0.01,
        )

        self.assertEqual(result, {"status": "function_not_preserved"})

    def test_different_circuit_sizes_are_rejected(self):
        smaller_circuit = QuantumCircuit(2)

        with self.assertRaises(ValueError):
            evaluate_circuit_optimization_robustness(
                original_circuit=self.original_circuit,
                optimized_circuit=smaller_circuit,
                logical_num_qubits=3,
                p_1q=0.001,
                p_2q=0.01,
            )

    def test_ancillas_are_not_supported_yet(self):
        circuit_with_ancilla = QuantumCircuit(4)
        circuit_with_ancilla.cx(0, 1)

        with self.assertRaises(ValueError):
            evaluate_circuit_optimization_robustness(
                original_circuit=circuit_with_ancilla,
                optimized_circuit=circuit_with_ancilla.copy(),
                logical_num_qubits=3,
                p_1q=0.001,
                p_2q=0.01,
            )


if __name__ == "__main__":
    unittest.main()
