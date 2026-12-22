import unittest

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from evaluator import (
    evaluate_gate_synthesis,
    evaluate_gate_synthesis_robustness
)


class TestGateSynthesisRobustness(unittest.TestCase):

    def setUp(self):
        self.circuit = QuantumCircuit(3)

        self.circuit.h(0)
        self.circuit.t(1)
        self.circuit.cx(0, 1)
        self.circuit.cz(1, 2)
        self.circuit.h(2)

        self.target_operator = Operator(self.circuit)

        self.ideal_result = evaluate_gate_synthesis(
            self.circuit,
            self.target_operator,
            3
        )

    def evaluate_robustness(self, p_1q, p_2q):

        return evaluate_gate_synthesis_robustness(
            self.circuit,
            self.target_operator,
            logical_num_qubits=3,
            ideal_fidelity=self.ideal_result["isometry_fidelity"],
            p_1q=p_1q,
            p_2q=p_2q
        )

    def test_zero_noise_matches_ideal(self):

        result = self.evaluate_robustness(0.0, 0.0)

        self.assertAlmostEqual(
            result["noisy_fidelity"],
            1.0,
            places=10
        )

        self.assertAlmostEqual(
            result["fidelity_drop"],
            0.0,
            places=10
        )

    def test_noise_reduces_process_fidelity(self):

        result = self.evaluate_robustness(0.001, 0.01)

        self.assertEqual(result["status"], "completed")

        self.assertLess(
            result["noisy_fidelity"],
            result["ideal_fidelity"]
        )

        self.assertGreater(
            result["fidelity_drop"],
            0
        )


if __name__ == "__main__":
    unittest.main()