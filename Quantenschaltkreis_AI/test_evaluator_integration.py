import unittest
import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from evaluator import evaluate


ALLOWED_GATES = (
    "h", "x", "y", "z",
    "s", "t", "tdg", "cx", "cz"
)


class TestEvaluatorNoiseIntegration(unittest.TestCase):

    def setUp(self):
        self.circuit = QuantumCircuit(3)

        self.circuit.h(0)
        self.circuit.cx(0, 1)
        self.circuit.cx(1, 2)

        amplitudes = np.zeros(8, dtype=complex)
        amplitudes[0] = 1 / np.sqrt(2)
        amplitudes[7] = 1 / np.sqrt(2)

        self.target = Statevector(amplitudes)

        self.noise_profile = {
            "profile_id": "depolarizing_v1",
            "p_1q": 0.001,
            "p_2q": 0.01
        }

    def evaluate_ghz(self, noise_profile=None):

        return evaluate(
            task="state_preparation",
            circuit=self.circuit,
            logical_num_qubits=3,
            allowed_gates=ALLOWED_GATES,
            target_state=self.target,
            noise_profile=noise_profile
        )

    def test_without_noise_profile(self):

        result = self.evaluate_ghz()

        self.assertTrue(result["valid"])
        self.assertTrue(result["functional"])

        self.assertNotIn("robustness", result)

    def test_with_noise_profile(self):

        result = self.evaluate_ghz(self.noise_profile)

        self.assertTrue(result["valid"])
        self.assertTrue(result["functional"])

        robustness = result["robustness"]

        self.assertEqual(
            robustness["status"],
            "completed"
        )

        self.assertEqual(
            robustness["noise_profile_id"],
            "depolarizing_v1"
        )

        self.assertLess(
            robustness["noisy_fidelity"],
            robustness["ideal_fidelity"]
        )

        self.assertGreater(
            robustness["fidelity_drop"],
            0
        )

    def test_nonfunctional_candidate(self):

        wrong_circuit = QuantumCircuit(3)

        result = evaluate(
            task="state_preparation",
            circuit=wrong_circuit,
            logical_num_qubits=3,
            allowed_gates=ALLOWED_GATES,
            target_state=self.target,
            noise_profile=self.noise_profile
        )

        self.assertTrue(result["valid"])
        self.assertFalse(result["functional"])

        self.assertEqual(
            result["robustness"]["status"],
            "not_functional"
        )


if __name__ == "__main__":
    unittest.main()