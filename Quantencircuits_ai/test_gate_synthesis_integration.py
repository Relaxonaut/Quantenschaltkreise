import unittest

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from evaluator import evaluate


ALLOWED_GATES = (
    "h", "x", "y", "z",
    "s", "t", "tdg", "cx", "cz"
)


class TestGateSynthesisIntegration(unittest.TestCase):

    def setUp(self):
        self.circuit = QuantumCircuit(3)

        self.circuit.h(0)
        self.circuit.t(1)
        self.circuit.cx(0, 1)
        self.circuit.cz(1, 2)
        self.circuit.h(2)

        self.target_operator = Operator(self.circuit)

        self.noise_profile = {
            "profile_id": "depolarizing_v1",
            "p_1q": 0.001,
            "p_2q": 0.01
        }

    def run_evaluation(
        self,
        circuit=None,
        noise_profile=None,
        allow_ancillas=False,
        max_ancilla_qubits=0
    ):

        if circuit is None:
            circuit = self.circuit

        return evaluate(
            task="gate_synthesis",
            circuit=circuit,
            logical_num_qubits=3,
            allowed_gates=ALLOWED_GATES,
            target_operator=self.target_operator,
            allow_ancillas=allow_ancillas,
            max_ancilla_qubits=max_ancilla_qubits,
            noise_profile=noise_profile
        )

    def test_without_noise_profile(self):

        result = self.run_evaluation()

        self.assertTrue(result["valid"])
        self.assertTrue(result["functional"])
        self.assertNotIn("robustness", result)

    def test_with_noise_profile(self):

        result = self.run_evaluation(
            noise_profile=self.noise_profile
        )

        self.assertTrue(result["valid"])
        self.assertTrue(result["functional"])

        robustness = result["robustness"]

        self.assertEqual(robustness["status"], "completed")
        self.assertEqual(
            robustness["noise_profile_id"],
            "depolarizing_v1"
        )

        self.assertLess(
            robustness["noisy_fidelity"],
            robustness["ideal_fidelity"]
        )

    def test_with_ancilla(self):

        circuit = QuantumCircuit(4)

        circuit.h(0)
        circuit.t(1)
        circuit.cx(0, 1)
        circuit.cz(1, 2)
        circuit.h(2)

        result = self.run_evaluation(
            circuit=circuit,
            noise_profile=self.noise_profile,
            allow_ancillas=True,
            max_ancilla_qubits=1
        )

        self.assertTrue(result["valid"])
        self.assertTrue(result["functional"])

        self.assertEqual(
            result["robustness"]["status"],
            "not_supported_ancillas"
        )

    def test_nonfunctional_candidate(self):

        wrong_circuit = QuantumCircuit(3)

        result = self.run_evaluation(
            circuit=wrong_circuit,
            noise_profile=self.noise_profile
        )

        self.assertTrue(result["valid"])
        self.assertFalse(result["functional"])

        self.assertEqual(
            result["robustness"]["status"],
            "not_functional"
        )

    def test_nonfunctional_without_noise_profile(self):

        wrong_circuit = QuantumCircuit(3)

        result = self.run_evaluation(
            circuit=wrong_circuit
        )

        self.assertFalse(result["functional"])
        self.assertNotIn("robustness", result)


if __name__ == "__main__":
    unittest.main()