import unittest
import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from evaluator import (
    evaluate_state_preparation,
    evaluate_state_preparation_robustness
)


class TestStatePreparationRobustness(unittest.TestCase):

    def setUp(self):
        self.circuit = QuantumCircuit(3)

        self.circuit.h(0)
        self.circuit.cx(0, 1)
        self.circuit.cx(1, 2)

        amplitudes = np.zeros(8, dtype=complex)
        amplitudes[0] = 1 / np.sqrt(2)
        amplitudes[7] = 1 / np.sqrt(2)

        self.target = Statevector(amplitudes)

        self.ideal_result = evaluate_state_preparation(
            self.circuit,
            self.target,
            3
        )

    def test_zero_noise_matches_ideal(self):

        result = evaluate_state_preparation_robustness(
            self.circuit,
            self.target,
            3,
            self.ideal_result["fidelity"],
            p_1q=0.0,
            p_2q=0.0
        )

        self.assertAlmostEqual(
            result["noisy_fidelity"],
            self.ideal_result["fidelity"],
            places=10
        )

    def test_noise_reduces_fidelity(self):

        result = evaluate_state_preparation_robustness(
            self.circuit,
            self.target,
            3,
            self.ideal_result["fidelity"],
            p_1q=0.001,
            p_2q=0.01
        )

        self.assertLess(
            result["noisy_fidelity"],
            self.ideal_result["fidelity"]
        )

        self.assertGreater(
            result["fidelity_drop"],
            0
        )


if __name__ == "__main__":
    unittest.main()