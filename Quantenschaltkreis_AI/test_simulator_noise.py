import unittest

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import (
    DensityMatrix,
    Operator,
    process_fidelity,
)

from simulator import (
    simulate,
    simulate_noisy_channel,
    simulate_noisy_state,
)
from simulation_resources import (
    SimulationResourceError,
    estimate_simulation_resources,
)


class TestNoisySimulator(unittest.TestCase):
    def test_existing_ideal_simulator_is_unchanged(self):
        circuit = QuantumCircuit(1)
        circuit.h(0)

        state = simulate(circuit)

        np.testing.assert_allclose(
            state.data,
            np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=complex),
            atol=1e-10,
        )

    def test_zero_noise_state_matches_ideal_state(self):
        circuit = QuantumCircuit(2)
        circuit.h(0)
        circuit.cx(0, 1)

        ideal_density = DensityMatrix(simulate(circuit))
        noisy_density = simulate_noisy_state(circuit, p_1q=0.0, p_2q=0.0)

        np.testing.assert_allclose(
            noisy_density.data,
            ideal_density.data,
            atol=1e-10,
        )

    def test_complete_one_qubit_depolarization_produces_maximally_mixed_state(self):
        circuit = QuantumCircuit(1)
        circuit.h(0)

        # Under this file's probability convention, p=3/4 gives the
        # completely depolarizing one-qubit channel.
        result = simulate_noisy_state(circuit, p_1q=0.75, p_2q=0.0)

        np.testing.assert_allclose(
            result.data,
            np.eye(2, dtype=complex) / 2,
            atol=1e-10,
        )

    def test_noisy_density_matrix_is_valid(self):
        circuit = QuantumCircuit(2)
        circuit.h(0)
        circuit.cx(0, 1)

        result = simulate_noisy_state(circuit, p_1q=0.001, p_2q=0.01)

        self.assertTrue(result.is_valid())
        self.assertAlmostEqual(float(np.trace(result.data).real), 1.0, places=10)

    def test_zero_noise_channel_matches_ideal_operation(self):
        circuit = QuantumCircuit(2)
        circuit.h(0)
        circuit.cx(0, 1)

        noisy_channel = simulate_noisy_channel(circuit, p_1q=0.0, p_2q=0.0)
        fidelity = process_fidelity(noisy_channel, Operator(circuit))

        self.assertAlmostEqual(float(fidelity), 1.0, places=10)

    def test_noisy_channel_is_cptp(self):
        circuit = QuantumCircuit(2)
        circuit.h(0)
        circuit.cx(0, 1)

        channel = simulate_noisy_channel(circuit, p_1q=0.001, p_2q=0.01)

        self.assertTrue(channel.is_cptp())

    def test_probability_below_zero_is_rejected(self):
        circuit = QuantumCircuit(1)
        circuit.h(0)

        with self.assertRaises(ValueError):
            simulate_noisy_state(circuit, p_1q=-0.1)

    def test_probability_above_one_is_rejected(self):
        circuit = QuantumCircuit(1)
        circuit.h(0)

        with self.assertRaises(ValueError):
            simulate_noisy_state(circuit, p_1q=1.1)

    def test_non_finite_probability_is_rejected(self):
        circuit = QuantumCircuit(1)
        circuit.h(0)

        with self.assertRaises(ValueError):
            simulate_noisy_state(circuit, p_1q=float("nan"))

    def test_measurements_are_rejected(self):
        circuit = QuantumCircuit(1, 1)
        circuit.h(0)
        circuit.measure(0, 0)

        with self.assertRaises(ValueError):
            simulate_noisy_state(circuit)

    def test_barriers_are_rejected_by_both_noisy_simulators(self):
        circuit = QuantumCircuit(1)
        circuit.h(0)
        circuit.barrier(0)

        for noisy_simulator in (simulate_noisy_state, simulate_noisy_channel):
            with self.subTest(simulator=noisy_simulator.__name__):
                with self.assertRaisesRegex(ValueError, "directive|barrier"):
                    noisy_simulator(circuit)

    def test_process_simulation_uses_memory_budget_instead_of_qubit_limit(self):
        circuit = QuantumCircuit(6)
        circuit.h(0)

        with self.assertRaises(SimulationResourceError) as context:
            simulate_noisy_channel(
                circuit,
                p_1q=0.0,
                p_2q=0.0,
                max_memory_bytes=1024,
            )

        self.assertEqual(context.exception.report["method"], "superop")
        self.assertEqual(context.exception.report["num_qubits"], 6)
        self.assertFalse(context.exception.report["within_budget"])

    def test_ideal_simulation_checks_estimated_memory_before_execution(self):
        circuit = QuantumCircuit(30)

        with self.assertRaises(SimulationResourceError) as context:
            simulate(circuit, max_memory_bytes=1024)

        self.assertEqual(context.exception.report["method"], "statevector")

    def test_resource_estimator_reports_large_circuits_without_qubit_cap(self):
        report = estimate_simulation_resources(20, "superop")

        self.assertEqual(report["num_qubits"], 20)
        self.assertGreater(report["estimated_memory_bytes"], 0)
        self.assertEqual(report["method"], "superop")


if __name__ == "__main__":
    unittest.main()
