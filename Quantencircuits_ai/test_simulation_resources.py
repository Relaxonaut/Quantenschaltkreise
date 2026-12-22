import unittest

from simulation_resources import (
    DEFAULT_SIMULATION_MEMORY_BUDGET_BYTES,
    SimulationResourceError,
    check_simulation_resources,
    estimate_simulation_resources,
)


class TestSimulationResourceEstimates(unittest.TestCase):
    def test_statevector_estimate(self):
        report = estimate_simulation_resources(10, "statevector")
        self.assertEqual(report["raw_memory_bytes"], 16 * 2**10)
        self.assertEqual(report["estimated_memory_bytes"], 4 * 16 * 2**10)

    def test_density_matrix_estimate(self):
        report = estimate_simulation_resources(5, "density_matrix")
        self.assertEqual(report["raw_memory_bytes"], 16 * 4**5)

    def test_operator_and_superop_estimates(self):
        operator = estimate_simulation_resources(4, "operator")
        superop = estimate_simulation_resources(4, "superop")
        self.assertEqual(operator["raw_memory_bytes"], 16 * 4**4)
        self.assertEqual(superop["raw_memory_bytes"], 16 * 16**4)
        self.assertGreater(superop["estimated_memory_bytes"], operator["estimated_memory_bytes"])

    def test_estimator_accepts_twenty_or_more_qubits(self):
        report = estimate_simulation_resources(40, "statevector")
        self.assertEqual(report["num_qubits"], 40)
        self.assertGreater(report["estimated_memory_bytes"], DEFAULT_SIMULATION_MEMORY_BUDGET_BYTES)

    def test_custom_budget_can_be_used(self):
        report = check_simulation_resources(
            4,
            "statevector",
            memory_budget_bytes=1024 * 1024,
        )
        self.assertTrue(report["within_budget"])

    def test_exceeding_budget_raises_structured_error(self):
        with self.assertRaises(SimulationResourceError) as context:
            check_simulation_resources(
                20,
                "superop",
                memory_budget_bytes=1024,
            )
        self.assertFalse(context.exception.report["within_budget"])
        self.assertEqual(context.exception.report["method"], "superop")

    def test_invalid_method_is_rejected(self):
        with self.assertRaises(ValueError):
            estimate_simulation_resources(3, "unknown")

    def test_invalid_budget_is_rejected(self):
        with self.assertRaises(ValueError):
            check_simulation_resources(3, "statevector", memory_budget_bytes=0)


if __name__ == "__main__":
    unittest.main()
