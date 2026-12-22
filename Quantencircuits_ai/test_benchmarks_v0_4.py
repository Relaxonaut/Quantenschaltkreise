import json

import numpy as np
from qiskit.quantum_info import Operator, Statevector, state_fidelity

from benchmarks import (
    ALLOWED_GATES,
    DEFAULT_RUN_STATUSES,
    get_benchmark_catalog,
    get_benchmark_status_summary,
    get_evaluation_data,
    get_public_benchmarks,
)


catalog = get_benchmark_catalog()
public_benchmarks = get_public_benchmarks()
evaluation_data = get_evaluation_data()

catalog_by_id = {item["id"]: item for item in catalog}
public_by_id = {item["id"]: item for item in public_benchmarks}

assert len(catalog) == len(catalog_by_id), "Benchmark-IDs im Katalog sind nicht eindeutig."
assert len(public_benchmarks) == len(public_by_id), "Benchmark-IDs im aktiven Satz sind nicht eindeutig."
assert set(public_by_id) == set(evaluation_data), "Aktive öffentliche und private IDs stimmen nicht überein."

json.dumps(catalog)
json.dumps(public_benchmarks)

assert "tdg" in ALLOWED_GATES
assert all(item["status"] in DEFAULT_RUN_STATUSES for item in public_benchmarks)

for benchmark_id, benchmark in public_by_id.items():
    private = evaluation_data[benchmark_id]

    assert benchmark["allowed_gates"] == list(ALLOWED_GATES)
    assert benchmark["logical_num_qubits"] >= 1
    assert benchmark["allow_ancillas"] is True
    assert benchmark["max_ancilla_qubits"] >= 0

    if benchmark["task"] == "state_preparation":
        target = private["target_state"].data
        expected_size = 2 ** benchmark["logical_num_qubits"]
        assert target.size == expected_size
        assert np.isclose(np.vdot(target, target).real, 1.0)
        assert "reference_circuit" not in benchmark
        assert "target_state" in benchmark
        if "reference_circuit" in private:
            reference = private["reference_circuit"]
            assert all(instruction.operation.name.lower() in ALLOWED_GATES for instruction in reference.data)
            generated = Statevector.from_instruction(reference)
            assert state_fidelity(generated, private["target_state"]) >= 0.999999

    elif benchmark["task"] == "gate_synthesis":
        target = private["target_operator"].data
        dimension = 2 ** benchmark["logical_num_qubits"]
        assert target.shape == (dimension, dimension)
        assert np.allclose(target.conj().T @ target, np.eye(dimension))
        assert "reference_circuit" not in benchmark
        assert "target_operator_matrix" in benchmark
        if "reference_circuit" in private:
            reference = private["reference_circuit"]
            assert all(instruction.operation.name.lower() in ALLOWED_GATES for instruction in reference.data)
            assert Operator(reference).equiv(private["target_operator"])

        if "target_truth_table" in benchmark:
            for row in benchmark["target_truth_table"]:
                input_label = row.get("input_q3q2q1q0", row.get("input_q2q1q0"))
                output_label = row.get("output_q3q2q1q0", row.get("output_q2q1q0"))
                input_index = int(input_label, 2)
                output_index = int(output_label, 2)
                column = target[:, input_index]
                assert np.argmax(np.abs(column)) == output_index
                assert np.isclose(np.max(np.abs(column)), 1.0)

    elif benchmark["task"] == "circuit_optimization":
        original = private["original_circuit"]
        assert original.num_qubits == benchmark["logical_num_qubits"]
        assert original.num_clbits == 0
        assert "input_circuit" in benchmark
        assert "reference_solution" not in benchmark
        original_operator = Operator(original).data
        assert np.allclose(original_operator.conj().T @ original_operator, np.eye(2 ** original.num_qubits))
        assert all(
            instruction.operation.name.lower() in ALLOWED_GATES
            for instruction in original.data
        )
        public_gate_names = {gate["gate"] for gate in benchmark["input_circuit"]["gates"]}
        assert public_gate_names.issubset(set(ALLOWED_GATES))

    else:
        raise AssertionError(f"Unbekannter aktiver Aufgabentyp: {benchmark['task']}")

    print(
        f"{benchmark_id}: {benchmark['task']}, "
        f"{benchmark['logical_num_qubits']} logische Qubits, "
        f"Status={benchmark['status']}, Schwierigkeit={benchmark['difficulty']}"
    )

# Future- und Unrealistic-Aufgaben müssen im Katalog stehen, aber nicht
# automatisch im ausführbaren Benchmark-Satz oder in den Evaluator-Daten.
future_or_unrealistic = [
    item for item in catalog
    if item["status"] in ("future_extension", "unrealistic_current_scope")
]
assert future_or_unrealistic
assert not any(item["id"] in public_by_id for item in future_or_unrealistic)
assert not any(item["id"] in evaluation_data for item in future_or_unrealistic)

print("\nStatusübersicht:", get_benchmark_status_summary())
print(
    f"\n{len(public_benchmarks)} ausführbare Benchmarks und "
    f"{len(catalog) - len(public_benchmarks)} zurückgestellte Katalogeinträge geprüft."
)
