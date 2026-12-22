"""Integration smoke tests for benchmark_interface.py and benchmark_runner.py.

These are pipeline tests, not model-performance results. The candidates are
known constructions used only to verify the interface and runner.
"""

from benchmarks import ALLOWED_GATES
from benchmark_interface import (
    candidate_to_circuit,
    evaluate_candidate,
    get_task_for_llm,
)
from benchmark_runner import run_benchmark_suite


def _toffoli_candidate() -> dict:
    return {
        "circuit_num_qubits": 3,
        "gates": [
            {"gate": "h", "qubits": [2]},
            {"gate": "cx", "qubits": [1, 2]},
            {"gate": "tdg", "qubits": [2]},
            {"gate": "cx", "qubits": [0, 2]},
            {"gate": "t", "qubits": [2]},
            {"gate": "cx", "qubits": [1, 2]},
            {"gate": "tdg", "qubits": [2]},
            {"gate": "cx", "qubits": [0, 2]},
            {"gate": "t", "qubits": [1]},
            {"gate": "t", "qubits": [2]},
            {"gate": "h", "qubits": [2]},
            {"gate": "cx", "qubits": [0, 1]},
            {"gate": "t", "qubits": [0]},
            {"gate": "tdg", "qubits": [1]},
            {"gate": "cx", "qubits": [0, 1]},
        ],
    }


def _ghz_2_candidate() -> dict:
    return {
        "circuit_num_qubits": 2,
        "gates": [
            {"gate": "h", "qubits": [0]},
            {"gate": "cx", "qubits": [0, 1]},
        ],
    }


def test_public_task_does_not_expose_private_reference() -> None:
    task = get_task_for_llm("toffoli_synthesis_3q")
    assert task["task"] == "gate_synthesis"
    assert "target_operator_matrix" in task
    assert "reference_circuit" not in task
    assert "target_operator" not in task


def test_candidate_parser() -> None:
    circuit = candidate_to_circuit(_toffoli_candidate(), ALLOWED_GATES)
    assert circuit.num_qubits == 3
    assert circuit.num_clbits == 0
    assert circuit.count_ops()["cx"] == 6


def test_interface_and_runner() -> None:
    task = get_task_for_llm("ghz_state_2q_sanity")
    assert "target_state" in task
    assert "reference_circuit" not in task

    candidates = {
        "ghz_state_2q_sanity": _ghz_2_candidate(),
        "toffoli_synthesis_3q": _toffoli_candidate(),
    }

    optimization_task = get_task_for_llm("toffoli_block_optimization_3q")
    candidates["toffoli_block_optimization_3q"] = optimization_task["input_circuit"]

    report = run_benchmark_suite(
        candidates,
        benchmark_ids=[
            "ghz_state_2q_sanity",
            "toffoli_synthesis_3q",
            "toffoli_block_optimization_3q",
        ],
    )

    results = {item["benchmark_id"]: item for item in report["results"]}

    assert results["ghz_state_2q_sanity"]["valid"] is True
    assert results["ghz_state_2q_sanity"]["functional"] is True
    assert results["toffoli_synthesis_3q"]["valid"] is True
    assert results["toffoli_synthesis_3q"]["functional"] is True
    assert results["toffoli_block_optimization_3q"]["valid"] is True
    assert results["toffoli_block_optimization_3q"]["functional"] is True
    assert report["summary"]["overall_counts_only"]["evaluated"] == 3


if __name__ == "__main__":
    test_public_task_does_not_expose_private_reference()
    test_candidate_parser()
    test_interface_and_runner()
    print("Alle Benchmark-Interface- und Runner-Tests bestanden.")
