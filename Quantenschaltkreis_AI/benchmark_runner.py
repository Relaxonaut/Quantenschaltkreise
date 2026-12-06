"""Run candidate circuits against the active benchmark suite."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping

from qiskit import QuantumCircuit

from benchmarks import BENCHMARK_VERSION, DEFAULT_RUN_STATUSES
from benchmark_interface import evaluate_candidate, list_public_tasks


Candidate = QuantumCircuit | Mapping[str, Any]


def _build_group_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    submitted = [record for record in records if record["evaluation_status"] != "missing_candidate"]
    evaluated = [record for record in submitted if record["evaluation_status"] == "evaluated"]
    valid_records = [record for record in evaluated if record.get("valid") is True]
    functional_records = [record for record in evaluated if record.get("functional") is True]

    gate_counts = [record["gate_count"] for record in valid_records if record.get("gate_count") is not None]
    depths = [record["circuit_depth"] for record in valid_records if record.get("circuit_depth") is not None]
    ancillas = [record["ancilla_count"] for record in valid_records if record.get("ancilla_count") is not None]
    preserved_optimizations = [
        record for record in valid_records
        if record.get("task") == "circuit_optimization"
        and record.get("function_preserved") is True
    ]
    gate_reductions = [
        record["gate_reduction"] for record in preserved_optimizations
        if record.get("gate_reduction") is not None
    ]
    depth_reductions = [
        record["depth_reduction"] for record in preserved_optimizations
        if record.get("depth_reduction") is not None
    ]

    submitted_count = len(submitted)
    evaluated_count = len(evaluated)

    return {
        "requested": len(records),
        "submitted": submitted_count,
        "missing_candidates": sum(record["evaluation_status"] == "missing_candidate" for record in records),
        "evaluation_errors": sum(record["evaluation_status"] == "error" for record in submitted),
        "evaluated": evaluated_count,
        "valid_count": len(valid_records),
        "functional_count": len(functional_records),
        "valid_rate": len(valid_records) / submitted_count if submitted_count else None,
        "functional_rate": len(functional_records) / submitted_count if submitted_count else None,
        "mean_gate_count_valid_candidates": mean(gate_counts) if gate_counts else None,
        "mean_circuit_depth_valid_candidates": mean(depths) if depths else None,
        "mean_ancilla_count_valid_candidates": mean(ancillas) if ancillas else None,
        "mean_gate_reduction_valid_optimizations": mean(gate_reductions) if gate_reductions else None,
        "mean_depth_reduction_valid_optimizations": mean(depth_reductions) if depth_reductions else None,
    }


def _build_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    groups_by_status: dict[str, list[dict[str, Any]]] = defaultdict(list)
    groups_by_status_and_task: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for record in results:
        status = record["benchmark_status"]
        task = record["task"]
        groups_by_status[status].append(record)
        groups_by_status_and_task[f"{status}::{task}"].append(record)

    overall_counts = _build_group_summary(results)
    overall_counts.pop("mean_gate_count_valid_candidates", None)
    overall_counts.pop("mean_circuit_depth_valid_candidates", None)
    overall_counts.pop("mean_ancilla_count_valid_candidates", None)
    overall_counts.pop("mean_gate_reduction_valid_optimizations", None)
    overall_counts.pop("mean_depth_reduction_valid_optimizations", None)

    return {
        "overall_counts_only": overall_counts,
        "by_status": {
            status: _build_group_summary(status_records)
            for status, status_records in sorted(groups_by_status.items())
        },
        "by_status_and_task": {
            key: _build_group_summary(group_records)
            for key, group_records in sorted(groups_by_status_and_task.items())
        },
    }


def run_benchmark_suite(
    candidates: Mapping[str, Candidate],
    *,
    benchmark_ids: Iterable[str] | None = None,
    statuses: Iterable[str] = DEFAULT_RUN_STATUSES,
    output_path: str | Path | None = None,
    continue_on_error: bool = True,
) -> dict[str, Any]:
    """Evaluate candidate circuits keyed by benchmark ID.

    Missing candidates are reported as missing, not as functional failures.
    The runner never accesses or exports private reference data itself; that is
    delegated to benchmark_interface.evaluate_candidate.
    """
    tasks = list_public_tasks(statuses=statuses)
    tasks_by_id = {task["id"]: task for task in tasks}

    if benchmark_ids is not None:
        requested_ids = list(benchmark_ids)
        unknown_ids = sorted(set(requested_ids) - set(tasks_by_id))
        if unknown_ids:
            raise KeyError(
                "Requested benchmarks are not executable for the selected statuses: "
                + ", ".join(unknown_ids)
            )
        if len(requested_ids) != len(set(requested_ids)):
            raise ValueError("benchmark_ids contains duplicates.")
        tasks = [tasks_by_id[benchmark_id] for benchmark_id in requested_ids]

    results: list[dict[str, Any]] = []

    for task in tasks:
        benchmark_id = task["id"]

        if benchmark_id not in candidates:
            results.append({
                "benchmark_id": benchmark_id,
                "benchmark_version": BENCHMARK_VERSION,
                "benchmark_status": task["status"],
                "benchmark_role": task["benchmark_role"],
                "count_in_main_results": task["count_in_main_results"],
                "task": task["task"],
                "evaluation_status": "missing_candidate",
                "valid": None,
                "functional": None,
                "errors": [],
            })
            continue

        try:
            result = evaluate_candidate(benchmark_id, candidates[benchmark_id])
            result["evaluation_status"] = "evaluated"
            results.append(result)
        except Exception as exc:
            error_record = {
                "benchmark_id": benchmark_id,
                "benchmark_version": BENCHMARK_VERSION,
                "benchmark_status": task["status"],
                "benchmark_role": task["benchmark_role"],
                "count_in_main_results": task["count_in_main_results"],
                "task": task["task"],
                "evaluation_status": "error",
                "valid": None,
                "functional": None,
                "errors": [f"{type(exc).__name__}: {exc}"],
            }
            results.append(error_record)
            if not continue_on_error:
                raise

    selected_task_ids = {task["id"] for task in tasks}
    unused_candidate_ids = sorted(set(candidates) - selected_task_ids)

    report = {
        "benchmark_version": BENCHMARK_VERSION,
        "requested_benchmark_count": len(tasks),
        "unused_candidate_ids": unused_candidate_ids,
        "results": results,
        "summary": _build_summary(results),
    }

    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)

    return report


def print_benchmark_report(report: Mapping[str, Any]) -> None:
    """Print a compact, human-readable suite summary."""
    summary = report["summary"]
    overall = summary["overall_counts_only"]

    print(f"Benchmark-Version: {report['benchmark_version']}")
    print(f"Angeforderte Benchmarks: {report['requested_benchmark_count']}")
    print(f"Eingereichte Kandidaten: {overall['submitted']}")
    print(f"Ausgewertet: {overall['evaluated']}")
    print(f"Fehlende Kandidaten: {overall['missing_candidates']}")
    print(f"Auswertungsfehler: {overall['evaluation_errors']}")
    print(f"Formal gültig: {overall['valid_count']}")
    print(f"Funktional korrekt: {overall['functional_count']}")

    print("\nErgebnisse pro Status und Aufgabentyp:")
    for key, values in summary["by_status_and_task"].items():
        print(
            f"{key}: submitted={values['submitted']}, "
            f"valid={values['valid_count']}, "
            f"functional={values['functional_count']}, "
            f"missing={values['missing_candidates']}, "
            f"errors={values['evaluation_errors']}"
        )


def load_candidates(path: str | Path) -> dict[str, Candidate]:
    """Load a JSON file with {"candidates": {benchmark_id: candidate_spec}}."""
    source = Path(path)
    with source.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if not isinstance(payload, dict) or not isinstance(payload.get("candidates"), dict):
        raise ValueError(
            "Candidate file must contain a top-level 'candidates' object."
        )

    return payload["candidates"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the quantum-circuit benchmark suite.")
    parser.add_argument("--candidates", required=True, help="JSON file containing candidate circuits.")
    parser.add_argument("--output", default="benchmark_results.json", help="Output JSON report path.")
    parser.add_argument(
        "--status",
        action="append",
        dest="statuses",
        choices=("sanity", "core", "stretch"),
        help="Status to include. May be supplied multiple times. Defaults to all executable statuses.",
    )
    parser.add_argument(
        "--benchmark-id",
        action="append",
        dest="benchmark_ids",
        help="Restrict run to one or more benchmark IDs. May be supplied multiple times.",
    )
    args = parser.parse_args()

    candidates = load_candidates(args.candidates)
    statuses = tuple(args.statuses) if args.statuses else DEFAULT_RUN_STATUSES
    report = run_benchmark_suite(
        candidates,
        benchmark_ids=args.benchmark_ids,
        statuses=statuses,
        output_path=args.output,
    )
    print_benchmark_report(report)
    print(f"\nBericht gespeichert: {args.output}")


if __name__ == "__main__":
    main()
