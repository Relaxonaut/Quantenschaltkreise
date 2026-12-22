"""Dataset quality, coverage and duplicate reporting."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from dataset_store import DatasetStore


class DatasetReporter:
    def __init__(self, store: DatasetStore) -> None:
        self.store = store

    @staticmethod
    def _fingerprint(value: Any) -> str:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def build(self) -> dict[str, Any]:
        bundle = self.store.validate_all()
        task_types = Counter(task["task_type"] for task in self.store.tasks.values())
        candidate_sources = Counter(item["source"]["type"] for item in self.store.candidates.values())
        processing = Counter(item["processing"]["status"] for item in self.store.candidates.values())
        split_tasks = Counter(self.store.split_for_task(task) for task in self.store.tasks.values())
        split_candidates = Counter(self.store.split_for_task(self.store.tasks[item["task_id"]]) for item in self.store.candidates.values())
        ideal_functional = 0
        ideal_completed = 0
        robustness_completed = 0
        robustness_errors = 0
        objective_satisfied = 0
        task_fingerprints: dict[str, list[str]] = defaultdict(list)
        candidate_fingerprints: dict[str, set[str]] = defaultdict(set)

        for task in self.store.tasks.values():
            normalized = {
                "task_type": task["task_type"],
                "logical_num_qubits": task["logical_num_qubits"],
                "constraints": task["constraints"],
                "input": task["input"],
            }
            task_fingerprints[self._fingerprint(normalized)].append(task["task_id"])

        duplicate_candidate_count = 0
        for candidate in self.store.candidates.values():
            parsed = candidate.get("parsed_candidate")
            if isinstance(parsed, dict):
                fingerprint = self._fingerprint(parsed)
                seen = candidate_fingerprints[candidate["task_id"]]
                if fingerprint in seen:
                    duplicate_candidate_count += 1
                seen.add(fingerprint)
            evaluation = candidate.get("evaluation") or {}
            ideal = evaluation.get("ideal") or {}
            if ideal.get("evaluation_status") == "completed":
                ideal_completed += 1
                ideal_functional += int(ideal.get("valid") is True and ideal.get("functional") is True)
                objective_satisfied += int((ideal.get("optimization") or {}).get("objective_satisfied") is True)
            robustness = evaluation.get("robustness") or {}
            for profile in robustness.get("profiles", []):
                if profile.get("status") == "completed":
                    robustness_completed += 1
                else:
                    robustness_errors += 1

        duplicate_task_groups = [ids for ids in task_fingerprints.values() if len(ids) > 1]
        split_group_counts = bundle["summary"]["split_counts"]
        return {
            "summary": bundle["summary"],
            "task_type_counts": dict(task_types),
            "candidate_source_counts": dict(candidate_sources),
            "candidate_processing_counts": dict(processing),
            "split_task_counts": dict(split_tasks),
            "split_candidate_counts": dict(split_candidates),
            "completed_ideal_evaluations": ideal_completed,
            "functional_candidates": ideal_functional,
            "functional_rate_among_completed": (ideal_functional / ideal_completed) if ideal_completed else None,
            "optimization_objectives_satisfied": objective_satisfied,
            "completed_robustness_profiles": robustness_completed,
            "noncompleted_robustness_profiles": robustness_errors,
            "duplicate_candidate_circuits_within_task": duplicate_candidate_count,
            "duplicate_task_content_groups": duplicate_task_groups,
            "split_group_counts": split_group_counts,
        }

    def write(self, json_path: str | Path, markdown_path: str | Path | None = None) -> dict[str, Any]:
        report = self.build()
        json_path = Path(json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if markdown_path is not None:
            lines = ["# Datensatzbericht", "", "## Umfang", ""]
            summary = report["summary"]
            lines.extend([
                f"- Aufgaben: {summary['task_count']}",
                f"- Kandidaten: {summary['candidate_count']}",
                f"- Verifizierte Lösungen: {summary['solution_count']}",
                f"- Präferenzpaare: {summary['preference_pair_count']}",
                "", "## Aufgabentypen", "",
            ])
            lines.extend(f"- {key}: {value}" for key, value in sorted(report["task_type_counts"].items()))
            lines.extend(["", "## Kandidatenqualität", "", f"- Abgeschlossene ideale Bewertungen: {report['completed_ideal_evaluations']}", f"- Funktionale Kandidaten: {report['functional_candidates']}", f"- Funktionale Rate: {report['functional_rate_among_completed']}", f"- Erfolgreiche Robustheitsprofile: {report['completed_robustness_profiles']}", f"- Nicht abgeschlossene Robustheitsprofile: {report['noncompleted_robustness_profiles']}", "", "## Splits", ""])
            lines.extend(f"- {key}: {value} Gruppen" for key, value in sorted(report["split_group_counts"].items()))
            lines.extend(["", "## Duplikate", "", f"- Doppelte Kandidatenschaltungen innerhalb einer Aufgabe: {report['duplicate_candidate_circuits_within_task']}", f"- Gruppen mit identischem Aufgabeninhalt: {len(report['duplicate_task_content_groups'])}", ""])
            md_path = Path(markdown_path)
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text("\n".join(lines), encoding="utf-8")
        return report


__all__ = ["DatasetReporter"]
