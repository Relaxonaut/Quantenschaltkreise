"""Export generic SFT and preference JSONL without owning training code."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from training_interface import TrainingInterface
from dataset_store import DatasetStore


def _write_jsonl_atomic(path: str | Path, records: list[dict[str, Any]]) -> int:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                count += 1
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp_name, destination)
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
    return count


class DatasetExporter:
    def __init__(self, store: DatasetStore, *, interface: TrainingInterface | None = None) -> None:
        self.store = store
        self.interface = interface or TrainingInterface()

    def export_sft(self, path: str | Path, *, split: str = "train") -> int:
        solution_by_task = {}
        for solution in self.store.solutions.values():
            solution_by_task.setdefault(solution["task_id"], solution)
        records: list[dict[str, Any]] = []
        for task_id, solution in solution_by_task.items():
            task = self.store.tasks[task_id]
            if self.store.split_for_task(task) != split:
                continue
            candidate = self.store.candidates[solution["candidate_id"]]
            if candidate["processing"]["status"] != "evaluated":
                continue
            ideal = candidate["evaluation"]["ideal"]
            if ideal["valid"] is not True or ideal["functional"] is not True:
                continue
            if task["task_type"] == "circuit_optimization" and ideal.get("optimization", {}).get("objective_satisfied") is not True:
                continue
            records.append({
                "task_id": task_id,
                "task_type": task["task_type"],
                "split": split,
                "messages": self.interface.build_prompt(task),
                "completion": json.dumps(candidate["parsed_candidate"], ensure_ascii=False, separators=(",", ":")),
            })
        records.sort(key=lambda item: item["task_id"])
        return _write_jsonl_atomic(path, records)

    def export_preferences(self, path: str | Path, *, split: str = "train") -> int:
        records: list[dict[str, Any]] = []
        for pair in self.store.preferences.values():
            task = self.store.tasks[pair["task_id"]]
            if self.store.split_for_task(task) != split:
                continue
            chosen = self.store.candidates[pair["chosen_candidate_id"]]
            rejected = self.store.candidates[pair["rejected_candidate_id"]]
            chosen_text = chosen.get("raw_output") or json.dumps(chosen.get("parsed_candidate"), ensure_ascii=False)
            rejected_text = rejected.get("raw_output") or json.dumps(rejected.get("parsed_candidate"), ensure_ascii=False)
            records.append({
                "preference_pair_id": pair["preference_pair_id"],
                "task_id": task["task_id"],
                "task_type": task["task_type"],
                "split": split,
                "preference_type": pair["preference_type"],
                "messages": self.interface.build_prompt(task),
                "chosen": chosen_text,
                "rejected": rejected_text,
                "comparison": pair["comparison"],
            })
        records.sort(key=lambda item: item["preference_pair_id"])
        return _write_jsonl_atomic(path, records)

    def export_all(self, root: str | Path) -> dict[str, int]:
        root = Path(root)
        counts: dict[str, int] = {}
        for split in ("train", "validation", "test"):
            counts[f"sft_{split}"] = self.export_sft(root / f"sft_{split}.jsonl", split=split)
            counts[f"preferences_{split}"] = self.export_preferences(root / f"preferences_{split}.jsonl", split=split)
        return counts


__all__ = ["DatasetExporter"]
