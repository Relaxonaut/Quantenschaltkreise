"""Crash-conscious JSONL persistence and group-level train/validation/test splits."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Mapping

from dataset_schema import (
    SCHEMA_VERSION,
    DatasetRelationshipError,
    read_jsonl,
    validate_candidate,
    validate_dataset_bundle,
    validate_preference_pair,
    validate_solution,
    validate_split_manifest,
    validate_task_record,
)


class DatasetStore:
    """Append-only record store; each successful append is flushed and fsynced.

    Use a single writer process. Candidate evaluation can be parallelized by
    workers, but send completed records back through this store's writer.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        seed: int = 42,
        train_fraction: float = 0.80,
        validation_fraction: float = 0.10,
    ) -> None:
        if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
            raise ValueError("Split-Anteile müssen zwischen 0 und 1 liegen.")
        if train_fraction + validation_fraction >= 1:
            raise ValueError("train_fraction + validation_fraction muss kleiner als 1 sein.")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.paths = {
            "tasks": self.root / "tasks.jsonl",
            "candidates": self.root / "candidates.jsonl",
            "solutions": self.root / "solutions.jsonl",
            "preferences": self.root / "preferences.jsonl",
            "splits": self.root / "splits.json",
        }
        self._lock = threading.RLock()
        self.seed = int(seed)
        self.train_fraction = float(train_fraction)
        self.validation_fraction = float(validation_fraction)

        self.tasks = self._load("tasks", validate_task_record)
        self.candidates = self._load("candidates", validate_candidate)
        self.solutions = self._load("solutions", validate_solution)
        self.preferences = self._load("preferences", validate_preference_pair)
        if self.paths["splits"].exists():
            self.split_manifest = json.loads(self.paths["splits"].read_text(encoding="utf-8"))
            self.split_manifest = validate_split_manifest(self.split_manifest)
            self.seed = self.split_manifest["seed"]
        else:
            if self.tasks:
                raise DatasetRelationshipError("tasks.jsonl existiert, aber splits.json fehlt.")
            self.split_manifest = {
                "schema_version": SCHEMA_VERSION,
                "strategy": "group_holdout",
                "seed": self.seed,
                "assignments": {},
            }
        self._group_families: dict[str, str] = {}
        for task in self.tasks.values():
            meta = task["metadata"]
            previous = self._group_families.setdefault(meta["split_group_id"], meta["family_id"])
            if previous != meta["family_id"]:
                raise DatasetRelationshipError("Eine split_group_id ist mehreren family_id-Werten zugeordnet.")

    def _load(self, key: str, validator: Any) -> dict[str, dict[str, Any]]:
        path = self.paths[key]
        if not path.exists():
            return {}
        self._repair_torn_tail(path)
        records = read_jsonl(path, validator=validator)
        id_field = {"tasks": "task_id", "candidates": "candidate_id", "solutions": "solution_id", "preferences": "preference_pair_id"}[key]
        indexed: dict[str, dict[str, Any]] = {}
        for record in records:
            record_id = record[id_field]
            if record_id in indexed:
                raise DatasetRelationshipError(f"Doppelte {key}-ID beim Laden: {record_id}.")
            indexed[record_id] = record
        return indexed

    @staticmethod
    def _repair_torn_tail(path: Path) -> None:
        """Remove a final line without newline (write cut off by a crash)."""
        with path.open("rb+") as file:
            size = file.seek(0, os.SEEK_END)
            if size == 0:
                return
            file.seek(size - 1)
            if file.read(1) == b"\n":
                return
            position = size
            while position > 0:
                step = min(65536, position)
                position -= step
                file.seek(position)
                newline = file.read(step).rfind(b"\n")
                if newline >= 0:
                    position += newline + 1
                    break
            file.seek(position)
            path.with_suffix(".torn").write_bytes(file.read())
            file.truncate(position)

    @staticmethod
    def new_id(prefix: str) -> str:
        return f"{prefix}_{os.urandom(16).hex()}"

    def _write_manifest(self) -> None:
        manifest = validate_split_manifest(self.split_manifest)
        destination = self.paths["splits"]
        fd, temp_name = tempfile.mkstemp(prefix=".splits.", suffix=".tmp", dir=self.root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
                json.dump(manifest, file, ensure_ascii=False, allow_nan=False, indent=2)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp_name, destination)
        finally:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass
        self.split_manifest = manifest

    def _assign_split(self, group_id: str, family_id: str) -> str:
        previous_family = self._group_families.get(group_id)
        if previous_family is not None and previous_family != family_id:
            raise DatasetRelationshipError(
                f"split_group_id {group_id!r} gehört bereits zu family_id {previous_family!r}, nicht {family_id!r}."
            )
        self._group_families[group_id] = family_id
        assignments = self.split_manifest["assignments"]
        if group_id not in assignments:
            digest = hashlib.sha256(f"{self.seed}:{group_id}".encode("utf-8")).digest()
            value = int.from_bytes(digest[:8], "big") / 2**64
            if value < self.train_fraction:
                split = "train"
            elif value < self.train_fraction + self.validation_fraction:
                split = "validation"
            else:
                split = "test"
            assignments[group_id] = split
            self._write_manifest()
        return assignments[group_id]

    def split_for_task(self, task: Mapping[str, Any]) -> str:
        normalized = validate_task_record(task)
        group_id = normalized["metadata"]["split_group_id"]
        try:
            return self.split_manifest["assignments"][group_id]
        except KeyError as exc:
            raise DatasetRelationshipError(f"Keine Split-Zuordnung für {group_id!r}.") from exc

    def _append(self, key: str, record: Mapping[str, Any], validator: Any, id_field: str) -> dict[str, Any]:
        normalized = validator(record)
        record_id = normalized[id_field]
        index = getattr(self, key)
        if record_id in index:
            raise DatasetRelationshipError(f"Doppelte {key}-ID: {record_id!r}.")
        encoded = json.dumps(normalized, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        # One writer process; the lock prevents interleaved writes by threads.
        with self.paths[key].open("a", encoding="utf-8", newline="\n") as file:
            file.write(encoded + "\n")
            file.flush()
            os.fsync(file.fileno())
        index[record_id] = normalized
        return normalized

    def add_task(self, task: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            normalized = validate_task_record(task)
            meta = normalized["metadata"]
            self._assign_split(meta["split_group_id"], meta["family_id"])
            return self._append("tasks", normalized, validate_task_record, "task_id")

    def add_candidate(self, candidate: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            task_id = candidate.get("task_id")
            if task_id not in self.tasks:
                raise DatasetRelationshipError(f"Candidate verweist auf unbekannte task_id {task_id!r}.")
            return self._append("candidates", candidate, validate_candidate, "candidate_id")

    def add_solution(self, solution: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            task_id = solution.get("task_id")
            candidate_id = solution.get("candidate_id")
            if task_id not in self.tasks or candidate_id not in self.candidates:
                raise DatasetRelationshipError("Solution verweist auf eine unbekannte Task oder Candidate-ID.")
            if self.candidates[candidate_id]["task_id"] != task_id:
                raise DatasetRelationshipError("Solution und Candidate gehören nicht zur selben Task.")
            return self._append("solutions", solution, validate_solution, "solution_id")

    def add_preference(self, pair: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            task_id = pair.get("task_id")
            chosen_id = pair.get("chosen_candidate_id")
            rejected_id = pair.get("rejected_candidate_id")
            if task_id not in self.tasks or chosen_id not in self.candidates or rejected_id not in self.candidates:
                raise DatasetRelationshipError("Preference verweist auf eine unbekannte Task- oder Candidate-ID.")
            if self.candidates[chosen_id]["task_id"] != task_id or self.candidates[rejected_id]["task_id"] != task_id:
                raise DatasetRelationshipError("Beide Preference-Kandidaten müssen zur angegebenen Task gehören.")
            return self._append("preferences", pair, validate_preference_pair, "preference_pair_id")

    def validate_all(self) -> dict[str, Any]:
        with self._lock:
            return validate_dataset_bundle(
                tasks=self.tasks.values(),
                candidates=self.candidates.values(),
                solutions=self.solutions.values(),
                preferences=self.preferences.values(),
                split_manifest=self.split_manifest,
            )


__all__ = ["DatasetStore"]
