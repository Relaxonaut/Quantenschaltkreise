"""Resumable generation/evaluation/storage loop.

Each attempt draws its RNG from (seed, task index, attempt), so the random state
is fully described by two integers in ``generator_state.json``.  A journal entry
is written before a task is stored; after a crash the unfinished task is
completed with deterministic record IDs, so nothing is duplicated.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
import time
from collections import Counter
from typing import Any, Callable, Mapping

from candidate_factory import CandidateFactory
from dataset_store import DatasetStore
from evaluation_pipeline import EvaluationPipeline
from leakage import benchmark_keys, lineage_keys
from preference_builder import PreferenceBuilder


def _digest(*parts: Any) -> str:
    return hashlib.sha256("\x1f".join(map(str, parts)).encode("utf-8")).hexdigest()


class ContinuousGenerator:
    """Run task generators until a limit or user interrupt.

    ``task_generators`` maps each task_type to ``(rng, difficulty)`` returning
    ``{"task": ..., "reference_candidate": ...}``.
    """

    VERSION = "0.2.0"
    TASK_ORDER = ("state_preparation", "gate_synthesis", "circuit_optimization")
    DIFFICULTIES = ("easy", "medium", "hard")

    def __init__(
        self,
        *,
        task_generators: Mapping[str, Callable[[random.Random, str], Mapping[str, Any]]],
        store: DatasetStore,
        evaluation_pipeline: EvaluationPipeline,
        candidate_factory: CandidateFactory | None = None,
        preference_builder: PreferenceBuilder | None = None,
        seed: int = 42,
        observer: Callable[[Mapping[str, Any]], None] | None = None,
        exclude_benchmarks: bool = True,
    ) -> None:
        missing = set(self.TASK_ORDER) - set(task_generators)
        if missing:
            raise ValueError(f"Task-Generator fehlen: {', '.join(sorted(missing))}.")
        self.task_generators = dict(task_generators)
        self.store = store
        self.evaluation_pipeline = evaluation_pipeline
        self.candidate_factory = candidate_factory or CandidateFactory()
        self.preference_builder = preference_builder or PreferenceBuilder()
        self.seed = int(seed)
        self.observer = observer
        self.exclude_benchmarks = exclude_benchmarks
        self.state_path = store.root / "generator_state.json"

    # -- persistent state ---------------------------------------------------
    def _load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            if state["seed"] != self.seed:
                raise ValueError(
                    f"Dieser Datensatz wurde mit seed={state['seed']} begonnen, nicht {self.seed}.")
            return state
        return {"state_version": 1, "seed": self.seed, "next_index": 0, "pending": None}

    def _save_state(self, state: Mapping[str, Any]) -> None:
        fd, temp = tempfile.mkstemp(prefix=".state.", suffix=".tmp", dir=self.store.root)
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(state, file, ensure_ascii=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, self.state_path)

    def _lock(self):
        handle = (self.store.root / ".writer.lock").open("a")
        try:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:  # non-POSIX: single-writer rule is the caller's duty
            pass
        except OSError:
            handle.close()
            raise RuntimeError("Ein anderer Generator schreibt bereits in diesen Datensatz.")
        return handle

    @staticmethod
    def _content_key(task: Mapping[str, Any]) -> str:
        return _digest(task["task_type"], task["logical_num_qubits"],
                       json.dumps(task["input"], sort_keys=True))

    @staticmethod
    def _best_solution(task: Mapping[str, Any], records: list[dict[str, Any]]) -> dict[str, Any] | None:
        accepted = []
        for record in records:
            if record["processing"]["status"] != "evaluated":
                continue
            ideal = record["evaluation"]["ideal"]
            if ideal["valid"] is not True or ideal["functional"] is not True:
                continue
            if task["task_type"] == "circuit_optimization" and (ideal.get("optimization") or {}).get("objective_satisfied") is not True:
                continue
            accepted.append(record)
        if not accepted:
            return None

        def rank(record):
            metrics = record["evaluation"]["ideal"]["metrics"]
            fields = ["gate_count", "two_qubit_gate_count", "circuit_depth", "ancilla_count"]
            if task["task_type"] == "circuit_optimization":
                primary = task["input"]["data"]["optimization_target"]["primary_metric"]
                fields = ["gate_count" if primary == "gate_count" else "circuit_depth",
                          "two_qubit_gate_count", "gate_count", "circuit_depth"]
            return tuple(metrics.get(f) if metrics.get(f) is not None else float("inf") for f in fields)

        return min(accepted, key=rank)

    def _complete(self, task: dict[str, Any], reference: Mapping[str, Any]) -> dict[str, int]:
        """Create all records of one stored task; safe to call again after a crash."""
        task_id = task["task_id"]
        rng = random.Random(int(_digest(self.seed, task_id)[:16], 16))
        records = []
        created = Counter(candidates=0, solutions=0, preferences=0)
        for proposal in self.candidate_factory.generate_candidates(task, reference, rng=rng):
            candidate_id = "cand_" + _digest(task_id, proposal.raw_output)[:32]
            record = self.store.candidates.get(candidate_id)
            if record is None:
                record, _ = self.evaluation_pipeline.process_candidate(
                    task, proposal.raw_output, candidate_id=candidate_id, source=proposal.source,
                    metadata={"variant_name": proposal.variant_name, "pipeline_version": self.VERSION})
                record = self.store.add_candidate(record)
                created["candidates"] += 1
            records.append(record)

        best = self._best_solution(task, records)
        solution_id = "sol_" + _digest(task_id)[:32]
        if best is not None and solution_id not in self.store.solutions:
            acceptance = {"verification_status": "completed", "functional": True}
            if task["task_type"] == "circuit_optimization":
                acceptance["objective_satisfied"] = True
            self.store.add_solution({
                "schema_version": "1.0", "solution_id": solution_id, "task_id": task_id,
                "candidate_id": best["candidate_id"], "acceptance": acceptance,
                "metadata": {"selection_method": "best_evaluated_candidate",
                             "generator_difficulty": task["metadata"].get("difficulty")}})
            created["solutions"] += 1

        for pair in self.preference_builder.build_for_task(task, records):
            pair["preference_pair_id"] = "pref_" + _digest(
                pair["chosen_candidate_id"], pair["rejected_candidate_id"], pair["preference_type"])[:32]
            if pair["preference_pair_id"] not in self.store.preferences:
                self.store.add_preference(pair)
                created["preferences"] += 1
        return {**created, "total_candidates": len(records), "solution_created": best is not None}

    def run(
        self,
        *,
        max_tasks: int | None = None,
        max_seconds: float | None = None,
        max_consecutive_generation_errors: int = 5,
        max_consecutive_skips: int = 1000,
        on_task_complete: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """``max_consecutive_skips`` only stops a stalled run (exhausted source)."""
        if max_tasks is not None and max_tasks < 1:
            raise ValueError("max_tasks muss mindestens 1 sein oder None.")
        if max_consecutive_generation_errors < 1:
            raise ValueError("max_consecutive_generation_errors muss mindestens 1 sein.")
        if max_seconds is not None and max_seconds <= 0:
            raise ValueError("max_seconds muss positiv sein oder None.")
        lock = self._lock()
        try:
            return self._run(max_tasks, max_seconds, max_consecutive_generation_errors,
                             max_consecutive_skips, on_task_complete)
        finally:
            lock.close()

    def _run(self, max_tasks, max_seconds, max_errors, max_skips, on_task_complete):
        started = time.monotonic()
        state = self._load_state()
        reserved = benchmark_keys() if self.exclude_benchmarks else frozenset()
        totals: Counter = Counter()
        contents: set[str] = set()
        key_groups: dict[str, str] = {}
        for task in self.store.tasks.values():
            totals[task["task_type"]] += 1
            contents.add(self._content_key(task))
            keys = task["metadata"].get("lineage_keys") or lineage_keys(task, None)
            for key in keys:
                key_groups.setdefault(key, task["metadata"]["split_group_id"])
            if self.observer:
                self.observer(task)

        counts = {name: 0 for name in self.TASK_ORDER}
        stats: Counter = Counter()
        messages: list[str] = []
        errors_in_row = skips_in_row = 0
        attempt = 0
        stopped_by = "limit_reached"

        def note(label: str, task_type: str, exc: Exception) -> None:
            if len(messages) < 100:
                messages.append(f"{task_type}: {label}: {exc}")

        try:
            pending = state.get("pending")
            if pending:
                task = self.store.tasks.get(pending["task_id"])
                if task is not None:
                    result = self._complete(task, pending["reference_candidate"])
                    stats.update({k: result[k] for k in ("candidates", "solutions", "preferences")})
                    stats["recovered"] += 1
                    state["next_index"] += 1
                state["pending"] = None
                self._save_state(state)

            while max_tasks is None or sum(counts.values()) < max_tasks:
                if max_seconds is not None and time.monotonic() - started >= max_seconds:
                    stopped_by = "time_limit_reached"
                    break
                if errors_in_row >= max_errors:
                    stopped_by = "too_many_generation_errors"
                    break
                if skips_in_row >= max_skips:
                    stopped_by = "stalled_on_skips"
                    break
                index = state["next_index"]
                task_type = min(self.TASK_ORDER, key=lambda t: (totals[t], self.TASK_ORDER.index(t)))
                difficulty = self.DIFFICULTIES[totals[task_type] % len(self.DIFFICULTIES)]
                rng = random.Random(int(_digest(self.seed, index, attempt)[:16], 16))
                try:
                    case = self.task_generators[task_type](rng, difficulty)
                    task = dict(case["task"])
                    reference = dict(case["reference_candidate"])
                    if task.get("task_type") != task_type:
                        raise ValueError(f"Generator {task_type} lieferte task_type={task.get('task_type')!r}.")
                    metadata = dict(task["metadata"])
                    keys = lineage_keys(task, reference)
                    content = self._content_key(task)
                    groups = {key_groups[k] for k in keys if k in key_groups}
                    assignments = self.store.split_manifest["assignments"]
                    reason = None
                    if content in contents or task["task_id"] in self.store.tasks:
                        reason = "duplicate"
                    elif reserved.intersection(keys):
                        reason = "benchmark_overlap"
                    elif len({assignments[g] for g in groups}) > 1:
                        reason = "cross_split_lineage"
                    if reason:
                        stats[reason] += 1
                        skips_in_row += 1
                        attempt += 1
                        continue
                    if groups:
                        group = sorted(groups)[0]
                        metadata["split_group_id"] = group
                        metadata["generator_family_id"] = metadata["family_id"]
                        metadata["family_id"] = next(
                            t["metadata"]["family_id"] for t in self.store.tasks.values()
                            if t["metadata"]["split_group_id"] == group)
                    metadata["lineage_keys"] = keys
                    metadata["generation"] = {"seed": self.seed, "index": index, "attempt": attempt}
                    task["metadata"] = metadata
                    state["pending"] = {"task_id": task["task_id"], "reference_candidate": reference}
                    self._save_state(state)
                    stored = self.store.add_task(task)
                except MemoryError as exc:  # valid task, beyond the resource budget
                    stats["resource_skips"] += 1
                    note("Ressourcenbudget", task_type, exc)
                    skips_in_row += 1
                    attempt += 1
                    continue
                except Exception as exc:
                    if type(exc).__name__ == "NoImprovement":
                        stats["no_improvement"] += 1
                        skips_in_row += 1
                    else:
                        stats["generation_errors"] += 1
                        errors_in_row += 1
                        note(type(exc).__name__, task_type, exc)
                    attempt += 1
                    continue

                contents.add(content)
                for key in keys:
                    key_groups.setdefault(key, stored["metadata"]["split_group_id"])
                if self.observer:
                    self.observer(stored)
                result = self._complete(stored, reference)
                stats.update({k: result[k] for k in ("candidates", "solutions", "preferences")})
                counts[task_type] += 1
                totals[task_type] += 1
                state["next_index"] = index + 1
                state["pending"] = None
                self._save_state(state)
                errors_in_row = skips_in_row = attempt = 0
                if on_task_complete is not None:
                    on_task_complete({
                        "task_id": stored["task_id"], "task_type": task_type, "difficulty": difficulty,
                        "candidate_count": result["total_candidates"],
                        "solution_created": result["solution_created"],
                        "preference_count": result["preferences"]})
        except KeyboardInterrupt:
            stopped_by = "keyboard_interrupt"

        return {
            "tasks_generated": sum(counts.values()),
            "tasks_by_type": counts,
            "recovered_tasks": stats["recovered"],
            "candidates_generated": stats["candidates"],
            "solutions_created": stats["solutions"],
            "preference_pairs_created": stats["preferences"],
            "generation_errors": stats["generation_errors"],
            "generation_error_messages": messages,
            "skipped": {k: stats[k] for k in ("duplicate", "benchmark_overlap", "cross_split_lineage",
                                              "resource_skips", "no_improvement")},
            "elapsed_seconds": time.monotonic() - started,
            "stopped_by": stopped_by,
        }


__all__ = ["ContinuousGenerator"]
