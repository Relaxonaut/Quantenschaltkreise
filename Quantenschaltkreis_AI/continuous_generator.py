"""Continuous generation/evaluation/storage loop with deterministic balancing."""
from __future__ import annotations

import random
import time
from typing import Any, Callable, Mapping

from candidate_factory import CandidateFactory
from dataset_store import DatasetStore
from evaluation_pipeline import EvaluationPipeline
from preference_builder import PreferenceBuilder


class ContinuousGenerator:
    """Run task generators until a limit or user interrupt.

    ``task_generators`` maps each task_type to a function ``(rng, difficulty)``
    returning ``{"task": ..., "reference_candidate": ...}``.  The scientific
    task construction itself stays in generation_core.py.
    """

    VERSION = "0.1.0"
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
        if task["task_type"] == "circuit_optimization":
            metric = task["input"]["data"]["optimization_target"]["primary_metric"]
            field = "gate_count" if metric == "gate_count" else "circuit_depth"
            return min(accepted, key=lambda rec: (rec["evaluation"]["ideal"]["metrics"].get(field, float("inf")), rec["evaluation"]["ideal"]["metrics"].get("two_qubit_gate_count", float("inf"))))
        return min(accepted, key=lambda rec: (
            rec["evaluation"]["ideal"]["metrics"].get("gate_count", float("inf")),
            rec["evaluation"]["ideal"]["metrics"].get("two_qubit_gate_count", float("inf")),
            rec["evaluation"]["ideal"]["metrics"].get("circuit_depth", float("inf")),
            rec["evaluation"]["ideal"]["metrics"].get("ancilla_count", float("inf")),
        ))

    def run(
        self,
        *,
        max_tasks: int | None = None,
        max_seconds: float | None = None,
        max_consecutive_generation_errors: int = 5,
        on_task_complete: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        if max_tasks is not None and max_tasks < 1:
            raise ValueError("max_tasks muss mindestens 1 sein oder None.")
        if max_consecutive_generation_errors < 1:
            raise ValueError("max_consecutive_generation_errors muss mindestens 1 sein.")
        if max_seconds is not None and max_seconds <= 0:
            raise ValueError("max_seconds muss positiv sein oder None.")
        rng = random.Random(self.seed)
        started = time.monotonic()
        counts = {name: 0 for name in self.TASK_ORDER}
        candidate_count = solution_count = preference_count = 0
        generation_error_count = consecutive_generation_errors = 0
        generation_error_messages: list[str] = []
        task_index = 0
        stopped_by = "limit_reached"

        try:
            while max_tasks is None or sum(counts.values()) < max_tasks:
                if max_seconds is not None and time.monotonic() - started >= max_seconds:
                    stopped_by = "time_limit_reached"
                    break
                task_type = self.TASK_ORDER[task_index % len(self.TASK_ORDER)]
                difficulty = self.DIFFICULTIES[(task_index // len(self.TASK_ORDER)) % len(self.DIFFICULTIES)]
                try:
                    case = self.task_generators[task_type](rng, difficulty)
                    task = dict(case["task"])
                    reference = dict(case["reference_candidate"])
                    if task.get("task_type") != task_type:
                        raise ValueError(f"Generator {task_type} lieferte task_type={task.get('task_type')!r}.")
                    stored_task = self.store.add_task(task)
                except Exception as exc:
                    generation_error_count += 1
                    consecutive_generation_errors += 1
                    if len(generation_error_messages) < 100:
                        generation_error_messages.append(f"{task_type}/{difficulty}: {type(exc).__name__}: {exc}")
                    if consecutive_generation_errors >= max_consecutive_generation_errors:
                        stopped_by = "too_many_generation_errors"
                        break
                    task_index += 1
                    continue

                proposals = self.candidate_factory.generate_candidates(stored_task, reference, rng=rng)
                task_candidates: list[dict[str, Any]] = []
                for proposal in proposals:
                    record, _ = self.evaluation_pipeline.process_candidate(
                        stored_task,
                        proposal.raw_output,
                        candidate_id=self.store.new_id("cand"),
                        source=proposal.source,
                        metadata={"variant_name": proposal.variant_name, "pipeline_version": self.VERSION},
                    )
                    stored_candidate = self.store.add_candidate(record)
                    task_candidates.append(stored_candidate)
                    candidate_count += 1

                best = self._best_solution(stored_task, task_candidates)
                if best is not None:
                    solution = {
                        "schema_version": "1.0",
                        "solution_id": self.store.new_id("sol"),
                        "task_id": stored_task["task_id"],
                        "candidate_id": best["candidate_id"],
                        "acceptance": {
                            "verification_status": "completed",
                            "functional": True,
                            **({"objective_satisfied": True} if stored_task["task_type"] == "circuit_optimization" else {}),
                        },
                        "metadata": {"selection_method": "best_evaluated_candidate", "generator_difficulty": difficulty},
                    }
                    self.store.add_solution(solution)
                    solution_count += 1

                pairs = self.preference_builder.build_for_task(
                    stored_task,
                    task_candidates,
                    existing_pairs=list(self.store.preferences.values()),
                )
                for pair in pairs:
                    self.store.add_preference(pair)
                    preference_count += 1

                counts[task_type] += 1
                task_index += 1
                consecutive_generation_errors = 0
                if on_task_complete is not None:
                    on_task_complete({
                        "task_id": stored_task["task_id"],
                        "task_type": task_type,
                        "difficulty": difficulty,
                        "candidate_count": len(task_candidates),
                        "solution_created": best is not None,
                        "preference_count": len(pairs),
                    })
        except KeyboardInterrupt:
            stopped_by = "keyboard_interrupt"

        return {
            "tasks_generated": sum(counts.values()),
            "tasks_by_type": counts,
            "candidates_generated": candidate_count,
            "solutions_created": solution_count,
            "preference_pairs_created": preference_count,
            "generation_errors": generation_error_count,
            "generation_error_messages": generation_error_messages,
            "elapsed_seconds": time.monotonic() - started,
            "stopped_by": stopped_by,
        }


__all__ = ["ContinuousGenerator"]
