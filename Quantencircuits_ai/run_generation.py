"""Command line entry point for long-running, resumable data generation."""
from __future__ import annotations

import argparse
import json

import generation_core
from candidate_factory import CandidateFactory
from continuous_generator import ContinuousGenerator
from dataset_report import DatasetReporter
from dataset_store import DatasetStore
from evaluation_pipeline import EvaluationPipeline
from open_generator import MixedTaskGenerator, OpenTaskGenerator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Datensatzordner (Wiederaufnahme bei gleichem Ordner)")
    parser.add_argument("--max-tasks", type=int, help="neue Aufgaben in diesem Lauf (Standard: endlos)")
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--open-fraction", type=float, default=0.7)
    parser.add_argument("--proposals", type=int, default=4)
    parser.add_argument("--record-budget-kib", type=int, default=128, help="0 = nur Simulationsspeicher begrenzt")
    parser.add_argument("--verify-budget-mib", type=int, default=4,
                        help="Operatorgröße je Verifikation; 0 = nur Simulationsspeicher begrenzt")
    parser.add_argument("--noise", action="store_true", help="Robustheitsprofil p1q=0.001, p2q=0.01 (langsam)")
    args = parser.parse_args()
    if not args.verify_budget_mib:
        generation_core.VERIFY_WORK_BUDGET = None

    generation_core.set_record_byte_budget(args.record_budget_kib * 1024 or None)
    generation_core.set_verify_byte_budget(args.verify_budget_mib * 1024**2 or None)
    source = MixedTaskGenerator(open_fraction=args.open_fraction,
                                open_generator=OpenTaskGenerator(proposals=args.proposals))
    store = DatasetStore(args.out, seed=args.seed)
    profiles = [{"profile_id": "depol_default", "p_1q": 0.001, "p_2q": 0.01}] if args.noise else []
    generator = ContinuousGenerator(
        task_generators=source.task_generators, store=store, observer=source.observe,
        evaluation_pipeline=EvaluationPipeline(noise_profiles=profiles),
        candidate_factory=CandidateFactory(), seed=args.seed,
    )
    result = generator.run(
        max_tasks=args.max_tasks, max_seconds=args.max_seconds,
        on_task_complete=lambda e: print(f"{e['task_type']:22} {e['difficulty']:6} "
                                         f"Kandidaten={e['candidate_count']:3} Paare={e['preference_count']}", flush=True))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if store.tasks:
        DatasetReporter(store).write(store.root / "report.json", store.root / "report.md")


if __name__ == "__main__":
    main()
