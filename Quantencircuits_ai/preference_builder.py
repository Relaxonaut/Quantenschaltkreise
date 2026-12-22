"""Build evidence-based preference pairs without forcing metric trade-offs."""
from __future__ import annotations

import uuid
from typing import Any, Mapping, Sequence


class PreferenceBuilder:
    VERSION = "0.1.0"

    def __init__(self, *, max_pairs_per_task: int = 12, min_robustness_delta: float = 1e-4) -> None:
        if max_pairs_per_task < 1:
            raise ValueError("max_pairs_per_task muss mindestens 1 sein.")
        if min_robustness_delta < 0:
            raise ValueError("min_robustness_delta darf nicht negativ sein.")
        self.max_pairs_per_task = max_pairs_per_task
        self.min_robustness_delta = float(min_robustness_delta)

    @staticmethod
    def _ideal(candidate: Mapping[str, Any]) -> Mapping[str, Any] | None:
        evaluation = candidate.get("evaluation")
        return evaluation.get("ideal") if isinstance(evaluation, Mapping) else None

    @staticmethod
    def _metrics(candidate: Mapping[str, Any]) -> Mapping[str, Any]:
        ideal = PreferenceBuilder._ideal(candidate) or {}
        metrics = ideal.get("metrics")
        return metrics if isinstance(metrics, Mapping) else {}

    @staticmethod
    def _evaluated_functional(candidate: Mapping[str, Any]) -> bool:
        ideal = PreferenceBuilder._ideal(candidate) or {}
        return (
            ideal.get("evaluation_status") == "completed"
            and ideal.get("valid") is True
            and ideal.get("functional") is True
        )

    @staticmethod
    def _make_pair(
        task_id: str,
        chosen: Mapping[str, Any],
        rejected: Mapping[str, Any],
        preference_type: str,
        reason: str,
        *,
        metric: str | None = None,
        chosen_value: float | None = None,
        rejected_value: float | None = None,
    ) -> dict[str, Any]:
        comparison: dict[str, Any] = {"reason": reason}
        if metric is not None:
            comparison["primary_metric"] = metric
        if chosen_value is not None:
            comparison["chosen_value"] = float(chosen_value)
        if rejected_value is not None:
            comparison["rejected_value"] = float(rejected_value)
        return {
            "schema_version": "1.0",
            "preference_pair_id": f"pref_{uuid.uuid4().hex}",
            "task_id": task_id,
            "chosen_candidate_id": chosen["candidate_id"],
            "rejected_candidate_id": rejected["candidate_id"],
            "preference_type": preference_type,
            "comparison": comparison,
            "provenance": {"method": "evaluator_rule_based", "policy_version": PreferenceBuilder.VERSION},
        }

    @staticmethod
    def _pareto_dominates(chosen: Mapping[str, Any], rejected: Mapping[str, Any], keys: Sequence[str]) -> tuple[bool, str | None, float | None, float | None]:
        cm, rm = PreferenceBuilder._metrics(chosen), PreferenceBuilder._metrics(rejected)
        comparisons: list[tuple[str, float, float]] = []
        for key in keys:
            left, right = cm.get(key), rm.get(key)
            if isinstance(left, bool) or isinstance(right, bool) or not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
                continue
            comparisons.append((key, float(left), float(right)))
        if not comparisons:
            return False, None, None, None
        if any(left > right for _, left, right in comparisons):
            return False, None, None, None
        strict = [(key, left, right) for key, left, right in comparisons if left < right]
        if not strict:
            return False, None, None, None
        # Primary metric reported is the largest absolute relative improvement.
        key, left, right = max(strict, key=lambda row: (row[2] - row[1]) / max(abs(row[2]), 1.0))
        return True, key, left, right

    @staticmethod
    def _robustness_metrics(candidate: Mapping[str, Any]) -> dict[str, float]:
        evaluation = candidate.get("evaluation") or {}
        robustness = evaluation.get("robustness") or {}
        output: dict[str, float] = {}
        for profile in robustness.get("profiles", []):
            if profile.get("status") != "completed" or not isinstance(profile.get("metrics"), Mapping):
                continue
            metric = profile["metrics"].get("noisy_fidelity")
            if isinstance(metric, (int, float)) and not isinstance(metric, bool):
                output[profile["noise_profile_id"]] = float(metric)
        return output

    def build_for_task(
        self,
        task: Mapping[str, Any],
        candidates: Sequence[Mapping[str, Any]],
        *,
        existing_pairs: Sequence[Mapping[str, Any]] = (),
    ) -> list[dict[str, Any]]:
        task_id = task["task_id"]
        pool = [candidate for candidate in candidates if candidate.get("task_id") == task_id]
        pairs: list[dict[str, Any]] = []
        seen = {
            (pair.get("chosen_candidate_id"), pair.get("rejected_candidate_id"), pair.get("preference_type"))
            for pair in existing_pairs if pair.get("task_id") == task_id
        }

        def add(chosen: Mapping[str, Any], rejected: Mapping[str, Any], kind: str, reason: str,
                metric: str | None = None, chosen_value: float | None = None, rejected_value: float | None = None) -> None:
            signature = (chosen["candidate_id"], rejected["candidate_id"], kind)
            if signature in seen or len(pairs) >= self.max_pairs_per_task:
                return
            seen.add(signature)
            pairs.append(self._make_pair(task_id, chosen, rejected, kind, reason,
                                         metric=metric, chosen_value=chosen_value, rejected_value=rejected_value))

        good = [item for item in pool if self._evaluated_functional(item)]
        bad_evaluated = [
            item for item in pool
            if (self._ideal(item) or {}).get("evaluation_status") == "completed"
            and ((self._ideal(item) or {}).get("valid") is not True or (self._ideal(item) or {}).get("functional") is not True)
        ]
        malformed = [item for item in pool if item.get("processing", {}).get("status") in {"parse_error", "validation_error"}]

        # Correctness preferences require a completed comparison, not a simulator failure.
        if good:
            chosen = good[0]
            for rejected in bad_evaluated[:3]:
                add(chosen, rejected, "correctness", "Beide Kandidaten wurden bewertet; nur chosen ist funktional korrekt.")
            for rejected in malformed[:2]:
                add(chosen, rejected, "validity", "Chosen ist ein ausgewerteter, funktionaler Kandidat; rejected scheitert an Parse- oder Validierungsprüfung.")

        # For optimisation tasks, the task's declared primary objective determines
        # pair direction. Do not rank candidates by incomparable secondary metrics.
        if task.get("task_type") == "circuit_optimization":
            target = task["input"]["data"]["optimization_target"]
            metric = target["primary_metric"]
            field = "gate_count" if metric == "gate_count" else "circuit_depth"
            for i, left in enumerate(good):
                lm = self._metrics(left).get(field)
                if not isinstance(lm, (int, float)):
                    continue
                for right in good[i + 1:]:
                    rm = self._metrics(right).get(field)
                    if not isinstance(rm, (int, float)) or lm == rm:
                        continue
                    better, worse = (left, right) if lm < rm else (right, left)
                    add(better, worse, "efficiency", f"Beide Kandidaten erhalten die Funktion; das erklärte Primärziel {metric} ist geringer.", metric, self._metrics(better).get(field), self._metrics(worse).get(field))
        else:
            # For state/gate synthesis, only record a strict Pareto improvement
            # across all compared metrics. No arbitrary weighted ranking.
            keys = ("gate_count", "two_qubit_gate_count", "circuit_depth", "ancilla_count")
            for i, left in enumerate(good):
                for right in good[i + 1:]:
                    dominates, metric, left_value, right_value = self._pareto_dominates(left, right, keys)
                    if dominates:
                        add(left, right, "efficiency", "Strikte Pareto-Verbesserung ohne Verschlechterung einer verglichenen Effizienzmetrik.", metric, left_value, right_value)
                    else:
                        reverse, metric, left_value, right_value = self._pareto_dominates(right, left, keys)
                        if reverse:
                            add(right, left, "efficiency", "Strikte Pareto-Verbesserung ohne Verschlechterung einer verglichenen Effizienzmetrik.", metric, left_value, right_value)

        # Robustness preference only when one candidate has a higher noisy
        # fidelity on every common profile and no worse ideal efficiency.
        for i, left in enumerate(good):
            left_robust = self._robustness_metrics(left)
            for right in good[i + 1:]:
                right_robust = self._robustness_metrics(right)
                common = sorted(set(left_robust) & set(right_robust))
                if not common:
                    continue
                # Efficiency must be equal or better, not incomparable.
                lm, rm = self._metrics(left), self._metrics(right)
                shared = [key for key in ("gate_count", "two_qubit_gate_count", "circuit_depth", "ancilla_count") if isinstance(lm.get(key), (int, float)) and isinstance(rm.get(key), (int, float))]
                left_no_worse = bool(shared) and all(lm[key] <= rm[key] for key in shared)
                right_no_worse = bool(shared) and all(rm[key] <= lm[key] for key in shared)
                if left_no_worse and all(left_robust[p] >= right_robust[p] for p in common) and any(left_robust[p] - right_robust[p] >= self.min_robustness_delta for p in common):
                    add(left, right, "robustness", "Höhere Noisy-Fidelity auf mindestens einem gemeinsamen Profil, ohne Rückschritt bei den verglichenen Effizienzmetriken.")
                elif right_no_worse and all(right_robust[p] >= left_robust[p] for p in common) and any(right_robust[p] - left_robust[p] >= self.min_robustness_delta for p in common):
                    add(right, left, "robustness", "Höhere Noisy-Fidelity auf mindestens einem gemeinsamen Profil, ohne Rückschritt bei den verglichenen Effizienzmetriken.")

        return pairs


__all__ = ["PreferenceBuilder"]
