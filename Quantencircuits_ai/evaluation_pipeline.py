"""Bridge candidate outputs to TrainingInterface, evaluator and dataset schema."""
from __future__ import annotations

import json
import math
import uuid
from copy import deepcopy
from typing import Any, Callable, Mapping, Sequence

from dataset_schema import SCHEMA_VERSION as DATASET_SCHEMA_VERSION, validate_candidate
from training_interface import CandidateFormatError, TrainingInterface, validate_task


def _json_safe(value: Any) -> Any:
    """Round-trip values through JSON, handling NumPy scalar values safely."""
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    except (TypeError, ValueError):
        return str(value)


class EvaluationPipeline:
    """Parse, validate, evaluate and shape a candidate record.

    The evaluator itself is imported and called, never modified.  Robustness
    profiles are applied through evaluator.evaluate(..., noise_profile=...).
    """

    VERSION = "0.1.0"

    def __init__(
        self,
        *,
        evaluator_fn: Callable[..., Mapping[str, Any]] | None = None,
        noise_profiles: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        if evaluator_fn is None:
            evaluator_fn = TrainingInterface._load_evaluator()
        self._base_evaluator = evaluator_fn
        self.noise_profiles = self._validate_noise_profiles(noise_profiles)
        self.interface = TrainingInterface(evaluator_fn=self._evaluate_with_profiles)

    @staticmethod
    def _validate_noise_profiles(profiles: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        seen: set[str] = set()
        for index, raw in enumerate(profiles):
            if not isinstance(raw, Mapping):
                raise TypeError(f"noise_profiles[{index}] muss ein Mapping sein.")
            profile = dict(raw)
            profile_id = profile.get("profile_id")
            if not isinstance(profile_id, str) or not profile_id.strip():
                raise ValueError(f"noise_profiles[{index}].profile_id muss gesetzt sein.")
            if profile_id in seen:
                raise ValueError(f"Doppelte noise_profile profile_id: {profile_id!r}.")
            seen.add(profile_id)
            for field in ("p_1q", "p_2q"):
                value = profile.get(field)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
                    raise ValueError(f"noise_profiles[{index}].{field} muss zwischen 0 und 1 liegen.")
                profile[field] = float(value)
            normalized.append(profile)
        return normalized

    def _evaluate_with_profiles(self, task: str, circuit: Any, **kwargs: Any) -> dict[str, Any]:
        ideal_result = dict(self._base_evaluator(task, circuit, **kwargs))
        profile_results: list[dict[str, Any]] = []
        for profile in self.noise_profiles:
            profile_id = profile["profile_id"]
            parameters = {"p_1q": profile["p_1q"], "p_2q": profile["p_2q"]}
            try:
                noisy_result = self._base_evaluator(
                    task, circuit, **kwargs, noise_profile=deepcopy(profile)
                )
                robustness = dict(noisy_result.get("robustness") or {})
                robust_status = robustness.get("status")
                if robust_status == "completed":
                    metrics = {
                        key: value for key, value in robustness.items()
                        if key not in {"status", "noise_profile_id", "p_1q", "p_2q"}
                    }
                    profile_results.append({
                        "noise_profile_id": profile_id,
                        "status": "completed",
                        "parameters": parameters,
                        "metrics": _json_safe(metrics),
                        "errors": [],
                    })
                else:
                    reason = robust_status or "missing_robustness_result"
                    profile_results.append({
                        "noise_profile_id": profile_id,
                        "status": "error",
                        "parameters": parameters,
                        "metrics": None,
                        "errors": [f"Robustheitsstatus: {reason}.", json.dumps(_json_safe(robustness), ensure_ascii=False)],
                    })
            except Exception as exc:  # an individual noise profile must not erase the ideal result
                profile_results.append({
                    "noise_profile_id": profile_id,
                    "status": "error",
                    "parameters": parameters,
                    "metrics": None,
                    "errors": [f"{type(exc).__name__}: {exc}"],
                })
        ideal_result["_pipeline_robustness_profiles"] = profile_results
        return ideal_result

    @staticmethod
    def _raw_text(raw_output: Any) -> str:
        if isinstance(raw_output, str):
            return raw_output
        try:
            return json.dumps(raw_output, ensure_ascii=False, allow_nan=False, default=str)
        except (TypeError, ValueError):
            return repr(raw_output)

    @staticmethod
    def _base_record(
        *, task_id: str, candidate_id: str, raw_text: str, source: Mapping[str, Any],
        parsed_candidate: Any, processing_status: str, parse_success: bool | None,
        validation_success: bool | None, evaluation: Any = None, metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "schema_version": DATASET_SCHEMA_VERSION,
            "candidate_id": candidate_id,
            "task_id": task_id,
            "source": dict(source),
            "raw_output": raw_text,
            "parsed_candidate": deepcopy(parsed_candidate),
            "processing": {
                "status": processing_status,
                "parse_success": parse_success,
                "validation_success": validation_success,
            },
            "evaluation": evaluation,
        }
        if metadata:
            record["metadata"] = dict(metadata)
        return record

    def process_candidate(
        self,
        task: Mapping[str, Any],
        raw_output: Any,
        *,
        candidate_id: str | None = None,
        source: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return a schema-valid candidate record and the interface evaluation."""
        normalized_task = validate_task(task)
        candidate_id = candidate_id or f"cand_{uuid.uuid4().hex}"
        raw_text = self._raw_text(raw_output)
        source_data = dict(source or {"type": "imported"})
        base_metadata = dict(metadata or {})
        try:
            parsed = self.interface.parse_candidate(raw_output)
        except CandidateFormatError as exc:
            record = self._base_record(
                task_id=normalized_task["task_id"], candidate_id=candidate_id,
                raw_text=raw_text, source=source_data, parsed_candidate=None,
                processing_status="parse_error", parse_success=False,
                validation_success=None, metadata={**base_metadata, "processing_error": str(exc)},
            )
            return validate_candidate(record), {"evaluation_status": "not_evaluated", "errors": [str(exc)]}

        try:
            validated = self.interface.validate_candidate(parsed, normalized_task)
        except CandidateFormatError as exc:
            record = self._base_record(
                task_id=normalized_task["task_id"], candidate_id=candidate_id,
                raw_text=raw_text, source=source_data, parsed_candidate=parsed,
                processing_status="validation_error", parse_success=True,
                validation_success=False, metadata={**base_metadata, "processing_error": str(exc)},
            )
            return validate_candidate(record), {"evaluation_status": "not_evaluated", "errors": [str(exc)]}

        result = self.interface.evaluate_candidate(normalized_task, validated)
        status = result.get("evaluation_status")

        if status == "resource_limit_exceeded":
            # Schema v1.0 has no dedicated resource-limit status.  Keep the
            # candidate as validated-but-not-simulated and preserve the exact
            # distinction and resource report in metadata.
            record = self._base_record(
                task_id=normalized_task["task_id"], candidate_id=candidate_id,
                raw_text=raw_text, source=source_data, parsed_candidate=validated,
                processing_status="validated", parse_success=True,
                validation_success=True,
                metadata={**base_metadata, "evaluation_outcome": {
                    "status": "resource_limit_exceeded",
                    "errors": result.get("errors", []),
                    "resource_estimate": _json_safe(result.get("resource_estimate")),
                }},
            )
            return validate_candidate(record), result

        if status == "evaluation_error":
            evaluation = {
                "ideal": {
                    "evaluation_status": "evaluation_error",
                    "valid": None,
                    "functional": None,
                    "metrics": None,
                    "errors": list(result.get("errors") or []),
                },
                "robustness": {"status": "not_evaluated", "profiles": []},
            }
            record = self._base_record(
                task_id=normalized_task["task_id"], candidate_id=candidate_id,
                raw_text=raw_text, source=source_data, parsed_candidate=validated,
                processing_status="evaluation_error", parse_success=True,
                validation_success=True, evaluation=evaluation,
                metadata=base_metadata,
            )
            return validate_candidate(record), result

        if status != "completed":
            raise RuntimeError(f"Unerwarteter Evaluationstatus: {status!r}")

        details = result.get("details") or {}
        profile_results = details.get("_pipeline_robustness_profiles", [])
        robustness = (
            {"status": "completed", "profiles": profile_results}
            if any(item.get("status") == "completed" for item in profile_results)
            else ({"status": "error", "profiles": profile_results} if profile_results else {"status": "not_evaluated", "profiles": []})
        )
        ideal: dict[str, Any] = {
            "evaluation_status": "completed",
            "valid": bool(result.get("valid")),
            "functional": bool(result.get("functional")),
            "metrics": _json_safe(result.get("metrics") or {}),
            "errors": [str(item) for item in (result.get("errors") or [])],
        }
        if result.get("optimization") is not None:
            ideal["optimization"] = _json_safe(result["optimization"])
        evaluation = {"ideal": ideal, "robustness": _json_safe(robustness)}
        record = self._base_record(
            task_id=normalized_task["task_id"], candidate_id=candidate_id,
            raw_text=raw_text, source=source_data, parsed_candidate=validated,
            processing_status="evaluated", parse_success=True,
            validation_success=True, evaluation=evaluation, metadata=base_metadata,
        )
        return validate_candidate(record), result


__all__ = ["EvaluationPipeline"]
