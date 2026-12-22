"""Structurally diverse candidates for a verified reference circuit.

Positive candidates come from independent optimisation and resynthesis routes
and from alternative gate decompositions.  Negative candidates are realistic
mistakes.  The evaluator decides quality; a strict numerical check only removes
candidates the 0.999 threshold could misjudge.
"""
from __future__ import annotations

import json
import random
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping

from circuit_ops import (Gate, inverse_gates, isometry, same_up_to_phase, statevector,
                         to_candidate, to_gates)
from resynthesis import portfolio


@dataclass(frozen=True)
class CandidateProposal:
    """One raw candidate response plus provenance information."""

    raw_output: str
    source: dict[str, str]
    variant_name: str


class CandidateFactory:
    VERSION = "2.0.0"

    def __init__(self, *, max_candidates: int | None = None, include_invalid: bool = False,
                 negatives: int = 3) -> None:
        if max_candidates is not None and max_candidates < 1:
            raise ValueError("max_candidates muss mindestens 1 sein oder None.")
        if negatives < 0:
            raise ValueError("negatives darf nicht negativ sein.")
        self.max_candidates = max_candidates
        self.include_invalid = bool(include_invalid)
        self.negatives = negatives

    @staticmethod
    def _encode(candidate: Mapping[str, Any]) -> str:
        return json.dumps(candidate, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _decompose(gates: list[Gate], rng: random.Random) -> list[Gate]:
        """Rewrite some gates into equivalent but structurally different sequences."""
        out: list[Gate] = []
        for name, q in gates:
            choice = rng.random() < 0.5
            if choice and name == "cz":
                c, t = rng.sample(q, 2)
                out += [("h", (t,)), ("cx", (c, t)), ("h", (t,))]
            elif choice and name == "cx":
                c, t = q
                if rng.random() < 0.5:
                    out += [("h", (t,)), ("cz", q), ("h", (t,))]
                else:
                    out += [("h", (c,)), ("h", (t,)), ("cx", (t, c)), ("h", (c,)), ("h", (t,))]
            elif choice and name in ("z", "x"):
                out += [("s", q), ("s", q)] if name == "z" else [("h", q), ("z", q), ("h", q)]
            elif choice and name == "s":
                out += [("t", q), ("t", q)]
            else:
                out.append((name, q))
        return out

    @staticmethod
    def _mistakes(gates: list[Gate], rng: random.Random, ancillas: int) -> list[tuple[str, list[Gate]]]:
        """Plausible errors, each applied once at a random position."""
        results = []
        positions = list(range(len(gates)))
        rng.shuffle(positions)

        def first(predicate):
            return next((i for i in positions if predicate(gates[i])), None)

        i = first(lambda g: g[0] in ("t", "tdg", "s"))
        if i is not None:
            name, q = gates[i]
            swapped = [("tdg" if name == "t" else "t", q)] if name != "s" else [("z", q), ("s", q)]
            results.append(("wrong_phase_sign", gates[:i] + swapped + gates[i + 1:]))
        i = first(lambda g: g[0] == "cx")
        if i is not None:
            results.append(("reversed_cnot", gates[:i] + [("cx", gates[i][1][::-1])] + gates[i + 1:]))
        i = first(lambda g: g[0] in ("cx", "cz"))
        if i is not None:
            results.append(("missing_entangler", gates[:i] + gates[i + 1:]))
        if gates:
            i = positions[0]
            results.append(("missing_gate", gates[:i] + gates[i + 1:]))
            results.append(("truncated_circuit", gates[: rng.randrange(len(gates))]))
        if ancillas and len(gates) > 3:
            results.append(("incomplete_uncompute", gates[: int(len(gates) * 0.8)]))
        rng.shuffle(results)
        return results

    def generate_candidates(
        self,
        task: Mapping[str, Any],
        reference_candidate: Mapping[str, Any],
        *,
        rng: random.Random | None = None,
    ) -> list[CandidateProposal]:
        rng = rng or random.Random()
        reference = deepcopy(dict(reference_candidate))
        total = reference["circuit_num_qubits"]
        logical = task["logical_num_qubits"]
        task_type = task["task_type"]
        gates = to_gates(reference)
        proposals: list[CandidateProposal] = []
        seen: set[str] = set()

        def add(candidate: Mapping[str, Any], kind: str, name: str, notes: str) -> bool:
            if self.max_candidates is not None and len(proposals) >= self.max_candidates:
                return False
            encoded = self._encode(candidate)
            if encoded in seen:
                return False
            seen.add(encoded)
            proposals.append(CandidateProposal(
                encoded, {"type": kind, "generator_version": self.VERSION, "notes": notes}, name))
            return True

        add(reference, "reference", "reference", "reference candidate; verified by the evaluator")

        # Without resources for a functional check only the reference and the
        # task's own input are offered; nothing unverifiable is labelled.
        try:
            if task_type == "state_preparation":
                def function(g):
                    return statevector(g, total)
            else:
                def function(g):
                    return isometry(g, total, logical)
            target = function(gates)
        except MemoryError:
            return proposals

        def equivalent(g: list[Gate]) -> bool:
            return same_up_to_phase(function(g), target)

        sources = [("reference", gates)]
        if task_type == "circuit_optimization":
            original = task["input"]["data"]["original_circuit"]
            add(original, "transformation", "unoptimized_original", "unchanged task input")
            if original["circuit_num_qubits"] == total:
                sources.append(("original", to_gates(original)))

        for origin, source in sources:
            for route, result in portfolio(source, total):
                if equivalent(result):
                    add(to_candidate(result, total), "algorithmic_generator", f"{origin}:{route}",
                        f"{route} applied to {origin}")
        for attempt in range(2):
            variant = self._decompose(gates, rng)
            if equivalent(variant):
                add(to_candidate(variant, total), "transformation", f"alternative_decomposition_{attempt}",
                    "equivalent gate decompositions")
        if task_type == "state_preparation" and gates:
            # Equivalent on |0> only: a diagonal gate in front changes nothing.
            variant = [(rng.choice(("z", "s", "t")), (rng.randrange(total),))] + gates
            if equivalent(variant):
                add(to_candidate(variant, total), "transformation", "initial_state_phase", "phase on |0>")

        if "h" in task["constraints"]["allowed_gates"]:
            block = [("h", (rng.randrange(total),))]
            at = rng.randrange(len(gates) + 1)
            add(to_candidate(gates[:at] + block + inverse_gates(block) + gates[at:], total),
                "transformation", "identity padding (H^2)", f"identity padding at index {at}")

        found = 0
        for name, variant in self._mistakes(gates, rng, total - logical):
            if found >= self.negatives:
                break
            values = function(variant)
            # Keep only clearly wrong circuits (never near-threshold ones).
            if values.shape == target.shape:
                import numpy as np
                overlap = abs(np.vdot(target[:, ...], values)) / (1 if target.ndim == 1 else target.shape[1])
                if overlap ** 2 >= 0.998:
                    continue
            found += add(to_candidate(variant, total), "transformation", f"negative:{name}",
                         f"intentional mistake: {name}")

        if self.include_invalid:
            add({"circuit_num_qubits": 1, "gates": [{"gate": "not_a_gate", "qubits": [0]}]},
                "transformation", "invalid_gate_negative", "controlled invalid-gate negative example")
        return proposals


__all__ = ["CandidateProposal", "CandidateFactory"]
