"""Create controlled, semantics-preserving candidate variants.

This module does not construct scientific tasks.  It only transforms a task's
verified reference candidate into a small set of useful comparison candidates.
Algorithmic task generation remains in generation_core.py.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import random
from copy import deepcopy
from typing import Any, Mapping


@dataclass(frozen=True)
class CandidateProposal:
    """One raw candidate response plus provenance information."""

    raw_output: str
    source: dict[str, str]
    variant_name: str


class CandidateFactory:
    """Generate a reference candidate and a limited number of safe variants."""

    VERSION = "0.1.0"

    def __init__(self, *, max_candidates: int = 4, include_invalid: bool = False) -> None:
        if max_candidates < 1:
            raise ValueError("max_candidates muss mindestens 1 sein.")
        self.max_candidates = int(max_candidates)
        self.include_invalid = bool(include_invalid)

    @staticmethod
    def _encode(candidate: Mapping[str, Any]) -> str:
        return json.dumps(candidate, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _identity_blocks(allowed_gates: set[str], qubit_count: int) -> list[tuple[list[dict[str, Any]], str]]:
        blocks: list[tuple[list[dict[str, Any]], str]] = []
        # These are exact identities (up to global phase, which the project
        # evaluator explicitly treats as irrelevant).  T^4 is NOT identity;
        # therefore T and TDG use eight repetitions here.
        for gate in ("h", "x", "y", "z"):
            if gate in allowed_gates:
                blocks.append(([{"gate": gate, "qubits": [0]}, {"gate": gate, "qubits": [0]}], f"{gate.upper()}^2 identity"))
        if "s" in allowed_gates:
            blocks.append(([{"gate": "s", "qubits": [0]} for _ in range(4)], "S^4 identity"))
        if "t" in allowed_gates:
            blocks.append(([{"gate": "t", "qubits": [0]} for _ in range(8)], "T^8 identity"))
        if "tdg" in allowed_gates:
            blocks.append(([{"gate": "tdg", "qubits": [0]} for _ in range(8)], "TDG^8 identity"))
        if qubit_count >= 2:
            for gate in ("cx", "cz"):
                if gate in allowed_gates:
                    blocks.append(([{"gate": gate, "qubits": [0, 1]}, {"gate": gate, "qubits": [0, 1]}], f"{gate.upper()}^2 identity"))
        return blocks

    @staticmethod
    def _commuted_variant(candidate: Mapping[str, Any], rng: random.Random) -> tuple[dict[str, Any], str] | None:
        """Swap one adjacent pair on disjoint qubits; such gates commute."""
        gates = deepcopy(candidate["gates"])
        possible: list[int] = []
        for index in range(len(gates) - 1):
            left = set(gates[index]["qubits"])
            right = set(gates[index + 1]["qubits"])
            if left.isdisjoint(right):
                possible.append(index)
        if not possible:
            return None
        index = rng.choice(possible)
        gates[index], gates[index + 1] = gates[index + 1], gates[index]
        return ({"circuit_num_qubits": candidate["circuit_num_qubits"], "gates": gates}, f"disjoint-gate commutation at index {index}")

    @staticmethod
    def _padded_variant(
        candidate: Mapping[str, Any],
        allowed_gates: set[str],
        rng: random.Random,
    ) -> tuple[dict[str, Any], str] | None:
        qubit_count = candidate["circuit_num_qubits"]
        blocks = CandidateFactory._identity_blocks(allowed_gates, qubit_count)
        if not blocks:
            return None
        block, description = rng.choice(blocks)
        chosen_qubit = rng.randrange(qubit_count)
        if len(block[0]["qubits"]) == 1:
            for instruction in block:
                instruction["qubits"] = [chosen_qubit]
        else:
            if qubit_count < 2:
                return None
            control = rng.randrange(qubit_count)
            target = rng.randrange(qubit_count - 1)
            if target >= control:
                target += 1
            for instruction in block:
                instruction["qubits"] = [control, target]
        gates = deepcopy(candidate["gates"])
        insert_at = rng.randrange(len(gates) + 1)
        gates[insert_at:insert_at] = block
        return (
            {"circuit_num_qubits": qubit_count, "gates": gates},
            f"identity padding ({description}) at index {insert_at}",
        )

    def generate_candidates(
        self,
        task: Mapping[str, Any],
        reference_candidate: Mapping[str, Any],
        *,
        rng: random.Random | None = None,
    ) -> list[CandidateProposal]:
        """Return the reference first, followed by equivalent variants.

        Identity padding is intentionally only a small auxiliary candidate
        source.  It is not a task-generation strategy and must not dominate
        the optimisation dataset.
        """
        rng = rng or random.Random()
        candidate = deepcopy(dict(reference_candidate))
        allowed = set(task["constraints"]["allowed_gates"])
        proposals = [CandidateProposal(
            raw_output=self._encode(candidate),
            source={"type": "reference", "generator_version": self.VERSION, "notes": "reference candidate emitted by generation_core; pipeline verification pending"},
            variant_name="reference",
        )]
        seen = {self._encode(candidate)}

        transformations = [
            lambda: self._commuted_variant(candidate, rng),
            lambda: self._padded_variant(candidate, allowed, rng),
        ]
        rng.shuffle(transformations)
        for transform in transformations:
            if len(proposals) >= self.max_candidates:
                break
            result = transform()
            if result is None:
                continue
            variant, description = result
            encoded = self._encode(variant)
            if encoded in seen:
                continue
            seen.add(encoded)
            proposals.append(CandidateProposal(
                raw_output=encoded,
                source={"type": "transformation", "generator_version": self.VERSION, "notes": description},
                variant_name=description,
            ))

        if self.include_invalid and len(proposals) < self.max_candidates:
            proposals.append(CandidateProposal(
                raw_output='{"circuit_num_qubits": 1, "gates": [{"gate": "not_a_gate", "qubits": [0]}]}',
                source={"type": "transformation", "generator_version": self.VERSION, "notes": "controlled invalid-gate negative example"},
                variant_name="invalid_gate_negative",
            ))
        return proposals[: self.max_candidates]


__all__ = ["CandidateProposal", "CandidateFactory"]
