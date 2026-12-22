"""Independent, exact rewrite and resynthesis passes over gate lists.

Every pass preserves the unitary up to global phase.  Callers still verify the
result numerically; nothing here is trusted as proof.
"""
from __future__ import annotations

import heapq
from functools import lru_cache
from typing import Callable, Sequence

import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Clifford

from circuit_ops import PHASE_EIGHTHS, Gate, apply_gates, array_key, depth, from_qiskit, to_qiskit

BASIS = ["h", "x", "y", "z", "s", "t", "tdg", "cx", "cz"]
_WORDS = {0: (), 1: ("t",), 2: ("s",), 3: ("s", "t"), 4: ("z",), 5: ("z", "t"), 6: ("z", "s"), 7: ("tdg",)}
_SELF_INVERSE = {"h", "x", "y", "cx", "cz"}


def wire_type(gate: Gate, qubit: int) -> str | None:
    name, qubits = gate
    if name in PHASE_EIGHTHS or name == "cz" or (name == "cx" and qubit == qubits[0]):
        return "Z"
    if name == "x" or (name == "cx" and qubit == qubits[1]):
        return "X"
    return None


def commute(a: Gate, b: Gate) -> bool:
    """Sufficient (not necessary) commutation test."""
    return all(wire_type(a, q) is not None and wire_type(a, q) == wire_type(b, q)
               for q in set(a[1]) & set(b[1]))


def cancel_and_merge(gates: Sequence[Gate]) -> list[Gate]:
    """Cancel inverse pairs and merge phases across commuting gates."""
    current = list(gates)
    while True:
        out: list[Gate | None] = []
        history: dict[int, list[int]] = {}
        changed = False

        def push(gate: Gate) -> None:
            for q in gate[1]:
                history.setdefault(q, []).append(len(out))
            out.append(gate)

        for gate in current:
            name, qubits = gate
            # Walk backwards lazily: stop at the first partner or blocking gate.
            previous = -1
            for i in heapq.merge(*(reversed(history.get(q, ())) for q in qubits), reverse=True):
                if i == previous:
                    continue
                previous = i
                other = out[i]
                if other is None:
                    continue
                same = other[1] == qubits or (name == "cz" and other[0] == "cz" and set(other[1]) == set(qubits))
                if same and name in _SELF_INVERSE and other[0] == name:
                    out[i] = None
                    changed = True
                    break
                if same and name in PHASE_EIGHTHS and other[0] in PHASE_EIGHTHS:
                    word = _WORDS[(PHASE_EIGHTHS[name] + PHASE_EIGHTHS[other[0]]) % 8]
                    if len(word) < 2:
                        out[i] = (word[0], qubits) if word else None
                        changed = True
                        break
                if not commute(gate, other):
                    push(gate)
                    break
            else:
                push(gate)
        current = [g for g in out if g is not None]
        if not changed:
            return current


def phase_fold(gates: Sequence[Gate]) -> list[Gate]:
    """Merge phase rotations acting on the same affine parity (phase-polynomial folding)."""
    fresh = 0
    wire: dict[int, tuple[frozenset[int], int]] = {}

    def parity(q: int) -> tuple[frozenset[int], int]:
        nonlocal fresh
        if q not in wire:
            wire[q] = (frozenset([fresh]), 0)
            fresh += 1
        return wire[q]

    items: list[tuple] = []  # ("g", gate) or ("p", key, qubit, flipped)
    total: dict[frozenset[int], int] = {}

    def add_phase(q: int, eighths: int) -> None:
        key, flipped = parity(q)
        if key not in total:
            total[key] = 0
            items.append(("p", key, q, flipped))
        total[key] += -eighths if flipped else eighths

    for name, qubits in gates:
        if name in PHASE_EIGHTHS:
            add_phase(qubits[0], PHASE_EIGHTHS[name])
            continue
        if name == "y":  # Y = X·Z up to global phase
            add_phase(qubits[0], 4)
            name = "x"
        items.append(("g", (name, qubits)))
        if name == "x":
            key, flipped = parity(qubits[0])
            wire[qubits[0]] = (key, flipped ^ 1)
        elif name == "cx":
            (a, fa), (b, fb) = parity(qubits[0]), parity(qubits[1])
            wire[qubits[1]] = (a ^ b, fa ^ fb)
        elif name == "h":
            wire[qubits[0]] = (frozenset([fresh]), 0)
            fresh += 1
    out: list[Gate] = []
    for item in items:
        if item[0] == "g":
            out.append(item[1])
        else:
            _, key, q, flipped = item
            if key:
                eighths = (-total[key] if flipped else total[key]) % 8
                out.extend((name, (q,)) for name in _WORDS[eighths])
    return out


def hadamard_rules(gates: Sequence[Gate]) -> list[Gate]:
    """H X H -> Z, H Z H -> X, and HH·CX·HH -> reversed CX."""
    out: list[Gate | None] = list(gates)

    def neighbour(index: int, q: int, step: int) -> int | None:
        i = index + step
        while 0 <= i < len(out):
            if out[i] is not None and q in out[i][1]:
                return i
            i += step
        return None

    for i in range(len(out)):
        if out[i] is None or out[i][0] not in ("x", "z", "cx"):
            continue
        name, qubits = out[i]
        around = [(neighbour(i, q, -1), neighbour(i, q, 1)) for q in qubits]
        if all(a is not None and b is not None and out[a][0] == "h" and out[b][0] == "h" for a, b in around):
            for pair in around:
                for j in pair:
                    out[j] = None
            out[i] = ("cx", qubits[::-1]) if name == "cx" else ({"x": "z", "z": "x"}[name], qubits)
    return [g for g in out if g is not None]


def schedule_depth(gates: Sequence[Gate]) -> list[Gate]:
    """Commutation-aware ASAP list scheduling (linear in the number of gates)."""
    latest: dict[int, dict[str | None, int]] = {}
    busy: dict[int, set[int]] = {}
    layered: list[tuple[int, int, Gate]] = []
    for order, gate in enumerate(gates):
        types = {q: wire_type(gate, q) for q in gate[1]}
        earliest = 0
        for q, kind in types.items():
            for other, layer in latest.get(q, {}).items():
                if kind is None or other != kind:
                    earliest = max(earliest, layer + 1)
        while any(earliest in busy.get(q, ()) for q in gate[1]):
            earliest += 1
        for q, kind in types.items():
            seen = latest.setdefault(q, {})
            seen[kind] = max(seen.get(kind, 0), earliest)
            busy.setdefault(q, set()).add(earliest)
        layered.append((earliest, order, gate))
    return [gate for _, _, gate in sorted(layered, key=lambda row: row[:2])]


def gaussian_cnot(matrix: np.ndarray) -> list[Gate]:
    current = matrix.copy()
    operations: list[Gate] = []

    def add(control: int, target: int) -> None:
        current[target] ^= current[control]
        operations.append(("cx", (control, target)))

    for column in range(len(current)):
        if not current[column, column]:
            add(next(r for r in range(column + 1, len(current)) if current[r, column]), column)
        for row in range(len(current)):
            if row != column and current[row, column]:
                add(column, row)
    return operations[::-1]


def cnot_blocks(gates: Sequence[Gate]) -> list[Gate]:
    """Resynthesise maximal contiguous CNOT runs from their GF(2) matrix."""
    out: list[Gate] = []
    block: list[Gate] = []

    def flush() -> None:
        if len(block) > 2:
            wires = sorted({q for _, qs in block for q in qs})
            local = {q: i for i, q in enumerate(wires)}
            matrix = np.eye(len(wires), dtype=np.uint8)
            for _, (c, t) in block:
                matrix[local[t]] ^= matrix[local[c]]
            new = [("cx", (wires[c], wires[t])) for _, (c, t) in gaussian_cnot(matrix)]
            out.extend(new if len(new) < len(block) else block)
        else:
            out.extend(block)
        block.clear()

    for gate in gates:
        if gate[0] == "cx":
            block.append(gate)
        else:
            flush()
            out.append(gate)
    flush()
    return out


@lru_cache(maxsize=1)
def _word_table() -> dict[str, tuple[str, ...]]:
    """Shortest single-qubit words (BFS up to length 5), global-phase invariant."""
    table: dict[str, tuple[str, ...]] = {array_key(np.eye(2)): ()}
    frontier: list[tuple[tuple[str, ...], np.ndarray]] = [((), np.eye(2, dtype=complex))]
    for _ in range(5):
        following = []
        for word, matrix in frontier:
            for name in ("h", "x", "y", "z", "s", "t", "tdg"):
                new = apply_gates(matrix.copy(), [(name, (0,))], 1)
                key = array_key(new)
                if key not in table:
                    table[key] = word + (name,)
                    following.append((word + (name,), new))
        frontier = following
    return table


def single_qubit_resynthesis(gates: Sequence[Gate]) -> list[Gate]:
    """Replace each uninterrupted one-qubit run with the shortest known word."""
    pending: dict[int, list[str]] = {}
    out: list[Gate] = []

    def flush(q: int) -> None:
        word = pending.pop(q, [])
        if len(word) > 1:
            matrix = np.eye(2, dtype=complex)
            apply_gates(matrix, [(n, (0,)) for n in word], 1)
            best = _word_table().get(array_key(matrix))
            if best is not None and len(best) < len(word):
                word = list(best)
        out.extend((n, (q,)) for n in word)

    for name, qubits in gates:
        if len(qubits) == 1:
            pending.setdefault(qubits[0], []).append(name)
        else:
            for q in qubits:
                flush(q)
            out.append((name, qubits))
    for q in list(pending):
        flush(q)
    return out


def qiskit_level(gates: Sequence[Gate], num_qubits: int, level: int) -> list[Gate] | None:
    compiled = transpile(to_qiskit(gates, num_qubits), basis_gates=BASIS,
                         optimization_level=level, seed_transpiler=7)
    result = from_qiskit(compiled)
    return result if all(name in BASIS for name, _ in result) else None


def clifford_synthesis(gates: Sequence[Gate], num_qubits: int, method: str) -> list[Gate] | None:
    """Rebuild a Clifford circuit from its tableau only (independent of the source)."""
    if any(name in ("t", "tdg") for name, _ in gates):
        return None
    from qiskit.synthesis import synth_clifford_full, synth_clifford_greedy
    synth = {"full": synth_clifford_full, "greedy": synth_clifford_greedy}[method]
    compiled = transpile(synth(Clifford(to_qiskit(gates, num_qubits))), basis_gates=BASIS,
                         optimization_level=1, seed_transpiler=7)
    result = from_qiskit(compiled)
    return result if all(name in BASIS for name, _ in result) else None


def full_pipeline(gates: Sequence[Gate]) -> list[Gate]:
    best = list(gates)
    while True:
        new = best
        for step in (cancel_and_merge, phase_fold, cancel_and_merge, hadamard_rules,
                     single_qubit_resynthesis, cnot_blocks, cancel_and_merge):
            new = step(new)
        if (len(new), depth(new)) >= (len(best), depth(best)):
            return best
        best = new


def portfolio(gates: Sequence[Gate], num_qubits: int) -> list[tuple[str, list[Gate]]]:
    """All optimisation routes with their provenance names."""
    routes: list[tuple[str, Callable[[], list[Gate] | None]]] = [
        ("commutation_cancel_merge", lambda: cancel_and_merge(gates)),
        ("phase_polynomial_folding", lambda: cancel_and_merge(phase_fold(gates))),
        ("hadamard_templates", lambda: cancel_and_merge(hadamard_rules(gates))),
        ("single_qubit_resynthesis", lambda: single_qubit_resynthesis(cancel_and_merge(gates))),
        ("cnot_block_gf2", lambda: cancel_and_merge(cnot_blocks(gates))),
        ("depth_scheduling", lambda: schedule_depth(gates)),
        ("combined_fixed_point", lambda: schedule_depth(full_pipeline(gates))),
        ("qiskit_level1", lambda: qiskit_level(gates, num_qubits, 1)),
        ("qiskit_level3", lambda: qiskit_level(gates, num_qubits, 3)),
        ("clifford_tableau_full", lambda: clifford_synthesis(gates, num_qubits, "full")),
        ("clifford_tableau_greedy", lambda: clifford_synthesis(gates, num_qubits, "greedy")),
    ]
    results = []
    for name, route in routes:
        try:
            value = route()
        except MemoryError:
            raise
        except Exception:  # a single failing synthesis route must not lose the others
            continue
        if value is not None:
            results.append((name, value))
    return results
