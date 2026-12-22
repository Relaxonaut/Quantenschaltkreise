"""Open-ended circuit generation: structures are composed, not picked from templates.

Five independent methods (graph-driven random circuits, a recursive block
grammar, Pauli-gadget products, phase/reversible networks, compute-use-uncompute
oracles with clean ancillas) feed all three task types.  A quality-diversity
archive steers sampling towards rarely visited structural cells.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any, Callable, Mapping, Sequence

import numpy as np

import generation_core as core
from circuit_ops import (Gate, entanglement, features, inverse_gates, isometry, same_up_to_phase,
                         statevector, to_candidate, to_gates, to_qiskit)
from resynthesis import cancel_and_merge, depth, phase_fold, portfolio
from simulation_resources import check_simulation_resources

OPEN_GENERATOR_VERSION = "2.0.0"
SINGLE = ("h", "x", "y", "z", "s", "t", "tdg")
ALPHABETS = {
    "full": SINGLE,
    "clifford": ("h", "x", "y", "z", "s"),
    "t_rich": ("h", "t", "tdg", "t", "tdg", "s"),
    "diagonal_rich": ("h", "z", "s", "t", "tdg"),
}
DEPTH_SCALE = {"easy": 2, "medium": 5, "hard": 12}


class NoImprovement(core.GenerationError):
    """No verified strictly better circuit was found; never fake an optimisation."""


def geometric(rng: random.Random, mean: float) -> int:
    """1, 2, ... with the given mean and an unbounded tail."""
    if mean <= 1:
        return 1
    return 1 + int(math.log(max(rng.random(), 1e-300)) / math.log(1 - 1 / mean))


def make_edges(rng: random.Random, wires: Sequence[int]) -> tuple[str, list[tuple[int, int]]]:
    w = list(wires)
    rng.shuffle(w)
    n = len(w)
    if n < 2:
        return "single", []
    kind = rng.choice(("path", "ring", "star", "tree", "complete", "grid", "modular", "erdos", "small_world"))
    path = [(w[i], w[i + 1]) for i in range(n - 1)]
    if kind == "path":
        edges = path
    elif kind == "ring":
        edges = path + ([(w[-1], w[0])] if n > 2 else [])
    elif kind == "star":
        edges = [(w[0], q) for q in w[1:]]
    elif kind == "tree":
        edges = [(w[rng.randrange(i)], w[i]) for i in range(1, n)]
    elif kind == "complete":
        edges = [(a, b) for i, a in enumerate(w) for b in w[i + 1:]]
    elif kind == "grid":
        width = max(2, int(math.sqrt(n)))
        edges = [(w[i], w[i + 1]) for i in range(n - 1) if (i + 1) % width]
        edges += [(w[i], w[i + width]) for i in range(n - width)]
    elif kind == "modular":
        half = max(1, n // 2)
        edges = [p for p in path if p != (w[half - 1], w[half])]
        edges += [(w[0], w[-1]), (w[rng.randrange(half)], w[half + rng.randrange(n - half)])]
    elif kind == "erdos":
        p = rng.uniform(0.2, 0.8)
        edges = [(a, b) for i, a in enumerate(w) for b in w[i + 1:] if rng.random() < p] or path
    else:
        edges = path + [tuple(rng.sample(w, 2)) for _ in range(max(1, n // 3))]
    return kind, [e for e in edges if e[0] != e[1]]


def two_qubit(rng: random.Random, a: int, b: int) -> Gate:
    if rng.random() < 0.5:
        a, b = b, a
    return (rng.choice(("cx", "cx", "cz")), (a, b))


# -- method 1: connectivity graph driven random circuits ----------------------

def method_topology(rng: random.Random, n: int, difficulty: str) -> tuple[list[Gate], dict]:
    kind, edges = make_edges(rng, range(n))
    alphabet = rng.choice(list(ALPHABETS))
    ratio = rng.uniform(0.15, 0.75)
    length = geometric(rng, DEPTH_SCALE[difficulty] * n * 0.9) + n
    gates: list[Gate] = []
    for _ in range(length):
        if edges and rng.random() < ratio:
            gates.append(two_qubit(rng, *rng.choice(edges)))
        else:
            gates.append((rng.choice(ALPHABETS[alphabet]), (rng.randrange(n),)))
    return gates, {"topology": kind, "alphabet": alphabet}


# -- method 2: recursive block grammar ----------------------------------------

def _motif(rng: random.Random, wires: list[int], trace: Counter) -> list[Gate]:
    n = len(wires)
    w = rng.sample(wires, n)
    options = ["local"]
    if n >= 2:
        options += ["ghz_like", "graph", "fourier_like", "swap_chain", "ladder"]
    if n >= 3:
        options += ["toffoli", "fredkin"]
    kind = rng.choice(options)
    trace[kind] += 1
    circuit: list[Gate] = []
    if kind == "local":
        for q in w[:rng.randint(1, n)]:
            circuit += [(rng.choice(SINGLE), (q,)) for _ in range(rng.randint(1, 3))]
    elif kind == "ghz_like":
        circuit = [("h", (w[0],))] + [("cx", (w[rng.randrange(i)], w[i])) for i in range(1, n)]
    elif kind == "graph":
        circuit = [("h", (q,)) for q in w] + [("cz", e) for e in make_edges(rng, w)[1]]
    elif kind == "swap_chain":
        a, b = w[0], w[1]
        circuit = [("cx", (a, b)), ("cx", (b, a)), ("cx", (a, b))]
    elif kind == "ladder":
        circuit = [("cx", (w[i], w[i + 1])) for i in range(n - 1)]
        circuit.append((rng.choice(("t", "s", "z", "tdg")), (w[-1],)))
    else:
        temp = to_qiskit([], max(wires) + 1)
        if kind == "toffoli":
            core._append_toffoli(temp, w[0], w[1], w[2])
        elif kind == "fredkin":
            core._append_fredkin(temp, w[0], w[1], w[2])
        else:
            core._append_approx_qft(temp, w[:rng.randint(2, n)], inverse=rng.random() < 0.5)
        from circuit_ops import from_qiskit
        circuit = from_qiskit(temp)
    return circuit


def _expand(rng: random.Random, wires: list[int], budget: int, trace: Counter, level: int) -> list[Gate]:
    trace["max_nesting"] = max(trace["max_nesting"], level)
    if budget <= 1:
        return _motif(rng, wires, trace)
    rules = ["sequence", "sequence", "repeat", "conjugate", "permute", "mirror"]
    if len(wires) >= 2:
        rules += ["parallel"]
    rule = rng.choice(rules)
    trace[rule] += 1
    # Every recursive call receives a strictly smaller budget: recursion always terminates.
    first = rng.randint(1, budget - 1)

    def sub(b: int, w: list[int] = wires) -> list[Gate]:
        return _expand(rng, w, b, trace, level + 1)

    if rule == "sequence":
        return sub(first) + sub(budget - first)
    if rule == "parallel":
        shuffled = rng.sample(wires, len(wires))
        cut = rng.randint(1, len(wires) - 1)
        return sub(first, shuffled[:cut]) + sub(budget - first, shuffled[cut:])
    if rule == "repeat":
        return sub(budget // 2) * rng.randint(2, 3)
    if rule == "conjugate":
        outer = sub(first)
        return outer + sub(budget - first) + inverse_gates(outer)
    if rule == "mirror":
        block = sub(budget - 1)
        middle = [(rng.choice(("t", "s", "z", "x")), (rng.choice(wires),))]
        return block + middle + inverse_gates(block)
    block = sub(budget - 1)
    mapping = dict(zip(wires, rng.sample(wires, len(wires))))
    return block + [(name, tuple(mapping[q] for q in qubits)) for name, qubits in block]


def method_grammar(rng: random.Random, n: int, difficulty: str) -> tuple[list[Gate], dict]:
    trace: Counter = Counter()
    gates = _expand(rng, list(range(n)), geometric(rng, DEPTH_SCALE[difficulty]) + 1, trace, 0)
    return gates, {"grammar_rules": dict(trace)}


# -- method 3: Pauli gadgets exp(-i k·pi/8 P) ----------------------------------

def method_pauli_gadgets(rng: random.Random, n: int, difficulty: str) -> tuple[list[Gate], dict]:
    gates: list[Gate] = [("h", (q,)) for q in range(n) if rng.random() < 0.5]
    terms = []
    for _ in range(geometric(rng, DEPTH_SCALE[difficulty])):
        support = rng.sample(range(n), min(n, 1 + geometric(rng, 2)))
        paulis = [rng.choice("XYZ") for _ in support]
        eighths = rng.choice((1, 2, 3, 5, 6, 7))
        shape = rng.choice(("ladder", "star", "balanced"))
        terms.append({"paulis": "".join(paulis), "qubits": support, "eighths": eighths, "shape": shape})
        basis: list[Gate] = []
        for p, q in zip(paulis, support):
            if p == "X":
                basis.append(("h", (q,)))
            elif p == "Y":  # S-dagger then H maps Y to Z
                basis += [("z", (q,)), ("s", (q,)), ("h", (q,))]
        tree: list[Gate] = []
        if shape == "ladder":
            tree = [("cx", (support[i], support[i + 1])) for i in range(len(support) - 1)]
        elif shape == "star":
            tree = [("cx", (q, support[-1])) for q in support[:-1]]
        else:
            live = list(support)
            while len(live) > 1:
                tree += [("cx", (live[i], live[i + 1])) for i in range(0, len(live) - 1, 2)]
                live = live[1::2] + ([live[-1]] if len(live) % 2 else [])
        root = support[-1]
        phase = {1: ["t"], 2: ["s"], 3: ["s", "t"], 5: ["z", "t"], 6: ["z", "s"], 7: ["tdg"]}[eighths]
        gates += basis + tree + [(g, (root,)) for g in phase] + tree[::-1] + inverse_gates(basis)
    return gates, {"pauli_terms": terms}


# -- method 4: phase polynomials and reversible networks -----------------------

def method_phase_reversible(rng: random.Random, n: int, difficulty: str) -> tuple[list[Gate], dict]:
    gates: list[Gate] = []
    blocks = geometric(rng, 1 + DEPTH_SCALE[difficulty] / 4)
    kinds = []
    for _ in range(blocks):
        kind = rng.choice(("iqp", "cnot_phase", "toffoli_net"))
        if kind == "toffoli_net" and n < 3:
            kind = "cnot_phase"
        kinds.append(kind)
        layer = [("h", (q,)) for q in rng.sample(range(n), rng.randint(1, n))]
        gates += layer
        for _ in range(geometric(rng, n * 2)):
            if kind == "toffoli_net" and rng.random() < 0.4:
                temp = to_qiskit([], n)
                core._append_toffoli(temp, *rng.sample(range(n), 3))
                from circuit_ops import from_qiskit
                gates += from_qiskit(temp)
            elif n > 1 and rng.random() < 0.5:
                gates.append(("cz" if kind == "iqp" else "cx", tuple(rng.sample(range(n), 2))))
            else:
                gates.append((rng.choice(("t", "tdg", "s", "z", "x") if kind != "iqp" else ("t", "s", "tdg", "z")),
                              (rng.randrange(n),)))
        if kind == "iqp":
            gates += layer
    return gates, {"block_kinds": kinds}


# -- method 5: compute / use / uncompute with clean ancillas -------------------

def method_ancilla_oracle(rng: random.Random, n: int, difficulty: str) -> tuple[list[Gate], dict, int]:
    ancillas = list(range(n, n + rng.randint(1, max(1, n - 2))))
    total = n + len(ancillas)
    temp = to_qiskit([], total)
    available = list(range(n))
    for anc in ancillas:
        a, b = rng.sample(available, 2)
        core._append_toffoli(temp, a, b, anc)
        if rng.random() < 0.5:
            temp.cx(rng.choice([q for q in range(n)]), anc)
        available.append(anc)
    from circuit_ops import from_qiskit
    compute = from_qiskit(temp)
    use: list[Gate] = []
    for _ in range(geometric(rng, DEPTH_SCALE[difficulty])):
        flag = rng.choice(ancillas)
        target = rng.randrange(n)
        use.append(rng.choice((("z", (flag,)), ("s", (flag,)), ("t", (flag,)),
                               ("cx", (flag, target)), ("cz", (flag, target)))))
        if rng.random() < 0.3:
            use.append((rng.choice(("s", "t", "z")), (target,)))
    prefix = [("h", (q,)) for q in range(n) if rng.random() < 0.3]
    # "use" may change logical targets that compute reads, so uncompute must be
    # verified; instances that leave dirty ancillas are rejected by the caller.
    return prefix + compute + use + inverse_gates(compute), {"ancilla_count": len(ancillas)}, len(ancillas)


METHODS: dict[str, Callable] = {
    "topology_random": method_topology,
    "hierarchical_grammar": method_grammar,
    "pauli_gadgets": method_pauli_gadgets,
    "phase_reversible": method_phase_reversible,
    "ancilla_oracle": method_ancilla_oracle,
}
FAMILY = {name: f"open_{name}" for name in METHODS}


def descriptor_cell(method: str, info: Mapping[str, Any]) -> str:
    per_qubit = info["depth"] / info["qubits"]
    return "|".join(map(str, (
        method, info["qubits"], int(info["two_qubit_ratio"] * 4), int(math.log2(per_qubit + 1)),
        int(info["graph_density"] * 3), info.get("entanglement_bin", "-"),
    )))


class OpenTaskGenerator:
    """Callbacks with the ``(rng, difficulty)`` contract of ``ContinuousGenerator``."""

    def __init__(self, *, proposals: int = 4) -> None:
        if proposals < 1:
            raise ValueError("proposals muss mindestens 1 sein.")
        self.proposals = proposals
        self.archive: Counter = Counter()
        self.task_generators = {
            "state_preparation": self.state_preparation,
            "gate_synthesis": self.gate_synthesis,
            "circuit_optimization": self.circuit_optimization,
        }

    def observe(self, task: Mapping[str, Any]) -> None:
        """Rebuild the diversity archive from stored tasks (also used on resume)."""
        cell = task.get("metadata", {}).get("descriptor_cell")
        if cell:
            self.archive[cell] += 1

    def _sample(self, rng: random.Random, difficulty: str, task_type: str) -> dict[str, Any]:
        """Draw several proposals and keep the one in the least populated cell."""
        best = None
        attempts = 0
        rejected: Counter = Counter()
        while attempts < self.proposals or best is None:
            attempts += 1
            if best is None and attempts > 20 * self.proposals:
                raise core.GenerationError(f"Kein brauchbarer Vorschlag: {dict(rejected)}")
            method = rng.choice(list(METHODS))
            minimum = 3 if method == "ancilla_oracle" else 2
            n = core._sample_resource_feasible_size(
                rng, difficulty, minimum=minimum, simultaneous_objects=3,
                method="statevector" if task_type == "state_preparation" else "operator",
            )
            result = METHODS[method](rng, n, difficulty)
            gates, details = result[0], result[1]
            ancillas = result[2] if len(result) > 2 else 0
            total = n + ancillas
            if not gates:
                rejected["empty"] += 1
                continue
            if not core.circuit_within_budget(len(gates), total,
                                              unitary=task_type != "state_preparation"):
                rejected["length_budget"] += 1
                continue
            try:
                check_simulation_resources(total, "statevector" if task_type == "state_preparation"
                                           else "operator", simultaneous_objects=3)
            except MemoryError:
                rejected["resource"] += 1
                continue
            if task_type != "state_preparation" and not core.within_verify_budget(total):
                rejected["verify_budget"] += 1
                continue
            item = {"method": method, "n": n, "ancillas": ancillas, "gates": gates, "details": details}
            if task_type == "state_preparation":
                state = statevector(gates, total)
                if np.linalg.norm(state[1 << n:]) > 1e-9:
                    rejected["dirty_ancilla"] += 1
                    continue
                logical = state[: 1 << n]
                if np.max(np.abs(logical)) > 1 - 1e-9:  # computational basis state: trivial
                    rejected["trivial"] += 1
                    continue
                item["state"] = logical
                extra = {"entanglement_bin": int(min(entanglement(logical, n), 0.999) * 4)}
            else:
                matrix = isometry(gates, total, n)
                if np.linalg.norm(matrix[1 << n:]) > 1e-9:
                    rejected["dirty_ancilla"] += 1
                    continue
                if same_up_to_phase(matrix[: 1 << n], np.eye(1 << n, dtype=complex)):
                    rejected["identity"] += 1
                    continue
                item["matrix"] = matrix[: 1 << n]
                extra = {"entanglement_bin": int(min(entanglement(matrix[:, 0], total), 0.999) * 4)}
            item["info"] = {**features(gates, total), **extra}
            item["cell"] = descriptor_cell(method, item["info"])
            if best is None or self.archive[item["cell"]] < self.archive[best["cell"]]:
                best = item
        return best

    @staticmethod
    def _metadata(item: Mapping[str, Any]) -> dict[str, Any]:
        details = item["details"] if len(str(item["details"])) < 4000 else {"truncated": True}
        return {
            "generation_method": item["method"],
            "open_generator_version": OPEN_GENERATOR_VERSION,
            "descriptor_cell": item["cell"],
            "structure_features": item["info"],
            "generation_details": details,
        }

    def _task(self, rng, difficulty, item, task_type, description, input_type, data):
        return core._base_task(
            rng=rng, task_type=task_type, description=description, logical_num_qubits=item["n"],
            family_id=FAMILY[item["method"]], difficulty=difficulty, input_type=input_type,
            input_data=data, ancilla_count=item["ancillas"], metadata_extra=self._metadata(item),
        )

    def state_preparation(self, rng: random.Random, difficulty: str) -> dict[str, Any]:
        item = self._sample(rng, difficulty, "state_preparation")
        n, total = item["n"], item["n"] + item["ancillas"]
        reference = cancel_and_merge(phase_fold(item["gates"]))
        # Drop leading gates that act trivially on untouched |0> wires.
        touched: set[int] = set()
        pruned = []
        for name, qubits in reference:
            if (name in ("z", "s", "t", "tdg", "cz") and any(q not in touched for q in qubits)) or \
                    (name == "cx" and qubits[0] not in touched):
                continue
            touched.update(qubits)
            pruned.append((name, qubits))
        if not same_up_to_phase(statevector(pruned, total), statevector(item["gates"], total)):
            raise core.GenerationError("Referenzvereinfachung hat den Zustand verändert.")
        data = {
            "encoding": "complex_pairs", "qubit_order": "qiskit_little_endian",
            "global_phase_irrelevant": True,
            "amplitudes": [[float(v.real), float(v.imag)] for v in item["state"]],
        }
        task = self._task(rng, difficulty, item, "state_preparation",
                          "Präpariere den angegebenen Zielzustand aus |0...0>.", "target_state", data)
        return {"task": task, "reference_candidate": to_candidate(pruned, total)}

    def gate_synthesis(self, rng: random.Random, difficulty: str) -> dict[str, Any]:
        item = self._sample(rng, difficulty, "gate_synthesis")
        total = item["n"] + item["ancillas"]
        reference = cancel_and_merge(item["gates"])
        data = core._operator_input_from_matrix(item["matrix"], item["n"])
        task = self._task(
            rng, difficulty, item, "gate_synthesis",
            "Synthetisiere die vorgegebene unitäre Operation ausschließlich mit den erlaubten elementaren Gates.",
            "target_operator", data)
        return {"task": task, "reference_candidate": to_candidate(reference, total)}

    def circuit_optimization(self, rng: random.Random, difficulty: str) -> dict[str, Any]:
        item = self._sample(rng, difficulty, "circuit_optimization")
        total = item["n"] + item["ancillas"]
        original = item["gates"]
        target = isometry(original, total, item["n"])
        best = None
        for route, gates in portfolio(original, total):
            key = (len(gates), depth(gates))
            if (len(gates) < len(original) or depth(gates) < depth(original)) and \
                    (best is None or key < best[0]) and \
                    same_up_to_phase(isometry(gates, total, item["n"]), target):
                best = (key, route, gates)
        if best is None:
            raise NoImprovement("Keine verifizierte Verbesserung gefunden.")
        (gate_count, new_depth), route, gates = best
        primary, secondary = ("gate_count", "depth") if gate_count < len(original) else ("depth", "gate_count")
        data = {
            "original_circuit": to_candidate(original, total),
            "optimization_target": {"primary_metric": primary, "secondary_metric": secondary,
                                    "require_improvement": True},
        }
        task = self._task(
            rng, difficulty, item, "circuit_optimization",
            "Optimiere den Schaltkreis bei exakt erhaltener Funktion.", "original_circuit", data)
        task["metadata"].update({
            "optimization_route": route, "original_gate_count": len(original),
            "reference_gate_count": gate_count, "original_depth": depth(original),
            "reference_depth": new_depth,
        })
        return {"task": task, "reference_candidate": to_candidate(gates, total)}


class MixedTaskGenerator:
    """Blend the open generator with the existing algorithmic families."""

    def __init__(self, *, open_fraction: float = 0.7, open_generator: OpenTaskGenerator | None = None) -> None:
        if not 0 <= open_fraction <= 1:
            raise ValueError("open_fraction muss zwischen 0 und 1 liegen.")
        self.open_fraction = open_fraction
        self.open = open_generator or OpenTaskGenerator()
        self.task_generators = {name: self._bind(name) for name in core.TASK_GENERATORS}

    def observe(self, task: Mapping[str, Any]) -> None:
        self.open.observe(task)

    def _bind(self, task_type: str):
        def generate(rng: random.Random, difficulty: str):
            if rng.random() < self.open_fraction:
                return self.open.task_generators[task_type](rng, difficulty)
            case = core.TASK_GENERATORS[task_type](rng, difficulty)
            case["task"]["metadata"]["generation_method"] = "algorithmic"
            return case
        return generate


__all__ = ["OpenTaskGenerator", "MixedTaskGenerator", "METHODS", "NoImprovement"]
