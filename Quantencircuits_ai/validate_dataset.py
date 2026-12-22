"""Unabhängige Zweitprüfung eines Datensatzes: nur Qiskit, kein Code aus dem Generator.

    python validate_dataset.py daten_v2
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

ATOL = 1e-8
GATES = {"h", "x", "y", "z", "s", "t", "tdg", "cx", "cz"}


def load(root, name, key):
    with open(root / name, encoding="utf-8") as file:
        return {r[key]: r for r in map(json.loads, file)}


def circuit(candidate):
    qc = QuantumCircuit(candidate["circuit_num_qubits"])
    for gate in candidate["gates"]:
        if gate["gate"] not in GATES:
            raise ValueError("verbotenes Gate")
        getattr(qc, gate["gate"])(*gate["qubits"])
    return qc


def complex_array(data):
    a = np.array(data, dtype=float)
    return a[..., 0] + 1j * a[..., 1]


def action(candidate, task):
    """Was die Schaltung tut: Zustand bzw. Spalten für alle Eingänge mit Ancillas in |0>."""
    qc = circuit(candidate)
    if task["task_type"] == "state_preparation":
        return Statevector(qc).data
    return Operator(qc).data[:, : 2 ** task["logical_num_qubits"]]


def target(task):
    data = task["input"]["data"]
    if task["task_type"] == "state_preparation":
        return complex_array(data["amplitudes"])
    if task["task_type"] == "gate_synthesis":
        return complex_array(data["matrix"])
    return action(data["original_circuit"], task)


def equal(result, wanted):
    """Gleich bis auf EINE globale Phase; Ancillas müssen wieder |0> sein."""
    padded = np.zeros_like(result)
    padded[: wanted.shape[0]] = wanted
    overlap = np.vdot(padded, result)
    if abs(overlap) < 1e-12:
        return False
    return bool(np.allclose(result, overlap / abs(overlap) * padded, atol=ATOL, rtol=0))


def size(candidate):
    return len(candidate["gates"]), circuit(candidate).depth()


def main(folder):
    root = Path(folder)
    tasks = load(root, "tasks.jsonl", "task_id")
    candidates = load(root, "candidates.jsonl", "candidate_id")
    solutions = load(root, "solutions.jsonl", "solution_id")
    pairs = load(root, "preferences.jsonl", "preference_pair_id")

    problems, truth, targets, counts = [], {}, {}, Counter()
    for cid, cand in candidates.items():
        task = tasks[cand["task_id"]]
        stored = ((cand.get("evaluation") or {}).get("ideal") or {}).get("functional")
        parsed = cand.get("parsed_candidate")
        if stored is None or parsed is None:
            counts["nicht bewertet"] += 1
            continue
        if task["task_id"] not in targets:
            targets[task["task_id"]] = target(task)
        truth[cid] = equal(action(parsed, task), targets[task["task_id"]])
        counts["geprüft"] += 1
        if truth[cid] != stored:
            variant = cand.get("metadata", {}).get("variant_name")
            problems.append(f"Label falsch: {cid} ({variant}): gespeichert={stored}, streng={truth[cid]}")

    for sol in solutions.values():
        cid = sol["candidate_id"]
        task = tasks[sol["task_id"]]
        if not truth.get(cid):
            problems.append(f"Lösung nicht korrekt: {cid}")
            continue
        if task["task_type"] == "circuit_optimization":
            goal = task["input"]["data"]["optimization_target"]
            index = 0 if goal["primary_metric"] == "gate_count" else 1
            old = size(task["input"]["data"]["original_circuit"])
            new = size(candidates[cid]["parsed_candidate"])
            if new[index] >= old[index]:
                problems.append(f"Keine echte Verbesserung: {cid} {old} -> {new}")

    for pid, pair in pairs.items():
        good, bad = pair["chosen_candidate_id"], pair["rejected_candidate_id"]
        kind = pair["preference_type"]
        counts[f"Paare {kind}"] += 1
        if candidates[bad].get("metadata", {}).get("variant_name", "").startswith("identity padding"):
            counts["Paare gegen H-H-Padding"] += 1
        if not truth.get(good):
            problems.append(f"Paar {pid}: 'chosen' ist nicht korrekt")
        elif kind == "correctness" and truth.get(bad):
            problems.append(f"Paar {pid}: 'rejected' ist in Wahrheit korrekt")

    without = set(tasks) - {s["task_id"] for s in solutions.values()}
    print(f"Aufgaben {len(tasks)}, ohne Lösung {len(without)}")
    for name, value in sorted(counts.items()):
        print(f"{name}: {value}")
    print(f"Probleme: {len(problems)}")
    for line in problems[:20]:
        print("  ", line)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))