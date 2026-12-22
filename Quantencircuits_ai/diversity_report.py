"""Diversity and method-performance report for a generated dataset directory."""
from __future__ import annotations

import argparse
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from circuit_ops import circuit_key, features, to_gates
from dataset_store import DatasetStore


def build(root: str) -> str:
    store = DatasetStore(root)
    solutions = {s["task_id"]: store.candidates[s["candidate_id"]] for s in store.solutions.values()}
    groups: dict[str, list] = defaultdict(list)
    for task in store.tasks.values():
        meta = task["metadata"]
        method = meta.get("generation_method", "unbekannt")
        if method == "algorithmic":
            method = "algorithmic:" + task["task_type"]
        circuit = (task["input"]["data"]["original_circuit"] if task["task_type"] == "circuit_optimization"
                   else solutions.get(task["task_id"], {}).get("parsed_candidate"))
        if circuit:
            gates = to_gates(circuit)
            groups[method].append((task, circuit_key(gates), features(gates, circuit["circuit_num_qubits"])))

    lines = ["# Diversitätsbericht", "",
             "Merkmale: Originalschaltung (Optimierung) bzw. gewählte Lösung (sonst).", "",
             "| Verfahren | Aufgaben | versch. Strukturen | Qubits min–max | Gates Median / max | Tiefe Median / max | 2Q-Anteil | Graphdichte |",
             "|---|---|---|---|---|---|---|---|"]
    for method, rows in sorted(groups.items()):
        f = [r[2] for r in rows]
        lines.append("| {} | {} | {} | {}–{} | {:g} / {} | {:g} / {} | {:.2f} | {:.2f} |".format(
            method, len(rows), len({r[1] for r in rows}),
            min(x["qubits"] for x in f), max(x["qubits"] for x in f),
            statistics.median(x["gates"] for x in f), max(x["gates"] for x in f),
            statistics.median(x["depth"] for x in f), max(x["depth"] for x in f),
            statistics.mean(x["two_qubit_ratio"] for x in f), statistics.mean(x["graph_density"] for x in f)))

    routes: dict[str, Counter] = defaultdict(Counter)
    for candidate in store.candidates.values():
        name = candidate.get("metadata", {}).get("variant_name", "?")
        name = name.split(":", 1)[1] if ":" in name and not name.startswith("negative") else name
        ideal = (candidate.get("evaluation") or {}).get("ideal") or {}
        routes[name]["total"] += 1
        routes[name]["functional"] += ideal.get("functional") is True
        routes[name]["improved"] += (ideal.get("optimization") or {}).get("objective_satisfied") is True
    for solution in solutions.values():
        name = solution.get("metadata", {}).get("variant_name", "?")
        routes[name.split(":", 1)[1] if ":" in name else name]["solution"] += 1
    lines += ["", "## Kandidatenverfahren", "",
              "| Verfahren | Kandidaten | funktional | Optimierungsziel erfüllt | als Lösung gewählt |", "|---|---|---|---|---|"]
    for name, c in sorted(routes.items(), key=lambda item: -item[1]["total"]):
        lines.append(f"| {name} | {c['total']} | {c['functional']} | {c['improved']} | {c['solution']} |")

    opt = [t["metadata"] for t in store.tasks.values() if t["task_type"] == "circuit_optimization"]
    if opt:
        gates = [1 - m["reference_gate_count"] / m["original_gate_count"] for m in opt]
        depths = [1 - m["reference_depth"] / m["original_depth"] for m in opt]
        lines += ["", "## Optimierung (Generator-Referenz gegen Original)", "",
                  f"- Aufgaben: {len(opt)}",
                  f"- Mittlere Gate-Reduktion: {statistics.mean(gates):.1%}",
                  f"- Mittlere Tiefen-Reduktion: {statistics.mean(depths):.1%}"]
    splits = Counter(store.split_for_task(t) for t in store.tasks.values())
    spread: dict[str, set] = defaultdict(set)
    for task in store.tasks.values():
        for key in task["metadata"].get("lineage_keys", []):
            spread[key].add(store.split_for_task(task))
    lines += ["", "## Splits", "", f"- Aufgaben je Split: {dict(splits)}",
              f"- Abstammungsschlüssel in mehr als einem Split: {sum(len(v) > 1 for v in spread.values())}", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    text = build(args.dataset)
    Path(args.out or Path(args.dataset) / "diversity.md").write_text(text, encoding="utf-8")
    print(text)
