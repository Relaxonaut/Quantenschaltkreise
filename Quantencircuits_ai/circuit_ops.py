"""Gate-list primitives: exact simulation, strict equivalence, features, fingerprints.

A circuit is a list of ``(name, qubits)`` tuples.  Evaluation of record stays
with ``evaluator.py``; the simulation here is used for generator-side checks
that must be stricter than the evaluator's 0.999 fidelity threshold.  The array
code only uses slicing, so it runs on NumPy arrays and torch tensors alike.
"""
from __future__ import annotations

import cmath
import hashlib
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from qiskit import QuantumCircuit

from simulation_resources import check_simulation_resources

Gate = tuple[str, tuple[int, ...]]
PHASE_EIGHTHS = {"t": 1, "s": 2, "z": 4, "tdg": 7}
INVERSE = {"t": "tdg", "tdg": "t"}
STRICT_ATOL = 1e-8


def to_gates(candidate: Mapping[str, Any]) -> list[Gate]:
    return [(g["gate"], tuple(g["qubits"])) for g in candidate["gates"]]


def to_candidate(gates: Sequence[Gate], num_qubits: int) -> dict[str, Any]:
    return {"circuit_num_qubits": num_qubits,
            "gates": [{"gate": name, "qubits": list(qubits)} for name, qubits in gates]}


def to_qiskit(gates: Sequence[Gate], num_qubits: int) -> QuantumCircuit:
    circuit = QuantumCircuit(num_qubits)
    for name, qubits in gates:
        getattr(circuit, name)(*qubits)
    return circuit


def from_qiskit(circuit: QuantumCircuit) -> list[Gate]:
    return [(item.operation.name, tuple(circuit.find_bit(q).index for q in item.qubits))
            for item in circuit.data]


def inverse_gates(gates: Sequence[Gate]) -> list[Gate]:
    """Adjoint using only permitted gates (S-dagger = Z then S)."""
    result: list[Gate] = []
    for name, qubits in reversed(gates):
        if name == "s":
            result += [("z", qubits), ("s", qubits)]
        else:
            result.append((INVERSE.get(name, name), qubits))
    return result


def depth(gates: Sequence[Gate]) -> int:
    level: dict[int, int] = {}
    for _, qubits in gates:
        value = 1 + max(level.get(q, 0) for q in qubits)
        for q in qubits:
            level[q] = value
    return max(level.values(), default=0)


def _index(ndim: int, assignments: Mapping[int, int]) -> tuple:
    index: list[Any] = [slice(None)] * ndim
    for axis, value in assignments.items():
        index[axis] = value
    return tuple(index)


def apply_gates(tensor: Any, gates: Iterable[Gate], num_qubits: int) -> Any:
    """Apply gates in place to a tensor of shape (2,)*num_qubits + (columns,)."""
    ndim = num_qubits + 1
    root_half = math.sqrt(0.5)

    def copy(view: Any) -> Any:
        return view.clone() if hasattr(view, "clone") else view.copy()

    for name, qubits in gates:
        axes = [num_qubits - 1 - q for q in qubits]  # Qiskit little-endian
        if name in ("cx", "cz"):
            control, target = axes
            if name == "cz":
                tensor[_index(ndim, {control: 1, target: 1})] *= -1
                continue
            low, high = _index(ndim, {control: 1, target: 0}), _index(ndim, {control: 1, target: 1})
        else:
            low, high = _index(ndim, {axes[0]: 0}), _index(ndim, {axes[0]: 1})
        if name in PHASE_EIGHTHS:
            tensor[high] *= cmath.exp(1j * math.pi / 4 * PHASE_EIGHTHS[name])
            continue
        a, b = copy(tensor[low]), copy(tensor[high])
        if name in ("x", "cx"):
            tensor[low], tensor[high] = b, a
        elif name == "y":
            tensor[low], tensor[high] = -1j * b, 1j * a
        elif name == "h":
            tensor[low], tensor[high] = (a + b) * root_half, (a - b) * root_half
        else:
            raise ValueError(f"Nicht unterstütztes Gate: {name!r}")
    return tensor


def isometry(gates: Sequence[Gate], num_qubits: int, logical: int) -> np.ndarray:
    """Columns U|k,0_anc> for all logical basis states k, shape (2**N, 2**L)."""
    check_simulation_resources(num_qubits, "operator" if logical > 0 else "statevector")
    columns = 1 << logical
    array = np.zeros((1 << num_qubits, columns), dtype=np.complex128)
    array[np.arange(columns), np.arange(columns)] = 1
    tensor = array.reshape((2,) * num_qubits + (columns,))
    apply_gates(tensor, gates, num_qubits)
    return tensor.reshape(1 << num_qubits, columns)


def statevector(gates: Sequence[Gate], num_qubits: int) -> np.ndarray:
    check_simulation_resources(num_qubits, "statevector")
    array = np.zeros((1 << num_qubits, 1), dtype=np.complex128)
    array[0, 0] = 1
    apply_gates(array.reshape((2,) * num_qubits + (1,)), gates, num_qubits)
    return array[:, 0]


def same_up_to_phase(left: np.ndarray, right: np.ndarray, atol: float = STRICT_ATOL) -> bool:
    if left.shape != right.shape:
        size = max(left.shape[0], right.shape[0])
        left, right = (np.pad(a, [(0, size - a.shape[0])] + [(0, 0)] * (a.ndim - 1)) for a in (left, right))
    pivot = np.unravel_index(np.argmax(np.abs(left)), left.shape)
    if abs(right[pivot]) < 1e-12:
        return False
    phase = left[pivot] / right[pivot]
    return abs(abs(phase) - 1) < atol and bool(np.allclose(left, phase * right, atol=atol, rtol=0))


def array_key(array: np.ndarray) -> str:
    """Global-phase invariant hash of a state or isometry."""
    flat = np.asarray(array, dtype=np.complex128).ravel()
    magnitude = np.abs(flat)
    pivot = int(np.argmax(magnitude >= magnitude.max() - 1e-6))
    normalised = np.round(flat * (np.conj(flat[pivot]) / abs(flat[pivot])), 7) + (0.0 + 0.0j)
    shape = str(np.shape(array)).encode()
    return hashlib.sha256(shape + normalised.tobytes()).hexdigest()[:32]


def circuit_key(gates: Sequence[Gate]) -> str:
    """Hash of the circuit with wires relabelled by first use (wire-renaming invariant)."""
    order: dict[int, int] = {}
    parts = []
    for name, qubits in gates:
        parts.append(name + ",".join(str(order.setdefault(q, len(order))) for q in qubits))
    return hashlib.sha256(";".join(parts).encode()).hexdigest()[:32]


def entanglement(state: np.ndarray, num_qubits: int) -> float:
    """Mean single-qubit linear entropy (Meyer-Wallach Q), 0 = product state."""
    tensor = state.reshape((2,) * num_qubits)
    total = 0.0
    for axis in range(num_qubits):
        matrix = np.moveaxis(tensor, axis, 0).reshape(2, -1)
        rho = matrix @ matrix.conj().T
        total += 1.0 - float(np.real(np.trace(rho @ rho)))
    return max(0.0, 2.0 * total / num_qubits)


def features(gates: Sequence[Gate], num_qubits: int) -> dict[str, Any]:
    edges = {tuple(sorted(q)) for _, q in gates if len(q) == 2}
    parent = list(range(num_qubits))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    degree = [0] * num_qubits
    for a, b in edges:
        degree[a] += 1
        degree[b] += 1
        parent[find(a)] = find(b)
    two = sum(len(q) == 2 for _, q in gates)
    pairs = num_qubits * (num_qubits - 1) / 2
    return {
        "qubits": num_qubits,
        "gates": len(gates),
        "depth": depth(gates),
        "two_qubit_ratio": round(two / len(gates), 3) if gates else 0.0,
        "t_count": sum(name in ("t", "tdg") for name, _ in gates),
        "graph_density": round(len(edges) / pairs, 3) if pairs else 0.0,
        "max_degree": max(degree, default=0),
        "components": len({find(i) for i in range(num_qubits)}),
    }
