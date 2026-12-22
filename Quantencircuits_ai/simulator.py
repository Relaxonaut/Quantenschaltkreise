"""Ideal and depolarizing-noise simulation for quantum circuits.

The ideal ``simulate`` function is intentionally kept unchanged in behavior.
The noisy functions use a Pauli depolarizing channel applied after every
one- or two-qubit unitary gate.
"""

from __future__ import annotations

from itertools import product
from math import isfinite, sqrt

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import (
    DensityMatrix,
    Kraus,
    Operator,
    Statevector,
    SuperOp,
)

from simulation_resources import check_simulation_resources


_PAULI_MATRICES = {
    "I": np.array([[1, 0], [0, 1]], dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def simulate(
    circuit: QuantumCircuit,
    *,
    max_memory_bytes: int | None = None,
) -> Statevector:
    """Simulate a circuit ideally from the all-zero initial state."""
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError("circuit must be a qiskit.QuantumCircuit.")
    check_simulation_resources(
        circuit.num_qubits,
        "statevector",
        memory_budget_bytes=max_memory_bytes,
    )
    state = Statevector.from_instruction(circuit)
    return state


def _validate_probability(value: float, name: str) -> float:
    """Validate a per-gate probability and return it as a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a real number between 0 and 1.")

    probability = float(value)
    if not isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1 (inclusive).")

    return probability


def _validate_noisy_circuit(circuit: QuantumCircuit) -> None:
    """Check that the circuit contains only supported 1q/2q unitary gates."""
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError("circuit must be a qiskit.QuantumCircuit.")

    if circuit.num_qubits < 1:
        raise ValueError("The circuit must contain at least one qubit.")

    if circuit.num_clbits != 0:
        raise ValueError("Noisy simulation does not support classical bits or measurements.")

    for circuit_instruction in circuit.data:
        operation = circuit_instruction.operation
        name = operation.name
        num_qubits = operation.num_qubits

        if circuit_instruction.clbits:
            raise ValueError(f"Instruction '{name}' uses classical bits, which are unsupported.")

        # Directives describe circuit structure rather than physical unitary
        # operations. In particular, a barrier may look like an identity to
        # Operator(), but it must not receive a simulated gate-noise channel.
        if name.lower() == "barrier" or getattr(operation, "directive", False):
            raise ValueError(
                f"Instruction '{name}' is a directive and is unsupported "
                "by noisy simulation."
            )

        if num_qubits not in (1, 2):
            raise ValueError(
                f"Instruction '{name}' acts on {num_qubits} qubits; only one- and two-qubit gates are supported."
            )

        try:
            operation_operator = Operator(operation)
        except Exception as exc:
            raise ValueError(
                f"Instruction '{name}' is not a supported unitary gate."
            ) from exc

        if not operation_operator.is_unitary():
            raise ValueError(f"Instruction '{name}' is not unitary.")


def _make_depolarizing_channel(num_qubits: int, probability: float) -> Kraus:
    """Create a k-qubit Pauli depolarizing channel in Kraus form.

    ``probability`` is the total probability of applying a non-identity
    Pauli string. Conditional on an error, all non-identity Pauli strings
    are equally likely.

    E(rho) = (1-p) rho + p/(4**k - 1) * sum(P rho P-dagger), P != I.
    """
    if num_qubits not in (1, 2):
        raise ValueError("Depolarizing channels are implemented only for 1 or 2 qubits.")

    if probability == 0.0:
        # This function is normally skipped for p=0. Keep the result valid
        # if it is called directly from a future helper.
        identity = np.eye(2**num_qubits, dtype=complex)
        return Kraus([identity])

    dimension = 2**num_qubits
    kraus_operators = [
        sqrt(1.0 - probability) * np.eye(dimension, dtype=complex)
    ]
    error_scale = sqrt(probability / (4**num_qubits - 1))

    for pauli_labels in product(_PAULI_MATRICES, repeat=num_qubits):
        if all(label == "I" for label in pauli_labels):
            continue

        pauli_operator = _PAULI_MATRICES[pauli_labels[0]]
        for label in pauli_labels[1:]:
            pauli_operator = np.kron(pauli_operator, _PAULI_MATRICES[label])

        kraus_operators.append(error_scale * pauli_operator)

    return Kraus(kraus_operators)


def _build_noisy_circuit(
    circuit: QuantumCircuit,
    p_1q: float,
    p_2q: float,
) -> QuantumCircuit:
    """Insert the corresponding depolarizing channel after every gate."""
    _validate_noisy_circuit(circuit)
    p_1q = _validate_probability(p_1q, "p_1q")
    p_2q = _validate_probability(p_2q, "p_2q")

    noisy_circuit = QuantumCircuit(circuit.num_qubits)
    noisy_circuit.global_phase = circuit.global_phase

    channel_cache: dict[tuple[int, float], Kraus] = {}

    for circuit_instruction in circuit.data:
        operation = circuit_instruction.operation
        qubits = [circuit.find_bit(qubit).index for qubit in circuit_instruction.qubits]
        num_gate_qubits = operation.num_qubits
        probability = p_1q if num_gate_qubits == 1 else p_2q

        # First apply the ideal gate.
        noisy_circuit.append(operation, qubits)

        # Then apply its noise channel. A zero probability is exactly ideal,
        # so no channel instruction is needed.
        if probability == 0.0:
            continue

        cache_key = (num_gate_qubits, probability)
        if cache_key not in channel_cache:
            channel_cache[cache_key] = _make_depolarizing_channel(
                num_gate_qubits,
                probability,
            )

        noisy_circuit.append(
            channel_cache[cache_key].to_instruction(),
            qubits,
        )

    return noisy_circuit


def simulate_noisy_state(
    circuit: QuantumCircuit,
    p_1q: float = 0.001,
    p_2q: float = 0.01,
    *,
    max_memory_bytes: int | None = None,
) -> DensityMatrix:
    """Simulate a noisy circuit from |0...0> and return its density matrix.

    Use this for state-preparation tasks. ``p_1q`` and ``p_2q`` are the total
    probabilities of a non-identity Pauli error after a one- or two-qubit gate.
    """
    _validate_noisy_circuit(circuit)
    check_simulation_resources(
        circuit.num_qubits,
        "density_matrix",
        memory_budget_bytes=max_memory_bytes,
    )
    noisy_circuit = _build_noisy_circuit(circuit, p_1q, p_2q)
    return DensityMatrix.from_instruction(noisy_circuit)


def simulate_noisy_channel(
    circuit: QuantumCircuit,
    p_1q: float = 0.001,
    p_2q: float = 0.01,
    *,
    max_memory_bytes: int | None = None,
) -> SuperOp:
    """Return the complete noisy process as a Qiskit SuperOp."""
    _validate_noisy_circuit(circuit)
    check_simulation_resources(
        circuit.num_qubits,
        "superop",
        memory_budget_bytes=max_memory_bytes,
    )
    noisy_circuit = _build_noisy_circuit(circuit, p_1q, p_2q)
    return SuperOp(noisy_circuit)
