"""Resource-aware scientific generators for quantum-circuit learning tasks.

This module implements the scientific task-construction layer used by
``ContinuousGenerator``.  Each callback returns a validated task payload and a
known reference circuit candidate.  The reference is kept outside the task and
is never part of the model-facing prompt.

There are no fixed logical-qubit ceilings, circuit-depth ceilings, or fixed
synthesis-attempt counters.  The largest sampled sizes are derived at runtime
from ``simulation_resources.check_simulation_resources``.  Schema 1.0 uses
*dense* statevectors and unitary matrices, so exponential memory growth is an
intrinsic representation limit, not an arbitrary generator restriction.

Only the project's supported primitive gates are emitted:
H, X, Y, Z, S, T, Tdg, CX, CZ.  Composite operations (Toffoli, Fredkin, MCX,
QFT-like blocks, Grover blocks and arithmetic) are decomposed into these
primitive gates.  Ancillas, where used, follow the logical register, start in
|0>, and are uncomputed before the circuit ends.
"""
from __future__ import annotations

import math
import random
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator

from simulation_resources import (
    DEFAULT_ESTIMATE_SAFETY_FACTOR,
    SimulationResourceError,
    check_simulation_resources,
)
from simulator import simulate


GENERATOR_VERSION = "1.0.2"
SCHEMA_VERSION = "1.0"
DIFFICULTIES = frozenset({"easy", "medium", "hard"})
ALLOWED_GATES = ("h", "x", "y", "z", "s", "t", "tdg", "cx", "cz")
GENERATION_SAFETY_FACTOR = DEFAULT_ESTIMATE_SAFETY_FACTOR
GENERATION_SIMULTANEOUS_OBJECTS = 2
_SINGLE_QUBIT_GATES = ("h", "x", "y", "z", "s", "t", "tdg")


class GenerationError(RuntimeError):
    """Raised when no scientifically valid instance fits active resources."""


def _validate_inputs(rng: random.Random, difficulty: str) -> None:
    if not isinstance(rng, random.Random):
        raise TypeError("rng muss eine Instanz von random.Random sein.")
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"difficulty muss eine der folgenden Stufen sein: {sorted(DIFFICULTIES)}")


def _token(rng: random.Random) -> str:
    return f"{rng.getrandbits(128):032x}"


def _task_metadata(rng: random.Random, family_id: str, difficulty: str, **extra: Any) -> dict[str, Any]:
    metadata = {
        "family_id": family_id,
        "split_group_id": f"{family_id}_{_token(rng)}",
        "generator_version": GENERATOR_VERSION,
        "difficulty": difficulty,
    }
    metadata.update(extra)
    return metadata


def _base_task(
    *,
    rng: random.Random,
    task_type: str,
    description: str,
    logical_num_qubits: int,
    family_id: str,
    difficulty: str,
    input_type: str,
    input_data: Mapping[str, Any],
    ancilla_count: int = 0,
    metadata_extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if logical_num_qubits < 1 or ancilla_count < 0:
        raise ValueError("Ungültige logische Qubit- oder Ancilla-Anzahl.")
    metadata: dict[str, Any] = {
        "logical_num_qubits": logical_num_qubits,
        "circuit_num_qubits": logical_num_qubits + ancilla_count,
        "ancilla_count": ancilla_count,
    }
    metadata.update(dict(metadata_extra or {}))
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": f"task_{_token(rng)}",
        "task_type": task_type,
        "description": description,
        "logical_num_qubits": logical_num_qubits,
        "constraints": {
            "allowed_gates": list(ALLOWED_GATES),
            "ancilla_policy": {
                "allow_ancillas": ancilla_count > 0,
                "max_ancilla_qubits": ancilla_count,
                "must_return_to_zero": True,
            },
            "resource_limits": {"max_gate_count": None, "max_depth": None},
        },
        "input": {"type": input_type, "data": dict(input_data)},
        "metadata": _task_metadata(rng, family_id, difficulty, **metadata),
    }


# Schema 1.0 stores targets densely, so a task record (and the model prompt)
# grows with 2**n or 4**n.  This is a configurable resource budget, not a qubit
# limit: raise it, or set None to be bounded by simulation memory only.
RECORD_BYTE_BUDGET: int | None = 128 * 1024
_BYTES_PER_COMPLEX_PAIR = 32
_SIZE_DECAY = {"easy": 0.5, "medium": 0.72, "hard": 0.88}
_circuit_only = False


def set_record_byte_budget(value: int | None) -> None:
    global RECORD_BYTE_BUDGET
    if value is not None and value < 1:
        raise ValueError("Das Datensatzbudget muss positiv sein oder None.")
    RECORD_BYTE_BUDGET = value


# Unitary verification costs O(gates * 4**n) per candidate, so time runs out long
# before memory does.  Size of one dense operator that sampling may target; also
# configurable, None = simulation memory only.
VERIFY_BYTE_BUDGET: int | None = 4 * 1024**2


def set_verify_byte_budget(value: int | None) -> None:
    global VERIFY_BYTE_BUDGET
    if value is not None and value < 1:
        raise ValueError("Das Verifikationsbudget muss positiv sein oder None.")
    VERIFY_BYTE_BUDGET = value


def within_verify_budget(qubits: int) -> bool:
    return VERIFY_BYTE_BUDGET is None or qubits <= 5 or (16 << (2 * qubits)) <= VERIFY_BYTE_BUDGET


# Verification time also grows with the circuit length: gates * 4**n per candidate.
VERIFY_WORK_BUDGET: int | None = 2 * 10**8
_BYTES_PER_GATE = 32


def circuit_within_budget(gate_count: int, qubits: int, *, unitary: bool) -> bool:
    """Is a circuit of this length affordable to store and to verify?"""
    if RECORD_BYTE_BUDGET is not None and gate_count * _BYTES_PER_GATE > RECORD_BYTE_BUDGET:
        return False
    if VERIFY_WORK_BUDGET is None:
        return True
    return (gate_count << ((2 if unitary else 1) * qubits)) <= VERIFY_WORK_BUDGET


def _resource_fits(
    logical_num_qubits: int,
    *,
    method: str,
    physical_qubits: int | None = None,
    simultaneous_objects: int = 1,
    record_qubits: int | None = None,
) -> bool:
    physical = logical_num_qubits if physical_qubits is None else physical_qubits
    if RECORD_BYTE_BUDGET is not None and not _circuit_only:
        stored = logical_num_qubits if record_qubits is None else record_qubits
        entries = (1 if method == "statevector" else 2) * stored
        # The smallest instances always pass; the budget only shapes growth.
        if stored > 4 and (_BYTES_PER_COMPLEX_PAIR << entries) > RECORD_BYTE_BUDGET:
            return False
    if method == "operator" and not within_verify_budget(physical):
        return False
    try:
        check_simulation_resources(
            physical,
            method,
            safety_factor=GENERATION_SAFETY_FACTOR,
            simultaneous_objects=simultaneous_objects,
        )
    except SimulationResourceError:
        return False
    return True


def _sample_resource_feasible_size(
    rng: random.Random,
    difficulty: str,
    *,
    minimum: int,
    method: str,
    physical_qubits: Callable[[int], int] | None = None,
    simultaneous_objects: int = 1,
    logical_qubits: Callable[[int], int] | None = None,
) -> int:
    """Sample a size from the complete range allowed by the active budget.

    This loop deliberately has no configured upper bound.  It stops only when
    the project's own resource estimator rejects the next size.
    """
    physical_qubits = physical_qubits or (lambda value: value)
    largest_feasible = minimum - 1
    size = minimum
    while _resource_fits(
        size,
        method=method,
        physical_qubits=physical_qubits(size),
        simultaneous_objects=simultaneous_objects,
        record_qubits=None if logical_qubits is None else logical_qubits(size),
    ):
        largest_feasible = size
        size += 1

    if largest_feasible < minimum:
        raise GenerationError(
            f"Die kleinste Aufgabeninstanz ({minimum} logische Qubits) passt nicht "
            f"in das aktuelle Ressourcenbudget für {method}."
        )

    # Geometric weights over every feasible size: small instances dominate, the
    # largest feasible size stays reachable.
    decay = _SIZE_DECAY[difficulty]
    count = largest_feasible - minimum + 1
    threshold = rng.random() * (1 - decay ** count) / (1 - decay)
    total, weight = 0.0, 1.0
    for offset in range(count):
        total += weight
        if threshold < total:
            return minimum + offset
        weight *= decay
    return largest_feasible


def _circuit_to_candidate(circuit: QuantumCircuit) -> dict[str, Any]:
    gates: list[dict[str, Any]] = []
    for instruction in circuit.data:
        name = instruction.operation.name.lower()
        if name not in ALLOWED_GATES:
            raise GenerationError(f"Generator hat ein nicht erlaubtes Gate erzeugt: {name!r}.")
        qubits = [circuit.find_bit(qubit).index for qubit in instruction.qubits]
        gates.append({"gate": name, "qubits": qubits})
    return {"circuit_num_qubits": circuit.num_qubits, "gates": gates}


def _complex_pair(value: complex) -> list[float]:
    return [float(value.real), float(value.imag)]


def _state_input(circuit: QuantumCircuit, logical_num_qubits: int) -> dict[str, Any]:
    """Serialize logical amplitudes and verify all high-index ancillas are 0."""
    check_simulation_resources(
        circuit.num_qubits,
        "statevector",
        safety_factor=GENERATION_SAFETY_FACTOR,
        simultaneous_objects=GENERATION_SIMULTANEOUS_OBJECTS + 1,
    )
    state = simulate(circuit)
    logical_dimension = 1 << logical_num_qubits
    logical_amplitudes = state.data[:logical_dimension]
    ancilla_leakage = float(np.linalg.norm(state.data[logical_dimension:]))
    if ancilla_leakage > 1e-10:
        raise GenerationError(
            f"State-Preparation-Referenz hinterlässt Ancilla-Amplitude "
            f"(Leakage={ancilla_leakage:.3e})."
        )
    return {
        "encoding": "complex_pairs",
        "qubit_order": "qiskit_little_endian",
        "global_phase_irrelevant": True,
        "amplitudes": [_complex_pair(value) for value in logical_amplitudes],
    }


def _operator_input_from_matrix(matrix: np.ndarray, logical_num_qubits: int) -> dict[str, Any]:
    check_simulation_resources(
        logical_num_qubits,
        "operator",
        safety_factor=GENERATION_SAFETY_FACTOR,
        simultaneous_objects=GENERATION_SIMULTANEOUS_OBJECTS + 1,
    )
    dimension = 1 << logical_num_qubits
    array = np.asarray(matrix, dtype=complex)
    if array.shape != (dimension, dimension):
        raise GenerationError(
            f"Zieloperator hat Form {array.shape}; erwartet wird {(dimension, dimension)}."
        )
    if not np.allclose(array.conj().T @ array, np.eye(dimension), atol=1e-9, rtol=1e-9):
        raise GenerationError("Der erzeugte Gate-Synthesis-Zieloperator ist nicht unitär.")
    return {
        "encoding": "complex_pairs",
        "basis_order": "qiskit_little_endian",
        "global_phase_irrelevant": True,
        "matrix": [[_complex_pair(value) for value in row] for row in array],
    }


def _operator_input(circuit: QuantumCircuit) -> dict[str, Any]:
    check_simulation_resources(
        circuit.num_qubits, "operator",
        safety_factor=GENERATION_SAFETY_FACTOR,
        simultaneous_objects=GENERATION_SIMULTANEOUS_OBJECTS + 1,
    )
    return _operator_input_from_matrix(Operator(circuit).data, circuit.num_qubits)


def _operator_matrix_from_permutation(
    logical_num_qubits: int,
    permutation: Callable[[int], int],
) -> np.ndarray:
    check_simulation_resources(
        logical_num_qubits, "operator",
        safety_factor=GENERATION_SAFETY_FACTOR,
        simultaneous_objects=GENERATION_SIMULTANEOUS_OBJECTS + 1,
    )
    dimension = 1 << logical_num_qubits
    matrix = np.zeros((dimension, dimension), dtype=complex)
    for source in range(dimension):
        target = permutation(source)
        if not 0 <= target < dimension:
            raise GenerationError("Permutation liefert einen ungültigen Basisindex.")
        matrix[target, source] = 1.0
    return matrix


def _append_single(circuit: QuantumCircuit, gate: str, qubit: int) -> None:
    getattr(circuit, gate)(qubit)


# ---------------------------------------------------------------------------
# Exact composite operations decomposed into the permitted primitive gates
# ---------------------------------------------------------------------------

def _append_toffoli(circuit: QuantumCircuit, control_a: int, control_b: int, target: int) -> None:
    """Exact 15-gate Clifford+T decomposition of CCX."""
    if len({control_a, control_b, target}) != 3:
        raise ValueError("Toffoli benötigt drei verschiedene Qubits.")
    circuit.h(target)
    circuit.cx(control_b, target)
    circuit.tdg(target)
    circuit.cx(control_a, target)
    circuit.t(target)
    circuit.cx(control_b, target)
    circuit.tdg(target)
    circuit.cx(control_a, target)
    circuit.t(control_b)
    circuit.t(target)
    circuit.h(target)
    circuit.cx(control_a, control_b)
    circuit.t(control_a)
    circuit.tdg(control_b)
    circuit.cx(control_a, control_b)


def _append_fredkin(circuit: QuantumCircuit, control: int, target_a: int, target_b: int) -> None:
    """Exact controlled-SWAP using two CNOTs and the Toffoli decomposition."""
    if len({control, target_a, target_b}) != 3:
        raise ValueError("Fredkin benötigt drei verschiedene Qubits.")
    circuit.cx(target_a, target_b)
    _append_toffoli(circuit, control, target_b, target_a)
    circuit.cx(target_a, target_b)


def _append_mcx_clean_ancillas(
    circuit: QuantumCircuit,
    controls: Sequence[int],
    target: int,
    ancillas: Sequence[int],
) -> None:
    """Exact MCX using clean workspace ancillas, all uncomputed afterwards."""
    controls = list(controls)
    ancillas = list(ancillas)
    if target in controls or len(set(controls + [target])) != len(controls) + 1:
        raise ValueError("MCX-Qubits müssen verschieden sein.")
    if not controls:
        circuit.x(target)
        return
    if len(controls) == 1:
        circuit.cx(controls[0], target)
        return
    if len(controls) == 2:
        _append_toffoli(circuit, controls[0], controls[1], target)
        return

    required = len(controls) - 2
    if len(ancillas) < required:
        raise ValueError(
            f"MCX mit {len(controls)} Kontrollen benötigt {required} saubere Ancillas."
        )
    workspace = ancillas[:required]
    compute_steps: list[tuple[int, int, int]] = []
    _append_toffoli(circuit, controls[0], controls[1], workspace[0])
    compute_steps.append((controls[0], controls[1], workspace[0]))
    previous = workspace[0]
    for control_index in range(2, len(controls) - 1):
        next_ancilla = workspace[control_index - 1]
        _append_toffoli(circuit, previous, controls[control_index], next_ancilla)
        compute_steps.append((previous, controls[control_index], next_ancilla))
        previous = next_ancilla
    _append_toffoli(circuit, previous, controls[-1], target)
    for control_a, control_b, ancilla in reversed(compute_steps):
        _append_toffoli(circuit, control_a, control_b, ancilla)


def _append_mcz_clean_ancillas(circuit: QuantumCircuit, qubits: Sequence[int], ancillas: Sequence[int]) -> None:
    qubits = list(qubits)
    if len(qubits) < 2:
        raise ValueError("MCZ benötigt mindestens zwei logische Qubits.")
    target = qubits[-1]
    circuit.h(target)
    _append_mcx_clean_ancillas(circuit, qubits[:-1], target, ancillas)
    circuit.h(target)


# ---------------------------------------------------------------------------
# Algorithmic circuit building blocks
# ---------------------------------------------------------------------------

def _path_edges(num_qubits: int) -> list[tuple[int, int]]:
    return [(index, index + 1) for index in range(num_qubits - 1)]


def _cycle_edges(num_qubits: int, order: Sequence[int] | None = None) -> list[tuple[int, int]]:
    vertices = list(order) if order is not None else list(range(num_qubits))
    if num_qubits < 2:
        return []
    if num_qubits == 2:
        return [tuple(sorted((vertices[0], vertices[1])))]
    return [tuple(sorted((vertices[i], vertices[(i + 1) % num_qubits]))) for i in range(num_qubits)]


def _random_connected_edges(rng: random.Random, num_qubits: int) -> list[tuple[int, int]]:
    """Create a sparse connected graph without constructing a dense edge list."""
    if num_qubits < 2:
        return []
    order = list(range(num_qubits))
    rng.shuffle(order)
    edges = {tuple(sorted((order[i], order[i + 1]))) for i in range(num_qubits - 1)}
    possible_extra = num_qubits * (num_qubits - 1) // 2 - len(edges)
    extra_count = rng.randint(0, min(possible_extra, num_qubits))
    while len(edges) < num_qubits - 1 + extra_count:
        left, right = rng.sample(range(num_qubits), 2)
        edges.add(tuple(sorted((left, right))))
    return sorted(edges)


def _append_ghz(circuit: QuantumCircuit, topology: str = "star") -> None:
    if circuit.num_qubits < 2:
        raise ValueError("Ein GHZ-Zustand benötigt mindestens zwei Qubits.")
    circuit.h(0)
    if topology == "star":
        for target in range(1, circuit.num_qubits):
            circuit.cx(0, target)
    elif topology == "chain":
        for target in range(1, circuit.num_qubits):
            circuit.cx(target - 1, target)
    else:
        raise ValueError(f"Unbekannte GHZ-Topologie: {topology}.")


def _append_graph_state(circuit: QuantumCircuit, edges: Sequence[tuple[int, int]]) -> None:
    for qubit in range(circuit.num_qubits):
        circuit.h(qubit)
    for left, right in edges:
        circuit.cz(left, right)


def _append_phase_gate(circuit: QuantumCircuit, qubit: int, angle: float) -> None:
    """Append an exact P(angle) when angle is a multiple of pi/4."""
    quarter_turns = int(round(angle / (math.pi / 4))) % 8
    if quarter_turns == 0:
        return
    if quarter_turns == 1:
        circuit.t(qubit)
    elif quarter_turns == 2:
        circuit.s(qubit)
    elif quarter_turns == 3:
        circuit.s(qubit)
        circuit.t(qubit)
    elif quarter_turns == 4:
        circuit.z(qubit)
    elif quarter_turns == 5:
        circuit.z(qubit)
        circuit.t(qubit)
    elif quarter_turns == 6:
        circuit.s(qubit)
        circuit.s(qubit)
        circuit.s(qubit)
    else:
        circuit.tdg(qubit)


def _append_controlled_phase(
    circuit: QuantumCircuit,
    control: int,
    target: int,
    angle: float = math.pi / 2,
) -> None:
    """Exact controlled phase for ±pi/2 or pi, decomposed into allowed gates."""
    turns = int(round(angle / (math.pi / 4)))
    if turns % 8 == 4:
        circuit.cz(control, target)
        return
    if turns % 8 not in (2, 6):
        raise ValueError("Kontrollierte Phase ist in dieser Gate-Basis nicht exakt darstellbar.")
    half_angle = angle / 2
    _append_phase_gate(circuit, control, half_angle)
    _append_phase_gate(circuit, target, half_angle)
    circuit.cx(control, target)
    _append_phase_gate(circuit, target, -half_angle)
    circuit.cx(control, target)


def _append_swap(circuit: QuantumCircuit, left: int, right: int) -> None:
    circuit.cx(left, right)
    circuit.cx(right, left)
    circuit.cx(left, right)


def _append_approx_qft(circuit: QuantumCircuit, qubits: Sequence[int], *, inverse: bool = False) -> None:
    """Append a nearest-neighbour truncated QFT in Qiskit little-endian order.

    This keeps exactly the nearest-neighbour controlled-S rotations and drops
    more distant controlled rotations.  The inverse is the exact adjoint of
    this truncated circuit.  For two qubits, the truncation is the full QFT.
    """
    qubits = list(qubits)
    operations: list[tuple[Any, ...]] = []
    # With q0 as least-significant bit, the forward QFT starts at q[n-1].
    for index in range(len(qubits) - 1, -1, -1):
        operations.append(("h", qubits[index]))
        if index > 0:
            operations.append(("cp", qubits[index - 1], qubits[index], math.pi / 2))
    for index in range(len(qubits) // 2):
        operations.append(("swap", qubits[index], qubits[-index - 1]))

    if inverse:
        operations.reverse()
    for operation in operations:
        if operation[0] == "h":
            circuit.h(operation[1])
        elif operation[0] == "swap":
            _append_swap(circuit, operation[1], operation[2])
        else:
            angle = -operation[3] if inverse else operation[3]
            _append_controlled_phase(circuit, operation[1], operation[2], angle)


def _append_random_clifford_t_layers(circuit: QuantumCircuit, rng: random.Random, layers: int) -> None:
    for _ in range(layers):
        for qubit in range(circuit.num_qubits):
            for _ in range(rng.randint(1, 2)):
                _append_single(circuit, rng.choice(_SINGLE_QUBIT_GATES), qubit)
        wires = list(range(circuit.num_qubits))
        rng.shuffle(wires)
        for index in range(0, len(wires) - 1, 2):
            left, right = wires[index], wires[index + 1]
            if rng.random() < 0.5:
                circuit.cx(left, right)
            else:
                circuit.cz(left, right)


def _append_grover_oracle(
    circuit: QuantumCircuit,
    logical_qubits: Sequence[int],
    marked_state: int,
    ancillas: Sequence[int],
) -> None:
    logical_qubits = list(logical_qubits)
    for position, qubit in enumerate(logical_qubits):
        if ((marked_state >> position) & 1) == 0:
            circuit.x(qubit)
    _append_mcz_clean_ancillas(circuit, logical_qubits, ancillas)
    for position, qubit in enumerate(logical_qubits):
        if ((marked_state >> position) & 1) == 0:
            circuit.x(qubit)


def _append_grover_diffuser(
    circuit: QuantumCircuit,
    logical_qubits: Sequence[int],
    ancillas: Sequence[int],
) -> None:
    logical_qubits = list(logical_qubits)
    for qubit in logical_qubits:
        circuit.h(qubit)
    for qubit in logical_qubits:
        circuit.x(qubit)
    _append_mcz_clean_ancillas(circuit, logical_qubits, ancillas)
    for qubit in logical_qubits:
        circuit.x(qubit)
    for qubit in logical_qubits:
        circuit.h(qubit)


def _append_grover_iteration(
    circuit: QuantumCircuit,
    logical_qubits: Sequence[int],
    marked_state: int,
    ancillas: Sequence[int],
) -> None:
    _append_grover_oracle(circuit, logical_qubits, marked_state, ancillas)
    _append_grover_diffuser(circuit, logical_qubits, ancillas)


def _append_phase_estimation(
    circuit: QuantumCircuit,
    counting_qubits: Sequence[int],
    target_qubit: int,
) -> None:
    """QPE for S|1>=i|1>; inverse QFT is nearest-neighbour truncated."""
    counting_qubits = list(counting_qubits)
    circuit.x(target_qubit)  # S-gate eigenstate |1>, eigenvalue i.
    for qubit in counting_qubits:
        circuit.h(qubit)
    for power_index, control in enumerate(counting_qubits):
        phase_power = (1 << power_index) % 4
        if phase_power == 1:
            _append_controlled_phase(circuit, control, target_qubit, math.pi / 2)
        elif phase_power == 2:
            circuit.cz(control, target_qubit)
    _append_approx_qft(circuit, counting_qubits, inverse=True)


def _build_modular_adder(
    width: int,
    *,
    include_operator: bool = True,
) -> tuple[QuantumCircuit, int, np.ndarray | None]:
    """Build |a>|b> -> |a>|a+b mod 2**width> with clean ancillas."""
    if width < 1:
        raise ValueError("Adder-Breite muss positiv sein.")
    logical_qubits = 2 * width
    ancilla_count = max(0, width - 2)
    circuit = QuantumCircuit(logical_qubits + ancilla_count)
    ancillas = list(range(logical_qubits, logical_qubits + ancilla_count))

    # Controlled increments are applied from high target bits to low bits.  The
    # lower bits used as carry conditions are therefore still unmodified.
    for add_bit in range(width):
        control = add_bit
        for target_bit in range(width - 1, add_bit, -1):
            controls = [control] + [width + bit for bit in range(add_bit, target_bit)]
            _append_mcx_clean_ancillas(circuit, controls, width + target_bit, ancillas)
        circuit.cx(control, width + add_bit)

    target_operator: np.ndarray | None = None
    if include_operator:
        mask = (1 << width) - 1

        def add_permutation(basis_index: int) -> int:
            addend = basis_index & mask
            accumulator = (basis_index >> width) & mask
            return addend | (((addend + accumulator) & mask) << width)

        target_operator = _operator_matrix_from_permutation(logical_qubits, add_permutation)
    return circuit, ancilla_count, target_operator


def _build_grover_operator(logical_num_qubits: int, marked_state: int) -> np.ndarray:
    check_simulation_resources(
        logical_num_qubits, "operator",
        safety_factor=GENERATION_SAFETY_FACTOR,
        simultaneous_objects=GENERATION_SIMULTANEOUS_OBJECTS + 1,
    )
    dimension = 1 << logical_num_qubits
    oracle = np.eye(dimension, dtype=complex)
    oracle[marked_state, marked_state] = -1.0
    uniform = np.full(dimension, 1.0 / math.sqrt(dimension), dtype=complex)
    diffuser = 2.0 * np.outer(uniform, uniform.conj()) - np.eye(dimension, dtype=complex)
    return diffuser @ oracle


# ---------------------------------------------------------------------------
# State-preparation tasks
# ---------------------------------------------------------------------------

def _state_product(rng: random.Random, difficulty: str) -> tuple[QuantumCircuit, int, str, str, dict[str, Any]]:
    n = _sample_resource_feasible_size(rng, difficulty, minimum=1, method="statevector", simultaneous_objects=3)
    circuit = QuantumCircuit(n)
    patterns = ("zero", "one", "plus", "minus", "plus_i", "minus_i", "magic_plus", "magic_minus")
    selected: list[str] = []
    for qubit in range(n):
        name = rng.choice(patterns)
        selected.append(name)
        if name == "one":
            circuit.x(qubit)
        elif name == "plus":
            circuit.h(qubit)
        elif name == "minus":
            circuit.x(qubit)
            circuit.h(qubit)
        elif name == "plus_i":
            circuit.h(qubit)
            circuit.s(qubit)
        elif name == "minus_i":
            circuit.h(qubit)
            circuit.s(qubit)
            circuit.s(qubit)
            circuit.s(qubit)
        elif name == "magic_plus":
            circuit.h(qubit)
            circuit.t(qubit)
        elif name == "magic_minus":
            circuit.h(qubit)
            circuit.tdg(qubit)
    return circuit, n, "state_product_clifford_t", "Produktzustand aus diskreten Clifford- und T-Gate-Primitiven", {
        "state_family": "product",
        "local_state_patterns": selected,
    }


def _state_ghz(rng: random.Random, difficulty: str) -> tuple[QuantumCircuit, int, str, str, dict[str, Any]]:
    n = _sample_resource_feasible_size(rng, difficulty, minimum=2, method="statevector", simultaneous_objects=3)
    circuit = QuantumCircuit(n)
    topology = rng.choice(("star", "chain"))
    _append_ghz(circuit, topology)
    return circuit, n, "state_ghz", "GHZ-Verschränkungszustand mit Stern- oder Kettentopologie", {
        "state_family": "ghz",
        "entanglement_topology": topology,
    }


def _state_graph(rng: random.Random, difficulty: str) -> tuple[QuantumCircuit, int, str, str, dict[str, Any]]:
    n = _sample_resource_feasible_size(rng, difficulty, minimum=2, method="statevector", simultaneous_objects=3)
    topology = rng.choice(("cluster", "cycle", "random_sparse"))
    if topology == "cluster":
        edges = _path_edges(n)
    elif topology == "cycle":
        edges = _cycle_edges(n)
    else:
        edges = _random_connected_edges(rng, n)
    circuit = QuantumCircuit(n)
    _append_graph_state(circuit, edges)
    return circuit, n, "state_graph_state", f"Graphenzustand mit {topology}-Topologie", {
        "state_family": "graph_state",
        "graph_topology": topology,
        "graph_edges": [list(edge) for edge in edges],
    }


def _state_clifford_t(rng: random.Random, difficulty: str) -> tuple[QuantumCircuit, int, str, str, dict[str, Any]]:
    n = _sample_resource_feasible_size(rng, difficulty, minimum=2, method="statevector", simultaneous_objects=3)
    scale = {"easy": 1, "medium": 2, "hard": 3}[difficulty]
    layers = rng.randint(max(1, math.ceil(math.sqrt(n) * scale)), max(1, math.ceil(math.sqrt(n) * (scale + 1))))
    circuit = QuantumCircuit(n)
    _append_random_clifford_t_layers(circuit, rng, layers)
    return circuit, n, "state_clifford_t_network", "Mehrschichtiger, verschränkter Clifford+T-Zustand", {
        "state_family": "layered_clifford_t",
        "layers": layers,
    }


def _state_qft(rng: random.Random, difficulty: str) -> tuple[QuantumCircuit, int, str, str, dict[str, Any]]:
    n = _sample_resource_feasible_size(rng, difficulty, minimum=2, method="statevector", simultaneous_objects=3)
    circuit = QuantumCircuit(n)
    basis_state = rng.randrange(1 << n)
    for qubit in range(n):
        if (basis_state >> qubit) & 1:
            circuit.x(qubit)
    _append_approx_qft(circuit, list(range(n)))
    return circuit, n, "state_approximate_qft_fourier", "Fourier-Basiszustand aus einer nearest-neighbour-trunkierten QFT", {
        "state_family": "approximate_qft_fourier_state",
        "basis_state_index": basis_state,
        "qft_truncation": "nearest_neighbour_controlled_S",
    }


def _state_grover(rng: random.Random, difficulty: str) -> tuple[QuantumCircuit, int, str, str, dict[str, Any]]:
    ancilla_for = lambda logical: max(0, logical - 3)
    n = _sample_resource_feasible_size(
        rng, difficulty, minimum=3, method="statevector",
        physical_qubits=lambda logical: logical + ancilla_for(logical), simultaneous_objects=3,
    )
    ancilla_count = ancilla_for(n)
    circuit = QuantumCircuit(n + ancilla_count)
    logical = list(range(n))
    ancillas = list(range(n, n + ancilla_count))
    marked = rng.randrange(1 << n)
    for qubit in logical:
        circuit.h(qubit)
    _append_grover_iteration(circuit, logical, marked, ancillas)
    return circuit, n, "state_grover_search_state", "Zustand nach einer Grover-Suchiteration mit sauberen Ancillas", {
        "state_family": "grover_search_state",
        "marked_basis_state": marked,
        "grover_iterations": 1,
        "ancilla_count": ancilla_count,
    }


def _state_phase_estimation(rng: random.Random, difficulty: str) -> tuple[QuantumCircuit, int, str, str, dict[str, Any]]:
    counting = _sample_resource_feasible_size(
        rng, difficulty, minimum=2, method="statevector",
        physical_qubits=lambda value: value + 1, simultaneous_objects=3, logical_qubits=lambda value: value + 1,
    )
    n = counting + 1
    circuit = QuantumCircuit(n)
    _append_phase_estimation(circuit, list(range(counting)), counting)
    return circuit, n, "state_approximate_phase_estimation", "Approximativer Phasenschätzungszustand für den Eigenzustand |1> der S-Operation", {
        "state_family": "approximate_phase_estimation",
        "counting_qubits": counting,
        "target_eigenstate": "|1>",
        "unitary_eigenvalue": "i",
        "inverse_qft": "nearest_neighbour_truncated",
    }


def _state_arithmetic(rng: random.Random, difficulty: str) -> tuple[QuantumCircuit, int, str, str, dict[str, Any]]:
    ancilla_for = lambda width: max(0, width - 2)
    physical_for = lambda width: 2 * width + ancilla_for(width)
    width = _sample_resource_feasible_size(
        rng, difficulty, minimum=1, method="statevector",
        physical_qubits=physical_for, simultaneous_objects=3, logical_qubits=lambda value: 2 * value,
    )
    adder, ancilla_count, _ = _build_modular_adder(width, include_operator=False)
    arithmetic = QuantumCircuit(adder.num_qubits)
    for qubit in range(width):
        arithmetic.h(qubit)
    arithmetic.compose(adder, inplace=True)
    return arithmetic, 2 * width, "state_reversible_addition_superposition", "Superposition über Addenden mit reversibler modularer Addition", {
        "state_family": "reversible_addition_superposition",
        "register_width": width,
        "arithmetic": "A,B -> A,(A+B) mod 2^n",
        "ancilla_count": ancilla_count,
    }


def generate_state_preparation_case(rng: random.Random, difficulty: str) -> dict[str, Any]:
    """Generate a state target and its verified reference candidate."""
    _validate_inputs(rng, difficulty)
    builders: dict[str, Callable[..., tuple[QuantumCircuit, int, str, str, dict[str, Any]]]] = {
        "product": _state_product,
        "ghz": _state_ghz,
        "graph": _state_graph,
        "clifford_t": _state_clifford_t,
        "approximate_qft": _state_qft,
        "grover": _state_grover,
        "phase_estimation": _state_phase_estimation,
        "reversible_addition": _state_arithmetic,
    }
    available = list(builders)
    errors: list[str] = []
    while available:
        family = rng.choice(available)
        try:
            circuit, logical, family_id, description, metadata = builders[family](rng, difficulty)
            task = _base_task(
                rng=rng,
                task_type="state_preparation",
                description=f"Präpariere den angegebenen Zielzustand aus |0...0>. Aufgabenfamilie: {description}.",
                logical_num_qubits=logical,
                family_id=family_id,
                difficulty=difficulty,
                input_type="target_state",
                input_data=_state_input(circuit, logical),
                ancilla_count=circuit.num_qubits - logical,
                metadata_extra=metadata,
            )
            return {"task": task, "reference_candidate": _circuit_to_candidate(circuit)}
        except (GenerationError, SimulationResourceError) as exc:
            errors.append(f"{family}: {exc}")
            available.remove(family)
    raise GenerationError("Keine State-Preparation-Familie passt in das aktuelle Ressourcenbudget: " + " | ".join(errors))


# ---------------------------------------------------------------------------
# Gate-synthesis tasks
# ---------------------------------------------------------------------------

def _gate_primitive(rng: random.Random, difficulty: str) -> tuple[QuantumCircuit, int, np.ndarray, str, str, dict[str, Any], int]:
    logical = rng.choice((1, 2))
    check_simulation_resources(logical, "operator", simultaneous_objects=3)
    circuit = QuantumCircuit(logical)
    if logical == 1:
        gate = rng.choice(_SINGLE_QUBIT_GATES)
        getattr(circuit, gate)(0)
    else:
        gate = rng.choice(("cx", "cz"))
        getattr(circuit, gate)(0, 1)
    return circuit, logical, Operator(circuit).data, (
        "gate_primitive_single_qubit" if logical == 1 else "gate_primitive_two_qubit"
    ), f"elementares {logical}-Qubit-Gate {gate.upper()}", {
        "synthesis_family": "primitive_gate", "primitive_gate": gate,
    }, 0


def _gate_clifford_t(rng: random.Random, difficulty: str) -> tuple[QuantumCircuit, int, np.ndarray, str, str, dict[str, Any], int]:
    n = _sample_resource_feasible_size(rng, difficulty, minimum=1, method="operator", simultaneous_objects=3)
    scale = {"easy": 1, "medium": 2, "hard": 3}[difficulty]
    layers = rng.randint(max(1, math.ceil(math.sqrt(n) * scale)), max(1, math.ceil(math.sqrt(n) * (scale + 1))))
    circuit = QuantumCircuit(n)
    _append_random_clifford_t_layers(circuit, rng, layers)
    return circuit, n, Operator(circuit).data, "gate_clifford_t_network", "Zusammengesetzte Clifford+T-Operation mit variabler Qubit-Zahl", {
        "synthesis_family": "clifford_t_network", "layers": layers,
    }, 0


def _gate_reversible_network(rng: random.Random, difficulty: str) -> tuple[QuantumCircuit, int, np.ndarray, str, str, dict[str, Any], int]:
    n = _sample_resource_feasible_size(rng, difficulty, minimum=3, method="operator", simultaneous_objects=3)
    scale = {"easy": 1, "medium": 2, "hard": 3}[difficulty]
    operation_count = max(1, rng.randint(n * scale, n * (scale + 1)))
    circuit = QuantumCircuit(n)
    operations: list[dict[str, Any]] = []
    for _ in range(operation_count):
        wires = rng.sample(range(n), 3)
        if rng.random() < 0.55:
            _append_toffoli(circuit, wires[0], wires[1], wires[2])
            operations.append({"operation": "toffoli", "qubits": wires})
        else:
            _append_fredkin(circuit, wires[0], wires[1], wires[2])
            operations.append({"operation": "fredkin", "qubits": wires})
        if rng.random() < 0.5:
            control, target = rng.sample(range(n), 2)
            circuit.cx(control, target)
    return circuit, n, Operator(circuit).data, "gate_reversible_toffoli_fredkin_network", "Mehrstufiges reversibles Toffoli-/Fredkin-Netzwerk", {
        "synthesis_family": "reversible_toffoli_fredkin_network", "reversible_operations": operations,
    }, 0


def _gate_mcx(rng: random.Random, difficulty: str) -> tuple[QuantumCircuit, int, np.ndarray, str, str, dict[str, Any], int]:
    ancilla_for = lambda logical: max(0, logical - 3)
    n = _sample_resource_feasible_size(
        rng, difficulty, minimum=3, method="operator",
        physical_qubits=lambda logical: logical + ancilla_for(logical), simultaneous_objects=3,
    )
    ancilla_count = ancilla_for(n)
    circuit = QuantumCircuit(n + ancilla_count)
    controls = list(range(n - 1))
    target = n - 1
    ancillas = list(range(n, n + ancilla_count))
    _append_mcx_clean_ancillas(circuit, controls, target, ancillas)

    def permutation(index: int) -> int:
        if all((index >> control) & 1 for control in controls):
            return index ^ (1 << target)
        return index

    matrix = _operator_matrix_from_permutation(n, permutation)
    return circuit, n, matrix, "gate_multi_controlled_x_clean_ancilla", "Multi-Controlled-X mit sauber uncompute-ten Ancillas", {
        "synthesis_family": "multi_controlled_x",
        "control_count": len(controls),
        "ancilla_count": ancilla_count,
        "ancilla_policy": "clean_uncomputed",
    }, ancilla_count


def _gate_adder(rng: random.Random, difficulty: str) -> tuple[QuantumCircuit, int, np.ndarray, str, str, dict[str, Any], int]:
    ancilla_for = lambda width: max(0, width - 2)
    physical_for = lambda width: 2 * width + ancilla_for(width)
    width = _sample_resource_feasible_size(
        rng, difficulty, minimum=1, method="operator",
        physical_qubits=physical_for, simultaneous_objects=3, logical_qubits=lambda value: 2 * value,
    )
    circuit, ancilla_count, matrix = _build_modular_adder(width, include_operator=True)
    assert matrix is not None
    logical = 2 * width
    return circuit, logical, matrix, "gate_reversible_ripple_carry_adder", "Reversibler modularer Ripple-Carry-Addierer", {
        "synthesis_family": "ripple_carry_modular_addition",
        "register_width": width,
        "logical_registers": ["A", "B"],
        "arithmetic": "A,B -> A,(A+B) mod 2^n",
        "ancilla_count": ancilla_count,
    }, ancilla_count


def _gate_qft(rng: random.Random, difficulty: str) -> tuple[QuantumCircuit, int, np.ndarray, str, str, dict[str, Any], int]:
    n = _sample_resource_feasible_size(rng, difficulty, minimum=2, method="operator", simultaneous_objects=3)
    circuit = QuantumCircuit(n)
    _append_approx_qft(circuit, list(range(n)))
    return circuit, n, Operator(circuit).data, "gate_approximate_qft", "Nearest-neighbour-trunkierte QFT-Operation", {
        "synthesis_family": "approximate_qft", "qft_truncation": "nearest_neighbour_controlled_S",
    }, 0


def _gate_grover(rng: random.Random, difficulty: str) -> tuple[QuantumCircuit, int, np.ndarray, str, str, dict[str, Any], int]:
    ancilla_for = lambda logical: max(0, logical - 3)
    n = _sample_resource_feasible_size(
        rng, difficulty, minimum=3, method="operator",
        physical_qubits=lambda logical: logical + ancilla_for(logical), simultaneous_objects=3,
    )
    ancilla_count = ancilla_for(n)
    circuit = QuantumCircuit(n + ancilla_count)
    logical = list(range(n))
    ancillas = list(range(n, n + ancilla_count))
    marked = rng.randrange(1 << n)
    _append_grover_iteration(circuit, logical, marked, ancillas)
    matrix = _build_grover_operator(n, marked)
    return circuit, n, matrix, "gate_grover_iteration", "Grover-Iterationsoperator aus Phasenoracle und Diffusor", {
        "synthesis_family": "grover_iteration", "marked_basis_state": marked, "ancilla_count": ancilla_count,
    }, ancilla_count


def _gate_phase_estimation(rng: random.Random, difficulty: str) -> tuple[QuantumCircuit, int, np.ndarray, str, str, dict[str, Any], int]:
    counting = _sample_resource_feasible_size(
        rng, difficulty, minimum=2, method="operator",
        physical_qubits=lambda value: value + 1, simultaneous_objects=3, logical_qubits=lambda value: value + 1,
    )
    logical = counting + 1
    circuit = QuantumCircuit(logical)
    _append_phase_estimation(circuit, list(range(counting)), counting)
    return circuit, logical, Operator(circuit).data, "gate_approximate_phase_estimation", "Approximative Phasenschätzungsoperation für den Eigenzustand der S-Operation", {
        "synthesis_family": "approximate_phase_estimation",
        "counting_qubits": counting,
        "target_eigenstate": "|1>",
        "unitary_eigenvalue": "i",
        "inverse_qft": "nearest_neighbour_truncated",
    }, 0


def generate_gate_synthesis_case(rng: random.Random, difficulty: str) -> dict[str, Any]:
    """Generate a dense target operator and an exact primitive-gate reference."""
    _validate_inputs(rng, difficulty)
    builders: dict[str, Callable[..., tuple[QuantumCircuit, int, np.ndarray, str, str, dict[str, Any], int]]] = {
        "primitive": _gate_primitive,
        "clifford_t": _gate_clifford_t,
        "reversible": _gate_reversible_network,
        "multi_controlled_x": _gate_mcx,
        "ripple_carry_adder": _gate_adder,
        "approximate_qft": _gate_qft,
        "grover_iteration": _gate_grover,
        "phase_estimation": _gate_phase_estimation,
    }
    available = list(builders)
    errors: list[str] = []
    while available:
        family = rng.choice(available)
        try:
            circuit, logical, matrix, family_id, description, metadata, ancillas = builders[family](rng, difficulty)
            task = _base_task(
                rng=rng,
                task_type="gate_synthesis",
                description=(
                    "Synthetisiere die vorgegebene unitäre Operation ausschließlich mit den erlaubten "
                    f"elementaren Gates. Aufgabenfamilie: {description}."
                ),
                logical_num_qubits=logical,
                family_id=family_id,
                difficulty=difficulty,
                input_type="target_operator",
                input_data=_operator_input_from_matrix(matrix, logical),
                ancilla_count=ancillas,
                metadata_extra=metadata,
            )
            return {"task": task, "reference_candidate": _circuit_to_candidate(circuit)}
        except (GenerationError, SimulationResourceError) as exc:
            errors.append(f"{family}: {exc}")
            available.remove(family)
    raise GenerationError("Keine Gate-Synthesis-Familie passt in das aktuelle Ressourcenbudget: " + " | ".join(errors))


# ---------------------------------------------------------------------------
# Circuit-optimization tasks
# ---------------------------------------------------------------------------

def _greedy_edge_coloring(edges: Sequence[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """Partition an edge sequence into disjoint matchings."""
    layers: list[list[tuple[int, int]]] = []
    for edge in edges:
        left, right = edge
        for layer in layers:
            used = {vertex for item in layer for vertex in item}
            if left not in used and right not in used:
                layer.append(edge)
                break
        else:
            layers.append([edge])
    return layers


def _build_phase_graph_optimization(
    rng: random.Random,
    difficulty: str,
    *,
    gate_family: str,
) -> dict[str, Any]:
    """Create a path-phase network with a genuine serial-to-parallel rewrite."""
    n = _sample_resource_feasible_size(
        rng, difficulty, minimum=4, method="operator", simultaneous_objects=3,
    )
    order = list(range(n))
    rng.shuffle(order)
    # Keep path order in the input circuit.  Consecutive interactions share a
    # qubit, creating a serial dependency chain of n-1 entangling operations.
    edges = [tuple(sorted((order[index], order[index + 1]))) for index in range(n - 1)]
    layers = _greedy_edge_coloring(edges)
    scheduled_edges = [edge for layer in layers for edge in layer]

    original = QuantumCircuit(n)
    optimized = QuantumCircuit(n)
    for qubit in range(n):
        original.h(qubit)
        optimized.h(qubit)
    for left, right in edges:
        if gate_family == "cz":
            original.cz(left, right)
        elif gate_family == "controlled_s":
            _append_controlled_phase(original, left, right, math.pi / 2)
        else:
            raise ValueError(f"Unbekannte gate_family: {gate_family}.")
    for left, right in scheduled_edges:
        if gate_family == "cz":
            optimized.cz(left, right)
        else:
            _append_controlled_phase(optimized, left, right, math.pi / 2)

    original_depth = original.depth()
    optimized_depth = optimized.depth()
    if optimized_depth >= original_depth:
        raise GenerationError(
            "Das Scheduling hat keine strikte Tiefenverbesserung erzeugt "
            f"(original={original_depth}, optimiert={optimized_depth})."
        )
    check_simulation_resources(
        n, "operator", safety_factor=GENERATION_SAFETY_FACTOR,
        simultaneous_objects=GENERATION_SIMULTANEOUS_OBJECTS,
    )
    if not Operator(original).equiv(Operator(optimized), atol=1e-9):
        raise GenerationError("Die Umordnung kommutierender Phasengates hat die Operation verändert.")

    family_id = (
        "optimization_graph_state_cz_scheduling"
        if gate_family == "cz"
        else "optimization_controlled_s_phase_scheduling"
    )
    return {
        "original": original,
        "optimized": optimized,
        "logical_num_qubits": n,
        "ancilla_count": 0,
        "family_id": family_id,
        "description": (
            "Optimiere den Pfad-Graphenzustands-Schaltkreis durch Scheduling kommutierender CZ-Gates. "
            "Erhalte die unitäre Operation und reduziere die Tiefe."
            if gate_family == "cz" else
            "Optimiere das kontrollierte-S-Phasennetzwerk durch Scheduling kommutierender Phasenoperationen. "
            "Erhalte die unitäre Operation und reduziere die Tiefe."
        ),
        "metadata": {
            "optimization_family": family_id,
            "graph_topology": "path",
            "graph_edges": [list(edge) for edge in edges],
            "optimized_edge_order": [list(edge) for edge in scheduled_edges],
            "original_depth": original_depth,
            "reference_depth": optimized_depth,
            "original_gate_count": len(original.data),
            "reference_gate_count": len(optimized.data),
            "compiler_refinement_applied": False,
        },
    }


def _cnot_sequence_matrix(num_qubits: int, sequence: Sequence[tuple[int, int]]) -> np.ndarray:
    result = np.eye(num_qubits, dtype=np.uint8)
    for control, target in sequence:
        result[target] ^= result[control]
    return result


def _gaussian_synthesize_cnot_matrix(matrix: np.ndarray) -> list[tuple[int, int]]:
    """Return a CNOT sequence for an invertible binary linear map."""
    current = np.asarray(matrix, dtype=np.uint8).copy()
    if current.ndim != 2 or current.shape[0] != current.shape[1]:
        raise ValueError("Die CNOT-Transformationsmatrix muss quadratisch sein.")
    n = current.shape[0]
    operations: list[tuple[int, int]] = []

    def row_add(control: int, target: int) -> None:
        current[target] ^= current[control]
        operations.append((control, target))

    for column in range(n):
        pivot = next((row for row in range(column, n) if current[row, column]), None)
        if pivot is None:
            raise GenerationError("Die erzeugte CNOT-Abbildung ist nicht invertierbar.")
        if pivot != column:
            row_add(pivot, column)
            row_add(column, pivot)
            row_add(pivot, column)
        for row in range(n):
            if row != column and current[row, column]:
                row_add(column, row)
    if not np.array_equal(current, np.eye(n, dtype=np.uint8)):
        raise GenerationError("Die GF(2)-Elimination hat die Einheitsmatrix nicht erreicht.")
    synthesis = list(reversed(operations))
    if not np.array_equal(_cnot_sequence_matrix(n, synthesis), matrix):
        raise GenerationError("Die CNOT-Resynthese reproduziert die GF(2)-Abbildung nicht.")
    return synthesis


def _build_linear_reversible_optimization(rng: random.Random, difficulty: str) -> dict[str, Any]:
    n = _sample_resource_feasible_size(
        rng, difficulty, minimum=2, method="operator", simultaneous_objects=3,
    )
    original = QuantumCircuit(n)
    linear_map = np.eye(n, dtype=np.uint8)
    layer_count = 0

    # No fixed retry count.  Each iteration extends a meaningful reversible
    # CNOT network.  For a fixed n, GF(2) elimination always returns a finite
    # sequence, while the source network keeps growing until it is strictly
    # longer than that equivalent synthesis.
    while True:
        wires = list(range(n))
        rng.shuffle(wires)
        for index in range(0, len(wires) - 1, 2):
            control, target = wires[index], wires[index + 1]
            if rng.random() < 0.5:
                control, target = target, control
            original.cx(control, target)
            linear_map[target] ^= linear_map[control]
        layer_count += 1
        if np.array_equal(linear_map, np.eye(n, dtype=np.uint8)):
            continue
        synthesis = _gaussian_synthesize_cnot_matrix(linear_map)
        if len(synthesis) < len(original.data):
            break

    optimized = QuantumCircuit(n)
    for control, target in synthesis:
        optimized.cx(control, target)
    if not np.array_equal(_cnot_sequence_matrix(n, synthesis), linear_map):
        raise GenerationError("Die optimierte CNOT-Schaltung hat die lineare Abbildung verändert.")
    if not Operator(original).equiv(Operator(optimized), atol=1e-9):
        raise GenerationError("Die GF(2)-Resynthese ist nicht unitär äquivalent zur Originalschaltung.")

    return {
        "original": original,
        "optimized": optimized,
        "logical_num_qubits": n,
        "ancilla_count": 0,
        "family_id": "optimization_linear_reversible_resynthesis",
        "description": (
            "Optimiere das lineare reversible CNOT-Netzwerk durch Resynthese seiner "
            "invertierbaren GF(2)-Transformationsmatrix. Erhalte exakt dieselbe "
            "Abbildung und reduziere primär die CNOT-Anzahl."
        ),
        "metadata": {
            "optimization_family": "linear_reversible_cnot_resynthesis",
            "linear_map_gf2": linear_map.astype(int).tolist(),
            "source_layers": layer_count,
            "original_gate_count": len(original.data),
            "reference_gate_count": len(optimized.data),
            "original_depth": original.depth(),
            "reference_depth": optimized.depth(),
            "compiler_refinement_applied": False,
        },
    }


def _compiler_refine_if_better(
    original: QuantumCircuit,
    current_best: QuantumCircuit,
    *,
    primary_metric: str,
) -> tuple[QuantumCircuit, bool]:
    """Use Qiskit optimization only when equivalent and strictly better."""
    try:
        compiled = transpile(
            original,
            basis_gates=list(ALLOWED_GATES),
            optimization_level=3,
        )
    except Exception:
        return current_best, False
    if any(item.operation.name.lower() not in ALLOWED_GATES for item in compiled.data):
        return current_best, False
    try:
        if not Operator(original).equiv(Operator(compiled), atol=1e-9):
            return current_best, False
    except Exception:
        return current_best, False
    if primary_metric == "gate_count":
        improved = len(compiled.data) < len(current_best.data)
    else:
        improved = compiled.depth() < current_best.depth()
    return (compiled, True) if improved else (current_best, False)


def _optimization_case_to_result(
    rng: random.Random,
    difficulty: str,
    generated: Mapping[str, Any],
    *,
    primary_metric: str,
    secondary_metric: str | None,
) -> dict[str, Any]:
    original: QuantumCircuit = generated["original"]
    optimized: QuantumCircuit = generated["optimized"]
    logical = int(generated["logical_num_qubits"])
    optimized, compiler_refined = _compiler_refine_if_better(
        original, optimized, primary_metric=primary_metric,
    )
    if primary_metric == "gate_count":
        strictly_better = len(optimized.data) < len(original.data)
    else:
        strictly_better = optimized.depth() < original.depth()
    if not strictly_better:
        raise GenerationError("Der Optimierungsweg hat keine strikte Verbesserung des Primärziels erzeugt.")
    check_simulation_resources(
        max(original.num_qubits, optimized.num_qubits), "operator",
        safety_factor=GENERATION_SAFETY_FACTOR,
        simultaneous_objects=GENERATION_SIMULTANEOUS_OBJECTS + 1,
    )
    if not Operator(original).equiv(Operator(optimized), atol=1e-9):
        raise GenerationError("Die optimierte Referenz ist nicht funktional äquivalent zur Originalschaltung.")

    metadata = dict(generated["metadata"])
    metadata.update({
        "compiler_refinement_applied": bool(
            generated.get("metadata", {}).get("compiler_refinement_applied", False) or compiler_refined
        ),
        "original_gate_count": len(original.data),
        "reference_gate_count": len(optimized.data),
        "original_depth": original.depth(),
        "reference_depth": optimized.depth(),
        "optimization_objective": primary_metric,
    })
    task = _base_task(
        rng=rng,
        task_type="circuit_optimization",
        description=str(generated["description"]),
        logical_num_qubits=logical,
        family_id=str(generated["family_id"]),
        difficulty=difficulty,
        input_type="original_circuit",
        input_data={
            "original_circuit": _circuit_to_candidate(original),
            "optimization_target": {
                "primary_metric": primary_metric,
                "secondary_metric": secondary_metric,
                "require_improvement": True,
            },
        },
        ancilla_count=int(generated.get("ancilla_count", 0)),
        metadata_extra=metadata,
    )
    return {"task": task, "reference_candidate": _circuit_to_candidate(optimized)}


def _build_algorithmic_compiler_optimization(rng: random.Random, difficulty: str) -> dict[str, Any]:
    """Build algorithmic circuits and retain only proven compiler improvements.

    This is deliberately based on genuine QFT, Grover, phase-estimation,
    reversible-arithmetic and Clifford+T circuit families.  The unoptimized
    and optimized versions are two compiler synthesis paths from the same
    algorithmic circuit.  A subtype is skipped if its compiler output does not
    strictly improve either objective; no fabricated identity gates are added.
    """
    subfamilies = [
        "clifford_t",
        "approximate_qft",
        "grover_iteration",
        "phase_estimation",
        "ripple_carry_adder",
    ]
    errors: list[str] = []
    while subfamilies:
        subtype = rng.choice(subfamilies)
        subfamilies.remove(subtype)
        try:
            ancilla_count = 0
            if subtype == "clifford_t":
                logical = _sample_resource_feasible_size(
                    rng, difficulty, minimum=2, method="operator", simultaneous_objects=3,
                )
                base = QuantumCircuit(logical)
                scale = {"easy": 1, "medium": 2, "hard": 3}[difficulty]
                layers = rng.randint(
                    max(1, math.ceil(math.sqrt(logical) * scale)),
                    max(1, math.ceil(math.sqrt(logical) * (scale + 1))),
                )
                _append_random_clifford_t_layers(base, rng, layers)
                family_id = "optimization_algorithmic_clifford_t_compiler"
                algorithm = "layered_clifford_t"
                description = "Compilerbasierte Optimierung eines mehrschichtigen Clifford+T-Algorithmusschaltkreises."
            elif subtype == "approximate_qft":
                logical = _sample_resource_feasible_size(
                    rng, difficulty, minimum=2, method="operator", simultaneous_objects=3,
                )
                base = QuantumCircuit(logical)
                _append_approx_qft(base, list(range(logical)))
                family_id = "optimization_algorithmic_qft_compiler"
                algorithm = "nearest_neighbour_approximate_qft"
                description = "Compilerbasierte Optimierung einer nearest-neighbour-trunkierten QFT."
            elif subtype == "grover_iteration":
                logical = _sample_resource_feasible_size(
                    rng, difficulty, minimum=3, method="operator",
                    physical_qubits=lambda value: value + max(0, value - 3),
                    simultaneous_objects=3,
                )
                ancilla_count = max(0, logical - 3)
                base = QuantumCircuit(logical + ancilla_count)
                logical_wires = list(range(logical))
                ancillas = list(range(logical, logical + ancilla_count))
                marked = rng.randrange(1 << logical)
                _append_grover_iteration(base, logical_wires, marked, ancillas)
                family_id = "optimization_algorithmic_grover_compiler"
                algorithm = "grover_oracle_and_diffuser"
                description = "Compilerbasierte Optimierung einer Grover-Iteration aus Phasenoracle und Diffusor."
            elif subtype == "phase_estimation":
                counting = _sample_resource_feasible_size(
                    rng, difficulty, minimum=2, method="operator",
                    physical_qubits=lambda value: value + 1,
                    simultaneous_objects=3,
                )
                logical = counting + 1
                base = QuantumCircuit(logical)
                _append_phase_estimation(base, list(range(counting)), counting)
                family_id = "optimization_algorithmic_phase_estimation_compiler"
                algorithm = "approximate_phase_estimation"
                description = "Compilerbasierte Optimierung einer approximativen Phasenschätzungsschaltung."
            else:
                width = _sample_resource_feasible_size(
                    rng, difficulty, minimum=1, method="operator",
                    physical_qubits=lambda value: 2 * value + max(0, value - 2),
                    simultaneous_objects=3,
                )
                base, ancilla_count, _ = _build_modular_adder(width, include_operator=False)
                logical = 2 * width
                family_id = "optimization_algorithmic_ripple_carry_adder_compiler"
                algorithm = "reversible_modular_ripple_carry_adder"
                description = "Compilerbasierte Optimierung eines reversiblen modularen Ripple-Carry-Addierers."

            physical = base.num_qubits
            check_simulation_resources(
                physical, "operator",
                safety_factor=GENERATION_SAFETY_FACTOR,
                simultaneous_objects=GENERATION_SIMULTANEOUS_OBJECTS + 1,
            )
            original = transpile(
                base,
                basis_gates=list(ALLOWED_GATES),
                optimization_level=0,
            )
            optimized = transpile(
                base,
                basis_gates=list(ALLOWED_GATES),
                optimization_level=3,
            )
            if any(
                item.operation.name.lower() not in ALLOWED_GATES
                for item in list(original.data) + list(optimized.data)
            ):
                raise GenerationError("Compiler hat ein Gate außerhalb der erlaubten Basis ausgegeben.")
            if not Operator(original).equiv(Operator(optimized), atol=1e-9):
                raise GenerationError("Die beiden Compilerpfade sind nicht unitär äquivalent.")

            original_gate_count = len(original.data)
            optimized_gate_count = len(optimized.data)
            original_depth = original.depth()
            optimized_depth = optimized.depth()
            if optimized_gate_count < original_gate_count:
                primary, secondary = "gate_count", "depth"
            elif optimized_depth < original_depth:
                primary, secondary = "depth", "gate_count"
            else:
                raise GenerationError("Optimization-Level 3 verbessert Gate-Anzahl und Tiefe nicht.")

            return {
                "original": original,
                "optimized": optimized,
                "logical_num_qubits": logical,
                "ancilla_count": ancilla_count,
                "family_id": family_id,
                "description": description,
                "primary_metric": primary,
                "secondary_metric": secondary,
                "metadata": {
                    "optimization_family": "algorithmic_compiler_resynthesis",
                    "algorithmic_subfamily": algorithm,
                    "source_synthesis_method": "qiskit_transpile_optimization_level_0",
                    "optimized_synthesis_method": "qiskit_transpile_optimization_level_3",
                    "original_gate_count": original_gate_count,
                    "reference_gate_count": optimized_gate_count,
                    "original_depth": original_depth,
                    "reference_depth": optimized_depth,
                    "compiler_refinement_applied": True,
                    "ancilla_count": ancilla_count,
                },
            }
        except Exception as exc:
            errors.append(f"{subtype}: {type(exc).__name__}: {exc}")

    raise GenerationError(
        "Keiner der algorithmischen Compilerpfade hat eine verifizierte strikte Verbesserung erzeugt: "
        + " | ".join(errors)
    )


def _algorithmic_compiler_result(
    rng: random.Random, difficulty: str
) -> tuple[dict[str, Any], str, str]:
    generated = _build_algorithmic_compiler_optimization(rng, difficulty)
    return generated, generated["primary_metric"], generated["secondary_metric"]


def generate_circuit_optimization_case(rng: random.Random, difficulty: str) -> dict[str, Any]:
    """Generate realistic optimization tasks from algorithms and synthesis paths."""
    global _circuit_only
    _validate_inputs(rng, difficulty)
    previous, _circuit_only = _circuit_only, True  # no dense target is serialised here
    try:
        return _generate_circuit_optimization(rng, difficulty)
    finally:
        _circuit_only = previous


def _generate_circuit_optimization(rng: random.Random, difficulty: str) -> dict[str, Any]:
    builders: dict[str, Callable[[], tuple[dict[str, Any], str, str]]] = {
        "cz_schedule": lambda: (
            _build_phase_graph_optimization(rng, difficulty, gate_family="cz"), "depth", "gate_count"
        ),
        "controlled_s_schedule": lambda: (
            _build_phase_graph_optimization(rng, difficulty, gate_family="controlled_s"), "depth", "gate_count"
        ),
        "linear_resynthesis": lambda: (
            _build_linear_reversible_optimization(rng, difficulty), "gate_count", "depth"
        ),
        "algorithmic_compiler": lambda: _algorithmic_compiler_result(rng, difficulty),
    }
    available = list(builders)
    errors: list[str] = []
    while available:
        family = rng.choice(available)
        try:
            generated, primary, secondary = builders[family]()
            return _optimization_case_to_result(
                rng,
                difficulty,
                generated,
                primary_metric=primary,
                secondary_metric=secondary,
            )
        except (GenerationError, SimulationResourceError) as exc:
            errors.append(f"{family}: {exc}")
            available.remove(family)
    raise GenerationError(
        "Keine Circuit-Optimization-Familie konnte eine verifizierte Verbesserung erzeugen: "
        + " | ".join(errors)
    )


STATE_PREPARATION_FAMILIES = (
    "product_states",
    "ghz_states",
    "graph_and_cluster_states",
    "layered_clifford_t_states",
    "approximate_qft_fourier_states",
    "grover_search_states",
    "approximate_phase_estimation_states",
    "reversible_addition_superposition",
)
GATE_SYNTHESIS_FAMILIES = (
    "primitive_one_and_two_qubit_gates",
    "layered_clifford_t_networks",
    "toffoli_fredkin_reversible_networks",
    "multi_controlled_x_with_clean_ancillas",
    "ripple_carry_modular_addition",
    "approximate_qft_operations",
    "grover_iterations",
    "approximate_phase_estimation_operations",
)
CIRCUIT_OPTIMIZATION_FAMILIES = (
    "commuting_cz_path_scheduling",
    "commuting_controlled_s_phase_scheduling",
    "gf2_linear_reversible_resynthesis",
    "algorithmic_compiler_resynthesis_for_clifford_t_qft_grover_qpe_arithmetic",
    "qiskit_compiler_refinement_when_strictly_better",
)

TASK_GENERATORS = {
    "state_preparation": generate_state_preparation_case,
    "gate_synthesis": generate_gate_synthesis_case,
    "circuit_optimization": generate_circuit_optimization_case,
}


__all__ = [
    "GENERATOR_VERSION",
    "SCHEMA_VERSION",
    "GENERATION_SAFETY_FACTOR",
    "DIFFICULTIES",
    "ALLOWED_GATES",
    "STATE_PREPARATION_FAMILIES",
    "GATE_SYNTHESIS_FAMILIES",
    "CIRCUIT_OPTIMIZATION_FAMILIES",
    "GenerationError",
    "generate_state_preparation_case",
    "generate_gate_synthesis_case",
    "generate_circuit_optimization_case",
    "TASK_GENERATORS",
]
