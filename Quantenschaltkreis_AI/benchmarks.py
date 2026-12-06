"""Benchmark catalog for modular quantum-circuit generation and optimization.

Version 0.4

The module separates:
- public task specifications, which may be shown to the LLM;
- private evaluation data, which must remain with the evaluator;
- future/unrealistic catalog entries, which are planning targets and are not
  returned by the default executable benchmark set.

The executable benchmark set only contains unitary tasks supported by the
current evaluator design. Measurement-based protocols are catalogued but
explicitly deferred.
"""

from __future__ import annotations

from copy import deepcopy
from math import sqrt
from typing import Any, Iterable

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector


BENCHMARK_VERSION = "0.4"
FUNCTIONALITY_THRESHOLD = 0.999

ALLOWED_GATES = (
    "h", "x", "y", "z", "s", "t", "tdg", "cx", "cz"
)

STATUS_SANITY = "sanity"
STATUS_CORE = "core"
STATUS_STRETCH = "stretch"
STATUS_FUTURE = "future_extension"
STATUS_UNREALISTIC = "unrealistic_current_scope"

DEFAULT_RUN_STATUSES = (STATUS_SANITY, STATUS_CORE, STATUS_STRETCH)
ALL_STATUSES = DEFAULT_RUN_STATUSES + (STATUS_FUTURE, STATUS_UNREALISTIC)

BASIS_ORDER = (
    "Qiskit little-endian convention: q0 is the least-significant bit. "
    "Basis index k represents |q[n-1]...q1 q0> with integer value k."
)

ANCILLA_CONTRACT = {
    "placement": "Ancilla qubits follow the logical qubits: q[n] ... q[m-1].",
    "initial_state": "All ancilla qubits start in |0>.",
    "final_state": "For unitary building blocks, all clean ancillas must return to |0>.",
    "dirty_ancillas": False,
}


def _complex_pair(value: complex) -> list[float]:
    value = complex(value)
    real = 0.0 if abs(value.real) < 1e-12 else float(value.real)
    imag = 0.0 if abs(value.imag) < 1e-12 else float(value.imag)
    return [real, imag]


def _serialize_statevector(state: Statevector) -> list[list[float]]:
    return [_complex_pair(amplitude) for amplitude in state.data]


def _serialize_operator(operator: Operator) -> list[list[list[float]]]:
    return [
        [_complex_pair(operator.data[row, col]) for col in range(operator.data.shape[1])]
        for row in range(operator.data.shape[0])
    ]


def _serialize_circuit(circuit: QuantumCircuit) -> dict[str, Any]:
    gates = []

    for instruction in circuit.data:
        name = instruction.operation.name.lower()
        if name not in ALLOWED_GATES:
            raise ValueError(
                f"Public input circuit contains unsupported gate '{name}'."
            )

        qubits = [circuit.find_bit(qubit).index for qubit in instruction.qubits]
        gates.append({"gate": name, "qubits": qubits})

    return {
        "circuit_num_qubits": circuit.num_qubits,
        "gates": gates,
    }


def _base_public(
    *,
    benchmark_id: str,
    family: str,
    title: str,
    task: str,
    status: str,
    difficulty: str,
    logical_num_qubits: int,
    description: str,
    allow_ancillas: bool = True,
    max_ancilla_qubits: int = 2,
    benchmark_role: str = "main_evaluation",
    realism: str = "realistic_small_scale",
    evaluator_support: str = "unitary_v0.4",
    optimization_objectives: Iterable[str] = (),
    composition_role: str = "unitary_building_block",
    count_in_main_results: bool = True,
    notes: Iterable[str] = (),
) -> dict[str, Any]:
    return {
        "id": benchmark_id,
        "title": title,
        "family": family,
        "task": task,
        "status": status,
        "difficulty": difficulty,
        "benchmark_role": benchmark_role,
        "realism": realism,
        "evaluator_support": evaluator_support,
        "count_in_main_results": count_in_main_results,
        "description": description,
        "logical_num_qubits": logical_num_qubits,
        "allow_ancillas": allow_ancillas,
        "max_ancilla_qubits": max_ancilla_qubits if allow_ancillas else 0,
        "allowed_gates": list(ALLOWED_GATES),
        "functional_threshold": FUNCTIONALITY_THRESHOLD,
        "basis_order": BASIS_ORDER,
        "ancilla_contract": deepcopy(ANCILLA_CONTRACT),
        "optimization_objectives": list(optimization_objectives),
        "composition": {
            "role": composition_role,
            "composable": task in ("gate_synthesis", "circuit_optimization"),
            "requires_clean_ancillas": allow_ancillas,
            "interface_note": (
                "Logical qubits occupy q0..q[n-1]. Optional clean ancillas are "
                "appended after the logical register and must be returned to |0>."
            ),
        },
        "notes": list(notes),
    }


def _make_ghz_reference(num_qubits: int) -> QuantumCircuit:
    circuit = QuantumCircuit(num_qubits)
    circuit.h(0)
    for qubit in range(num_qubits - 1):
        circuit.cx(qubit, qubit + 1)
    return circuit


def _make_ghz_state(num_qubits: int) -> Statevector:
    amplitudes = np.zeros(2**num_qubits, dtype=complex)
    amplitudes[0] = 1 / sqrt(2)
    amplitudes[-1] = 1 / sqrt(2)
    return Statevector(amplitudes)


def _make_cluster_reference(num_qubits: int) -> QuantumCircuit:
    circuit = QuantumCircuit(num_qubits)
    for qubit in range(num_qubits):
        circuit.h(qubit)
    for qubit in range(num_qubits - 1):
        circuit.cz(qubit, qubit + 1)
    return circuit


def _append_toffoli_decomposition(
    circuit: QuantumCircuit,
    control_a: int,
    control_b: int,
    target: int,
) -> None:
    """Append an exact 15-gate Clifford+T Toffoli decomposition."""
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


def _make_toffoli_reference() -> QuantumCircuit:
    circuit = QuantumCircuit(3)
    _append_toffoli_decomposition(circuit, 0, 1, 2)
    return circuit


def _make_toffoli_target_operator() -> Operator:
    target_circuit = QuantumCircuit(3)
    target_circuit.ccx(0, 1, 2)
    return Operator(target_circuit)


def _make_toffoli_optimization_input() -> QuantumCircuit:
    circuit = QuantumCircuit(3)

    circuit.h(0)
    circuit.h(0)
    circuit.x(1)
    circuit.x(1)

    _append_toffoli_decomposition(circuit, 0, 1, 2)

    circuit.s(2)
    circuit.s(2)
    circuit.z(2)

    for _ in range(8):
        circuit.t(1)

    circuit.cx(0, 1)
    circuit.cx(0, 1)
    return circuit


def _make_entangling_layer_optimization_input() -> QuantumCircuit:
    circuit = QuantumCircuit(4)

    circuit.h(0)
    circuit.h(2)
    circuit.cx(0, 1)
    circuit.cx(1, 2)
    circuit.cz(2, 3)
    circuit.t(0)
    circuit.s(3)

    circuit.x(3)
    circuit.x(3)
    circuit.cz(0, 2)
    circuit.cz(0, 2)
    circuit.h(1)
    circuit.x(1)
    circuit.h(1)
    circuit.z(1)
    circuit.h(3)
    circuit.cx(2, 3)
    circuit.h(3)
    circuit.cz(2, 3)
    circuit.s(2)
    circuit.s(2)
    circuit.z(2)

    for _ in range(8):
        circuit.t(1)

    circuit.cx(0, 1)
    circuit.cx(0, 1)
    return circuit


def _make_qft_operator(num_qubits: int) -> Operator:
    dimension = 2**num_qubits
    indices = np.arange(dimension)
    matrix = np.exp(
        2j * np.pi * np.outer(indices, indices) / dimension
    ) / sqrt(dimension)
    return Operator(matrix)


def _make_grover_diffuser_operator(num_qubits: int) -> Operator:
    dimension = 2**num_qubits
    uniform_state = np.ones(dimension, dtype=complex) / sqrt(dimension)
    matrix = 2 * np.outer(uniform_state, uniform_state.conj()) - np.eye(
        dimension, dtype=complex
    )
    return Operator(matrix)


def _make_multi_controlled_z_operator(num_qubits: int) -> Operator:
    matrix = np.eye(2**num_qubits, dtype=complex)
    matrix[-1, -1] = -1
    return Operator(matrix)


def _make_fredkin_reference() -> QuantumCircuit:
    circuit = QuantumCircuit(3)
    circuit.cx(1, 2)
    _append_toffoli_decomposition(circuit, 0, 2, 1)
    circuit.cx(1, 2)
    return circuit


def _make_full_adder_reference() -> QuantumCircuit:
    """Reversible 4-qubit in-place full-adder block.

    q0=a, q1=b, q2=cin (overwritten by sum), q3=carry accumulator.
    q3 is XORed with majority(a,b,cin), so the map is reversible for all
    16 basis inputs, not only for q3=0.
    """
    circuit = QuantumCircuit(4)
    _append_toffoli_decomposition(circuit, 0, 1, 3)
    _append_toffoli_decomposition(circuit, 0, 2, 3)
    _append_toffoli_decomposition(circuit, 1, 2, 3)
    circuit.cx(0, 2)
    circuit.cx(1, 2)
    return circuit


def _full_adder_truth_table() -> list[dict[str, str]]:
    table = []
    for index in range(16):
        bits = [(index >> qubit) & 1 for qubit in range(4)]
        a, b, cin, carry_acc = bits
        carry = (a & b) ^ (a & cin) ^ (b & cin)
        output = [
            a,
            b,
            a ^ b ^ cin,
            carry_acc ^ carry,
        ]
        input_label = "".join(str(bits[q]) for q in (3, 2, 1, 0))
        output_label = "".join(str(output[q]) for q in (3, 2, 1, 0))
        table.append({"input_q3q2q1q0": input_label, "output_q3q2q1q0": output_label})
    return table


def _toffoli_truth_table() -> list[dict[str, str]]:
    table = []
    for index in range(8):
        bits = [(index >> qubit) & 1 for qubit in range(3)]
        output = bits.copy()
        if bits[0] == 1 and bits[1] == 1:
            output[2] ^= 1
        table.append({
            "input_q2q1q0": "".join(str(bits[q]) for q in (2, 1, 0)),
            "output_q2q1q0": "".join(str(output[q]) for q in (2, 1, 0)),
        })
    return table


def _fredkin_truth_table() -> list[dict[str, str]]:
    table = []
    for index in range(8):
        bits = [(index >> qubit) & 1 for qubit in range(3)]
        output = bits.copy()
        if bits[0] == 1:
            output[1], output[2] = output[2], output[1]
        table.append({
            "input_q2q1q0": "".join(str(bits[q]) for q in (2, 1, 0)),
            "output_q2q1q0": "".join(str(output[q]) for q in (2, 1, 0)),
        })
    return table


def _add_state_benchmark(
    entries: list[dict[str, Any]],
    *,
    benchmark_id: str,
    family: str,
    title: str,
    num_qubits: int,
    target_state: Statevector,
    reference_circuit: QuantumCircuit,
    status: str,
    difficulty: str,
    description: str,
    benchmark_role: str,
    realism: str,
    notes: Iterable[str] = (),
    count_in_main_results: bool = True,
) -> None:
    public = _base_public(
        benchmark_id=benchmark_id,
        family=family,
        title=title,
        task="state_preparation",
        status=status,
        difficulty=difficulty,
        logical_num_qubits=num_qubits,
        description=description,
        allow_ancillas=True,
        max_ancilla_qubits=2,
        benchmark_role=benchmark_role,
        realism=realism,
        optimization_objectives=("fidelity", "gate_count", "two_qubit_gate_count", "circuit_depth"),
        composition_role="state_preparation_block",
        count_in_main_results=count_in_main_results,
        notes=notes,
    )
    public["target_state"] = _serialize_statevector(target_state)
    entries.append({
        "public": public,
        "evaluation": {
            "task": "state_preparation",
            "target_state": target_state,
            "reference_circuit": reference_circuit,
        },
    })


def _add_gate_benchmark(
    entries: list[dict[str, Any]],
    *,
    benchmark_id: str,
    family: str,
    title: str,
    logical_num_qubits: int,
    target_operator: Operator,
    reference_circuit: QuantumCircuit | None = None,
    status: str,
    difficulty: str,
    description: str,
    benchmark_role: str,
    realism: str,
    truth_table: list[dict[str, str]] | None = None,
    notes: Iterable[str] = (),
    max_ancilla_qubits: int = 2,
) -> None:
    public = _base_public(
        benchmark_id=benchmark_id,
        family=family,
        title=title,
        task="gate_synthesis",
        status=status,
        difficulty=difficulty,
        logical_num_qubits=logical_num_qubits,
        description=description,
        allow_ancillas=True,
        max_ancilla_qubits=max_ancilla_qubits,
        benchmark_role=benchmark_role,
        realism=realism,
        optimization_objectives=("process_fidelity", "gate_count", "two_qubit_gate_count", "circuit_depth", "ancilla_count"),
        composition_role="unitary_operation_block",
        notes=notes,
    )
    public["target_operator_matrix"] = _serialize_operator(target_operator)
    if truth_table is not None:
        public["target_truth_table"] = truth_table
    evaluation = {
        "task": "gate_synthesis",
        "target_operator": target_operator,
    }
    if reference_circuit is not None:
        evaluation["reference_circuit"] = reference_circuit
    entries.append({"public": public, "evaluation": evaluation})


def _add_optimization_benchmark(
    entries: list[dict[str, Any]],
    *,
    benchmark_id: str,
    family: str,
    title: str,
    logical_num_qubits: int,
    original_circuit: QuantumCircuit,
    status: str,
    difficulty: str,
    description: str,
    benchmark_role: str,
    realism: str,
    max_ancilla_qubits: int = 2,
    notes: Iterable[str] = (),
) -> None:
    public = _base_public(
        benchmark_id=benchmark_id,
        family=family,
        title=title,
        task="circuit_optimization",
        status=status,
        difficulty=difficulty,
        logical_num_qubits=logical_num_qubits,
        description=description,
        allow_ancillas=True,
        max_ancilla_qubits=max_ancilla_qubits,
        benchmark_role=benchmark_role,
        realism=realism,
        optimization_objectives=("function_preservation", "gate_count", "two_qubit_gate_count", "circuit_depth", "ancilla_count"),
        composition_role="optimizable_unitary_block",
        notes=notes,
    )
    public["input_circuit"] = _serialize_circuit(original_circuit)
    entries.append({
        "public": public,
        "evaluation": {
            "task": "circuit_optimization",
            "original_circuit": original_circuit,
            "original_operator": Operator(original_circuit),
        },
    })


def _add_future_catalog_entry(
    entries: list[dict[str, Any]],
    *,
    benchmark_id: str,
    family: str,
    title: str,
    task: str,
    estimated_circuit_qubits: int,
    difficulty: str,
    description: str,
    realism: str,
    required_capabilities: Iterable[str],
    reason_deferred: str,
    notes: Iterable[str] = (),
) -> None:
    public = {
        "id": benchmark_id,
        "title": title,
        "family": family,
        "task": task,
        "status": STATUS_FUTURE,
        "difficulty": difficulty,
        "benchmark_role": "future_extension",
        "realism": realism,
        "evaluator_support": "not_supported_by_current_unitary_evaluator",
        "count_in_main_results": False,
        "description": description,
        "estimated_circuit_qubits": estimated_circuit_qubits,
        "required_capabilities": list(required_capabilities),
        "reason_deferred": reason_deferred,
        "notes": list(notes),
    }
    entries.append({"public": public, "evaluation": None})


def _add_unrealistic_catalog_entry(
    entries: list[dict[str, Any]],
    *,
    benchmark_id: str,
    family: str,
    title: str,
    estimated_circuit_qubits: int,
    difficulty: str,
    description: str,
    reason_unrealistic: str,
    required_capabilities: Iterable[str],
) -> None:
    public = {
        "id": benchmark_id,
        "title": title,
        "family": family,
        "task": "large_scale_composition",
        "status": STATUS_UNREALISTIC,
        "difficulty": difficulty,
        "benchmark_role": "scope_boundary_only",
        "realism": "unrealistic_for_current_project_scope",
        "evaluator_support": "not_supported",
        "count_in_main_results": False,
        "description": description,
        "estimated_circuit_qubits": estimated_circuit_qubits,
        "required_capabilities": list(required_capabilities),
        "reason_unrealistic": reason_unrealistic,
    }
    entries.append({"public": public, "evaluation": None})


def _build_registry() -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    # Sanity benchmarks: useful for regression tests, not main research results.
    for num_qubits, status in ((2, STATUS_SANITY), (3, STATUS_SANITY)):
        reference = _make_ghz_reference(num_qubits)
        _add_state_benchmark(
            entries,
            benchmark_id=f"ghz_state_{num_qubits}q_sanity",
            family="ghz_state",
            title=f"GHZ state preparation ({num_qubits} qubits)",
            num_qubits=num_qubits,
            target_state=_make_ghz_state(num_qubits),
            reference_circuit=reference,
            status=status,
            difficulty="introductory",
            description=(
                f"Prepare the {num_qubits}-qubit GHZ state "
                "(|0...0> + |1...1>)/sqrt(2) from the all-zero input state. "
                "The supplied target state is the task; do not copy a reference circuit."
            ),
            benchmark_role="sanity_check_only",
            realism="realistic_but_too_simple_for_main_results",
            count_in_main_results=False,
            notes=("Use only to verify the evaluator and data pipeline.",),
        )

    # Core state-preparation blocks.
    for num_qubits in (4, 5):
        reference = _make_ghz_reference(num_qubits)
        _add_state_benchmark(
            entries,
            benchmark_id=f"ghz_state_{num_qubits}q",
            family="ghz_state",
            title=f"GHZ state preparation ({num_qubits} qubits)",
            num_qubits=num_qubits,
            target_state=_make_ghz_state(num_qubits),
            reference_circuit=reference,
            status=STATUS_CORE,
            difficulty="intermediate" if num_qubits == 4 else "intermediate_plus",
            description=(
                f"Prepare the {num_qubits}-qubit GHZ state "
                "(|0...0> + |1...1>)/sqrt(2) from |0>^n. "
                "Find a circuit with the allowed gate set. Optional clean ancillas may be used."
            ),
            benchmark_role="main_evaluation",
            realism="realistic",
            notes=(
                "A useful scaling family: compare circuit structure as the number of logical qubits grows.",
                "Do not count the 2- and 3-qubit sanity variants as main research results.",
            ),
        )

    # Graph-state block: a reusable entanglement pattern.
    for num_qubits in (4, 5):
        reference = _make_cluster_reference(num_qubits)
        target_state = Statevector.from_instruction(reference)
        _add_state_benchmark(
            entries,
            benchmark_id=f"linear_cluster_state_{num_qubits}q",
            family="graph_state",
            title=f"Linear cluster state ({num_qubits} qubits)",
            num_qubits=num_qubits,
            target_state=target_state,
            reference_circuit=reference,
            status=STATUS_CORE,
            difficulty="intermediate_plus",
            description=(
                f"Prepare the {num_qubits}-qubit linear cluster state. Start with |0>^n, "
                "apply a Hadamard to every logical qubit, then entangle nearest neighbours "
                "with CZ operations. The exact target state is supplied. Find a circuit "
                "using the allowed gate set; optional clean ancillas are allowed."
            ),
            benchmark_role="main_evaluation",
            realism="realistic",
            notes=(
                "This is a graph-state building block and is useful for testing different entanglement layouts.",
                "The reference preparation circuit is private; only the target state is public.",
            ),
        )

    # Gate synthesis: Toffoli.
    toffoli_reference = _make_toffoli_reference()
    toffoli_target = _make_toffoli_target_operator()
    _add_gate_benchmark(
        entries,
        benchmark_id="toffoli_synthesis_3q",
        family="reversible_logic",
        title="Toffoli / CCNOT operation",
        logical_num_qubits=3,
        target_operator=toffoli_target,
        reference_circuit=toffoli_reference,
        status=STATUS_CORE,
        difficulty="intermediate_plus",
        description=(
            "Synthesize a Toffoli operation on three logical qubits. q0 and q1 are controls; "
            "q2 is the target. The target maps |a,b,c> to |a,b,c XOR (a AND b)>. "
            "Use only the allowed one- and two-qubit gates. Optional clean ancillas are allowed."
        ),
        benchmark_role="main_evaluation",
        realism="realistic",
        truth_table=_toffoli_truth_table(),
        notes=(
            "The known ancilla-free Clifford+T reference uses 6 CX, 7 T/Tdg and 2 H gates.",
            "Do not expose the reference decomposition to the LLM.",
        ),
    )

    # Gate synthesis: Fredkin / controlled-SWAP, useful as a sub-block for a SWAP test.
    fredkin_reference = _make_fredkin_reference()
    _add_gate_benchmark(
        entries,
        benchmark_id="fredkin_synthesis_3q",
        family="controlled_permutation",
        title="Fredkin / controlled-SWAP operation",
        logical_num_qubits=3,
        target_operator=Operator(fredkin_reference),
        reference_circuit=fredkin_reference,
        status=STATUS_STRETCH,
        difficulty="advanced",
        description=(
            "Synthesize a controlled-SWAP (Fredkin) operation. q0 is the control; "
            "q1 and q2 are swapped if and only if q0=1. Preserve the full unitary, "
            "including relative phases. Use only the allowed gate set; clean ancillas may be used."
        ),
        benchmark_role="secondary_evaluation",
        realism="ambitious_but_feasible_small_scale",
        truth_table=_fredkin_truth_table(),
        notes=(
            "This is a useful reusable sub-block for a later SWAP-test protocol.",
            "The measurement part of the SWAP test is not part of this unitary benchmark.",
        ),
    )

    # Gate synthesis: QFT 3 and 4 qubits.
    for num_qubits, status, difficulty in (
        (3, STATUS_CORE, "advanced"),
        (4, STATUS_STRETCH, "very_advanced"),
    ):
        qft_operator = _make_qft_operator(num_qubits)
        _add_gate_benchmark(
            entries,
            benchmark_id=f"qft_synthesis_{num_qubits}q",
            family="quantum_fourier_transform",
            title=f"Quantum Fourier Transform ({num_qubits} qubits)",
            logical_num_qubits=num_qubits,
            target_operator=qft_operator,
            reference_circuit=None,
            status=status,
            difficulty=difficulty,
            description=(
                f"Synthesize the {num_qubits}-qubit Quantum Fourier Transform. For basis index "
                f"x in {{0,...,{2**num_qubits - 1}}}, the target maps |x> to "
                f"(1/sqrt({2**num_qubits})) * sum_y exp(2*pi*i*x*y/{2**num_qubits}) |y>. "
                "Use the supplied target matrix, the stated Qiskit basis ordering and only the "
                "allowed gate set. Optional clean ancillas may be used."
            ),
            benchmark_role="main_evaluation" if status == STATUS_CORE else "stretch_evaluation",
            realism="challenging_but_reasonable" if num_qubits == 3 else "ambitious_but_feasible_small_scale",
            notes=(
                "The standard QFT structure contains Hadamard gates, controlled phases and bit-reversal swaps.",
                "The benchmark measures the complete unitary; do not omit output bit reversal unless the task is explicitly changed.",
            ),
        )

    # Gate synthesis: Grover diffusion operators.
    for num_qubits, status, difficulty in (
        (2, STATUS_CORE, "intermediate"),
        (3, STATUS_CORE, "advanced"),
        (4, STATUS_STRETCH, "very_advanced"),
    ):
        diffuser = _make_grover_diffuser_operator(num_qubits)
        _add_gate_benchmark(
            entries,
            benchmark_id=f"grover_diffuser_{num_qubits}q",
            family="amplitude_amplification",
            title=f"Grover diffuser ({num_qubits} qubits)",
            logical_num_qubits=num_qubits,
            target_operator=diffuser,
            reference_circuit=None,
            status=status,
            difficulty=difficulty,
            description=(
                f"Synthesize the {num_qubits}-qubit Grover diffusion operator "
                "D = 2|s><s| - I, where |s> is the uniform superposition over all "
                f"{2**num_qubits} computational basis states. Match the complete operator "
                "up to global phase. Use only the allowed gate set; clean ancillas may be used."
            ),
            benchmark_role="main_evaluation" if status == STATUS_CORE else "stretch_evaluation",
            realism="realistic" if num_qubits <= 3 else "ambitious_but_feasible_small_scale",
            notes=(
                "This is a reusable block in Grover search and amplitude amplification.",
                "The diffuser is tested as an isolated unitary block, not as a full Grover algorithm.",
            ),
        )

    # A reversible one-bit full-adder block on four logical qubits.
    adder_reference = _make_full_adder_reference()
    _add_gate_benchmark(
        entries,
        benchmark_id="reversible_full_adder_4q",
        family="reversible_arithmetic",
        title="Reversible one-bit full-adder block (4 qubits)",
        logical_num_qubits=4,
        target_operator=Operator(adder_reference),
        reference_circuit=adder_reference,
        status=STATUS_STRETCH,
        difficulty="very_advanced",
        description=(
            "Synthesize the following reversible four-qubit arithmetic block. q0=a and q1=b "
            "are preserved. q2 initially contains carry-in cin and is overwritten with "
            "sum = a XOR b XOR cin. q3 is a carry accumulator and is updated as "
            "q3' = q3 XOR majority(a,b,cin), where majority(a,b,cin) = "
            "(a AND b) XOR (a AND cin) XOR (b AND cin). This defines a bijection on all "
            "16 computational basis inputs. Match the supplied target operator exactly up to "
            "global phase, using only the allowed gate set. Optional clean scratch ancillas are allowed."
        ),
        benchmark_role="stretch_evaluation",
        realism="ambitious_but_feasible_small_scale",
        truth_table=_full_adder_truth_table(),
        notes=(
            "This is a reversible in-place primitive, not an irreversible classical full-adder truth table.",
            "q3 is an accumulator: for q3=0 it receives the carry-out; for arbitrary q3 it is XORed with carry-out.",
            "Larger ripple-carry structures can be composed from reversible arithmetic blocks.",
        ),
    )

    # Multi-controlled Z as a larger but still unitary building block.
    mcz_operator = _make_multi_controlled_z_operator(4)
    _add_gate_benchmark(
        entries,
        benchmark_id="multi_controlled_z_4q",
        family="multi_controlled_phase",
        title="Four-qubit multi-controlled-Z",
        logical_num_qubits=4,
        target_operator=mcz_operator,
        reference_circuit=None,
        status=STATUS_STRETCH,
        difficulty="very_advanced",
        description=(
            "Synthesize a four-qubit multi-controlled-Z operation. It leaves every "
            "computational basis state unchanged except |1111>, whose amplitude is "
            "multiplied by -1. Match the full unitary up to global phase. Use only the "
            "allowed gate set and optional clean ancillas."
        ),
        benchmark_role="stretch_evaluation",
        realism="ambitious_but_feasible_small_scale",
        notes=(
            "This is a useful component for multi-controlled phase oracles and generalized Grover diffusers.",
        ),
    )

    # Optimization: a deliberately redundant four-qubit entangling layer.
    entangling_input = _make_entangling_layer_optimization_input()
    _add_optimization_benchmark(
        entries,
        benchmark_id="entangling_layer_optimization_4q",
        family="variational_entangling_layer",
        title="Four-qubit entangling layer optimization",
        logical_num_qubits=4,
        original_circuit=entangling_input,
        status=STATUS_CORE,
        difficulty="intermediate_plus",
        description=(
            "Optimize the supplied four-qubit entangling-layer circuit. Preserve its complete "
            "unitary up to global phase. Reduce gate count and/or circuit depth. You may "
            "reorder commuting operations, cancel identities and use up to the allowed number "
            "of clean ancillas. Do not change the logical operation."
        ),
        benchmark_role="main_evaluation",
        realism="realistic",
        notes=(
            "The input deliberately contains both adjacent inverse/cancellation patterns and less local identity sequences.",
            "There is no public optimized reference circuit; the evaluator checks equivalence to the original input.",
        ),
    )

    # Optimization: a Toffoli block with redundant identities interleaved.
    toffoli_optimization_input = _make_toffoli_optimization_input()
    _add_optimization_benchmark(
        entries,
        benchmark_id="toffoli_block_optimization_3q",
        family="reversible_logic",
        title="Toffoli building-block optimization",
        logical_num_qubits=3,
        original_circuit=toffoli_optimization_input,
        status=STATUS_CORE,
        difficulty="advanced",
        description=(
            "Optimize the supplied three-qubit reversible block. It is functionally a Toffoli "
            "operation but contains deliberately redundant gate sequences. Preserve the full "
            "unitary up to global phase while reducing gate count and/or depth. Use only the "
            "allowed gate set and optional clean ancillas."
        ),
        benchmark_role="main_evaluation",
        realism="realistic",
        notes=(
            "The task supplies only the input circuit. No optimized reference is supplied.",
            "The evaluator compares the candidate against the original input operation.",
        ),
    )

    # Future protocol tasks: intentionally not returned by the default executable set.
    _add_future_catalog_entry(
        entries,
        benchmark_id="swap_test_3q",
        family="state_overlap_estimation",
        title="SWAP test (two one-qubit states, 3 qubits)",
        task="measurement_protocol",
        estimated_circuit_qubits=3,
        difficulty="advanced",
        description=(
            "Build a SWAP-test protocol with one control/ancilla qubit and two one-qubit "
            "state registers. The circuit uses Hadamard, controlled-SWAP and a final "
            "measurement to estimate the overlap of the two states."
        ),
        realism="realistic_after_measurement_extension",
        required_capabilities=("controlled_swap_decomposition", "measurement", "shot_sampling", "classical_result_processing"),
        reason_deferred=(
            "The current evaluator handles unitary state/operator comparisons only and does not "
            "score measurement distributions or shot-based estimates."
        ),
        notes=(
            "The controlled-SWAP unitary can first be benchmarked separately as fredkin_synthesis_3q.",
            "For two general n-qubit state registers the SWAP test uses 2n+1 qubits."
        ),
    )

    _add_future_catalog_entry(
        entries,
        benchmark_id="bit_flip_syndrome_5q",
        family="quantum_error_correction",
        title="Three-qubit bit-flip repetition-code syndrome extraction",
        task="measurement_protocol",
        estimated_circuit_qubits=5,
        difficulty="advanced",
        description=(
            "Construct a syndrome-extraction round for the three-qubit bit-flip repetition "
            "code using three data qubits and two ancillas. Extract the two parity checks and "
            "make the syndrome available for a later recovery decision."
        ),
        realism="realistic_after_measurement_and_noise_extension",
        required_capabilities=("ancilla_measurement", "classical_registers", "syndrome_processing", "noise_models"),
        reason_deferred=(
            "The current evaluator prohibits measurements and classical registers and cannot "
            "score syndrome distributions or recovery performance."
        ),
    )

    _add_future_catalog_entry(
        entries,
        benchmark_id="phase_flip_syndrome_5q",
        family="quantum_error_correction",
        title="Three-qubit phase-flip repetition-code syndrome extraction",
        task="measurement_protocol",
        estimated_circuit_qubits=5,
        difficulty="advanced",
        description=(
            "Construct a phase-flip repetition-code syndrome-extraction round using three data "
            "qubits and two ancillas. Evaluate syndrome information and recovery performance "
            "under controlled phase-flip noise."
        ),
        realism="realistic_after_measurement_and_noise_extension",
        required_capabilities=("ancilla_measurement", "classical_registers", "syndrome_processing", "noise_models"),
        reason_deferred=(
            "Requires measurement-aware and noise-aware evaluation, which is not part of the current evaluator."
        ),
    )

    _add_future_catalog_entry(
        entries,
        benchmark_id="magic_state_distillation_15_to_1",
        family="fault_tolerant_quantum_computing",
        title="15-to-1 magic-state distillation",
        task="noisy_protocol",
        estimated_circuit_qubits=15,
        difficulty="research_level",
        description=(
            "Model a 15-to-1 magic-state distillation block that consumes 15 noisy input "
            "magic states and produces one higher-quality output state, with syndrome handling "
            "and acceptance/correction logic."
        ),
        realism="long_term_research_challenge_not_current_core",
        required_capabilities=("density_matrix_or_channel_simulation", "noise_models", "syndrome_handling", "postselection_or_coherent_feedback"),
        reason_deferred=(
            "The current evaluator uses ideal pure-state/unitary evaluation. Distillation needs "
            "noisy state inputs and protocol-level acceptance or correction evaluation. "
            "Measurement-free coherent variants exist, but they still require a substantially "
            "richer protocol and noise evaluator."
        ),
        notes=("15 qubits alone are not the reason for deferral; the main missing pieces are noise and protocol semantics.",),
    )

    # Explicit scope-boundary tasks: included in the catalog, never in active evaluation.
    _add_unrealistic_catalog_entry(
        entries,
        benchmark_id="surface_code_patch_1000q",
        family="fault_tolerant_quantum_computing",
        title="Full surface-code patch with approximately 1,000 qubits",
        estimated_circuit_qubits=1000,
        difficulty="out_of_scope",
        description=(
            "Generate and evaluate a complete large surface-code patch with repeated syndrome "
            "extraction, connectivity constraints, decoding and repeated noisy cycles."
        ),
        reason_unrealistic=(
            "This exceeds the present project's model, simulator and evaluation scope. Full "
            "statevector storage grows exponentially with qubit count; the task also requires "
            "hardware connectivity, noise and decoder integration."
        ),
        required_capabilities=("large_scale_sparse_or_tensor_network_simulation", "hardware_topology", "repeated_noise_cycles", "decoder"),
    )

    _add_unrealistic_catalog_entry(
        entries,
        benchmark_id="shor_full_algorithm_500q",
        family="quantum_factoring",
        title="End-to-end Shor algorithm at several hundred qubits",
        estimated_circuit_qubits=500,
        difficulty="out_of_scope",
        description=(
            "Generate, optimize and fully simulate an end-to-end Shor factoring circuit at "
            "a scale of several hundred logical and/or physical qubits."
        ),
        reason_unrealistic=(
            "The task is far beyond the current project's direct-generation and exact simulation "
            "resources. It combines many algorithmic modules and needs fault-tolerant resource "
            "estimation or specialized simulators rather than the current statevector evaluator."
        ),
        required_capabilities=("large_scale_modular_arithmetic", "fault_tolerant_compilation", "resource_estimation", "specialized_simulation"),
    )

    _add_unrealistic_catalog_entry(
        entries,
        benchmark_id="large_algorithm_1000q_end_to_end",
        family="large_scale_quantum_algorithm",
        title="End-to-end 1,000-qubit quantum algorithm generation",
        estimated_circuit_qubits=1000,
        difficulty="out_of_scope",
        description=(
            "Have one LLM call generate a complete 1,000-qubit algorithm circuit and have the "
            "current evaluator verify the complete statevector evolution."
        ),
        reason_unrealistic=(
            "The statevector dimension would be 2^1000. This is not a realistic target for the "
            "current local exact-simulation approach. The modular project instead evaluates "
            "small reusable blocks and their composition at manageable scales."
        ),
        required_capabilities=("hierarchical_circuit_generation", "large_scale_simulation", "modular_verification"),
    )

    return entries


def get_benchmark_catalog() -> list[dict[str, Any]]:
    """Return metadata for all tasks, including future and unrealistic scope targets."""
    return [deepcopy(item["public"]) for item in _build_registry()]


def get_public_benchmarks(
    statuses: Iterable[str] | None = DEFAULT_RUN_STATUSES,
) -> list[dict[str, Any]]:
    """Return LLM-visible tasks for selected statuses.

    By default, only sanity/core/stretch tasks supported by the current unitary
    evaluator are returned. Pass statuses=None to inspect every catalog entry;
    future and unrealistic entries must not be sent to a normal training/eval run.
    """
    selected = None if statuses is None else set(statuses)
    result = []
    for item in _build_registry():
        if selected is None or item["public"]["status"] in selected:
            result.append(deepcopy(item["public"]))
    return result


def get_evaluation_data(
    statuses: Iterable[str] | None = DEFAULT_RUN_STATUSES,
) -> dict[str, dict[str, Any]]:
    """Return private Qiskit reference objects for executable benchmarks only."""
    selected = None if statuses is None else set(statuses)
    result: dict[str, dict[str, Any]] = {}
    for item in _build_registry():
        public = item["public"]
        if selected is not None and public["status"] not in selected:
            continue
        if item["evaluation"] is not None:
            result[public["id"]] = deepcopy(item["evaluation"])
    return result


def get_benchmarks() -> list[dict[str, Any]]:
    """Compatibility alias: returns only the default executable public tasks."""
    return get_public_benchmarks()


def get_benchmark_status_summary() -> dict[str, int]:
    """Return the number of entries in each catalog status."""
    summary = {status: 0 for status in ALL_STATUSES}
    for item in _build_registry():
        summary[item["public"]["status"]] += 1
    return summary


def get_benchmark_ids(statuses: Iterable[str] | None = DEFAULT_RUN_STATUSES) -> list[str]:
    return [item["id"] for item in get_public_benchmarks(statuses=statuses)]
