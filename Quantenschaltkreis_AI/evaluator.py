from qiskit import QuantumCircuit
from qiskit.quantum_info import (
    Statevector,
    state_fidelity,
    Operator,
    process_fidelity
)
import numpy as np

from simulator import (
    simulate,
    simulate_noisy_state,
    simulate_noisy_channel
)
from simulation_resources import (
    SimulationResourceError,
    check_simulation_resources,
)

def validate_circuit(
    circuit: object,
    logical_num_qubits: int,
    allowed_gates: tuple | list,
    allow_ancillas: bool = False,
    max_ancilla_qubits: int = 0
) -> list[str]:

    errors = []

    if not isinstance(circuit, QuantumCircuit):
        return ["Candidate is not a QuantumCircuit."]

    if logical_num_qubits < 1:
        raise ValueError("Logical qubit count must be at least 1.")

    if max_ancilla_qubits < 0:
        raise ValueError("Maximum ancilla count cannot be negative.")

    if not allow_ancillas:
        max_ancilla_qubits = 0

    circuit_num_qubits = circuit.num_qubits

    if circuit_num_qubits < logical_num_qubits:
        errors.append(
            f"Expected at least {logical_num_qubits} qubits, "
            f"got {circuit_num_qubits}."
        )

    maximum_qubits = logical_num_qubits + max_ancilla_qubits

    if circuit_num_qubits > maximum_qubits:
        errors.append(
            f"Maximum allowed qubits: {maximum_qubits}, "
            f"got {circuit_num_qubits}."
        )

    if circuit.num_clbits != 0:
        errors.append("Classical bits are not allowed.")

    for instruction in circuit.data:

        name = instruction.operation.name.lower()

        if name not in allowed_gates:
            errors.append(f"Unsupported gate: {name}")

    return errors

def evaluate_efficiency(
    circuit: QuantumCircuit,
    logical_num_qubits: int | None = None
) -> dict:

    if logical_num_qubits is None:
        logical_num_qubits = circuit.num_qubits

    if not 1 <= logical_num_qubits <= circuit.num_qubits:
        raise ValueError("Invalid logical qubit count.")

    gate_counts = circuit.count_ops()

    gate_count = sum(gate_counts.values())

    one_qubit_gate_count = sum(
        instruction.operation.num_qubits == 1
        for instruction in circuit.data
    )

    two_qubit_gate_count = sum(
        instruction.operation.num_qubits == 2
        for instruction in circuit.data
    )

    circuit_depth = circuit.depth()

    return {
        "logical_num_qubits": logical_num_qubits,
        "circuit_num_qubits": circuit.num_qubits,
        "ancilla_count": circuit.num_qubits - logical_num_qubits,
        "gate_count": gate_count,
        "one_qubit_gate_count": one_qubit_gate_count,
        "two_qubit_gate_count": two_qubit_gate_count,
        "circuit_depth": circuit_depth,
        "gate_counts": dict(gate_counts)
    }

def evaluate_isometry_fidelity(
    circuit: QuantumCircuit,
    target_operator: Operator,
    logical_num_qubits: int
) -> float:

    if target_operator.num_qubits != logical_num_qubits:
        raise ValueError(
            "Target operator does not match logical qubit count."
        )

    if circuit.num_qubits < logical_num_qubits:
        raise ValueError(
            "Circuit has fewer qubits than the logical system."
        )
    check_simulation_resources(
        circuit.num_qubits,
        "operator"
    )

    actual_operator = Operator(circuit).data

    logical_dimension = 2 ** logical_num_qubits
    physical_dimension = 2 ** circuit.num_qubits


    candidate_isometry = actual_operator[:, :logical_dimension]


    target_isometry = np.zeros(
        (physical_dimension, logical_dimension),
        dtype=complex
    )

    target_isometry[:logical_dimension, :] = target_operator.data

    overlap = np.trace(
        target_isometry.conj().T @ candidate_isometry
    )

    fidelity = abs(overlap) ** 2 / logical_dimension ** 2

    return float(np.clip(fidelity, 0.0, 1.0))


def compare_circuit_isometries(
    original_circuit: QuantumCircuit,
    optimized_circuit: QuantumCircuit,
    logical_num_qubits: int
) -> dict:

    if original_circuit.num_qubits < logical_num_qubits:
        raise ValueError("Original circuit has too few qubits.")

    if optimized_circuit.num_qubits < logical_num_qubits:
        raise ValueError("Optimized circuit has too few qubits.")

    logical_dimension = 2 ** logical_num_qubits

    check_simulation_resources(
        max(original_circuit.num_qubits, optimized_circuit.num_qubits),
        "operator",
        simultaneous_objects=2
    )

    original_operator = Operator(original_circuit).data
    optimized_operator = Operator(optimized_circuit).data

    original_isometry = original_operator[:, :logical_dimension]
    optimized_isometry = optimized_operator[:, :logical_dimension]


    common_dimension = max(
        original_isometry.shape[0],
        optimized_isometry.shape[0]
    )

    original_padded = np.zeros(
        (common_dimension, logical_dimension),
        dtype=complex
    )

    optimized_padded = np.zeros(
        (common_dimension, logical_dimension),
        dtype=complex
    )

    original_padded[:original_isometry.shape[0], :] = original_isometry
    optimized_padded[:optimized_isometry.shape[0], :] = optimized_isometry


    overlap = np.trace(
        original_padded.conj().T @ optimized_padded
    )

    fidelity = abs(overlap) ** 2 / logical_dimension ** 2


    original_leakage = np.sum(
        np.abs(original_isometry[logical_dimension:, :]) ** 2,
        axis=0
    )

    optimized_leakage = np.sum(
        np.abs(optimized_isometry[logical_dimension:, :]) ** 2,
        axis=0
    )

    original_ancilla_leakage = float(np.max(original_leakage))
    optimized_ancilla_leakage = float(np.max(optimized_leakage))

    return {
        "isometry_fidelity": float(np.clip(fidelity, 0.0, 1.0)),
        "original_ancilla_leakage": original_ancilla_leakage,
        "optimized_ancilla_leakage": optimized_ancilla_leakage,
        "original_ancilla_clean": original_ancilla_leakage <= 1e-10,
        "optimized_ancilla_clean": optimized_ancilla_leakage <= 1e-10
    }
def evaluate_state_preparation_robustness(
    circuit: QuantumCircuit,
    targetvector: Statevector,
    logical_num_qubits: int,
    ideal_fidelity: float,
    p_1q: float,
    p_2q: float
) -> dict:
    try:
        noisy_state = simulate_noisy_state(
            circuit,
            p_1q=p_1q,
            p_2q=p_2q
        )
    except SimulationResourceError as exc:
        return {
            "status": "resource_limit_exceeded",
            "resource_estimate": exc.report
        }

    expected_target_dimension = 2 ** logical_num_qubits

    if targetvector.data.size != expected_target_dimension:
        raise ValueError(
            "Target state dimension does not match logical qubit count."
        )
    expanded_target = np.zeros(
        2 ** logical_num_qubits,
        dtype=complex
    )

    expanded_target[:expected_target_dimension] = targetvector.data

    expanded_target = Statevector(expanded_target)

    noisy_fidelity = float(
        state_fidelity(noisy_state, expanded_target)
    )

    fidelity_drop = ideal_fidelity - noisy_fidelity

    return {
        "status": "completed",
        "p_1q": p_1q,
        "p_2q": p_2q,
        "ideal_fidelity": ideal_fidelity,
        "noisy_fidelity": noisy_fidelity,
        "fidelity_drop": fidelity_drop
    }


def evaluate_gate_synthesis_robustness(
    circuit: QuantumCircuit,
    target_operator: Operator,
    logical_num_qubits: int,
    ideal_fidelity: float,
    p_1q: float,
    p_2q: float
) -> dict:
    if circuit.num_qubits != logical_num_qubits:
        raise ValueError(
            "Noisy channel evaluation currently does not support ancillas."
        )

    try:
        noisy_channel = simulate_noisy_channel(
            circuit,
            p_1q=p_1q,
            p_2q=p_2q
        )
    except SimulationResourceError as exc:
        return {
            "status": "resource_limit_exceeded",
            "resource_estimate": exc.report
        }
    noisy_fidelity = float(process_fidelity(noisy_channel, target_operator))

    fidelity_drop = ideal_fidelity - noisy_fidelity

    return {
        "status": "completed",
        "p_1q": p_1q,
        "p_2q": p_2q,
        "ideal_fidelity": ideal_fidelity,
        "noisy_fidelity": noisy_fidelity,
        "fidelity_drop": fidelity_drop
    }

def evaluate_circuit_optimization_robustness(
    original_circuit: QuantumCircuit,
    optimized_circuit: QuantumCircuit,
    logical_num_qubits: int,
    p_1q: float,
    p_2q: float
) -> dict:
    if original_circuit.num_qubits != optimized_circuit.num_qubits:
        raise ValueError(
            "Circuits are not kompatible"
        )
    elif original_circuit.num_qubits != logical_num_qubits or optimized_circuit.num_qubits != logical_num_qubits:
        raise ValueError(
            "Noisy channel evaluation currently does not support ancillas."
        )

    try:
        comparison = compare_circuit_isometries(
            original_circuit,
            optimized_circuit,
            logical_num_qubits
        )
    except SimulationResourceError as exc:
        return {
            "status": "resource_limit_exceeded",
            "resource_estimate": exc.report
        }

    function_preserved = (
            comparison["isometry_fidelity"] >= 0.999
            and comparison["original_ancilla_clean"]
            and comparison["optimized_ancilla_clean"]
    )

    if not function_preserved:
        return {"status": "function_not_preserved"}
    check_simulation_resources(
        original_circuit.num_qubits,
        "superop",
        simultaneous_objects=2
    )
    original_noisy_channel = simulate_noisy_channel(original_circuit, p_1q=p_1q, p_2q=p_2q)
    optimized_noisy_channel = simulate_noisy_channel(optimized_circuit, p_1q=p_1q, p_2q=p_2q)
    optimized_target_operator = Operator(optimized_circuit)

    target_operator = Operator(original_circuit)

    original_noisy_fidelity = float(
        process_fidelity(original_noisy_channel, target_operator)
    )

    optimized_noisy_fidelity = float(
        process_fidelity(optimized_noisy_channel, target_operator)
    )

    original_ideal_fidelity = process_fidelity(
        target_operator,
        target_operator
    )

    optimized_ideal_fidelity = process_fidelity(
        optimized_target_operator,
        target_operator
    )

    original_fidelity_drop = original_ideal_fidelity - original_noisy_fidelity
    optimized_fidelity_drop = optimized_ideal_fidelity - optimized_noisy_fidelity

    robustness_improvement = (
            original_fidelity_drop - optimized_fidelity_drop
    )

    return {
    "status": "completed",
    "p_1q": p_1q,
    "p_2q": p_2q,
    "original_noisy_fidelity": original_noisy_fidelity,
    "optimized_noisy_fidelity": optimized_noisy_fidelity,
    "original_fidelity_drop": original_fidelity_drop,
    "optimized_fidelity_drop": optimized_fidelity_drop,
    "robustness_improvement": robustness_improvement
}



def evaluate_state_preparation(
    circuit: QuantumCircuit,
    targetvector: Statevector,
    logical_num_qubits: int
) -> dict:

    actualstate = simulate(circuit)

    if actualstate is None or targetvector is None:
        raise ValueError(
            "Actual state or target vector is missing."
        )

    if logical_num_qubits > circuit.num_qubits:
        raise ValueError(
            "Logical qubit count exceeds circuit qubit count."
        )

    expected_target_dimension = 2 ** logical_num_qubits

    if targetvector.data.size != expected_target_dimension:
        raise ValueError(
            "Target state dimension does not match logical qubit count."
        )

    if actualstate.data.size != 2 ** circuit.num_qubits:
        raise ValueError(
            "Simulated state dimension does not match circuit."
        )

    expanded_target = np.zeros(
        2 ** circuit.num_qubits,
        dtype=complex
    )
    expanded_target[:expected_target_dimension] = targetvector.data

    expanded_target = Statevector(expanded_target)
    fidelity = float(
        state_fidelity(actualstate, expanded_target)
    )

    return {
        "task": "state_preparation",
        "functional": fidelity >= 0.999,
        "fidelity": fidelity,
        **evaluate_efficiency(circuit, logical_num_qubits)
    }


def evaluate_circuit_optimization(
    original_circuit: QuantumCircuit,
    optimized_circuit: QuantumCircuit,
    logical_num_qubits: int
) -> dict:

    comparison = compare_circuit_isometries(
        original_circuit,
        optimized_circuit,
        logical_num_qubits
    )

    function_preserved = (
        comparison["isometry_fidelity"] >= 0.999
        and comparison["original_ancilla_clean"]
        and comparison["optimized_ancilla_clean"]
    )

    original_metrics = evaluate_efficiency(
        original_circuit,
        logical_num_qubits
    )

    optimized_metrics = evaluate_efficiency(
        optimized_circuit,
        logical_num_qubits
    )

    gatecountdiff = (
        original_metrics["gate_count"]
        - optimized_metrics["gate_count"]
    )

    depthdiff = (
        original_metrics["circuit_depth"]
        - optimized_metrics["circuit_depth"]
    )

    two_qubit_gate_diff = (
        original_metrics["two_qubit_gate_count"]
        - optimized_metrics["two_qubit_gate_count"]
    )

    return {
        "task": "circuit_optimization",
        "function_preserved": function_preserved,

        **comparison,
        **optimized_metrics,

        "original_gate_count": original_metrics["gate_count"],
        "optimized_gate_count": optimized_metrics["gate_count"],
        "gate_reduction": gatecountdiff,

        "original_two_qubit_gate_count": original_metrics["two_qubit_gate_count"],
        "optimized_two_qubit_gate_count": optimized_metrics["two_qubit_gate_count"],
        "two_qubit_gate_reduction": two_qubit_gate_diff,

        "original_depth": original_metrics["circuit_depth"],
        "optimized_depth": optimized_metrics["circuit_depth"],
        "depth_reduction": depthdiff
    }


def evaluate_gate_synthesis(
    circuit: QuantumCircuit,
    target_operator: Operator,
    logical_num_qubits: int
) -> dict:

    fidelity = evaluate_isometry_fidelity(
        circuit,
        target_operator,
        logical_num_qubits
    )

    functional = fidelity >= 0.999

    return {
        "task": "gate_synthesis",
        "functional": functional,
        "isometry_fidelity": fidelity,
        **evaluate_efficiency(circuit, logical_num_qubits)
    }

def evaluate(
    task: str,
    circuit: QuantumCircuit | None = None,
    *,
    logical_num_qubits: int,
    allow_ancillas: bool = False,
    max_ancilla_qubits: int = 0,
    allowed_gates: tuple | list,
    target_state: Statevector | None = None,
    target_operator: Operator | None = None,
    original_circuit: QuantumCircuit | None = None,
    benchmark_id: str | None = None,
    noise_profile: dict | None = None
) -> dict:

    if task not in (
        "state_preparation",
        "gate_synthesis",
        "circuit_optimization"
    ):
        raise ValueError(f"Unbekannter Aufgabentyp: {task}")

    if task == "state_preparation" and target_state is None:
        raise ValueError("Ein Zielzustand muss angegeben werden.")

    if task == "gate_synthesis" and target_operator is None:
        raise ValueError("Eine Zieloperation muss angegeben werden.")

    if task == "circuit_optimization" and original_circuit is None:
        raise ValueError("Eine Originalschaltung muss mitgegeben werden.")

    errors = validate_circuit(
        circuit,
        logical_num_qubits,
        allowed_gates,
        allow_ancillas,
        max_ancilla_qubits
    )

    if errors:
        return {
            "benchmark_id": benchmark_id,
            "task": task,
            "valid": False,
            "functional": False,
            "num_qubits": (
                circuit.num_qubits
                if isinstance(circuit, QuantumCircuit)
                else None
            ),
            "errors": errors
        }

    if task == "state_preparation":

        result = evaluate_state_preparation(
            circuit,
            target_state,
            logical_num_qubits
        )

    elif task == "gate_synthesis":

        result = evaluate_gate_synthesis(
            circuit,
            target_operator,
            logical_num_qubits
        )

    else:
        result = evaluate_circuit_optimization(
            original_circuit,
            circuit,
            logical_num_qubits
        )
    if noise_profile is not None:

        required_keys = {"p_1q", "p_2q"}
        missing_keys = required_keys - noise_profile.keys()

        if missing_keys:
            raise ValueError(
                f"Noise profile is missing: {missing_keys}"
            )

        functional = result.get(
            "functional",
            result.get("function_preserved", False)
        )

        if not functional:

            result["robustness"] = {
                "status": "not_functional",
                "noise_profile_id": noise_profile.get("profile_id")
            }

        elif task == "state_preparation":

            robustness = evaluate_state_preparation_robustness(
                circuit,
                target_state,
                logical_num_qubits,
                ideal_fidelity=result["fidelity"],
                p_1q=noise_profile["p_1q"],
                p_2q=noise_profile["p_2q"]
            )

            robustness["noise_profile_id"] = noise_profile.get("profile_id")
            result["robustness"] = robustness

        elif task == "gate_synthesis":

            if circuit.num_qubits != logical_num_qubits:

                result["robustness"] = {
                    "status": "not_supported_ancillas",
                    "noise_profile_id": noise_profile.get("profile_id")
                }

            else:

                robustness = evaluate_gate_synthesis_robustness(
                    circuit,
                    target_operator,
                    logical_num_qubits,
                    ideal_fidelity=result["isometry_fidelity"],
                    p_1q=noise_profile["p_1q"],
                    p_2q=noise_profile["p_2q"]
                )

                robustness["noise_profile_id"] = noise_profile.get("profile_id")
                result["robustness"] = robustness


        elif task == "circuit_optimization":

            if (

                    original_circuit.num_qubits != logical_num_qubits

                    or circuit.num_qubits != logical_num_qubits

            ):

                result["robustness"] = {

                    "status": "not_supported_ancillas",

                    "noise_profile_id": noise_profile.get("profile_id")

                }


            else:

                robustness = evaluate_circuit_optimization_robustness(

                    original_circuit,

                    circuit,

                    logical_num_qubits,

                    p_1q=noise_profile["p_1q"],

                    p_2q=noise_profile["p_2q"]

                )

                robustness["noise_profile_id"] = noise_profile.get("profile_id")

                result["robustness"] = robustness

    result["benchmark_id"] = benchmark_id
    result["valid"] = True
    result["errors"] = []

    return result