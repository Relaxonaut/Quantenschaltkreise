# Änderungen in `evaluator.py`

Die aktuelle lokale `evaluator.py` wurde nicht überschrieben. Die folgenden Änderungen sind für deine aktuelle Version vorgesehen.

## 1. Import ergänzen

Bei den Imports ergänzen:

```python
from simulation_resources import (
    SimulationResourceError,
    check_simulation_resources,
)
```

## 2. `evaluate_isometry_fidelity()` absichern

Direkt vor:

```python
actual_operator = Operator(circuit).data
```

einfügen:

```python
check_simulation_resources(
    circuit.num_qubits,
    "operator"
)
```

## 3. `compare_circuit_isometries()` absichern

Direkt vor den beiden `Operator(...)`-Aufrufen einfügen:

```python
check_simulation_resources(
    max(original_circuit.num_qubits, optimized_circuit.num_qubits),
    "operator",
    simultaneous_objects=2
)
```

## 4. `evaluate_state_preparation_robustness()` absichern

Den Aufruf von `simulate_noisy_state()` in einen `try`-Block setzen:

```python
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
```

## 5. `evaluate_gate_synthesis_robustness()` absichern

Den Aufruf von `simulate_noisy_channel()` in einen `try`-Block setzen:

```python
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
```

## 6. `evaluate_circuit_optimization_robustness()` absichern

Den Aufruf von `compare_circuit_isometries()` in einen `try`-Block setzen:

```python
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
```

Nachdem `function_preserved` erfolgreich geprüft wurde und unmittelbar vor den beiden `simulate_noisy_channel()`-Aufrufen einfügen:

```python
check_simulation_resources(
    original_circuit.num_qubits,
    "superop",
    simultaneous_objects=2
)
```

Die beiden Kanal-Simulationen ebenfalls in einen `try`-Block setzen und bei `SimulationResourceError` dieselbe strukturierte Rückgabe verwenden. Der Check mit `simultaneous_objects=2` berücksichtigt, dass beide Kanäle gleichzeitig im Speicher bleiben.

## 7. Verhalten von `evaluate()`

Eine Ressourcenüberschreitung während der idealen Bewertung wird weitergereicht. `training_interface.py` fängt `SimulationResourceError` ab und gibt `evaluation_status="resource_limit_exceeded"` inklusive Schätzung zurück.

Eine Ressourcenüberschreitung nur während der zusätzlichen Robustheitsbewertung wird von der jeweiligen Robustheitsfunktion als `robustness.status="resource_limit_exceeded"` zurückgegeben. Dadurch bleiben die zuvor ermittelten idealen Kennzahlen erhalten.

Für Circuit Optimization soll der Robustheitszweig Ancilla-Fälle explizit markieren, statt die Funktion mit `ValueError` aufzurufen:

```python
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
```

Das ist keine globale Qubit-Grenze. Die ideale Bewertung mit Ancillas bleibt möglich, sofern die jeweilige Bewertungsmethode innerhalb des Ressourcenbudgets liegt. Nur die derzeitige exakte Robustheitsbewertung von Gate Synthesis und Circuit Optimization unterstützt Ancillas noch nicht.

## 8. Bereits abgesicherte Pfade

Keine zusätzliche Prüfung ist an diesen Stellen erforderlich:

- `simulate()` prüft vor der Statevector-Berechnung.
- `simulate_noisy_state()` prüft vor der Dichtematrix-Berechnung.
- `simulate_noisy_channel()` prüft vor der SuperOp-Berechnung.
- `evaluate_state_preparation()` verwendet `simulate()`.
- `evaluate_state_preparation_robustness()` verwendet `simulate_noisy_state()`.
- `evaluate_gate_synthesis_robustness()` verwendet `simulate_noisy_channel()`.
- `evaluate_circuit_optimization()` verwendet `compare_circuit_isometries()`.
