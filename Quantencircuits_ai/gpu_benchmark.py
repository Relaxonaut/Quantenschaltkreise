"""Measure unitary construction: Qiskit vs. NumPy vs. torch CPU/GPU.

Read-only use of an installed torch; nothing is installed or changed.
Run inside the ROCm environment to include the GPU column.
"""
from __future__ import annotations

import argparse
import random
import time

import numpy as np
from qiskit.quantum_info import Operator

from circuit_ops import apply_gates, isometry, to_qiskit


def random_gates(n: int, count: int, rng: random.Random):
    names = ("h", "x", "y", "z", "s", "t", "tdg", "cx", "cz")
    return [(g, tuple(rng.sample(range(n), 2 if g in ("cx", "cz") else 1)))
            for g in (rng.choice(names) for _ in range(count))]


def timed(function, repeats: int) -> float:
    function()  # warm-up
    start = time.perf_counter()
    for _ in range(repeats):
        function()
    return (time.perf_counter() - start) / repeats * 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qubits", type=int, nargs="+", default=[3, 5, 7, 9, 11])
    parser.add_argument("--gates", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    try:
        import torch
    except ImportError:
        torch = None
    devices = []
    if torch is not None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])  # ROCm reports as "cuda"
    print(f"Geräte: {devices or 'torch nicht verfügbar'}  ({args.gates} Gates, ms je Unitary)")
    print("n | qiskit | numpy | " + " | ".join(f"torch-{d}" for d in devices))
    for n in args.qubits:
        gates = random_gates(n, args.gates, random.Random(n))
        circuit = to_qiskit(gates, n)
        reference = isometry(gates, n, n)
        row = [timed(lambda: Operator(circuit), args.repeats), timed(lambda: isometry(gates, n, n), args.repeats)]
        for device in devices:
            def run(device=device):
                tensor = torch.eye(1 << n, dtype=torch.complex128, device=device).reshape((2,) * n + (1 << n,))
                apply_gates(tensor, gates, n)
                return tensor.reshape(1 << n, 1 << n).cpu().numpy()  # includes transfer
            assert np.allclose(run(), reference), device
            row.append(timed(run, args.repeats))
        print(f"{n} | " + " | ".join(f"{value:.1f}" for value in row), flush=True)


if __name__ == "__main__":
    main()
