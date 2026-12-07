#!/usr/bin/env python3


import math
import statistics
import time
import numpy as np

H_GATE = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)


def apply_1q(psi: np.ndarray, n: int, q: int, gate: np.ndarray) -> np.ndarray:

    tensor = psi.reshape([2] * n)
    axis = n - 1 - q
    tensor = np.tensordot(gate, tensor, axes=([1], [axis]))
    tensor = np.moveaxis(tensor, 0, axis)
    return tensor.reshape(-1)


def apply_cphase(psi: np.ndarray, n: int, c: int, t_q: int, theta: float) -> np.ndarray:

    tensor = psi.reshape([2] * n)
    idx = [slice(None)] * n
    idx[n - 1 - c] = 1
    idx[n - 1 - t_q] = 1
    tensor[tuple(idx)] *= complex(math.cos(theta), math.sin(theta))
    return tensor.reshape(-1)


def apply_swap(psi: np.ndarray, n: int, a: int, b: int) -> np.ndarray:

    tensor = psi.reshape([2] * n)
    return np.swapaxes(tensor, n - 1 - a, n - 1 - b).reshape(-1).copy()


def run_numpy_qft_inplace(psi: np.ndarray, n: int) -> np.ndarray:

    for j in range(n - 1, -1, -1):
        psi = apply_1q(psi, n, j, H_GATE)
        for k in range(j):
            angle = math.pi / float(1 << (j - k))
            psi = apply_cphase(psi, n, k, j, angle)
    for i in range(n // 2):
        psi = apply_swap(psi, n, i, n - 1 - i)
    return psi


def main() -> None:
    print("n_qubits,numpy_mf_time_ms")
    for n in (4, 6, 8, 10, 12, 14, 15, 16, 18, 20):


        psi_buf = np.zeros(1 << n, dtype=np.complex128)
        psi_buf[0] = 1.0
        out = run_numpy_qft_inplace(psi_buf, n)
        assert abs(abs(out[0]) - (1.0 / math.sqrt(1 << n))) < 1e-12

        reps = 15 if n <= 10 else (7 if n <= 16 else 5)
        samples_ms = []
        for _ in range(reps):
            psi_buf.fill(0.0)
            psi_buf[0] = 1.0
            t0 = time.perf_counter()
            out = run_numpy_qft_inplace(psi_buf, n)
            t1 = time.perf_counter()
            samples_ms.append((t1 - t0) * 1000.0)
        median_ms = statistics.median(samples_ms)
        print(f"{n},{median_ms:.4f}")


if __name__ == "__main__":
    main()
