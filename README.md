<div align="center">
  <img src="docs/figures/qpu_vm_logo.png" width="440" alt="qpu-vm Quantum, C++, and Python Logo" />

  # qpu-vm

  Header-Only C++20 Quantum Virtual Machine and Verification Suite (v2.3.0)
</div>

> [!IMPORTANT]
> **Full Technical Paper (PDF):** Read **[`qpu_vm_technical_report.pdf`](qpu_vm_technical_report.pdf)** for complete mathematical derivations, compiler assembly diagnostics, benchmark tables, PGFPlots figures, and verification results.

`qpu-vm` is a header-only, zero-dependency C++20 quantum virtual machine, open-system Kraus noise engine, IBM native-basis transpiler, and automated verification suite.

## System Architecture

![qpu-vm architecture schematic](docs/figures/fig_architecture.png)

*Figure 1 (Report Section 1, Fig. 1): Six decoupled C++20 headers under `include/qpu/` feed the CLI/REPL and benchmark executables, verified by the property/sanitizer suite, NumPy differential fuzzer, and empirical mutation harness.*

## Technical Stack

### Simulation and Compilation Core

- Language: Header-only ISO C++20 (`include/qpu/`) with zero third-party runtime dependencies
- Pure-State Engine: Branchless $\mathcal{O}(2^n)$ stride kernels (`statevector.hpp`), explicit scalar real/imaginary arithmetic (`0` calls to `__muldc3`, 16-byte SSE2 auto-vectorization under strict `-O3`), `std::span` access, and dense/sparse shot sampling
- Open-System Engine: Local $2\times 2$ Kraus CPTP contractions (`density_matrix.hpp`, $n \le 8$), cancellation-free `std::expm1` thermal $T_1/T_2$ relaxation, and Pauli/Qiskit depolarizing channels
- Hardware Transpiler: IBM `{Rz, SX, X, CNOT}` basis synthesis, greedy BFS SWAP routing, and two-metric error budgeting (`transpiler.hpp`)
- Protocols and QEC: Haar-averaged thermal teleportation, Deutsch-Jozsa, Grover, QFT, QPE/Shor, BB84 (`algorithms.hpp`), and 3-qubit bit-flip syndrome recovery (`qec.hpp`)

### Verification and Benchmarking Layer

- C++20 Property & Sanitizer Suite: 16 entropy-seeded property, analytic, boundary, and metamorphic groups executed under strict `-O3` and `ASan/UBSan` (`tests/live_property_suite.cpp`)
- Differential Fuzzer: Cross-implementation matrix-free NumPy oracle over persistent `./build/qpu_vm --live` stdin/stdout (`tests/live_fuzz_oracle.py`)
- Mutation Suite: 33 single-line fault injections across all six headers (`tests/run_mutation_suite.py`, 32/32 non-equivalent faults killed)

## Empirical Benchmarks

Measured on AMD Ryzen AI 7 350, Ubuntu 26.04 LTS (WSL2), GCC 15.2.0 (`-std=c++20 -O3`), and NumPy 2.3.5.

| Area | Measured Result (v2.3.0) | Report Reference |
| :--- | :--- | :--- |
| **QFT Scaling ($n=10$)** | `0.0422 ms` matrix-free vs. `226.6481 ms` dense C++20 (`5,376.0x` faster) | Section 5.1, Table 3, Fig. 2 |
| **QFT Scaling ($n=20$)** | `202.3115 ms` (`16.0000 MiB` RAM) vs. `472.8328 ms` matrix-free NumPy (`2.34x` faster) | Section 5.1, Table 3, Fig. 2 & 3 |
| **Complex Arithmetic** | Explicit real/imag loops emit `0` calls to `__muldc3` and SSE2 vectorization under strict `-O3` | Section 3.2 |
| **Thermal Relaxation** | Scale-invariant `std::expm1` Kraus relaxation holds max analytic $T_1/T_2$ error to `2.22e-16` | Section 3.3 |
| **Teleportation Coherence** | Profile B ($T_1=150, T_2=120\,\mu\text{s}$) sustains $\bar{F} > 2/3$ up to `142.07 us` (`28.41 km` lossless fiber) | Section 5.2, Table 4, Fig. 4 |
| **4Q QFT Transpilation** | Heavy-Hex 7Q cuts Linear Chain routing overhead from `10` to `5` SWAPs ($P_{\text{gate}}: 0.7862 \to 0.8475$) | Section 4, Table 2 |
| **Verification & Mutation** | `16/16` C++20 groups pass under `-O3` and `ASan/UBSan`; `100` NumPy-fuzzed circuits; `32/32` non-equivalent mutants killed | Section 6, Tables 5 & 6 |

![QFT runtime scaling across matrix-free C++20, NumPy tensor, and dense Kronecker baselines](docs/figures/chart_qft_runtime.png)

*Figure 2 (Report Section 5.1, Fig. 2): Median QFT runtime from $n=4$ to $n=20$ qubits on identical hardware. Memory footprint comparison appears in Report Fig. 3 (`docs/figures/chart_qft_memory.png`).*

![Haar-averaged teleportation fidelity under thermal decoherence](docs/figures/chart_teleportation_budget.png)

*Figure 3 (Report Section 5.2, Fig. 4): Haar-averaged teleportation fidelity $\bar{F}(t)$ across three superconducting $(T_1, T_2)$ profiles against the classical $2/3$ bound and $0.50$ no-signaling asymptote.*

![Grover amplitude amplification and overcooking oscillation on 6 qubits](docs/figures/chart_grover_overcooking.png)

*Figure 4 (Report Section 5.3, Fig. 5): Grover search on $n=6$ ($N=64$) peaking at $k_{\mathrm{opt}}=6$ ($P=0.9966$) and collapsing to $P=7.1\times 10^{-5}$ at $k=12$.*

## Local Build and Verification

### Prerequisites

- C++20 compiler (`g++`, `clang++`, or MSVC)
- `cmake` or `make`
- Python 3 with `numpy` (for differential fuzzing)

### Build, Test, Sanitize, and Reproduce

```bash
git clone https://github.com/Reinathanajah/QPU-VM.git
cd QPU-VM

# CMake build and CTest
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure

# Makefile targets
make all
make test
make sanitize
make mutate
make audit-asm
make data

# Interactive strict-parsed VM REPL
./build/qpu_vm --live
```

## Notes and Limitations

`qpu-vm` is a single-threaded C++20 reference implementation rather than a multi-threaded or GPU-accelerated simulator such as Qiskit Aer, QuEST, or Qulacs. Transpiler routing uses an identity initial layout with greedy BFS rather than bidirectional lookahead (SABRE); Shor/QPE uses an exact modular-multiplication permutation oracle ($N=15,21$); open-system noise models single-qubit zero-temperature $T_1/T_2$ without two-qubit gate or readout assignment errors. See Section 1 and Section 7.2 of [`qpu_vm_technical_report.pdf`](qpu_vm_technical_report.pdf) for full details.

## License

MIT ([`LICENSE`](LICENSE)).
