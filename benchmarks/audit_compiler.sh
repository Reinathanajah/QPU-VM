#!/usr/bin/env bash
# Reproducible compiler symbol-table, auto-vectorization, and -fcx-limited-range audit
# backing Section 3.2 of qpu_vm_technical_report.pdf.
set -euo pipefail

CXX="${CXX:-g++}"
TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

cat > "$TMPDIR/sv_only_qft.cpp" << 'EOF'
#include "qpu/algorithms.hpp"
#include <iostream>
int main() {
    auto c = qpu::algo::build_qft_circuit(16, true);
    qpu::Statevector sv(16);
    sv.run(c);
    std::cout << sv.norm_squared() << "\n";
}
EOF

echo "=== [1] Compiler Version ==="
"$CXX" --version | head -n 1

echo ""
echo "=== [2] Auto-Vectorization Diagnostics (strict -std=c++20 -O3) ==="
"$CXX" -std=c++20 -O3 -Iinclude -fopt-info-vec-optimized "$TMPDIR/sv_only_qft.cpp" -o "$TMPDIR/sv_only_qft" 2>&1 | grep -E "statevector\.hpp|vectorized" || true

echo ""
echo "=== [3] Symbol-Table __muldc3 Check (nm -u) ==="
SV_MULDC3="$(nm -u "$TMPDIR/sv_only_qft" | grep -c "__muldc3" || true)"
"$CXX" -std=c++20 -O3 -Iinclude benchmarks/bench_qft.cpp -o "$TMPDIR/bench_strict"
BENCH_MULDC3="$(nm -u "$TMPDIR/bench_strict" | grep -c "__muldc3" || true)"
echo "  Statevector-only QFT __muldc3 references : $SV_MULDC3 (expected 0)"
echo "  bench_qft (with dense std::complex) refs : $BENCH_MULDC3 (expected >= 1)"
if [ "$SV_MULDC3" -ne 0 ]; then
    echo "FAIL: Statevector binary unexpectedly references __muldc3" >&2
    exit 1
fi

echo ""
echo "=== [4] Controlled -fcx-limited-range Ablation (n=10 dense & n=20 Statevector) ==="
"$CXX" -std=c++20 -O3 -fcx-limited-range -Iinclude benchmarks/bench_qft.cpp -o "$TMPDIR/bench_cx"
echo "Strict -O3:"
"$TMPDIR/bench_strict" | grep -E "^(n_qubits|10,|20,)"
echo "-O3 -fcx-limited-range:"
"$TMPDIR/bench_cx" | grep -E "^(n_qubits|10,|20,)"
