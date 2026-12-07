#!/usr/bin/env python3
"""Reproducible empirical mutation-testing harness for qpu-vm.

Injects 33 distinct single-line faults (32 non-equivalent faults across all 6 header modules
plus 1 explicitly labeled global-phase equivalent Pauli-Y negation) into temporary copies of
the repository, compiles and runs `tests/live_property_suite.cpp`, records whether
each mutant is KILLED_ASSERT, KILLED_CRASH, or SURVIVED, and optionally exports
`data/mutation_report.csv`.

Usage:
    python3 tests/run_mutation_suite.py [--export-csv]
"""

import concurrent.futures
import csv
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Each entry: (id, module, category, description, rel_path, old_snippet, new_snippet, is_equivalent)
MUTANTS = [
    # --- Statevector kernels and guards (9 mutants) ---
    ("sv_1q_sign", "statevector.hpp", "1Q kernel", "Flip sign in 1Q real output term",
     "include/qpu/statevector.hpp",
     "(u00r * a0r - u00i * a0i) + (u01r * a1r - u01i * a1i),",
     "(u00r * a0r + u00i * a0i) + (u01r * a1r - u01i * a1i),", False),
    ("sv_x_noop", "statevector.hpp", "1Q kernel", "Omit apply_x swap",
     "include/qpu/statevector.hpp",
     "std::swap_ranges(p0, p0 + step, p0 + step);",
     "(void)p0; (void)step;", False),
    ("sv_z_noop", "statevector.hpp", "1Q kernel", "Omit apply_z phase flip",
     "include/qpu/statevector.hpp",
     "std::transform(p1, p1 + step, p1, std::negate<>{});",
     "(void)p1; (void)step;", False),
    ("sv_cnot_mask", "statevector.hpp", "2Q kernel", "CNOT swaps wrong mask offset (omits control)",
     "include/qpu/statevector.hpp",
     "Complex* p0 = amps_.data() + base + c_mask;",
     "Complex* p0 = amps_.data() + base;", False),
    ("sv_cz_noop", "statevector.hpp", "2Q kernel", "CZ omits phase negation",
     "include/qpu/statevector.hpp",
     "std::transform(p, p + len, p, std::negate<>{});",
     "(void)p; (void)len;", False),
    ("sv_cphase_conj", "statevector.hpp", "2Q kernel", "CPhase uses conjugate phase (-theta)",
     "include/qpu/statevector.hpp",
     "const double pi = std::sin(theta);",
     "const double pi = -std::sin(theta);", False),
    ("sv_toffoli_noop", "statevector.hpp", "3Q kernel", "Toffoli replaced with identity (no-op)",
     "include/qpu/statevector.hpp",
     "std::swap_ranges(p0, p0 + step0, p0 + t_mask);",
     "(void)p0; (void)step0; (void)t_mask;", False),
    ("sv_measure_norm", "statevector.hpp", "Measurement", "measure_qubit normalizes by 1/p instead of 1/sqrt(p)",
     "include/qpu/statevector.hpp",
     "const double inv_norm = (p_out > 0.0) ? (1.0 / std::sqrt(p_out)) : 0.0;",
     "const double inv_norm = (p_out > 0.0) ? (1.0 / p_out) : 0.0;", False),
    ("sv_bitval_guard", "statevector.hpp", "Boundary", "Disable invalid bit_val guard in probability_of_qubit",
     "include/qpu/statevector.hpp",
     "if (bit_val != 0 && bit_val != 1) {",
     "if (false && bit_val != 0 && bit_val != 1) {", False),

    # --- Density matrix and open-system noise (7 mutants) ---
    ("dm_t1_exp", "density_matrix.hpp", "Thermal", "Wrong T1 amplitude decay exponent (-t/T1 vs -t/2T1)",
     "include/qpu/density_matrix.hpp",
     "const double s1 = std::exp(-0.5 * duration / t1);",
     "const double s1 = std::exp(-1.0 * duration / t1);", False),
    ("dm_tphi_skip", "density_matrix.hpp", "Thermal", "Disable pure dephasing channel (T_phi)",
     "include/qpu/density_matrix.hpp",
     "if (x_phi > 0.0) {",
     "if (false && x_phi > 0.0) {", False),
    ("dm_t2_bound", "density_matrix.hpp", "Invariant", "Disable T2 <= 2*T1 physicality guard",
     "include/qpu/density_matrix.hpp",
     "if (t2 > 2.0 * t1 * (1.0 + 1e-12)) {",
     "if (false && t2 > 2.0 * t1 * (1.0 + 1e-12)) {", False),
    ("dm_depol_scale", "density_matrix.hpp", "Depolarizing", "Wrong Qiskit-lambda to Pauli-p factor (0.50 vs 0.75)",
     "include/qpu/density_matrix.hpp",
     "return depolarizing_pauli_p(0.75 * lambda);",
     "return depolarizing_pauli_p(0.50 * lambda);", False),
    ("dm_bitflip_axis", "density_matrix.hpp", "Noise factory", "Swap Pauli X for Z inside bit_flip channel",
     "include/qpu/density_matrix.hpp",
     "scale_mat(std::sqrt(p), gates::X())};",
     "scale_mat(std::sqrt(p), gates::Z())};", False),
    ("dm_cnot_cols", "density_matrix.hpp", "2Q noise", "Disable DensityMatrix::apply_cnot column swap",
     "include/qpu/density_matrix.hpp",
     "std::swap_ranges(row + c_base, row + c_base + len, row + c_base + t_mask);",
     "(void)row; (void)c_base; (void)len;", False),
    ("dm_empty_kraus", "density_matrix.hpp", "Boundary", "Disable empty Kraus channel guard in apply_kraus",
     "include/qpu/density_matrix.hpp",
     "if (ops.empty()) throw std::invalid_argument(\"Kraus channel must contain at least one operator.\");",
     "if (false && ops.empty()) throw std::invalid_argument(\"Kraus channel must contain at least one operator.\");", False),

    # --- Transpiler and routing (5 mutants) ---
    ("tr_h_angle", "transpiler.hpp", "Synthesis", "Wrong H decomposition Rz angle (pi/4 vs pi/2)",
     "include/qpu/transpiler.hpp",
     "out.rz(pq, kPi * 0.5);\n                    out.sx(pq);\n                    out.rz(pq, kPi * 0.5);",
     "out.rz(pq, kPi * 0.25);\n                    out.sx(pq);\n                    out.rz(pq, kPi * 0.5);", False),
    ("tr_cphase_sign", "transpiler.hpp", "Synthesis", "Wrong CPhase CNOT decomposition sign (+angle/2 vs -angle/2)",
     "include/qpu/transpiler.hpp",
     "out.rz(pt, -op.angle * 0.5);",
     "out.rz(pt, op.angle * 0.5);", False),
    ("tr_swap_2cnot", "transpiler.hpp", "Routing", "Emit only 2 CNOTs instead of 3 for routed SWAP",
     "include/qpu/transpiler.hpp",
     "out.cnot(p_a, p_b);\n            out.cnot(p_b, p_a);\n            out.cnot(p_a, p_b);",
     "out.cnot(p_a, p_b);\n            out.cnot(p_b, p_a);", False),
    ("tr_lost_l2p", "transpiler.hpp", "Routing", "Forget to update logical-to-physical map after SWAP",
     "include/qpu/transpiler.hpp",
     "l2p[la] = p_b;\n            l2p[lb] = p_a;",
     "(void)la; (void)lb;", False),
    ("tr_budget_1q", "transpiler.hpp", "Budget", "Use single_qubit_gates instead of two_qubit_gates in error budget",
     "include/qpu/transpiler.hpp",
     "b.prob_error_free = std::pow(1.0 - p_2q, static_cast<double>(metrics.two_qubit_gates));",
     "b.prob_error_free = std::pow(1.0 - p_2q, static_cast<double>(metrics.single_qubit_gates));", False),

    # --- Algorithms, QEC, and Gate Algebra (11 non-equivalent + 1 equivalent) ---
    ("algo_qft_sign", "algorithms.hpp", "QFT", "Flip QFT controlled-phase sign",
     "include/qpu/algorithms.hpp",
     "const double angle = std::ldexp(kPi, -static_cast<int>(j - k));",
     "const double angle = -std::ldexp(kPi, -static_cast<int>(j - k));", False),
    ("algo_teleport_ff", "algorithms.hpp", "Teleport", "Wrong teleportation feed-forward (Z instead of X on m1==1)",
     "include/qpu/algorithms.hpp",
     "if (m1 == 1) corr = gates::matmul(gates::X(), corr);",
     "if (m1 == 1) corr = gates::matmul(gates::Z(), corr);", False),
    ("algo_grover_oracle", "algorithms.hpp", "Grover", "Omit Grover oracle phase inversion",
     "include/qpu/algorithms.hpp",
     "amps[target] = -amps[target];",
     "amps[target] = amps[target];", False),
    ("algo_modpow_sq", "algorithms.hpp", "Shor/QPE", "Corrupt modular exponentiation squaring step",
     "include/qpu/algorithms.hpp",
     "base = mul_mod(base, base, mod);",
     "base = mul_mod(base, 2, mod);", False),
    ("algo_shor_halfpow", "algorithms.hpp", "Shor/Post", "Compute a^r instead of a^(r/2) in shor_postprocess",
     "include/qpu/algorithms.hpp",
     "const std::uint64_t half_pow = mod_pow(a, r / 2, N);",
     "const std::uint64_t half_pow = mod_pow(a, r, N);", False),
    ("algo_grover_oob", "algorithms.hpp", "Boundary", "Disable Grover out-of-bounds target index guard",
     "include/qpu/algorithms.hpp",
     "if (target >= N) {\n        throw std::out_of_range(\"Grover target index must be strictly less than 2^n.\");\n    }",
     "if (false && target >= N) {\n        throw std::out_of_range(\"Grover target index must be strictly less than 2^n.\");\n    }", False),
    ("algo_tele_t2_guard", "algorithms.hpp", "Boundary", "Disable teleportation T2 <= 2*T1 guard at zero delay",
     "include/qpu/algorithms.hpp",
     "if (t2 > 2.0 * t1 * (1.0 + 1e-12)) {\n        throw std::invalid_argument(\"Physical bound violated: T2 cannot exceed 2 * T1.\");\n    }",
     "if (false && t2 > 2.0 * t1 * (1.0 + 1e-12)) {\n        throw std::invalid_argument(\"Physical bound violated: T2 cannot exceed 2 * T1.\");\n    }", False),
    ("qec_syndrome_swap", "qec.hpp", "QEC", "Swap syndrome diagnosis for qubit 0 and qubit 2",
     "include/qpu/qec.hpp",
     "if (z0z1 == -1 && z1z2 == +1)      diagnosed = 0;",
     "if (z0z1 == -1 && z1z2 == +1)      diagnosed = 2;", False),
    ("qec_parity_cnot", "qec.hpp", "QEC", "Omit Z0*Z1 parity ancilla CNOT from data qubit 1",
     "include/qpu/qec.hpp",
     "sv.apply_cnot(0, 3);\n    sv.apply_cnot(1, 3);",
     "sv.apply_cnot(0, 3);", False),
    ("types_rx_sign", "types.hpp", "Gate algebra", "Flip Rx rotation angle sign (+s vs -s)",
     "include/qpu/types.hpp",
     "return {{{Complex{c, 0.0}, Complex{0.0, -s}},\n             {Complex{0.0, -s}, Complex{c, 0.0}}}};",
     "return {{{Complex{c, 0.0}, Complex{0.0, s}},\n             {Complex{0.0, s}, Complex{c, 0.0}}}};", False),
    ("types_finite_guard", "types.hpp", "Boundary", "Disable finite-angle NaN/Inf guard in check_finite_angle",
     "include/qpu/types.hpp",
     "if (!std::isfinite(theta)) {",
     "if (false && !std::isfinite(theta)) {", False),
    ("types_pauli_y_phase", "types.hpp", "Equivalent", "Global phase on Pauli Y (Y -> -Y; physically equivalent)",
     "include/qpu/types.hpp",
     "return {{{Complex{0.0, 0.0}, Complex{0.0, -1.0}},\n             {Complex{0.0, 1.0}, Complex{0.0, 0.0}}}};",
     "return {{{Complex{0.0, 0.0}, Complex{0.0, 1.0}},\n             {Complex{0.0, -1.0}, Complex{0.0, 0.0}}}};", True),
]


def resolve_compiler() -> str:
    env_cxx = os.environ.get("CXX")
    if env_cxx and shutil.which(env_cxx):
        return env_cxx
    for cand in ("g++", "clang++"):
        if shutil.which(cand):
            return cand
    raise RuntimeError("No C++20 compiler (g++ or clang++) found on PATH.")


def evaluate_mutant(
    td_path: pathlib.Path,
    cxx: str,
    flags: list[str],
    exe_ext: str,
    mutant: tuple,
) -> tuple:
    mid, mod, cat, desc, rel_f, old_s, new_s, is_eq = mutant
    work = td_path / mid
    shutil.copytree(ROOT / "include", work / "include")
    (work / "tests").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "tests" / "live_property_suite.cpp", work / "tests" / "live_property_suite.cpp")

    fpath = work / rel_f
    txt = fpath.read_text(encoding="utf-8")
    if old_s not in txt:
        raise RuntimeError(f"Mutation anchor not found for {mid} in {rel_f}")
    fpath.write_text(txt.replace(old_s, new_s, 1), encoding="utf-8")

    bin_out = work / f"mut_suite{exe_ext}"
    comp = subprocess.run(
        [cxx, *flags, "tests/live_property_suite.cpp", "-o", str(bin_out)],
        cwd=work, capture_output=True, text=True
    )
    if comp.returncode != 0:
        status = "COMPILE_ERROR"
        detail = comp.stderr.strip().splitlines()[0] if comp.stderr else "compile failed"
    else:
        run = subprocess.run([str(bin_out)], cwd=work, capture_output=True, text=True, timeout=60)
        if run.returncode == 0:
            status = "SURVIVED_EQUIV" if is_eq else "SURVIVED"
            detail = "global-phase equivalent" if is_eq else "undetected"
        else:
            if "[FAIL]" in run.stderr:
                status = "KILLED_ASSERT"
                detail = run.stderr.strip().splitlines()[0].strip()
            else:
                status = "KILLED_CRASH"
                detail = f"rc={run.returncode}"

    return (mid, mod, cat, desc, "yes" if is_eq else "no", status, detail)


def main() -> None:
    export_csv = "--export-csv" in sys.argv
    cxx = resolve_compiler()
    flags = ["-std=c++20", "-O2", "-Iinclude"]
    exe_ext = ".exe" if os.name == "nt" else ""
    workers = min(8, os.cpu_count() or 4)

    print(f"=== qpu-vm Empirical Mutation Suite ({len(MUTANTS)} mutants, compiler={cxx}, workers={workers}) ===", flush=True)
    with tempfile.TemporaryDirectory(prefix="qpu_mut_") as td:
        td_path = pathlib.Path(td)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(evaluate_mutant, td_path, cxx, flags, exe_ext, m)
                for m in MUTANTS
            ]
            results = [fut.result() for fut in futures]

    for mid, mod, cat, desc, _eq, status, _detail in results:
        print(f"  [{status:14s}] {mid} ({mod:18s} | {cat:12s}): {desc}", flush=True)

    non_eq = [r for r in results if r[4] == "no"]
    killed_non_eq = [r for r in non_eq if r[5].startswith("KILLED")]
    killed_assert = [r for r in non_eq if r[5] == "KILLED_ASSERT"]
    equiv_rows = [r for r in results if r[4] == "yes"]

    score = 100.0 * len(killed_non_eq) / len(non_eq)
    print("\n=== Mutation Summary ===")
    print(f"  Non-equivalent mutants : {len(killed_non_eq)}/{len(non_eq)} killed ({score:.1f}%), "
          f"{len(killed_assert)} via clean assertions")
    print(f"  Equivalent mutants     : {len(equiv_rows)} ({', '.join(f'{r[0]}={r[5]}' for r in equiv_rows)})")

    if export_csv:
        out_csv = ROOT / "data" / "mutation_report.csv"
        with open(out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["id", "module", "category", "description", "equivalent", "status", "detail"])
            w.writerows(results)
        print(f"  Exported CSV           : {out_csv}")

    if len(killed_non_eq) != len(non_eq):
        sys.exit(1)


if __name__ == "__main__":
    main()
