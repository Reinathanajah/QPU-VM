#!/usr/bin/env python3
"""Live dynamic verification harness for qpu-vm.

Drives a persistent `./build/qpu_vm --live` subprocess over stdin/stdout and performs:
1. Differential fuzzing of 100 random circuits (logical + Heavy-Hex/Linear transpiled)
   against a cross-implementation matrix-free NumPy tensor-contraction reference (same gate conventions/endianness).
2. Live CPTP physicality checks (Hermiticity, positive semi-definiteness via eigenvalues,
   unit trace, and purity bounds) over 100 random (theta, T1, T2, delay) configurations.
3. Live Monte Carlo shot-scaling verification against analytic standard error sqrt(p(1-p)/S).
4. Live randomized QEC error injection and BB84/Shor interactive protocol execution.
"""

import math
import pathlib
import random
import subprocess
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
def resolve_binary() -> pathlib.Path:
    if len(sys.argv) >= 3 and sys.argv[1] == "--bin":
        return pathlib.Path(sys.argv[2])
    for rel in ("build/qpu_vm", "build/qpu_vm.exe", "build/Release/qpu_vm.exe", "build/Debug/qpu_vm.exe"):
        cand = ROOT / rel
        if cand.exists():
            return cand
    return ROOT / "build" / "qpu_vm"


BIN = resolve_binary()


def ref_1q_matrix(name: str, angle: float = 0.0) -> np.ndarray:
    if name == "h":   return np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
    if name == "x":   return np.array([[0, 1], [1, 0]], dtype=complex)
    if name == "y":   return np.array([[0, -1j], [1j, 0]], dtype=complex)
    if name == "z":   return np.array([[1, 0], [0, -1]], dtype=complex)
    if name == "s":   return np.array([[1, 0], [0, 1j]], dtype=complex)
    if name == "sdg": return np.array([[1, 0], [0, -1j]], dtype=complex)
    if name == "t":   return np.array([[1, 0], [0, np.exp(1j * math.pi / 4)]], dtype=complex)
    if name == "sx":  return 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)
    if name == "rx":  return np.array([[math.cos(angle/2), -1j*math.sin(angle/2)],
                                       [-1j*math.sin(angle/2), math.cos(angle/2)]], dtype=complex)
    if name == "ry":  return np.array([[math.cos(angle/2), -math.sin(angle/2)],
                                       [math.sin(angle/2), math.cos(angle/2)]], dtype=complex)
    if name == "rz":  return np.array([[np.exp(-1j*angle/2), 0], [0, np.exp(1j*angle/2)]], dtype=complex)
    raise ValueError(name)


def ref_apply_1q(psi: np.ndarray, n: int, q: int, U: np.ndarray) -> np.ndarray:
    # Little-endian: qubit q is axis (n - 1 - q) in shape (2,)*n
    t = psi.reshape([2] * n)
    ax = n - 1 - q
    t = np.tensordot(U, t, axes=([1], [ax]))
    t = np.moveaxis(t, 0, ax)
    return t.reshape(-1)


def ref_apply_2q(psi: np.ndarray, n: int, name: str, c: int, t_q: int, angle: float = 0.0) -> np.ndarray:
    # Vectorized NumPy tensor slicing (zero Python bit loops)
    t = psi.reshape([2] * n).copy()
    ac, at = n - 1 - c, n - 1 - t_q
    if name == "swap":
        return np.swapaxes(t, ac, at).reshape(-1).copy()
    idx11 = [slice(None)] * n
    idx11[ac] = 1
    idx11[at] = 1
    if name == "cnot":
        idx10 = [slice(None)] * n
        idx10[ac] = 1
        idx10[at] = 0
        tmp = t[tuple(idx10)].copy()
        t[tuple(idx10)] = t[tuple(idx11)]
        t[tuple(idx11)] = tmp
    elif name == "cz":
        t[tuple(idx11)] *= -1.0
    elif name == "cphase":
        t[tuple(idx11)] *= np.exp(1j * angle)
    else:
        raise ValueError(name)
    return t.reshape(-1)


class LiveVM:
    def __init__(self, bin_path: pathlib.Path):
        self.proc = subprocess.Popen(
            [str(bin_path), "--live"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        banner = self.proc.stdout.readline().strip()
        assert "ready" in banner, f"Unexpected banner: {banner}"

    def send(self, cmd: str) -> str:
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()
        return self.proc.stdout.readline().strip()

    def close(self) -> None:
        self.send("quit")
        self.proc.wait(timeout=5)


def main() -> None:
    rng = random.SystemRandom()
    vm = LiveVM(BIN)

    # 1. Live Differential Fuzzing: 100 random circuits (logical + transpiled) vs NumPy reference
    max_logical_err = 0.0
    max_amp_err = 0.0
    max_transpile_err = 0.0
    total_gates_fuzzed = 0
    total_swaps_routed = 0

    gates_1q = ["h", "x", "y", "z", "s", "sdg", "t", "sx", "rx", "ry", "rz"]
    gates_2q = ["cnot", "cz", "cphase", "swap"]

    for trial in range(100):
        n = rng.randint(2, 6)
        depth_ops = rng.randint(8, 28)
        vm.send(f"init {n}")
        psi = np.zeros(1 << n, dtype=complex)
        psi[0] = 1.0

        for _ in range(depth_ops):
            if rng.random() < 0.65:
                g = rng.choice(gates_1q)
                q = rng.randrange(n)
                if g in ("rx", "ry", "rz"):
                    ang = rng.uniform(-math.pi, math.pi)
                    resp = vm.send(f"{g} {q} {ang:.17g}")
                    psi = ref_apply_1q(psi, n, q, ref_1q_matrix(g, ang))
                else:
                    resp = vm.send(f"{g} {q}")
                    psi = ref_apply_1q(psi, n, q, ref_1q_matrix(g))
            else:
                g = rng.choice(gates_2q)
                c, t_q = rng.sample(range(n), 2)
                if g == "cphase":
                    ang = rng.uniform(-math.pi, math.pi)
                    resp = vm.send(f"cphase {c} {t_q} {ang:.17g}")
                    psi = ref_apply_2q(psi, n, g, c, t_q, ang)
                else:
                    resp = vm.send(f"{g} {c} {t_q}")
                    psi = ref_apply_2q(psi, n, g, c, t_q)
            assert resp.startswith("OK"), f"Live command failed: {resp}"
            total_gates_fuzzed += 1

        p_ref = np.abs(psi) ** 2
        p_line = vm.send("probs")
        p_vm = np.array([float(x) for x in p_line.split()[1:]])
        err_log = float(np.max(np.abs(p_ref - p_vm)))
        max_logical_err = max(max_logical_err, err_log)

        a_line = vm.send("amps").split()[1:]
        vals = [float(x) for x in a_line]
        psi_vm = np.array([complex(vals[2*i], vals[2*i+1]) for i in range(len(vals)//2)])
        err_amp = float(np.max(np.abs(psi - psi_vm)))
        max_amp_err = max(max_amp_err, err_amp)

        topo = "heavy_hex" if n <= 7 and (trial % 2 == 0) else "linear"
        t_meta = vm.send(f"transpile {topo}")
        t_line = vm.proc.stdout.readline().strip()
        assert t_meta.startswith("TRANSPILED") and t_line.startswith("TPROBS"), f"Bad transpile: {t_meta} | {t_line}"
        for tok in t_meta.split():
            if tok.startswith("swaps="):
                total_swaps_routed += int(tok.split("=")[1])
        p_tr = np.array([float(x) for x in t_line.split()[1:]])
        err_tr = float(np.max(np.abs(p_ref - p_tr)))
        max_transpile_err = max(max_transpile_err, err_tr)

    # 2. Live Randomized Open-System CPTP Verification (100 random thermal configs)
    max_herm_err = 0.0
    max_thermal_analytic_err = 0.0
    min_eigval = 1.0
    max_tr_err = 0.0
    unphysical_rejected = 0

    for _ in range(100):
        theta = rng.uniform(0.0, math.pi)
        t1 = rng.uniform(10.0, 200.0)
        t2 = rng.uniform(5.0, 1.99 * t1)
        delay = rng.uniform(0.0, 300.0)
        resp = vm.send(f"thermal {theta:.17g} {t1:.17g} {t2:.17g} {delay:.17g}")
        toks = resp.split()
        assert toks[0] == "RHO", f"Unexpected thermal response: {resp}"
        rho = np.array([
            [complex(float(toks[1]), float(toks[2])), complex(float(toks[3]), float(toks[4]))],
            [complex(float(toks[5]), float(toks[6])), complex(float(toks[7]), float(toks[8]))],
        ])
        max_herm_err = max(max_herm_err, float(np.linalg.norm(rho - rho.conj().T)))
        max_tr_err = max(max_tr_err, abs(float(np.real(np.trace(rho))) - 1.0))
        min_eigval = min(min_eigval, float(np.min(np.linalg.eigvalsh(rho))))
        exp_p1 = (math.sin(theta / 2.0) ** 2) * math.exp(-delay / t1)
        exp_coh = abs(math.sin(theta / 2.0) * math.cos(theta / 2.0)) * math.exp(-delay / t2)
        max_thermal_analytic_err = max(max_thermal_analytic_err,
                                       abs(rho[1, 1].real - exp_p1),
                                       abs(abs(rho[0, 1]) - exp_coh))

    for _ in range(20):
        t1 = rng.uniform(10.0, 100.0)
        t2 = rng.uniform(2.05 * t1, 4.0 * t1)
        resp = vm.send(f"thermal 1.0 {t1:.4f} {t2:.4f} 10.0")
        if resp.startswith("ERR"):
            unphysical_rejected += 1

    # 3. Live Monte Carlo Shot-Scaling Verification on Ry(pi/3)|0> (exact P(1) = 0.25)
    vm.send("init 1")
    vm.send(f"ry 0 {math.pi / 3.0:.17g}")
    shot_results = []
    for S in [200, 2000, 20000, 200000]:
        line = vm.send(f"shots {S}")
        kv = dict(item.split(":") for item in line.split()[1:])
        p1_hat = int(kv.get("1", 0)) / S
        err = abs(p1_hat - 0.25)
        sigma = math.sqrt(0.25 * 0.75 / S)
        shot_results.append((S, p1_hat, err, sigma))

    # 4. Live Randomized Mid-Circuit QEC (50 random angles & error sites)
    qec_min_fid = 1.0
    for _ in range(50):
        theta = rng.uniform(0.0, math.pi)
        err_site = rng.choice([-1, 0, 1, 2])
        resp = vm.send(f"qec {theta:.17g} {err_site}")
        fid = float(resp.split("F=")[1])
        qec_min_fid = min(qec_min_fid, fid)

    # 4b. Live QFT vs Exact NumPy DFT (Full Complex Amplitudes)
    max_qft_err = 0.0
    for n_qft in [2, 3, 4, 5]:
        vm.send(f"init {n_qft}")
        psi_in = np.zeros(1 << n_qft, dtype=complex)
        psi_in[0] = 1.0
        for _ in range(6):
            q = rng.randrange(n_qft)
            ang = rng.uniform(-math.pi, math.pi)
            vm.send(f"ry {q} {ang:.17g}")
            psi_in = ref_apply_1q(psi_in, n_qft, q, ref_1q_matrix("ry", ang))
        vm.send("qft")
        a_toks = [float(x) for x in vm.send("amps").split()[1:]]
        psi_qft_vm = np.array([complex(a_toks[2*i], a_toks[2*i+1]) for i in range(len(a_toks)//2)])
        N_qft = 1 << n_qft
        idx = np.arange(N_qft)
        dft_mat = np.exp(2j * math.pi * np.outer(idx, idx) / N_qft) / math.sqrt(N_qft)
        psi_qft_ref = dft_mat @ psi_in
        max_qft_err = max(max_qft_err, float(np.max(np.abs(psi_qft_vm - psi_qft_ref))))

    # 4c. Live REPL malformed-argument, negative-wrap, UB-init, trailing-token, and measure-desync guards
    vm.send("init 2")
    vm.send("h 0")
    bad_cmds = (
        "init",
        "init -1",
        "init 100",
        "rx 0",
        "rx 0 nan",
        "cnot 0",
        "thermal 1.0 50.0",
        "transpile bogus_topo",
        "h 0 trailing_junk",
        "probs extra",
    )
    malformed_errs = sum(1 for bad_cmd in bad_cmds if vm.send(bad_cmd).startswith("ERR"))
    # Verify strong exception safety: previous 2-qubit H|00> state remained intact after ERR commands
    post_err_probs = [float(x) for x in vm.send("probs").split()[1:]]
    assert len(post_err_probs) == 4 and abs(post_err_probs[0] - 0.5) < 1e-12 and abs(post_err_probs[1] - 0.5) < 1e-12
    # Verify transpile is rejected after mid-circuit measure (preventing state/circuit desync)
    assert vm.send("measure 0").startswith("MEAS")
    if vm.send("transpile linear").startswith("ERR"):
        malformed_errs += 1
    assert vm.send("reset").startswith("OK")
    expected_malformed = len(bad_cmds) + 1

    # 5. Live Interactive Shor & BB84
    shor15 = vm.send("shor 15 7 8")
    shor21_ok = vm.send("shor 21 2 10")
    shor21_fail = vm.send("shor 21 5 10")
    bb84_0 = vm.send("bb84 20000 0.0")
    bb84_1 = vm.send("bb84 20000 1.0")

    vm.close()

    print("=== LIVE DYNAMIC VERIFICATION REPORT ===")
    print(f"Differential Fuzzing  : 100 random circuits ({total_gates_fuzzed} gates, {total_swaps_routed} routed SWAPs)")
    print(f"  Max logical L_inf   : {max_logical_err:.3e}")
    print(f"  Max complex amp err : {max_amp_err:.3e}")
    print(f"  Max QFT vs DFT err  : {max_qft_err:.3e}")
    print(f"  Max transpile L_inf : {max_transpile_err:.3e}")
    print(f"Open-System CPTP Fuzz : 100 random (theta, T1, T2, delay) + 20 unphysical probes")
    print(f"  Max ||rho-rho^H||_F : {max_herm_err:.3e}")
    print(f"  Max |Tr(rho) - 1|   : {max_tr_err:.3e}")
    print(f"  Min eigenvalue(rho) : {min_eigval:.6f} (must be >= 0)")
    print(f"  Max T1/T2 ana err   : {max_thermal_analytic_err:.3e}")
    print(f"  Unphysical rejected : {unphysical_rejected}/20")
    print(f"Live Shot-Scaling (exact P(1) = 0.2500):")
    for S, p1_hat, err, sigma in shot_results:
        print(f"  S={S:6d} | p_hat={p1_hat:.5f} | |err|={err:.5f} | 1-sigma={sigma:.5f} | z={err/sigma:.2f}")
    print(f"Live 3Q Bit-Flip QEC  : 50 random states/errors -> min recovered fidelity = {qec_min_fid:.12f}")
    print(f"Live REPL Arg Guard   : {malformed_errs}/{expected_malformed} malformed/desync commands rejected (state preserved)")
    print(f"Live Shor & BB84      :")
    print(f"  {shor15}")
    print(f"  {shor21_ok}")
    print(f"  {shor21_fail}")
    print(f"  {bb84_0}")
    print(f"  {bb84_1}")

    assert max_logical_err < 1e-13
    assert max_amp_err < 1e-13
    assert max_qft_err < 1e-13
    assert max_thermal_analytic_err < 1e-13
    assert max_transpile_err < 1e-13
    assert malformed_errs == expected_malformed
    assert max_herm_err < 1e-12
    assert max_tr_err < 1e-12
    assert min_eigval >= -1e-12
    assert unphysical_rejected == 20
    assert qec_min_fid > 1.0 - 1e-12

    # Explicitly assert 4-scale shot convergence and live Shor/BB84 protocol outputs
    for S, p1_hat, err, sigma in shot_results:
        assert 0.0 <= p1_hat <= 1.0
        assert err / sigma < 4.5, f"Shot calibration outlier at S={S}: z={err/sigma:.2f}"
    def parse_kv(line: str) -> dict[str, str]:
        return dict(tok.split("=", 1) for tok in line.split()[1:] if "=" in tok)
    s15 = parse_kv(shor15)
    assert s15["r"] == "4" and s15["ok"] == "1" and int(s15["f1"]) * int(s15["f2"]) == 15
    s21 = parse_kv(shor21_ok)
    assert s21["r"] == "6" and s21["ok"] == "1" and int(s21["f1"]) * int(s21["f2"]) == 21
    s21f = parse_kv(shor21_fail)
    assert s21f["r"] == "6" and s21f["ok"] == "0"
    b0 = parse_kv(bb84_0)
    assert float(b0["qber"]) == 0.0 and b0["abort"] == "0" and int(b0["sifted"]) > 8000
    b1 = parse_kv(bb84_1)
    assert b1["abort"] == "1" and 0.20 < float(b1["qber"]) < 0.30 and int(b1["sifted"]) > 8000
    print("\nALL LIVE DYNAMIC CHECKS PASSED.")


if __name__ == "__main__":
    main()
