#include "qpu/algorithms.hpp"
#include "qpu/density_matrix.hpp"
#include "qpu/qec.hpp"
#include "qpu/statevector.hpp"
#include "qpu/transpiler.hpp"
#include "qpu/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Strictly parses an unsigned integer token without allowing negative wrap-around
// (standard `iss >> std::size_t` silently accepts "-1" as SIZE_MAX).
template <typename UInt>
UInt parse_uint_token(const std::string& tok) {
    if (tok.empty() || tok[0] == '-' || tok[0] == '+') {
        throw std::invalid_argument("Expected non-negative integer argument.");
    }
    std::size_t pos = 0;
    const unsigned long long val = std::stoull(tok, &pos, 10);
    if (pos != tok.size()) {
        throw std::invalid_argument("Malformed integer argument: " + tok);
    }
    return static_cast<UInt>(val);
}

// Strictly parses a signed integer token with no trailing characters.
int parse_int_token(const std::string& tok) {
    std::size_t pos = 0;
    const int val = std::stoi(tok, &pos, 10);
    if (pos != tok.size()) {
        throw std::invalid_argument("Malformed signed integer argument: " + tok);
    }
    return val;
}

// Strictly parses a finite IEEE-754 double token with no trailing characters.
double parse_double_token(const std::string& tok) {
    std::size_t pos = 0;
    const double val = std::stod(tok, &pos);
    if (pos != tok.size() || !std::isfinite(val)) {
        throw std::invalid_argument("Expected finite floating-point argument: " + tok);
    }
    return val;
}

template <typename T>
void parse_one_arg(std::istringstream& iss, T& out) {
    std::string tok;
    if (!(iss >> tok)) {
        throw std::invalid_argument("Missing command arguments.");
    }
    if constexpr (std::is_same_v<T, std::size_t> || std::is_same_v<T, std::uint64_t>) {
        out = parse_uint_token<T>(tok);
    } else if constexpr (std::is_same_v<T, int>) {
        out = parse_int_token(tok);
    } else if constexpr (std::is_same_v<T, double>) {
        out = parse_double_token(tok);
    } else if constexpr (std::is_same_v<T, std::string>) {
        out = tok;
    }
}

// Parses exactly sizeof...(Args) typed arguments and rejects trailing garbage tokens.
template <typename... Args>
void require_args(std::istringstream& iss, Args&... args) {
    (parse_one_arg(iss, args), ...);
    std::string extra;
    if (iss >> extra) {
        throw std::invalid_argument("Unexpected trailing argument: " + extra);
    }
}

// Rejects unexpected arguments on zero-argument commands (such as `probs`, `amps`, `qft`, `reset`).
void require_no_args(std::istringstream& iss) {
    std::string extra;
    if (iss >> extra) {
        throw std::invalid_argument("Unexpected argument: " + extra);
    }
}

// Runs the persistent stdin/stdout interactive VM session used both by interactive users
// and by the Python differential fuzzing harness (`tests/live_fuzz_oracle.py`).
int run_live_session() {
    std::mt19937_64 rng(std::random_device{}());
    qpu::Circuit circuit(2);
    qpu::Statevector sv(2);
    bool measured_since_init = false;
    std::string line;

    std::cout << "qpu-vm live session ready (commands: init, h, x, y, z, s, sdg, t, sx, rx, ry, rz, "
                 "cnot, cz, cphase, swap, qft, probs, amps, shots, measure, transpile, qec, shor, "
                 "bb84, thermal, reset, quit)\n"
              << std::flush;

    while (std::getline(std::cin, line)) {
        std::istringstream iss(line);
        std::string cmd;
        if (!(iss >> cmd) || cmd[0] == '#') continue;

        try {
            if (cmd == "quit" || cmd == "exit") {
                require_no_args(iss);
                std::cout << "BYE\n" << std::flush;
                break;
            } else if (cmd == "init") {
                std::size_t n = 0;
                require_args(iss, n);
                // Construct new Statevector before overwriting `circuit` so an invalid `n`
                // leaves the previous session state completely intact (strong exception safety).
                qpu::Statevector next_sv(n);
                qpu::Circuit next_circuit(n);
                sv = std::move(next_sv);
                circuit = std::move(next_circuit);
                measured_since_init = false;
                std::cout << "OK init n=" << n << " dim=" << sv.dim() << "\n";
            } else if (cmd == "reset") {
                require_no_args(iss);
                circuit = qpu::Circuit(sv.num_qubits());
                sv.reset();
                measured_since_init = false;
                std::cout << "OK reset\n";
            } else if (cmd == "h")      { std::size_t q; require_args(iss, q); circuit.h(q); sv.apply_h(q); std::cout << "OK h " << q << "\n"; }
            else if (cmd == "x")        { std::size_t q; require_args(iss, q); circuit.x(q); sv.apply_x(q); std::cout << "OK x " << q << "\n"; }
            else if (cmd == "y")        { std::size_t q; require_args(iss, q); circuit.y(q); sv.apply_single_qubit(q, qpu::gates::Y()); std::cout << "OK y " << q << "\n"; }
            else if (cmd == "z")        { std::size_t q; require_args(iss, q); circuit.z(q); sv.apply_z(q); std::cout << "OK z " << q << "\n"; }
            else if (cmd == "s")        { std::size_t q; require_args(iss, q); circuit.s(q); sv.apply_single_qubit(q, qpu::gates::S()); std::cout << "OK s " << q << "\n"; }
            else if (cmd == "sdg")      { std::size_t q; require_args(iss, q); circuit.sdg(q); sv.apply_single_qubit(q, qpu::gates::Sdg()); std::cout << "OK sdg " << q << "\n"; }
            else if (cmd == "t")        { std::size_t q; require_args(iss, q); circuit.t(q); sv.apply_single_qubit(q, qpu::gates::T()); std::cout << "OK t " << q << "\n"; }
            else if (cmd == "sx")       { std::size_t q; require_args(iss, q); circuit.sx(q); sv.apply_single_qubit(q, qpu::gates::SX()); std::cout << "OK sx " << q << "\n"; }
            else if (cmd == "rx")       { std::size_t q; double a; require_args(iss, q, a); circuit.rx(q, a); sv.apply_single_qubit(q, qpu::gates::Rx(a)); std::cout << "OK rx " << q << " " << a << "\n"; }
            else if (cmd == "ry")       { std::size_t q; double a; require_args(iss, q, a); circuit.ry(q, a); sv.apply_single_qubit(q, qpu::gates::Ry(a)); std::cout << "OK ry " << q << " " << a << "\n"; }
            else if (cmd == "rz")       { std::size_t q; double a; require_args(iss, q, a); circuit.rz(q, a); sv.apply_single_qubit(q, qpu::gates::Rz(a)); std::cout << "OK rz " << q << " " << a << "\n"; }
            else if (cmd == "cnot")     { std::size_t c, t; require_args(iss, c, t); circuit.cnot(c, t); sv.apply_cnot(c, t); std::cout << "OK cnot " << c << " " << t << "\n"; }
            else if (cmd == "cz")       { std::size_t c, t; require_args(iss, c, t); circuit.cz(c, t); sv.apply_cz(c, t); std::cout << "OK cz " << c << " " << t << "\n"; }
            else if (cmd == "cphase")   { std::size_t c, t; double a; require_args(iss, c, t, a); circuit.cphase(c, t, a); sv.apply_cphase(c, t, a); std::cout << "OK cphase " << c << " " << t << " " << a << "\n"; }
            else if (cmd == "swap")     { std::size_t a, b; require_args(iss, a, b); circuit.swap(a, b); sv.apply_swap(a, b); std::cout << "OK swap " << a << " " << b << "\n"; }
            else if (cmd == "probs") {
                require_no_args(iss);
                const auto p = sv.probabilities();
                std::cout << "PROBS";
                for (double v : p) std::cout << " " << std::setprecision(17) << v;
                std::cout << "\n";
            } else if (cmd == "amps") {
                require_no_args(iss);
                const auto& a = sv.amplitudes();
                std::cout << "AMPS";
                for (const auto& z : a) {
                    std::cout << " " << std::setprecision(17) << std::real(z)
                              << " " << std::setprecision(17) << std::imag(z);
                }
                std::cout << "\n";
            } else if (cmd == "qft") {
                require_no_args(iss);
                const auto qft_c = qpu::algo::build_qft_circuit(sv.num_qubits(), true);
                for (const auto& op : qft_c.ops()) circuit.add(op);
                sv.run(qft_c);
                std::cout << "OK qft " << sv.num_qubits() << "\n";
            } else if (cmd == "shots") {
                std::size_t s = 0;
                require_args(iss, s);
                const auto counts = sv.sample_counts(s, rng);
                std::cout << "SHOTS";
                for (const auto& [bs, cnt] : counts) std::cout << " " << bs << ":" << cnt;
                std::cout << "\n";
            } else if (cmd == "measure") {
                std::size_t q = 0;
                require_args(iss, q);
                const int m = sv.measure_qubit(q, rng);
                measured_since_init = true;
                std::cout << "MEAS q" << q << "=" << m << " norm2=" << std::setprecision(12) << sv.norm_squared() << "\n";
            } else if (cmd == "transpile") {
                std::string topo;
                require_args(iss, topo);
                if (measured_since_init) {
                    throw std::invalid_argument("Cannot transpile after mid-circuit measure; call init or reset first.");
                }
                qpu::CouplingMap cm = [&]() {
                    if (topo == "heavy_hex")  return qpu::CouplingMap::heavy_hex_7();
                    if (topo == "linear")     return qpu::CouplingMap::linear_chain(circuit.num_qubits());
                    if (topo == "all_to_all") return qpu::CouplingMap::all_to_all(circuit.num_qubits());
                    throw std::invalid_argument("Unknown topology (expected heavy_hex, linear, or all_to_all): " + topo);
                }();
                const auto tr = qpu::Transpiler::transpile_to_ibm_native(circuit, cm);
                qpu::Statevector sv_phys(cm.num_qubits);
                sv_phys.run(tr.native_circuit);
                const auto p_phys = sv_phys.probabilities();
                const std::size_t dim = std::size_t{1} << circuit.num_qubits();
                std::vector<double> p_mapped(dim, 0.0);
                // Marginalize physical probabilities back into logical qubit order using l2p.
                for (std::size_t idx = 0; idx < p_phys.size(); ++idx) {
                    std::size_t l_idx = 0;
                    for (std::size_t lq = 0; lq < circuit.num_qubits(); ++lq) {
                        if ((idx >> tr.logical_to_physical[lq]) & 1U) l_idx |= (std::size_t{1} << lq);
                    }
                    p_mapped[l_idx] += p_phys[idx];
                }
                std::cout << "TRANSPILED topo=" << cm.name
                          << " gates=" << tr.after.total_gates
                          << " 2Q=" << tr.after.two_qubit_gates
                          << " swaps=" << tr.after.inserted_swaps
                          << " depth=" << tr.after.depth << "\n";
                std::cout << "TPROBS";
                for (double v : p_mapped) std::cout << " " << std::setprecision(17) << v;
                std::cout << "\n";
            } else if (cmd == "thermal") {
                double theta, t1, t2, delay;
                require_args(iss, theta, t1, t2, delay);
                qpu::DensityMatrix dm(1);
                dm.apply_single_qubit(0, qpu::gates::Ry(theta));
                dm.apply_thermal_relaxation(0, t1, t2, delay);
                std::cout << "RHO"
                          << " " << std::setprecision(17) << std::real(dm.at(0, 0)) << " " << std::imag(dm.at(0, 0))
                          << " " << std::setprecision(17) << std::real(dm.at(0, 1)) << " " << std::imag(dm.at(0, 1))
                          << " " << std::setprecision(17) << std::real(dm.at(1, 0)) << " " << std::imag(dm.at(1, 0))
                          << " " << std::setprecision(17) << std::real(dm.at(1, 1)) << " " << std::imag(dm.at(1, 1))
                          << " tr=" << std::real(dm.trace())
                          << " purity=" << dm.purity() << "\n";
            } else if (cmd == "qec") {
                double theta;
                int err_q;
                require_args(iss, theta, err_q);
                const auto r = qpu::run_three_qubit_bitflip_qec(theta, err_q, rng);
                std::cout << "QEC err=" << r.injected_qubit << " syn=(" << r.syndrome_z0z1 << "," << r.syndrome_z1z2
                          << ") diag=" << r.diagnosed_qubit << " F=" << std::setprecision(12) << r.logical_fidelity << "\n";
            } else if (cmd == "shor") {
                std::uint64_t N, a;
                std::size_t t;
                require_args(iss, N, a, t);
                const auto probs = qpu::algo::qpe_order_finding_distribution(a, N, t);
                std::vector<std::pair<std::uint64_t, std::size_t>> peaks;
                for (std::size_t m = 0; m < probs.size(); ++m) {
                    if (probs[m] > 0.02) peaks.push_back({m, static_cast<std::size_t>(probs[m] * 10000)});
                }
                std::sort(peaks.begin(), peaks.end(), [](auto& x, auto& y) { return x.second > y.second; });
                const auto r_opt = qpu::algo::recover_order(peaks, a, N, t);
                if (!r_opt) {
                    std::cout << "SHOR fail=order_not_found\n";
                } else {
                    const auto res = qpu::algo::shor_postprocess(a, N, *r_opt);
                    std::cout << "SHOR N=" << N << " a=" << a << " r=" << *r_opt
                              << " ok=" << (res.success ? 1 : 0)
                              << " f1=" << res.factor1 << " f2=" << res.factor2 << "\n";
                }
            } else if (cmd == "bb84") {
                std::size_t nq;
                double eve;
                require_args(iss, nq, eve);
                const auto rep = qpu::algo::simulate_bb84(nq, eve, rng);
                std::cout << "BB84 sifted=" << rep.sifted_bits << " qber=" << std::setprecision(6) << rep.qber
                          << " abort=" << (rep.aborted ? 1 : 0) << "\n";
            } else {
                std::cout << "ERR unknown_command " << cmd << "\n";
            }
        } catch (const std::exception& e) {
            std::cout << "ERR " << e.what() << "\n";
        }
        std::cout << std::flush;
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--live") {
        return run_live_session();
    }

    const bool export_csv = (argc > 1 && std::string(argv[1]) == "--export-csv");
    std::mt19937_64 rng(20261201ULL);

    // [1] Hardware transpilation overhead across 3 coupling topologies for 4-qubit QFT.
    std::cout << "[1] Transpilation Cost (4-Qubit QFT; T2=100us, t_2q=50ns, p_2q=0.5%)\n";
    const auto qft4 = qpu::algo::build_qft_circuit(4, true);
    const std::vector<qpu::CouplingMap> maps = {
        qpu::CouplingMap::all_to_all(4),
        qpu::CouplingMap::linear_chain(4),
        qpu::CouplingMap::heavy_hex_7()
    };
    const auto base_m = qpu::analyze_circuit(qft4, 0);
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  Logical      : gates=" << base_m.total_gates
              << " 2Q=" << base_m.two_qubit_gates << " depth=" << base_m.depth << "\n";
    for (const auto& cm : maps) {
        const auto tr = qpu::Transpiler::transpile_to_ibm_native(qft4, cm);
        const auto eb = qpu::estimate_error_budget(tr.after, 100.0, 50.0, 0.005);
        std::cout << "  " << std::left << std::setw(13) << cm.name
                  << ": gates=" << std::setw(2) << tr.after.total_gates
                  << " 2Q=" << std::setw(2) << tr.after.two_qubit_gates
                  << " swaps=" << tr.after.inserted_swaps
                  << " depth=" << std::setw(2) << tr.after.depth
                  << " P_ok=" << eb.prob_error_free
                  << " limit=" << eb.bottleneck << "\n";
    }

    // [2] Haar-averaged thermal coherence ceiling for quantum teleportation.
    std::cout << "\n[2] Teleportation Haar-Averaged Thermal Coherence Model (F_bar > 2/3, v=0.2 km/us, lossless fiber)\n";
    struct Profile { std::string name; double t1; double t2; };
    const std::vector<Profile> profiles = {
        {"Profile A (Standard)",      50.0,  70.0},
        {"Profile B (High Coherence)", 150.0, 120.0},
        {"Profile C (Dephasing)",     150.0,  30.0}
    };

    for (const auto& prof : profiles) {
        const double t_max = qpu::algo::solve_teleportation_max_delay(prof.t1, prof.t2, 2.0 / 3.0, 80);
        const double d_max = 0.2 * t_max; // Idealized lossless optical fiber (c / n_fiber = 0.2 km/us)
        const double f_500 = qpu::algo::teleportation_average_fidelity_thermal(prof.t1, prof.t2, 500.0, true);
        std::cout << "  " << std::left << std::setw(28) << prof.name
                  << " t_max=" << std::setprecision(2) << std::setw(6) << t_max << " us"
                  << " d_max=" << std::setw(5) << d_max << " km"
                  << " F_bar(500us)=" << std::setprecision(4) << f_500 << "\n";
    }
    std::cout << "  Ablation (no 2 classical bits) F_bar="
              << qpu::algo::teleportation_average_fidelity_thermal(150.0, 120.0, 0.0, false) << "\n";

    if (export_csv) {
        std::ofstream f("data/teleportation_budget.csv");
        if (!f) {
            std::cerr << "Failed to open data/teleportation_budget.csv for writing.\n";
            return 1;
        }
        f << "t_delay_us,profile_a,profile_b,profile_c\n";
        for (int t = 0; t <= 200; t += 10) {
            f << t << ","
              << std::setprecision(6)
              << qpu::algo::teleportation_average_fidelity_thermal(50.0, 70.0, t, true) << ","
              << qpu::algo::teleportation_average_fidelity_thermal(150.0, 120.0, t, true) << ","
              << qpu::algo::teleportation_average_fidelity_thermal(150.0, 30.0, t, true) << "\n";
        }
    }

    // [3] 3-qubit bit-flip error correction across all 4 single-qubit error cases.
    std::cout << "\n[3] 3-Qubit Bit-Flip QEC (Mid-Circuit Parity + Feed-Forward)\n";
    for (int err_q = -1; err_q <= 2; ++err_q) {
        const auto q = qpu::run_three_qubit_bitflip_qec(qpu::kPi / 3.0, err_q, rng);
        std::cout << "  err=" << std::setw(2) << q.injected_qubit
                  << " syn=(" << std::showpos << q.syndrome_z0z1 << "," << q.syndrome_z1z2 << std::noshowpos << ")"
                  << " diag=" << std::setw(2) << q.diagnosed_qubit
                  << " F=" << std::setprecision(6) << q.logical_fidelity << "\n";
    }

    // [4] Grover amplitude amplification and overcooking oscillation sweep.
    std::cout << "\n[4] Grover Overcooking Sweep (n=6, N=64, k_opt=6)\n";
    const double theta_g = std::asin(1.0 / std::sqrt(64.0));
    std::ofstream gcsv;
    if (export_csv) {
        gcsv.open("data/grover_overcooking.csv");
        if (!gcsv) {
            std::cerr << "Failed to open data/grover_overcooking.csv for writing.\n";
            return 1;
        }
        gcsv << "k,p_sim,p_analytic\n";
    }
    for (std::size_t k = 0; k <= 16; ++k) {
        const double p_sim = qpu::algo::grover_target_probability(6, 42, k);
        const double p_ana = std::pow(std::sin((2.0 * static_cast<double>(k) + 1.0) * theta_g), 2);
        if (k == 0 || k == 3 || k == 6 || k == 12 || k == 16) {
            std::cout << "  k=" << std::setw(2) << k
                      << " P_sim=" << std::setprecision(6) << p_sim
                      << " P_analytic=" << p_ana << "\n";
        }
        if (export_csv) gcsv << k << "," << p_sim << "," << p_ana << "\n";
    }

    // [5] Statevector QPE order finding & classical Shor factoring post-processing.
    std::cout << "\n[5] Statevector QPE Order Finding (Unitary Permutation Oracle) & Shor Post-Processing\n";
    auto run_shor = [&](std::uint64_t N, std::uint64_t a, std::size_t t) {
        const auto probs = qpu::algo::qpe_order_finding_distribution(a, N, t);
        std::vector<std::pair<std::uint64_t, std::size_t>> peaks;
        for (std::size_t m = 0; m < probs.size(); ++m) {
            if (probs[m] > 0.02) {
                peaks.push_back({static_cast<std::uint64_t>(m), static_cast<std::size_t>(probs[m] * 10000)});
            }
        }
        std::sort(peaks.begin(), peaks.end(), [](auto& x, auto& y) { return x.second > y.second; });
        const auto r = qpu::algo::recover_order(peaks, a, N, t);
        if (!r) {
            std::cout << "  N=" << N << " a=" << a << " failed\n";
            return;
        }
        const auto res = qpu::algo::shor_postprocess(a, N, *r);
        std::cout << "  N=" << N << " a=" << a << " (t=" << t << ") -> r=" << *r << " | "
                  << (res.success ? (std::to_string(res.factor1) + " x " + std::to_string(res.factor2))
                                  : ("retry: " + res.reason)) << "\n";
    };
    run_shor(15, 7, 8);
    run_shor(21, 2, 10);
    run_shor(21, 5, 10);

    // [6] BB84 quantum key distribution under three eavesdropping rates.
    std::cout << "\n[6] BB84 QKD Simulation (20,000 qubits, abort threshold 11%)\n";
    for (double eve : {0.0, 0.2, 1.0}) {
        const auto rep = qpu::algo::simulate_bb84(20000, eve, rng);
        std::cout << "  eve=" << std::setw(5) << std::setprecision(1) << (eve * 100.0) << "%"
                  << " sifted=" << rep.sifted_bits
                  << " qber=" << std::setprecision(2) << (rep.qber * 100.0) << "%"
                  << " status=" << (rep.aborted ? "ABORT" : "OK") << "\n";
    }
    return 0;
}
