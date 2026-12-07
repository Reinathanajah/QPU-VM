// ---------------------------------------------------------------------------
// live_property_suite.cpp
//
// Self-contained C++20 verification suite exercising all six qpu-vm headers
// across 16 entropy-seeded test groups:
//   [1-2]  Continuous unitarity, unitary reversibility, norm conservation,
//          and exhaustive 16-state Toffoli truth-table / superposition checks.
//   [3]    Transpiler IBM native-basis, coupling-edge, and probability checks.
//   [4]    Open-system CPTP invariants, analytic T1/T2 decay, and lambda<->p.
//   [5-8]  Mid-circuit 3Q QEC, Deutsch-Jozsa, Grover, QPE/Shor, and BB84.
//   [9-11] Exact complex QFT vs DFT, Haar teleportation + ablation, DM CNOT.
//   [12-13] Post-measurement collapse renormalization and 3 metamorphic laws.
//   [14-16] Constructor UB / NaN / OOB guards, GHZ dual-path shot histograms,
//           and deterministic 4Q QFT transpilation + bisection root accuracy.
// ---------------------------------------------------------------------------

#include "qpu/algorithms.hpp"
#include "qpu/density_matrix.hpp"
#include "qpu/qec.hpp"
#include "qpu/statevector.hpp"
#include "qpu/transpiler.hpp"
#include "qpu/types.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

// Return the exact unitary inverse U^\dagger of a single GateOp (up to global
// phase for non-Hermitian gates like T and SX). Used to verify U^\dagger U|0> = |0>.
qpu::GateOp invert_op(const qpu::GateOp& op) {
    using qpu::GateType;
    switch (op.type) {
        case GateType::S:      return {GateType::Sdg, op.q0, 0, 0.0};
        case GateType::Sdg:    return {GateType::S, op.q0, 0, 0.0};
        case GateType::T:      return {GateType::Rz, op.q0, 0, -qpu::kPi * 0.25};
        case GateType::SX:     return {GateType::Rx, op.q0, 0, -qpu::kPi * 0.5};
        case GateType::Rx:     return {GateType::Rx, op.q0, 0, -op.angle};
        case GateType::Ry:     return {GateType::Ry, op.q0, 0, -op.angle};
        case GateType::Rz:     return {GateType::Rz, op.q0, 0, -op.angle};
        case GateType::CPhase: return {GateType::CPhase, op.q0, op.q1, -op.angle};
        default:               return op;
    }
}

// Generate a random n-qubit circuit of `len` gates mixing all 11 single-qubit
// operations (65% weight) and all 4 two-qubit entangling/SWAP gates (35% weight).
qpu::Circuit random_circuit(std::size_t n, std::size_t len, std::mt19937_64& rng) {
    qpu::Circuit c(n);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<double> ang(-2.0 * qpu::kPi, 2.0 * qpu::kPi);
    std::uniform_int_distribution<std::size_t> qdist(0, n - 1);
    std::uniform_int_distribution<int> g1(0, 10);
    std::uniform_int_distribution<int> g2(0, 3);

    for (std::size_t i = 0; i < len; ++i) {
        if (u01(rng) < 0.65) {
            const std::size_t q = qdist(rng);
            switch (g1(rng)) {
                case 0:  c.h(q); break;
                case 1:  c.x(q); break;
                case 2:  c.y(q); break;
                case 3:  c.z(q); break;
                case 4:  c.s(q); break;
                case 5:  c.sdg(q); break;
                case 6:  c.t(q); break;
                case 7:  c.sx(q); break;
                case 8:  c.rx(q, ang(rng)); break;
                case 9:  c.ry(q, ang(rng)); break;
                default: c.rz(q, ang(rng)); break;
            }
        } else {
            const std::size_t a = qdist(rng);
            std::size_t b = qdist(rng);
            while (b == a) b = qdist(rng);
            switch (g2(rng)) {
                case 0:  c.cnot(a, b); break;
                case 1:  c.cz(a, b); break;
                case 2:  c.cphase(a, b, ang(rng)); break;
                default: c.swap(a, b); break;
            }
        }
    }
    return c;
}

} // namespace

int main() {
    // Compile-time verification that adjoint() and matmul() are strictly ISO C++20 constexpr
    // (portable across GCC, Clang, and MSVC STL without non-standard constexpr std::complex ops).
    constexpr auto sx_unitary_check = qpu::gates::matmul(qpu::gates::adjoint(qpu::gates::SX()), qpu::gates::SX());
    static_assert(sx_unitary_check[0][0].real() > 0.999999 && sx_unitary_check[0][0].real() < 1.000001);
    static_assert(sx_unitary_check[0][1].real() > -1e-9 && sx_unitary_check[0][1].real() < 1e-9);

    std::random_device rd;
    const std::uint64_t seed = (static_cast<std::uint64_t>(rd()) << 32) ^
        static_cast<std::uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count());
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<double> ang_dist(-2.0 * qpu::kPi, 2.0 * qpu::kPi);

    std::cout << "Live C++20 Dynamic Property Verification (entropy seed=" << seed << ")\n";
    int failures = 0;
    auto check = [&](bool cond, const std::string& label) {
        if (!cond) {
            ++failures;
            std::cerr << "  [FAIL] " << label << "\n";
        }
    };

    // 1. Randomized Unitarity over 200 continuous rotation angles
    bool all_unitary = true;
    for (int i = 0; i < 200; ++i) {
        const double a = ang_dist(rng);
        if (!qpu::gates::is_unitary(qpu::gates::Rx(a)) ||
            !qpu::gates::is_unitary(qpu::gates::Ry(a)) ||
            !qpu::gates::is_unitary(qpu::gates::Rz(a))) {
            all_unitary = false;
        }
    }
    check(all_unitary, "Continuous rotation unitarity");

    // 2. Randomized Unitary Reversibility & Norm Conservation (200 circuits, n=2..8) + Random Toffoli
    double max_rev_err = 0.0;
    double max_norm_err = 0.0;
    std::size_t rev_ops = 0;
    for (int trial = 0; trial < 200; ++trial) {
        const std::size_t n = 2 + static_cast<std::size_t>(trial % 7);
        const std::size_t len = 12 + static_cast<std::size_t>(trial % 25);
        const auto c = random_circuit(n, len, rng);
        rev_ops += c.ops().size();

        qpu::Statevector sv(n);
        sv.run(c);
        max_norm_err = std::max(max_norm_err, std::abs(sv.norm_squared() - 1.0));

        qpu::Circuit c_inv(n);
        for (auto it = c.ops().rbegin(); it != c.ops().rend(); ++it) {
            c_inv.add(invert_op(*it));
        }
        sv.run(c_inv);
        max_rev_err = std::max(max_rev_err, std::abs(sv.probabilities()[0] - 1.0));
    }
    // Exact Toffoli truth-table, amplitude-permutation, and involution check
    double max_toff_err = 0.0;
    for (int trial = 0; trial < 30; ++trial) {
        std::vector<std::size_t> q = {0, 1, 2, 3};
        std::shuffle(q.begin(), q.end(), rng);
        const std::size_t c1 = q[0], c2 = q[1], tgt = q[2];
        const std::size_t m1 = std::size_t{1} << c1;
        const std::size_t m2 = std::size_t{1} << c2;
        const std::size_t mt = std::size_t{1} << tgt;

        // 1) Exhaustive 16-state computational basis truth table on first 5 random wire triples
        if (trial < 5) {
            for (std::size_t x = 0; x < 16; ++x) {
                qpu::Statevector sv_b(4);
                for (std::size_t b = 0; b < 4; ++b) {
                    if ((x >> b) & 1U) sv_b.apply_x(b);
                }
                sv_b.apply_toffoli(c1, c2, tgt);
                const std::size_t expected_idx = ((x & m1) && (x & m2)) ? (x ^ mt) : x;
                for (std::size_t i = 0; i < 16; ++i) {
                    const qpu::Complex target_amp = (i == expected_idx) ? qpu::Complex{1.0, 0.0} : qpu::Complex{0.0, 0.0};
                    max_toff_err = std::max(max_toff_err, std::abs(sv_b.amplitudes()[i] - target_amp));
                }
            }
        }

        // 2) Exact complex-amplitude permutation & involution on random 4-qubit superpositions
        qpu::Statevector sv(4);
        sv.run(random_circuit(4, 10, rng));
        const auto amps_before = sv.amplitudes();
        sv.apply_toffoli(c1, c2, tgt);
        const auto& amps_mid = sv.amplitudes();
        for (std::size_t i = 0; i < 16; ++i) {
            const std::size_t src = ((i & m1) && (i & m2)) ? (i ^ mt) : i;
            max_toff_err = std::max(max_toff_err, std::abs(amps_mid[i] - amps_before[src]));
        }
        sv.apply_toffoli(c1, c2, tgt);
        for (std::size_t i = 0; i < 16; ++i) {
            max_toff_err = std::max(max_toff_err, std::abs(sv.amplitudes()[i] - amps_before[i]));
        }
    }
    check(max_rev_err < 1e-11 && max_norm_err < 1e-12 && max_toff_err < 1e-13,
          "Statevector reversibility, norm conservation, and exact Toffoli permutation");

    // 3. Live Transpiler Routing & Native-Gate Equivalence (150 random circuits across 3 topologies)
    double max_tr_err = 0.0;
    std::size_t total_routed_swaps = 0;
    bool all_edges_and_native_valid = true;
    for (int trial = 0; trial < 150; ++trial) {
        const std::size_t n = 2 + static_cast<std::size_t>(trial % 5);
        const auto c = random_circuit(n, 18, rng);
        qpu::Statevector sv_log(n);
        sv_log.run(c);
        const auto p_log = sv_log.probabilities();

        const auto map = (trial % 3 == 0) ? qpu::CouplingMap::heavy_hex_7()
                       : (trial % 3 == 1) ? qpu::CouplingMap::linear_chain(n)
                                          : qpu::CouplingMap::all_to_all(n);
        const auto tr = qpu::Transpiler::transpile_to_ibm_native(c, map);
        total_routed_swaps += tr.after.inserted_swaps;

        if (tr.after.total_gates != tr.native_circuit.ops().size()) {
            all_edges_and_native_valid = false;
        }
        for (const auto& op : tr.native_circuit.ops()) {
            const bool is_native = (op.type == qpu::GateType::Rz || op.type == qpu::GateType::SX ||
                                    op.type == qpu::GateType::X  || op.type == qpu::GateType::CNOT);
            if (!is_native) all_edges_and_native_valid = false;
            if (op.type == qpu::GateType::CNOT && !map.connected(op.q0, op.q1)) {
                all_edges_and_native_valid = false;
            }
        }

        qpu::Statevector sv_phys(map.num_qubits);
        sv_phys.run(tr.native_circuit);
        const auto p_phys = sv_phys.probabilities();

        std::vector<double> p_mapped(std::size_t{1} << n, 0.0);
        for (std::size_t idx = 0; idx < p_phys.size(); ++idx) {
            std::size_t l_idx = 0;
            for (std::size_t lq = 0; lq < n; ++lq) {
                if ((idx >> tr.logical_to_physical[lq]) & 1U) l_idx |= (std::size_t{1} << lq);
            }
            p_mapped[l_idx] += p_phys[idx];
        }
        for (std::size_t i = 0; i < p_log.size(); ++i) {
            max_tr_err = std::max(max_tr_err, std::abs(p_log[i] - p_mapped[i]));
        }
    }
    check(all_edges_and_native_valid && max_tr_err < 1e-11,
          "Transpiler native-basis, coupling-edge, and probability equivalence");

    // 4. Open-System CPTP & Kraus Completeness across 200 random parameter probes
    bool kraus_ok = true;
    double max_tr_drift = 0.0;
    double min_psd_det = 1.0;
    double max_purity = 0.0;
    int rejected_unphysical = 0;
    double max_thermal_err = 0.0;
    double max_depol_err = 0.0;

    for (int trial = 0; trial < 200; ++trial) {
        const double p = u01(rng);
        const double lam = u01(rng) * (4.0 / 3.0);
        try {
            if (!qpu::noise::verify_kraus_completeness(qpu::noise::bit_flip(p)) ||
                !qpu::noise::verify_kraus_completeness(qpu::noise::phase_flip(p)) ||
                !qpu::noise::verify_kraus_completeness(qpu::noise::bit_phase_flip(p)) ||
                !qpu::noise::verify_kraus_completeness(qpu::noise::depolarizing_pauli_p(p)) ||
                !qpu::noise::verify_kraus_completeness(qpu::noise::depolarizing_qiskit_lambda(lam)) ||
                !qpu::noise::verify_kraus_completeness(qpu::noise::amplitude_damping(p)) ||
                !qpu::noise::verify_kraus_completeness(qpu::noise::phase_damping(p))) {
                kraus_ok = false;
            }
        } catch (const std::exception&) {
            kraus_ok = false;
        }

        const double theta = u01(rng) * qpu::kPi;
        const double t1 = 10.0 + u01(rng) * 200.0;
        const double t2 = 5.0 + u01(rng) * (1.99 * t1 - 5.0);
        const double delay = u01(rng) * 400.0;

        qpu::DensityMatrix dm(1);
        dm.apply_single_qubit(0, qpu::gates::Ry(theta));
        dm.apply_thermal_relaxation(0, t1, t2, delay);

        max_tr_drift = std::max(max_tr_drift, std::abs(std::real(dm.trace()) - 1.0));
        max_purity = std::max(max_purity, dm.purity());
        const double det = std::real(dm.at(0, 0) * dm.at(1, 1) - dm.at(0, 1) * dm.at(1, 0));
        min_psd_det = std::min(min_psd_det, det);

        // Analytic T1/T2 decay check
        const double p1_init = std::pow(std::sin(theta * 0.5), 2);
        const double coh_init = std::abs(std::sin(theta * 0.5) * std::cos(theta * 0.5));
        const double expected_p1 = p1_init * std::exp(-delay / t1);
        const double expected_coh = coh_init * std::exp(-delay / t2);
        max_thermal_err = std::max(max_thermal_err, std::abs(std::real(dm.at(1, 1)) - expected_p1));
        max_thermal_err = std::max(max_thermal_err, std::abs(std::abs(dm.at(0, 1)) - expected_coh));

        // Analytic depolarizing convention check: Qiskit lambda vs Pauli p = 3*lambda/4
        try {
            qpu::DensityMatrix dm_q(1), dm_p(1);
            dm_q.apply_single_qubit(0, qpu::gates::Ry(theta));
            dm_p.apply_single_qubit(0, qpu::gates::Ry(theta));
            const qpu::Matrix2x2 rho0 = {{{dm_q.at(0,0), dm_q.at(0,1)}, {dm_q.at(1,0), dm_q.at(1,1)}}};
            dm_q.apply_kraus(0, qpu::noise::depolarizing_qiskit_lambda(lam));
            dm_p.apply_kraus(0, qpu::noise::depolarizing_pauli_p(0.75 * lam));
            for (std::size_t r = 0; r < 2; ++r) {
                for (std::size_t c_i = 0; c_i < 2; ++c_i) {
                    const qpu::Complex target_val = (1.0 - lam) * rho0[r][c_i] + ((r == c_i) ? (0.5 * lam) : 0.0);
                    max_depol_err = std::max(max_depol_err, std::abs(dm_q.at(r, c_i) - target_val));
                    max_depol_err = std::max(max_depol_err, std::abs(dm_q.at(r, c_i) - dm_p.at(r, c_i)));
                }
            }
        } catch (const std::exception&) {
            kraus_ok = false;
        }
    }
    for (int trial = 0; trial < 25; ++trial) {
        const double t1 = 10.0 + u01(rng) * 100.0;
        const double t2 = 2.05 * t1 + u01(rng) * 50.0;
        try {
            qpu::DensityMatrix dm(1);
            dm.apply_thermal_relaxation(0, t1, t2, 10.0);
        } catch (const std::invalid_argument&) {
            ++rejected_unphysical;
        }
    }
    // Functional closed-form checks on all 5 single-qubit noise factories (bit_flip, phase_flip,
    // bit_phase_flip, amplitude_damping, phase_damping) plus large-unit scale invariance (t ~ 1e15).
    double max_chan_err = 0.0;
    for (int trial = 0; trial < 20; ++trial) {
        const double th = 0.2 + u01(rng) * (qpu::kPi - 0.4);
        const double p = 0.05 + u01(rng) * 0.9;
        const double r00 = std::pow(std::cos(th * 0.5), 2);
        const double r11 = std::pow(std::sin(th * 0.5), 2);
        const double r01 = std::sin(th * 0.5) * std::cos(th * 0.5);

        // bit_flip: (1-p)*rho + p*(X rho X)
        {
            qpu::DensityMatrix dm(1);
            dm.apply_single_qubit(0, qpu::gates::Ry(th));
            dm.apply_kraus(0, qpu::noise::bit_flip(p));
            max_chan_err = std::max(max_chan_err, std::abs(std::real(dm.at(0, 0)) - ((1.0 - p) * r00 + p * r11)));
            max_chan_err = std::max(max_chan_err, std::abs(std::real(dm.at(0, 1)) - r01));
        }
        // phase_flip: (1-p)*rho + p*(Z rho Z) -> diagonals invariant, off-diagonals scaled by (1 - 2p)
        {
            qpu::DensityMatrix dm(1);
            dm.apply_single_qubit(0, qpu::gates::Ry(th));
            dm.apply_kraus(0, qpu::noise::phase_flip(p));
            max_chan_err = std::max(max_chan_err, std::abs(std::real(dm.at(0, 0)) - r00));
            max_chan_err = std::max(max_chan_err, std::abs(std::real(dm.at(0, 1)) - (1.0 - 2.0 * p) * r01));
        }
        // bit_phase_flip: (1-p)*rho + p*(Y rho Y) -> swaps diagonals, flips sign of real off-diagonals
        {
            qpu::DensityMatrix dm(1);
            dm.apply_single_qubit(0, qpu::gates::Ry(th));
            dm.apply_kraus(0, qpu::noise::bit_phase_flip(p));
            max_chan_err = std::max(max_chan_err, std::abs(std::real(dm.at(0, 0)) - ((1.0 - p) * r00 + p * r11)));
            max_chan_err = std::max(max_chan_err, std::abs(std::real(dm.at(0, 1)) - (1.0 - 2.0 * p) * r01));
        }
        // amplitude_damping(gamma): rho11 -> (1-gamma)*rho11, rho01 -> sqrt(1-gamma)*rho01
        {
            qpu::DensityMatrix dm(1);
            dm.apply_single_qubit(0, qpu::gates::Ry(th));
            dm.apply_kraus(0, qpu::noise::amplitude_damping(p));
            max_chan_err = std::max(max_chan_err, std::abs(std::real(dm.at(1, 1)) - (1.0 - p) * r11));
            max_chan_err = std::max(max_chan_err, std::abs(std::real(dm.at(0, 1)) - std::sqrt(1.0 - p) * r01));
        }
        // phase_damping(lambda): rho11 invariant, rho01 -> sqrt(1-lambda)*rho01
        {
            qpu::DensityMatrix dm(1);
            dm.apply_single_qubit(0, qpu::gates::Ry(th));
            dm.apply_kraus(0, qpu::noise::phase_damping(p));
            max_chan_err = std::max(max_chan_err, std::abs(std::real(dm.at(1, 1)) - r11));
            max_chan_err = std::max(max_chan_err, std::abs(std::real(dm.at(0, 1)) - std::sqrt(1.0 - p) * r01));
        }
    }
    // Scale-invariant large-time-unit check (ensures dimensionless x_phi = duration/T_phi is not dropped).
    {
        qpu::DensityMatrix dm_big(1);
        dm_big.apply_single_qubit(0, qpu::gates::H());
        dm_big.apply_thermal_relaxation(0, 2e15, 1e15, 1e15);
        max_chan_err = std::max(max_chan_err, std::abs(std::abs(dm_big.at(0, 1)) - 0.5 * std::exp(-1.0)));
    }
    check(kraus_ok && max_tr_drift < 1e-12 && min_psd_det >= -1e-12 &&
          max_purity <= 1.0 + 1e-12 && rejected_unphysical == 25 &&
          max_thermal_err < 1e-13 && max_depol_err < 1e-13 && max_chan_err < 1e-13,
          "Open-system Kraus completeness, analytic T1/T2 decay, 5 noise factories, and depolarizing conversion");

    // 5. Live Randomized 3-Qubit Bit-Flip QEC (100 random continuous states)
    double min_qec_fid = 1.0;
    bool qec_diag_ok = true;
    for (int trial = 0; trial < 100; ++trial) {
        const double theta = u01(rng) * qpu::kPi;
        const int err_q = static_cast<int>(rng() % 4) - 1;
        const auto res = qpu::run_three_qubit_bitflip_qec(theta, err_q, rng);
        if (res.diagnosed_qubit != err_q) qec_diag_ok = false;
        min_qec_fid = std::min(min_qec_fid, res.logical_fidelity);
    }
    check(qec_diag_ok && min_qec_fid > 1.0 - 1e-12, "Randomized 3-qubit bit-flip QEC");

    // 6. Live Randomized Deutsch-Jozsa (both constant and balanced affine) & Grover
    double max_dj_err = 0.0;
    for (std::size_t n = 3; n <= 5; ++n) {
        for (int c_val : {0, 1}) {
            const auto probs_const = qpu::algo::deutsch_jozsa_probabilities(
                n, [c_val](std::size_t) { return c_val; });
            max_dj_err = std::max(max_dj_err, std::abs(probs_const[0] - 1.0));
        }
    }
    for (int trial = 0; trial < 20; ++trial) {
        const std::size_t n = 3 + static_cast<std::size_t>(trial % 3); // n = 3..5
        const std::size_t s = 1 + static_cast<std::size_t>(rng() % ((std::size_t{1} << n) - 1));
        const int b = static_cast<int>(rng() & 1U);
        const auto probs = qpu::algo::deutsch_jozsa_probabilities(n, [s, b](std::size_t x) {
            return (static_cast<int>(std::popcount(static_cast<std::uint64_t>(x & s))) + b) & 1;
        });
        max_dj_err = std::max(max_dj_err, std::abs(probs[s] - 1.0));
        max_dj_err = std::max(max_dj_err, probs[0]);
    }
    double max_grover_err = 0.0;
    for (int trial = 0; trial < 30; ++trial) {
        const std::size_t n = 4 + static_cast<std::size_t>(trial % 3); // n = 4..6
        const std::size_t N = std::size_t{1} << n;
        const std::size_t target = static_cast<std::size_t>(rng() % N);
        const std::size_t k = static_cast<std::size_t>(rng() % 17);
        const double p_sim = qpu::algo::grover_target_probability(n, target, k);
        const double theta = std::asin(1.0 / std::sqrt(static_cast<double>(N)));
        const double p_ana = std::pow(std::sin((2.0 * static_cast<double>(k) + 1.0) * theta), 2);
        max_grover_err = std::max(max_grover_err, std::abs(p_sim - p_ana));
    }
    check(max_dj_err < 1e-12 && max_grover_err < 1e-12,
          "Randomized Deutsch-Jozsa affine oracles and Grover rotation");

    // 7. Live Genuine Statevector QPE Order Finding across random coprime bases (N=15, 21)
    bool qpe_ok = true;
    int qpe_trials = 0;
    for (std::uint64_t N : {std::uint64_t{15}, std::uint64_t{21}}) {
        std::vector<std::uint64_t> coprimes;
        for (std::uint64_t a = 2; a < N; ++a) {
            if (std::gcd(a, N) == 1) coprimes.push_back(a);
        }
        std::shuffle(coprimes.begin(), coprimes.end(), rng);
        const std::size_t t = (N == 15) ? 8 : 10;
        for (std::size_t idx = 0; idx < std::min<std::size_t>(3, coprimes.size()); ++idx) {
            const std::uint64_t a = coprimes[idx];
            const auto probs = qpu::algo::qpe_order_finding_distribution(a, N, t);
            std::vector<std::pair<std::uint64_t, std::size_t>> peaks;
            for (std::size_t m = 0; m < probs.size(); ++m) {
                if (probs[m] > 0.02) {
                    peaks.push_back({m, static_cast<std::size_t>(probs[m] * 10000)});
                }
            }
            std::sort(peaks.begin(), peaks.end(), [](auto& x, auto& y) { return x.second > y.second; });
            const auto r_opt = qpu::algo::recover_order(peaks, a, N, t);
            if (!r_opt || qpu::algo::mod_pow(a, *r_opt, N) != 1) {
                qpe_ok = false;
            } else {
                // Verify minimality of recovered order
                for (std::uint64_t d = 1; d < *r_opt; ++d) {
                    if (qpu::algo::mod_pow(a, d, N) == 1) qpe_ok = false;
                }
            }
            ++qpe_trials;
        }
    }
    // Explicitly verify shor_postprocess factor extraction, classical retry paths, and 64-bit mod_pow.
    const auto sp15 = qpu::algo::shor_postprocess(7, 15, 4);
    const auto sp21 = qpu::algo::shor_postprocess(2, 21, 6);
    const auto sp21_triv = qpu::algo::shor_postprocess(5, 21, 6);
    const auto sp_odd = qpu::algo::shor_postprocess(2, 7, 3);
    const auto sp_bad_r = qpu::algo::shor_postprocess(2, 15, 3);
    const std::uint64_t big_mod = 1000000000039ULL;
    const bool big_mod_ok = (qpu::algo::mod_pow(1000000007ULL, 2, big_mod) == 13961000049ULL);
    const bool post_ok = sp15.success && (sp15.factor1 * sp15.factor2 == 15) &&
                         sp21.success && (sp21.factor1 * sp21.factor2 == 21) &&
                         !sp21_triv.success && !sp_odd.success && !sp_bad_r.success && big_mod_ok;
    check(qpe_ok && post_ok, "Statevector QPE (permutation oracle) order finding and Shor post-processing");

    // 8. Live BB84 QBER: deterministic extremes (q=0, q=1) + 5 randomized rates in [0.05, 1.0]
    // Restricting random q_eve >= 0.05 guarantees expected errors >= 125 so Gaussian z-bounds hold
    // without Poisson-regime flakiness near q_eve = 0.
    const auto bb84_clean = qpu::algo::simulate_bb84(20000, 0.0, rng);
    const auto bb84_full = qpu::algo::simulate_bb84(20000, 1.0, rng);
    double max_bb84_z = 0.0;
    for (int trial = 0; trial < 5; ++trial) {
        const double q_eve = 0.05 + 0.95 * u01(rng);
        const auto rep = qpu::algo::simulate_bb84(20000, q_eve, rng);
        const double expected = 0.25 * q_eve;
        const double sigma = std::sqrt(expected * (1.0 - expected) /
                                       static_cast<double>(rep.sifted_bits));
        const double z = std::abs(rep.qber - expected) / sigma;
        max_bb84_z = std::max(max_bb84_z, z);
    }
    check(bb84_clean.qber == 0.0 && !bb84_clean.aborted && bb84_full.aborted && max_bb84_z < 4.5,
          "Randomized BB84 QBER within statistical bound of q/4");


    // 9. QFT vs Exact DFT Matrix (Full Complex Amplitudes)
    double max_qft_amp_err = 0.0;
    for (std::size_t n = 2; n <= 6; ++n) {
        const std::size_t N = std::size_t{1} << n;
        const auto prep_c = random_circuit(n, 10, rng);
        qpu::Statevector sv_in(n);
        sv_in.run(prep_c);
        const auto in_amps = sv_in.amplitudes();

        sv_in.run(qpu::algo::build_qft_circuit(n, true));
        const auto& out_amps = sv_in.amplitudes();

        const double inv_sqrtN = 1.0 / std::sqrt(static_cast<double>(N));
        for (std::size_t y = 0; y < N; ++y) {
            qpu::Complex expected{0.0, 0.0};
            for (std::size_t x = 0; x < N; ++x) {
                const double phase = 2.0 * qpu::kPi * static_cast<double>(x * y) / static_cast<double>(N);
                expected += in_amps[x] * std::polar(inv_sqrtN, phase);
            }
            max_qft_amp_err = std::max(max_qft_amp_err, std::abs(out_amps[y] - expected));
        }
    }
    check(max_qft_amp_err < 1e-13, "QFT complex amplitude agreement with exact DFT matrix");

    // 10. Teleportation Feed-Forward & Haar-Averaged Thermal Fidelity
    double max_tele_ideal_err = 0.0;
    for (int trial = 0; trial < 20; ++trial) {
        const auto prep = qpu::gates::matmul(qpu::gates::Rz(ang_dist(rng)), qpu::gates::Ry(ang_dist(rng)));
        const double f_ideal = qpu::algo::teleportation_fidelity_thermal(prep, 100.0, 100.0, 0.0, true);
        max_tele_ideal_err = std::max(max_tele_ideal_err, std::abs(f_ideal - 1.0));
    }
    double max_tele_avg_err = 0.0;
    for (int trial = 0; trial < 50; ++trial) {
        const double t1 = 20.0 + u01(rng) * 180.0;
        const double t2 = 10.0 + u01(rng) * (1.99 * t1 - 10.0);
        const double delay = u01(rng) * 250.0;
        const double f_sim = qpu::algo::teleportation_average_fidelity_thermal(t1, t2, delay, true);
        const double f_ana = 0.5 + (1.0 / 6.0) * std::exp(-delay / t1) + (1.0 / 3.0) * std::exp(-delay / t2);
        max_tele_avg_err = std::max(max_tele_avg_err, std::abs(f_sim - f_ana));
    }
    const double f_ablation = qpu::algo::teleportation_average_fidelity_thermal(150.0, 120.0, 0.0, false);
    check(max_tele_ideal_err < 1e-13 && max_tele_avg_err < 1e-13 && std::abs(f_ablation - 0.5) < 1e-13,
          "Teleportation feed-forward recovery, Haar-averaged thermal formula, and no-classical-bits ablation");


    // 11. Multi-Qubit DensityMatrix::apply_cnot Equivalence & NaN Parameter Rejection
    double max_dm_cnot_err = 0.0;
    for (int trial = 0; trial < 40; ++trial) {
        const std::size_t n = 2 + static_cast<std::size_t>(trial % 3); // n = 2..4
        const auto prep_c = random_circuit(n, 8, rng);
        qpu::Statevector sv_ref(n);
        sv_ref.run(prep_c);
        auto dm = qpu::DensityMatrix::from_statevector(sv_ref);

        std::size_t c = static_cast<std::size_t>(rng() % n);
        std::size_t t = static_cast<std::size_t>(rng() % n);
        while (t == c) t = static_cast<std::size_t>(rng() % n);

        sv_ref.apply_cnot(c, t);
        dm.apply_cnot(c, t);
        const auto dm_ref = qpu::DensityMatrix::from_statevector(sv_ref);

        for (std::size_t r = 0; r < dm.dim(); ++r) {
            for (std::size_t col = 0; col < dm.dim(); ++col) {
                max_dm_cnot_err = std::max(max_dm_cnot_err, std::abs(dm.at(r, col) - dm_ref.at(r, col)));
            }
        }
    }
    int nan_rejected = 0;
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    try { (void)qpu::noise::bit_flip(qnan); } catch (const std::invalid_argument&) { ++nan_rejected; }
    try { (void)qpu::noise::depolarizing_qiskit_lambda(qnan); } catch (const std::invalid_argument&) { ++nan_rejected; }
    try { (void)qpu::noise::amplitude_damping(qnan); } catch (const std::invalid_argument&) { ++nan_rejected; }
    try {
        qpu::DensityMatrix dm(1);
        dm.apply_thermal_relaxation(0, qnan, 50.0, 10.0);
    } catch (const std::invalid_argument&) { ++nan_rejected; }
    try {
        qpu::DensityMatrix dm(1);
        dm.apply_thermal_relaxation(0, 50.0, 50.0, qnan);
    } catch (const std::invalid_argument&) { ++nan_rejected; }
    check(max_dm_cnot_err < 1e-13 && nan_rejected == 5,
          "Multi-qubit DensityMatrix::apply_cnot equivalence and NaN parameter rejection");


    // 12. Post-Measurement Collapse, Renormalization (p not in {0,1}), and Exact Projection
    double max_meas_norm_err = 0.0;
    double max_meas_proj_err = 0.0;
    int nontrivial_meas = 0;
    for (int trial = 0; trial < 100; ++trial) {
        const std::size_t n = 1 + static_cast<std::size_t>(trial % 5); // n = 1..5
        qpu::Statevector sv(n);
        if (n == 1) {
            const double th = 0.5 + u01(rng) * (qpu::kPi - 1.0); // p0 in [~0.06, ~0.94]
            sv.apply_single_qubit(0, qpu::gates::Ry(th));
        } else {
            // Seed every qubit into a non-trivial superposition before random gates so
            // random collapses overwhelmingly exercise p not in {0, 1} without CI flakiness.
            for (std::size_t q = 0; q < n; ++q) {
                sv.apply_single_qubit(q, qpu::gates::Ry(0.6 + u01(rng) * (qpu::kPi - 1.2)));
            }
            sv.run(random_circuit(n, 10, rng));
        }
        const std::size_t q_meas = static_cast<std::size_t>(rng() % n);
        const double p0 = sv.probability_of_qubit(q_meas, 0);
        const double p1 = sv.probability_of_qubit(q_meas, 1);
        const auto amps_before = sv.amplitudes();

        const int outcome = sv.measure_qubit(q_meas, rng);
        const double p_out = (outcome == 0) ? p0 : p1;
        if (p_out > 0.05 && p_out < 0.95) ++nontrivial_meas;

        max_meas_norm_err = std::max(max_meas_norm_err, std::abs(sv.norm_squared() - 1.0));
        max_meas_norm_err = std::max(max_meas_norm_err, std::abs(sv.probability_of_qubit(q_meas, outcome) - 1.0));
        max_meas_norm_err = std::max(max_meas_norm_err, sv.probability_of_qubit(q_meas, 1 - outcome));

        const double inv_sqrt_p = 1.0 / std::sqrt(p_out);
        const std::size_t mask = std::size_t{1} << q_meas;
        for (std::size_t i = 0; i < sv.dim(); ++i) {
            const int bit = ((i & mask) != 0) ? 1 : 0;
            const qpu::Complex expected = (bit == outcome) ? (amps_before[i] * inv_sqrt_p) : qpu::Complex{0.0, 0.0};
            max_meas_proj_err = std::max(max_meas_proj_err, std::abs(sv.amplitudes()[i] - expected));
        }
    }
    // Extreme-skew measurement edge cases (p1 = 0 and p1 ~ 1e-14): never collapse to zero norm.
    {
        qpu::Statevector sv_zero(1);
        const int m0 = sv_zero.measure_qubit(0, rng);
        max_meas_norm_err = std::max(max_meas_norm_err, std::abs(sv_zero.norm_squared() - 1.0));
        if (m0 != 0) max_meas_norm_err = 1.0;

        qpu::Statevector sv_tiny(1);
        sv_tiny.apply_single_qubit(0, qpu::gates::Ry(2e-7));
        (void)sv_tiny.measure_qubit(0, rng);
        max_meas_norm_err = std::max(max_meas_norm_err, std::abs(sv_tiny.norm_squared() - 1.0));
    }
    check(nontrivial_meas >= 50 && max_meas_norm_err < 1e-13 && max_meas_proj_err < 1e-13,
          "Mid-circuit measurement renormalization (p not in {0,1}) and exact projection");

    // 13. Metamorphic Testing (MorphQ-inspired algebraic invariants without external oracle)
    double max_mr_relabel_err = 0.0;
    double max_mr_id_err = 0.0;
    double max_mr_tensor_err = 0.0;

    // Qubit-relabeling equivariance (permuting wires commutes with execution)
    for (int trial = 0; trial < 40; ++trial) {
        const std::size_t n = 3 + static_cast<std::size_t>(trial % 3); // n = 3..5
        const auto c = random_circuit(n, 14, rng);
        std::vector<std::size_t> perm(n);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);

        qpu::Circuit c_perm(n);
        for (const auto& op : c.ops()) {
            qpu::GateOp mapped = op;
            mapped.q0 = perm[op.q0];
            if (op.is_two_qubit()) mapped.q1 = perm[op.q1];
            c_perm.add(mapped);
        }
        qpu::Statevector sv1(n), sv2(n);
        sv1.run(c);
        sv2.run(c_perm);
        for (std::size_t idx = 0; idx < sv1.dim(); ++idx) {
            std::size_t pidx = 0;
            for (std::size_t q = 0; q < n; ++q) {
                if ((idx >> q) & 1U) pidx |= (std::size_t{1} << perm[q]);
            }
            max_mr_relabel_err = std::max(max_mr_relabel_err, std::abs(sv1.amplitudes()[idx] - sv2.amplitudes()[pidx]));
        }
    }

    // Identity-pair insertion invariance (inserting G * G^dagger leaves amplitudes invariant)
    for (int trial = 0; trial < 40; ++trial) {
        const std::size_t n = 3 + static_cast<std::size_t>(trial % 3);
        const auto c = random_circuit(n, 12, rng);
        qpu::Circuit c_aug(n);
        for (const auto& op : c.ops()) {
            c_aug.add(op);
            const std::size_t q0 = static_cast<std::size_t>(rng() % n);
            std::size_t q1 = static_cast<std::size_t>(rng() % n);
            while (q1 == q0) q1 = static_cast<std::size_t>(rng() % n);
            switch (trial % 4) {
                case 0: c_aug.h(q0); c_aug.h(q0); break;
                case 1: c_aug.x(q0); c_aug.x(q0); break;
                case 2: c_aug.cnot(q0, q1); c_aug.cnot(q0, q1); break;
                default: {
                    const double th = ang_dist(rng);
                    c_aug.rz(q0, th); c_aug.rz(q0, -th);
                    break;
                }
            }
        }
        qpu::Statevector sv1(n), sv2(n);
        sv1.run(c);
        sv2.run(c_aug);
        for (std::size_t i = 0; i < sv1.dim(); ++i) {
            max_mr_id_err = std::max(max_mr_id_err, std::abs(sv1.amplitudes()[i] - sv2.amplitudes()[i]));
        }
    }

    // Separable tensor-product factorization (disjoint subcircuits yield psi_A (x) psi_B)
    for (int trial = 0; trial < 30; ++trial) {
        const std::size_t nA = 2, nB = 3;
        const auto cA = random_circuit(nA, 10, rng);
        const auto cB = random_circuit(nB, 10, rng);
        qpu::Circuit cAB(nA + nB);
        for (const auto& op : cA.ops()) cAB.add(op);
        for (const auto& op : cB.ops()) {
            qpu::GateOp shifted = op;
            shifted.q0 += nA;
            if (op.is_two_qubit()) shifted.q1 += nA;
            cAB.add(shifted);
        }
        qpu::Statevector svA(nA), svB(nB), svAB(nA + nB);
        svA.run(cA);
        svB.run(cB);
        svAB.run(cAB);
        for (std::size_t b = 0; b < svB.dim(); ++b) {
            for (std::size_t a = 0; a < svA.dim(); ++a) {
                const qpu::Complex prod = svA.amplitudes()[a] * svB.amplitudes()[b];
                const std::size_t idx = a | (b << nA);
                max_mr_tensor_err = std::max(max_mr_tensor_err, std::abs(svAB.amplitudes()[idx] - prod));
            }
        }
    }
    check(max_mr_relabel_err < 1e-13 && max_mr_id_err < 1e-13 && max_mr_tensor_err < 1e-13,
          "Metamorphic relations (qubit relabeling, identity insertion, tensor-product factorization)");

    // 14. API Boundary, Undefined-Behavior & Input-Validation Guards
    int guard_ok = 0;
    const int total_guards = 21;
    const double pinf = std::numeric_limits<double>::infinity();
    auto expect_throw = [&](auto&& fn) {
        try {
            fn();
        } catch (const std::invalid_argument&) {
            ++guard_ok;
        } catch (const std::out_of_range&) {
            ++guard_ok;
        } catch (const std::runtime_error&) {
            ++guard_ok;
        }
    };
    expect_throw([] { (void)qpu::Statevector(0); });
    expect_throw([] { (void)qpu::Statevector(27); });
    expect_throw([] { (void)qpu::Statevector(64); });
    expect_throw([] { (void)qpu::Statevector(100); });
    expect_throw([] { (void)qpu::DensityMatrix(0); });
    expect_throw([] { (void)qpu::DensityMatrix(9); });
    expect_throw([] { (void)qpu::DensityMatrix(20); });
    expect_throw([&] { (void)qpu::gates::Rx(qnan); });
    expect_throw([&] { (void)qpu::gates::Rz(pinf); });
    expect_throw([&] { qpu::Circuit c(2); c.ry(0, qnan); });
    expect_throw([&] { qpu::Statevector sv(2); sv.apply_cphase(0, 1, qnan); });
    expect_throw([] { qpu::Statevector sv(2); (void)sv.probability_of_qubit(0, 2); });
    expect_throw([] { qpu::DensityMatrix dm(1); dm.apply_kraus(0, {}); });
    expect_throw([] { qpu::DensityMatrix dm(2); dm.apply_cnot(0, 2); });
    expect_throw([] { auto cm = qpu::CouplingMap::linear_chain(3); cm.add_edge(1, 1); });
    expect_throw([] { qpu::CouplingMap cm{"Disc", 3, {{1}, {0}, {}}}; (void)cm.shortest_path(0, 2); });
    expect_throw([] { (void)qpu::algo::grover_target_probability(4, 16, 1); });
    expect_throw([] { (void)qpu::algo::mod_pow(2, 3, 0); });
    expect_throw([] { (void)qpu::algo::shor_postprocess(9, 9, 2); });
    expect_throw([] { (void)qpu::algo::teleportation_fidelity_thermal(qpu::gates::I(), 50.0, 120.0, 0.0, true); });
    expect_throw([] { qpu::CircuitMetrics m{}; (void)qpu::estimate_error_budget(m, -1.0, 50.0, 0.005); });

    // Confirm shift-safe behavior on wide bitstrings (width > 64) and large QFT IR circuits (n > 64).
    const bool wide_shift_ok = (qpu::Statevector::to_bitstring(5, 80).size() == 80) &&
                               (qpu::algo::build_qft_circuit(70, false).ops().size() == 70 + (70 * 69) / 2);

    const qpu::Matrix2x2 nan_mat = {{{qpu::Complex{qnan, 0.0}, qpu::Complex{0.0, 0.0}},
                                     {qpu::Complex{0.0, 0.0}, qpu::Complex{1.0, 0.0}}}};
    const bool nan_unitary_rejected = !qpu::gates::is_unitary(nan_mat);
    check(guard_ok == total_guards && nan_unitary_rejected && wide_shift_ok,
          "API boundary, constructor UB, NaN/Inf angle, empty Kraus, and OOB guards");

    // 15. Bell/GHZ Entanglement & Dual-Path Shot Histogram Calibration (dim <= 65536 and dim > 65536)
    qpu::Statevector sv_ghz(5);
    sv_ghz.apply_h(0);
    for (std::size_t q = 0; q + 1 < 5; ++q) sv_ghz.apply_cnot(q, q + 1);
    const double ghz_err = std::max(
        std::abs(sv_ghz.amplitudes()[0] - qpu::Complex{qpu::kInvSqrt2, 0.0}),
        std::abs(sv_ghz.amplitudes()[31] - qpu::Complex{qpu::kInvSqrt2, 0.0}));
    const auto empty_counts = sv_ghz.sample_counts(0, rng);
    const auto ghz_counts = sv_ghz.sample_counts(20000, rng);
    const std::size_t c00000 = ghz_counts.count("00000") ? ghz_counts.at("00000") : 0;
    const std::size_t c11111 = ghz_counts.count("11111") ? ghz_counts.at("11111") : 0;
    const double ghz_z = std::abs(static_cast<double>(c00000) / 20000.0 - 0.5) / std::sqrt(0.25 / 20000.0);

    // Exercise the sparse unordered_map histogram branch (n = 17 => dim = 131072 > 65536)
    qpu::Statevector sv_large(17);
    sv_large.apply_h(0);
    for (std::size_t q = 0; q + 1 < 17; ++q) sv_large.apply_cnot(q, q + 1);
    const auto large_counts = sv_large.sample_counts(2000, rng);
    const std::size_t large_sum = std::accumulate(
        large_counts.begin(), large_counts.end(), std::size_t{0},
        [](std::size_t acc, const auto& kv) { return acc + kv.second; });
    const bool large_ghz_only = (large_counts.size() == 2 && large_sum == 2000 &&
                                 large_counts.count("00000000000000000") == 1 &&
                                 large_counts.count("11111111111111111") == 1);
    check(ghz_err < 1e-14 && empty_counts.empty() && (c00000 + c11111 == 20000) &&
          ghz_z < 4.5 && large_ghz_only,
          "GHZ entanglement and dual-path sample_counts histogram calibration");

    // 16. Deterministic Transpilation Budget, Error-Budget Model & Teleportation Bisection
    const auto qft4 = qpu::algo::build_qft_circuit(4, true);
    const auto tr_a2a = qpu::Transpiler::transpile_to_ibm_native(qft4, qpu::CouplingMap::all_to_all(4));
    const auto tr_lin = qpu::Transpiler::transpile_to_ibm_native(qft4, qpu::CouplingMap::linear_chain(4));
    const auto tr_hex = qpu::Transpiler::transpile_to_ibm_native(qft4, qpu::CouplingMap::heavy_hex_7());
    const auto eb_a2a = qpu::estimate_error_budget(tr_a2a.after, 100.0, 50.0, 0.005);
    const auto eb_lin = qpu::estimate_error_budget(tr_lin.after, 100.0, 50.0, 0.005);
    const auto eb_hex = qpu::estimate_error_budget(tr_hex.after, 100.0, 50.0, 0.005);
    const auto eb_coh = qpu::estimate_error_budget(tr_lin.after, 1.0, 50.0, 1e-6);
    const bool tr_counts_ok =
        (tr_a2a.after.total_gates == 48 && tr_a2a.after.two_qubit_gates == 18 && tr_a2a.after.inserted_swaps == 0) &&
        (tr_lin.after.total_gates == 78 && tr_lin.after.two_qubit_gates == 48 && tr_lin.after.inserted_swaps == 10) &&
        (tr_hex.after.total_gates == 63 && tr_hex.after.two_qubit_gates == 33 && tr_hex.after.inserted_swaps == 5) &&
        (std::abs(eb_a2a.prob_error_free - std::pow(0.995, 18.0)) < 1e-14 && eb_a2a.bottleneck == "2Q gate error") &&
        (std::abs(eb_lin.prob_error_free - std::pow(0.995, 48.0)) < 1e-14 && eb_lin.bottleneck == "2Q gate error") &&
        (std::abs(eb_hex.prob_error_free - std::pow(0.995, 33.0)) < 1e-14 && eb_hex.bottleneck == "2Q gate error") &&
        (eb_coh.bottleneck == "T2 coherence");
    double max_bisect_err = 0.0;
    for (const auto [t1, t2] : std::array<std::pair<double, double>, 3>{{{50.0, 70.0}, {150.0, 120.0}, {150.0, 30.0}}}) {
        const double t_root = qpu::algo::solve_teleportation_max_delay(t1, t2, 2.0 / 3.0, 80);
        const double f_root = qpu::algo::teleportation_average_fidelity_thermal(t1, t2, t_root, true);
        max_bisect_err = std::max(max_bisect_err, std::abs(f_root - 2.0 / 3.0));
    }
    check(tr_counts_ok && max_bisect_err < 1e-12,
          "Deterministic 4Q QFT transpilation counts, error budget, and teleportation coherence ceiling bisection");

    std::cout << std::scientific << std::setprecision(3);
    std::cout << "  [1] Continuous rotation unitarity (200 angles): " << (all_unitary ? "OK" : "FAIL") << "\n";
    std::cout << "  [2] Reversibility & norm (200 circuits, " << rev_ops << " gates): "
              << "max |P(0)-1|=" << max_rev_err << ", max ||psi|^2-1|=" << max_norm_err
              << ", Toffoli err=" << max_toff_err << "\n";
    std::cout << "  [3] Transpiler routing (150 circuits, " << total_routed_swaps << " SWAPs): "
              << "max L_inf=" << max_tr_err << ", native/edges=" << (all_edges_and_native_valid ? "OK" : "FAIL") << "\n";
    std::cout << "  [4] Open-system CPTP (200 probes): "
              << "max |Tr-1|=" << max_tr_drift << ", min det(rho)=" << min_psd_det
              << ", max purity=" << std::fixed << std::setprecision(6) << max_purity
              << ", T2>2T1 rejected=" << rejected_unphysical << "/25\n";
    std::cout << "  [5] Mid-circuit 3Q QEC (100 random states): min F="
              << std::setprecision(12) << min_qec_fid << "\n";
    std::cout << std::scientific << std::setprecision(3);
    std::cout << "  [6] Randomized DJ (20) & Grover (30): max DJ err=" << max_dj_err
              << ", max Grover err=" << max_grover_err << "\n";
    std::cout << "  [7] Statevector QPE permutation oracle (" << qpe_trials << " random coprime bases): "
              << (qpe_ok ? "OK" : "FAIL") << "\n";
    std::cout << "  [8] Randomized BB84 (5 random Eve rates): max z-score="
              << std::fixed << std::setprecision(2) << max_bb84_z << " sigma\n";
    std::cout << std::scientific << std::setprecision(3);
    std::cout << "  [9] QFT vs exact DFT (n=2..6, full complex amps): max |err|=" << max_qft_amp_err << "\n";
    std::cout << "  [10] Teleportation (20 ideal + 50 Haar-avg thermal + ablation): ideal_err=" << max_tele_ideal_err
              << ", avg_err=" << max_tele_avg_err << ", ablation_F=" << std::fixed << std::setprecision(6) << f_ablation << "\n";
    std::cout << std::scientific << std::setprecision(3);
    std::cout << "       Analytic open-system checks: max T1/T2 err=" << max_thermal_err
              << ", max depol(lambda<->p) err=" << max_depol_err << "\n";
    std::cout << "  [11] Multi-qubit DM CNOT (40 trials) & NaN guards: max |rho_err|=" << max_dm_cnot_err
              << ", NaN rejected=" << nan_rejected << "/5\n";
    std::cout << "  [12] Post-measurement collapse (" << nontrivial_meas << "/100 non-trivial p): "
              << "max norm_err=" << max_meas_norm_err << ", max proj_err=" << max_meas_proj_err << "\n";
    std::cout << "  [13] Metamorphic relations (110 circuits): relabel=" << max_mr_relabel_err
              << ", id_insert=" << max_mr_id_err << ", tensor=" << max_mr_tensor_err << "\n";
    std::cout << "  [14] API boundary & UB guards: " << guard_ok << "/" << total_guards
              << " rejected, NaN unitary=" << (nan_unitary_rejected ? "OK" : "FAIL") << "\n";
    std::cout << "  [15] GHZ entanglement & dual-path shot histograms (n=5, n=17): ghz_err=" << ghz_err
              << ", z=" << std::fixed << std::setprecision(2) << ghz_z
              << ", sparse_17Q=" << (large_ghz_only ? "OK" : "FAIL") << "\n";
    std::cout << std::scientific << std::setprecision(3);
    std::cout << "  [16] Deterministic 4Q QFT counts & teleportation bisection: counts="
              << (tr_counts_ok ? "OK" : "FAIL") << ", max |F(t_max)-2/3|=" << max_bisect_err << "\n";

    std::cout << "\nFailures: " << failures << "\n";
    return (failures == 0) ? 0 : 1;
}
