#pragma once

#include "qpu/density_matrix.hpp"
#include "qpu/statevector.hpp"
#include "qpu/types.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qpu::algo {

// Simulates quantum teleportation of a pure 1-qubit state |psi> = prep_gate|0> across a
// 3-qubit density matrix (q0 = payload, q1 = Alice half of Bell pair, q2 = Bob half).
//
// While Alice's 2 classical measurement bits travel over fiber for duration `t_delay`,
// Bob's stored qubit (q2) suffers zero-temperature thermal relaxation with constants (t1, t2).
// Setting `use_classical_bits = false` performs the no-signaling ablation (average F = 0.5).
inline double teleportation_fidelity_thermal(
    const Matrix2x2& prep_gate, double t1, double t2, double t_delay,
    bool use_classical_bits = true) {
    // Enforce physicality and finiteness even when t_delay == 0.0 so invalid noise
    // parameters can never slip past the API boundary silently.
    if (!std::isfinite(t1) || !std::isfinite(t2) || !std::isfinite(t_delay) ||
        !(t1 > 0.0) || !(t2 > 0.0) || !(t_delay >= 0.0)) {
        throw std::invalid_argument("T1, T2 must be finite positive and t_delay finite non-negative.");
    }
    if (t2 > 2.0 * t1 * (1.0 + 1e-12)) {
        throw std::invalid_argument("Physical bound violated: T2 cannot exceed 2 * T1.");
    }

    DensityMatrix dm(3);
    // 1. Prepare payload state on q0 and Bell pair (|00> + |11>)/sqrt(2) on (q1, q2).
    dm.apply_single_qubit(0, prep_gate);
    dm.apply_single_qubit(1, gates::H());
    dm.apply_cnot(1, 2);

    // 2. Apply thermal decoherence on Bob's memory qubit (q2) during classical transit.
    if (t_delay > 0.0) {
        dm.apply_thermal_relaxation(2, t1, t2, t_delay);
    }

    // 3. Alice performs a Bell-basis measurement on (q0, q1).
    dm.apply_cnot(0, 1);
    dm.apply_single_qubit(0, gates::H());

    // 4. Average Bob's post-correction reduced density matrix across all 4 measurement
    //    branches (m0, m1) in {0, 1}^2 without needing Monte Carlo sampling.
    DensityMatrix bob(1);
    bob.at(0, 0) = bob.at(0, 1) = bob.at(1, 0) = bob.at(1, 1) = Complex{0.0, 0.0};

    for (std::size_t m0 = 0; m0 < 2; ++m0) {
        for (std::size_t m1 = 0; m1 < 2; ++m1) {
            const std::size_t prefix = m0 | (m1 << 1);
            // Extract unnormalized conditional 2x2 state on Bob's qubit (bit 2).
            Matrix2x2 sub{};
            for (std::size_t b0 = 0; b0 < 2; ++b0) {
                for (std::size_t b1 = 0; b1 < 2; ++b1) {
                    sub[b0][b1] = dm.at(prefix | (b0 << 2), prefix | (b1 << 2));
                }
            }
            // Apply Pauli feed-forward correction Z^{m0} * X^{m1} when classical bits arrive.
            Matrix2x2 corr = gates::I();
            if (use_classical_bits) {
                if (m1 == 1) corr = gates::matmul(gates::X(), corr);
                if (m0 == 1) corr = gates::matmul(gates::Z(), corr);
            }
            const auto rotated = gates::matmul(gates::matmul(corr, sub), gates::adjoint(corr));
            for (std::size_t i = 0; i < 2; ++i) {
                for (std::size_t j = 0; j < 2; ++j) {
                    bob.at(i, j) += rotated[i][j];
                }
            }
        }
    }

    // 5. Uncompute prep_gate so the <psi|rho_bob|psi> overlap equals P(|0>) = bob.at(0, 0).
    bob.apply_single_qubit(0, gates::adjoint(prep_gate));
    return bob.probability_of_basis(0);
}

// Exact Haar-averaged teleportation fidelity over all pure single-qubit states.
// Because the 6 Pauli eigenstates {|0>, |1>, |+>, |->, |+i>, |-i>} form a spherical 3-design,
// averaging their fidelities reproduces the exact continuous Haar integral:
//   F_bar(t) = 1/2 + (1/6) * exp(-t / T1) + (1/3) * exp(-t / T2).
inline double teleportation_average_fidelity_thermal(
    double t1, double t2, double t_delay, bool use_classical_bits = true) {
    const std::array<Matrix2x2, 6> cardinal_preps = {
        gates::I(),                            // |0>
        gates::X(),                            // |1>
        gates::H(),                            // |+>
        gates::matmul(gates::Z(), gates::H()), // |->
        gates::Rx(-kPi * 0.5),                 // |+i>
        gates::Rx(kPi * 0.5)                   // |-i>
    };
    double sum = 0.0;
    for (const auto& prep : cardinal_preps) {
        sum += teleportation_fidelity_thermal(prep, t1, t2, t_delay, use_classical_bits);
    }
    return sum / 6.0;
}

// Solves F_bar(t_max) = target_fidelity via deterministic bisection over [0, upper_bound_us].
// Used to determine the maximum classical feed-forward latency sustaining F_bar > 2/3.
inline double solve_teleportation_max_delay(
    double t1, double t2, double target_fidelity = 2.0 / 3.0, int iterations = 80) {
    if (!std::isfinite(t1) || !std::isfinite(t2) || !std::isfinite(target_fidelity) ||
        !(t1 > 0.0) || !(t2 > 0.0) || t2 > 2.0 * t1 * (1.0 + 1e-12) ||
        !(target_fidelity > 0.5 && target_fidelity < 1.0) || iterations <= 0) {
        throw std::invalid_argument("Invalid parameters for teleportation delay bisection.");
    }
    double lo = 0.0;
    double hi = std::max(t1, t2);
    while (teleportation_average_fidelity_thermal(t1, t2, hi, true) > target_fidelity) {
        hi *= 2.0;
    }
    for (int i = 0; i < iterations; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (teleportation_average_fidelity_thermal(t1, t2, mid, true) > target_fidelity) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

// Executes the Deutsch-Jozsa algorithm on `n_inputs` query qubits plus 1 phase-kickback ancilla.
// Constant oracles return P(0...0) = 1; balanced affine oracles f(x) = s.x + b (mod 2)
// concentrate probability 1.0 onto basis state |s> (so P(0...0) = 0).
inline std::vector<double> deutsch_jozsa_probabilities(
    std::size_t n_inputs, const std::function<int(std::size_t)>& oracle_f) {
    if (n_inputs == 0 || n_inputs + 1 > Statevector::kMaxQubits) {
        throw std::invalid_argument("Deutsch-Jozsa requires 1 to 25 input qubits.");
    }
    Statevector sv(n_inputs + 1);
    const std::size_t anc = n_inputs;

    // Prepare |+...+> on inputs and |-> = H X |0> on the ancilla for phase kickback.
    sv.apply_x(anc);
    for (std::size_t q = 0; q <= n_inputs; ++q) {
        sv.apply_h(q);
    }

    // Apply reversible oracle |x>|y> -> |x>|y XOR f(x)> by swapping ancilla 0/1 pairs when f(x) == 1.
    const std::size_t input_dim = std::size_t{1} << n_inputs;
    const std::size_t anc_mask = std::size_t{1} << anc;
    auto amps = sv.mutable_amplitudes();
    for (std::size_t x = 0; x < input_dim; ++x) {
        if (oracle_f(x) & 1) {
            std::swap(amps[x], amps[x | anc_mask]);
        }
    }

    // Apply final Hadamard layer on the input register to interfere amplitudes.
    for (std::size_t q = 0; q < n_inputs; ++q) {
        sv.apply_h(q);
    }

    // Trace out the ancilla qubit to obtain marginal input-register probabilities.
    std::vector<double> probs(input_dim, 0.0);
    for (std::size_t x = 0; x < input_dim; ++x) {
        probs[x] = std::norm(amps[x]) + std::norm(amps[x | anc_mask]);
    }
    return probs;
}

// Simulates Grover amplitude amplification for a single marked item `target` in N = 2^n states.
// Each iteration executes:
//   1. Phase oracle:  amps[target] -> -amps[target]
//   2. Diffusion (inversion about the mean): amps[i] -> 2 * mean(amps) - amps[i]
// Analytically yields P_k(target) = sin^2((2k + 1) * arcsin(1 / sqrt(N))).
inline double grover_target_probability(
    std::size_t n_qubits, std::size_t target, std::size_t iterations) {
    Statevector sv(n_qubits);
    const std::size_t N = sv.dim();
    if (target >= N) {
        throw std::out_of_range("Grover target index must be strictly less than 2^n.");
    }
    for (std::size_t q = 0; q < n_qubits; ++q) {
        sv.apply_h(q);
    }
    auto amps = sv.mutable_amplitudes();

    for (std::size_t it = 0; it < iterations; ++it) {
        amps[target] = -amps[target];
        const Complex mean = std::accumulate(amps.begin(), amps.end(), Complex{0.0, 0.0})
                           / static_cast<double>(N);
        const Complex two_mean = 2.0 * mean;
        std::transform(amps.begin(), amps.end(), amps.begin(),
                       [two_mean](const Complex& a) noexcept { return two_mean - a; });
    }
    return std::norm(amps[target]);
}

// Builds the standard O(n^2) Quantum Fourier Transform circuit (little-endian convention).
// With `do_swaps = true`, the circuit matrix matches the exact unitary DFT:
//   F[y][x] = (1 / sqrt(2^n)) * exp(+2*pi*i * x * y / 2^n).
inline Circuit build_qft_circuit(std::size_t n_qubits, bool do_swaps = true) {
    Circuit c(n_qubits);
    for (std::size_t j = n_qubits; j-- > 0;) {
        c.h(j);
        for (std::size_t k = 0; k < j; ++k) {
            // std::ldexp computes pi * 2^(-(j - k)) without 64-bit integer shift UB.
            const double angle = std::ldexp(kPi, -static_cast<int>(j - k));
            c.cphase(k, j, angle);
        }
    }
    if (do_swaps) {
        for (std::size_t i = 0; i < n_qubits / 2; ++i) {
            c.swap(i, n_qubits - 1 - i);
        }
    }
    return c;
}

// Applies the exact inverse QFT (adjoint of build_qft_circuit) in place on qubits [0..n_counting-1].
inline void apply_inverse_qft(Statevector& sv, std::size_t n_counting) {
    if (n_counting == 0 || n_counting > sv.num_qubits()) {
        throw std::invalid_argument("n_counting must be in [1, sv.num_qubits()].");
    }
    for (std::size_t i = 0; i < n_counting / 2; ++i) {
        sv.apply_swap(i, n_counting - 1 - i);
    }
    for (std::size_t j = 0; j < n_counting; ++j) {
        for (std::size_t k = 0; k < j; ++k) {
            const double angle = -std::ldexp(kPi, -static_cast<int>(j - k));
            sv.apply_cphase(k, j, angle);
        }
        sv.apply_h(j);
    }
}

// Overflow-safe 64-bit modular multiplication (a * b) mod `mod` using portable binary addition
// so mod_pow never overflows uint64_t when mod > 2^32 (works identically on GCC, Clang, MSVC).
inline std::uint64_t mul_mod(std::uint64_t a, std::uint64_t b, std::uint64_t mod) {
    if (mod == 0) {
        throw std::invalid_argument("Modulus must be strictly positive.");
    }
    std::uint64_t res = 0;
    a %= mod;
    b %= mod;
    while (b > 0) {
        if (b & 1ULL) {
            res = (res >= mod - a) ? (res - (mod - a)) : (res + a);
        }
        a = (a >= mod - a) ? (a - (mod - a)) : (a + a);
        b >>= 1ULL;
    }
    return res;
}

// Computes (base^exp) mod `mod` via binary exponentiation in O(log exp) modular multiplications.
inline std::uint64_t mod_pow(std::uint64_t base, std::uint64_t exp, std::uint64_t mod) {
    if (mod == 0) {
        throw std::invalid_argument("Modulus must be strictly positive.");
    }
    std::uint64_t res = 1 % mod;
    base %= mod;
    while (exp > 0) {
        if (exp & 1ULL) res = mul_mod(res, base, mod);
        base = mul_mod(base, base, mod);
        exp >>= 1ULL;
    }
    return res;
}

// Continued-fraction convergent search: finds the closest rational approximation p/q to
// num/den subject to denominator bound q <= max_den (used to extract order r from QPE peaks).
inline std::pair<std::uint64_t, std::uint64_t> limit_denominator(
    std::uint64_t num, std::uint64_t den, std::uint64_t max_den) {
    if (den == 0 || max_den == 0) {
        throw std::invalid_argument("Denominator and max_den must be strictly positive.");
    }
    if (den <= max_den) {
        const auto g = std::gcd(num, den);
        return {num / g, den / g};
    }
    std::uint64_t p0 = 0, q0 = 1, p1 = 1, q1 = 0;
    std::uint64_t n = num, d = den;
    while (true) {
        const std::uint64_t a = n / d;
        const std::uint64_t q2 = q0 + a * q1;
        if (q2 > max_den) break;
        const std::uint64_t p2 = p0 + a * p1;
        p0 = p1; q0 = q1;
        p1 = p2; q1 = q2;
        const std::uint64_t rem = n - a * d;
        if (rem == 0) return {p1, q1};
        n = d;
        d = rem;
    }
    // Check the best semiconvergent boundary candidate with q <= max_den.
    const std::uint64_t k = (max_den - q0) / q1;
    const std::uint64_t pb = p0 + k * p1;
    const std::uint64_t qb = q0 + k * q1;
    const double target = static_cast<double>(num) / static_cast<double>(den);
    const double err1 = std::abs(target - static_cast<double>(p1) / static_cast<double>(q1));
    const double errb = std::abs(target - static_cast<double>(pb) / static_cast<double>(qb));
    return (errb < err1) ? std::make_pair(pb, qb) : std::make_pair(p1, q1);
}

// Reduces any valid multiple r of the true multiplicative order down to the minimal positive
// divisor d dividing r such that a^d == 1 (mod N).
inline std::uint64_t minimize_order(std::uint64_t a, std::uint64_t N, std::uint64_t r) {
    for (std::uint64_t d = 1; d <= r; ++d) {
        if (r % d == 0 && mod_pow(a, d, N) == 1) return d;
    }
    return r;
}

// Recovers the multiplicative order r of a modulo N from measured QPE histogram peaks.
// Handles reduced fractions s/r where gcd(s, r) > 1 by combining candidate sub-denominators
// through pairwise and cumulative least common multiples (LCM).
inline std::optional<std::uint64_t> recover_order(
    const std::vector<std::pair<std::uint64_t, std::size_t>>& peaks_desc,
    std::uint64_t a, std::uint64_t N, std::size_t t_counting, std::size_t top_k = 10) {
    if (N < 3 || t_counting == 0 || t_counting >= 63) {
        throw std::invalid_argument("Invalid parameters for order recovery.");
    }
    const std::uint64_t denom_full = std::uint64_t{1} << t_counting;
    std::vector<std::uint64_t> sub_denoms;

    const std::size_t limit = std::min(top_k, peaks_desc.size());
    for (std::size_t i = 0; i < limit; ++i) {
        const std::uint64_t m = peaks_desc[i].first;
        if (m == 0) continue;
        const std::uint64_t r_prime = limit_denominator(m, denom_full, N).second;
        if (r_prime > 1 && mod_pow(a, r_prime, N) == 1) {
            return minimize_order(a, N, r_prime);
        }
        if (r_prime > 1 && r_prime <= N) {
            for (const auto d : sub_denoms) {
                const std::uint64_t g = std::gcd(d, r_prime);
                const std::uint64_t q = d / g;
                // Overflow-safe check: only evaluate LCM when lcm(d, r_prime) <= N.
                if (q <= N / r_prime) {
                    const std::uint64_t c = q * r_prime;
                    if (mod_pow(a, c, N) == 1) {
                        return minimize_order(a, N, c);
                    }
                }
            }
            sub_denoms.push_back(r_prime);
        }
    }
    if (!sub_denoms.empty()) {
        std::uint64_t cum = 1;
        bool within_bound = true;
        for (const auto d : sub_denoms) {
            const std::uint64_t g = std::gcd(cum, d);
            const std::uint64_t q = cum / g;
            if (q > N / d) {
                within_bound = false;
                break;
            }
            cum = q * d;
        }
        if (within_bound && cum > 1 && cum <= N && mod_pow(a, cum, N) == 1) {
            return minimize_order(a, N, cum);
        }
    }
    return std::nullopt;
}

// Statevector Quantum Phase Estimation (QPE) for order finding using an exact unitary
// modular-multiplication permutation oracle U_a |y> = |(a * y) mod N> (identity for y >= N).
//
// Register layout:
//   qubits [0 .. t_counting - 1]:          counting register (initialized to H^{\otimes t}|0>)
//   qubits [t_counting .. t_counting+nw-1]: work register (initialized to |1>)
inline std::vector<double> qpe_order_finding_distribution(
    std::uint64_t a, std::uint64_t N, std::size_t t_counting) {
    if (N < 3 || a == 0 || std::gcd(a, N) != 1) {
        throw std::invalid_argument("QPE order finding requires gcd(a, N) == 1, a > 0, and N >= 3.");
    }
    if (t_counting == 0) {
        throw std::invalid_argument("QPE requires at least 1 counting qubit.");
    }
    const std::size_t n_work = static_cast<std::size_t>(std::bit_width(N - 1));
    const std::size_t total_qubits = t_counting + n_work;
    if (total_qubits > Statevector::kMaxQubits) {
        throw std::invalid_argument("QPE register size exceeds Statevector::kMaxQubits.");
    }
    Statevector sv(total_qubits);

    // Initialize work register to |1> (bit t_counting = 1) and counting register to uniform superposition.
    sv.apply_x(t_counting);
    for (std::size_t j = 0; j < t_counting; ++j) {
        sv.apply_h(j);
    }

    // Apply exact unitary controlled-U_{a^{2^j}} permutation for each counting qubit j.
    // Because gcd(a, N) == 1, multiplying by mult = a^{2^j} mod N is a bijection on [0, N - 1],
    // guaranteeing exact unitarity without needing reversible modular-adder gate decomposition.
    const std::size_t M = std::size_t{1} << t_counting;
    const std::size_t W = std::size_t{1} << n_work;
    auto amps = sv.mutable_amplitudes();
    std::vector<Complex> scratch(W);

    for (std::size_t j = 0; j < t_counting; ++j) {
        const std::uint64_t mult = mod_pow(a, std::uint64_t{1} << j, N);
        const std::size_t step = std::size_t{1} << j;
        const std::size_t stride = step << 1;
        for (std::size_t base = 0; base < M; base += stride) {
            for (std::size_t off = 0; off < step; ++off) {
                const std::size_t c = base + off + step;
                for (std::size_t y = 0; y < W; ++y) {
                    const std::size_t dst_y = (y < N) ? static_cast<std::size_t>((mult * y) % N) : y;
                    scratch[dst_y] = amps[c | (y << t_counting)];
                }
                for (std::size_t y = 0; y < W; ++y) {
                    amps[c | (y << t_counting)] = scratch[y];
                }
            }
        }
    }

    // Apply exact inverse QFT on counting register [0 .. t_counting - 1].
    apply_inverse_qft(sv, t_counting);

    // Marginalize over the work register to obtain the counting-register measurement distribution.
    std::vector<double> probs(M, 0.0);
    for (std::size_t c = 0; c < M; ++c) {
        double p = 0.0;
        for (std::size_t y = 0; y < W; ++y) {
            p += std::norm(amps[c | (y << t_counting)]);
        }
        probs[c] = p;
    }
    return probs;
}

// Classical post-processing output for Shor's factoring algorithm.
struct ShorFactorResult {
    bool success{false};
    std::uint64_t order{0};
    std::uint64_t factor1{1};
    std::uint64_t factor2{1};
    std::string reason;
};

// Converts an even multiplicative order r into non-trivial factors via gcd(a^(r/2) +/- 1, N).
// Explicitly detects and reports the classical failure conditions: odd order or a^(r/2) == -1 (mod N).
inline ShorFactorResult shor_postprocess(std::uint64_t a, std::uint64_t N, std::uint64_t r) {
    if (N < 3 || r == 0 || a == 0 || std::gcd(a, N) != 1) {
        throw std::invalid_argument("Shor post-processing requires N >= 3, r > 0, a > 0, and gcd(a, N) == 1.");
    }
    if (mod_pow(a, r, N) != 1) {
        return {false, r, 1, N, "invalid order: a^r != 1 (mod N)"};
    }
    if (r % 2 != 0) {
        return {false, r, 1, N, "odd order"};
    }
    const std::uint64_t half_pow = mod_pow(a, r / 2, N);
    if (half_pow == 0 || half_pow == 1 || half_pow == N - 1) {
        return {false, r, 1, N, "trivial a^(r/2) == +/-1 (mod N)"};
    }
    const std::uint64_t f1 = std::gcd(half_pow - 1, N);
    const std::uint64_t f2 = std::gcd(half_pow + 1, N);
    if (f1 > 1 && f1 < N) return {true, r, f1, N / f1, "ok"};
    if (f2 > 1 && f2 < N) return {true, r, f2, N / f2, "ok"};
    return {false, r, 1, N, "trivial gcd"};
}

// Summary statistics of a BB84 Quantum Key Distribution (QKD) simulation run.
struct BB84Report {
    std::size_t total_qubits{0};
    std::size_t sifted_bits{0};
    std::size_t errors{0};
    double qber{0.0};
    bool aborted{false};
};

// Simulates BB84 key exchange under an intercept-resend eavesdropper (Eve) acting on each
// transmitted photon with probability `eve_intercept_prob` (q).
//
// Analytic QBER derivation:
//   When Alice and Bob pick matching bases (50% of transmissions), an intercepting Eve picks
//   the wrong basis with probability 1/2, randomizing Bob's measurement so he flips the bit
//   with probability 1/2. Thus expected QBER = q * (1/2) * (1/2) = q / 4 (25% at q = 1).
inline BB84Report simulate_bb84(
    std::size_t num_qubits, double eve_intercept_prob, std::mt19937_64& rng,
    double abort_threshold = 0.11) {
    if (!(eve_intercept_prob >= 0.0 && eve_intercept_prob <= 1.0) ||
        !(abort_threshold >= 0.0 && abort_threshold <= 1.0)) {
        throw std::invalid_argument("BB84 probabilities must be finite and in [0, 1].");
    }
    std::uniform_int_distribution<int> bit_dist(0, 1);
    std::uniform_real_distribution<double> real_dist(0.0, 1.0);

    std::size_t sifted = 0;
    std::size_t errors = 0;
    // Reuse a single 1-qubit Statevector buffer across all photons (zero inner heap allocations).
    Statevector q(1);

    for (std::size_t i = 0; i < num_qubits; ++i) {
        const int a_bit = bit_dist(rng);
        const int a_basis = bit_dist(rng); // 0 = Z basis {|0>, |1>}, 1 = X basis {|+>, |->}
        const int b_basis = bit_dist(rng);

        // Alice prepares her qubit in her chosen bit and basis.
        q.reset();
        if (a_bit == 1) q.apply_x(0);
        if (a_basis == 1) q.apply_h(0);

        // Optional intercept-resend attack by Eve in a randomly guessed basis.
        if (real_dist(rng) < eve_intercept_prob) {
            const int e_basis = bit_dist(rng);
            if (e_basis == 1) q.apply_h(0);
            const int e_res = q.measure_qubit(0, rng);
            q.reset();
            if (e_res == 1) q.apply_x(0);
            if (e_basis == 1) q.apply_h(0);
        }

        // Bob measures in his randomly chosen basis.
        if (b_basis == 1) q.apply_h(0);
        const int b_bit = q.measure_qubit(0, rng);

        // Public basis reconciliation (sifting): keep only rounds where Alice and Bob matched.
        if (a_basis == b_basis) {
            ++sifted;
            if (b_bit != a_bit) ++errors;
        }
    }

    const double qber = (sifted > 0) ? (static_cast<double>(errors) / static_cast<double>(sifted)) : 0.0;
    return {num_qubits, sifted, errors, qber, qber > abort_threshold};
}

} // namespace qpu::algo
