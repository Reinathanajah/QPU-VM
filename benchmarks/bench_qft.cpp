#include "qpu/algorithms.hpp"
#include "qpu/statevector.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using Complex = qpu::Complex;

struct DenseQftResult {
    double elapsed_ms;
    std::vector<Complex> final_state;
};

// Apples-to-apples C++20 (-O3) dense Kronecker-product baseline for QFT.
// Explicitly constructs each full 2^n x 2^n gate operator and multiplies it against the
// 2^n statevector, demonstrating O(4^n) memory growth and O(n^2 * 4^n) time complexity.
DenseQftResult run_dense_cpp_qft(std::size_t n) {
    const std::size_t dim = std::size_t{1} << n;
    std::vector<Complex> psi(dim, Complex{0.0, 0.0});
    psi[0] = Complex{1.0, 0.0};

    const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
    std::vector<Complex> mat(dim * dim);
    std::vector<Complex> next_psi(dim);

    auto apply_dense = [&](const std::vector<Complex>& op) {
        for (std::size_t r = 0; r < dim; ++r) {
            Complex acc{0.0, 0.0};
            const std::size_t row_off = r * dim;
            for (std::size_t c = 0; c < dim; ++c) {
                acc += op[row_off + c] * psi[c];
            }
            next_psi[r] = acc;
        }
        psi.swap(next_psi);
    };

    const auto t0 = std::chrono::steady_clock::now();
    for (int j = static_cast<int>(n) - 1; j >= 0; --j) {
        // Explicit dense 2^n x 2^n Hadamard operator on qubit j.
        std::fill(mat.begin(), mat.end(), Complex{0.0, 0.0});
        const std::size_t bit_j = std::size_t{1} << static_cast<std::size_t>(j);
        for (std::size_t i = 0; i < dim; ++i) {
            if ((i & bit_j) == 0) {
                const std::size_t i1 = i | bit_j;
                mat[i * dim + i]   = Complex{inv_sqrt2, 0.0};
                mat[i * dim + i1]  = Complex{inv_sqrt2, 0.0};
                mat[i1 * dim + i]  = Complex{inv_sqrt2, 0.0};
                mat[i1 * dim + i1] = Complex{-inv_sqrt2, 0.0};
            }
        }
        apply_dense(mat);

        // Explicit dense diagonal controlled-phase CP(theta) on (k, j).
        for (int k = 0; k < j; ++k) {
            const double theta = qpu::kPi / static_cast<double>(std::size_t{1} << static_cast<std::size_t>(j - k));
            const Complex phase{std::cos(theta), std::sin(theta)};
            const std::size_t bit_k = std::size_t{1} << static_cast<std::size_t>(k);
            std::fill(mat.begin(), mat.end(), Complex{0.0, 0.0});
            for (std::size_t i = 0; i < dim; ++i) {
                const bool both = ((i & bit_k) != 0) && ((i & bit_j) != 0);
                mat[i * dim + i] = both ? phase : Complex{1.0, 0.0};
            }
            apply_dense(mat);
        }
    }
    // Explicit dense bit-reversal SWAP permutation matrices to match build_qft_circuit(n, true).
    for (std::size_t i = 0; i < n / 2; ++i) {
        const std::size_t j = n - 1 - i;
        const std::size_t mi = std::size_t{1} << i;
        const std::size_t mj = std::size_t{1} << j;
        std::fill(mat.begin(), mat.end(), Complex{0.0, 0.0});
        for (std::size_t idx = 0; idx < dim; ++idx) {
            const bool bi = (idx & mi) != 0;
            const bool bj = (idx & mj) != 0;
            const std::size_t dst = (bi != bj) ? ((idx ^ mi) ^ mj) : idx;
            mat[dst * dim + idx] = Complex{1.0, 0.0};
        }
        apply_dense(mat);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return {ms, std::move(psi)};
}

} // namespace

int main() {
    std::cout << "n_qubits,dim,sv_ram_mb,dense_ram_mb,sv_time_ms,dense_time_ms,ratio\n";
    for (std::size_t n = 4; n <= 20; ++n) {
        const auto circuit = qpu::algo::build_qft_circuit(n, true);
        qpu::Statevector sv(n);
        const double sv_ram_mb = static_cast<double>(sv.dim() * sizeof(Complex)) / (1024.0 * 1024.0);
        const double dense_ram_mb =
            (static_cast<double>(sv.dim()) * static_cast<double>(sv.dim()) * sizeof(Complex)) / (1024.0 * 1024.0);

        // Warmup run outside timing window to stabilize instruction cache and allocator pages.
        sv.reset();
        sv.run(circuit);

        const int reps = (n <= 12) ? 25 : ((n <= 16) ? 7 : 5);
        std::vector<double> sv_samples;
        sv_samples.reserve(static_cast<std::size_t>(reps));
        for (int r = 0; r < reps; ++r) {
            sv.reset();
            const auto t0 = std::chrono::steady_clock::now();
            sv.run(circuit);
            const auto t1 = std::chrono::steady_clock::now();
            sv_samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        // Use median runtime to suppress transient OS scheduler jitter.
        std::sort(sv_samples.begin(), sv_samples.end());
        const double sv_ms = sv_samples[sv_samples.size() / 2];

        std::cout << n << "," << sv.dim() << "," << std::fixed << std::setprecision(4)
                  << sv_ram_mb << "," << dense_ram_mb << "," << sv_ms << ",";

        if (n <= 10) {
            const int d_reps = (n <= 8) ? 5 : 3;
            std::vector<double> dense_samples;
            dense_samples.reserve(static_cast<std::size_t>(d_reps));
            for (int r = 0; r < d_reps; ++r) {
                auto res = run_dense_cpp_qft(n);
                // Cross-check numerical equivalence between dense baseline and matrix-free VM.
                if (r == 0) {
                    double max_diff = 0.0;
                    for (std::size_t i = 0; i < sv.dim(); ++i) {
                        max_diff = std::max(max_diff, std::abs(sv.amplitudes()[i] - res.final_state[i]));
                    }
                    if (max_diff > 1e-12) {
                        throw std::runtime_error("Dense baseline diverged from matrix-free Statevector.");
                    }
                }
                dense_samples.push_back(res.elapsed_ms);
            }
            std::sort(dense_samples.begin(), dense_samples.end());
            const double dense_ms = dense_samples[dense_samples.size() / 2];
            const double ratio = (sv_ms > 0.0) ? (dense_ms / sv_ms) : 0.0;
            std::cout << dense_ms << "," << std::setprecision(1) << ratio << "\n";
        } else {
            std::cout << "NA,NA\n";
        }
    }
    return 0;
}
