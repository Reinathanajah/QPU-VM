#pragma once

#include "qpu/statevector.hpp"
#include "qpu/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace qpu {

namespace noise {

using KrausChannel = std::vector<Matrix2x2>;

inline Matrix2x2 scale_mat(double s, const Matrix2x2& M) {
    return {{{s * M[0][0], s * M[0][1]},
             {s * M[1][0], s * M[1][1]}}};
}

inline KrausChannel bit_flip(double p) {
    if (!(p >= 0.0 && p <= 1.0)) throw std::invalid_argument("p must be finite and in [0, 1].");
    return {scale_mat(std::sqrt(1.0 - p), gates::I()),
            scale_mat(std::sqrt(p), gates::X())};
}

inline KrausChannel phase_flip(double p) {
    if (!(p >= 0.0 && p <= 1.0)) throw std::invalid_argument("p must be finite and in [0, 1].");
    return {scale_mat(std::sqrt(1.0 - p), gates::I()),
            scale_mat(std::sqrt(p), gates::Z())};
}

inline KrausChannel bit_phase_flip(double p) {
    if (!(p >= 0.0 && p <= 1.0)) throw std::invalid_argument("p must be finite and in [0, 1].");
    return {scale_mat(std::sqrt(1.0 - p), gates::I()),
            scale_mat(std::sqrt(p), gates::Y())};
}

inline KrausChannel depolarizing_pauli_p(double p) {
    if (!(p >= 0.0 && p <= 1.0)) throw std::invalid_argument("p must be finite and in [0, 1].");
    const double s0 = std::sqrt(1.0 - p);
    const double sp = std::sqrt(p / 3.0);
    return {scale_mat(s0, gates::I()),
            scale_mat(sp, gates::X()),
            scale_mat(sp, gates::Y()),
            scale_mat(sp, gates::Z())};
}

inline KrausChannel depolarizing_qiskit_lambda(double lambda) {
    if (!(lambda >= 0.0 && lambda <= 4.0 / 3.0)) {
        throw std::invalid_argument("lambda must be finite and in [0, 4/3].");
    }
    return depolarizing_pauli_p(0.75 * lambda);
}

inline KrausChannel amplitude_damping(double gamma) {
    if (!(gamma >= 0.0 && gamma <= 1.0)) throw std::invalid_argument("gamma must be finite and in [0, 1].");
    const Matrix2x2 E0 = {{{Complex{1.0, 0.0}, Complex{0.0, 0.0}},
                           {Complex{0.0, 0.0}, Complex{std::sqrt(1.0 - gamma), 0.0}}}};
    const Matrix2x2 E1 = {{{Complex{0.0, 0.0}, Complex{std::sqrt(gamma), 0.0}},
                           {Complex{0.0, 0.0}, Complex{0.0, 0.0}}}};
    return {E0, E1};
}

inline KrausChannel phase_damping(double lambda_phi) {
    if (!(lambda_phi >= 0.0 && lambda_phi <= 1.0)) {
        throw std::invalid_argument("lambda_phi must be finite and in [0, 1].");
    }
    const Matrix2x2 E0 = {{{Complex{1.0, 0.0}, Complex{0.0, 0.0}},
                           {Complex{0.0, 0.0}, Complex{std::sqrt(1.0 - lambda_phi), 0.0}}}};
    const Matrix2x2 E1 = {{{Complex{0.0, 0.0}, Complex{0.0, 0.0}},
                           {Complex{0.0, 0.0}, Complex{std::sqrt(lambda_phi), 0.0}}}};
    return {E0, E1};
}

inline bool verify_kraus_completeness(const KrausChannel& ops, double tol = 1e-12) {
    if (ops.empty()) return false;
    Matrix2x2 sum{};
    for (const auto& E : ops) {
        const auto EdE = gates::matmul(gates::adjoint(E), E);
        for (std::size_t i = 0; i < 2; ++i) {
            for (std::size_t j = 0; j < 2; ++j) {
                sum[i][j] += EdE[i][j];
            }
        }
    }
    return gates::frobenius_diff(sum, gates::I()) < tol;
}

}

class DensityMatrix {
public:
    static constexpr std::size_t kMaxQubits = 8;

    explicit DensityMatrix(std::size_t num_qubits)
        : num_qubits_(num_qubits),
          dim_(validated_dim(num_qubits)),
          rho_(dim_ * dim_, Complex{0.0, 0.0}) {

        at(0, 0) = Complex{1.0, 0.0};
    }

    static DensityMatrix from_statevector(const Statevector& sv) {
        DensityMatrix dm(sv.num_qubits());
        const auto& a = sv.amplitudes();
        const std::size_t d = sv.dim();
        for (std::size_t r = 0; r < d; ++r) {
            for (std::size_t c = 0; c < d; ++c) {
                dm.at(r, c) = a[r] * std::conj(a[c]);
            }
        }
        return dm;
    }

    [[nodiscard]] std::size_t num_qubits() const noexcept { return num_qubits_; }
    [[nodiscard]] std::size_t dim() const noexcept { return dim_; }
    [[nodiscard]] Complex& at(std::size_t r, std::size_t c) noexcept { return rho_[r * dim_ + c]; }
    [[nodiscard]] const Complex& at(std::size_t r, std::size_t c) const noexcept {
        return rho_[r * dim_ + c];
    }

    [[nodiscard]] Complex trace() const noexcept {
        Complex tr{0.0, 0.0};
        for (std::size_t i = 0; i < dim_; ++i) {
            tr += at(i, i);
        }
        return tr;
    }

    [[nodiscard]] double purity() const noexcept {
        double sum = 0.0;
        for (std::size_t i = 0; i < dim_; ++i) {
            for (std::size_t j = 0; j < dim_; ++j) {
                sum += std::real(at(i, j) * at(j, i));
            }
        }
        return sum;
    }

    void apply_kraus(std::size_t target, const noise::KrausChannel& ops) {
        if (target >= num_qubits_) throw std::out_of_range("Qubit index out of range.");
        if (ops.empty()) throw std::invalid_argument("Kraus channel must contain at least one operator.");
        const std::size_t step = std::size_t{1} << target;
        const std::size_t stride = step << 1;

        for (std::size_t rbase = 0; rbase < dim_; rbase += stride) {
            for (std::size_t roff = 0; roff < step; ++roff) {
                const std::size_t r0 = rbase + roff;
                const std::size_t r1 = r0 + step;
                for (std::size_t cbase = 0; cbase < dim_; cbase += stride) {
                    for (std::size_t coff = 0; coff < step; ++coff) {
                        const std::size_t c0 = cbase + coff;
                        const std::size_t c1 = c0 + step;

                        const Matrix2x2 block = {{{at(r0, c0), at(r0, c1)},
                                                  {at(r1, c0), at(r1, c1)}}};
                        Matrix2x2 out{};
                        for (const auto& E : ops) {
                            const auto term = gates::matmul(gates::matmul(E, block), gates::adjoint(E));
                            out[0][0] += term[0][0];
                            out[0][1] += term[0][1];
                            out[1][0] += term[1][0];
                            out[1][1] += term[1][1];
                        }
                        at(r0, c0) = out[0][0];
                        at(r0, c1) = out[0][1];
                        at(r1, c0) = out[1][0];
                        at(r1, c1) = out[1][1];
                    }
                }
            }
        }
    }

    void apply_single_qubit(std::size_t target, const Matrix2x2& U) {
        apply_kraus(target, {U});
    }

    void apply_cnot(std::size_t control, std::size_t target) {
        if (control >= num_qubits_ || target >= num_qubits_) {
            throw std::out_of_range("CNOT qubit index out of range.");
        }
        if (control == target) {
            throw std::invalid_argument("CNOT control and target must be distinct.");
        }
        const std::size_t lo = std::min(control, target);
        const std::size_t hi = std::max(control, target);
        const std::size_t lo_step = std::size_t{1} << lo;
        const std::size_t hi_step = std::size_t{1} << hi;
        const std::size_t c_mask = std::size_t{1} << control;
        const std::size_t t_mask = std::size_t{1} << target;

        auto for_each_block = [&](auto&& fn) {
            for (std::size_t hb = 0; hb < dim_; hb += (hi_step << 1)) {
                for (std::size_t lb = 0; lb < hi_step; lb += (lo_step << 1)) {
                    fn(hb + lb + c_mask, lo_step);
                }
            }
        };

        for_each_block([&](std::size_t r_base, std::size_t len) {
            for (std::size_t off = 0; off < len; ++off) {
                const std::size_t r1 = r_base + off;
                std::swap_ranges(&at(r1, 0), &at(r1, 0) + dim_, &at(r1 + t_mask, 0));
            }
        });

        for (std::size_t r = 0; r < dim_; ++r) {
            Complex* row = &at(r, 0);
            for_each_block([&](std::size_t c_base, std::size_t len) {
                std::swap_ranges(row + c_base, row + c_base + len, row + c_base + t_mask);
            });
        }
    }

    void apply_thermal_relaxation(std::size_t target, double t1, double t2, double duration) {
        if (target >= num_qubits_) {
            throw std::out_of_range("Qubit index out of range.");
        }
        if (!std::isfinite(t1) || !std::isfinite(t2) || !std::isfinite(duration) ||
            !(t1 > 0.0) || !(t2 > 0.0) || !(duration >= 0.0)) {
            throw std::invalid_argument("T1, T2 must be finite positive and duration finite non-negative.");
        }
        if (t2 > 2.0 * t1 * (1.0 + 1e-12)) {
            throw std::invalid_argument("Physical bound violated: T2 cannot exceed 2 * T1.");
        }
        if (duration == 0.0) return;

        const double s1 = std::exp(-0.5 * duration / t1);
        const double gamma = -std::expm1(-duration / t1);
        const Matrix2x2 ad0 = {{{Complex{1.0, 0.0}, Complex{0.0, 0.0}},
                                {Complex{0.0, 0.0}, Complex{s1, 0.0}}}};
        const Matrix2x2 ad1 = {{{Complex{0.0, 0.0}, Complex{std::sqrt(std::max(0.0, gamma)), 0.0}},
                                {Complex{0.0, 0.0}, Complex{0.0, 0.0}}}};
        apply_kraus(target, {ad0, ad1});

        const double inv_t_phi = (1.0 / t2) - (1.0 / (2.0 * t1));
        const double x_phi = duration * inv_t_phi;
        if (x_phi > 0.0) {
            const double sp = std::exp(-x_phi);
            const double lambda_phi = -std::expm1(-2.0 * x_phi);
            const Matrix2x2 pd0 = {{{Complex{1.0, 0.0}, Complex{0.0, 0.0}},
                                    {Complex{0.0, 0.0}, Complex{sp, 0.0}}}};
            const Matrix2x2 pd1 = {{{Complex{0.0, 0.0}, Complex{0.0, 0.0}},
                                    {Complex{0.0, 0.0}, Complex{std::sqrt(std::max(0.0, lambda_phi)), 0.0}}}};
            apply_kraus(target, {pd0, pd1});
        }
    }

    [[nodiscard]] double probability_of_basis(std::size_t basis_idx) const {
        if (basis_idx >= dim_) throw std::out_of_range("Basis index out of range.");
        return std::real(at(basis_idx, basis_idx));
    }

private:
    static std::size_t validated_dim(std::size_t num_qubits) {
        if (num_qubits == 0 || num_qubits > kMaxQubits) {
            throw std::invalid_argument("DensityMatrix supports 1 to 8 qubits.");
        }
        return std::size_t{1} << num_qubits;
    }

    std::size_t num_qubits_;
    std::size_t dim_;
    std::vector<Complex> rho_;
};

}
