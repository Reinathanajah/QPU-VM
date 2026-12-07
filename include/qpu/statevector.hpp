#pragma once

#include "qpu/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qpu {

class Statevector {
public:
    static constexpr std::size_t kMaxQubits = 26;

    explicit Statevector(std::size_t num_qubits)
        : num_qubits_(num_qubits),
          dim_(validated_dim(num_qubits)),
          amps_(dim_, Complex{0.0, 0.0}) {

        amps_[0] = Complex{1.0, 0.0};
    }

    [[nodiscard]] std::size_t num_qubits() const noexcept { return num_qubits_; }
    [[nodiscard]] std::size_t dim() const noexcept { return dim_; }
    [[nodiscard]] const std::vector<Complex>& amplitudes() const noexcept { return amps_; }

    [[nodiscard]] std::span<Complex> mutable_amplitudes() noexcept { return amps_; }

    void reset() noexcept {
        std::fill(amps_.begin(), amps_.end(), Complex{0.0, 0.0});
        amps_[0] = Complex{1.0, 0.0};
    }

    void apply_single_qubit(std::size_t target, const Matrix2x2& U) {
        check_qubit(target);
        const std::size_t step = std::size_t{1} << target;
        const std::size_t stride = step << 1;

        const double u00r = U[0][0].real(), u00i = U[0][0].imag();
        const double u01r = U[0][1].real(), u01i = U[0][1].imag();
        const double u10r = U[1][0].real(), u10i = U[1][0].imag();
        const double u11r = U[1][1].real(), u11i = U[1][1].imag();

        for (std::size_t base = 0; base < dim_; base += stride) {
            Complex* p0 = amps_.data() + base;
            Complex* p1 = p0 + step;
            for (std::size_t offset = 0; offset < step; ++offset) {
                const double a0r = p0[offset].real(), a0i = p0[offset].imag();
                const double a1r = p1[offset].real(), a1i = p1[offset].imag();
                p0[offset] = Complex{
                    (u00r * a0r - u00i * a0i) + (u01r * a1r - u01i * a1i),
                    (u00r * a0i + u00i * a0r) + (u01r * a1i + u01i * a1r)
                };
                p1[offset] = Complex{
                    (u10r * a0r - u10i * a0i) + (u11r * a1r - u11i * a1i),
                    (u10r * a0i + u10i * a0r) + (u11r * a1i + u11i * a1r)
                };
            }
        }
    }

    void apply_x(std::size_t q) {
        check_qubit(q);
        const std::size_t step = std::size_t{1} << q;
        const std::size_t stride = step << 1;
        for (std::size_t base = 0; base < dim_; base += stride) {
            Complex* p0 = amps_.data() + base;
            std::swap_ranges(p0, p0 + step, p0 + step);
        }
    }

    void apply_z(std::size_t q) {
        check_qubit(q);
        const std::size_t step = std::size_t{1} << q;
        const std::size_t stride = step << 1;
        for (std::size_t base = 0; base < dim_; base += stride) {
            Complex* p1 = amps_.data() + base + step;
            std::transform(p1, p1 + step, p1, std::negate<>{});
        }
    }

    void apply_h(std::size_t q) { apply_single_qubit(q, gates::H()); }

    void apply_cnot(std::size_t control, std::size_t target) {
        check_pair(control, target);
        const std::size_t c_mask = std::size_t{1} << control;
        const std::size_t t_mask = std::size_t{1} << target;
        for_each_two_qubit_block(control, target, [&](std::size_t base, std::size_t len) {
            Complex* p0 = amps_.data() + base + c_mask;
            std::swap_ranges(p0, p0 + len, p0 + t_mask);
        });
    }

    void apply_cz(std::size_t control, std::size_t target) {
        check_pair(control, target);
        const std::size_t mask = (std::size_t{1} << control) + (std::size_t{1} << target);
        for_each_two_qubit_block(control, target, [&](std::size_t base, std::size_t len) {
            Complex* p = amps_.data() + base + mask;
            std::transform(p, p + len, p, std::negate<>{});
        });
    }

    void apply_cphase(std::size_t control, std::size_t target, double theta) {
        check_pair(control, target);
        gates::check_finite_angle(theta);
        const std::size_t mask = (std::size_t{1} << control) + (std::size_t{1} << target);
        const double pr = std::cos(theta);
        const double pi = std::sin(theta);
        for_each_two_qubit_block(control, target, [&](std::size_t base, std::size_t len) {
            Complex* p = amps_.data() + base + mask;
            for (std::size_t off = 0; off < len; ++off) {
                const double ar = p[off].real();
                const double ai = p[off].imag();
                p[off] = Complex{ar * pr - ai * pi, ar * pi + ai * pr};
            }
        });
    }

    void apply_swap(std::size_t a, std::size_t b) {
        check_pair(a, b);
        const std::size_t mask_a = std::size_t{1} << a;
        const std::size_t mask_b = std::size_t{1} << b;
        for_each_two_qubit_block(a, b, [&](std::size_t base, std::size_t len) {
            Complex* pa = amps_.data() + base + mask_a;
            Complex* pb = amps_.data() + base + mask_b;
            std::swap_ranges(pa, pa + len, pb);
        });
    }

    void apply_toffoli(std::size_t c1, std::size_t c2, std::size_t target) {
        check_qubit(c1);
        check_qubit(c2);
        check_qubit(target);
        if (c1 == c2 || c1 == target || c2 == target) {
            throw std::invalid_argument("Toffoli requires three distinct qubits.");
        }
        std::array<std::size_t, 3> qs = {c1, c2, target};
        std::sort(qs.begin(), qs.end());
        const std::size_t step0 = std::size_t{1} << qs[0];
        const std::size_t step1 = std::size_t{1} << qs[1];
        const std::size_t step2 = std::size_t{1} << qs[2];
        const std::size_t c_mask = (std::size_t{1} << c1) + (std::size_t{1} << c2);
        const std::size_t t_mask = std::size_t{1} << target;

        for (std::size_t b2 = 0; b2 < dim_; b2 += (step2 << 1)) {
            for (std::size_t b1 = 0; b1 < step2; b1 += (step1 << 1)) {
                for (std::size_t b0 = 0; b0 < step1; b0 += (step0 << 1)) {
                    Complex* p0 = amps_.data() + b2 + b1 + b0 + c_mask;
                    std::swap_ranges(p0, p0 + step0, p0 + t_mask);
                }
            }
        }
    }

    void apply_op(const GateOp& op) {
        switch (op.type) {
            case GateType::X:      apply_x(op.q0); break;
            case GateType::Y:      apply_single_qubit(op.q0, gates::Y()); break;
            case GateType::Z:      apply_z(op.q0); break;
            case GateType::H:      apply_h(op.q0); break;
            case GateType::S:      apply_single_qubit(op.q0, gates::S()); break;
            case GateType::Sdg:    apply_single_qubit(op.q0, gates::Sdg()); break;
            case GateType::T:      apply_single_qubit(op.q0, gates::T()); break;
            case GateType::SX:     apply_single_qubit(op.q0, gates::SX()); break;
            case GateType::Rx:     apply_single_qubit(op.q0, gates::Rx(op.angle)); break;
            case GateType::Ry:     apply_single_qubit(op.q0, gates::Ry(op.angle)); break;
            case GateType::Rz:     apply_single_qubit(op.q0, gates::Rz(op.angle)); break;
            case GateType::CNOT:   apply_cnot(op.q0, op.q1); break;
            case GateType::CZ:     apply_cz(op.q0, op.q1); break;
            case GateType::CPhase: apply_cphase(op.q0, op.q1, op.angle); break;
            case GateType::SWAP:   apply_swap(op.q0, op.q1); break;
        }
    }

    void run(const Circuit& circuit) {
        if (circuit.num_qubits() != num_qubits_) {
            throw std::invalid_argument("Circuit qubit count mismatch.");
        }
        for (const auto& op : circuit.ops()) {
            apply_op(op);
        }
    }

    [[nodiscard]] double norm_squared() const noexcept {
        return std::transform_reduce(
            amps_.begin(), amps_.end(), 0.0, std::plus<>{},
            [](const Complex& a) noexcept { return std::norm(a); });
    }

    [[nodiscard]] std::vector<double> probabilities() const {
        std::vector<double> probs(dim_);
        std::transform(amps_.begin(), amps_.end(), probs.begin(),
                       [](const Complex& a) noexcept { return std::norm(a); });
        return probs;
    }

    [[nodiscard]] double probability_of_qubit(std::size_t q, int bit_val) const {
        check_qubit(q);
        if (bit_val != 0 && bit_val != 1) {
            throw std::invalid_argument("Measured bit value must be 0 or 1.");
        }
        const std::size_t step = std::size_t{1} << q;
        const std::size_t stride = step << 1;
        const std::size_t shift = (bit_val == 1) ? step : 0;
        double p = 0.0;
        for (std::size_t base = 0; base < dim_; base += stride) {
            const Complex* ptr = amps_.data() + base + shift;
            p += std::transform_reduce(
                ptr, ptr + step, 0.0, std::plus<>{},
                [](const Complex& a) noexcept { return std::norm(a); });
        }
        return p;
    }

    int measure_qubit(std::size_t q, std::mt19937_64& rng) {
        check_qubit(q);
        const double p0 = probability_of_qubit(q, 0);
        const double p1 = probability_of_qubit(q, 1);
        const double total = p0 + p1;
        int outcome = 0;
        if (p1 == 0.0) {
            outcome = 0;
        } else if (p0 == 0.0) {
            outcome = 1;
        } else {
            std::uniform_real_distribution<double> dist(0.0, total);
            outcome = (dist(rng) < p0) ? 0 : 1;
        }
        const double p_out = (outcome == 0) ? p0 : p1;
        const double inv_norm = (p_out > 0.0) ? (1.0 / std::sqrt(p_out)) : 0.0;

        const std::size_t step = std::size_t{1} << q;
        const std::size_t stride = step << 1;
        const std::size_t surv_shift = (outcome == 1) ? step : 0;
        const std::size_t zero_shift = step - surv_shift;

        for (std::size_t base = 0; base < dim_; base += stride) {
            Complex* surv = amps_.data() + base + surv_shift;
            Complex* zero = amps_.data() + base + zero_shift;
            std::transform(surv, surv + step, surv,
                           [inv_norm](const Complex& a) noexcept { return a * inv_norm; });
            std::fill_n(zero, step, Complex{0.0, 0.0});
        }
        return outcome;
    }

    [[nodiscard]] std::map<std::string, std::size_t> sample_counts(
        std::size_t shots, std::mt19937_64& rng) const {
        std::map<std::string, std::size_t> counts;
        if (shots == 0) return counts;

        const auto probs = probabilities();
        std::discrete_distribution<std::size_t> dist(probs.begin(), probs.end());

        if (dim_ <= 65536) {
            std::vector<std::size_t> hist(dim_, 0);
            for (std::size_t s = 0; s < shots; ++s) {
                ++hist[dist(rng)];
            }
            for (std::size_t idx = 0; idx < dim_; ++idx) {
                if (hist[idx] > 0) {
                    counts.emplace(to_bitstring(idx, num_qubits_), hist[idx]);
                }
            }
        } else {
            std::unordered_map<std::size_t, std::size_t> hist;
            for (std::size_t s = 0; s < shots; ++s) {
                ++hist[dist(rng)];
            }
            for (const auto& [idx, cnt] : hist) {
                counts.emplace(to_bitstring(idx, num_qubits_), cnt);
            }
        }
        return counts;
    }

    [[nodiscard]] static std::string to_bitstring(std::size_t idx, std::size_t width) {
        constexpr std::size_t kBits = std::numeric_limits<std::size_t>::digits;
        std::string s(width, '0');
        const std::size_t limit = std::min(width, kBits);
        for (std::size_t q = 0; q < limit; ++q) {
            if ((idx >> q) & 1U) {
                s[width - 1 - q] = '1';
            }
        }
        return s;
    }

private:
    static std::size_t validated_dim(std::size_t num_qubits) {
        if (num_qubits == 0 || num_qubits > kMaxQubits) {
            throw std::invalid_argument("Statevector supports 1 to 26 qubits.");
        }
        return std::size_t{1} << num_qubits;
    }

    template <typename Fn>
    void for_each_two_qubit_block(std::size_t q0, std::size_t q1, Fn&& fn) const {
        const std::size_t lo = std::min(q0, q1);
        const std::size_t hi = std::max(q0, q1);
        const std::size_t lo_step = std::size_t{1} << lo;
        const std::size_t hi_step = std::size_t{1} << hi;
        const std::size_t lo_stride = lo_step << 1;
        const std::size_t hi_stride = hi_step << 1;

        for (std::size_t hi_base = 0; hi_base < dim_; hi_base += hi_stride) {
            for (std::size_t lo_base = 0; lo_base < hi_step; lo_base += lo_stride) {
                fn(hi_base + lo_base, lo_step);
            }
        }
    }

    void check_qubit(std::size_t q) const {
        if (q >= num_qubits_) {
            throw std::out_of_range("Qubit index out of range.");
        }
    }

    void check_pair(std::size_t a, std::size_t b) const {
        check_qubit(a);
        check_qubit(b);
        if (a == b) {
            throw std::invalid_argument("Two-qubit gate requires distinct qubits.");
        }
    }

    std::size_t num_qubits_;
    std::size_t dim_;
    std::vector<Complex> amps_;
};

}
