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

// Matrix-free pure-state quantum simulator using little-endian qubit indexing.
//
// Memory layout convention:
//   Basis index i in [0, 2^n - 1] encodes qubit q in bit q: ((i >> q) & 1).
//   For example, with n = 3 qubits, index 5 (binary 101) represents |q2=1, q1=0, q0=1>.
//   State amplitudes are stored in a single contiguous vector of 2^n std::complex<double>
//   entries (16 * 2^n bytes total, compared to 16 * 4^n bytes for dense matrix operators).
//
// Kernel design:
//   Every 1-qubit, 2-qubit, and 3-qubit gate visits paired basis states directly via
//   branchless power-of-two stride loops over contiguous inner blocks. Single-qubit and
//   CPhase kernels expand complex multiplication into explicit real/imaginary scalar
//   operations so GCC/Clang avoid C99 Annex G __muldc3 calls under strict -O3.
class Statevector {
public:
    static constexpr std::size_t kMaxQubits = 26;

    // Validates num_qubits BEFORE shifting or allocating amps_, preventing both
    // shift-count undefined behavior (e.g., num_qubits >= 64) and runaway allocations.
    explicit Statevector(std::size_t num_qubits)
        : num_qubits_(num_qubits),
          dim_(validated_dim(num_qubits)),
          amps_(dim_, Complex{0.0, 0.0}) {
        // Initialize register to the computational ground state |00...0>.
        amps_[0] = Complex{1.0, 0.0};
    }

    [[nodiscard]] std::size_t num_qubits() const noexcept { return num_qubits_; }
    [[nodiscard]] std::size_t dim() const noexcept { return dim_; }
    [[nodiscard]] const std::vector<Complex>& amplitudes() const noexcept { return amps_; }
    // Exposes mutable element access as a fixed-size C++20 std::span so callers can apply
    // custom in-place oracles without ever resizing or breaking the amps_.size() == dim_ invariant.
    [[nodiscard]] std::span<Complex> mutable_amplitudes() noexcept { return amps_; }

    // Resets the state back to |00...0> without freeing or reallocating buffer capacity.
    void reset() noexcept {
        std::fill(amps_.begin(), amps_.end(), Complex{0.0, 0.0});
        amps_[0] = Complex{1.0, 0.0};
    }

    // Applies an arbitrary 2x2 unitary matrix U to qubit `target` in O(2^n) time.
    //
    // Why the stride loop works:
    //   Let step = 2^target and stride = 2^(target + 1).
    //   Within every stride-sized chunk [base, base + stride):
    //     - The lower half [base, base + step) has bit `target` == 0.
    //     - The upper half [base + step, base + 2*step) has bit `target` == 1.
    //   Therefore p0[offset] and p1[offset] always form a matching (|...0...>, |...1...>)
    //   pair whose other n-1 qubit bits are identical, processed linearly in cache.
    void apply_single_qubit(std::size_t target, const Matrix2x2& U) {
        check_qubit(target);
        const std::size_t step = std::size_t{1} << target;
        const std::size_t stride = step << 1;

        // Unpack matrix entries into scalar registers once outside the hot loop.
        // Explicit real/imag arithmetic avoids C99 Annex G __muldc3 NaN/Inf recovery calls
        // in std::complex<double>::operator* under strict -O3 without requiring -ffast-math.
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

    // Specialized Pauli-X (bit-flip): swaps each |...0...> block with its paired |...1...> block.
    // Avoids all floating-point multiplications by using contiguous std::swap_ranges.
    void apply_x(std::size_t q) {
        check_qubit(q);
        const std::size_t step = std::size_t{1} << q;
        const std::size_t stride = step << 1;
        for (std::size_t base = 0; base < dim_; base += stride) {
            Complex* p0 = amps_.data() + base;
            std::swap_ranges(p0, p0 + step, p0 + step);
        }
    }

    // Specialized Pauli-Z (phase-flip): negates only amplitudes where bit q == 1.
    // Leaves bit q == 0 blocks untouched, cutting memory writes in half.
    void apply_z(std::size_t q) {
        check_qubit(q);
        const std::size_t step = std::size_t{1} << q;
        const std::size_t stride = step << 1;
        for (std::size_t base = 0; base < dim_; base += stride) {
            Complex* p1 = amps_.data() + base + step;
            std::transform(p1, p1 + step, p1, std::negate<>{});
        }
    }

    // Hadamard gate convenience wrapper.
    void apply_h(std::size_t q) { apply_single_qubit(q, gates::H()); }

    // Controlled-NOT (CNOT): flips target qubit whenever control qubit == 1.
    // For each block where both control and target bits are 0, adding c_mask selects
    // (control=1, target=0), and adding t_mask moves to (control=1, target=1).
    void apply_cnot(std::size_t control, std::size_t target) {
        check_pair(control, target);
        const std::size_t c_mask = std::size_t{1} << control;
        const std::size_t t_mask = std::size_t{1} << target;
        for_each_two_qubit_block(control, target, [&](std::size_t base, std::size_t len) {
            Complex* p0 = amps_.data() + base + c_mask;
            std::swap_ranges(p0, p0 + len, p0 + t_mask);
        });
    }

    // Controlled-Z (CZ): multiplies amplitudes by -1 where both control and target bits == 1.
    void apply_cz(std::size_t control, std::size_t target) {
        check_pair(control, target);
        const std::size_t mask = (std::size_t{1} << control) + (std::size_t{1} << target);
        for_each_two_qubit_block(control, target, [&](std::size_t base, std::size_t len) {
            Complex* p = amps_.data() + base + mask;
            std::transform(p, p + len, p, std::negate<>{});
        });
    }

    // Controlled-Phase CP(theta): multiplies |11> subspace amplitudes by e^{i*theta}.
    // Uses explicit real/imag scalar arithmetic to enable compiler auto-vectorization.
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

    // Two-qubit SWAP: exchanges amplitudes of |a=1, b=0> and |a=0, b=1> states.
    // Amplitudes with |a=0, b=0> and |a=1, b=1> are invariant under SWAP.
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

    // Three-qubit Toffoli (CCNOT): flips `target` whenever both `c1` and `c2` are 1.
    // Sorting the three wire indices yields three nested stride loops whose innermost
    // block [b2 + b1 + b0, +step0) is contiguous and has all three bits equal to 0.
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

    // Dispatches a single Circuit IR instruction to its corresponding kernel.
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

    // Executes every instruction in `circuit` sequentially in place.
    void run(const Circuit& circuit) {
        if (circuit.num_qubits() != num_qubits_) {
            throw std::invalid_argument("Circuit qubit count mismatch.");
        }
        for (const auto& op : circuit.ops()) {
            apply_op(op);
        }
    }

    // Computes total squared norm <psi|psi> = sum_i |alpha_i|^2 (must remain 1.0 under unitaries).
    [[nodiscard]] double norm_squared() const noexcept {
        return std::transform_reduce(
            amps_.begin(), amps_.end(), 0.0, std::plus<>{},
            [](const Complex& a) noexcept { return std::norm(a); });
    }

    // Computes Born-rule measurement probabilities P(i) = |alpha_i|^2 for all 2^n basis states.
    [[nodiscard]] std::vector<double> probabilities() const {
        std::vector<double> probs(dim_);
        std::transform(amps_.begin(), amps_.end(), probs.begin(),
                       [](const Complex& a) noexcept { return std::norm(a); });
        return probs;
    }

    // Computes the marginal probability P(qubit q == bit_val) by summing |alpha_i|^2
    // over every basis state whose bit q equals bit_val (0 or 1).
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

    // Performs a projective Z-basis measurement on qubit `q`:
    //   1. Computes BOTH p0 = P(q = 0) and p1 = P(q = 1) directly (avoiding catastrophic
    //      cancellation in 1 - p0 when p1 << 1 and preventing zero-norm collapse if p1 == 0).
    //   2. Samples outcome in {0, 1} proportional to (p0, p1).
    //   3. Zeros out every amplitude incompatible with the sampled outcome.
    //   4. Renormalizes surviving amplitudes by 1 / sqrt(p_out) so <psi|psi> == 1.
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

    // Draws `shots` independent computational-basis samples via std::discrete_distribution.
    // Uses a dense integer histogram for small registers (n <= 16) and a hash map for larger n
    // so heap-allocated bitstrings are created only once per unique observed outcome.
    [[nodiscard]] std::map<std::string, std::size_t> sample_counts(
        std::size_t shots, std::mt19937_64& rng) const {
        std::map<std::string, std::size_t> counts;
        if (shots == 0) return counts;

        const auto probs = probabilities();
        std::discrete_distribution<std::size_t> dist(probs.begin(), probs.end());

        // Tally integer outcomes first to avoid per-shot string heap allocations.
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

    // Formats basis index `idx` as a human-readable MSB-first bitstring "q_{n-1}...q_1 q_0".
    // Guards shift width against std::size_t bit width so arbitrary `width` never causes shift UB.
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

    // Visits every contiguous block [base, base + lo_step) where bits q0 and q1 are both 0.
    // Let lo = min(q0, q1) and hi = max(q0, q1). Because all bits strictly below lo vary
    // freely across [0, 2^lo), the innermost kernel always processes a contiguous slice of
    // length lo_step = 2^lo without any inner-loop bit-masking branches.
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

} // namespace qpu
