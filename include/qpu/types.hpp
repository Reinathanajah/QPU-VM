#pragma once

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace qpu {

using Complex = std::complex<double>;

using Matrix2x2 = std::array<std::array<Complex, 2>, 2>;

inline constexpr double kPi = std::numbers::pi;
inline constexpr double kInvSqrt2 = 0.5 * std::numbers::sqrt2;

namespace gates {

inline void check_finite_angle(double theta) {
    if (!std::isfinite(theta)) {
        throw std::invalid_argument("Gate rotation angle must be finite.");
    }
}

inline constexpr Matrix2x2 I() noexcept {
    return {{{Complex{1.0, 0.0}, Complex{0.0, 0.0}},
             {Complex{0.0, 0.0}, Complex{1.0, 0.0}}}};
}

inline constexpr Matrix2x2 X() noexcept {
    return {{{Complex{0.0, 0.0}, Complex{1.0, 0.0}},
             {Complex{1.0, 0.0}, Complex{0.0, 0.0}}}};
}

inline constexpr Matrix2x2 Y() noexcept {
    return {{{Complex{0.0, 0.0}, Complex{0.0, -1.0}},
             {Complex{0.0, 1.0}, Complex{0.0, 0.0}}}};
}

inline constexpr Matrix2x2 Z() noexcept {
    return {{{Complex{1.0, 0.0}, Complex{0.0, 0.0}},
             {Complex{0.0, 0.0}, Complex{-1.0, 0.0}}}};
}

inline constexpr Matrix2x2 H() noexcept {
    return {{{Complex{kInvSqrt2, 0.0}, Complex{kInvSqrt2, 0.0}},
             {Complex{kInvSqrt2, 0.0}, Complex{-kInvSqrt2, 0.0}}}};
}

inline constexpr Matrix2x2 S() noexcept {
    return {{{Complex{1.0, 0.0}, Complex{0.0, 0.0}},
             {Complex{0.0, 0.0}, Complex{0.0, 1.0}}}};
}

inline constexpr Matrix2x2 Sdg() noexcept {
    return {{{Complex{1.0, 0.0}, Complex{0.0, 0.0}},
             {Complex{0.0, 0.0}, Complex{0.0, -1.0}}}};
}

inline constexpr Matrix2x2 T() noexcept {
    return {{{Complex{1.0, 0.0}, Complex{0.0, 0.0}},
             {Complex{0.0, 0.0}, Complex{kInvSqrt2, kInvSqrt2}}}};
}

inline constexpr Matrix2x2 SX() noexcept {
    return {{{Complex{0.5, 0.5}, Complex{0.5, -0.5}},
             {Complex{0.5, -0.5}, Complex{0.5, 0.5}}}};
}

inline Matrix2x2 Rx(double theta) {
    check_finite_angle(theta);
    const double c = std::cos(theta * 0.5);
    const double s = std::sin(theta * 0.5);
    return {{{Complex{c, 0.0}, Complex{0.0, -s}},
             {Complex{0.0, -s}, Complex{c, 0.0}}}};
}

inline Matrix2x2 Ry(double theta) {
    check_finite_angle(theta);
    const double c = std::cos(theta * 0.5);
    const double s = std::sin(theta * 0.5);
    return {{{Complex{c, 0.0}, Complex{-s, 0.0}},
             {Complex{s, 0.0}, Complex{c, 0.0}}}};
}

inline Matrix2x2 Rz(double theta) {
    check_finite_angle(theta);
    return {{{std::polar(1.0, -theta * 0.5), Complex{0.0, 0.0}},
             {Complex{0.0, 0.0}, std::polar(1.0, theta * 0.5)}}};
}

inline constexpr Matrix2x2 adjoint(const Matrix2x2& U) noexcept {
    return {{{Complex{U[0][0].real(), -U[0][0].imag()}, Complex{U[1][0].real(), -U[1][0].imag()}},
             {Complex{U[0][1].real(), -U[0][1].imag()}, Complex{U[1][1].real(), -U[1][1].imag()}}}};
}

inline constexpr Matrix2x2 matmul(const Matrix2x2& A, const Matrix2x2& B) noexcept {
    Matrix2x2 C{};
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            const double re = (A[i][0].real() * B[0][j].real() - A[i][0].imag() * B[0][j].imag())
                            + (A[i][1].real() * B[1][j].real() - A[i][1].imag() * B[1][j].imag());
            const double im = (A[i][0].real() * B[0][j].imag() + A[i][0].imag() * B[0][j].real())
                            + (A[i][1].real() * B[1][j].imag() + A[i][1].imag() * B[1][j].real());
            C[i][j] = Complex{re, im};
        }
    }
    return C;
}

inline double frobenius_diff(const Matrix2x2& A, const Matrix2x2& B) {
    double sum = 0.0;
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            sum += std::norm(A[i][j] - B[i][j]);
        }
    }
    return std::sqrt(sum);
}

inline bool is_unitary(const Matrix2x2& U, double tol = 1e-12) {
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            if (!std::isfinite(U[i][j].real()) || !std::isfinite(U[i][j].imag())) {
                return false;
            }
        }
    }
    return frobenius_diff(matmul(adjoint(U), U), I()) < tol;
}

}

enum class GateType {
    X, Y, Z, H, S, Sdg, T, SX,
    Rx, Ry, Rz,
    CNOT, CZ, CPhase, SWAP
};

struct GateOp {
    GateType type;
    std::size_t q0{0};
    std::size_t q1{0};
    double angle{0.0};

    [[nodiscard]] bool is_two_qubit() const noexcept {
        return type == GateType::CNOT || type == GateType::CZ ||
               type == GateType::CPhase || type == GateType::SWAP;
    }

    [[nodiscard]] bool is_parameterized() const noexcept {
        return type == GateType::Rx || type == GateType::Ry ||
               type == GateType::Rz || type == GateType::CPhase;
    }
};

class Circuit {
public:
    explicit Circuit(std::size_t num_qubits) : num_qubits_(num_qubits) {
        if (num_qubits == 0) {
            throw std::invalid_argument("Circuit requires at least 1 qubit.");
        }
    }

    [[nodiscard]] std::size_t num_qubits() const noexcept { return num_qubits_; }
    [[nodiscard]] const std::vector<GateOp>& ops() const noexcept { return ops_; }

    void add(const GateOp& op) {
        if (op.q0 >= num_qubits_ || (op.is_two_qubit() && op.q1 >= num_qubits_)) {
            throw std::out_of_range("Qubit index out of range.");
        }
        if (op.is_two_qubit() && op.q0 == op.q1) {
            throw std::invalid_argument("Two-qubit gate requires distinct qubits.");
        }
        if (!std::isfinite(op.angle)) {
            throw std::invalid_argument("Gate rotation angle must be finite.");
        }
        ops_.push_back(op);
    }

    void x(std::size_t q)                   { add({GateType::X, q, 0, 0.0}); }
    void y(std::size_t q)                   { add({GateType::Y, q, 0, 0.0}); }
    void z(std::size_t q)                   { add({GateType::Z, q, 0, 0.0}); }
    void h(std::size_t q)                   { add({GateType::H, q, 0, 0.0}); }
    void s(std::size_t q)                   { add({GateType::S, q, 0, 0.0}); }
    void sdg(std::size_t q)                 { add({GateType::Sdg, q, 0, 0.0}); }
    void t(std::size_t q)                   { add({GateType::T, q, 0, 0.0}); }
    void sx(std::size_t q)                  { add({GateType::SX, q, 0, 0.0}); }
    void rx(std::size_t q, double theta)    { add({GateType::Rx, q, 0, theta}); }
    void ry(std::size_t q, double theta)    { add({GateType::Ry, q, 0, theta}); }
    void rz(std::size_t q, double theta)    { add({GateType::Rz, q, 0, theta}); }
    void cnot(std::size_t c, std::size_t t) { add({GateType::CNOT, c, t, 0.0}); }
    void cz(std::size_t c, std::size_t t)   { add({GateType::CZ, c, t, 0.0}); }
    void cphase(std::size_t c, std::size_t t, double theta) {
        add({GateType::CPhase, c, t, theta});
    }
    void swap(std::size_t a, std::size_t b) { add({GateType::SWAP, a, b, 0.0}); }

private:
    std::size_t num_qubits_;
    std::vector<GateOp> ops_;
};

}
