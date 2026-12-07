#pragma once

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace qpu {

// Complex amplitude type (IEEE-754 double precision: 16 bytes per amplitude).
using Complex = std::complex<double>;

// Fixed-size 2x2 unitary or Kraus matrix stored in row-major order: U[row][col].
using Matrix2x2 = std::array<std::array<Complex, 2>, 2>;

// Compile-time mathematical constants from C++20 <numbers>.
inline constexpr double kPi = std::numbers::pi;
inline constexpr double kInvSqrt2 = 0.5 * std::numbers::sqrt2; // 1 / sqrt(2)

namespace gates {

// Helper to reject NaN and +/-Infinity angles at gate-construction time.
inline void check_finite_angle(double theta) {
    if (!std::isfinite(theta)) {
        throw std::invalid_argument("Gate rotation angle must be finite.");
    }
}

// Identity gate I: leaves |0> and |1> unchanged.
inline constexpr Matrix2x2 I() noexcept {
    return {{{Complex{1.0, 0.0}, Complex{0.0, 0.0}},
             {Complex{0.0, 0.0}, Complex{1.0, 0.0}}}};
}

// Pauli-X (quantum NOT / bit-flip): maps |0> -> |1> and |1> -> |0>.
inline constexpr Matrix2x2 X() noexcept {
    return {{{Complex{0.0, 0.0}, Complex{1.0, 0.0}},
             {Complex{1.0, 0.0}, Complex{0.0, 0.0}}}};
}

// Pauli-Y (combined bit-flip and phase-flip): maps |0> -> i|1>, |1> -> -i|0>.
inline constexpr Matrix2x2 Y() noexcept {
    return {{{Complex{0.0, 0.0}, Complex{0.0, -1.0}},
             {Complex{0.0, 1.0}, Complex{0.0, 0.0}}}};
}

// Pauli-Z (phase-flip): leaves |0> unchanged and flips the sign of |1>.
inline constexpr Matrix2x2 Z() noexcept {
    return {{{Complex{1.0, 0.0}, Complex{0.0, 0.0}},
             {Complex{0.0, 0.0}, Complex{-1.0, 0.0}}}};
}

// Hadamard gate H: creates equal superpositions |0> -> (|0>+|1>)/sqrt(2) and |1> -> (|0>-|1>)/sqrt(2).
inline constexpr Matrix2x2 H() noexcept {
    return {{{Complex{kInvSqrt2, 0.0}, Complex{kInvSqrt2, 0.0}},
             {Complex{kInvSqrt2, 0.0}, Complex{-kInvSqrt2, 0.0}}}};
}

// Phase gate S = diag(1, i) = sqrt(Z): applies a +pi/2 phase to |1>.
inline constexpr Matrix2x2 S() noexcept {
    return {{{Complex{1.0, 0.0}, Complex{0.0, 0.0}},
             {Complex{0.0, 0.0}, Complex{0.0, 1.0}}}};
}

// Inverse phase gate S^dagger = diag(1, -i): applies a -pi/2 phase to |1>.
inline constexpr Matrix2x2 Sdg() noexcept {
    return {{{Complex{1.0, 0.0}, Complex{0.0, 0.0}},
             {Complex{0.0, 0.0}, Complex{0.0, -1.0}}}};
}

// T gate = diag(1, e^{i*pi/4}) = sqrt(S): non-Clifford gate needed for universal quantum computing.
inline constexpr Matrix2x2 T() noexcept {
    return {{{Complex{1.0, 0.0}, Complex{0.0, 0.0}},
             {Complex{0.0, 0.0}, Complex{kInvSqrt2, kInvSqrt2}}}};
}

// Square-root-of-X gate (IBM native pulse gate): satisfies SX * SX = X.
inline constexpr Matrix2x2 SX() noexcept {
    return {{{Complex{0.5, 0.5}, Complex{0.5, -0.5}},
             {Complex{0.5, -0.5}, Complex{0.5, 0.5}}}};
}

// Rotation around the Bloch X-axis: Rx(theta) = exp(-i * theta/2 * X).
inline Matrix2x2 Rx(double theta) {
    check_finite_angle(theta);
    const double c = std::cos(theta * 0.5);
    const double s = std::sin(theta * 0.5);
    return {{{Complex{c, 0.0}, Complex{0.0, -s}},
             {Complex{0.0, -s}, Complex{c, 0.0}}}};
}

// Rotation around the Bloch Y-axis: Ry(theta) = exp(-i * theta/2 * Y).
inline Matrix2x2 Ry(double theta) {
    check_finite_angle(theta);
    const double c = std::cos(theta * 0.5);
    const double s = std::sin(theta * 0.5);
    return {{{Complex{c, 0.0}, Complex{-s, 0.0}},
             {Complex{s, 0.0}, Complex{c, 0.0}}}};
}

// Rotation around the Bloch Z-axis: Rz(theta) = diag(e^{-i*theta/2}, e^{+i*theta/2}).
// On IBM superconducting hardware, Rz is implemented as a zero-duration virtual frame change.
inline Matrix2x2 Rz(double theta) {
    check_finite_angle(theta);
    return {{{std::polar(1.0, -theta * 0.5), Complex{0.0, 0.0}},
             {Complex{0.0, 0.0}, std::polar(1.0, theta * 0.5)}}};
}

// Hermitian conjugate (conjugate transpose): (U^dagger)[r][c] = conj(U[c][r]).
// Uses explicit real()/imag() scalar access so the function is strictly ISO C++20 constexpr
// across GCC, Clang, and MSVC STL (std::conj is not constexpr in C++20).
inline constexpr Matrix2x2 adjoint(const Matrix2x2& U) noexcept {
    return {{{Complex{U[0][0].real(), -U[0][0].imag()}, Complex{U[1][0].real(), -U[1][0].imag()}},
             {Complex{U[0][1].real(), -U[0][1].imag()}, Complex{U[1][1].real(), -U[1][1].imag()}}}};
}

// Exact 2x2 matrix multiplication C = A * B using explicit scalar real/imaginary arithmetic
// so matmul is strictly ISO C++20 constexpr across GCC, Clang, and MSVC STL.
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

// Frobenius norm ||A - B||_F = sqrt(sum_{i,j} |A[i][j] - B[i][j]|^2).
inline double frobenius_diff(const Matrix2x2& A, const Matrix2x2& B) {
    double sum = 0.0;
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            sum += std::norm(A[i][j] - B[i][j]);
        }
    }
    return std::sqrt(sum);
}

// Verifies finiteness and unitarity (U^dagger * U == I within tolerance tol).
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

} // namespace gates

// Supported gate opcodes in the intermediate representation (IR).
enum class GateType {
    X, Y, Z, H, S, Sdg, T, SX,
    Rx, Ry, Rz,
    CNOT, CZ, CPhase, SWAP
};

// Single instruction in a quantum circuit.
// For 1-qubit gates, q0 is the target qubit and q1 is unused (0).
// For 2-qubit gates, q0 is control (or first qubit for SWAP) and q1 is target (or second qubit).
// For parameterized rotations (Rx, Ry, Rz, CPhase), angle stores theta in radians.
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

// Ordered list of validated quantum gate instructions operating on a fixed-width qubit register.
class Circuit {
public:
    explicit Circuit(std::size_t num_qubits) : num_qubits_(num_qubits) {
        if (num_qubits == 0) {
            throw std::invalid_argument("Circuit requires at least 1 qubit.");
        }
    }

    [[nodiscard]] std::size_t num_qubits() const noexcept { return num_qubits_; }
    [[nodiscard]] const std::vector<GateOp>& ops() const noexcept { return ops_; }

    // Appends a gate instruction after validating qubit indices, wire distinctness, and finite angle.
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

    // Convenience builders for each gate opcode.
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

} // namespace qpu
