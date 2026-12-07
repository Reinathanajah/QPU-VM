#pragma once

#include "qpu/statevector.hpp"
#include "qpu/types.hpp"

#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>

namespace qpu {

// Diagnostic output of a single 3-qubit bit-flip error-correction cycle.
struct BitFlipQECResult {
    int injected_qubit;      // -1 for no error, or 0/1/2 for single-qubit X error site
    int syndrome_z0z1;       // +1 if qubits (0, 1) have even parity, -1 if odd parity
    int syndrome_z1z2;       // +1 if qubits (1, 2) have even parity, -1 if odd parity
    int diagnosed_qubit;     // Inferred error site (-1, 0, 1, or 2) from syndrome lookup
    double logical_fidelity; // Overlap probability |<psi_orig|psi_recovered>|^2 after uncompute
};

// Executes the 3-qubit bit-flip repetition code with mid-circuit stabilizer measurement:
//   Data register:    qubits 0, 1, 2  (encodes alpha|0> + beta|1> -> alpha|000> + beta|111>)
//   Ancilla register: qubits 3, 4     (measures parity stabilizers Z0*Z1 and Z1*Z2)
//
// Why this preserves superposition:
//   Measuring ancillas 3 and 4 learns only whether neighboring data qubits agree or disagree,
//   revealing the error location without learning alpha or beta. Classical feed-forward then
//   applies X to the diagnosed qubit, restoring the encoded logical state with unit fidelity.
inline BitFlipQECResult run_three_qubit_bitflip_qec(
    double theta, int injected_error_qubit, std::mt19937_64& rng) {
    gates::check_finite_angle(theta);
    if (injected_error_qubit < -1 || injected_error_qubit > 2) {
        throw std::invalid_argument("injected_error_qubit must be -1 (none) or in {0, 1, 2}.");
    }

    Statevector sv(5);

    // 1. Prepare arbitrary logical superposition |psi> = cos(theta/2)|0> + sin(theta/2)|1>.
    sv.apply_single_qubit(0, gates::Ry(theta));

    // 2. Encode into the 3-qubit repetition subspace: alpha|000> + beta|111>.
    sv.apply_cnot(0, 1);
    sv.apply_cnot(0, 2);

    // 3. Inject an optional single-qubit bit-flip (Pauli-X) fault on data qubit 0, 1, or 2.
    if (injected_error_qubit >= 0 && injected_error_qubit <= 2) {
        sv.apply_x(static_cast<std::size_t>(injected_error_qubit));
    }

    // 4. Extract stabilizer syndromes non-destructively into ancillas 3 (Z0*Z1) and 4 (Z1*Z2).
    sv.apply_cnot(0, 3);
    sv.apply_cnot(1, 3);
    sv.apply_cnot(1, 4);
    sv.apply_cnot(2, 4);

    // 5. Measure parity ancillas mid-circuit: outcome 0 -> eigenvalue +1, outcome 1 -> -1.
    const int z0z1 = (sv.measure_qubit(3, rng) == 0) ? +1 : -1;
    const int z1z2 = (sv.measure_qubit(4, rng) == 0) ? +1 : -1;

    // 6. Decode the 2-bit syndrome table into the unique single-qubit error site:
    //      (+1, +1) -> no error (-1)
    //      (-1, +1) -> qubit 0 flipped
    //      (-1, -1) -> qubit 1 flipped
    //      (+1, -1) -> qubit 2 flipped
    int diagnosed = -1;
    if (z0z1 == -1 && z1z2 == +1)      diagnosed = 0;
    else if (z0z1 == -1 && z1z2 == -1) diagnosed = 1;
    else if (z0z1 == +1 && z1z2 == -1) diagnosed = 2;

    // 7. Apply classical feed-forward recovery gate X on the diagnosed data qubit.
    if (diagnosed >= 0) {
        sv.apply_x(static_cast<std::size_t>(diagnosed));
    }

    // 8. Decode back to qubit 0 and apply Ry(-theta) so perfect recovery yields P(q0 = 0) = 1.
    sv.apply_cnot(0, 2);
    sv.apply_cnot(0, 1);
    sv.apply_single_qubit(0, gates::Ry(-theta));

    return {injected_error_qubit, z0z1, z1z2, diagnosed, sv.probability_of_qubit(0, 0)};
}

} // namespace qpu
