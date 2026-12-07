#pragma once

#include "qpu/statevector.hpp"
#include "qpu/types.hpp"

#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>

namespace qpu {

struct BitFlipQECResult {
    int injected_qubit;
    int syndrome_z0z1;
    int syndrome_z1z2;
    int diagnosed_qubit;
    double logical_fidelity;
};

inline BitFlipQECResult run_three_qubit_bitflip_qec(
    double theta, int injected_error_qubit, std::mt19937_64& rng) {
    gates::check_finite_angle(theta);
    if (injected_error_qubit < -1 || injected_error_qubit > 2) {
        throw std::invalid_argument("injected_error_qubit must be -1 (none) or in {0, 1, 2}.");
    }

    Statevector sv(5);

    sv.apply_single_qubit(0, gates::Ry(theta));

    sv.apply_cnot(0, 1);
    sv.apply_cnot(0, 2);

    if (injected_error_qubit >= 0 && injected_error_qubit <= 2) {
        sv.apply_x(static_cast<std::size_t>(injected_error_qubit));
    }

    sv.apply_cnot(0, 3);
    sv.apply_cnot(1, 3);
    sv.apply_cnot(1, 4);
    sv.apply_cnot(2, 4);

    const int z0z1 = (sv.measure_qubit(3, rng) == 0) ? +1 : -1;
    const int z1z2 = (sv.measure_qubit(4, rng) == 0) ? +1 : -1;

    int diagnosed = -1;
    if (z0z1 == -1 && z1z2 == +1)      diagnosed = 0;
    else if (z0z1 == -1 && z1z2 == -1) diagnosed = 1;
    else if (z0z1 == +1 && z1z2 == -1) diagnosed = 2;

    if (diagnosed >= 0) {
        sv.apply_x(static_cast<std::size_t>(diagnosed));
    }

    sv.apply_cnot(0, 2);
    sv.apply_cnot(0, 1);
    sv.apply_single_qubit(0, gates::Ry(-theta));

    return {injected_error_qubit, z0z1, z1z2, diagnosed, sv.probability_of_qubit(0, 0)};
}

}
