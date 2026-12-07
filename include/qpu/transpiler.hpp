#pragma once

#include "qpu/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qpu {

// Undirected hardware connectivity graph describing which physical qubit pairs
// support direct two-qubit CNOT execution without inserting SWAP gates.
struct CouplingMap {
    std::string name;
    std::size_t num_qubits;
    std::vector<std::vector<std::size_t>> adj;

    // Fully connected graph: every distinct pair (i, j) is directly coupled (zero SWAPs needed).
    static CouplingMap all_to_all(std::size_t n) {
        if (n == 0) throw std::invalid_argument("CouplingMap requires at least 1 qubit.");
        CouplingMap cm{"All-to-All", n, std::vector<std::vector<std::size_t>>(n)};
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                if (i != j) cm.adj[i].push_back(j);
            }
        }
        return cm;
    }

    // 1D nearest-neighbor chain: 0 - 1 - 2 - ... - (n - 1).
    static CouplingMap linear_chain(std::size_t n) {
        if (n == 0) throw std::invalid_argument("CouplingMap requires at least 1 qubit.");
        CouplingMap cm{"Linear Chain", n, std::vector<std::vector<std::size_t>>(n)};
        for (std::size_t i = 0; i + 1 < n; ++i) {
            cm.add_edge(i, i + 1);
        }
        return cm;
    }

    // 7-qubit H-bridge heavy-hex cell (IBM Falcon/Eagle topology primitive):
    //   Top row:    0 - 1 - 2
    //   Bridge:         1 - 3 - 5
    //   Bottom row: 4 - 5 - 6
    static CouplingMap heavy_hex_7() {
        CouplingMap cm{"Heavy-Hex 7Q", 7, std::vector<std::vector<std::size_t>>(7)};
        cm.add_edge(0, 1);
        cm.add_edge(1, 2);
        cm.add_edge(1, 3);
        cm.add_edge(3, 5);
        cm.add_edge(4, 5);
        cm.add_edge(5, 6);
        return cm;
    }

    // Inserts an undirected coupling edge between distinct valid physical qubits (idempotent).
    void add_edge(std::size_t u, std::size_t v) {
        if (u >= num_qubits || v >= num_qubits) {
            throw std::out_of_range("Coupling edge qubit index out of range.");
        }
        if (u == v) {
            throw std::invalid_argument("Coupling edge requires two distinct qubits.");
        }
        if (!connected(u, v)) {
            adj[u].push_back(v);
            adj[v].push_back(u);
        }
    }

    // Returns true if physical qubits u and v share a direct hardware coupling link.
    [[nodiscard]] bool connected(std::size_t u, std::size_t v) const {
        if (u >= num_qubits || v >= num_qubits) {
            throw std::out_of_range("Coupling query qubit index out of range.");
        }
        return std::find(adj[u].begin(), adj[u].end(), v) != adj[u].end();
    }

    // Computes a minimum-hop path from physical qubit `src` to `dst` using Breadth-First Search.
    // Throws std::runtime_error if the hardware coupling graph is disconnected between src and dst.
    [[nodiscard]] std::vector<std::size_t> shortest_path(std::size_t src, std::size_t dst) const {
        if (src >= num_qubits || dst >= num_qubits) {
            throw std::out_of_range("Shortest-path qubit index out of range.");
        }
        std::vector<int> parent(num_qubits, -1);
        std::vector<bool> visited(num_qubits, false);
        std::queue<std::size_t> q;
        q.push(src);
        visited[src] = true;

        while (!q.empty()) {
            const std::size_t cur = q.front();
            q.pop();
            if (cur == dst) break;
            for (std::size_t nxt : adj[cur]) {
                if (!visited[nxt]) {
                    visited[nxt] = true;
                    parent[nxt] = static_cast<int>(cur);
                    q.push(nxt);
                }
            }
        }
        if (!visited[dst]) {
            throw std::runtime_error("Coupling map is disconnected.");
        }
        std::vector<std::size_t> path;
        for (int v = static_cast<int>(dst); v != -1; v = parent[static_cast<std::size_t>(v)]) {
            path.push_back(static_cast<std::size_t>(v));
        }
        std::reverse(path.begin(), path.end());
        return path;
    }
};

// Summary gate-count and critical-path depth statistics for a quantum circuit.
struct CircuitMetrics {
    std::size_t single_qubit_gates{0};
    std::size_t two_qubit_gates{0};
    std::size_t total_gates{0};
    std::size_t depth{0};
    std::size_t inserted_swaps{0};
};

// First-order superconducting hardware feasibility estimate comparing 2Q gate infidelity
// against the T2 coherence layer budget.
struct ErrorBudget {
    double coherence_layer_limit{0.0};
    double prob_error_free{1.0};
    std::string bottleneck;
};

// Output of transpilation: hardware-legal native circuit, final logical-to-physical mapping,
// and before/after circuit metrics.
struct TranspileResult {
    Circuit native_circuit;
    std::vector<std::size_t> logical_to_physical;
    CircuitMetrics before;
    CircuitMetrics after;
};

// Computes gate counts and ASAP (As-Soon-As-Possible) critical-path circuit depth.
// Each two-qubit gate synchronizes both wires to max(depth[q0], depth[q1]) + 1.
inline CircuitMetrics analyze_circuit(const Circuit& c, std::size_t swaps = 0) {
    CircuitMetrics m;
    m.inserted_swaps = swaps;
    std::vector<std::size_t> wire_depth(c.num_qubits(), 0);
    for (const auto& op : c.ops()) {
        if (op.is_two_qubit()) {
            ++m.two_qubit_gates;
            const std::size_t d = std::max(wire_depth[op.q0], wire_depth[op.q1]) + 1;
            wire_depth[op.q0] = d;
            wire_depth[op.q1] = d;
        } else {
            ++m.single_qubit_gates;
            wire_depth[op.q0] += 1;
        }
    }
    m.total_gates = m.single_qubit_gates + m.two_qubit_gates;
    m.depth = wire_depth.empty() ? 0 : *std::max_element(wire_depth.begin(), wire_depth.end());
    return m;
}

// Estimates error-free execution probability P_ok = (1 - p_2q)^(N_2q) and identifies whether
// 2-qubit gate infidelity or T2 decoherence dominates the circuit error budget.
inline ErrorBudget estimate_error_budget(
    const CircuitMetrics& metrics, double t2_us, double t_gate_ns, double p_2q) {
    if (!std::isfinite(t2_us) || !std::isfinite(t_gate_ns) || !std::isfinite(p_2q) ||
        !(t2_us > 0.0) || !(t_gate_ns > 0.0) || !(p_2q >= 0.0 && p_2q <= 1.0)) {
        throw std::invalid_argument("Error-budget parameters must be finite and within valid physical bounds.");
    }
    ErrorBudget b;
    b.coherence_layer_limit = (t2_us * 1000.0) / t_gate_ns;
    b.prob_error_free = std::pow(1.0 - p_2q, static_cast<double>(metrics.two_qubit_gates));
    const double coherence_ratio = static_cast<double>(metrics.depth) / b.coherence_layer_limit;
    const double gate_error_loss = 1.0 - b.prob_error_free;
    b.bottleneck = (gate_error_loss > coherence_ratio) ? "2Q gate error" : "T2 coherence";
    return b;
}

// Hardware-aware transpiler targeting the IBM native basis {Rz(theta), SX, X, CNOT}.
//
// Compilation pipeline:
//   1. Layout: starts with the identity bijection logical_q -> physical_q (l2p[q] = q).
//   2. Routing: before each 2-qubit gate on (la, lb), if physical wires l2p[la] and l2p[lb]
//      are not adjacent in `map`, computes a BFS shortest path and inserts 3-CNOT SWAPs along
//      the path until both logical qubits occupy neighboring physical wires.
//   3. Synthesis: decomposes every logical 1Q and 2Q gate into exact IBM native gate sequences
//      (equivalent up to global phase, which leaves all measurement probabilities unchanged).
class Transpiler {
public:
    static TranspileResult transpile_to_ibm_native(
        const Circuit& logical, const CouplingMap& map) {
        if (map.num_qubits == 0 || logical.num_qubits() > map.num_qubits) {
            throw std::invalid_argument("Logical circuit exceeds hardware qubit count.");
        }

        Circuit out(map.num_qubits);
        // Maintain dual bijections:
        //   l2p[logical_q]  = current physical wire holding logical_q
        //   p2l[physical_q] = logical qubit currently stored on physical_q
        std::vector<std::size_t> l2p(map.num_qubits);
        std::vector<std::size_t> p2l(map.num_qubits);
        std::iota(l2p.begin(), l2p.end(), 0);
        std::iota(p2l.begin(), p2l.end(), 0);

        std::size_t swap_count = 0;

        // Emits a physical SWAP across adjacent edge (p_a, p_b) as 3 alternating CNOTs,
        // then updates both l2p and p2l so subsequent gates track the relocated logical qubits.
        auto emit_native_swap = [&](std::size_t p_a, std::size_t p_b) {
            out.cnot(p_a, p_b);
            out.cnot(p_b, p_a);
            out.cnot(p_a, p_b);
            const std::size_t la = p2l[p_a];
            const std::size_t lb = p2l[p_b];
            std::swap(p2l[p_a], p2l[p_b]);
            l2p[la] = p_b;
            l2p[lb] = p_a;
            ++swap_count;
        };

        // Moves logical_a step-by-step along the BFS shortest path toward logical_b
        // until logical_a sits at path[path.size() - 2], which is directly coupled to path.back().
        auto route_adjacent = [&](std::size_t logical_a, std::size_t logical_b) {
            const std::size_t pa = l2p[logical_a];
            const std::size_t pb = l2p[logical_b];
            if (map.connected(pa, pb)) return;
            const auto path = map.shortest_path(pa, pb);
            for (std::size_t k = 0; k + 2 < path.size(); ++k) {
                emit_native_swap(path[k], path[k + 1]);
            }
        };

        // Synthesizes any supported 1-qubit gate into {Rz, SX, X} (exact up to global phase):
        //   H          ~ Rz(pi/2) * SX * Rz(pi/2)
        //   Ry(theta)  ~ Rz(pi) * SX * Rz(theta + pi) * SX
        //   Rx(theta)  ~ Rz(pi/2) * SX * Rz(theta + pi) * SX * Rz(pi/2)
        //   Y          ~ Rz(pi) * X
        // Note: gates emitted first act first on |psi>, corresponding to rightmost matrix factors.
        auto emit_native_1q = [&](GateType type, std::size_t pq, double theta) {
            switch (type) {
                case GateType::X:   out.x(pq); break;
                case GateType::Y:   out.x(pq); out.rz(pq, kPi); break;
                case GateType::Z:   out.rz(pq, kPi); break;
                case GateType::S:   out.rz(pq, kPi * 0.5); break;
                case GateType::Sdg: out.rz(pq, -kPi * 0.5); break;
                case GateType::T:   out.rz(pq, kPi * 0.25); break;
                case GateType::SX:  out.sx(pq); break;
                case GateType::Rz:  out.rz(pq, theta); break;
                case GateType::H:
                    out.rz(pq, kPi * 0.5);
                    out.sx(pq);
                    out.rz(pq, kPi * 0.5);
                    break;
                case GateType::Ry:
                    out.sx(pq);
                    out.rz(pq, theta + kPi);
                    out.sx(pq);
                    out.rz(pq, kPi);
                    break;
                case GateType::Rx:
                    out.rz(pq, kPi * 0.5);
                    out.sx(pq);
                    out.rz(pq, theta + kPi);
                    out.sx(pq);
                    out.rz(pq, kPi * 0.5);
                    break;
                default:
                    throw std::logic_error("Unexpected 2Q gate in 1Q emitter.");
            }
        };

        for (const auto& op : logical.ops()) {
            if (!op.is_two_qubit()) {
                emit_native_1q(op.type, l2p[op.q0], op.angle);
            } else {
                route_adjacent(op.q0, op.q1);
                const std::size_t pc = l2p[op.q0];
                const std::size_t pt = l2p[op.q1];
                switch (op.type) {
                    case GateType::CNOT:
                        out.cnot(pc, pt);
                        break;
                    case GateType::CZ:
                        // CZ(c, t) = (I (x) H) * CNOT(c, t) * (I (x) H).
                        emit_native_1q(GateType::H, pt, 0.0);
                        out.cnot(pc, pt);
                        emit_native_1q(GateType::H, pt, 0.0);
                        break;
                    case GateType::CPhase:
                        // Standard 2-CNOT decomposition of diag(1, 1, 1, e^{i*theta}) up to e^{i*theta/4}:
                        //   Rz(theta/2) on pc and pt, CNOT(pc, pt), Rz(-theta/2) on pt, CNOT(pc, pt).
                        out.rz(pc, op.angle * 0.5);
                        out.rz(pt, op.angle * 0.5);
                        out.cnot(pc, pt);
                        out.rz(pt, -op.angle * 0.5);
                        out.cnot(pc, pt);
                        break;
                    case GateType::SWAP:
                        // Explicit logical SWAP synthesized in place via 3 native CNOTs.
                        out.cnot(pc, pt);
                        out.cnot(pt, pc);
                        out.cnot(pc, pt);
                        break;
                    default:
                        break;
                }
            }
        }

        const auto before = analyze_circuit(logical, 0);
        const auto after = analyze_circuit(out, swap_count);
        return {std::move(out), std::move(l2p), before, after};
    }
};

} // namespace qpu
