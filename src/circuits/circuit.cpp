#include <magicq/states.hpp>
#include "core/detail.hpp"

namespace magicq {
using namespace detail;

Gate::Gate(std::vector<unsigned> targets, Amplitudes u)
    : sites_(std::move(targets)), matrix_(std::move(u)) {
    const auto &sites = sites_;
    const auto &matrix = matrix_;
    require(sites.size() == 1 || sites.size() == 2, "gates need one or two sites");
    require(sites.size() == 1 || sites[0] != sites[1], "repeated gate site");
    const auto d = dim(static_cast<unsigned>(sites.size()));
    require(matrix.size() == d * d, "invalid gate shape");
    finite(matrix);
    for (std::size_t i = 0; i < d; ++i)
        for (std::size_t j = 0; j < d; ++j) {
            Complex dot = 0;
            for (std::size_t k = 0; k < d; ++k)
                dot += std::conj(matrix[k * d + i]) * matrix[k * d + j];
            require(std::abs(dot - double(i == j)) < 1e-10, "gate must be unitary");
        }
}
Circuit::Circuit(unsigned qubits) : n_(qubits) {
    require(n_ > 0, "empty circuit");
}
Circuit &Circuit::add(Gate g) {
    check_sites(n_, g.sites());
    gates_.push_back(std::move(g));
    return *this;
}
Circuit &Circuit::h(unsigned q) {
    double a = std::sqrt(0.5);
    return add({{q}, {a, a, a, -a}});
}
Circuit &Circuit::x(unsigned q) {
    return add({{q}, {0, 1, 1, 0}});
}
Circuit &Circuit::y(unsigned q) {
    return add({{q}, {0, Complex(0, -1), Complex(0, 1), 0}});
}
Circuit &Circuit::z(unsigned q) {
    return add({{q}, {1, 0, 0, -1}});
}
Circuit &Circuit::s(unsigned q) {
    return add({{q}, {1, 0, 0, Complex(0, 1)}});
}
Circuit &Circuit::t(unsigned q) {
    return add({{q}, {1, 0, 0, std::polar(1.0, std::acos(-1.0) / 4)}});
}
Circuit &Circuit::rx(unsigned q, double angle) {
    double c = std::cos(angle / 2);
    Complex s(0, -std::sin(angle / 2));
    return add({{q}, {c, s, s, c}});
}
Circuit &Circuit::ry(unsigned q, double angle) {
    const double c = std::cos(angle / 2), s = std::sin(angle / 2);
    return add({{q}, {c, -s, s, c}});
}
Circuit &Circuit::rz(unsigned q, double angle) {
    return add({{q}, {std::polar(1.0, -angle / 2), 0, 0, std::polar(1.0, angle / 2)}});
}
Circuit &Circuit::cnot(unsigned c, unsigned t) {
    return add({{c, t}, {1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0}});
}
Circuit &Circuit::cz(unsigned a, unsigned b) {
    return add({{a, b}, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1}});
}
Circuit &Circuit::swap(unsigned a, unsigned b) {
    return add({{a, b}, {1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1}});
}
Circuit Circuit::adjoint() const {
    Circuit result(n_);
    result.gates_.reserve(gates_.size());
    for (auto it = gates_.rbegin(); it != gates_.rend(); ++it) {
        const auto d = dim(static_cast<unsigned>(it->sites().size()));
        Amplitudes matrix(d * d);
        for (std::size_t i = 0; i < d; ++i)
            for (std::size_t j = 0; j < d; ++j)
                matrix[i * d + j] = std::conj(it->matrix()[j * d + i]);
        result.add({it->sites(), std::move(matrix)});
    }
    return result;
}
void Circuit::apply(State &s) const {
    require(n_ == s.qubits(), "circuit/state size mismatch");
    for (const auto &g : gates_)
        s.apply(g);
}
void Circuit::apply(Density &s) const {
    require(n_ == s.qubits(), "circuit/density size mismatch");
    for (const auto &g : gates_)
        s.apply(g);
}

Circuit xxz_step(unsigned n, double dt, double delta, double exchange) {
    Circuit result(n);
    require(std::isfinite(dt) && std::isfinite(delta) && std::isfinite(exchange),
            "non-finite XXZ parameter");
    auto layer = [&](unsigned parity, double time) {
        auto parallel = std::polar(1.0, -time * exchange * delta / 4), phase = std::conj(parallel);
        auto stay = phase * std::cos(time * exchange / 2),
             swap = phase * Complex(0, -std::sin(time * exchange / 2));
        for (unsigned q = parity; q + 1 < n; q += 2)
            result.add({{q, q + 1},
                        {parallel, 0, 0, 0, 0, stay, swap, 0, 0, swap, stay, 0, 0, 0, 0, parallel}});
    };
    layer(0, dt / 2);
    layer(1, dt);
    layer(0, dt / 2);
    return result;
}
} // namespace magicq
