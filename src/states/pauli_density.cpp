#include <magicq/magic.hpp>
#include "core/detail.hpp"
#include <array>
#include <numeric>

// Pauli transfer matrix R_ab = tr(P_a U P_b U†)/2^k in an orthogonal Pauli
// basis. For a channel convention and its use in circuits, see Chow et al.,
// Phys. Rev. Lett. 109, 060501 (2012), doi:10.1103/PhysRevLett.109.060501.
namespace magicq {
using namespace detail;
namespace {
std::size_t site_stride(unsigned site) {
    return std::size_t(1) << (2 * site);
}

std::size_t pauli_index(unsigned n, std::size_t x, std::size_t z) {
    std::size_t idx = 0;
    for (unsigned q = 0; q < n; ++q) {
        const unsigned digit = ((x >> q) & 1) ^ (3 * ((z >> q) & 1));
        idx += digit * site_stride(q);
    }
    return idx;
}

struct PauliAction {
    unsigned flip = 0;
    std::array<Complex, 4> phase{1., 1., 1., 1.}; // P|j> = phase[j] |j XOR flip>
};
PauliAction pauli_action(unsigned code, unsigned sites) {
    PauliAction p;
    for (unsigned q = 0; q < sites; ++q) {
        unsigned digit = (code >> (2 * q)) & 3u;
        if (digit == 1 || digit == 2)
            p.flip |= 1u << q;
        for (unsigned j = 0; j < (1u << sites); ++j) {
            const double sign = (j & (1u << q)) ? -1. : 1.;
            if (digit == 2)
                p.phase[j] *= Complex(0., sign);
            else if (digit == 3)
                p.phase[j] *= sign;
        }
    }
    return p;
}
struct Row {
    unsigned terms = 0;
    std::array<unsigned, 16> input{};
    std::array<double, 16> value{};
};
using Transfer = std::array<Row, 16>;
Transfer transfer(const Gate &gate, double noise) {
    const auto &u = gate.matrix();
    const unsigned sites = static_cast<unsigned>(gate.sites().size()), d = 1u << sites, count = d * d;
    std::array<PauliAction, 16> actions;
    for (unsigned a = 0; a < count; ++a)
        actions[a] = pauli_action(a, sites);
    Transfer rows{};
    rows[0].terms = 1;
    rows[0].value[0] = 1.; // every unitary and depolarizing channel preserves trace
    for (unsigned a = 1; a < count; ++a) {
        const auto &out = actions[a];
        double decay = 1.;
        for (unsigned q = 0; q < sites; ++q)
            if ((a >> (2 * q)) & 3u)
                decay *= 1. - noise;
        for (unsigned b = 1; b < count; ++b) {
            const auto &in = actions[b];
            Complex sum{};
            for (unsigned j = 0; j < d; ++j) {
                const unsigned i = j ^ out.flip;
                for (unsigned k = 0; k < d; ++k)
                    sum += std::conj(out.phase[j]) * u[i * d + (k ^ in.flip)] * in.phase[k] *
                           std::conj(u[j * d + k]);
            }
            const double v = decay * sum.real() / d;
            if (v != 0.) {
                auto &row = rows[a];
                row.input[row.terms] = b;
                row.value[row.terms++] = v;
            }
        }
    }
    return rows;
}
template <unsigned Count>
void transform(std::vector<double> &a, const std::array<std::size_t, 16> &offset,
               const Transfer &matrix, std::size_t first, std::size_t second) {
    bool monomial = true;
    for (unsigned j = 0; j < Count; ++j)
        monomial = monomial && matrix[j].terms == 1;
    const auto lo = std::min(first, second), hi = std::max(first, second);
    const auto middle_span = Count == 4 ? 1u : hi;
    for (std::size_t outer = 0; outer < a.size(); outer += 4 * hi)
        for (std::size_t middle = 0; middle < middle_span; middle += 4 * lo)
            for (std::size_t k = 0; k < lo; ++k) {
                double *base = a.data() + outer + middle + k;
                std::array<double, Count> v;
                for (unsigned j = 0; j < Count; ++j)
                    v[j] = base[offset[j]];
                if (monomial) {
                    for (unsigned j = 1; j < Count; ++j)
                        base[offset[j]] = matrix[j].value[0] * v[matrix[j].input[0]];
                } else {
                    for (unsigned j = 1; j < Count; ++j) {
                        double w = 0.;
                        const auto &row = matrix[j];
                        for (unsigned l = 0; l < row.terms; ++l)
                            w += row.value[l] * v[row.input[l]];
                        base[offset[j]] = w;
                    }
                }
            }
}
} // namespace

PauliDensity::PauliDensity(unsigned n, std::vector<double> c) : n_(n), coeff_(std::move(c)) {}
PauliDensity PauliDensity::zero(unsigned n) {
    const auto d = dim(n);
    std::vector<double> values(mul(d, d));
    values[0] = 1.;
    for (unsigned q = 0; q < n; ++q) {
        auto step = site_stride(q);
        std::copy_n(values.begin(), step, values.begin() + 3 * step);
    }
    return {n, std::move(values)};
}
PauliDensity PauliDensity::from_density(const Density &rho) {
    const auto n = rho.qubits();
    const auto d = rho.dimension();
    std::vector<double> values(mul(d, d));
    std::vector<std::size_t> xidx(d), zidx(d);
    for (std::size_t i = 0; i < d; ++i) {
        xidx[i] = pauli_index(n, i, 0);
        zidx[i] = pauli_index(n, 0, i);
    }
    pauli_blocks(rho, [&](auto x, const auto &block) {
        for (std::size_t z = 0; z < d; ++z)
            values[xidx[x] ^ zidx[z]] = block[z];
    });
    return {n, std::move(values)};
}
double PauliDensity::coefficient(std::size_t x, std::size_t z) const {
    require(x < dim(n_) && z < dim(n_), "Pauli mask outside the register");
    return coeff_[pauli_index(n_, x, z)];
}
void PauliDensity::apply(const Gate &g, double p) {
    probability(p);
    check_sites(n_, g.sites());
    auto matrix = transfer(g, p);
    const auto first = site_stride(g.sites()[0]);
    std::array<std::size_t, 16> offset{};
    if (g.sites().size() == 1) {
        for (unsigned j = 0; j < 4; ++j)
            offset[j] = j * first;
        transform<4>(coeff_, offset, matrix, first, first);
    } else {
        const auto second = site_stride(g.sites()[1]);
        for (unsigned j = 0; j < 16; ++j)
            offset[j] = (j % 4) * first + (j / 4) * second;
        transform<16>(coeff_, offset, matrix, first, second);
    }
}
void PauliDensity::depolarize(unsigned q, double p) {
    require(q < n_, "site outside Pauli register");
    probability(p);
    const auto step = site_stride(q);
    for (std::size_t base = 0; base < coeff_.size(); base += 4 * step)
        for (std::size_t i = base + step; i < base + 4 * step; ++i)
            coeff_[i] *= 1. - p;
}
void Circuit::apply(PauliDensity &state) const {
    require(state.qubits() == qubits(), "circuit/state size mismatch");
    for (const auto &g : gates())
        state.apply(g);
}
} // namespace magicq
