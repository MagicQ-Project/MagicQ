// Two-site density-matrix renormalization group. White, doi:10.1103/PhysRevLett.69.2863;
// MPS sweep formulation, Schollwöck, doi:10.1016/j.aop.2010.09.012.
#include "chain.hpp"
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <array>
#include <random>
namespace magicq {
using namespace detail;
namespace {
using Mat = Eigen::MatrixXcd;
using Vec = Eigen::VectorXcd;
using Env = std::vector<Mat>;
using Slices = std::array<Mat, 2>;
Slices physical(const SiteTensor &a) {
    Slices s{Mat(a.left, a.right), Mat(a.left, a.right)};
    for (unsigned i = 0; i < 2; ++i)
        for (std::size_t l = 0; l < a.left; ++l)
            for (std::size_t r = 0; r < a.right; ++r)
                s[i](l, r) = at(a, l, i, r);
    return s;
}
void put(SiteTensor &w, std::size_t l, std::size_t r, char name, double coeff) {
    std::array<Complex, 4> m{};
    switch (name) {
    case 'I':
        m = {1, 0, 0, 1};
        break;
    case 'X':
        m = {0, 1, 1, 0};
        break;
    case 'Y':
        m = {0, Complex(0, 1), Complex(0, -1), 0};
        break;
    case 'Z':
        m = {1, 0, 0, -1};
        break;
    default:
        throw std::invalid_argument("Pauli word expects I, X, Y or Z");
    }
    for (unsigned i = 0; i < 4; ++i)
        at(w, l, i, r) += coeff * m[i];
}
Env boundary() {
    return {Mat::Ones(1, 1)};
}
Env advance(const Env &env, const SiteTensor &a, const SiteTensor &w, bool from_left) {
    const auto s = physical(a);
    auto n = from_left ? w.right : w.left, dim = from_left ? a.right : a.left;
    Env result(n, Mat::Zero(dim, dim));
    for (std::size_t l = 0; l < w.left; ++l)
        for (std::size_t r = 0; r < w.right; ++r)
            for (unsigned j = 0; j < 2; ++j)
                for (unsigned i = 0; i < 2; ++i) {
                    const auto c = at(w, l, i + 2 * j, r);
                    if (c == Complex{})
                        continue;
                    if (from_left)
                        result[r].noalias() += c * (s[i].adjoint() * env[l] * s[j]);
                    else
                        result[l].noalias() += c * (s[i].conjugate() * env[r] * s[j].transpose());
                }
    return result;
}
struct Action {
    std::size_t left, right;
    unsigned out, in;
    Complex weight;
};
class Effective {
  public:
    Effective(const Env &left, const Env &right, const SiteTensor &a, const SiteTensor &b)
        : left_(left), right_(right) {
        for (std::size_t l = 0; l < a.left; ++l)
            for (std::size_t r = 0; r < b.right; ++r)
                for (unsigned t = 0; t < 4; ++t)
                    for (unsigned s = 0; s < 4; ++s) {
                        Complex weight = 0;
                        for (std::size_t m = 0; m < a.right; ++m)
                            weight += at(a, l, (s & 1) + 2 * (t & 1), m) *
                                      at(b, m, (s >> 1) + 2 * (t >> 1), r);
                        if (weight != Complex{})
                            terms_.push_back({l, r, s, t, weight});
                    }
    }
    Vec operator()(const Vec &v) const {
        auto l = left_.front().rows(), r = right_.front().rows(), stride = l * r;
        Vec out = Vec::Zero(v.size());
        for (const auto &term : terms_) {
            Eigen::Map<const Mat> x(v.data() + term.in * stride, l, r);
            Eigen::Map<Mat> y(out.data() + term.out * stride, l, r);
            y.noalias() += term.weight * (left_[term.left] * x * right_[term.right].transpose());
        }
        return out;
    }

  private:
    const Env &left_;
    const Env &right_;
    std::vector<Action> terms_;
};
struct Ritz {
    Vec vector;
    double residual;
};
Ritz lowest(const Effective &h, Vec v, const DmrgOptions &opt, std::mt19937_64 &rng) {
    // A reproducible small full-space component lets a product seed leave its initial sector.
    const double jitter = opt.initial_jitter / std::sqrt(double(v.size()));
    for (Eigen::Index i = 0; i < v.size(); ++i) {
        double a = double(rng() >> 11) * 0x1.0p-52 - 1, b = double(rng() >> 11) * 0x1.0p-52 - 1;
        v(i) += jitter * Complex(a, b);
    }
    v.normalize();
    const auto kmax = std::min<Eigen::Index>(opt.krylov_dimension, v.size());
    double residual = 0;
    for (unsigned restart = 0; restart < opt.local_restarts; ++restart) {
        Mat basis(v.size(), kmax);
        Eigen::MatrixXd tri = Eigen::MatrixXd::Zero(kmax, kmax);
        basis.col(0) = v;
        Eigen::Index used = 0;
        for (Eigen::Index k = 0; k < kmax; ++k) {
            Vec w = h(basis.col(k));
            auto alpha = basis.col(k).dot(w);
            require(std::abs(alpha.imag()) <= 1e-8 * (1 + std::abs(alpha.real())),
                    "DMRG requires a Hermitian Hamiltonian");
            tri(k, k) = alpha.real();
            w -= alpha.real() * basis.col(k);
            if (k)
                w -= tri(k, k - 1) * basis.col(k - 1);
            // Full reorthogonalization suppresses repeated Ritz values for nearly degenerate levels.
            const auto q = basis.leftCols(k + 1);
            Vec overlap = q.adjoint() * w;
            w.noalias() -= q * overlap;
            used = k + 1;
            double beta = w.norm();
            if (used == kmax || beta < 1e-14 * (1 + std::abs(alpha.real())))
                break;
            tri(k + 1, k) = tri(k, k + 1) = beta;
            basis.col(k + 1) = w / beta;
        }
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solve(tri.topLeftCorner(used, used));
        if (solve.info() != Eigen::Success)
            throw std::runtime_error("DMRG local Ritz solver failed");
        v = basis.leftCols(used) * solve.eigenvectors().col(0);
        v.normalize();
        double energy = solve.eigenvalues()(0);
        residual = (h(v) - energy * v).norm();
        if (residual <= opt.tolerance * (1 + std::abs(energy)))
            break;
    }
    return {std::move(v), residual};
}
void optimize_pair(Chain &c, std::size_t i, const OperatorMPO &op, const Env &left, const Env &right,
                   bool forward, const DmrgOptions &opt, std::mt19937_64 &rng, double &residual,
                   double &discarded) {
    const auto &a = c[i];
    const auto &b = c[i + 1];
    auto sa = physical(a), sb = physical(b);
    const auto l = a.left, r = b.right;
    Vec initial(mul(4, mul(l, r)));
    for (unsigned t = 0; t < 2; ++t)
        for (unsigned s = 0; s < 2; ++s) {
            Eigen::Map<Mat> block(initial.data() + (s + 2 * t) * l * r, l, r);
            block.noalias() = sa[s] * sb[t];
        }
    Effective h(left, right, op.tensors()[i], op.tensors()[i + 1]);
    auto solution = lowest(h, std::move(initial), opt, rng);
    residual = std::max(residual, solution.residual);
    Matrix merged(l * 2, 2 * r);
    for (std::size_t b = 0; b < r; ++b)
        for (unsigned t = 0; t < 2; ++t)
            for (unsigned s = 0; s < 2; ++s)
                for (std::size_t a = 0; a < l; ++a)
                    merged(a + l * s, t + 2 * b) = solution.vector(a + l * (b + r * (s + 2 * t)));
    discarded += split_pair(c, i, std::move(merged), opt.truncation, forward, true);
}
} // namespace
OperatorMPO::OperatorMPO(Chain sites) : sites_(std::move(sites)) {
    validate_chain(sites_, 4);
}
OperatorMPO OperatorMPO::xxz(unsigned n, double delta, double exchange) {
    require(n > 0 && std::isfinite(delta) && std::isfinite(exchange), "invalid XXZ parameters");
    Chain out;
    for (unsigned q = 0; q < n; ++q) {
        auto w = site(q ? 5 : 1, 4, q + 1 == n ? 1 : 5);
        auto term = [&](unsigned a, unsigned b, char op, double weight) {
            if ((q == 0 && a != 0) || (q + 1 == n && b != 4))
                return;
            put(w, q ? a : 0, q + 1 == n ? 0 : b, op, weight);
        };
        term(0, 0, 'I', 1);
        term(4, 4, 'I', 1);
        for (unsigned k = 0; k < 3; ++k) {
            term(0, k + 1, "XYZ"[k], exchange * (k == 2 ? delta : 1) / 4);
            term(k + 1, 4, "XYZ"[k], 1);
        }
        out.push_back(std::move(w));
    }
    return OperatorMPO(std::move(out));
}
OperatorMPO OperatorMPO::ising(unsigned n, double field, double exchange, bool periodic) {
    return ising(n, field, exchange, periodic, 0.);
}
OperatorMPO OperatorMPO::ising(unsigned n, double field, double exchange, bool periodic,
                               double parity_bias) {
    require(n >= 2 && std::isfinite(field) && std::isfinite(exchange) && std::isfinite(parity_bias),
            "invalid Ising chain");
    // Paths from start (0) to end (2) generate -h Z and -J X X.
    // The fourth channel carries X on the first site through to X on the last.
    const unsigned parity_channel = periodic ? 4 : 3;
    const unsigned channels = parity_channel + (parity_bias != 0.);
    Chain chain;
    chain.reserve(n);
    for (unsigned q = 0; q < n; ++q) {
        const bool first = q == 0, last = q + 1 == n;
        auto w = site(first ? 1 : channels, 4, last ? 1 : channels);
        auto edge = [&](unsigned a, unsigned b, char op, double coefficient) {
            if ((!first || a == 0) && (!last || b == 2))
                put(w, first ? 0 : a, last ? 0 : b, op, coefficient);
        };
        edge(0, 0, 'I', 1);
        edge(2, 2, 'I', 1);
        edge(0, 2, 'Z', -field);
        edge(0, 1, 'X', -exchange);
        edge(1, 2, 'X', 1);
        if (periodic) {
            if (first)
                edge(0, 3, 'X', -exchange);
            else if (last)
                edge(3, 2, 'X', 1);
            else
                edge(3, 3, 'I', 1);
        }
        if (parity_bias != 0.) {
            if (first)
                edge(0, parity_channel, 'Z', -parity_bias);
            else if (last)
                edge(parity_channel, 2, 'Z', 1.);
            else
                edge(parity_channel, parity_channel, 'Z', 1.);
        }
        chain.push_back(std::move(w));
    }
    return OperatorMPO(std::move(chain));
}

OperatorMPO OperatorMPO::pauli_sum(const std::vector<PauliTerm> &terms) {
    require(!terms.empty() && !terms[0].word.empty(), "Hamiltonian needs nonempty Pauli words");
    const auto n = terms[0].word.size(), count = terms.size();
    for (const auto &t : terms)
        require(t.word.size() == n && std::isfinite(t.coefficient), "invalid Pauli term");
    Chain chain;
    for (std::size_t q = 0; q < n; ++q) {
        auto w = site(q ? count : 1, 4, q + 1 == n ? 1 : count);
        for (std::size_t k = 0; k < count; ++k)
            put(w, q ? k : 0, q + 1 == n ? 0 : k, terms[k].word[q], q == 0 ? terms[k].coefficient : 1.);
        chain.push_back(std::move(w));
    }
    return OperatorMPO(std::move(chain));
}
Complex OperatorMPO::expectation(const MPS &state) const {
    require(qubits() == state.qubits(), "Hamiltonian/state size mismatch");
    auto env = boundary();
    for (unsigned i = 0; i < qubits(); ++i)
        env = advance(env, state.tensors()[i], sites_[i], true);
    return env[0](0, 0);
}
GroundState dmrg(const OperatorMPO &op, const MPS &initial, DmrgOptions options) {
    const auto n = initial.qubits();
    require(op.qubits() == n && n >= 2, "two-site DMRG needs matching chains of at least two sites");
    require(options.sweeps > 0 && options.krylov_dimension >= 2 && std::isfinite(options.tolerance) &&
                options.tolerance > 0,
            "invalid DMRG solver options");
    auto c = initial.tensors();
    right_canonical(c);
    std::vector<Env> left(n + 1), right(n + 1);
    left[0] = boundary();
    right[n] = boundary();
    for (unsigned i = n; i > 0; --i)
        right[i - 1] = advance(right[i], c[i - 1], op.tensors()[i - 1], false);
    std::vector<double> history;
    double residual = 0, discarded = 0;
    require(options.local_restarts > 0 && std::isfinite(options.initial_jitter) &&
                options.initial_jitter >= 0,
            "invalid local DMRG restart or jitter setting");
    bool converged = false;
    std::mt19937_64 rng(options.seed);
    for (unsigned sweep = 0; sweep < options.sweeps; ++sweep) {
        residual = 0;
        discarded = 0;
        for (unsigned i = 0; i + 1 < n; ++i) {
            optimize_pair(c, i, op, left[i], right[i + 2], true, options, rng, residual, discarded);
            left[i + 1] = advance(left[i], c[i], op.tensors()[i], true);
        }
        for (unsigned j = n - 1; j > 0; --j) {
            optimize_pair(c, j - 1, op, left[j - 1], right[j + 1], false, options, rng, residual,
                          discarded);
            right[j] = advance(right[j + 1], c[j], op.tensors()[j], false);
        }
        auto energy = advance(right[1], c[0], op.tensors()[0], false).front()(0, 0);
        require(std::isfinite(energy.real()) &&
                    std::abs(energy.imag()) <= 1e-8 * (1 + std::abs(energy.real())),
                "non-real DMRG energy");
        history.push_back(energy.real());
        if (history.size() > 1 &&
            std::abs(history.back() - history[history.size() - 2]) <=
                options.tolerance * (1 + std::abs(energy.real())) &&
            residual <= options.tolerance * (1 + std::abs(energy.real()))) {
            converged = true;
            break;
        }
    }
    return {MPS(std::move(c)), std::move(history), residual, discarded, converged};
}
} // namespace magicq
