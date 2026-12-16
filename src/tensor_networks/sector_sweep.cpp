// Two-site sweeps in a fixed prefix-charge basis. Local solvers are shared
// with the dense algorithms. The MPO environments retain their dense layout.
#include "local_solvers.hpp"
#include <map>
namespace magicq {
namespace {
using namespace detail;
using namespace detail::sweep;
using Charges = std::vector<int>;
struct Piece {
    unsigned s;
    size_t i, j, m, n, offset;
};
struct Product {
    Piece in, out;
    Mat l, r;
};
struct Projected {
    std::vector<Piece> parts;
    std::vector<Product> mapping;
    size_t size = 0, full;
    Projected(const Effective &h, const Env &a, const Env &b, const Charges &l, const Charges &r,
              unsigned physical) {
        full = physical * l.size() * r.size();
        for (unsigned s = 0; s < physical; s++)
            for (size_t i = 0; i < l.size();) {
                size_t e = i + 1;
                while (e < l.size() && l[e] == l[i])
                    ++e;
                auto range = std::equal_range(r.begin(), r.end(), l[i] + int(pop(s)));
                size_t n = range.second - range.first;
                if (n) {
                    parts.push_back({s, i, size_t(range.first - r.begin()), e - i, n, size});
                    size += (e - i) * n;
                }
                i = e;
            }
        require(size > 0, "empty local charge space");
        for (auto &term : h.terms())
            for (auto &x : parts)
                if (term.in == x.s)
                    for (auto &y : parts)
                        if (term.out == y.s) {
                            auto ml = a[term.left].block(y.i, x.i, y.m, x.m);
                            auto mr = b[term.right].block(y.j, x.j, y.n, x.n);
                            if (ml.isZero(0.) || mr.isZero(0.))
                                continue;
                            mapping.push_back({x, y, term.weight * ml, mr.transpose()});
                        }
    }
    Vec pack(const Vec &v, size_t l, size_t r) const {
        Vec w(size);
        for (auto &p : parts)
            for (size_t j = 0; j < p.n; j++)
                w.segment(p.offset + p.m * j, p.m) = v.segment(p.i + l * (j + p.j + p.s * r), p.m);
        return w;
    }
    Vec unpack(const Vec &v, size_t l, size_t r) const {
        Vec w = Vec::Zero(full);
        for (auto &p : parts)
            for (size_t j = 0; j < p.n; j++)
                w.segment(p.i + l * (j + p.j + p.s * r), p.m) = v.segment(p.offset + p.m * j, p.m);
        return w;
    }
    Vec operator()(const Vec &v) const {
        Vec w = Vec::Zero(size);
        for (auto &t : mapping) {
            Eigen::Map<const Mat> x(v.data() + t.in.offset, t.in.m, t.in.n);
            Eigen::Map<Mat> y(w.data() + t.out.offset, t.out.m, t.out.n);
            y.noalias() += t.l * x * t.r;
        }
        return w;
    }
};
struct Cut {
    std::vector<size_t> row, col;
    Svd dec;
    size_t kept = 0;
};
double split(Chain &c, size_t i, std::vector<Charges> &q, const Matrix &a, Truncation tr,
             bool forward) {
    std::map<int, Cut> sectors;
    const auto &left = q[i], &right = q[i + 2];
    for (size_t j = 0; j < left.size(); j++)
        for (int s = 0; s < 2; s++)
            sectors[left[j] + s].row.push_back(j + s * left.size());
    for (size_t j = 0; j < right.size(); j++)
        for (int s = 0; s < 2; s++)
            sectors[right[j] - s].col.push_back(2 * j + s);
    std::vector<std::pair<double, int>> singular;
    double total = 0.;
    for (auto &[k, w] : sectors) {
        if (w.row.empty() || w.col.empty())
            continue;
        Matrix block(w.row.size(), w.col.size());
        for (size_t r = 0; r < block.rows; r++)
            for (size_t t = 0; t < block.cols; t++)
                block(r, t) = a(w.row[r], w.col[t]);
        w.dec = svd(std::move(block));
        for (double x : w.dec.s) {
            total += x * x;
            singular.emplace_back(x, k);
        }
    }
    require(total > 0 && std::isfinite(total), "singular charge centre");
    std::sort(singular.rbegin(), singular.rend());
    double loss = 0;
    while (singular.size() > 1) {
        double x = singular.back().first;
        if ((!tr.max_bond || singular.size() <= tr.max_bond) && loss + x * x > tr.cutoff * total)
            break;
        loss += x * x;
        singular.pop_back();
    }
    double norm = 0;
    for (auto [x, k] : singular) {
        sectors.at(k).kept++;
        norm += x * x;
    }
    norm = std::sqrt(norm);
    auto &mid = q[i + 1];
    mid.clear();
    c[i] = site(left.size(), 2, singular.size());
    c[i + 1] = site(singular.size(), 2, right.size());
    for (auto &[k, w] : sectors)
        for (size_t j = 0; j < w.kept; ++j) {
            size_t b = mid.size();
            mid.push_back(k);
            double x = w.dec.s[j] / norm;
            for (size_t h = 0; h < w.row.size(); h++) {
                auto r = w.row[h];
                at(c[i], r % left.size(), r / left.size(), b) = w.dec.u(h, j) * (forward ? 1. : x);
            }
            for (size_t h = 0; h < w.col.size(); h++) {
                auto t = w.col[h];
                at(c[i + 1], b, t % 2, t / 2) = w.dec.vh(j, h) * (forward ? x : 1.);
            }
        }
    return loss / total;
}
class ChainSolver {
  public:
    size_t n;
    OperatorMPO op;
    Chain c;
    std::vector<Charges> q;
    std::vector<Env> left, right;
    size_t peak = 1;
    static size_t check(const std::string &bits) {
        require(bits.size() >= 2 && bits.size() < 1000000 &&
                    bits.find_first_not_of("01") == std::string::npos,
                "expected binary chain with at least two sites");
        return bits.size();
    }
    ChainSolver(const std::string &bits, double delta, double exchange)
        : n(check(bits)), op(OperatorMPO::xxz(n, delta, exchange)), c(MPS::product(bits).tensors()),
          q(n + 1), left(n + 1), right(n + 1) {
        int count = 0;
        q[0] = {0};
        for (size_t i = 0; i < n; ++i) {
            count += bits[i] - '0';
            q[i + 1] = {count};
        }
        left.front() = boundary();
        right.back() = boundary();
        for (size_t i = n; i-- > 0;)
            right[i] = advance(right[i + 1], c[i], op.tensors()[i], false);
    }
    double energy() const {
        Complex e = advance(right[1], c[0], op.tensors()[0], false).front()(0, 0);
        require(std::isfinite(e.real()) && std::abs(e.imag()) < 1e-8 * (1 + std::abs(e.real())),
                "invalid XXZ energy");
        return e.real();
    }
    template <class Solve>
    double sweep(Truncation tr, Solve solve, const TdvpOptions *td = nullptr, double tau = 0.) {
        double loss = 0;
        const auto &w = op.tensors();
        for (bool forward : {true, false})
            for (size_t k = 0; k + 1 < n; ++k) {
                size_t i = forward ? k : n - 2 - k;
                auto l = q[i].size(), r = q[i + 2].size();
                Effective h(left[i], right[i + 2], w[i], w[i + 1]);
                Projected p(h, left[i], right[i + 2], q[i], q[i + 2], 4);
                auto v = solve(p, p.pack(pair_vector(c, i), l, r));
                loss += split(c, i, q, pair_matrix(p.unpack(v, l, r), l, r), tr, forward);
                peak = std::max(peak, q[i + 1].size());
                if (forward)
                    left[i + 1] = advance(left[i], c[i], w[i], true);
                else
                    right[i + 1] = advance(right[i + 2], c[i + 1], w[i + 1], false);
                if (td && k + 2 < n) {
                    size_t j = forward ? i + 1 : i;
                    auto g = Effective::one_site(left[j], right[j + 1], w[j]);
                    Projected one(g, left[j], right[j + 1], q[j], q[j + 1], 2);
                    l = q[j].size();
                    r = q[j + 1].size();
                    auto x = propagate(one, one.pack(site_vector(c[j]), l, r), -tau, *td);
                    c[j] = vector_site(one.unpack(x, l, r), l, r);
                }
            }
        return loss;
    }
};
void validate(unsigned k, double tol, Truncation t) {
    require(k >= 2 && std::isfinite(tol) && tol > 0 && t.cutoff >= 0 && t.cutoff < 1,
            "invalid solver options");
}
} // namespace
GroundState dmrg_u1(const std::string &bits, double delta, double exchange, DmrgOptions o) {
    validate(o.krylov_dimension, o.tolerance, o.truncation);
    require(o.sweeps && o.local_restarts && std::isfinite(o.initial_jitter) && o.initial_jitter >= 0,
            "invalid DMRG options");
    ChainSolver chain(bits, delta, exchange);
    std::mt19937_64 rng(o.seed);
    double residual = 0, loss = 0;
    bool ok = false;
    std::vector<double> history;
    for (unsigned i = 0; i < o.sweeps; i++) {
        residual = 0;
        loss = chain.sweep(o.truncation, [&](const Projected &p, Vec v) {
            auto a = lowest(p, std::move(v), o, rng);
            residual = std::max(residual, a.residual);
            return std::move(a.vector);
        });
        double e = chain.energy(), eps = o.tolerance * (1 + std::abs(e));
        ok = i && std::abs(history.back() - e) <= eps && residual <= eps;
        history.push_back(e);
        if (ok)
            break;
    }
    return {MPS(std::move(chain.c)), std::move(history), residual, loss, ok};
}
TimeEvolution tdvp_u1(const std::string &bits, double dt, unsigned steps, double delta, double exchange,
                      TdvpOptions o) {
    validate(o.krylov_dimension, o.tolerance, o.truncation);
    require(steps && std::isfinite(dt * steps), "invalid time settings");
    ChainSolver chain(bits, delta, exchange);
    std::vector<double> times{0}, energies{chain.energy()};
    double loss = 0;
    for (unsigned i = 0; i < steps; ++i) {
        loss += chain.sweep(
            o.truncation, [&](const Projected &p, const Vec &v) { return propagate(p, v, dt / 2, o); },
            &o, dt / 2);
        times.push_back(dt * (i + 1));
        energies.push_back(chain.energy());
    }
    return {MPS(std::move(chain.c)), std::move(times), std::move(energies), loss, chain.peak};
}
} // namespace magicq
