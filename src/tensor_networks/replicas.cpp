#include "mpo_contractions.hpp"
#include <Eigen/Core>
#include <numeric>

namespace magicq {
using namespace detail;

namespace detail {
// tail[q] is the contraction of the traced suffix starting at site q.
std::vector<Amplitudes> traced_suffixes(const Chain &sites, std::size_t first_needed) {
    std::vector<Amplitudes> tail(sites.size() + 1);
    tail.back() = {1.};
    for (auto q = sites.size(); q-- > first_needed;) {
        const auto &t = sites[q];
        tail[q].resize(t.left);
        for (std::size_t l = 0; l < t.left; ++l)
            for (std::size_t r = 0; r < t.right; ++r)
                tail[q][l] += (at(t, l, 0, r) + at(t, l, 3, r)) * tail[q + 1][r];
    }
    return tail;
}
std::array<Matrix, 4> pauli_transfer(const SiteTensor &a) {
    std::array<Matrix, 4> t = {Matrix(a.left, a.right), Matrix(a.left, a.right),
                               Matrix(a.left, a.right), Matrix(a.left, a.right)};
    for (std::size_t l = 0; l < a.left; ++l)
        for (std::size_t r = 0; r < a.right; ++r) {
            auto v00 = at(a, l, 0, r), v10 = at(a, l, 1, r), v01 = at(a, l, 2, r), v11 = at(a, l, 3, r);
            t[0](l, r) = v00 + v11;
            t[1](l, r) = v01 + v10;
            t[2](l, r) = Complex(0, 1) * (v01 - v10);
            t[3](l, r) = v00 - v11;
        }
    return t;
}
// Integer-replica SRE of pure MPS: Haug and Piroli, doi:10.1103/PhysRevB.107.035148.
// Here the Pauli transfer tensors also accept a density MPO. Apply the Kronecker
// factors one at a time, without allocating the full transfer matrix.
std::size_t power_checked(std::size_t base, unsigned exponent, std::size_t cap) {
    std::size_t out = 1;
    for (unsigned i = 0; i < exponent; ++i) {
        if (base && out > cap / base)
            throw std::length_error("replica workspace exceeds max_elements");
        out *= base;
    }
    return out;
}
using Transfer = std::array<Matrix, 4>;
using Transfers = std::vector<Transfer>;

template <class Observe>
void walk_replicas(const Chain &c, unsigned copies, std::size_t cap, std::size_t count,
                   Observe &&observe, std::size_t first = 0, const Transfers *cache = nullptr,
                   const Transfer *front = nullptr, const Transfer *back = nullptr) {
    require(cap > 0, "replica workspace budget must be positive");
    Amplitudes env{1}, scratch[2], accum;
    double log_scale = 0;
    for (std::size_t q = first; q < first + count; ++q) {
        Transfer local;
        if (!cache)
            local = pauli_transfer(c[q]);
        const auto &t = !cache                   ? local
                        : q == first             ? *front
                        : q + 1 == first + count ? *back
                                                 : (*cache)[q];
        auto l = t[0].rows, r = t[0].cols;
        auto nr = power_checked(r, copies, cap);
        power_checked(l, copies, cap);
        accum.assign(nr, Complex{});
        for (const auto &b : t) {
            const Amplitudes *current = &env;
            const Eigen::Map<const Eigen::MatrixXcd> transfer(b.data.data(), l, r);
            for (unsigned leg = 0; leg < copies; ++leg) {
                // Contract the fastest input leg, and put its output last. After
                // a complete rotation the original replica ordering is restored.
                const auto rest = current->size() / l;
                const auto sz = mul(rest, r);
                if (sz > cap)
                    throw std::length_error("replica intermediate exceeds max_elements");
                const Eigen::Map<const Eigen::MatrixXcd> input(current->data(), l, rest);
                if (leg + 1 == copies) {
                    // Both supported moments have even order, so the final
                    // transfer is conjugated. Accumulate directly in the result.
                    Eigen::Map<Eigen::MatrixXcd> total(accum.data(), rest, r);
                    total.noalias() += .5 * input.transpose() * transfer.conjugate();
                    break;
                }
                auto &next = scratch[leg % 2];
                next.resize(sz);
                Eigen::Map<Eigen::MatrixXcd> output(next.data(), rest, r);
                if (leg % 2)
                    output.noalias() = input.transpose() * transfer.conjugate();
                else
                    output.noalias() = input.transpose() * transfer;
                current = &next;
            }
        }
        double scale = 0;
        for (auto z : accum)
            scale = std::max(scale, std::abs(z));
        require(scale > 0 && std::isfinite(scale), "invalid replica normalization");
        for (auto &z : accum)
            z /= scale;
        log_scale += std::log2(scale);
        env.swap(accum);
        observe(q + 1, env, log_scale);
    }
}
double finish_log(Complex result, double log_scale) {
    require(result.real() > 0 && std::isfinite(result.real()) &&
                std::abs(result.imag()) <= 1e-7 * (1 + result.real()),
            "non-real replica moment");
    return log_scale + std::log2(result.real());
}
double replica_log2(const Chain &c, unsigned copies, std::size_t cap) {
    double result = 0;
    walk_replicas(c, copies, cap, c.size(), [&](auto length, const auto &env, double scale) {
        if (length == c.size())
            result = finish_log(env.front(), scale);
    });
    return result;
}
Moments from_replica_logs(double p, double f, std::size_t sites) {
    const double tol = 1e-8;
    require(p <= tol && p >= -double(sites) - tol && f <= p + tol && f >= -double(sites) - tol,
            "MPO replica moments violate physical purity or fourth-moment bounds");
    return {std::exp2(p), std::exp2(f), p - f, 3 * p - f, {}, {}};
}
} // namespace detail

Moments MPO::replica_moments(std::size_t cap) const {
    require(cap > 0, "replica workspace budget must be positive");
    double p = 0, f = 0;
    if (std::all_of(sites_.begin(), sites_.end(), [](const SiteTensor &a) { return a.right == 1; })) {
        // A bond-one network factorizes exactly, including local complex gauge factors.
        for (const auto &a : sites_) {
            const auto &v = a.data;
            const std::array<Complex, 4> local = {v[0] + v[3], v[1] + v[2],
                                                  Complex(0, 1) * (v[2] - v[1]), v[0] - v[3]};
            double scale = 0;
            for (auto z : local)
                scale = std::max(scale, std::abs(z));
            require(scale > 0 && std::isfinite(scale), "invalid product-MPO normalization");
            double two = 0, four = 0;
            for (auto z : local) {
                auto a2 = std::norm(z / scale);
                two += a2;
                four += a2 * a2;
            }
            const double log_scale = std::log2(scale);
            p += std::log2(.5 * two) + 2 * log_scale;
            f += std::log2(.5 * four) + 4 * log_scale;
        }
    } else {
        p = replica_log2(sites_, 2, cap);
        f = replica_log2(sites_, 4, cap);
    }
    return from_replica_logs(p, f, qubits());
}
namespace {
// Each environment leg contracts with the same suffix, conjugated on alternate
// copies. Only the first reduced tensor needs a new buffer of size D^(copies-1).
double close_replica(const Amplitudes &env, const Amplitudes &v, unsigned copies, double scale,
                     Amplitudes &work) {
    if (v.size() == 1)
        return finish_log(env.front() * std::pow(std::abs(v.front()), copies), scale);
    auto size = env.size();
    work.resize(size / v.size());
    const Complex *input = env.data();
    for (unsigned leg = 0; leg < copies; ++leg) {
        size /= v.size();
        for (std::size_t j = 0; j < size; ++j) {
            Complex sum{};
            for (std::size_t k = 0; k < v.size(); ++k)
                sum += input[j * v.size() + k] * (leg % 2 ? std::conj(v[k]) : v[k]);
            work[j] = sum;
        }
        input = work.data();
    }
    return finish_log(work.front(), scale);
}

// Absorb each exterior once before replicating, especially when the exterior
// bonds are larger than the internal bonds. The final right bond is scalar.
Transfer absorb_left(const Transfer &t, const Amplitudes &head) {
    Transfer edge;
    for (unsigned p = 0; p < 4; ++p) {
        edge[p] = Matrix(1, t[p].cols);
        for (std::size_t r = 0; r < t[p].cols; ++r)
            for (std::size_t l = 0; l < t[p].rows; ++l)
                edge[p].data[r] += head[l] * t[p](l, r);
    }
    return edge;
}
Transfer absorb_right(const Transfer &t, const Amplitudes &tail) {
    Transfer edge;
    for (unsigned p = 0; p < 4; ++p) {
        edge[p] = Matrix(t[p].rows, 1);
        for (std::size_t r = 0; r < t[p].cols; ++r)
            for (std::size_t l = 0; l < t[p].rows; ++l)
                edge[p].data[l] += t[p](l, r) * tail[r];
    }
    return edge;
}

// For short windows with wide bonds, keeping the Pauli labels costs less than
// forming the four-copy environment. The last transfer has already absorbed
// the tail. Both moments follow from the same amplitudes in this path.
bool use_labels(const Transfers &c, std::size_t first, std::size_t count, std::size_t cap) {
    std::size_t words = 1;
    double cost = 0, replica = 0;
    for (std::size_t q = first; q < first + count; ++q) {
        const auto l = q == first ? 1 : c[q][0].rows, r = q + 1 == first + count ? 1 : c[q][0].cols;
        if (words > cap / 4 / r)
            return false;
        words *= 4;
        cost += double(words) * l * r;
        replica += 4. * l * r * (l + r) * (l * l + r * r);
    }
    return cost <= replica;
}

void labelled_moments(const Transfers &c, std::size_t first, std::size_t count, const Transfer &front,
                      const Transfer &back, const std::vector<Amplitudes> &tail,
                      std::vector<Moments> &out) {
    Amplitudes env{1}, next;
    std::size_t words = 1;
    for (std::size_t q = first; q < first + count; ++q) {
        const bool last = q + 1 == first + count;
        const auto &t = q == first ? front : last ? back : c[q];
        auto l = t[0].rows, r = t[0].cols;
        next.resize(4 * words * r);
        const Eigen::Map<const Eigen::MatrixXcd> input(env.data(), l, words);
        for (unsigned p = 0; p < 4; ++p) {
            Eigen::Map<Eigen::MatrixXcd> output(next.data() + p * words * r, r, words);
            const Eigen::Map<const Eigen::MatrixXcd> transfer(t[p].data.data(), l, r);
            output.noalias() = transfer.transpose() * input;
        }
        env.swap(next);
        words *= 4;
        double second = 0, fourth = 0;
        for (std::size_t j = 0; j < words; ++j) {
            Complex z{};
            if (last)
                z = env[j];
            else
                for (std::size_t k = 0; k < r; ++k)
                    z += env[j * r + k] * tail[q + 1][k];
            double a = std::norm(z);
            second += a;
            fourth += a * a;
        }
        const auto len = q - first + 1;
        out.push_back(from_replica_logs(std::log2(second) - len, std::log2(fourth) - len, len));
    }
}

void block_moments(const Chain &sites, const std::vector<Amplitudes> &tail, const Amplitudes &head,
                   std::size_t first, std::size_t count, std::size_t cap, const Transfers *cache,
                   std::vector<Moments> &out) {
    Transfer front, back;
    if (cache) {
        front = absorb_left((*cache)[first], head);
        if (count == 1)
            front = absorb_right(front, tail[first + 1]);
        else
            back = absorb_right((*cache)[first + count - 1], tail[first + count]);
        if (use_labels(*cache, first, count, cap)) {
            labelled_moments(*cache, first, count, front, back, tail, out);
            return;
        }
    }
    Amplitudes work;
    std::vector<double> purity(count);
    for (unsigned copies : {2u, 4u}) {
        walk_replicas(
            sites, copies, cap, count,
            [&](auto end, const auto &env, double scale) {
                const auto j = end - first - 1;
                const auto result = cache && j + 1 == count
                                        ? finish_log(env.front(), scale)
                                        : close_replica(env, tail[end], copies, scale, work);
                if (copies == 2)
                    purity[j] = result;
                else
                    out.push_back(from_replica_logs(purity[j], result, j + 1));
            },
            first, cache, &front, &back);
    }
}

struct Intervals {
    std::size_t n, limit, begin, end, rows = 0;

    Intervals(const Chain &sites, unsigned length, std::size_t cap, unsigned start, unsigned stop)
        : n(sites.size()), limit(length ? length : n), begin(start), end(stop ? stop : n) {
        require(cap > 0, "interval workspace budget must be positive");
        require(limit <= n, "max_length exceeds the chain length");
        require(begin <= end && end <= n, "invalid left endpoint range");
        for (auto i = begin; i < end; ++i) {
            if (count(i) > cap - rows)
                throw std::length_error("interval output exceeds max_elements; use start and stop");
            rows += count(i);
        }
        for (const auto &site : sites)
            if (site.right > cap)
                throw std::length_error("trace boundary exceeds max_elements");
    }
    std::size_t count(std::size_t i) const {
        return std::min(limit, n - i);
    }

    // Cache all required right traces. A single running left trace serves all
    // the rows, so neither side needs a fresh contraction per interval.
    template <class Sweep> void walk(const Chain &sites, Sweep &&sweep) const {
        if (!rows)
            return;
        auto tail = traced_suffixes(sites, begin + 1);
        Amplitudes head{1}, next;
        for (std::size_t i = 0; i < end; ++i) {
            if (i >= begin)
                sweep(i, count(i), head, tail);
            if (i + 1 == end)
                break;
            const auto &t = sites[i];
            next.assign(t.right, Complex{});
            for (std::size_t l = 0; l < t.left; ++l)
                for (std::size_t r = 0; r < t.right; ++r)
                    next[r] += head[l] * (at(t, l, 0, r) + at(t, l, 3, r));
            head.swap(next);
        }
    }
};
} // namespace

std::vector<Moments> MPO::prefix_moments(unsigned count, std::size_t cap) const {
    // Mixed-state witness of Haug and Tarabunga, doi:10.1038/s41534-026-01189-z.
    if (!count)
        count = qubits();
    require(count <= qubits(), "prefix extends past the chain");
    std::vector<Moments> out;
    out.reserve(count);
    block_moments(sites_, traced_suffixes(sites_, 1), {1}, 0, count, cap, nullptr, out);
    return out;
}

std::vector<Moments> MPO::interval_moments(unsigned length, std::size_t cap, unsigned start,
                                           unsigned stop) const {
    const Intervals blocks(sites_, length, cap, start, stop);
    std::vector<Moments> out;
    if (!blocks.rows)
        return out;
    // Precompute the four local Pauli transfers once, only at visited sites.
    const auto last = blocks.end - 1 + blocks.count(blocks.end - 1);
    Transfers cache(last);
    for (auto i = blocks.begin; i < last; ++i) {
        if (mul(sites_[i].left, sites_[i].right) > cap)
            throw std::length_error("transfer workspace exceeds max_elements");
        cache[i] = pauli_transfer(sites_[i]);
    }
    out.reserve(blocks.rows);
    // A unit bond separates a tensor product. Evaluate each connected piece
    // just once and assemble longer intervals in reverse left-endpoint order.
    struct Row {
        std::size_t offset, length;
    };
    std::vector<Row> rows;
    rows.reserve(blocks.end - blocks.begin);
    double trace2 = 1;
    blocks.walk(sites_, [&](auto first, auto count, const auto &head, const auto &tail) {
        auto cut = first + 1;
        while (cut < first + count && cut < blocks.end && sites_[cut - 1].right != 1)
            ++cut;
        if (cut >= blocks.end)
            cut = first + count;
        if (first == blocks.begin) {
            const auto id = absorb_left(cache[first], head);
            trace2 = std::norm(absorb_right(id, tail[first + 1])[0].data[0]);
            require(trace2 > 0 && std::isfinite(trace2), "invalid trace for interval moments");
        }
        const auto offset = out.size();
        rows.push_back({offset, cut - first});
        block_moments(sites_, tail, head, first, cut - first, cap, &cache, out);
        out.resize(offset + count);
    });
    const double log2_trace2 = std::log2(trace2);
    for (auto i = blocks.end; i-- > blocks.begin;) {
        const auto &row = rows[i - blocks.begin];
        if (row.length == blocks.count(i))
            continue;
        const auto &a = out[row.offset + row.length - 1];
        const auto next = rows[i - blocks.begin + row.length].offset;
        for (std::size_t j = row.length; j < blocks.count(i); ++j) {
            const auto &b = out[next + j - row.length];
            out[row.offset + j] = {a.purity * b.purity / trace2,
                                   a.fourth_moment * b.fourth_moment / (trace2 * trace2),
                                   a.sre2 + b.sre2 + log2_trace2,
                                   a.witness2 + b.witness2 - log2_trace2,
                                   {},
                                   {}};
        }
    }
    return out;
}

std::vector<std::pair<double, double>> MPO::interval_projection(unsigned length, std::size_t cap,
                                                                unsigned start, unsigned stop) const {
    const Intervals blocks(sites_, length, cap, start, stop);
    std::vector<std::pair<double, double>> out;
    out.reserve(blocks.rows);
    // The 00, 11 and 01 matrix elements of the two-string subspace each
    // factor into a single product string. Compare arXiv:2609.38319 and
    // arXiv:2605.22603. We never normalize by a tiny postselection probability.
    using Triple = std::array<Complex, 3>;
    std::vector<Triple> env, next;
    blocks.walk(sites_, [&](auto first, auto count, const auto &head, const auto &tail) {
        env.resize(head.size());
        for (std::size_t l = 0; l < head.size(); ++l)
            env[l].fill(head[l]);
        for (auto i = first; i < first + count; ++i) {
            const auto &t = sites_[i];
            next.assign(t.right, Triple{});
            for (std::size_t l = 0; l < t.left; ++l) {
                const auto *row = t.data.data() + 4 * l * t.right;
                for (std::size_t r = 0; r < t.right; ++r) {
                    next[r][0] += env[l][0] * row[r];
                    next[r][1] += env[l][1] * row[3 * t.right + r];
                    next[r][2] += env[l][2] * row[2 * t.right + r];
                }
            }
            env.swap(next);
            Triple sub{};
            for (std::size_t r = 0; r < t.right; ++r)
                for (unsigned k = 0; k < 3; ++k)
                    sub[k] += env[r][k] * tail[i + 1][r];
            finite(sub.data(), sub.size());
            const auto u = sub[0].real(), v = sub[1].real();
            const auto z = sub[2];
            constexpr double tol = 1e-8;
            require(std::abs(sub[0].imag()) <= tol && std::abs(sub[1].imag()) <= tol && u >= -tol &&
                        v >= -tol && u + v <= 1 + tol && std::norm(z) <= u * v + tol,
                    "MPO projection violates physical bounds");
            const double margin = 2 * (std::abs(z.real()) + std::abs(z.imag()) - std::min(u, v));
            out.emplace_back(std::clamp(u + v, 0., 1.), margin);
        }
    });
    return out;
}
} // namespace magicq
