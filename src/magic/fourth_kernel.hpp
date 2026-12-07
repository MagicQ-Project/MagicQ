#pragma once
// Scalar fourth Pauli moment F = 2^-N sum_P tr(rho P)^4 of dense pure and mixed qubit states.
// Used by the dense scalar fourth-moment implementation.
//
// Method. For each X mask x, the signed expectations of the 2^N strings X^x Z^z are the
// Walsh-Hadamard transform over b of the XOR diagonal rho[b, b XOR x]: the XOR-FWHT of
// X. Huang, H.-Z. Li, C. H. Lee and J.-X. Zhong, Phys. Rev. Research 8, L042005 (2026).
// Hermiticity pairs b with b XOR x, so for x != 0 a complex transform H of half length
// carries the family: the two strings that share a reduced z have expectations +-2 Re H[z]
// and +-2 Im H[z] (the paired half block already used by magicq::moments), and the family
// contributes 16 sum_z (Re H[z]^4 + Im H[z]^4).
//
// What is specific to this file:
//  * The sum of fourth powers is invariant under every invertible GF(2)-affine relabelling of
//    the transform input, because such a relabelling only permutes the outputs and flips
//    signs. Representatives may therefore be stored in any such order.
//  * The low `chunk_log2` bits of b are transformed inside a register kernel that reads
//    contiguous chunks of the state (pure) or small tiles of the matrix (mixed). The
//    remaining stages act on the chunk index with a whole chunk payload as the vector, so
//    every sweep is a contiguous two-lane loop with no short strides.
//  * Two or three binary stages are merged at a time (radix 4 and 8 butterflies, the textbook
//    regrouping of radix-2 Walsh-Hadamard stages), the last sweep accumulates fourth powers
//    instead of storing, and work arrays larger than a cache block are transformed block by
//    block before the long strides.
//  * Real input is detected by exact comparison of every imaginary part with zero and then
//    uses real transforms of half the size. No tolerance enters that decision.
//  * No Pauli-weight histogram, population count or second moment is formed.
// Accumulation uses a fixed number of explicit partial sums and a compensated total in task
// order, so the result does not depend on the worker count. No fast-math option is needed.
#include "core/detail.hpp"
#include "parallel/workers.hpp"
#include "fourth_tuning.hpp"
#include <array>
#include <atomic>
#include <cstring>

namespace magicq::detail::fourth {
#if defined(__GNUC__) || defined(__clang__)
typedef double Vec2 __attribute__((vector_size(16)));
inline double lane_sum(Vec2 v) {
    return v[0] + v[1];
}
#else
struct Vec2 {
    double lane[2];
};
inline Vec2 operator+(Vec2 a, Vec2 b) {
    return {{a.lane[0] + b.lane[0], a.lane[1] + b.lane[1]}};
}
inline Vec2 operator-(Vec2 a, Vec2 b) {
    return {{a.lane[0] - b.lane[0], a.lane[1] - b.lane[1]}};
}
inline Vec2 operator*(Vec2 a, Vec2 b) {
    return {{a.lane[0] * b.lane[0], a.lane[1] * b.lane[1]}};
}
inline Vec2 &operator+=(Vec2 &a, Vec2 b) {
    return a = a + b;
}
inline double lane_sum(Vec2 v) {
    return v.lane[0] + v.lane[1];
}
#endif
inline Vec2 load2(const double *p) {
    Vec2 v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
inline void store2(double *p, Vec2 v) {
    std::memcpy(p, &v, sizeof(v));
}
inline Vec2 zero2() {
    const double zeros[2] = {0.0, 0.0};
    return load2(zeros);
}

// Unnormalized Walsh-Hadamard transform of N values held in registers.
template <unsigned N, class V> inline void hadamard(V *g) {
    if constexpr (N > 1) {
        hadamard<N / 2>(g);
        hadamard<N / 2>(g + N / 2);
        for (unsigned i = 0; i < N / 2; ++i) {
            const V a = g[i], b = g[i + N / 2];
            g[i] = a + b;
            g[i + N / 2] = a - b;
        }
    }
}

// R = 2, 4 or 8 streams at stride h doubles: log2(R) transform stages in one sweep.
template <unsigned R> inline void pass(double *a, std::size_t len, std::size_t h) {
    for (std::size_t base = 0; base < len; base += R * h) {
        double *p = a + base;
        for (std::size_t i = 0; i < h; i += 2) {
            Vec2 x[R];
            for (unsigned r = 0; r < R; ++r)
                x[r] = load2(p + r * h + i);
            hadamard<R>(x);
            for (unsigned r = 0; r < R; ++r)
                store2(p + r * h + i, x[r]);
        }
    }
}
inline double reduce(const Vec2 *acc) {
    return (lane_sum(acc[0]) + lane_sum(acc[1])) + (lane_sum(acc[2]) + lane_sum(acc[3]));
}
// The same sweep without the store: four explicit two-lane partial sums of fourth powers.
// h is a multiple of four doubles for every chunk payload used below.
template <unsigned R> inline double pass_sum(const double *a, std::size_t len, std::size_t h) {
    Vec2 acc[4] = {zero2(), zero2(), zero2(), zero2()};
    for (std::size_t base = 0; base < len; base += R * h) {
        const double *p = a + base;
        for (std::size_t i = 0; i < h; i += 4)
            for (unsigned half = 0; half < 2; ++half) {
                Vec2 x[R];
                for (unsigned r = 0; r < R; ++r)
                    x[r] = load2(p + r * h + i + 2 * half);
                hadamard<R>(x);
                for (unsigned r = 0; r < R; ++r) {
                    const Vec2 square = x[r] * x[r];
                    acc[2 * half + (r & 1u)] += square * square;
                }
            }
    }
    return reduce(acc);
}
inline double sum4(const double *a, std::size_t len) {
    Vec2 acc[4] = {zero2(), zero2(), zero2(), zero2()};
    std::size_t i = 0;
    for (; i + 8 <= len; i += 8)
        for (unsigned k = 0; k < 4; ++k) {
            const Vec2 v = load2(a + i + 2 * k), square = v * v;
            acc[k] += square * square;
        }
    double tail = 0;
    for (; i < len; ++i) {
        const double square = a[i] * a[i];
        tail += square * square;
    }
    return reduce(acc) + tail;
}
inline unsigned stage_count(std::size_t len, std::size_t h) {
    unsigned r = 0;
    for (; h < len; h *= 2)
        ++r;
    return r;
}
inline unsigned take_stages(unsigned remaining, unsigned cap) {
    if (cap <= 1 || remaining == 1)
        return 1;
    if (cap == 2 || remaining == 2 || remaining == 4)
        return 2;
    return 3;
}
inline void sweep(double *a, std::size_t len, std::size_t h, unsigned log2_radix) {
    if (log2_radix == 3)
        pass<8>(a, len, h);
    else if (log2_radix == 2)
        pass<4>(a, len, h);
    else
        pass<2>(a, len, h);
}
// All stages with strides h, 2h, ..., len / 2.
inline void stages(double *a, std::size_t len, std::size_t h, unsigned cap) {
    for (unsigned r = stage_count(len, h); r;) {
        const unsigned t = take_stages(r, cap);
        sweep(a, len, h, t);
        h <<= t;
        r -= t;
    }
}
// The same stages followed by the sum of fourth powers; the last sweep does not store.
inline double finish(double *a, std::size_t len, std::size_t h, unsigned cap) {
    unsigned r = stage_count(len, h);
    if (!r)
        return sum4(a, len);
    for (;;) {
        const unsigned t = take_stages(r, cap);
        if (t == r)
            return t == 3   ? pass_sum<8>(a, len, h)
                   : t == 2 ? pass_sum<4>(a, len, h)
                            : pass_sum<2>(a, len, h);
        sweep(a, len, h, t);
        h <<= t;
        r -= t;
    }
}
// Transform `chunks` payloads of w doubles over the chunk index and return the sum of fourth
// powers. fill(first, count, out) writes count payloads starting at chunk `first`.
template <class Fill>
double family(double *work, std::size_t chunks, std::size_t w, const FourthTuning &tuning,
              Fill &&fill) {
    std::size_t block = chunks;
    if (tuning.block_doubles)
        while (block > 1 && block * w > tuning.block_doubles)
            block /= 2;
    if (block == chunks) {
        fill(std::size_t{0}, chunks, work);
        return finish(work, chunks * w, w, tuning.max_radix_log2);
    }
    for (std::size_t c = 0; c < chunks; c += block) {
        fill(c, block, work + c * w);
        stages(work + c * w, block * w, w, tuning.max_radix_log2);
    }
    return finish(work, chunks * w, block * w, tuning.max_radix_log2);
}
// Representative chunks have the lowest set bit of xh cleared. In representative order they
// form runs of `pivot` consecutive chunks whose partners c XOR xh are consecutive as well.
// emit(c, n, at) handles n chunks from chunk c and writes at payload offset `at`.
template <class Emit>
inline void runs(std::size_t xh, std::size_t first, std::size_t count, Emit &&emit) {
    const std::size_t pivot = xh & (~xh + 1);
    if (count <= pivot)
        emit(((first & ~(pivot - 1)) << 1) | (first & (pivot - 1)), count, std::size_t{0});
    else
        for (std::size_t r = 0; r < count; r += pivot)
            emit(2 * (first + r), pivot, r);
}
inline std::size_t insert_zero(std::size_t k, std::size_t bit) {
    return ((k & ~(bit - 1)) << 1) | (k & (bit - 1));
}

// Generic path for registers smaller than two chunks. entry(b, x) = {Re, Im} of rho[b, b^x].
template <class Entry> double plain_block(std::size_t d, std::size_t x, double *work, Entry &&entry) {
    auto transform = [](double *a, std::size_t n) {
        for (std::size_t h = 1; h < n; h *= 2)
            for (std::size_t base = 0; base < n; base += 2 * h)
                for (std::size_t k = 0; k < h; ++k) {
                    const double lo = a[base + k], hi = a[base + k + h];
                    a[base + k] = lo + hi;
                    a[base + k + h] = lo - hi;
                }
    };
    if (x == 0) {
        for (std::size_t b = 0; b < d; ++b)
            work[b] = entry(b, x)[0];
        transform(work, d);
        return sum4(work, d);
    }
    const std::size_t half = d / 2, pivot = x & (~x + 1);
    for (std::size_t k = 0; k < half; ++k) {
        const auto value = entry(insert_zero(k, pivot), x);
        work[k] = value[0];
        work[half + k] = value[1];
    }
    transform(work, half);
    transform(work + half, half);
    return 16 * sum4(work, d);
}

// ---- Pure states -------------------------------------------------------------------------
constexpr unsigned chunk_log2 = 3;
constexpr unsigned K = 1u << chunk_log2; // amplitudes per chunk

// Complex amplitudes a = (re, im) are stored twice so that a * conj(b) is two lane products:
// u = (re, im, im, re), v = (re, re, im, -im), a * conj(b) = u.lo * v.lo + u.hi * v.hi.
// Real amplitudes keep one double each in u.
struct PureForms {
    std::vector<double> u, v;
};
template <unsigned S>
void cross_complex(const PureForms &f, std::size_t xh, std::size_t first, std::size_t count,
                   double *out) {
    runs(xh, first, count, [&](std::size_t c, std::size_t n, std::size_t at) {
        const double *u = f.u.data() + 4 * K * c, *v = f.v.data() + 4 * K * (c ^ xh);
        double *o = out + 2 * K * at;
        for (std::size_t j = 0; j < n; ++j, u += 4 * K, v += 4 * K, o += 2 * K) {
            Vec2 g[K];
            for (unsigned i = 0; i < K; ++i)
                g[i] = load2(u + 4 * i) * load2(v + 4 * (i ^ S)) +
                       load2(u + 4 * i + 2) * load2(v + 4 * (i ^ S) + 2);
            hadamard<K>(g);
            for (unsigned i = 0; i < K; ++i)
                store2(o + 2 * i, g[i]);
        }
    });
}
template <unsigned S>
void cross_real(const PureForms &f, std::size_t xh, std::size_t first, std::size_t count, double *out) {
    runs(xh, first, count, [&](std::size_t c, std::size_t n, std::size_t at) {
        const double *u = f.u.data() + K * c, *v = f.u.data() + K * (c ^ xh);
        double *o = out + K * at;
        for (std::size_t j = 0; j < n; ++j, u += K, v += K, o += K) {
            double g[K];
            for (unsigned i = 0; i < K; ++i)
                g[i] = u[i] * v[i ^ S];
            hadamard<K>(g);
            for (unsigned i = 0; i < K; ++i)
                o[i] = g[i];
        }
    });
}
using CrossFill = void (*)(const PureForms &, std::size_t, std::size_t, std::size_t, double *);
template <std::size_t... S>
constexpr std::array<CrossFill, sizeof...(S)> complex_fills(std::index_sequence<S...>) {
    return {{&cross_complex<static_cast<unsigned>(S)>...}};
}
template <std::size_t... S>
constexpr std::array<CrossFill, sizeof...(S)> real_fills(std::index_sequence<S...>) {
    return {{&cross_real<static_cast<unsigned>(S)>...}};
}

class PureKernel {
  public:
    PureKernel(const State &state, const FourthTuning &tuning)
        : amp_(state.amplitudes().data()), dim_(state.amplitudes().size()), tuning_(tuning) {
        const auto &a = state.amplitudes();
        chunked_ = dim_ >= 2 * K;
        real_ = std::all_of(a.begin(), a.end(), [](Complex z) { return z.imag() == 0.0; });
        if (!chunked_)
            return;
        if (real_) {
            forms_.u.resize(dim_);
            for (std::size_t b = 0; b < dim_; ++b)
                forms_.u[b] = a[b].real();
            return;
        }
        forms_.u.resize(4 * dim_);
        forms_.v.resize(4 * dim_);
        for (std::size_t b = 0; b < dim_; ++b) {
            const double re = a[b].real(), im = a[b].imag();
            double *u = forms_.u.data() + 4 * b, *v = forms_.v.data() + 4 * b;
            u[0] = re, u[1] = im, u[2] = im, u[3] = re;
            v[0] = re, v[1] = re, v[2] = im, v[3] = -im;
        }
    }
    bool real() const {
        return real_;
    }
    std::size_t tasks() const {
        return chunked_ ? dim_ / K : dim_;
    }
    std::size_t scratch() const {
        return dim_;
    }
    double task(std::size_t index, double *work) const {
        if (!chunked_)
            return block(index, work);
        double sum = 0;
        for (unsigned s = 0; s < K; ++s)
            sum += block(index * K + s, work);
        return sum;
    }
    // sum over z of tr(rho X^x Z^z)^4 up to the phase that makes the string Hermitian.
    double block(std::size_t x, double *work) const {
        if (!chunked_)
            return plain_block(dim_, x, work, [&](std::size_t b, std::size_t mask) {
                const Complex p = amp_[b], q = amp_[b ^ mask];
                return std::array<double, 2>{p.real() * q.real() + p.imag() * q.imag(),
                                             p.imag() * q.real() - p.real() * q.imag()};
            });
        static constexpr auto complex_table = complex_fills(std::make_index_sequence<K>{});
        static constexpr auto real_table = real_fills(std::make_index_sequence<K>{});
        const std::size_t chunks = dim_ / K, xh = x >> chunk_log2;
        const unsigned s = static_cast<unsigned>(x & (K - 1));
        if (x == 0)
            return family(work, chunks, K, tuning_,
                          [&](std::size_t first, std::size_t count, double *out) {
                              diagonal(first, count, out);
                          });
        if (xh == 0)
            return 16 * family(work, chunks, real_ ? K / 2 : K, tuning_,
                               [&](std::size_t first, std::size_t count, double *out) {
                                   self(s, first, count, out);
                               });
        const CrossFill fill = real_ ? real_table[s] : complex_table[s];
        return 16 * family(work, chunks / 2, real_ ? K : 2 * K, tuning_,
                           [&](std::size_t first, std::size_t count, double *out) {
                               fill(forms_, xh, first, count, out);
                           });
    }

  private:
    void diagonal(std::size_t first, std::size_t count, double *out) const {
        const double *u = forms_.u.data() + (real_ ? 1 : 4) * K * first;
        for (std::size_t j = 0; j < count; ++j, u += (real_ ? 1 : 4) * K, out += K) {
            double g[K];
            for (unsigned i = 0; i < K; ++i)
                g[i] = real_ ? u[i] * u[i] : u[4 * i] * u[4 * i] + u[4 * i + 1] * u[4 * i + 1];
            hadamard<K>(g);
            for (unsigned i = 0; i < K; ++i)
                out[i] = g[i];
        }
    }
    // x < K: the Hermitian partner lies in the same chunk.
    void self(unsigned s, std::size_t first, std::size_t count, double *out) const {
        const unsigned pivot = s & (~s + 1u);
        if (real_) {
            const double *u = forms_.u.data() + K * first;
            for (std::size_t j = 0; j < count; ++j, u += K, out += K / 2) {
                double g[K / 2];
                for (unsigned k = 0; k < K / 2; ++k) {
                    const auto i = static_cast<unsigned>(insert_zero(k, pivot));
                    g[k] = u[i] * u[i ^ s];
                }
                hadamard<K / 2>(g);
                for (unsigned k = 0; k < K / 2; ++k)
                    out[k] = g[k];
            }
            return;
        }
        const double *u = forms_.u.data() + 4 * K * first, *v = forms_.v.data() + 4 * K * first;
        for (std::size_t j = 0; j < count; ++j, u += 4 * K, v += 4 * K, out += K) {
            Vec2 g[K / 2];
            for (unsigned k = 0; k < K / 2; ++k) {
                const auto i = static_cast<unsigned>(insert_zero(k, pivot));
                g[k] = load2(u + 4 * i) * load2(v + 4 * (i ^ s)) +
                       load2(u + 4 * i + 2) * load2(v + 4 * (i ^ s) + 2);
            }
            hadamard<K / 2>(g);
            for (unsigned k = 0; k < K / 2; ++k)
                store2(out + 2 * k, g[k]);
        }
    }
    const Complex *amp_;
    std::size_t dim_;
    FourthTuning tuning_;
    bool chunked_ = false, real_ = false;
    PureForms forms_;
};

// ---- Density matrices ----------------------------------------------------------------------
// One task is a tile diagonal xh: all T masks x = T * xh + s read the same T x T tiles
// rho[T c + i, T (c XOR xh) + j], so the matrix is traversed tile by tile and every needed
// element is read once. No Density member is called per element.
constexpr unsigned tile_log2 = 3;
constexpr unsigned T = 1u << tile_log2;

class DensityKernel {
  public:
    DensityKernel(const Density &rho, const FourthTuning &tuning)
        : data_(reinterpret_cast<const double *>(rho.elements().data())),
          dim_(std::size_t{1} << rho.qubits()), tuning_(tuning) {
        chunked_ = dim_ >= 2 * T;
        real_ = true;
        for (const auto &z : rho.elements())
            if (z.imag() != 0.0) {
                real_ = false;
                break;
            }
    }
    bool real() const {
        return real_;
    }
    std::size_t tasks() const {
        return chunked_ ? dim_ / T : dim_;
    }
    std::size_t scratch() const {
        return chunked_ ? dim_ * T : dim_;
    }
    double task(std::size_t xh, double *work) const {
        const std::size_t row = 2 * dim_;
        if (!chunked_)
            return plain_block(dim_, xh, work, [&](std::size_t b, std::size_t mask) {
                const double *z = data_ + b * row + 2 * (b ^ mask);
                return std::array<double, 2>{z[0], z[1]};
            });
        const std::size_t tiles = dim_ / T;
        if (xh == 0)
            return family(work, tiles, real_ ? T + (T - 1) * T / 2 : T * T, tuning_,
                          [&](std::size_t first, std::size_t count, double *out) {
                              diagonal(first, count, out);
                          });
        return 16 * family(work, tiles / 2, real_ ? T * T : 2 * T * T, tuning_,
                           [&](std::size_t first, std::size_t count, double *out) {
                               cross(xh, first, count, out);
                           });
    }

  private:
    void cross(std::size_t xh, std::size_t first, std::size_t count, double *out) const {
        const std::size_t row = 2 * dim_, step = T * row + 2 * T, w = real_ ? T * T : 2 * T * T;
        runs(xh, first, count, [&](std::size_t c, std::size_t n, std::size_t at) {
            const double *m = data_ + T * c * row + 2 * T * (c ^ xh);
            double *o = out + w * at;
            for (std::size_t j = 0; j < n; ++j, m += step, o += w)
                for (unsigned s = 0; s < T; ++s)
                    if (real_) {
                        double g[T];
                        for (unsigned i = 0; i < T; ++i)
                            g[i] = m[i * row + 2 * (i ^ s)];
                        hadamard<T>(g);
                        for (unsigned i = 0; i < T; ++i)
                            o[s * T + i] = g[i];
                    } else {
                        Vec2 g[T];
                        for (unsigned i = 0; i < T; ++i)
                            g[i] = load2(m + i * row + 2 * (i ^ s));
                        hadamard<T>(g);
                        for (unsigned i = 0; i < T; ++i)
                            store2(o + 2 * (s * T + i), g[i]);
                    }
        });
    }
    // xh = 0: Hermitian tiles on the block diagonal. The s = 0 row is real; rows s > 0 are
    // paired inside the tile and stored doubled, so one plain fourth-power sum is exact.
    void diagonal(std::size_t first, std::size_t count, double *out) const {
        const std::size_t row = 2 * dim_, step = T * row + 2 * T;
        const double *m = data_ + T * first * (row + 2);
        for (std::size_t j = 0; j < count; ++j, m += step) {
            double p[T];
            for (unsigned i = 0; i < T; ++i)
                p[i] = m[i * row + 2 * i];
            hadamard<T>(p);
            for (unsigned i = 0; i < T; ++i)
                *out++ = p[i];
            for (unsigned s = 1; s < T; ++s) {
                const unsigned pivot = s & (~s + 1u);
                double re[T / 2], im[T / 2];
                for (unsigned k = 0; k < T / 2; ++k) {
                    const auto i = static_cast<unsigned>(insert_zero(k, pivot));
                    const double *z = m + i * row + 2 * (i ^ s);
                    re[k] = 2 * z[0];
                    im[k] = 2 * z[1];
                }
                hadamard<T / 2>(re);
                for (unsigned k = 0; k < T / 2; ++k)
                    *out++ = re[k];
                if (real_)
                    continue;
                hadamard<T / 2>(im);
                for (unsigned k = 0; k < T / 2; ++k)
                    *out++ = im[k];
            }
        }
    }
    const double *data_;
    std::size_t dim_;
    FourthTuning tuning_;
    bool chunked_ = false, real_ = false;
};

// Workers take tasks from a shared counter; partial sums are stored per task and added in
// task order with Neumaier compensation, so the value is the same for every worker count.
template <class Kernel> double total(const Kernel &kernel, unsigned threads) {
    const std::size_t tasks = kernel.tasks();
    std::vector<double> partial(tasks);
    const std::size_t workers = std::min<std::size_t>(std::max(1u, threads), tasks);
    std::atomic<std::size_t> next{0};
    run_workers(workers, [&](std::size_t, const std::atomic<bool> &failed) {
        std::vector<double> scratch(kernel.scratch());
        for (std::size_t t; !failed.load(std::memory_order_relaxed) &&
                            (t = next.fetch_add(1, std::memory_order_relaxed)) < tasks;)
            partial[t] = kernel.task(t, scratch.data());
    });
    double sum = 0, carry = 0;
    for (const double value : partial) {
        const double next_sum = sum + value;
        carry += std::abs(sum) >= std::abs(value) ? (sum - next_sum) + value : (value - next_sum) + sum;
        sum = next_sum;
    }
    return sum + carry;
}
} // namespace magicq::detail::fourth
