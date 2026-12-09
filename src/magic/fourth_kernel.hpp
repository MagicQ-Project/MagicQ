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
//  * When the stages across blocks need more than one sweep, they run column by column: a
//    strip of every block row is gathered into an L1-sized buffer, the first merged stages
//    applied on the way, and the strip is finished there. The work array is then written
//    once and read once, instead of once per remaining sweep. The butterflies and their
//    grouping are those of the whole-array sweeps; only the order in which the fourth powers
//    are added changes.
//  * Pure states are read in place as interleaved (re, im) doubles and a conj(b) is formed
//    with two-lane shuffles, so no expanded copy of the amplitudes is made.
//  * Real input is detected by exact comparison of every imaginary part with zero and then
//    uses real transforms of half the size. No tolerance enters that decision.
//  * No Pauli-weight histogram, population count or second moment is formed.
// Accumulation uses a fixed number of explicit partial sums and a compensated total in task
// order, so the result does not depend on the worker count. No fast-math option is needed.
#include "core/detail.hpp"
#include "core/views.hpp"
#include "parallel/workers.hpp"
#include "fourth_tuning.hpp"
#include <algorithm>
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
// Payloads per cache block.
inline std::size_t block_payloads(std::size_t chunks, std::size_t w, const FourthTuning &tuning) {
    std::size_t block = chunks;
    if (tuning.block_doubles)
        while (block > 1 && block * w > tuning.block_doubles)
            block /= 2;
    return block;
}
// The work array of one family as `rows` block rows of `len` doubles. width != 0 selects the
// column pass for the stages on the row index: strips of `width` doubles (a multiple of four
// that divides len), so that one strip of every row fills about half a cache block.
struct Columns {
    std::size_t rows, len, width;
};
inline Columns columns(std::size_t chunks, std::size_t w, const FourthTuning &tuning) {
    const std::size_t block = block_payloads(chunks, w, tuning);
    Columns c{chunks / block, block * w, 0};
    const unsigned r = stage_count(c.rows, 1);
    if (r == 0 || take_stages(r, tuning.max_radix_log2) == r)
        return c; // at most one sweep remains; a strip copy would not save a pass
    std::size_t width = std::max<std::size_t>(4, tuning.block_doubles / 2 / c.rows) / 4 * 4;
    width = std::min(width, c.len);
    while (c.len % width) // every payload width is a multiple of four, so this stops at 4
        width -= 4;
    c.width = width;
    return c;
}
// Buffer doubles that family() needs for this shape.
inline std::size_t column_doubles(std::size_t chunks, std::size_t w, const FourthTuning &tuning) {
    const Columns c = columns(chunks, w, tuning);
    return c.rows * c.width;
}
// The first log2(R) stages on the row index for one strip: R rows at stride len are combined
// and written to the strip buffer, where row r occupies [r * width, (r + 1) * width).
template <unsigned R>
inline void gather(const double *strip, std::size_t len, std::size_t rows, double *buffer,
                   std::size_t width) {
    for (std::size_t g = 0; g < rows; g += R) {
        const double *src = strip + g * len;
        double *dst = buffer + g * width;
        for (std::size_t i = 0; i < width; i += 2) {
            Vec2 x[R];
            for (unsigned r = 0; r < R; ++r)
                x[r] = load2(src + r * len + i);
            hadamard<R>(x);
            for (unsigned r = 0; r < R; ++r)
                store2(dst + r * width + i, x[r]);
        }
    }
}
// Transform `chunks` payloads of w doubles over the chunk index and return the sum of fourth
// powers. fill(first, count, out) writes count payloads starting at chunk `first`. `buffer`
// holds column_doubles(chunks, w, tuning) doubles.
template <class Fill>
double family(double *work, double *buffer, std::size_t chunks, std::size_t w,
              const FourthTuning &tuning, Fill &&fill) {
    const unsigned cap = tuning.max_radix_log2;
    const std::size_t block = block_payloads(chunks, w, tuning);
    if (block == chunks) {
        fill(std::size_t{0}, chunks, work);
        return finish(work, chunks * w, w, cap);
    }
    for (std::size_t c = 0; c < chunks; c += block) {
        fill(c, block, work + c * w);
        stages(work + c * w, block * w, w, cap);
    }
    const Columns c = columns(chunks, w, tuning);
    if (!c.width)
        return finish(work, chunks * w, c.len, cap);
    const unsigned t = take_stages(stage_count(c.rows, 1), cap);
    double sum = 0;
    for (std::size_t col = 0; col < c.len; col += c.width) {
        if (t == 3)
            gather<8>(work + col, c.len, c.rows, buffer, c.width);
        else if (t == 2)
            gather<4>(work + col, c.len, c.rows, buffer, c.width);
        else
            gather<2>(work + col, c.len, c.rows, buffer, c.width);
        sum += finish(buffer, c.rows * c.width, c.width << t, cap);
    }
    return sum;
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

// Complex amplitudes are read in place as interleaved (re, im) doubles. With a = (ar, ai) and
// b = (br, bi), a * conj(b) = (ar br, ai br) + (ai bi, ar (-bi)): one lane product with b's
// real part broadcast, one with the swapped a and (bi, -bi), and one two-lane sum. These are
// the products and the sum of the former expanded forms u = (re, im, im, re) and
// v = (re, re, im, -im), in the same order, so every value is unchanged. Real amplitudes are
// copied to one double each.
inline Vec2 pair2(double lo, double hi) {
    const double v[2] = {lo, hi};
    return load2(v);
}
inline Vec2 conj_product(const double *a, const double *b) {
    return load2(a) * pair2(b[0], b[0]) + pair2(a[1], a[0]) * pair2(b[1], -b[1]);
}
template <unsigned S>
void cross_complex(const double *amp, std::size_t xh, std::size_t first, std::size_t count,
                   double *out) {
    runs(xh, first, count, [&](std::size_t c, std::size_t n, std::size_t at) {
        const double *a = amp + 2 * K * c, *b = amp + 2 * K * (c ^ xh);
        double *o = out + 2 * K * at;
        for (std::size_t j = 0; j < n; ++j, a += 2 * K, b += 2 * K, o += 2 * K) {
            Vec2 g[K];
            for (unsigned i = 0; i < K; ++i)
                g[i] = conj_product(a + 2 * i, b + 2 * (i ^ S));
            hadamard<K>(g);
            for (unsigned i = 0; i < K; ++i)
                store2(o + 2 * i, g[i]);
        }
    });
}
template <unsigned S>
void cross_real(const double *re, std::size_t xh, std::size_t first, std::size_t count, double *out) {
    runs(xh, first, count, [&](std::size_t c, std::size_t n, std::size_t at) {
        const double *u = re + K * c, *v = re + K * (c ^ xh);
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
using CrossFill = void (*)(const double *, std::size_t, std::size_t, std::size_t, double *);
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
    PureKernel(const StateView &state, const FourthTuning &tuning)
        : state_(state.data), amp_(reinterpret_cast<const double *>(state.data)), dim_(state.size),
          tuning_(tuning) {
        const Complex *a = state.data;
        chunked_ = dim_ >= 2 * K;
        real_ = std::all_of(a, a + dim_, [](Complex z) { return z.imag() == 0.0; });
        if (!chunked_)
            return;
        const std::size_t chunks = dim_ / K;
        buffer_ = std::max({column_doubles(chunks, K, tuning_),
                            column_doubles(chunks, real_ ? K / 2 : K, tuning_),
                            column_doubles(chunks / 2, real_ ? K : 2 * K, tuning_)});
        if (real_) {
            re_.resize(dim_);
            for (std::size_t b = 0; b < dim_; ++b)
                re_[b] = a[b].real();
        }
    }
    bool real() const {
        return real_;
    }
    std::size_t tasks() const {
        return chunked_ ? dim_ / K : dim_;
    }
    // Work array of dim doubles followed by the column buffer.
    std::size_t scratch() const {
        return dim_ + buffer_;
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
                const Complex p = state_[b], q = state_[b ^ mask];
                return std::array<double, 2>{p.real() * q.real() + p.imag() * q.imag(),
                                             p.imag() * q.real() - p.real() * q.imag()};
            });
        static constexpr auto complex_table = complex_fills(std::make_index_sequence<K>{});
        static constexpr auto real_table = real_fills(std::make_index_sequence<K>{});
        const std::size_t chunks = dim_ / K, xh = x >> chunk_log2;
        const unsigned s = static_cast<unsigned>(x & (K - 1));
        double *buffer = work + dim_;
        if (x == 0)
            return family(work, buffer, chunks, K, tuning_,
                          [&](std::size_t first, std::size_t count, double *out) {
                              diagonal(first, count, out);
                          });
        if (xh == 0)
            return 16 * family(work, buffer, chunks, real_ ? K / 2 : K, tuning_,
                               [&](std::size_t first, std::size_t count, double *out) {
                                   self(s, first, count, out);
                               });
        const CrossFill fill = real_ ? real_table[s] : complex_table[s];
        const double *source = real_ ? re_.data() : amp_;
        return 16 * family(work, buffer, chunks / 2, real_ ? K : 2 * K, tuning_,
                           [&](std::size_t first, std::size_t count, double *out) {
                               fill(source, xh, first, count, out);
                           });
    }

  private:
    void diagonal(std::size_t first, std::size_t count, double *out) const {
        const double *u = (real_ ? re_.data() : amp_) + (real_ ? 1 : 2) * K * first;
        for (std::size_t j = 0; j < count; ++j, u += (real_ ? 1 : 2) * K, out += K) {
            double g[K];
            for (unsigned i = 0; i < K; ++i)
                g[i] = real_ ? u[i] * u[i] : u[2 * i] * u[2 * i] + u[2 * i + 1] * u[2 * i + 1];
            hadamard<K>(g);
            for (unsigned i = 0; i < K; ++i)
                out[i] = g[i];
        }
    }
    // x < K: the Hermitian partner lies in the same chunk.
    void self(unsigned s, std::size_t first, std::size_t count, double *out) const {
        const unsigned pivot = s & (~s + 1u);
        if (real_) {
            const double *u = re_.data() + K * first;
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
        const double *a = amp_ + 2 * K * first;
        for (std::size_t j = 0; j < count; ++j, a += 2 * K, out += K) {
            Vec2 g[K / 2];
            for (unsigned k = 0; k < K / 2; ++k) {
                const auto i = static_cast<unsigned>(insert_zero(k, pivot));
                g[k] = conj_product(a + 2 * i, a + 2 * (i ^ s));
            }
            hadamard<K / 2>(g);
            for (unsigned k = 0; k < K / 2; ++k)
                store2(out + 2 * k, g[k]);
        }
    }
    const Complex *state_;
    const double *amp_; // the same amplitudes as interleaved (re, im) doubles
    std::size_t dim_, buffer_ = 0;
    FourthTuning tuning_;
    bool chunked_ = false, real_ = false;
    std::vector<double> re_; // real parts, only for a real state
};

// ---- Density matrices ----------------------------------------------------------------------
// One task is a tile diagonal xh: all T masks x = T * xh + s read the same T x T tiles
// rho[T c + i, T (c XOR xh) + j], so the matrix is traversed tile by tile and every needed
// element is read once. No Density member is called per element.
constexpr unsigned tile_log2 = 3;
constexpr unsigned T = 1u << tile_log2;

class DensityKernel {
  public:
    DensityKernel(const DensityView &rho, const FourthTuning &tuning)
        : data_(reinterpret_cast<const double *>(rho.data)), dim_(rho.dim), tuning_(tuning) {
        chunked_ = dim_ >= 2 * T;
        real_ = true;
        for (std::size_t k = 0, size = dim_ * dim_; k < size; ++k)
            if (rho.data[k].imag() != 0.0) {
                real_ = false;
                break;
            }
        work_ = chunked_ ? dim_ * T : dim_;
        if (chunked_)
            buffer_ = std::max(column_doubles(dim_ / T, real_ ? T + (T - 1) * T / 2 : T * T, tuning_),
                               column_doubles(dim_ / T / 2, real_ ? T * T : 2 * T * T, tuning_));
    }
    bool real() const {
        return real_;
    }
    std::size_t tasks() const {
        return chunked_ ? dim_ / T : dim_;
    }
    // Work array followed by the column buffer.
    std::size_t scratch() const {
        return work_ + buffer_;
    }
    double task(std::size_t xh, double *work) const {
        const std::size_t row = 2 * dim_;
        if (!chunked_)
            return plain_block(dim_, xh, work, [&](std::size_t b, std::size_t mask) {
                const double *z = data_ + b * row + 2 * (b ^ mask);
                return std::array<double, 2>{z[0], z[1]};
            });
        const std::size_t tiles = dim_ / T;
        double *buffer = work + work_;
        if (xh == 0)
            return family(work, buffer, tiles, real_ ? T + (T - 1) * T / 2 : T * T, tuning_,
                          [&](std::size_t first, std::size_t count, double *out) {
                              diagonal(first, count, out);
                          });
        return 16 * family(work, buffer, tiles / 2, real_ ? T * T : 2 * T * T, tuning_,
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
    std::size_t dim_, work_ = 0, buffer_ = 0;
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
