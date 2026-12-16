// Environments, effective Hamiltonians and wave-function packing shared by DMRG and TDVP.
// Schollwöck, doi:10.1016/j.aop.2010.09.012.
#include "sweep.hpp"
#ifdef MAGICQ_ACCELERATE_SWEEPS
#include <Accelerate/Accelerate.h>
#include <pthread.h>
#endif

namespace magicq::detail::sweep {
Slices physical(const SiteTensor &a) {
    Slices s{Mat(a.left, a.right), Mat(a.left, a.right)};
    for (unsigned i = 0; i < 2; ++i)
        for (std::size_t l = 0; l < a.left; ++l)
            for (std::size_t r = 0; r < a.right; ++r)
                s[i](l, r) = at(a, l, i, r);
    return s;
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
Effective::Effective(const Env &left, const Env &right, const SiteTensor &a, const SiteTensor &b)
    : left_(left), right_(right) {
    for (std::size_t l = 0; l < a.left; ++l)
        for (std::size_t r = 0; r < b.right; ++r)
            for (unsigned t = 0; t < 4; ++t)
                for (unsigned s = 0; s < 4; ++s) {
                    Complex weight = 0;
                    for (std::size_t m = 0; m < a.right; ++m)
                        weight +=
                            at(a, l, (s & 1) + 2 * (t & 1), m) * at(b, m, (s >> 1) + 2 * (t >> 1), r);
                    if (weight != Complex{})
                        terms_.push_back({l, r, s, t, weight});
                }
}
Effective Effective::one_site(const Env &left, const Env &right, const SiteTensor &w) {
    Effective h(left, right);
    for (std::size_t l = 0; l < w.left; ++l)
        for (std::size_t r = 0; r < w.right; ++r)
            for (unsigned t = 0; t < 2; ++t)
                for (unsigned s = 0; s < 2; ++s) {
                    const auto weight = at(w, l, s + 2 * t, r); // row s (out), column t (in)
                    if (weight != Complex{})
                        h.terms_.push_back({l, r, s, t, weight});
                }
    return h;
}
Vec Effective::operator()(const Vec &v) const {
    auto l = left_.front().rows(), r = right_.front().rows(), stride = l * r;
    Vec out = Vec::Zero(v.size());
    // Keep Eigen QR/SVD and all small-stack workers off Accelerate. In
    // particular, system ZGEMV can exhaust a Python worker's 128 KiB stack.
#ifdef MAGICQ_ACCELERATE_SWEEPS
    if (l >= 8 && r >= 8 && l <= INT_MAX && r <= INT_MAX &&
        pthread_get_stacksize_np(pthread_self()) >= 1024 * 1024) {
        const int m = static_cast<int>(l), n = static_cast<int>(r);
        const Complex one{1}, zero{};
        Mat tmp(l, r);
        for (const auto &term : terms_) {
            cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, m,
                        &one, left_[term.left].data(), m, v.data()+term.in*stride, m,
                        &zero, tmp.data(), m);
            cblas_zgemm(CblasColMajor, CblasNoTrans, CblasTrans, m, n, n,
                        &term.weight, tmp.data(), m, right_[term.right].data(), n,
                        &one, out.data()+term.out*stride, m);
        }
        return out;
    }
#endif
    for (const auto &term : terms_) {
        Eigen::Map<const Mat> x(v.data() + term.in * stride, l, r);
        Eigen::Map<Mat> y(out.data() + term.out * stride, l, r);
        y.noalias() += term.weight * (left_[term.left] * x * right_[term.right].transpose());
    }
    return out;
}
Vec pair_vector(const Chain &c, std::size_t i) {
    const auto &a = c[i];
    const auto &b = c[i + 1];
    auto sa = physical(a), sb = physical(b);
    const auto l = a.left, r = b.right;
    Vec v(mul(4, mul(l, r)));
    for (unsigned t = 0; t < 2; ++t)
        for (unsigned s = 0; s < 2; ++s) {
            Eigen::Map<Mat> block(v.data() + (s + 2 * t) * l * r, l, r);
            block.noalias() = sa[s] * sb[t];
        }
    return v;
}
Matrix pair_matrix(const Vec &v, std::size_t l, std::size_t r) {
    Matrix merged(l * 2, 2 * r);
    for (std::size_t b = 0; b < r; ++b)
        for (unsigned t = 0; t < 2; ++t)
            for (unsigned s = 0; s < 2; ++s)
                for (std::size_t a = 0; a < l; ++a)
                    merged(a + l * s, t + 2 * b) = v(a + l * (b + r * (s + 2 * t)));
    return merged;
}
Vec site_vector(const SiteTensor &a) {
    Vec v(mul(2, mul(a.left, a.right)));
    for (unsigned s = 0; s < 2; ++s)
        for (std::size_t r = 0; r < a.right; ++r)
            for (std::size_t l = 0; l < a.left; ++l)
                v(l + a.left * (r + a.right * s)) = at(a, l, s, r);
    return v;
}
SiteTensor vector_site(const Vec &v, std::size_t left, std::size_t right) {
    auto a = site(left, 2, right);
    for (unsigned s = 0; s < 2; ++s)
        for (std::size_t r = 0; r < right; ++r)
            for (std::size_t l = 0; l < left; ++l)
                at(a, l, s, r) = v(l + left * (r + right * s));
    return a;
}
} // namespace magicq::detail::sweep
