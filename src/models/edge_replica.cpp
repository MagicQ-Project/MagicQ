// Two-copy, U(1)-symmetric long-range circuit and boundary observable from
// Li, Lee, Liu, Zhang and Zhong, arXiv:2512.06775v1, Fig. 2 and its appendix.
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <magicq/models.hpp>
#include <stdexcept>
namespace magicq {
namespace {
using Mat = Eigen::MatrixXd;
using Vec = Eigen::VectorXd;
using Map = Eigen::Map<const Mat>;
constexpr int p = 6;
// Digits (ket1,bra1,ket2,bra2), from least to most significant.
constexpr int digit[p] = {0, 3, 12, 6, 9, 15};
int bit(int value, int k) {
    return (value >> k) & 1;
}
int code(int a, int b, int c, int d) {
    return a + 2 * b + 4 * c + 8 * d;
}
int loc(int d) {
    return int(std::find(digit, digit + p, d) - digit);
}
int charge(int v) {
    return (v & 1) + (v >> 1);
}
Mat haar_projector() {
    Mat result = Mat::Zero(36, 36);
    for (int q = 0; q <= 2; ++q)
        for (int r = 0; r <= 2; ++r) {
            Vec identity = Vec::Zero(36), swap = identity;
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) {
                    if (charge(a) != q || charge(b) != r)
                        continue;
                    for (int e = 0; e < 2; ++e) {
                        int pos[2];
                        for (int k = 0; k < 2; ++k) {
                            int x = bit(a, k), y = bit(b, k);
                            pos[k] = loc(e ? code(x, y, y, x) : code(x, x, y, y));
                        }
                        (e ? swap : identity)(pos[0] + p * pos[1]) = 1;
                    }
                }
            // Orthonormalize to handle rank-one sectors as well as the U(2) block.
            identity.normalize();
            result.noalias() += identity * identity.transpose();
            swap -= identity.dot(swap) * identity;
            if (swap.squaredNorm() > 1.e-20) {
                swap.normalize();
                result.noalias() += swap * swap.transpose();
            }
        }
    return result;
}
struct Site {
    Mat flat;
    int left() const {
        return int(flat.rows()) / p;
    }
    int right() const {
        return int(flat.cols());
    }
};
struct Train {
    std::vector<Site> a;
    int center = 0, cap;
    double discarded = 0.;
    unsigned peak_bond = p;
    double relative_weight_floor;
    Train(unsigned n, unsigned chi, bool coherence, double floor)
        : a(n), cap(int(chi)), relative_weight_floor(floor) {
        Mat boundary = Mat::Zero(p, p);
        for (int i = 0; i < p; ++i)
            for (int j = 0; j < p; ++j) {
                int x = digit[i], y = digit[j];
                auto is_swap = [](int z) { return bit(z, 0) == bit(z, 3) && bit(z, 1) == bit(z, 2); };
                if (is_swap(x) && is_swap(y) &&
                    (!coherence || bit(x, 0) + bit(y, 0) != bit(x, 1) + bit(y, 1)))
                    boundary(i, j) = 1.;
            }
        a[0].flat = boundary;
        a[1].flat = Mat::Zero(p * p, 1);
        for (int s = 0; s < p; ++s)
            a[1].flat(s + p * s, 0) = 1;
        for (unsigned k = 2; k < n; ++k) {
            a[k].flat = Mat::Zero(p, 1);
            for (int s = 0; s < p; ++s)
                if (bit(digit[s], 0) == bit(digit[s], 1) && bit(digit[s], 2) == bit(digit[s], 3))
                    a[k].flat(s) = .5; // unit Hilbert-Schmidt norm, restored on contraction
        }
    }
    void right() {
        auto &u = a[center];
        auto &v = a[center + 1];
        const int rank = std::min(u.flat.rows(), u.flat.cols());
        Eigen::HouseholderQR<Mat> qr(u.flat);
        Mat r = qr.matrixQR().topRows(rank).template triangularView<Eigen::Upper>();
        Mat next = r * Map(v.flat.data(), v.left(), p * v.right());
        u.flat = qr.householderQ() * Mat::Identity(u.flat.rows(), rank);
        next.resize(rank * p, v.right());
        v.flat = std::move(next);
        ++center;
    }
    void left() {
        auto &v = a[center];
        auto &u = a[center - 1];
        Mat trans = Map(v.flat.data(), v.left(), p * v.right()).transpose();
        const int rank = std::min(trans.rows(), trans.cols());
        Eigen::HouseholderQR<Mat> qr(trans);
        Mat r = qr.matrixQR().topRows(rank).template triangularView<Eigen::Upper>();
        u.flat = (u.flat * r.transpose()).eval();
        Mat q = qr.householderQ() * Mat::Identity(trans.rows(), rank);
        Mat next = q.transpose();
        next.resize(rank * p, v.right());
        v.flat = std::move(next);
        --center;
    }
    void pair(int i, bool exchange) {
        while (center < i)
            right();
        while (center > i + 1)
            left();
        auto &u = a[i];
        auto &v = a[i + 1];
        int l = u.left(), r = v.right();
        Mat merged = u.flat * Map(v.flat.data(), v.left(), p * r), out = Mat::Zero(l * p, p * r);
        static const Mat projector = haar_projector();
        for (int s = 0; s < p * p; ++s)
            for (int b = 0; b < p * p; ++b) {
                double c = exchange ? double(b == s / p + p * (s % p)) : projector(s, b);
                if (std::abs(c) < 1.e-14)
                    continue;
                for (int z = 0; z < r; ++z)
                    out.block((s % p) * l, s / p + p * z, l, 1) +=
                        c * merged.block((b % p) * l, b / p + p * z, l, 1);
            }
        bool on_left = out.rows() <= out.cols();
        Mat gram;
        if (on_left)
            gram.noalias() = out * out.transpose();
        else
            gram.noalias() = out.transpose() * out;
        Eigen::SelfAdjointEigenSolver<Mat> eig(gram);
        if (eig.info() != Eigen::Success)
            throw std::runtime_error("replica Schmidt decomposition failed");
        auto vals = eig.eigenvalues().cwiseMax(0.).eval();
        const int size = int(vals.size());
        const double total = vals.sum();
        if (total == 0) {
            u.flat = Mat::Zero(l * p, 1);
            v.flat = Mat::Zero(p, r);
            center = i;
            return;
        }
        int keep = 1;
        while (keep < std::min(cap, size) && vals(size - 1 - keep) > relative_weight_floor * total)
            ++keep;
        discarded = std::max(discarded, vals.head(size - keep).sum() / total);
        peak_bond = std::max(peak_bond, static_cast<unsigned>(keep));
        Mat vectors = eig.eigenvectors().rightCols(keep);
        if (on_left) {
            u.flat = vectors;
            Mat next = vectors.transpose() * out;
            next.resize(keep * p, r);
            v.flat = std::move(next);
            center = i + 1;
        } else {
            u.flat = out * vectors;
            Mat next = vectors.transpose();
            next.resize(keep * p, r);
            v.flat = std::move(next);
            center = i;
        }
    }
    double overlap(const std::string &bits, double theta) const {
        Eigen::RowVectorXd row(1);
        row(0) = 1.;
        for (std::size_t i = 0; i < a.size(); ++i) {
            auto &s = a[i];
            double up = std::pow(std::cos(theta / 2), 2);
            if (bits[i] == '1')
                up = 1 - up;
            double down = 1 - up,
                   weights[p] = {up * up, up * down, up * down, up * down, up * down, down * down};
            Eigen::RowVectorXd next = Eigen::RowVectorXd::Zero(s.right());
            for (int k = 0; k < p; ++k)
                next.noalias() += weights[k] * (row * s.flat.middleRows(k * s.left(), s.left()));
            row = std::move(next);
        }
        return std::ldexp(row(0), int(a.size()) - 2);
    }
};
} // namespace
struct EdgeReplica::Impl {
    Train purity, coherence;
    std::vector<bool> active;
    Impl(unsigned n, unsigned chi, double floor)
        : purity(n, chi, false, floor), coherence(n, chi, true, floor), active(n, false) {
        active[0] = active[1] = true;
    }
};
EdgeReplica::EdgeReplica(unsigned n, unsigned chi) : EdgeReplica(n, chi, 1.e-13) {}
EdgeReplica::EdgeReplica(unsigned n, unsigned chi, double floor) {
    if (n < 2 || n > 256 || chi < 2 || chi > 2048)
        throw std::invalid_argument("replica needs 2..256 sites and a bond cap of 2..2048");
    if (!std::isfinite(floor) || floor < 0 || floor >= 1)
        throw std::invalid_argument("relative Schmidt weight floor must be in [0,1)");
    data_ = std::make_unique<Impl>(n, chi, floor);
}
EdgeReplica::~EdgeReplica() = default;
EdgeReplica::EdgeReplica(EdgeReplica &&) noexcept = default;
EdgeReplica &EdgeReplica::operator=(EdgeReplica &&) noexcept = default;
void EdgeReplica::twirl(unsigned i, unsigned j) {
    if (i > j)
        std::swap(i, j);
    auto &d = *data_;
    if (j >= d.active.size() || i == j)
        throw std::invalid_argument("invalid replica pair");
    if (!d.active[i] && !d.active[j])
        return;
    if (i == 0 && j == 1 && std::count(d.active.begin(), d.active.end(), true) == 2)
        return;
    d.active[i] = d.active[j] = true;
    for (auto *train : {&d.purity, &d.coherence}) {
        for (unsigned k = j - 1; k > i; --k)
            train->pair(int(k), true);
        train->pair(int(i), false);
        for (unsigned k = i + 1; k < j; ++k)
            train->pair(int(k), true);
    }
}
std::pair<double, double> EdgeReplica::purities(const std::string &b, double theta) const {
    if (b.size() != data_->active.size() || b.find_first_not_of("01") != std::string::npos ||
        !std::isfinite(theta))
        throw std::invalid_argument("one binary spin per site and finite tilt required");
    return {data_->purity.overlap(b, theta), data_->coherence.overlap(b, theta)};
}
unsigned EdgeReplica::largest_bond() const {
    return std::max(data_->purity.peak_bond, data_->coherence.peak_bond);
}
double EdgeReplica::largest_discarded_fraction() const {
    return std::max(data_->purity.discarded, data_->coherence.discarded);
}
} // namespace magicq
