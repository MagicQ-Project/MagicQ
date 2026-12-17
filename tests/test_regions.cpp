// Independent checks of support masks, terminal noise and contiguous MPO queries.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <magicq/magicq.hpp>
#include <stdexcept>
#include <vector>

namespace {
using namespace magicq;

void check(bool ok, const char *label) {
    if (!ok)
        throw std::runtime_error(label);
}

void close(double actual, double expected, const char *label) {
    if (!(std::abs(actual - expected) < 2e-11)) {
        std::cerr << label << ": got " << actual << ", expected " << expected << '\n';
        throw std::runtime_error(label);
    }
}

void compare(const Moments &value, const Moments &ref) {
    close(value.purity, ref.purity, "purity");
    close(value.fourth_moment, ref.fourth_moment, "fourth moment");
    close(value.sre2, ref.sre2, "corrected entropy");
    close(value.witness2, ref.witness2, "witness");
    check(value.weight_second.empty() && value.weight_fourth.empty(), "unexpected weight spectra");
}

template <class Error, class Call> void rejects(Call call) {
    try {
        call();
    } catch (const Error &) {
        return;
    }
    throw std::runtime_error("invalid region query accepted");
}

void encoded_t() {
    auto psi = State::zero(2);
    Circuit(2).h(0).t(0).cnot(0, 1).apply(psi);
    const auto table = support_moments(psi);
    const auto rows = table.moments();
    check(table.qubits() == 2 && rows.size() == 4, "pair masks");
    // Only II, ZZ and four equatorial two-site strings contribute.
    close(table.bins[3].second, 3., "pair second power");
    close(table.bins[3].fourth, 2., "pair fourth power");
    close(rows[0].purity, 1., "empty mask");
    close(rows[0].fourth_moment, 1., "empty mask");
    close(rows[1].purity, .5, "first marginal");
    close(rows[2].purity, .5, "second marginal");
    close(rows[3].sre2, std::log2(4. / 3), "encoded T");
    close(table.moments({1., 0.})[3].fourth_moment, .25, "complete local depolarization");
    close(table.moments()[3].fourth_moment, .75, "table reuse");
    for (std::size_t mask = 0; mask < rows.size(); ++mask)
        compare(table.region(mask), rows[mask]);
    compare(table.region(3, {1., 0.}), table.moments({1., 0.})[3]);

    const auto mpo = MPO::pure(MPS::from_state(psi));
    const auto result = mpo.interval_projection();
    check(result.size() == 3, "pair intervals");
    close(result[1].first, 1., "encoded T success probability");
    close(result[1].second, std::sqrt(2.) - 1., "encoded T margin");
    const auto odd = MPO::pure(MPS::from_state(State::basis(2, 1)));
    const auto branch = odd.interval_projection().at(1);
    close(branch.first, 0., "forbidden branch probability");
    close(branch.second, 0., "forbidden branch margin");

    rejects<std::invalid_argument>([&] { support_moments(psi, 1, 3); });
    rejects<std::invalid_argument>([&] { table.region(4); });
    rejects<std::invalid_argument>([&] { table.region(std::numeric_limits<std::size_t>::max()); });
    rejects<std::invalid_argument>([&] { table.region(0, {.2}); });
    rejects<std::invalid_argument>([&] { table.region(1, {0., -.01}); });
    rejects<std::invalid_argument>(
        [&] { table.region(0, {std::numeric_limits<double>::infinity(), 0.}); });
    rejects<std::invalid_argument>([] { SupportMoments{}.region(0); });
    rejects<std::invalid_argument>([&] { table.moments({0.}); });
    rejects<std::invalid_argument>([&] { table.moments({0., 1.01}); });
    rejects<std::invalid_argument>(
        [&] { table.moments({std::numeric_limits<double>::quiet_NaN(), 0.}); });
    rejects<std::invalid_argument>([&] { mpo.interval_moments(3); });
    rejects<std::invalid_argument>([&] { mpo.interval_projection(1, 32, 2, 1); });
    rejects<std::length_error>([&] { mpo.interval_moments(0, 2); });
    rejects<std::length_error>([&] { mpo.interval_projection(0, 2); });
}

void single_region_reduction() {
    const auto empty = support_moments(State::zero(0));
    compare(empty.region(0), empty.moments().front());
    rejects<std::invalid_argument>([&] { empty.region(1); });
    // Adding each tiny term directly to the identity would lose all of them.
    const double tiny = std::numeric_limits<double>::epsilon() / 4;
    SupportMoments table;
    table.bins.assign(256, {tiny, tiny * tiny});
    table.bins[0] = {1., 1.};
    const auto all = table.region(255);
    check(all.purity > 1. / 256, "small contributions lost in region sum");
    check(all.purity == table.moments().back().purity, "inconsistent region summation");
}

void noisy_chain() {
    constexpr unsigned n = 5;
    constexpr std::size_t masks = 1u << n;
    auto psi = State::zero(n);
    Circuit gates(n);
    gates.h(0).t(0);
    for (unsigned i = 1; i < n; ++i)
        gates.cnot(i - 1, i);
    for (unsigned i = 0; i < n; ++i)
        gates.ry(i, .23 * (i + 1)).rz(i, -.31 * i);
    gates.apply(psi);

    // For every subset, compare the weighted table against an explicit
    // noisy density matrix, partial trace and independent Pauli enumeration.
    const std::vector<double> noise{.01, .37, .09, .5, .12};
    const auto table = support_moments(psi, 3);
    const auto weighted = table.moments(noise);
    compare(table.region(0, noise), weighted[0]);
    auto dense = Density::pure(psi);
    auto mpo = MPO::pure(MPS::from_state(psi, {2, 1e-14}));
    for (unsigned i = 0; i < n; ++i) {
        dense.depolarize(i, noise[i]);
        mpo.depolarize(i, noise[i]);
    }
    const auto direct = subsystem_moments(dense, 4, masks);
    check(weighted.size() == masks && direct.size() == masks, "subset count");
    for (unsigned mask = 1; mask < masks; ++mask) {
        std::vector<unsigned> sites;
        for (unsigned j = 0; j < n; ++j)
            if (mask & (1u << j))
                sites.push_back(j);
        const auto expected = reference_moments(dense.reduced(sites));
        compare(weighted[mask], expected);
        compare(table.region(mask, noise), expected);
        compare(direct[mask], expected);
    }

    // A 256-element cap permits the four-copy D=4 transfer, but excludes
    // explicit storage of all 4^5 labels. Both paths must return the same rows.
    const auto full = mpo.interval_moments();
    const auto limited = mpo.interval_moments(n, 256);
    const auto projection = mpo.interval_projection();
    const auto prefix = mpo.prefix_moments();
    const auto windows = mpo.interval_moments(3, 256, 1, 3);
    const auto margins = mpo.interval_projection(3, 256, 1, 3);
    check(full.size() == n * (n + 1) / 2 && limited.size() == full.size() &&
              projection.size() == full.size() && prefix.size() == n,
          "interval counts");
    check(windows.size() == 6 && margins.size() == 6, "batched start count");
    std::size_t row = 0, batch = 0;
    for (unsigned start = 0; start < n; ++start) {
        std::vector<unsigned> sites;
        unsigned mask = 0;
        for (unsigned end = start; end < n; ++end, ++row) {
            sites.push_back(end);
            mask |= 1u << end;
            compare(full[row], direct[mask]);
            compare(limited[row], direct[mask]);
            if (start == 0)
                compare(prefix[end], direct[mask]);

            const auto rho = dense.reduced(sites);
            const auto &matrix = rho.elements();
            const auto u = matrix.front().real(), v = matrix.back().real();
            const auto z = matrix[rho.dimension() - 1];
            const auto margin = 2 * (std::abs(z.real()) + std::abs(z.imag()) - std::min(u, v));
            close(projection[row].first, u + v, "branch weight");
            close(projection[row].second, margin, "projection margin");
            if (start >= 1 && start < 3 && sites.size() <= 3) {
                compare(windows.at(batch), direct[mask]);
                close(margins.at(batch).first, u + v, "batched weight");
                close(margins.at(batch).second, margin, "batched margin");
                ++batch;
            }
        }
    }
    check(batch == windows.size() && row == full.size(), "row traversal");
    rejects<std::length_error>([&] { mpo.interval_moments(n, 255); });
}
} // namespace

int main() {
    try {
        encoded_t();
        single_region_reduction();
        noisy_chain();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
