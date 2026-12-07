// Haug & Tarabunga, arXiv:2504.18098v1, Fig. 2(a), App. I and Fig. S2.
// Angles denote exp(-i theta P), as in the appendix text and the circuit diagram.
// Noise acts independently on each gate's support. Disjoint CNOTs alternate
// on the even and odd links of an open chain. Outputs use the paper's nats.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/magicq.hpp>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using namespace magicq;
Gate rotate_y(unsigned q, double theta) {
    const double c = std::cos(theta), s = std::sin(theta);
    return Gate({q}, {c, -s, s, c});
}
Gate rotate_z(unsigned q, double theta) {
    const auto z = std::polar(1., -theta);
    return Gate({q}, {z, 0., 0., std::conj(z)});
}
Gate rotate_y_then_z(unsigned q, double y, double z) {
    const double c = std::cos(y), s = std::sin(y);
    const auto u = std::polar(1., -z);
    return Gate({q}, {u * c, -u * s, std::conj(u) * s, std::conj(u) * c});
}
void dense_gate(Density &rho, const Gate &g, double p) {
    rho.apply(g);
    for (unsigned site : g.sites())
        rho.depolarize(site, p);
}
} // namespace
int main(int argc, char **argv) try {
    using namespace magicq;
    if (argc < 5 || argc > 9)
        throw std::invalid_argument(
            "usage: magicq_noisy_witness qubits final_depth probability seed [open|ring "
            "[zero|plus [even|odd [local-first|cnot-first]]]]");
    const unsigned n = std::stoul(argv[1]), depth = std::stoul(argv[2]);
    const double p = std::stod(argv[3]);
    const auto seed = std::stoull(argv[4]);
    const std::string boundary = argc > 5 ? argv[5] : "open";
    const std::string initial = argc > 6 ? argv[6] : "zero";
    const std::string first = argc > 7 ? argv[7] : "even";
    const std::string order = argc > 8 ? argv[8] : "local-first";
    if (boundary != "open" && (boundary != "ring" || n < 2 || n % 2))
        throw std::invalid_argument("use open, or ring with an even number of sites");
    if (n < 1 || n > 12 || depth > 1000 || !(p >= 0 && p <= 1))
        throw std::invalid_argument("expected 1..12 qubits, 0..1000 layers and 0 <= p <= 1");
    if ((initial != "zero" && initial != "plus") || (first != "even" && first != "odd") ||
        (order != "local-first" && order != "cnot-first"))
        throw std::invalid_argument("unknown initial state, first sublattice or layer order");
    auto state = PauliDensity::zero(n);
    std::optional<Density> dense;
    if (n <= 4)
        dense = Density::pure(State::zero(n));
    if (initial == "plus") {
        Circuit prepare(n);
        for (unsigned q = 0; q < n; ++q)
            prepare.h(q);
        prepare.apply(state);
        if (dense)
            prepare.apply(*dense);
    }
    std::mt19937_64 rng(seed);
    // Use the high 53 generator bits for the same angle stream on all C++ runtimes.
    auto angle = [&]() { return std::ldexp(double(rng() >> 11), -53) * (2 * std::acos(-1.)); };
    std::vector<Gate> links;
    for (unsigned q = 0; q + 1 < n; ++q)
        links.push_back(Circuit(n).cnot(q, q + 1).gates().front());
    if (boundary == "ring")
        links.push_back(Circuit(n).cnot(n - 1, 0).gates().front());
    const double combined = p * (2. - p), ln2 = std::log(2.);
    std::cout << std::setprecision(17)
              << "n,p,seed,depth,w3_nats,filtered_w3_nats,dense_check_error_nats";
    const bool label_layout = argc > 6;
    std::cout << (label_layout ? ",boundary,initial,first,order\n" : "\n");
    auto entangle = [&](unsigned t) {
        for (unsigned q = (t - 1 + (first == "odd")) % 2; q < links.size(); q += 2) {
            state.apply(links[q], p);
            if (dense)
                dense_gate(*dense, links[q], p);
        }
    };
    for (unsigned t = 0; t <= depth; ++t) {
        if (t > 0) {
            if (order == "cnot-first")
                entangle(t);
            for (unsigned q = 0; q < n; ++q) {
                const double y = angle(), z = angle();
                state.apply(rotate_y_then_z(q, y, z), combined);
                if (dense) {
                    dense_gate(*dense, rotate_y(q, y), p);
                    dense_gate(*dense, rotate_z(q, z), p);
                }
            }
            if (order == "local-first")
                entangle(t);
        }
        // Record early growth and the sign change at a finer resolution.
        if (t > 12 && t % 2 && t != depth)
            continue;
        auto result = mixed_witnesses(state, {3}).front();
        std::optional<double> err;
        if (dense) {
            const auto independent = mixed_witnesses(*dense, {3}).front();
            err = std::abs(independent.witness - result.witness) * ln2;
            if (result.filtered_witness && independent.filtered_witness)
                err = std::max(
                    *err, std::abs(*independent.filtered_witness - *result.filtered_witness) * ln2);
            if (result.filtered_witness.has_value() != independent.filtered_witness.has_value() ||
                *err > 1e-9)
                throw std::runtime_error("dense reference disagrees");
        }
        std::cout << n << ',' << p << ',' << seed << ',' << t << ',' << result.witness * ln2 << ',';
        if (result.filtered_witness)
            std::cout << *result.filtered_witness * ln2;
        else
            std::cout << "nan";
        std::cout << ',';
        if (err)
            std::cout << *err;
        else
            std::cout << "nan";
        if (label_layout)
            std::cout << ',' << boundary << ',' << initial << ',' << first << ',' << order;
        std::cout << '\n';
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
