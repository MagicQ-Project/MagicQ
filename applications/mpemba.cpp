// Preparations, power-law pair distribution and Rényi-2 entanglement asymmetry:
// Li et al., arXiv:2512.06775v1, Fig. 2. CSV rows are fresh contractions.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <magicq/models.hpp>
#include <string>
#include <vector>
int main(int argc, char **argv) try {
    if (argc != 6 && argc != 7)
        throw std::invalid_argument(
            "usage: magicq_mpemba sites alpha layers bond seed [relative_weight_floor]");
    unsigned n = std::stoul(argv[1]), layers = std::stoul(argv[3]), bond = std::stoul(argv[4]);
    double alpha = std::stod(argv[2]);
    auto seed = std::stoull(argv[5]);
    if (n < 2 || n % 2 || !std::isfinite(alpha))
        throw std::invalid_argument("use an even chain and a finite exponent");
    double floor = argc == 7 ? std::stod(argv[6]) : 1.e-13;
    magicq::EdgeReplica replica(n, bond, floor);
    std::vector<std::pair<unsigned, unsigned>> pairs;
    std::vector<double> weights;
    for (unsigned i = 0; i < n; ++i)
        for (unsigned j = i + 1; j < n; ++j) {
            pairs.emplace_back(i, j);
            weights.push_back(std::pow(double(j - i), -alpha));
        }
    std::mt19937_64 random(seed);
    std::discrete_distribution<std::size_t> draw(weights.begin(), weights.end());
    std::string ferro(n, '0'), neel = ferro, wall = ferro;
    for (unsigned i = 0; i < n; ++i) {
        neel[i] = '0' + i % 2;
        wall[i] = '0' + (i >= n / 2);
    }
    std::cout << "n,alpha,cap,seed,t,preparation,theta_pi,purity,coherence,max_discarded"
              << (argc == 7 ? ",weight_floor,peak_bond\n" : "\n") << std::setprecision(15);
    for (unsigned t = 0; t <= layers; ++t) {
        if (t)
            for (unsigned g = 0; g < n; ++g) {
                auto [i, j] = pairs[draw(random)];
                replica.twirl(i, j);
            }
        for (auto [label, bits] : {std::make_pair("TFS", &ferro), {"TNS", &neel}, {"TDWS", &wall}})
            for (double tilt : {.2, .3, .4}) {
                auto [p, c] = replica.purities(*bits, tilt * std::acos(-1.));
                std::cout << n << ',' << alpha << ',' << bond << ',' << seed << ',' << t << ',' << label
                          << ',' << tilt << ',' << p << ',' << c << ','
                          << replica.largest_discarded_fraction();
                if (argc == 7)
                    std::cout << ',' << floor << ',' << replica.largest_bond();
                std::cout << '\n';
            }
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
