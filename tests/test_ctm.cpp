#include <magicq/magicq.hpp>
#include <stdexcept>
using namespace magicq;
int main() {
    PepsTensor a{1, 1, 1, 2, 2, {1., 0., 0., 0.}}, b{1, 2, 1, 1, 2, {0., 1., 0., 0.}};
    UnitCellIPEPS p(1, 2, {a, b});
    auto step = full_update_infinite(p, 0, 1, .3, 4);
    auto means = step.state.ctmrg_all(4);
    if (!step.environment_converged || !step.converged || !(step.final_error < 1e-12) ||
        means.size() != 2 ||
        !(std::abs(means[0].z - std::cos(.3)) < 1e-10 && std::abs(means[1].z + std::cos(.3)) < 1e-10))
        throw std::runtime_error("isolated dimer gate mismatch");
    std::vector<PepsTensor> sites;
    for (unsigned i = 0; i < 4; ++i) {
        PepsTensor t{2, 2, 2, 2, 2, {}};
        for (unsigned j = 0; j < 32; ++j)
            t.data.emplace_back(std::cos((i + 2) * (j + 3) * .73), std::sin((i + 1) * (j + 2) * .47));
        sites.push_back(std::move(t));
    }
    UnitCellIPEPS c(2, 2, sites);
    auto x = c.ctmrg_all(8, 5);
    auto y = full_update_infinite(c, 2, 0, .25, 8, 5);
    if (!(x[1].hermiticity_error < 1e-8 && y.final_error <= y.initial_error &&
          y.metric_correction < .1))
        throw std::runtime_error("invalid CTM gate metric");
}
