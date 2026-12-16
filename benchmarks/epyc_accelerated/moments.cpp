// Exact dense inner-kernel check on analytically known complex product inputs.
#include "core/views.hpp"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

using namespace magicq;
using Clock = std::chrono::steady_clock;
constexpr double angle = 0.731;
constexpr double phase = 0.547;
constexpr double depol = 0.12;

double local(unsigned power, double shrink) {
    const double x = std::sin(2*angle) * std::cos(phase);
    const double y = std::sin(2*angle) * std::sin(phase);
    const double z = std::cos(2*angle);
    return (1 + std::pow(shrink*x, power) + std::pow(shrink*y, power) +
            std::pow(shrink*z, power)) / 2;
}

template<class V> void measure(V view, unsigned workers, bool mixed, unsigned rep) {
    const auto start = Clock::now();
    const auto m = detail::moments(view, workers);
    const auto end = Clock::now();
    Moments scan[101];
    for (int i=0; i<=100; ++i)
        scan[i] = terminal_depolarization(m, i / 100.);
    const auto stop = Clock::now();
    double e2 = 0, e4 = 0, ew = 0;
    for (int i=0; i<=100; ++i) {
        const double shrink = (mixed ? 1 - depol : 1) * (1 - i / 100.);
        const double p = std::pow(local(2,shrink), view.n);
        const double f = std::pow(local(4,shrink), view.n);
        if(!std::isfinite(scan[i].witness2)) throw std::runtime_error("nonfinite witness");
        e2 = std::max(e2, std::abs(p - scan[i].purity));
        e4 = std::max(e4, std::abs(f - scan[i].fourth_moment));
        ew = std::max(ew, std::abs(3 * std::log2(p) - std::log2(f) - scan[i].witness2));
    }
    std::cout << std::setprecision(16) << (mixed ? "mixed" : "pure") << ',' << view.n << ','
              << workers << ',' << rep << ',' << std::chrono::duration<double>(end-start).count()
              << ',' << std::chrono::duration<double>(stop-end).count() << ',' << m.purity << ','
              << m.fourth_moment << ',' << m.witness2 << ',' << e2 << ',' << e4 << ',' << ew
              << std::endl;
    if(std::max({e2,e4,ew}) > 1e-7) throw std::runtime_error("analytic check failed");
}

void run(bool mixed, unsigned n, unsigned workers, unsigned repeats) {
    const std::size_t d = 1UL << n;
    const Complex a = std::cos(angle), b = std::polar(std::sin(angle), phase);
    const double s = 1 - depol;
    const Complex one[] = {a,b};
    const Complex rho[] = {s*std::norm(a)+depol/2,s*a*std::conj(b),s*b*std::conj(a),
                           s*std::norm(b)+depol/2};
    Amplitudes data(mixed ? d*d : d);
    data[0] = 1;
    for(std::size_t dim=1; dim<d; dim*=2) {
        if(mixed) {
            for(unsigned k=0;k<4;++k) {
                const auto index = 3-k;
                const auto offset = dim*((index/2)*d+index%2);
                for(std::size_t i=0;i<dim;++i)
                    for(std::size_t j=0;j<dim;++j)
                        data[offset+i*d+j] = rho[index] * data[i*d+j];
            }
        } else {
            for(unsigned k=0;k<2;++k)
                for(std::size_t j=0;j<dim;++j)
                    data[(1-k)*dim+j] = one[1-k] * data[j];
        }
    }
    for(unsigned rep=1;rep<=repeats;++rep)
        if(mixed) measure(detail::DensityView{data.data(),d,n},workers,true,rep);
        else measure(detail::StateView{data.data(),d,n},workers,false,rep);
}

int main(int argc, char **argv) {
    if (argc!=3) return 2;
    const std::string mode = argv[1];
    const unsigned threads = std::stoul(argv[2]);
    std::cout << "kind,n,workers,rep,moments_s,scan101_s,purity,fourth,witness2,max_err2,max_err4,max_err_w2\n";
    if (mode=="smoke") {
        run(false,10,threads,2);
        run(true,9,threads,2);
    } else {
        run(true,12,threads,5);
        run(true,13,threads,5);
        run(false,16,threads,threads>1 ? 3 : 1);
        if (threads>1) run(false,18,threads,2);
    }
}
