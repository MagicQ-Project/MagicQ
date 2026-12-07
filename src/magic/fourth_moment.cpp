#include "fourth_kernel.hpp"

namespace magicq {
using namespace detail;

namespace detail {
template <typename Kernel, typename Input>
double scalar_fourth(const Input &s, unsigned threads, const FourthTuning &tuning) {
    require(tuning.max_radix_log2 >= 1 && tuning.max_radix_log2 <= 3, "invalid FWHT radix");
    const auto dimension = dim(s.qubits());
    const Kernel kernel(s, tuning);
    return fourth::total(kernel, threads ? threads : automatic_threads(dimension)) / dimension;
}
double fourth_moment_tuned(const State &s, unsigned threads, const FourthTuning &tuning) {
    return scalar_fourth<fourth::PureKernel>(view(s), threads, tuning);
}
double fourth_moment_tuned(const Density &s, unsigned threads, const FourthTuning &tuning) {
    return scalar_fourth<fourth::DensityKernel>(view(s), threads, tuning);
}
double fourth_moment(const StateView &s, unsigned threads) {
    return scalar_fourth<fourth::PureKernel>(s, threads, {});
}
double fourth_moment(const DensityView &s, unsigned threads) {
    return scalar_fourth<fourth::DensityKernel>(s, threads, {});
}
} // namespace detail

double fourth_moment(const State &s, unsigned t) {
    return detail::fourth_moment(view(s), t);
}
double fourth_moment(const Density &s, unsigned t) {
    return detail::fourth_moment(view(s), t);
}
} // namespace magicq
