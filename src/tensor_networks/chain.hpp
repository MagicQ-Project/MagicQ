#pragma once
#include "core/detail.hpp"
#include <magicq/tensor_networks.hpp>
namespace magicq::detail {
using Chain = std::vector<SiteTensor>;
SiteTensor site(std::size_t l, std::size_t p, std::size_t r);
Complex &at(SiteTensor &t, std::size_t l, std::size_t s, std::size_t r);
Complex at(const SiteTensor &t, std::size_t l, std::size_t s, std::size_t r);
Matrix slice(const SiteTensor &t, std::size_t s);
void validate_chain(const Chain &chain, unsigned physical);
double split_pair(Chain &, std::size_t, Matrix, Truncation, bool center_right, bool normalize);
double compress_boundary(Chain &chain, std::size_t cap, double cutoff);
void right_canonical(Chain &chain);
double normalize_right_log2(Chain &chain); // log2 of the squared norm before normalization
Chain split_vector(Amplitudes values, unsigned n, unsigned physical, Truncation trunc, bool normalize,
                   double *lost = nullptr);
EvolutionInfo apply_chain(Chain &chain, const Circuit &circuit, Truncation trunc, bool density,
                          std::size_t *known_center = nullptr);
Complex contract_entries(const Chain &chain, const std::vector<int> &local);
std::vector<int> positions(unsigned sites, const std::vector<unsigned> &kept);
} // namespace magicq::detail
