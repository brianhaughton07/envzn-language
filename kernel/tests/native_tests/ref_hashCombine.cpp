// ref_hashCombine.cpp — the REF side of hashCombineOracle: today's
// `ENVZN::ev_hash_combine` (EV_hash.hpp) behind the C name.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
#include "ENVZN.hpp"

extern "C" uint64_t ev_hash_combine(uint64_t h1, uint64_t h2) {
    return ENVZN::ev_hash_combine(h1, h2);
}
