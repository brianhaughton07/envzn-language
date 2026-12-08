/* hashCombineOracle.c — ev_hash_combine in C against today's C++ (EV_hash.hpp).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Dual mode (kernel-c-exit-plan.md Phase 5): `ref` is ref_hashCombine.cpp, `impl` is
 * EV_hash_native.c. Every emitted multi-field `Hashable.hash()` chains this, so a
 * one-bit difference re-orders every hashed container built on the LLVM backend.
 *
 * The function is declared here, NOT taken from EV_hash_native.h: that header's C99
 * inline body would let the compiler inline the C version into the ref build, which
 * would then test nothing.
 */
#include <stdint.h>

#include "ev_oracle.h"

uint64_t ev_hash_combine(uint64_t h1, uint64_t h2);

static uint64_t model(uint64_t h1, uint64_t h2) {
    return h1 ^ (h2 + 0x9e3779b9ull + (h1 << 6) + (h1 >> 2));
}

static uint64_t xs = 0x243F6A8885A308D3ull;
static uint64_t next(void) { xs ^= xs << 13; xs ^= xs >> 7; xs ^= xs << 17; return xs; }

int main(void) {
    EV_CHECK(ev_hash_combine(0, 0) == 0x9e3779b9ull, "combine(0,0) is the golden-ratio constant");
    EV_CHECK(ev_hash_combine(1, 0) == (1ull ^ (0x9e3779b9ull + 64)), "combine(1,0)");
    EV_CHECK(ev_hash_combine(1, 2) != ev_hash_combine(2, 1), "not symmetric");
    EV_CHECK(ev_hash_combine(UINT64_MAX, UINT64_MAX) == model(UINT64_MAX, UINT64_MAX), "wraps at the top");
    const uint64_t edges[] = {0, 1, 2, 0x9e3779b9ull, 0x8000000000000000ull, UINT64_MAX, UINT64_MAX - 1};
    for (size_t i = 0; i < 7; ++i) {
        for (size_t j = 0; j < 7; ++j) {
            uint64_t got = ev_hash_combine(edges[i], edges[j]);
            EV_CHECK(got == model(edges[i], edges[j]), "edge %zu,%zu", i, j);
            char k[48];
            snprintf(k, sizeof k, "edge.%zu.%zu", i, j);
            EV_OBSERVE(k, "%016llx", (unsigned long long)got);
        }
    }
    /* 10,000 pairs, then a 64-deep chain — the shape an emitted hash() has */
    for (int i = 0; i < 10000; ++i) {
        uint64_t a = next(), b = next(), got = ev_hash_combine(a, b);
        EV_CHECK(got == model(a, b), "pair %d", i);
        char k[32];
        snprintf(k, sizeof k, "pair.%d", i);
        EV_OBSERVE(k, "%016llx", (unsigned long long)got);
    }
    uint64_t h = 0, m = 0;
    for (int i = 0; i < 64; ++i) { uint64_t f = next(); h = ev_hash_combine(h, f); m = model(m, f); }
    EV_CHECK(h == m, "64-field chain");
    EV_OBSERVE("chain64", "%016llx", (unsigned long long)h);
    return ev_oracle_finish("hashCombineOracle");
}
