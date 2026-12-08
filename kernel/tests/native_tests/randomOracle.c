/* randomOracle.c — the C oracle for the OS-entropy shim (EV_random_native.c).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * ev_random_u64 is getentropy() reading eight bytes, with 0 as its failure value.
 * A randomness test cannot be exact, so this pins coarse properties a broken shim
 * would miss by a wide margin: the source reports itself available; across 100000
 * draws every one of the 64 bit positions is set in 45%..55% of them (a stuck,
 * truncated or byte-misplaced read shows as a bit near 0% or 100%); the failure
 * value 0 turns up at most once; and the first 10000 draws hold no duplicate (a
 * repeated or unfilled buffer would). The bounds are many standard deviations wide,
 * so a correct source does not flake.
 */
#include "ev_oracle.h"
#include "EV_random_native.hpp"

#include <stdint.h>
#include <stdlib.h>

#define DRAWS 100000
#define DUP_WINDOW 10000

static int cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

int main(void)
{
    EV_CHECK(ev_random_available(), "ev_random_available() is true");

    static uint64_t draws[DRAWS];
    long bits[64] = {0};
    long zeros = 0;
    for (int i = 0; i < DRAWS; i++) {
        uint64_t v = ev_random_u64();
        draws[i] = v;
        if (v == 0) {
            zeros++;
        }
        for (int b = 0; b < 64; b++) {
            bits[b] += (long)((v >> b) & 1u);
        }
    }

    long lo = DRAWS * 45L / 100;
    long hi = DRAWS * 55L / 100;
    for (int b = 0; b < 64; b++) {
        EV_CHECK(bits[b] >= lo && bits[b] <= hi,
                 "bit %d set in %ld of %d draws, outside 45%%..55%%", b, bits[b], DRAWS);
    }
    EV_CHECK(zeros <= 1, "%ld draws were zero (at most 1 allowed)", zeros);

    qsort(draws, DUP_WINDOW, sizeof draws[0], cmp_u64);
    long dups = 0;
    for (int i = 1; i < DUP_WINDOW; i++) {
        if (draws[i] == draws[i - 1]) {
            dups++;
        }
    }
    EV_CHECK(dups == 0, "%ld duplicates among the first %d draws", dups, DUP_WINDOW);

    return ev_oracle_finish("randomOracle");
}
