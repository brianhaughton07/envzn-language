// growthOracle.c — the growth SCHEDULE, checked as arithmetic.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// WHY THIS EXISTS AND WHY IT IS ARITHMETIC-ONLY. `_grow_to_fit` did not
// terminate once `cap += max(cap/2, 8)` overflowed int32: `grow_at` went
// negative and `_needs_grow`'s `new_length > grow_at` could never be false
// again. No gate could see it — golden, smokes, negatives, the battery and the
// clone census never build a 28-million-element array, and the arithmetic is
// well-formed code that reads as obviously terminating. Reaching the bug through
// a real array would need ~1.6 GB (values) or ~28 M handles (objects); reaching
// it through the helpers costs nothing.
//
// UPDATED 2026-08-25 for the int64 widening (item 4) and the byte ceiling: the
// int32 overflow the file was written to pin became unreachable at int64, so the
// checks were re-aimed at the properties that still matter.
//
// PORTED 2026-11-11 from growthOracle.cpp. The C++ helpers it called
// (`_ev_value_array_next_cap`, `_ev_value_array_grow_at`, `_ev_arr_max_cap`) left
// the tree with EV_value_array.hpp in d3061f4fa; their successors are the C
// floor's `ev_arr_grow_at_of` (public) and the saturating step inside
// `ev_arr_grow_to_fit` (EV_arr.c, `static`). So this oracle now drives the public
// API: the schedule through `ev_arr_grow_to_fit`, the trigger through
// `ev_arr_grow_at_of`. Saturation AT the ceiling cannot be reached through the
// public API without allocating the ceiling (64 TiB); `arrOracle.c`'s
// `test_saturation` pins the refusal and the termination there instead.

#include "../../native/EV_arr.h"
#include "EV_cstructs.h"   /* EvArr's fields: STRUCT EvArr, emitted */

#include <stdio.h>
#include <string.h>

static int failures = 0;
static void check(int ok, const char* what) {
    if (!ok) { printf("  FAIL  %s\n", what); ++failures; }
}

int main(void) {
    printf("growthOracle — gh #243\n");

    // The ceiling is per ELEMENT SIZE. int32 elements are what the schedule below
    // was captured against, so the oracle derives that one explicitly.
    const int64_t MAXCAP = EV_ARR_MAX_BYTES / (int64_t)sizeof(int32_t);

    // 1. The documented I.J.i(g) schedule still holds from the seed of 4.
    static const int64_t WANT[] = {4, 12, 20, 30, 45, 67, 100, 150, 225, 337, 505};
    EvArr a;
    memset(&a, 0, sizeof a);
    for (size_t i = 0; i < sizeof WANT / sizeof WANT[0]; ++i) {
        ev_arr_grow_to_fit(&a, a.capacity + 1, sizeof(int32_t), _Alignof(int32_t));
        if (a.capacity != WANT[i]) {
            printf("  FAIL  schedule step %zu: got %lld, want %lld\n", i,
                   (long long)a.capacity, (long long)WANT[i]);
            ++failures;
        }
        check(a.growAt == ev_arr_grow_at_of(a.capacity), "growAt is the trigger of the capacity");
    }
    ev_arr_free(&a);
    printf("  schedule 4..505 reproduced\n");

    // 2. The threshold must never go negative — the multiply-first form did,
    //    above capacity 27,183,338, which is what broke _ObjectArray at 28.6M.
    const int64_t probes[] = {16, 225, 226, 27183338, 28641775, 1000000000, MAXCAP};
    for (size_t i = 0; i < sizeof probes / sizeof probes[0]; ++i) {
        const int64_t g = ev_arr_grow_at_of(probes[i]);
        check(g >= 0, "grow_at is never negative");
        check(g <= probes[i], "grow_at never exceeds its capacity (the I.J.i(g) ceiling)");
    }
    printf("  grow_at non-negative and <= capacity at every probe\n");

    if (failures) { printf("growthOracle: FAIL (%d)\n", failures); return 1; }
    printf("growthOracle: PASS\n");
    return 0;
}
