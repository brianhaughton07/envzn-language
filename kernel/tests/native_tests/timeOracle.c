/* timeOracle.c — the wall clock (EV_time_native.c) against today's C++
 * (EV_datetime_native.hpp).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Dual mode (kernel-c-exit-plan.md Phase 7): `ref` is ref_time.cpp, `impl` is
 * EV_time_native.c. Pinned: now is after 2023 and before year 10000, and does not run
 * backwards by more than a second.
 *
 * The calendar split and join this oracle also pinned left C on 2026-11-11
 * (kernel/src/Calendar.ev, kernel-c-promotion-worklist.md item 2). Every case it held —
 * the epoch, the day edges, the leap days of 2000/2024 and their absence in 1900/2100, the
 * 2038 boundary, instants before 1970 (gh #495), year 1 and year 9999, each out-of-range
 * field, the leap second, and 100,000 round trips — moved to
 * smokes/datetime/CalendarTest.ev, which adds a walk over every day of years 1..9999.
 */
#include <stdint.h>

#include "EV_time_native.h"
#include "ev_oracle.h"

#define Y9999_MS (253402300799999LL)  /* 9999-12-31T23:59:59.999Z */

int main(void) {
    {
        int64_t a = ev_time_now_ms(), b = ev_time_now_ms();
        EV_CHECK(a > 1700000000000LL && a < Y9999_MS, "now is after 2023 and before year 10000");
        EV_CHECK(b >= a - 1000, "now does not jump backwards by more than a second");
        EV_OBSERVE("now", "%s", a > 1700000000000LL ? "plausible" : "implausible");
    }
    return ev_oracle_finish("timeOracle");
}
