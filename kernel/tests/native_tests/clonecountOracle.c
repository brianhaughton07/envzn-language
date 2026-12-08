/* clonecountOracle.c — the C oracle for the deep-copy counter (EV_clonecount_native.c).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * The counter is one exported int64 (`ev_clone_counter`) that the guarded increment
 * in EV_handles.hpp bumps directly, read by ev_clone_count and zeroed by
 * ev_clone_count_reset. A test brackets a sequence with reset ... count and asserts
 * an exact number, so what matters is that the accessor reads the very variable the
 * increment writes, that it starts at zero, and that reset is idempotent. Deliberately
 * single-threaded, as the counter is (see the .c on why it is not atomic).
 */
#include "ev_oracle.h"
#include "EV_clonecount_native.hpp"

#include <stdint.h>

extern int64_t ev_clone_counter;

int main(void)
{
    EV_CHECK(ev_clone_count() == 0, "the count starts at 0 (got %lld)", (long long)ev_clone_count());

    for (int i = 0; i < 5; i++) {
        ++ev_clone_counter;
    }
    EV_CHECK(ev_clone_count() == 5, "five direct increments read back as 5 (got %lld)",
             (long long)ev_clone_count());

    ev_clone_count_reset();
    EV_CHECK(ev_clone_count() == 0, "reset zeroes the count");
    EV_CHECK(ev_clone_counter == 0, "reset zeroes the exported variable itself");

    ev_clone_count_reset();
    ev_clone_count_reset();
    EV_CHECK(ev_clone_count() == 0, "reset twice leaves 0");

    return ev_oracle_finish("clonecountOracle");
}
