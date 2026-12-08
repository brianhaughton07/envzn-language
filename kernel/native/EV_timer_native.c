// EV_timer_native.c — monotonic nanosecond clock (see EV_timer_native.hpp).
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Written as C. It depends on <time.h> only.

#include "EV_timer_native.hpp"

#include <time.h>

/* The contract is in EV_timer_native.hpp. */
int64_t ev_monotonic_nanos(void) {
#if defined(__APPLE__)
    // CLOCK_UPTIME_RAW: monotonic, excludes system sleep, nanosecond units.
    return (int64_t) clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec * 1000000000LL + (int64_t) ts.tv_nsec;
#endif
}
