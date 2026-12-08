/* EV_time_native.c — the wall clock. Contract in EV_time_native.h; the body is
 * EV_datetime_native.hpp's, statement for statement.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 */
#include "EV_time_native.h"

#include <time.h>

/* The contract is in EV_time_native.h. */
int64_t ev_time_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (int64_t)ts.tv_sec * 1000 + (int64_t)ts.tv_nsec / 1000000;
}
