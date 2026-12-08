// EV_datetime_native.hpp — the wall clock, as a header-inline function:
//   ev_datetime_now_ms()           — wall-clock now (UTC, ms since Unix epoch)
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// DateTime.ev binds the C form of this, ev_time_now_ms in EV_time_native.c; this
// file is the reference the native tests compare that against
// (kernel/tests/native_tests/ref_time.cpp). It is not included by ENVZN.hpp. The
// body uses `clock_gettime(CLOCK_REALTIME)` and nothing from the C++ library.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#pragma once

#include <stdint.h>
#include <time.h>     // clock_gettime, struct timespec

// CLOCK_REALTIME's epoch is the Unix epoch on every supported platform.
//
// Does:    the wall clock: milliseconds since the Unix epoch, UTC.
// When:    the reference for ev_time_now_ms.
// Expects: nothing.
// Returns: the milliseconds; it can jump when the system clock is set.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
// C-EQUIVALENT (#117): ev_time_now_ms in EV_time_native.c. Delete with the C++ backend at stage 10.
extern "C" inline int64_t ev_datetime_now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (int64_t) ts.tv_sec * 1000 + (int64_t) ts.tv_nsec / 1000000;
}
