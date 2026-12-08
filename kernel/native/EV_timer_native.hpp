// EV_timer_native.hpp — declaration for the monotonic nanosecond clock behind
// MeasuringTimer (`FOREIGN BIND ev_monotonic_nanos()`). A monotonic,
// nanosecond-resolution counter immune to wall-clock adjustments — the right
// source for timing code regions.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Why a wrapper and not a direct FOREIGN BIND: the libc call
// (`clock_gettime_nsec_np`) takes a `clockid_t` enum, which an Envzn `uint32`
// does not convert to implicitly; the wrapper passes the real enum constant and
// exposes a plain `int64`, and the `#if` makes it portable.
//
// The body is in EV_timer_native.c. This header is read two ways: by that file
// as C, and by ENVZN.hpp as C++. It depends on <time.h> only.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#pragma once

#ifdef __cplusplus
#include <cstdint>
extern "C" {
#else
#include <stdint.h>
#endif

// Does:    a monotonic clock, in nanoseconds; immune to wall-clock changes.
// When:    timing a region (MeasuringTimer); never for dates.
// Expects: nothing.
// Returns: nanoseconds from an arbitrary origin; only differences mean anything.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
int64_t ev_monotonic_nanos(void);

#ifdef __cplusplus
}
#endif
