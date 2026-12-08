// ref_time.cpp — the REF side of timeOracle: today's EV_datetime_native.hpp behind the
// C name of EV_time_native.h. (The DateTimeFields layout check and the split/join wrappers
// left with the calendar, which is Envzn since 2026-11-11: kernel/src/Calendar.ev.)
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Links the staged kernel (needs lib,build).
#include "ENVZN.hpp"
#include "EV_time_native.h"
#include "EV_datetime_native.hpp"  /* the C++ reference: ENVZN.hpp no longer includes it (483ac3e3b) */

extern "C" int64_t ev_time_now_ms(void) { return ev_datetime_now_ms(); }
