// EV_clonecount_native.c — the deep-copy counter's storage and accessors.
// See EV_clonecount_native.hpp for what it is for and why the increment is
// conditional while this file is not.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Deliberately NOT atomic. The counter is a single-threaded measurement
// instrument: an evTest case brackets a sequence on one thread and asserts an
// exact count. Making it `_Atomic` would buy a meaningless cross-thread total
// (deep copies from unrelated threads landing inside another's bracket) at the
// cost of a lock-prefixed increment on a path the enabling build already walks
// hot. If a concurrent clone census is ever wanted it needs a different design
// — per-thread counters summed at read — not an atomic on this one.
#include "EV_clonecount_native.hpp"

int64_t ev_clone_counter = 0;

/* The contract is in EV_clonecount_native.hpp. */
int64_t ev_clone_count(void) {
    return ev_clone_counter;
}

/* The contract is in EV_clonecount_native.hpp. */
void ev_clone_count_reset(void) {
    ev_clone_counter = 0;
}
