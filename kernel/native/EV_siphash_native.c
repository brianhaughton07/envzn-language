// EV_siphash_native.c — the process-global SipHash key + its once-only seeding
// (see EV_siphash_native.hpp). Written as C.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// C has no thread-safe function-local static, so the once-only seeding is done
// with `pthread_once`: POSIX, and already a kernel link dependency
// (EV_unsafe_concurrency). The key is seeded lazily on first use, exactly once,
// thread-safely.

#include "EV_siphash_native.hpp"
#include "EV_random_native.hpp"   // ev_random_u64 (C-ABI decl)

#include <pthread.h>

static uint64_t       _ev_sip_k0;
static uint64_t       _ev_sip_k1;
static pthread_once_t _ev_sip_once = PTHREAD_ONCE_INIT;

// Does:    draws both halves of the key from OS entropy.
// When:    once per process, through pthread_once, on the first key read.
// Expects: nothing.
// Returns: nothing.
// Frees:   nothing.
// Fails:   silently: failed entropy leaves a half at 0.
// Panics:  never.
static void _ev_sip_seed(void) {
    _ev_sip_k0 = ev_random_u64();
    _ev_sip_k1 = ev_random_u64();
}

/* The contract is in EV_siphash_native.hpp. */
uint64_t ev_siphash_key0(void) {
    pthread_once(&_ev_sip_once, _ev_sip_seed);
    return _ev_sip_k0;
}

/* The contract is in EV_siphash_native.hpp. */
uint64_t ev_siphash_key1(void) {
    pthread_once(&_ev_sip_once, _ev_sip_seed);
    return _ev_sip_k1;
}
