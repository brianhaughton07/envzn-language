// EV_siphash_native.hpp — declarations for the process-global 128-bit SipHash
// secret key. Seeded ONCE per process from OS entropy (ev_random_u64), then
// shared by every SipHasher / ProHashDictionary instance for the process
// lifetime, so an attacker cannot predict bucket distribution (hash-flooding
// defense).
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// The key's storage and its once-only seeding are in EV_siphash_native.c. This
// header is read two ways: by that file as C, and by ENVZN.hpp as C++ (after
// EV_random_native.hpp), so `FOREIGN::` and `::ev_siphash_*` resolve to the C
// symbols.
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

// The two 64-bit halves of the process-global SipHash key (lazily seeded on
// first call, thread-safely, exactly once).

// Does:    the first half of the process's SipHash key; seeded once from OS entropy.
// When:    SipHasher / ProHashDictionary, building a hasher.
// Expects: nothing.
// Returns: the key half; the same for the whole process.
// Frees:   nothing.
// Fails:   never; failed entropy seeds 0.
// Panics:  never.
uint64_t ev_siphash_key0(void);

// Does:    the second half of the process's SipHash key; seeded once from OS entropy.
// When:    SipHasher / ProHashDictionary, building a hasher.
// Expects: nothing.
// Returns: the key half; the same for the whole process.
// Frees:   nothing.
// Fails:   never; failed entropy seeds 0.
// Panics:  never.
uint64_t ev_siphash_key1(void);

#ifdef __cplusplus
}
#endif
