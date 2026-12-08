// EV_random_native.c — OS-entropy shim implementation (see EV_random_native.hpp).
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Written as C. It depends on getentropy() only.

#include "EV_random_native.hpp"

#include <sys/random.h>   // getentropy

/* The contract is in EV_random_native.hpp. */
bool ev_random_available(void) {
    unsigned char probe[1];
    return getentropy(probe, sizeof(probe)) == 0;
}

/* The contract is in EV_random_native.hpp. */
uint64_t ev_random_u64(void) {
    uint64_t v = 0;
    if (getentropy(&v, sizeof(v)) != 0) {
        v = 0;
    }
    return v;
}
