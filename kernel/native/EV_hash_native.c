/* EV_hash_native.c — the one external definition of ev_hash_combine (C99 6.7.4).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 */
#include "EV_hash_native.h"

/* The contract is in EV_hash_native.h. */
extern uint64_t ev_hash_combine(uint64_t h1, uint64_t h2);
