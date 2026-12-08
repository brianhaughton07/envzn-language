// EV_random_native.hpp — declarations for the OS-entropy shim behind
// CasualRandom (one-shot seed) and SecureRandom (per-call). Backed by
// getentropy() (POSIX 2024; macOS 10.12+, Linux glibc 2.25+). It has no external
// dependencies.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// The bodies are in EV_random_native.c. This header is read two ways: by that
// file as C, and by ENVZN.hpp as C++ (before `namespace ENVZN {`), so `FOREIGN::`
// and `::ev_random_*` resolve to the C symbols.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#pragma once

#ifdef __cplusplus
#include <cstdint>
extern "C" {
#else
#include <stdint.h>
#include <stdbool.h>
#endif

// Does:    whether the OS entropy source (getentropy) works right now.
// When:    SecureRandom's INIT, before any draw.
// Expects: nothing.
// Returns: true usable, false not.
// Frees:   nothing.
// Fails:   never; false is the answer.
// Panics:  never.
bool ev_random_available(void);

// Does:    8 fresh OS entropy bytes, as a uint64.
// When:    CasualRandom's seed; every SecureRandom draw.
// Expects: nothing; ev_random_available() was true.
// Returns: the random value; 0 on failure.
// Frees:   nothing.
// Fails:   returns 0, indistinguishable from a real 0.
// Panics:  never.
uint64_t ev_random_u64(void);

#ifdef __cplusplus
}
#endif
