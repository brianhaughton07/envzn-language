// EV_clonecount_native.hpp — declarations for the deep-copy counter behind
// `System->cloneCount()`.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// WHY IT EXISTS. A test of output or behaviour cannot see an accidental deep
// copy: a method that clones every element it returns still gives the right
// answer, only far more slowly. With this counter a test asserts that a sequence
// performs exactly zero deep copies, which is machine-independent and far
// stronger than any timing bound. It is the direct encoding of "move in => move
// out".
//
// WHAT IS COUNTED. Only a real DEEP copy — the owning-handle branch of
// `_ev_duplicate` / `_ev_duplicate_ref` in EV_handles.hpp, the one that calls
// `clone()`. A value-class / primitive copy is not a deep copy and is not
// counted, so the number means "heap objects duplicated", not "bytes moved".
//
// OFF BY DEFAULT, AND ABSENT WHEN OFF. The increment is compiled only under
// `-DEV_COUNT_CLONES`; with the macro undefined the statement does not exist, so
// every ordinary build — `-prod` included — pays exactly nothing. Enable it per
// MODULE via `build_flags.compiler` in that module's manifest; that counts the
// code compiled INTO the module, its own template instances included.
//
// A kernel template's instance over kernel types (`Array[DataValue]`,
// `Dictionary[String, DataValue, …]`) is compiled into libENVZN, not into the
// module that asked for counting. So the kernel must count too: the Makefile
// builds every non-prod kernel with -DEV_COUNT_CLONES (`K_COUNT_CLONES`) and the
// prod kernel without it. A count read against a prod kernel misses every deep
// copy inside a kernel instance.
//
// The COUNTER itself is compiled into libENVZN.dylib unconditionally — it is one
// `int64_t`. That is deliberate: the accessor must link for every module whether
// or not counting is on, so `System->cloneCount()` always resolves and simply
// reads 0 when nothing incremented it. Only the increment is conditional.
//
// Written as C, matching EV_timer_native: the body lives in
// EV_clonecount_native.c, and this header is read two ways: by that file as C,
// and by ENVZN.hpp as C++. It has no external dependencies.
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

// The counter. Incremented directly (not through a call) by the guarded
// `++::ev_clone_counter` in EV_handles.hpp, so an enabled build adds one
// increment to a deep copy that was already allocating and memcpying.
extern int64_t ev_clone_counter;

// Does:    the number of deep copies counted since the last reset.
// When:    System.cloneCount, asserting a sequence made no deep copy.
// Expects: nothing.
// Returns: the count; 0 when counting is compiled out.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
int64_t ev_clone_count(void);

// Brackets one sequence: reset, push N, pop N, then ASSERT(cloneCount() == 0).
//
// Does:    sets the deep-copy count to zero.
// When:    System.resetCloneCount, before the sequence a test measures.
// Expects: nothing.
// Returns: nothing.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
void ev_clone_count_reset(void);

#ifdef __cplusplus
}
#endif
