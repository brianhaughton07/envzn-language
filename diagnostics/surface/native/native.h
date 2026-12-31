// native.h — foreignSurfaceSmoke native bridge (V1 Part E, FOREIGN BIND).
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Stub C functions backing the fs_* FOREIGN BIND declarations in
// I_D_reserved_cabi.ev. They exercise the marshalling shapes the emitter must
// lower; their behaviour is deliberately trivial. Plain C (converted from C++,
// 2026-10-20), so the C signature catalog checks each binding against it.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// char* — a String arg crosses as `const char *`.
int32_t      fs_echo_len(const char *s);
// LOAD — a caller-allocated `char8[]` out-param (the File::read shape): the
// callee fills `buf` with `n` bytes and returns the count. A `char8[]`
// crosses as `char *`, its C spelling (gh #412).
int32_t      fs_fill(char *buf, int32_t n);
// char** — a `String[]` return marshalled from a NULL-terminated `const char **`.
const char **fs_split(const char *s);
// Dictionary — a `Dictionary[String,String]` return marshalled from a
// NULL-terminated `const char **` of alternating key,value,key,value entries.
const char **fs_pairs(const char *s);
// gh #384 — the same two shapes, CALLEE-ALLOCATED: every string and the outer
// array come from malloc, and the binding frees them with `fs_counted_free`,
// which counts. `fs_freed_count` reads the count and resets it.
const char **fs_split_heap(const char *s);
const char **fs_pairs_heap(const char *s);
void         fs_counted_free(void *p);
int32_t      fs_freed_count(void);

#ifdef __cplusplus
}
#endif
