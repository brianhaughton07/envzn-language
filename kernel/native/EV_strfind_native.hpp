// EV_strfind_native.hpp — declarations for the scalar substring-search
// accelerator behind `StringView.find` (`ev_str_find32`) and `DynamicByteBuffer`
// in-place search (`ev_str_find8`). It is a performance fast path, not a
// correctness dependency: the Envzn search (anchor checks plus a Horspool skip)
// is a complete implementation and calls this only above a tuned length
// threshold. Both functions return the same answer as the Envzn path for any
// needle; the index is relative to the view's `start`, and -1 means not found.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// The bodies are in EV_strfind_native.c. This header is read two ways: by that
// file as C, and by ENVZN.hpp as C++. The element types are char32_t and char8_t
// because those are the types the emitted `::ev_str_find*` calls pass: a
// `char32[]` or `char8[]` reaches C as a char32_t* or char8_t*.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#pragma once

#ifdef __cplusplus
#include <cstdint>
extern "C" {
#else
#include <stdint.h>
// Not <uchar.h>: macOS ships none for C, and even where it exists (glibc) it is
// C11 and so defines char32_t but not char8_t, which is C23. In C++ the two are
// builtins with fixed underlying types (char32_t is uint_least32_t, char8_t is
// unsigned char), so aliasing them to those types gives the extern "C"
// declarations below the same ABI under either language, on every platform.
typedef uint_least32_t char32_t;
typedef unsigned char  char8_t;
#endif

// Widths are int64_t. These are offsets and lengths into arrays whose `.length`
// is int64, and this code indexes a buffer with them, so a narrower parameter
// would turn a silent narrowing into an out-of-bounds read.

// Does:    the first index of `needle` in src[start, start + hlen) (Horspool).
// When:    StringView.find, above the tuned length threshold.
// Expects: src: the backing array. start, hlen: the window. needle, nlen.
// Returns: the index within the window; 0 for an empty needle; -1 not found.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
int64_t ev_str_find32(const char32_t* src, int64_t start, int64_t hlen,
                      const char32_t* needle, int64_t nlen);

// The byte sibling, which lets a DynamicByteBuffer search its backing in place.
// Bytes are always in [0,256), so the Horspool skip table is unconditionally sound.
//
// `uint8_t`, not `char8_t`: the byte family's storage is `binary[]`, whose
// elements are uint8_t. In C the two spellings are the same `unsigned char`, but
// in C++ `char8_t` is a distinct type, so the pointer type here has to name the
// one the caller actually holds.
//
// Does:    the first index of `needle` in bytes src[start, start + hlen) (Horspool).
// When:    DynamicByteBuffer's in-place search, above the length threshold.
// Expects: src: the backing bytes. start, hlen: the window. needle, nlen.
// Returns: the index within the window; 0 for an empty needle; -1 not found.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
int64_t ev_str_find8(const uint8_t* src, int64_t start, int64_t hlen,
                     const uint8_t* needle, int64_t nlen);

#ifdef __cplusplus
}
#endif
