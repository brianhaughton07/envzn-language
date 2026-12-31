// EV_bytescan.h — the first byte in, or not in, a small set (EV_bytescan.c).
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// The kernel's byte search: find the end of a run of uninteresting bytes, 16 bytes
// per step where the target has vector lanes (json-codec-design.md §2.1). It knows
// no format. It backs ByteBufferView.find_first_of / find_first_not_of
// (ByteBufferView.ev) and Json's ByteScanner (skipIn, scanTo).
//
// A PUBLISHED CONTRACT BETWEEN THE KERNEL AND JSON. Json binds these two functions
// directly, with its own FOREIGN BIND in Json/src/ByteScanner.ev, against this
// header as staged into lib/. So neither function is renamed, and neither
// signature or result changes, without changing Json in the same commit, exactly
// as a kernel class's public surface would not be.
//
// Written as C, and read two ways: by EV_bytescan.c as C and by ENVZN.hpp (and
// Json's emitted code) as C++. It declares standard integer types only.
//
// Each function takes the WHOLE source array and a window [start, n), because a
// FOREIGN call passes the array's base pointer, not a pointer into it; the index
// it returns is absolute, from src. The window is checked in Envzn, before the
// call: C does not check it again.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#ifndef EV_BYTESCAN_H
#define EV_BYTESCAN_H

#ifdef __cplusplus
#include <cstdint>
extern "C" {
#else
#include <stdint.h>
#endif

// Does:    the first byte in src[start, n) that is one of the k bytes of set, or
//          (when below is not 0) is below below, read unsigned.
// When:    ByteBufferView.find_first_of (below 0); ByteScanner.scanTo (a JSON
//          string's run: set `"` and `\`, below 0x20).
// Expects: 0 <= start, and n <= the readable length of src (checked by the
//          caller; start >= n is allowed and finds nothing). set: k readable
//          bytes (any order, repeats allowed); may be NULL when k is 0. k >= 0.
// Returns: the absolute index of that byte, in [start, n); n when there is none.
// Frees:   nothing.
// Fails:   never; "none" is the result n.
// Panics:  never.
int64_t ev_bytescan_first_in(const uint8_t* src, int64_t start, int64_t n,
                             const uint8_t* set, int64_t k, uint8_t below);

// Does:    the first byte in src[start, n) that is NOT one of the k bytes of set.
// When:    ByteBufferView.find_first_not_of; ByteScanner.skipIn (past a run of
//          JSON whitespace).
// Expects: 0 <= start, and n <= the readable length of src (checked by the
//          caller; start >= n is allowed and finds nothing). set: k readable
//          bytes (any order, repeats allowed); may be NULL when k is 0. k >= 0.
// Returns: the absolute index of that byte, in [start, n); n when every byte is
//          in the set (start when start < n and k is 0).
// Frees:   nothing.
// Fails:   never; "none" is the result n.
// Panics:  never.
int64_t ev_bytescan_first_not_in(const uint8_t* src, int64_t start, int64_t n,
                                 const uint8_t* set, int64_t k);

#ifdef __cplusplus
}
#endif

#endif // EV_BYTESCAN_H
