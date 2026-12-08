// EV_utf_native.c — the UTF-8 decode and encode behind UTFCodec (see EV_utf_native.h).
// The kernel's own engine (EV_utf_simd.c) does the transcoding and validation;
// this file only applies the offset and checks the window, because a FOREIGN call
// passes the array, not a pointer into it.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT

#include "EV_utf_native.h"
#include "EV_utf_simd.h"

// Does:    whether the window [off, off + n) lies inside an array of `len` elements.
// When:    first, in every function here.
// Expects: len: the array's length. off, n: the window, as the caller passed them.
// Returns: 1 when it fits and neither number is negative; else 0.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
static int ev_utf_window_ok(size_t len, int64_t off, int64_t n) {
    return off >= 0 && n >= 0 && (uint64_t)off <= len && (uint64_t)n <= len - (uint64_t)off;
}

/* The contract is in EV_utf_native.h. */
ssize_t ev_utf8_to_utf32(const uint8_t* src, size_t srclen, int64_t off, int64_t n,
                         ev_utf_char32_t* dst, size_t dstcap) {
    if (!ev_utf_window_ok(srclen, off, n) || (uint64_t)n > dstcap) return -1;
    if (n == 0) return 0;
    return (ssize_t)ev_utf_simd_decode(src + off, (size_t)n, (uint32_t*)dst, dstcap);
}

/* The contract is in EV_utf_native.h. */
int64_t ev_utf8_length_from_utf32(const ev_utf_char32_t* src, size_t srclen, int64_t off, int64_t n) {
    if (!ev_utf_window_ok(srclen, off, n)) return -1;
    if (n == 0) return 0;
    return ev_utf_simd_utf8_length((const uint32_t*)src + off, (size_t)n);
}

/* The contract is in EV_utf_native.h. */
ssize_t ev_utf32_to_utf8(const ev_utf_char32_t* src, size_t srclen, int64_t off, int64_t n,
                         uint8_t* dst, size_t dstcap) {
    if (!ev_utf_window_ok(srclen, off, n)) return -1;
    if (n == 0) return 0;
    // The engine bounds every write by dstcap and refuses a surrogate or a value
    // past U+10FFFF, so no measuring pass is needed first.
    return (ssize_t)ev_utf_simd_encode((const uint32_t*)src + off, (size_t)n, dst, dstcap);
}
