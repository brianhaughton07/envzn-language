// EV_utf_native.h — C-ABI declarations for the UTF-8 decode and encode behind
// `UTFCodec.decodeUTF8` / `UTFCodec.fillUTF8` (UTFCodec.ev). The transcoding is
// the kernel's own engine, EV_utf_simd.c.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Written as C, and read two ways: by EV_utf_native.c as C and by ENVZN.hpp as
// C++. It declares standard integer types only, so a module that includes
// ENVZN.hpp never sees the engine's header (EV_utf_simd.h); only the .c does.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics. Each takes the WHOLE source
// array and a window [off, off + n), because a FOREIGN call passes the array, not
// a pointer into it; the window is checked here.
#ifndef EV_UTF_NATIVE_H
#define EV_UTF_NATIVE_H

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
#include <sys/types.h>
typedef char32_t ev_utf_char32_t;
extern "C" {
#else
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>
typedef uint_least32_t ev_utf_char32_t;
#endif

// Does:    decodes UTF-8 bytes src[off, off + n) into `dst` as code points.
// When:    turning C text or a byte buffer into a String's code points.
// Expects: src, srclen: the bytes. off, n: the window. dstcap >= n.
// Returns: the code-point count; 0 for an empty window; -1 refused.
// Frees:   nothing; `dst` is the caller's.
// Fails:   -1: a bad window, dstcap < n, or invalid UTF-8.
// Panics:  never.
ssize_t ev_utf8_to_utf32(const uint8_t* src, size_t srclen, int64_t off, int64_t n,
                         ev_utf_char32_t* dst, size_t dstcap);

// Does:    the UTF-8 byte length of code points src[off, off + n).
// When:    sizing the buffer before ev_utf32_to_utf8.
// Expects: src, srclen: the code points. off, n: the window. Scalars only.
// Returns: the byte count, or -1 for a bad window.
// Frees:   nothing.
// Fails:   -1 for a bad window; non-scalars are not checked.
// Panics:  never.
int64_t ev_utf8_length_from_utf32(const ev_utf_char32_t* src, size_t srclen, int64_t off, int64_t n);

// Does:    encodes code points src[off, off + n) into `dst` as UTF-8.
// When:    turning a String's code points into bytes (C text, a byte buffer).
// Expects: src, srclen: the code points. off, n: the window. dst: dstcap bytes.
// Returns: the byte count; 0 for an empty window; -1 refused. Not NUL-terminated;
//          bytes after the count, up to dstcap, may have been overwritten.
// Frees:   nothing; `dst` is the caller's.
// Fails:   -1: a bad window, `dst` too small, or a non-scalar code point;
//          `dst`'s contents are unspecified on -1.
// Panics:  never.
ssize_t ev_utf32_to_utf8(const ev_utf_char32_t* src, size_t srclen, int64_t off, int64_t n,
                         uint8_t* dst, size_t dstcap);

#ifdef __cplusplus
}
#endif

#endif // EV_UTF_NATIVE_H
