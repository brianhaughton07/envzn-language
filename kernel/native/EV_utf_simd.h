// EV_utf_simd.h — the kernel's own UTF-8 <-> UTF-32 engine (EV_utf_simd.c).
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// The engine under EV_utf_native.c (the window layer behind UTFCodec.ev) and
// EV_cstr.c. It replaced a vendored C++ library (2026-12-01); the design is
// docs/specifications-drafted/kernel-utf-codec-design.md. ENVZN.hpp never
// includes this header: only those two natives and the native oracles do.
//
// Each function takes a pointer to the first element of its window and a count,
// never the whole array: the window has already been checked by the caller. None
// of them reads outside [src, src + n) or writes outside [dst, dst + dstcap).
// Validity follows RFC 3629 and Unicode table 3-7: no overlong forms, no
// surrogates (U+D800..U+DFFF), nothing past U+10FFFF.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#ifndef EV_UTF_SIMD_H
#define EV_UTF_SIMD_H

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
extern "C" {
#else
#include <stddef.h>
#include <stdint.h>
#endif

// Does:    validates n UTF-8 bytes and decodes them into code points.
// When:    behind ev_utf8_to_utf32, after its window check.
// Expects: src: n readable bytes. dst: dstcap writable code points; dstcap >= n.
// Returns: the code points written (0 for n == 0), or -1.
// Frees:   nothing; dst is the caller's.
// Fails:   -1: invalid UTF-8, or dstcap < n. dst's contents are unspecified on -1.
// Panics:  never.
int64_t ev_utf_simd_decode(const uint8_t* src, size_t n, uint32_t* dst, size_t dstcap);

// Does:    validates n code points and encodes them as UTF-8.
// When:    behind ev_utf32_to_utf8; ev_utf32_to_cstr when the text is not all ASCII.
// Expects: src: n readable values. dst: dstcap writable bytes.
// Returns: the bytes written (0 for n == 0), or -1. Bytes after the count, up
//          to dstcap, may have been overwritten.
// Frees:   nothing; dst is the caller's.
// Fails:   -1: a surrogate, a value past U+10FFFF, or dst too small. Never writes
//          past dstcap; dst's contents are unspecified on -1.
// Panics:  never.
int64_t ev_utf_simd_encode(const uint32_t* src, size_t n, uint8_t* dst, size_t dstcap);

// Does:    the UTF-8 byte length of n values, by range: 1 below 0x80, 2 below
//          0x800, 3 below 0x10000, else 4.
// When:    behind ev_utf8_length_from_utf32, sizing a buffer before an encode.
// Expects: src: n readable values.
// Returns: the byte count (0 for n == 0).
// Frees:   nothing.
// Fails:   never. Non-scalars are not checked: a surrogate counts 3, a value past
//          U+10FFFF counts 4, as the codec before it counted them.
// Panics:  never.
int64_t ev_utf_simd_utf8_length(const uint32_t* src, size_t n);

// Does:    the same length as ev_utf_simd_utf8_length, and whether every value is
//          below 0x80.
// When:    sizing a C string in ev_utf32_to_cstr, to choose the narrowing copy.
// Expects: src: n readable values. all_ascii: not NULL.
// Returns: the byte count; *all_ascii = 1 when every value is below 0x80 (and for
//          n == 0), else 0.
// Frees:   nothing.
// Fails:   never; non-scalars are counted as ev_utf_simd_utf8_length counts them.
// Panics:  never.
int64_t ev_utf_simd_utf8_length_ascii(const uint32_t* src, size_t n, int* all_ascii);

// Does:    copies n values below 0x80 to n bytes.
// When:    after ev_utf_simd_utf8_length_ascii reported all ASCII.
// Expects: src: n readable values, each below 0x80. dst: dstcap writable bytes.
// Returns: n, or -1.
// Frees:   nothing; dst is the caller's.
// Fails:   -1: dstcap < n, or a value at or above 0x80 (checked, never trusted).
//          Never writes past dstcap; dst's contents are unspecified on -1.
// Panics:  never.
int64_t ev_utf_simd_narrow_ascii(const uint32_t* src, size_t n, uint8_t* dst, size_t dstcap);

#ifdef __cplusplus
}
#endif

#endif // EV_UTF_SIMD_H
