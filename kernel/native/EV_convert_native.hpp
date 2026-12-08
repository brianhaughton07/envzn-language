// EV_convert_native.hpp — declarations for the floating-point native shims
// backing the conversion hosts (NumberConverter / FloatConverter / ByteOrderCodec
// / FloatToDecimal): the handful of float operations with no pure-Envzn
// expression — decimal string → float (strtof/strtod), float ↔ raw IEEE-754 bits
// (memcpy reinterpret), and a host byte-order probe. Only primitives and
// `const char*` cross the boundary.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// The out-of-line bodies are in EV_convert_native.c. This header is read two
// ways: by that file as C, and by ENVZN.hpp as C++.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#pragma once

// `inline` in both languages: in C it is a C99 inline definition (the external
// one is emitted by EV_convert_native.c), in C++ an ordinary inline function. The
// bit reinterprets are defined here so a caller inlines them to a register move
// (out of line they measured about 15% of a float-to-bytes loop).
#define EV_CONVERT_INLINE inline

#ifdef __cplusplus
#include <cstdint>
extern "C" {
#else
#include <stdint.h>
#endif

// Decimal text to float is not here: FloatParse.ev does it in Envzn.

// float ↔ raw IEEE-754 bits (Envzn has no float↔int bit-reinterpret primitive).

// Does:    the raw IEEE-754 bits of a float32.
// When:    a float32's bytes (ByteOrderCodec, FloatFormat, FloatToDecimal).
// Expects: v: any float32, NaN included.
// Returns: its 32 bits, unchanged.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
EV_CONVERT_INLINE uint32_t ev_convert_f32_to_bits(float v) {
    uint32_t bits;
    __builtin_memcpy(&bits, &v, sizeof(bits));
    return bits;
}

// Does:    the raw IEEE-754 bits of a float64.
// When:    a float64's bytes (ByteOrderCodec, FloatFormat, FloatToDecimal).
// Expects: v: any float64, NaN included.
// Returns: its 64 bits, unchanged.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
EV_CONVERT_INLINE uint64_t ev_convert_f64_to_bits(double v) {
    uint64_t bits;
    __builtin_memcpy(&bits, &v, sizeof(bits));
    return bits;
}

/* See the .c for why this is C and what the caller owes.

   Does:    float32 to int32, rounding toward zero; unchecked.
   When:    NumericUtilities.truncateToInt32, after the caller validated the value.
   Expects: v: a finite value within int32's range.
   Returns: the truncated integer.
   Frees:   nothing.
   Fails:   never checks: NaN or out of range is undefined behaviour.
   Panics:  never. */
int32_t ev_convert_f32_to_i32(float v);

/* Does:    float64 to int32, rounding toward zero; unchecked.
   When:    NumericUtilities.truncateToInt32, after the caller validated the value.
   Expects: v: a finite value within int32's range.
   Returns: the truncated integer.
   Frees:   nothing.
   Fails:   never checks: NaN or out of range is undefined behaviour.
   Panics:  never. */
int32_t ev_convert_f64_to_i32(double v);

// Does:    the float32 whose IEEE-754 bits are `bits`.
// When:    a float32 from its bits (ByteOrderCodec, FloatParseResult).
// Expects: bits: any 32-bit pattern.
// Returns: the float, NaN patterns included.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
EV_CONVERT_INLINE float ev_convert_bits_to_f32(uint32_t bits) {
    float v;
    __builtin_memcpy(&v, &bits, sizeof(v));
    return v;
}

// Does:    the float64 whose IEEE-754 bits are `bits`.
// When:    a float64 from its bits (ByteOrderCodec, FloatParseResult).
// Expects: bits: any 64-bit pattern.
// Returns: the float, NaN patterns included.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
EV_CONVERT_INLINE double ev_convert_bits_to_f64(uint64_t bits) {
    double v;
    __builtin_memcpy(&v, &bits, sizeof(v));
    return v;
}

// Same-width integer reinterprets. In Envzn a same-width sign cross is an
// explicit conversion, never a silent one, but `NumericUtilities` cannot spell
// it: that class comes before `PrimitiveConversions` in the kernel's order, so
// `AS` and `INTO` are not available to it, and the lowest-level sign-cross
// primitive cannot be written in terms of the conversion registry built on top
// of it. These are that primitive, in C.

// Does:    reinterprets a uint32's bits as an int32 (two's complement).
// When:    a same-width sign cross the conversion registry cannot express.
// Expects: v: any uint32.
// Returns: the int32 with the same bits.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
EV_CONVERT_INLINE int32_t ev_convert_u32_to_i32(uint32_t v) {
    int32_t out;
    __builtin_memcpy(&out, &v, sizeof(out));
    return out;
}

// Does:    reinterprets a uint64's bits as an int64 (two's complement).
// When:    a same-width sign cross the conversion registry cannot express.
// Expects: v: any uint64.
// Returns: the int64 with the same bits.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
EV_CONVERT_INLINE int64_t ev_convert_u64_to_i64(uint64_t v) {
    int64_t out;
    __builtin_memcpy(&out, &v, sizeof(out));
    return out;
}

// Does:    reinterprets an int64's bits as a uint64.
// When:    a same-width sign cross the conversion registry cannot express.
// Expects: v: any int64.
// Returns: the uint64 with the same bits.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
EV_CONVERT_INLINE uint64_t ev_convert_i64_to_u64(int64_t v) {
    uint64_t out;
    __builtin_memcpy(&out, &v, sizeof(out));
    return out;
}

// Does:    whether this host stores integers little-endian.
// When:    Endianness.NATIVE (ByteOrderCodec.hostIsLittleEndian).
// Expects: nothing.
// Returns: 1 little-endian, 0 big-endian.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
int32_t ev_convert_host_is_little(void);

#ifdef __cplusplus
}
#endif
