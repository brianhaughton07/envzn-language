// EV_convert_native.c — floating-point bitcast shims (see EV_convert_native.hpp).
// Written as C.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Only the IEEE-754 bit-pattern reinterprets and the unchecked float-to-int32
// truncations are here. Parsing decimal text into a float is done in Envzn
// (FloatParse.ev), which binds the reinterprets, as ByteOrderCodec does.

#include "EV_convert_native.hpp"

// The bit reinterprets are `inline` definitions in the header, so a caller
// compiles each to a register move instead of a call into this library. C99
// 6.7.4: the declarations below make this file supply the one external
// definition of each, so the symbols stay exported for a caller that does not
// include the header, or that takes their address.

#include <string.h>   // memcpy

/* The contract is in EV_convert_native.hpp. */
uint32_t ev_convert_f32_to_bits(float v);

/* The contract is in EV_convert_native.hpp. */
uint64_t ev_convert_f64_to_bits(double v);

/* Float -> int32, ROUND TOWARD ZERO. Backs NumericUtilities.truncateToInt32.
 *
 * It lives in C because the language has no total float->int spelling: `AS` is
 * fallible, `INTO` claims losslessness, and `TRUNCATE` is a bit chop, which
 * round-toward-zero is not. `NumericUtilities` also comes before
 * `PrimitiveConversions` in the kernel's order, so the AS/INTO registry is
 * unreachable from that file even where it would fit.
 *
 * Unchecked, matching the Envzn method's documented contract ("no NaN / range
 * check - the caller is responsible for validating the value first"). A value
 * outside int32 range, or a NaN, is undefined behaviour in C. It is named here
 * so that it is a property of a reviewed shim and not a surprise.
 *
 * The contract is in EV_convert_native.hpp.
 */
int32_t ev_convert_f32_to_i32(float v) {
    return (int32_t) v;
}

/* The contract is in EV_convert_native.hpp. */
int32_t ev_convert_f64_to_i32(double v) {
    return (int32_t) v;
}

/* The contract is in EV_convert_native.hpp. */
float ev_convert_bits_to_f32(uint32_t bits);

/* The contract is in EV_convert_native.hpp. */
double ev_convert_bits_to_f64(uint64_t bits);

/* The contract is in EV_convert_native.hpp. */
int32_t ev_convert_host_is_little(void) {
    uint16_t probe = 1;
    uint8_t  low;
    memcpy(&low, &probe, 1);   // inspect the low byte of a known 16-bit value
    return low == 1 ? 1 : 0;
}

// Same-width integer reinterprets (see the header). `memcpy` rather than a cast,
// so the result is fully defined in C11 too: an out-of-range unsigned->signed
// conversion is implementation-defined there, and two's complement only from
// C23. At -O it compiles to nothing.
//
// The contract is in EV_convert_native.hpp.
int32_t ev_convert_u32_to_i32(uint32_t v);

/* The contract is in EV_convert_native.hpp. */
int64_t ev_convert_u64_to_i64(uint64_t v);

/* The contract is in EV_convert_native.hpp. */
uint64_t ev_convert_i64_to_u64(int64_t v);
