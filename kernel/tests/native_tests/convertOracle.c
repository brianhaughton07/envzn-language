/* convertOracle.c — the C oracle for the float/integer reinterpret floor (EV_convert_native.c).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * The bit reinterprets are `inline` in EV_convert_native.hpp and given their one
 * external definition by the .c; both forms are what a caller gets, so this calls
 * them as any C caller would. Pinned:
 *   - bits -> float -> bits is the identity for every IEEE class that matters to
 *     ByteOrderCodec and FloatParse: both zeros, the subnormal extremes, the smallest
 *     normal, the largest finite, both infinities, a quiet NaN with a payload, and a
 *     SIGNALLING NaN (f32 0x7F800001, f64 0x7FF0000000000001). The last is the one a
 *     float-register round trip could quiet; the shim's memcpy must carry it intact.
 *   - float -> bits agrees with the IEEE encoding of 1.0 at both widths.
 *   - ev_convert_f{32,64}_to_i32 round toward zero — ONLY for in-range inputs. The .c
 *     documents an out-of-range or NaN input as undefined behaviour the caller must
 *     rule out, so this oracle never calls it with one.
 *   - the same-width integer reinterprets at 0, 1, MAX, the sign-bit value, all-ones.
 *   - ev_convert_host_is_little agrees with a union probe (and is 1 on arm64).
 */
#include "ev_oracle.h"
#include "EV_convert_native.hpp"

#include <stdint.h>

static const uint32_t f32_cases[] = {
    0x00000000u, /* +0 */
    0x80000000u, /* -0 */
    0x00000001u, /* smallest subnormal */
    0x007FFFFFu, /* largest subnormal */
    0x00800000u, /* smallest normal */
    0x7F7FFFFFu, /* max finite */
    0x7F800000u, /* +inf */
    0xFF800000u, /* -inf */
    0x7FC01234u, /* quiet NaN, payload 0x1234 */
    0x7F800001u, /* signalling NaN */
};

static const uint64_t f64_cases[] = {
    0x0000000000000000ull, /* +0 */
    0x8000000000000000ull, /* -0 */
    0x0000000000000001ull, /* smallest subnormal */
    0x000FFFFFFFFFFFFFull, /* largest subnormal */
    0x0010000000000000ull, /* smallest normal */
    0x7FEFFFFFFFFFFFFFull, /* max finite */
    0x7FF0000000000000ull, /* +inf */
    0xFFF0000000000000ull, /* -inf */
    0x7FF8000000012345ull, /* quiet NaN, payload 0x12345 */
    0x7FF0000000000001ull, /* signalling NaN */
};

#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

int main(void)
{
    for (unsigned i = 0; i < COUNT(f32_cases); i++) {
        volatile uint32_t in = f32_cases[i];
        float f = ev_convert_bits_to_f32(in);
        uint32_t out = ev_convert_f32_to_bits(f);
        EV_CHECK(out == f32_cases[i], "f32 bits 0x%08X round-tripped to 0x%08X", f32_cases[i], out);
    }
    for (unsigned i = 0; i < COUNT(f64_cases); i++) {
        volatile uint64_t in = f64_cases[i];
        double d = ev_convert_bits_to_f64(in);
        uint64_t out = ev_convert_f64_to_bits(d);
        EV_CHECK(out == f64_cases[i], "f64 bits 0x%016llX round-tripped to 0x%016llX",
                 (unsigned long long)f64_cases[i], (unsigned long long)out);
    }

    volatile float one_f = 1.0f;
    volatile double one_d = 1.0;
    EV_CHECK(ev_convert_f32_to_bits(one_f) == 0x3F800000u, "1.0f encodes as 0x3F800000");
    EV_CHECK(ev_convert_f64_to_bits(one_d) == 0x3FF0000000000000ull, "1.0 encodes as 0x3FF0000000000000");

    /* Round toward zero, in range only. */
    static const struct { float in; int32_t want; } f32i[] = {
        {0.0f, 0}, {-0.0f, 0}, {2.9f, 2}, {-2.9f, -2}, {0.5f, 0},
        {2147483520.0f, 2147483520}, {-2147483648.0f, INT32_MIN},
    };
    for (unsigned i = 0; i < COUNT(f32i); i++) {
        volatile float v = f32i[i].in;
        int32_t got = ev_convert_f32_to_i32(v);
        EV_CHECK(got == f32i[i].want, "f32_to_i32(%a) = %d, want %d", (double)f32i[i].in, got, f32i[i].want);
    }
    static const struct { double in; int32_t want; } f64i[] = {
        {0.0, 0}, {-0.0, 0}, {2.9, 2}, {-2.9, -2}, {0.5, 0},
        {2147483647.0, INT32_MAX}, {-2147483648.0, INT32_MIN},
    };
    for (unsigned i = 0; i < COUNT(f64i); i++) {
        volatile double v = f64i[i].in;
        int32_t got = ev_convert_f64_to_i32(v);
        EV_CHECK(got == f64i[i].want, "f64_to_i32(%a) = %d, want %d", f64i[i].in, got, f64i[i].want);
    }

    /* Same-width integer reinterprets. */
    EV_CHECK(ev_convert_u32_to_i32(0u) == 0, "u32_to_i32(0)");
    EV_CHECK(ev_convert_u32_to_i32(1u) == 1, "u32_to_i32(1)");
    EV_CHECK(ev_convert_u32_to_i32(0x7FFFFFFFu) == INT32_MAX, "u32_to_i32(INT32_MAX)");
    EV_CHECK(ev_convert_u32_to_i32(0x80000000u) == INT32_MIN, "u32_to_i32(sign bit) == INT32_MIN");
    EV_CHECK(ev_convert_u32_to_i32(0xFFFFFFFFu) == -1, "u32_to_i32(all ones) == -1");

    EV_CHECK(ev_convert_u64_to_i64(0u) == 0, "u64_to_i64(0)");
    EV_CHECK(ev_convert_u64_to_i64(1u) == 1, "u64_to_i64(1)");
    EV_CHECK(ev_convert_u64_to_i64(0x7FFFFFFFFFFFFFFFull) == INT64_MAX, "u64_to_i64(INT64_MAX)");
    EV_CHECK(ev_convert_u64_to_i64(0x8000000000000000ull) == INT64_MIN, "u64_to_i64(sign bit) == INT64_MIN");
    EV_CHECK(ev_convert_u64_to_i64(UINT64_MAX) == -1, "u64_to_i64(all ones) == -1");

    EV_CHECK(ev_convert_i64_to_u64(0) == 0u, "i64_to_u64(0)");
    EV_CHECK(ev_convert_i64_to_u64(1) == 1u, "i64_to_u64(1)");
    EV_CHECK(ev_convert_i64_to_u64(INT64_MAX) == 0x7FFFFFFFFFFFFFFFull, "i64_to_u64(INT64_MAX)");
    EV_CHECK(ev_convert_i64_to_u64(INT64_MIN) == 0x8000000000000000ull, "i64_to_u64(INT64_MIN) == sign bit");
    EV_CHECK(ev_convert_i64_to_u64(-1) == UINT64_MAX, "i64_to_u64(-1) == all ones");

    union { uint32_t word; uint8_t bytes[4]; } probe = {.word = 1u};
    int32_t little = probe.bytes[0] == 1 ? 1 : 0;
    EV_CHECK(ev_convert_host_is_little() == little, "host_is_little agrees with a union probe");
#if defined(__aarch64__) || defined(__arm64__)
    EV_CHECK(ev_convert_host_is_little() == 1, "host_is_little is 1 on arm64");
#endif

    return ev_oracle_finish("convertOracle");
}
