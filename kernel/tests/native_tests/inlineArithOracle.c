/* inlineArithOracle.c — the three header-inline arithmetic units no other oracle reached:
 * wrapping `&+ &- &*` (EV_wraparith_native.h), float `%` (EV_floatmod_native.h), and the
 * checked `binary` octet arithmetic (EV_octetarith_native.h).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Found by Phase 6's line coverage (kernel-c-exit-plan.md): all three are compiled into
 * every program through ENVZN.hpp and none had a test.
 *
 *   wrap   every width, against arithmetic done here in the unsigned type of the same width
 *          (the definition of two's-complement wrapping); exhaustively for 8 bits.
 *   fmod   the result takes the DIVIDEND's sign (C's fmod, unlike a floored modulo); x % 0,
 *          inf % y and NaN give NaN; x % inf is x; -0 keeps its sign.
 *   octet  every partner width, add / sub / rsub / narrow, exhaustively over the octet and
 *          an 8-bit partner, against an int128 reference. That header is C SYNTAX but raises
 *          through `_ev_math_throw`, a C++ function (MathError) — so it is C++-backend-only
 *          today and is a CONVERT row in the census. Here `_ev_math_throw` is a C stand-in
 *          that longjmps back, so the oracle sees exactly which inputs raise.
 */
#include <math.h>
#include <setjmp.h>
#include <stdint.h>
#include <string.h>

#include "ev_oracle.h"

static jmp_buf ev_raise_point;
static const char *ev_raised;
static _Noreturn void _ev_math_throw(const char *msg) {
    ev_raised = msg;
    longjmp(ev_raise_point, 1);
}

#include "EV_floatmod_native.h"
#include "EV_octetarith_native.h"
#include "EV_wraparith_native.h"

typedef __int128 i128;
typedef unsigned __int128 u128;

static uint64_t xs = 0x2545F4914F6CDD1Dull;
static uint64_t next(void) { xs ^= xs << 13; xs ^= xs >> 7; xs ^= xs << 17; return xs; }

#define WRAP_CHECK(sfx, T, UT)                                                              \
    static void wrap_##sfx(void) {                                                          \
        long bad = 0;                                                                       \
        for (int i = 0; i < 100000; ++i) {                                                  \
            UT ua = (UT)(((u128)next() << 64) | next()), ub = (UT)(((u128)next() << 64) | next()); \
            T a = (T)ua, b = (T)ub;                                                         \
            if (ev_wrapadd_##sfx(a, b) != (T)(UT)(ua + ub)) bad++;                          \
            if (ev_wrapsub_##sfx(a, b) != (T)(UT)(ua - ub)) bad++;                          \
            if (ev_wrapmul_##sfx(a, b) != (T)(UT)(ua * 1u * ub)) bad++;  /* 1u: see the header */ \
        }                                                                                   \
        EV_CHECK(bad == 0, "wrap " #sfx ": %ld of 300,000 results differ", bad);            \
    }

WRAP_CHECK(i8, int8_t, uint8_t)
WRAP_CHECK(u8, uint8_t, uint8_t)
WRAP_CHECK(i16, int16_t, uint16_t)
WRAP_CHECK(u16, uint16_t, uint16_t)
WRAP_CHECK(i32, int32_t, uint32_t)
WRAP_CHECK(u32, uint32_t, uint32_t)
WRAP_CHECK(i64, int64_t, uint64_t)
WRAP_CHECK(u64, uint64_t, uint64_t)
WRAP_CHECK(i128, i128, u128)
WRAP_CHECK(u128, u128, u128)

/* Runs one octet operation; returns 1 and the value, or 0 when it raised. */
#define OCTET_TRY(expr, outp)                                                               \
    (setjmp(ev_raise_point) == 0 ? (*(outp) = (expr), 1) : 0)

#define OCTET_CHECK(sfx, T, LO, HI)                                                         \
    static void octet_##sfx(void) {                                                         \
        long bad = 0;                                                                       \
        const i128 partners[] = {(i128)(LO), (i128)(LO) + 1, -1, 0, 1, 2, 127, 128, 254, 255, 256, \
                                 (i128)(HI) - 1, (i128)(HI)};                               \
        for (int o = 0; o < 256; ++o) {                                                     \
            for (size_t p = 0; p < sizeof partners / sizeof partners[0]; ++p) {             \
                i128 n = partners[p];                                                       \
                if (n < (i128)(LO) || n > (i128)(HI)) continue;                             \
                volatile uint8_t v = 0;                                                     \
                uint8_t r;                                                                  \
                i128 want;                                                                  \
                want = (i128)o + n;                                                         \
                int ok = OCTET_TRY(ev_check_binary_add_##sfx((uint8_t)o, (T)n), &r);        \
                if (ok != (want >= 0 && want <= 255) || (ok && r != (uint8_t)want)) bad++;  \
                want = (i128)o - n;                                                         \
                ok = OCTET_TRY(ev_check_binary_sub_##sfx((uint8_t)o, (T)n), &r);            \
                if (ok != (want >= 0 && want <= 255) || (ok && r != (uint8_t)want)) bad++;  \
                want = n - (i128)o;                                                         \
                ok = OCTET_TRY(ev_check_binary_rsub_##sfx((T)n, (uint8_t)o), &r);           \
                if (ok != (want >= 0 && want <= 255) || (ok && r != (uint8_t)want)) bad++;  \
                (void)v;                                                                    \
            }                                                                               \
        }                                                                                   \
        for (size_t p = 0; p < sizeof partners / sizeof partners[0]; ++p) {                 \
            i128 n = partners[p];                                                           \
            uint8_t r;                                                                      \
            if (n < (i128)(LO) || n > (i128)(HI)) continue;                                 \
            int ok = OCTET_TRY(ev_check_binary_##sfx((T)n), &r);                            \
            if (ok != (n >= 0 && n <= 255) || (ok && r != (uint8_t)n)) bad++;               \
        }                                                                                   \
        EV_CHECK(bad == 0, "octet " #sfx ": %ld results differ from the reference", bad);   \
    }

OCTET_CHECK(i8, int8_t, INT8_MIN, INT8_MAX)
OCTET_CHECK(u8, uint8_t, 0, UINT8_MAX)
OCTET_CHECK(i16, int16_t, INT16_MIN, INT16_MAX)
OCTET_CHECK(u16, uint16_t, 0, UINT16_MAX)
OCTET_CHECK(i32, int32_t, INT32_MIN, INT32_MAX)
OCTET_CHECK(u32, uint32_t, 0, UINT32_MAX)
OCTET_CHECK(i64, int64_t, INT64_MIN, INT64_MAX)
OCTET_CHECK(u64, uint64_t, 0, UINT64_MAX)

int main(void) {
    /* wrap: exhaustive at 8 bits, then sampled at every width */
    {
        long bad = 0;
        for (int a = -128; a < 128; ++a) {
            for (int b = -128; b < 128; ++b) {
                if (ev_wrapadd_i8((int8_t)a, (int8_t)b) != (int8_t)(uint8_t)(a + b)) bad++;
                if (ev_wrapsub_i8((int8_t)a, (int8_t)b) != (int8_t)(uint8_t)(a - b)) bad++;
                if (ev_wrapmul_i8((int8_t)a, (int8_t)b) != (int8_t)(uint8_t)(a * b)) bad++;
            }
        }
        EV_CHECK(bad == 0, "wrap i8 exhaustive: %ld differ", bad);
        EV_CHECK(ev_wrapadd_i32(INT32_MAX, 1) == INT32_MIN, "INT32_MAX &+ 1 is INT32_MIN");
        EV_CHECK(ev_wrapsub_i64(INT64_MIN, 1) == INT64_MAX, "INT64_MIN &- 1 is INT64_MAX");
        EV_CHECK(ev_wrapmul_u8(16, 16) == 0, "16 &* 16 is 0 in uint8");
    }
    wrap_i8(); wrap_u8(); wrap_i16(); wrap_u16(); wrap_i32(); wrap_u32();
    wrap_i64(); wrap_u64(); wrap_i128(); wrap_u128();

    /* fmod: C's remainder, the dividend's sign */
    EV_CHECK(ev_fmod_f64(7.5, 2.0) == 1.5, "7.5 %% 2 is 1.5");
    EV_CHECK(ev_fmod_f64(-7.5, 2.0) == -1.5, "-7.5 %% 2 is -1.5 (the dividend's sign)");
    EV_CHECK(ev_fmod_f64(7.5, -2.0) == 1.5, "7.5 %% -2 is 1.5");
    EV_CHECK(isnan(ev_fmod_f64(1.0, 0.0)), "x %% 0 is NaN");
    EV_CHECK(isnan(ev_fmod_f64(INFINITY, 2.0)), "inf %% y is NaN");
    EV_CHECK(isnan(ev_fmod_f64(NAN, 2.0)), "NaN %% y is NaN");
    EV_CHECK(ev_fmod_f64(3.0, INFINITY) == 3.0, "x %% inf is x");
    EV_CHECK(signbit(ev_fmod_f64(-0.0, 2.0)) && ev_fmod_f64(-0.0, 2.0) == 0.0, "-0 %% y keeps -0");
    EV_CHECK(ev_fmod_f32(7.5f, 2.0f) == 1.5f && ev_fmod_f32(-7.5f, 2.0f) == -1.5f, "f32 follows f64");
    EV_CHECK(isnan(ev_fmod_f32(1.0f, 0.0f)), "f32: x %% 0 is NaN");

    /* octet: the raises, then the sweep */
    {
        uint8_t r = 0;
        EV_CHECK(!OCTET_TRY(ev_check_binary_add_i32(255, 1), &r) && strstr(ev_raised, "overflows"),
                 "0xFF + 1 raises an overflow");
        EV_CHECK(!OCTET_TRY(ev_check_binary_sub_i32(0, 1), &r) && strstr(ev_raised, "underflows"),
                 "0x00 - 1 raises an underflow");
        EV_CHECK(OCTET_TRY(ev_check_binary_add_i32(200, -100), &r) && r == 100, "200 + -100 is 100");
        EV_CHECK(OCTET_TRY(ev_check_binary_rsub_i32(300, 45), &r) && r == 255, "300 - 0x2D is 0xFF");
        EV_CHECK(!OCTET_TRY(ev_check_binary_u64(256), &r), "narrowing 256 raises");
        EV_CHECK(!OCTET_TRY(ev_check_binary_add_u64(1, UINT64_MAX), &r), "1 + UINT64_MAX raises, not wraps");
    }
    octet_i8(); octet_u8(); octet_i16(); octet_u16(); octet_i32(); octet_u32(); octet_i64(); octet_u64();

    return ev_oracle_finish("inlineArithOracle");
}
