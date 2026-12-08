/* octetOracle.c — checked `binary` arithmetic in C (EV_octet_native.c) against the C++
 * original (EV_octetarith_native.h), input for input.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * The original is C syntax that raises through `_ev_math_throw`, a C++ function. Here that
 * is a C stand-in which records the message and longjmps back, so the ORIGINAL's own text is
 * compiled and run beside the new C. For every partner width, add / sub / rsub / narrow must
 * agree on the value, on whether it raises, and on WHICH message: EV_OCTET_OVERFLOW exactly
 * where the original says "overflows", EV_OCTET_UNDERFLOW exactly where it says
 * "underflows". Inputs: every octet 0..255 against every partner edge value of the width,
 * exhaustively against every 8-bit partner and every 61st 16-bit one, then 50,000 random
 * pairs per width.
 *
 * The C functions are declared here, not taken from EV_octet_native.h, whose C99 inline
 * bodies would be compiled into this file instead of the exported definitions under test.
 */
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
#include "EV_octetarith_native.h"

#define EV_OCTET_OK 0
#define EV_OCTET_OVERFLOW 1
#define EV_OCTET_UNDERFLOW 2

typedef __int128 i128;
typedef unsigned __int128 u128;

static uint64_t xs = 0xBB67AE8584CAA73Bull;
static uint64_t next(void) { xs ^= xs << 13; xs ^= xs >> 7; xs ^= xs << 17; return xs; }

/* The original's verdict as a status: 0 with the value, or the message's kind. */
#define ORIG(expr, outp)                                                                       \
    (setjmp(ev_raise_point) == 0 ? (*(outp) = (expr), EV_OCTET_OK)                             \
                                 : (strstr(ev_raised, "overflows") ? EV_OCTET_OVERFLOW : EV_OCTET_UNDERFLOW))

#define OCTET_WIDTH(sfx, T, LO, HI)                                                            \
    int ev_octet_add_##sfx(uint8_t, T, uint8_t *);                                             \
    int ev_octet_sub_##sfx(uint8_t, T, uint8_t *);                                             \
    int ev_octet_rsub_##sfx(T, uint8_t, uint8_t *);                                            \
    int ev_octet_from_##sfx(T, uint8_t *);                                                     \
    static long one_##sfx(uint8_t o, T n) {                                                    \
        long bad = 0;                                                                          \
        uint8_t a = 0x5A, b = 0x5A;                                                            \
        int sa, sb;                                                                            \
        sa = ORIG(ev_check_binary_add_##sfx(o, n), &a);                                        \
        sb = ev_octet_add_##sfx(o, n, &b);                                                     \
        if (sa != sb || (sa == EV_OCTET_OK && a != b) || (sb != EV_OCTET_OK && b != 0x5A)) bad++; \
        a = b = 0x5A;                                                                          \
        sa = ORIG(ev_check_binary_sub_##sfx(o, n), &a);                                        \
        sb = ev_octet_sub_##sfx(o, n, &b);                                                     \
        if (sa != sb || (sa == EV_OCTET_OK && a != b) || (sb != EV_OCTET_OK && b != 0x5A)) bad++; \
        a = b = 0x5A;                                                                          \
        sa = ORIG(ev_check_binary_rsub_##sfx(n, o), &a);                                       \
        sb = ev_octet_rsub_##sfx(n, o, &b);                                                    \
        if (sa != sb || (sa == EV_OCTET_OK && a != b) || (sb != EV_OCTET_OK && b != 0x5A)) bad++; \
        a = b = 0x5A;                                                                          \
        sa = ORIG(ev_check_binary_##sfx(n), &a);                                               \
        sb = ev_octet_from_##sfx(n, &b);                                                       \
        if (sa != sb || (sa == EV_OCTET_OK && a != b) || (sb != EV_OCTET_OK && b != 0x5A)) bad++; \
        return bad;                                                                            \
    }                                                                                          \
    static void sweep_##sfx(void) {                                                            \
        long bad = 0, cases = 0;                                                               \
        const i128 edge[] = {(i128)(LO), (i128)(LO) + 1, -256, -255, -1, 0, 1, 127, 128, 254,  \
                             255, 256, 257, (i128)(HI) - 255, (i128)(HI) - 1, (i128)(HI)};      \
        for (int o = 0; o < 256; ++o) {                                                        \
            for (size_t e = 0; e < sizeof edge / sizeof edge[0]; ++e, ++cases) {               \
                if (edge[e] < (i128)(LO) || edge[e] > (i128)(HI)) continue;                     \
                bad += one_##sfx((uint8_t)o, (T)edge[e]);                                      \
            }                                                                                  \
            /* every 8-bit partner; every 61st 16-bit one (61 is coprime with 256, so the      \
               stride walks every residue the octet bounds care about) */                      \
            if (sizeof(T) <= 2)                                                                \
                for (i128 n = (i128)(LO); n <= (i128)(HI); n += sizeof(T) == 1 ? 1 : 61, ++cases) \
                    bad += one_##sfx((uint8_t)o, (T)n);                                        \
        }                                                                                      \
        for (int t = 0; t < 50000; ++t, ++cases) {                                             \
            T n = (T)(((u128)next() << 64 | next()) >> (next() % 128));                        \
            if (next() & 1) n = (T)(0 - (u128)n);                                              \
            bad += one_##sfx((uint8_t)next(), n);                                              \
        }                                                                                      \
        EV_CHECK(bad == 0, "octet " #sfx ": %ld disagreements in %ld cases", bad, cases);      \
        EV_OBSERVE("octet." #sfx, "%ld", bad);                                                 \
    }

#define I128_MAX ((i128)(((u128)1 << 127) - 1))
OCTET_WIDTH(i8, int8_t, INT8_MIN, INT8_MAX)
OCTET_WIDTH(u8, uint8_t, 0, UINT8_MAX)
OCTET_WIDTH(i16, int16_t, INT16_MIN, INT16_MAX)
OCTET_WIDTH(u16, uint16_t, 0, UINT16_MAX)
OCTET_WIDTH(i32, int32_t, INT32_MIN, INT32_MAX)
OCTET_WIDTH(u32, uint32_t, 0, UINT32_MAX)
OCTET_WIDTH(i64, int64_t, INT64_MIN, INT64_MAX)
OCTET_WIDTH(u64, uint64_t, 0, UINT64_MAX)
OCTET_WIDTH(i128, i128, -I128_MAX - 1, I128_MAX)
OCTET_WIDTH(u128, u128, 0, ((u128)0 - 1))

int main(void) {
    sweep_i8(); sweep_u8(); sweep_i16(); sweep_u16(); sweep_i32();
    sweep_u32(); sweep_i64(); sweep_u64(); sweep_i128(); sweep_u128();
    {
        uint8_t r = 0;
        EV_CHECK(ev_octet_add_i32(0xFF, 1, &r) == EV_OCTET_OVERFLOW, "0xFF + 1 overflows");
        EV_CHECK(ev_octet_add_i32(0x00, -1, &r) == EV_OCTET_UNDERFLOW, "0x00 + -1 underflows (the bound crossed, not the operator)");
        EV_CHECK(ev_octet_sub_u64(0x10, 0x11, &r) == EV_OCTET_UNDERFLOW, "0x10 - 0x11 underflows");
        EV_CHECK(ev_octet_rsub_i16(300, 0x2D, &r) == EV_OCTET_OK && r == 0xFF, "300 - 0x2D is 0xFF");
        EV_CHECK(ev_octet_from_u128((u128)256, &r) == EV_OCTET_OVERFLOW, "narrowing 256 overflows");
    }
    return ev_oracle_finish("octetOracle");
}
