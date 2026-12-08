/* chararithOracle.c — the C oracle for the checked CHAR +/- integer offset (EV_chararith_native.c).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * ev_char{8,16,32}_offset_{add,sub}_<sfx>(c, n, out) return a STATUS — 0 ok, 1 the
 * exact result is above that width's ceiling (0xFF / 0xFFFF / 0x10FFFF), 2 it is
 * below zero — and write `*out` ONLY on status 0 (EV_chararith_native.h). This
 * pins, for all 3 widths x 10 partner types x add/sub: the named edges (0+0,
 * MAX+1, 0-1, (MAX-1)+1, and for signed partners 0+(-1) and MAX-(-1)); the partner
 * at its own MIN and MAX against c in {0, 1, MAX-1, MAX}, checked against a
 * sign-and-magnitude reference that cannot itself overflow (so an int128 partner
 * at INT128_MIN is a real case, and the UBSan build proves the shim does not trap
 * on it); `*out` untouched on every non-OK verdict (pre-filled with a sentinel);
 * and, exhaustively for char8, every c in 0..255 against every int8 and uint8 n,
 * add and sub, against int64 arithmetic.
 *
 * SURROGATES ARE NOT SPECIAL HERE: 0xD7FF + 1 is OK and gives 0xD800. The header
 * says so in as many words — "A surrogate (D800..DFFF) is a well-formedness question
 * about a STRING, not a range question about a code unit, and is not this floor's
 * to answer — the codecs own it." This oracle pins that, so a later change that
 * starts rejecting surrogates here is a deliberate ruling, not a drift.
 */
#include "ev_oracle.h"
#include "EV_chararith_native.h"

#include <stdint.h>

#define U128_MAX (~(unsigned __int128)0)
#define I128_MAX ((__int128)(U128_MAX >> 1))
#define I128_MIN (-I128_MAX - 1)
#define SENT 0xA5A5A5A5u

/* The exact verdict for c (+/-) n, n given as sign and magnitude. */
static int ref_verdict(uint32_t c, int neg, unsigned __int128 mag, int sub, uint32_t maxv, uint32_t *val)
{
    int up = (!neg && !sub) || (neg && sub);
    if (up) {
        if (mag > (unsigned __int128)(maxv - c)) return EV_CHAR_OFFSET_OVERFLOW;
        *val = c + (uint32_t)mag;
    } else {
        if (mag > (unsigned __int128)c) return EV_CHAR_OFFSET_UNDERFLOW;
        *val = c - (uint32_t)mag;
    }
    return EV_CHAR_OFFSET_OK;
}

/* One call, checked against an explicit expectation. `out` starts at the sentinel. */
#define EXPECT(W, OUTT, op, sfx, T, cv, nv, wst, wval)                                        \
    do {                                                                                      \
        OUTT out_ = (OUTT)SENT;                                                               \
        int st_ = ev_char##W##_offset_##op##_##sfx((uint32_t)(cv), (T)(nv), &out_);           \
        EV_CHECK(st_ == (wst), "char%d %s_%s(c=0x%X, n=%s): status %d, want %d", W, #op, #sfx, \
                 (unsigned)(cv), #nv, st_, (wst));                                            \
        if ((wst) == EV_CHAR_OFFSET_OK) {                                                     \
            EV_CHECK(out_ == (OUTT)(wval), "char%d %s_%s(c=0x%X, n=%s): out 0x%X, want 0x%X", \
                     W, #op, #sfx, (unsigned)(cv), #nv, (unsigned)out_, (unsigned)(wval));    \
        } else {                                                                              \
            EV_CHECK(out_ == (OUTT)SENT, "char%d %s_%s(c=0x%X, n=%s): out written on a refusal", \
                     W, #op, #sfx, (unsigned)(cv), #nv);                                      \
        }                                                                                     \
    } while (0)

#define DEF_TEST(W, OUTT, MAXV, T, sfx, SIGNED, TMIN, TMAX)                                   \
    static void test_##W##_##sfx(void)                                                        \
    {                                                                                         \
        EXPECT(W, OUTT, add, sfx, T, 0, 0, EV_CHAR_OFFSET_OK, 0);                             \
        EXPECT(W, OUTT, sub, sfx, T, 0, 0, EV_CHAR_OFFSET_OK, 0);                             \
        EXPECT(W, OUTT, add, sfx, T, MAXV, 1, EV_CHAR_OFFSET_OVERFLOW, 0);                    \
        EXPECT(W, OUTT, sub, sfx, T, 0, 1, EV_CHAR_OFFSET_UNDERFLOW, 0);                      \
        EXPECT(W, OUTT, add, sfx, T, (MAXV) - 1, 1, EV_CHAR_OFFSET_OK, MAXV);                 \
        if (SIGNED) {                                                                         \
            EXPECT(W, OUTT, add, sfx, T, 0, -1, EV_CHAR_OFFSET_UNDERFLOW, 0);                 \
            EXPECT(W, OUTT, sub, sfx, T, MAXV, -1, EV_CHAR_OFFSET_OVERFLOW, 0);               \
        }                                                                                     \
        const uint32_t cs[] = {0u, 1u, (uint32_t)(MAXV) - 1u, (uint32_t)(MAXV)};              \
        const T ns[] = {(T)0, (T)1, (T)(SIGNED ? -1 : 2), (T)(TMIN), (T)(TMAX)};              \
        for (unsigned i = 0; i < 4; i++) {                                                    \
            for (unsigned j = 0; j < 5; j++) {                                                \
                int neg = SIGNED ? ((__int128)ns[j] < 0) : 0;                                 \
                unsigned __int128 mag = neg                                                   \
                    ? (unsigned __int128)0 - (unsigned __int128)(__int128)ns[j]               \
                    : (unsigned __int128)ns[j];                                               \
                for (int sub = 0; sub < 2; sub++) {                                           \
                    OUTT out = (OUTT)SENT;                                                    \
                    uint32_t want = 0;                                                        \
                    int wst = ref_verdict(cs[i], neg, mag, sub, (uint32_t)(MAXV), &want);     \
                    int st = sub ? ev_char##W##_offset_sub_##sfx(cs[i], ns[j], &out)          \
                                 : ev_char##W##_offset_add_##sfx(cs[i], ns[j], &out);         \
                    EV_CHECK(st == wst, "char%d %s_%s c=0x%X n#%u: status %d, want %d", W,    \
                             sub ? "sub" : "add", #sfx, cs[i], j, st, wst);                   \
                    EV_CHECK(wst == EV_CHAR_OFFSET_OK ? out == (OUTT)want : out == (OUTT)SENT, \
                             "char%d %s_%s c=0x%X n#%u: out 0x%X (verdict %d)", W,            \
                             sub ? "sub" : "add", #sfx, cs[i], j, (unsigned)out, wst);        \
                }                                                                             \
            }                                                                                 \
        }                                                                                     \
    }

#define DEF_WIDTH(W, OUTT, MAXV)                                                     \
    DEF_TEST(W, OUTT, MAXV, int8_t, i8, 1, INT8_MIN, INT8_MAX)                       \
    DEF_TEST(W, OUTT, MAXV, uint8_t, u8, 0, 0, UINT8_MAX)                            \
    DEF_TEST(W, OUTT, MAXV, int16_t, i16, 1, INT16_MIN, INT16_MAX)                   \
    DEF_TEST(W, OUTT, MAXV, uint16_t, u16, 0, 0, UINT16_MAX)                         \
    DEF_TEST(W, OUTT, MAXV, int32_t, i32, 1, INT32_MIN, INT32_MAX)                   \
    DEF_TEST(W, OUTT, MAXV, uint32_t, u32, 0, 0, UINT32_MAX)                         \
    DEF_TEST(W, OUTT, MAXV, int64_t, i64, 1, INT64_MIN, INT64_MAX)                   \
    DEF_TEST(W, OUTT, MAXV, uint64_t, u64, 0, 0, UINT64_MAX)                         \
    DEF_TEST(W, OUTT, MAXV, __int128, i128, 1, I128_MIN, I128_MAX)                   \
    DEF_TEST(W, OUTT, MAXV, unsigned __int128, u128, 0, 0, U128_MAX)

DEF_WIDTH(8, uint8_t, EV_CHAR8_MAX)
DEF_WIDTH(16, uint16_t, EV_CHAR16_MAX)
DEF_WIDTH(32, uint32_t, EV_CHAR32_MAX)

#define RUN_WIDTH(W)                                                               \
    test_##W##_i8(); test_##W##_u8(); test_##W##_i16(); test_##W##_u16();          \
    test_##W##_i32(); test_##W##_u32(); test_##W##_i64(); test_##W##_u64();        \
    test_##W##_i128(); test_##W##_u128();

/* Every char8 code unit against every int8 and uint8 partner, add and sub. */
static void exhaustive_char8(void)
{
    long bad = 0;
    for (int c = 0; c <= 255; c++) {
        for (int n = -128; n <= 255; n++) {
            for (int sub = 0; sub < 2; sub++) {
                int64_t r = sub ? (int64_t)c - n : (int64_t)c + n;
                int wst = r > 255 ? EV_CHAR_OFFSET_OVERFLOW
                        : r < 0   ? EV_CHAR_OFFSET_UNDERFLOW
                                  : EV_CHAR_OFFSET_OK;
                if (n <= 127) {               /* int8 partner */
                    uint8_t out = (uint8_t)SENT;
                    int st = sub ? ev_char8_offset_sub_i8((uint32_t)c, (int8_t)n, &out)
                                 : ev_char8_offset_add_i8((uint32_t)c, (int8_t)n, &out);
                    if (st != wst || (wst == 0 ? out != (uint8_t)r : out != (uint8_t)SENT)) bad++;
                }
                if (n >= 0) {                 /* uint8 partner */
                    uint8_t out = (uint8_t)SENT;
                    int st = sub ? ev_char8_offset_sub_u8((uint32_t)c, (uint8_t)n, &out)
                                 : ev_char8_offset_add_u8((uint32_t)c, (uint8_t)n, &out);
                    if (st != wst || (wst == 0 ? out != (uint8_t)r : out != (uint8_t)SENT)) bad++;
                }
            }
        }
    }
    EV_CHECK(bad == 0, "char8 exhaustive: %ld of 262144 (c, n, op) cases disagree with int64", bad);
}

int main(void)
{
    RUN_WIDTH(8)
    RUN_WIDTH(16)
    RUN_WIDTH(32)

    /* No surrogate special case at this floor (see the header comment). */
    EXPECT(32, uint32_t, add, i32, int32_t, 0xD7FF, 1, EV_CHAR_OFFSET_OK, 0xD800);
    EXPECT(32, uint32_t, add, u8, uint8_t, 0xD7FF, 1, EV_CHAR_OFFSET_OK, 0xD800);
    EXPECT(32, uint32_t, sub, i32, int32_t, 0xE000, 1, EV_CHAR_OFFSET_OK, 0xDFFF);

    exhaustive_char8();
    return ev_oracle_finish("chararithOracle");
}
