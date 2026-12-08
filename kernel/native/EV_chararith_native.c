// EV_chararith_native.c — the checked CHAR +/- integer OFFSET, in C.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// See EV_chararith_native.h for the contract, the status codes, and why this is C.
// One rule, twice per (char width, partner width): accumulate in the widest integer there
// is, then ask which bound the exact mathematical result crossed. Nothing here raises.
#include "EV_chararith_native.h"

/* The shared range verdict, parameterised on the ceiling so each char width is
   checked against its own code-unit range. It is factored out of the per-width
   macros so the choice of bound lives in one place and not sixty.

   Does:    which bound, if any, the exact result `r` crossed.
   When:    every signed-partner offset, after the 128-bit add or subtract.
   Expects: r: the exact result. maxv: the char width's ceiling.
   Returns: EV_CHAR_OFFSET_OK, _OVERFLOW (above maxv) or _UNDERFLOW (below zero).
   Frees:   nothing.
   Fails:   never; the verdict is the return value.
   Panics:  never. */
static int ev_char_verdict_signed(__int128 r, __int128 maxv) {
    if (r > maxv) return EV_CHAR_OFFSET_OVERFLOW;
    if (r < 0)    return EV_CHAR_OFFSET_UNDERFLOW;
    return EV_CHAR_OFFSET_OK;
}

/* The unsigned verdict has no underflow arm: `r` can never be negative here. An
   unsigned partner's underflow already surfaces as an overflow of the unsigned
   128-bit accumulator itself, caught by __builtin_sub_overflow before `r` is
   formed.

   Does:    whether the exact result `r` is above the ceiling.
   When:    every unsigned-partner offset, after the 128-bit add or subtract.
   Expects: r: the exact result. maxv: the char width's ceiling.
   Returns: EV_CHAR_OFFSET_OK or EV_CHAR_OFFSET_OVERFLOW.
   Frees:   nothing.
   Fails:   never; the verdict is the return value.
   Panics:  never. */
static int ev_char_verdict_unsigned(unsigned __int128 r, unsigned __int128 maxv) {
    if (r > maxv) return EV_CHAR_OFFSET_OVERFLOW;
    return EV_CHAR_OFFSET_OK;
}

/* ---- signed partner T ----------------------------------------------------
   The contracts of every function generated below are in EV_chararith_native.h. */
#define EV_CHAR_OPS_S(W, OUTT, MAXV, T, sfx)                                           \
    int ev_char##W##_offset_add_##sfx(uint32_t c, T n, OUTT *out) {                    \
        __int128 r; int st;                                                            \
        if (__builtin_add_overflow((__int128)c, (__int128)n, &r))                      \
            return (n > 0) ? EV_CHAR_OFFSET_OVERFLOW : EV_CHAR_OFFSET_UNDERFLOW;       \
        st = ev_char_verdict_signed(r, (__int128)MAXV);                                \
        if (st == EV_CHAR_OFFSET_OK) *out = (OUTT)r;                                   \
        return st;                                                                     \
    }                                                                                  \
    int ev_char##W##_offset_sub_##sfx(uint32_t c, T n, OUTT *out) {                    \
        __int128 r; int st;                                                            \
        if (__builtin_sub_overflow((__int128)c, (__int128)n, &r))                      \
            return (n > 0) ? EV_CHAR_OFFSET_UNDERFLOW : EV_CHAR_OFFSET_OVERFLOW;       \
        st = ev_char_verdict_signed(r, (__int128)MAXV);                                \
        if (st == EV_CHAR_OFFSET_OK) *out = (OUTT)r;                                   \
        return st;                                                                     \
    }

/* ---- unsigned partner T -------------------------------------------------- */
#define EV_CHAR_OPS_U(W, OUTT, MAXV, T, sfx)                                           \
    int ev_char##W##_offset_add_##sfx(uint32_t c, T n, OUTT *out) {                    \
        unsigned __int128 r; int st;                                                   \
        if (__builtin_add_overflow((unsigned __int128)c, (unsigned __int128)n, &r))    \
            return EV_CHAR_OFFSET_OVERFLOW;                                            \
        st = ev_char_verdict_unsigned(r, (unsigned __int128)MAXV);                     \
        if (st == EV_CHAR_OFFSET_OK) *out = (OUTT)r;                                   \
        return st;                                                                     \
    }                                                                                  \
    int ev_char##W##_offset_sub_##sfx(uint32_t c, T n, OUTT *out) {                    \
        unsigned __int128 r; int st;                                                   \
        if (__builtin_sub_overflow((unsigned __int128)c, (unsigned __int128)n, &r))    \
            return EV_CHAR_OFFSET_UNDERFLOW;                                           \
        st = ev_char_verdict_unsigned(r, (unsigned __int128)MAXV);                     \
        if (st == EV_CHAR_OFFSET_OK) *out = (OUTT)r;                                   \
        return st;                                                                     \
    }

/* All ten partner widths, for one char width. */
#define EV_CHAR_OPS_ALL(W, OUTT, MAXV)                                                 \
    EV_CHAR_OPS_S(W, OUTT, MAXV, int8_t,            i8)                                \
    EV_CHAR_OPS_U(W, OUTT, MAXV, uint8_t,           u8)                                \
    EV_CHAR_OPS_S(W, OUTT, MAXV, int16_t,           i16)                               \
    EV_CHAR_OPS_U(W, OUTT, MAXV, uint16_t,          u16)                               \
    EV_CHAR_OPS_S(W, OUTT, MAXV, int32_t,           i32)                               \
    EV_CHAR_OPS_U(W, OUTT, MAXV, uint32_t,          u32)                               \
    EV_CHAR_OPS_S(W, OUTT, MAXV, int64_t,           i64)                               \
    EV_CHAR_OPS_U(W, OUTT, MAXV, uint64_t,          u64)                               \
    EV_CHAR_OPS_S(W, OUTT, MAXV, __int128,          i128)                              \
    EV_CHAR_OPS_U(W, OUTT, MAXV, unsigned __int128, u128)

EV_CHAR_OPS_ALL(8,  uint8_t,  EV_CHAR8_MAX)
EV_CHAR_OPS_ALL(16, uint16_t, EV_CHAR16_MAX)
EV_CHAR_OPS_ALL(32, uint32_t, EV_CHAR32_MAX)

#undef EV_CHAR_OPS_S
#undef EV_CHAR_OPS_U
#undef EV_CHAR_OPS_ALL
