// EV_intsign_native.c — checked mixed-sign `+ - *`, in C.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// See EV_intsign_native.h for the contract, the status codes, why the comparison half has two
// paths, and what "wide enough to be exact" means when one operand is `uint128`. One rule, four
// times per destination width: form the exact mathematical result as a sign plus a 128-bit
// magnitude plus an overflow flag, then ask which bound of the destination it crossed. Nothing
// here raises.
#include "EV_intsign_native.h"

/* The exact result of a mixed-sign `+ - *`. Not a machine integer: `int128_min * uint128_max`
   needs 255 bits of magnitude, and no C type has them. `wide` means the magnitude did not fit
   128 bits, in which case `mag` is wrapped garbage and must not be read. The answer is already
   known then, because a magnitude of at least 2^128 exceeds every destination bound in the
   language, so `neg` alone decides overflow versus underflow.

   Sign-magnitude and not two's complement, deliberately: the bound check below is a
   magnitude comparison against one of two per-destination limits, and a two's-complement
   accumulator would have to be un-wrapped into exactly this shape to run it. */
typedef struct {
    unsigned __int128 mag;
    int               neg;
    int               wide;
} ev_intsign_acc;

/* |s| as an unsigned magnitude. `-s` is undefined for the signed minimum — the one value whose
   negation is not representable — so that value is named, not computed. Nothing here ever
   negates an unsigned value into a wrap, which is what keeps this clean under
   `-fsanitize=integer`'s unsigned-overflow check.

   Does:    the magnitude of `s`.
   When:    first, in every wide operation.
   Expects: s: any __int128, its minimum included.
   Returns: |s| as an unsigned 128-bit value.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
static unsigned __int128 ev_intsign_absmag(__int128 s) {
    if (s >= 0)                    return (unsigned __int128)s;
    if (s == EV_INTSIGN_I128_MIN)  return EV_INTSIGN_U128_HI;
    return (unsigned __int128)(-s);
}

/* Normalise: a zero magnitude has no sign, so `-0` never reaches the bound check and a signed
   destination never reports UNDERFLOW on a result of zero. Skipped when `wide` is set, where
   `mag` is meaningless.

   Does:    builds an accumulator, clearing the sign of a zero magnitude.
   When:    the last step of every wide operation.
   Expects: mag: the magnitude. neg: 1 for negative. wide: 1 when the magnitude overflowed.
   Returns: the accumulator.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
static ev_intsign_acc ev_intsign_acc_make(unsigned __int128 mag, int neg, int wide) {
    ev_intsign_acc r;
    r.mag  = mag;
    r.neg  = (!wide && mag == 0) ? 0 : neg;
    r.wide = wide;
    return r;
}

/* s + u

   Does:    the exact sum of a signed and an unsigned operand.
   When:    ev_intsign_add_su_<D>.
   Expects: s, u: the operands, widened losslessly.
   Returns: the exact result; `wide` set when its magnitude needs more than 128 bits.
   Frees:   nothing.
   Fails:   never; an overflow is recorded in the result.
   Panics:  never. */
static ev_intsign_acc ev_intsign_wide_add(__int128 s, unsigned __int128 u) {
    unsigned __int128 am = ev_intsign_absmag(s);
    unsigned __int128 r;
    if (s >= 0) {
        /* Same sign: magnitudes add, and the 128-bit magnitude can genuinely overflow
           (int128_max + uint128_max needs 129 bits). The builtin reports it. */
        int ovf = __builtin_add_overflow(am, u, &r) ? 1 : 0;
        return ev_intsign_acc_make(r, 0, ovf);
    }
    /* Opposite signs: magnitudes subtract, smaller from larger, and the result takes the
       sign of the larger. No overflow is possible — the magnitude only shrinks. */
    if (u >= am) return ev_intsign_acc_make(u - am, 0, 0);
    return ev_intsign_acc_make(am - u, 1, 0);
}

/* s - u

   Does:    the exact difference, signed minus unsigned.
   When:    ev_intsign_sub_su_<D>, and ev_intsign_wide_rsub.
   Expects: s, u: the operands, widened losslessly.
   Returns: the exact result; `wide` set when its magnitude needs more than 128 bits.
   Frees:   nothing.
   Fails:   never; an overflow is recorded in the result.
   Panics:  never. */
static ev_intsign_acc ev_intsign_wide_sub(__int128 s, unsigned __int128 u) {
    unsigned __int128 am = ev_intsign_absmag(s);
    unsigned __int128 r;
    if (s >= 0) {
        if (am >= u) return ev_intsign_acc_make(am - u, 0, 0);
        return ev_intsign_acc_make(u - am, 1, 0);
    }
    /* A negative s minus a non-negative u: magnitudes add, result negative. */
    {
        int ovf = __builtin_add_overflow(am, u, &r) ? 1 : 0;
        return ev_intsign_acc_make(r, 1, ovf);
    }
}

/* u - s, which is exactly -(s - u). Flipping the sign of an already-formed exact result is
   sound where negating a machine integer would not be: a sign-magnitude value has no
   asymmetric extreme to fall off.

   Does:    the exact difference, unsigned minus signed.
   When:    ev_intsign_rsub_su_<D>.
   Expects: u, s: the operands, in source order.
   Returns: the exact result; `wide` set when its magnitude needs more than 128 bits.
   Frees:   nothing.
   Fails:   never; an overflow is recorded in the result.
   Panics:  never. */
static ev_intsign_acc ev_intsign_wide_rsub(unsigned __int128 u, __int128 s) {
    ev_intsign_acc v = ev_intsign_wide_sub(s, u);
    return ev_intsign_acc_make(v.mag, v.neg ? 0 : 1, v.wide);
}

/* s * u

   Does:    the exact product of a signed and an unsigned operand.
   When:    ev_intsign_mul_su_<D>.
   Expects: s, u: the operands, widened losslessly.
   Returns: the exact result; `wide` set when its magnitude needs more than 128 bits.
   Frees:   nothing.
   Fails:   never; an overflow is recorded in the result.
   Panics:  never. */
static ev_intsign_acc ev_intsign_wide_mul(__int128 s, unsigned __int128 u) {
    unsigned __int128 am = ev_intsign_absmag(s);
    unsigned __int128 r;
    int ovf = __builtin_mul_overflow(am, u, &r) ? 1 : 0;
    return ev_intsign_acc_make(r, (s < 0) ? 1 : 0, ovf);
}

/* The shared bound verdict, parameterised on the destination's two limits so each width is
   checked against its own range. It is one macro so the choice of bound lives in one place
   and not forty. It ends the function it is used in.

   MAXPOS is the destination's maximum as an unsigned magnitude; MAXNEGMAG is the magnitude of
   its minimum (so 2^(W-1) for a signed destination, and 0 for an unsigned one, where any
   negative result underflows). The `EV_INTSIGN_U128_HI` arm writes the one value whose
   magnitude equals 2^127: `-(__int128)mag` would be an out-of-range conversion there, so the
   signed minimum is named instead. For every destination but `int128` that arm is
   compile-time dead (MAXNEGMAG is at most 2^63) and folds away. */
#define EV_INTSIGN_VERDICT(D, MAXPOS, MAXNEGMAG, v, out)                                \
    do {                                                                                \
        if ((v).wide)                                                                   \
            return (v).neg ? EV_INTSIGN_UNDERFLOW : EV_INTSIGN_OVERFLOW;                \
        if ((v).neg) {                                                                  \
            if ((v).mag > (unsigned __int128)(MAXNEGMAG))                               \
                return EV_INTSIGN_UNDERFLOW;                                           \
            if ((unsigned __int128)(MAXNEGMAG) == EV_INTSIGN_U128_HI                    \
                    && (v).mag == EV_INTSIGN_U128_HI)                                   \
                *(out) = (D)EV_INTSIGN_I128_MIN;                                        \
            else                                                                        \
                *(out) = (D)(-(__int128)(v).mag);                                       \
            return EV_INTSIGN_OK;                                                       \
        }                                                                               \
        if ((v).mag > (unsigned __int128)(MAXPOS))                                      \
            return EV_INTSIGN_OVERFLOW;                                                 \
        *(out) = (D)(v).mag;                                                            \
        return EV_INTSIGN_OK;                                                           \
    } while (0)

/* The four operations, for one destination width. Their contracts are in
   EV_intsign_native.h. */
#define EV_INTSIGN_OPS(dsfx, D, MAXPOS, MAXNEGMAG)                                      \
    int ev_intsign_add_su_##dsfx(__int128 s, unsigned __int128 u, D *out) {              \
        ev_intsign_acc v = ev_intsign_wide_add(s, u);                                   \
        EV_INTSIGN_VERDICT(D, MAXPOS, MAXNEGMAG, v, out);                               \
    }                                                                                   \
    int ev_intsign_sub_su_##dsfx(__int128 s, unsigned __int128 u, D *out) {              \
        ev_intsign_acc v = ev_intsign_wide_sub(s, u);                                   \
        EV_INTSIGN_VERDICT(D, MAXPOS, MAXNEGMAG, v, out);                               \
    }                                                                                   \
    int ev_intsign_rsub_su_##dsfx(unsigned __int128 u, __int128 s, D *out) {             \
        ev_intsign_acc v = ev_intsign_wide_rsub(u, s);                                  \
        EV_INTSIGN_VERDICT(D, MAXPOS, MAXNEGMAG, v, out);                               \
    }                                                                                   \
    int ev_intsign_mul_su_##dsfx(__int128 s, unsigned __int128 u, D *out) {              \
        ev_intsign_acc v = ev_intsign_wide_mul(s, u);                                   \
        EV_INTSIGN_VERDICT(D, MAXPOS, MAXNEGMAG, v, out);                               \
    }

/* Destination bounds. Written as shifts, not literals, for the same reason the header's
   extremes are: there is no 128-bit integer-constant syntax, and a decimal spelling of 2^127
   invites a transcription error. */
EV_INTSIGN_OPS(i8,   int8_t,            0x7F,                              0x80)
EV_INTSIGN_OPS(i16,  int16_t,           0x7FFF,                            0x8000)
EV_INTSIGN_OPS(i32,  int32_t,           0x7FFFFFFF,                        0x80000000u)
EV_INTSIGN_OPS(i64,  int64_t,           (((unsigned __int128)1 << 63) - 1), ((unsigned __int128)1 << 63))
EV_INTSIGN_OPS(i128, __int128,          (EV_INTSIGN_U128_HI - 1),          EV_INTSIGN_U128_HI)
EV_INTSIGN_OPS(u8,   uint8_t,           0xFF,                              0)
EV_INTSIGN_OPS(u16,  uint16_t,          0xFFFF,                            0)
EV_INTSIGN_OPS(u32,  uint32_t,          0xFFFFFFFFu,                       0)
EV_INTSIGN_OPS(u64,  uint64_t,          (((unsigned __int128)1 << 64) - 1), 0)
EV_INTSIGN_OPS(u128, unsigned __int128, EV_INTSIGN_U128_MAX,               0)

#undef EV_INTSIGN_VERDICT
#undef EV_INTSIGN_OPS
