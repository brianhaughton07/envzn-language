// EV_intsign_native.h — C intrinsics for Envzn's mixed-sign integer rules: the six
// comparisons across a signed/unsigned pair, and checked `+ - *` across one.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// The rule has two halves.
//
// (A) A MIXED-SIGN COMPARISON COMPARES MATHEMATICAL VALUES (Constitution I.F.ii(c.v)). C's
// usual arithmetic conversions convert the signed operand to the unsigned type, so in C
// `-1 < 1u` is false: the `-1` becomes 0xFFFFFFFF and the comparison silently inverts. That is
// not a rounding error at the edge of a range. It is the answer being backwards over half the
// input domain, with no diagnostic and no warning at `-Wall`. Envzn compares the mathematical
// values. The algorithm, stated for a signed LHS against an unsigned RHS: if the
// LHS is negative the verdict is settled without looking at the RHS (every unsigned value is
// greater); if the RHS exceeds the signed type's maximum the verdict is likewise settled; only
// otherwise is the RHS converted into the signed type, where the comparison is exact. That
// three-step sequence yields a three-way verdict, and all six operators (`== != < <= > >=`)
// and both operand orders read off it.
//
// (B) MIXED-SIGN ARITHMETIC COMPUTES WIDE, THEN RANGE-CHECKS INTO THE DESTINATION. The
// operation is not refused: `+ - *` is computed in a representation wide enough to hold the
// exact mathematical result, and that result is then checked against the declared
// destination's range. If it does not fit, the caller raises the `MathError` PANIC of
// Constitution I.F.ii(a.iii). This is the shape the octet's offset arithmetic has
// (EV_octetarith_native.h), one level up in width.
//
// ── Why comparison has two paths, and why neither may be "simplified" into the other ────────
//
// For every mixed-sign pair whose unsigned side is NOT `uint128`, promoting BOTH operands to
// `__int128` is already exact: `uint64`'s maximum is 2^64-1, which `__int128` holds with 63 bits
// to spare, and every signed width up to `int128` is `__int128` by definition. Once both values
// live in one signed type there is no sign question left to answer — `a < b` in C is the right
// answer — so the fast path carries no guards, and adding any would be dead code that reads as
// though it were load-bearing. That path is the `_wide` family below.
//
// `uint128` is the one unsigned type `__int128` cannot hold: half of `uint128`'s range sits above
// `EV_INTSIGN_I128_MAX`, so the promotion that makes every other pair trivial is precisely the
// thing that is unavailable. That, and only that, is what the guard sequence of (A) exists for —
// the `_su` / `_us` families below. Going the other way is equally wrong: promoting both to
// `unsigned __int128` would reintroduce C's defect at 128 bits, turning a negative signed operand
// into a value near 2^128.
//
// So: the fast path is correct because the promotion is lossless, and the slow path exists
// because at `uint128` no lossless promotion exists. A reader who collapses the two loses either
// the correctness argument or the performance, and the code looks fine both ways, which is why
// the reason is written here.
//
// ── "Wide enough to be exact" when one side is `uint128` ────────────────────────────────────
//
// For arithmetic there is no single machine integer that is exact for the whole mixed-sign table.
// `int128` is exact for every pair except those involving `uint128` — `int64`'s minimum times
// `uint64`'s maximum is 2^127 - 2^63, which still fits — but a `uint128` operand breaks it in
// both directions: `int128_min + uint128_max` needs 129 bits of magnitude, and
// `int128_min * uint128_max` needs 255. So the accumulator here is not a machine integer at all:
// it is a sign plus a 128-bit magnitude plus an overflow flag, which is the same answer the char
// shim reaches (EV_chararith_native.c accumulates wide and asks which bound was crossed) carried
// one step further. The flag is set by `__builtin_{add,mul}_overflow` on the magnitude, and when
// it is set the exact result is known to be at least 2^128 in magnitude — greater than every
// destination bound in the language — so the sign alone decides overflow versus underflow. That
// is why this is sound and not approximate: the representation is exact whenever the answer
// could possibly fit, and where it is inexact the answer provably cannot fit.
//
// A single family therefore covers the whole mixed-sign arithmetic table. The compiler widens the
// signed operand to `__int128` and the unsigned operand to `unsigned __int128` — both losslessly,
// from any width — and the destination is what selects the function, because the destination is
// what the range check is against. Per destination width D (suffix dsfx, the full int8..int128 /
// uint8..uint128 set, matching EV_octetarith_native.h and EV_chararith_native.h):
//
//   ev_intsign_add_su_<dsfx> (__int128 s, unsigned __int128 u, D *out)   s + u
//   ev_intsign_sub_su_<dsfx> (__int128 s, unsigned __int128 u, D *out)   s - u
//   ev_intsign_rsub_su_<dsfx>(unsigned __int128 u, __int128 s, D *out)   u - s
//   ev_intsign_mul_su_<dsfx> (__int128 s, unsigned __int128 u, D *out)   s * u
//
// `rsub` takes its operands in source order, mirroring `ev_check_binary_rsub_*`: `+` and `*` are
// commutative so one order suffices, `-` is not, and the suffix names the pair while the prefix
// names the order.
//
// Each returns a status, not a value: 0 = ok (`*out` holds the result), 1 = the exact
// mathematical result is above the destination's maximum, 2 = it is below the destination's
// minimum. Returning which bound was crossed, and not which C operator ran, is what lets
// `s + u` for a negative `s` report the underflow sentence. `*out` is written only on status 0.
//
// This file holds the sign reasoning and the range decision, in plain C. Nothing here raises,
// and the only includes are <stdint.h> and <stdbool.h>. The raise lives one layer up: a caller
// turns a non-zero status into the MathError PANIC, either through the wrappers of
// EV_intsign.hpp or by branching to the panic entry itself. The status-returning function is
// the contract. The comparisons never fail, so they return `bool` and are called directly.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics. A family generated per type
// shares one comment: above its `#define`, or one carrying an `Applies to:` line.
#ifndef EV_INTSIGN_NATIVE_H
#define EV_INTSIGN_NATIVE_H
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The three status values, named so every caller reads the same constants and
   not its own copy of 0/1/2. */
#define EV_INTSIGN_OK        0
#define EV_INTSIGN_OVERFLOW  1
#define EV_INTSIGN_UNDERFLOW 2

/* The 128-bit extremes, built from shifts and not from a literal: there is no
   integer-constant syntax for a 128-bit value, and no <limits.h> macro for one. */
#define EV_INTSIGN_U128_HI  ((unsigned __int128)1 << 127)          /* 2^127 */
#define EV_INTSIGN_U128_MAX (~(unsigned __int128)0)                /* 2^128 - 1 */
#define EV_INTSIGN_I128_MAX ((__int128)(EV_INTSIGN_U128_HI - 1))   /* 2^127 - 1 */
#define EV_INTSIGN_I128_MIN ((__int128)(-EV_INTSIGN_I128_MAX) - 1) /* -2^127 */

/* ══ (A.1) COMPARISON — the fast path: both operands promoted to `__int128` ═══════════════
   Deliberately trivial. The correctness argument is the promotion, not the body: every
   signed width and every unsigned width below `uint128` is exactly representable in
   `__int128`, so once the compiler has cast both sides there is no sign question left and
   plain C `<` is the mathematical answer. These exist as named functions so the choice of
   path can be searched for and so the native test has one door per operator, not because
   they do work. Do not add guards here; do not route a `uint128` operand through here.

   Does:    a OP b on two __int128 values; OP: eq, ne, lt, le, gt or ge.
   When:    a mixed-sign comparison with no uint128 operand.
   Expects: a, b: both operands, each widened losslessly to __int128.
   Returns: the comparison's truth.
   Frees:   nothing.
   Fails:   never.
   Panics:  never.
   Applies to: ev_intsign_<T>_wide */
static inline bool ev_intsign_eq_wide(__int128 a, __int128 b) { return a == b; }
static inline bool ev_intsign_ne_wide(__int128 a, __int128 b) { return a != b; }
static inline bool ev_intsign_lt_wide(__int128 a, __int128 b) { return a <  b; }
static inline bool ev_intsign_le_wide(__int128 a, __int128 b) { return a <= b; }
static inline bool ev_intsign_gt_wide(__int128 a, __int128 b) { return a >  b; }
static inline bool ev_intsign_ge_wide(__int128 a, __int128 b) { return a >= b; }

/* ══ (A.2) COMPARISON — the guarded path: a signed type meets `uint128` ══════════════════
   The rule's three steps, in order, producing a three-way verdict: -1 if the signed side
   is mathematically less, 0 if equal, +1 if greater. Step 1 settles every negative signed
   value without reading the unsigned side at all. Step 2 settles every unsigned value above
   the signed maximum. Step 3 is reached only when the unsigned value provably fits in the
   signed type, where the conversion is exact and ordinary comparison is correct.

   Which lines are load-bearing has been measured, by mutation runs over the
   764-million-case native test (intsignOracle.c): step 1 alone is redundant here, and step 3's
   signed conversion alone is redundant here; deleting either passes. Deleting both fails,
   167 million times. They are jointly necessary, not individually: at `__int128` width step 2
   already settles every `u` a negative `s` could lose to, and once step 1 has run, `s` is
   non-negative so an unsigned comparison at step 3 would be exact too.

   The three-step shape is kept anyway, and step 1 kept first, for two reasons. It is the
   form that stays correct when the signed side is narrower than `__int128` and step 2 must
   check against that type's maximum, which is what a version specialised per signed width
   would need; and it exits early on the common negative case, in one branch. What must not
   happen is the two relaxations landing separately, each looking locally safe: that
   combination is C's defect, restored at 128 bits.

   Does:    compares signed `s` with unsigned `u` by their mathematical values.
   When:    the guarded path: a signed operand meets a uint128.
   Expects: s: the signed operand, as __int128. u: the uint128 operand.
   Returns: -1 when s is less, 0 equal, 1 greater.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
static inline int ev_intsign_cmp3_su(__int128 s, unsigned __int128 u) {
    if (s < 0) return -1;                                   /* step 1: negative < every unsigned */
    if (u > (unsigned __int128)EV_INTSIGN_I128_MAX) return -1;  /* step 2: u out of signed reach */
    {                                                       /* step 3: exact, by construction */
        __int128 ru = (__int128)u;
        return (s < ru) ? -1 : ((s > ru) ? 1 : 0);
    }
}

/* Signed LHS, unsigned RHS.

   Does:    s OP u by mathematical value; OP: eq, ne, lt, le, gt or ge.
   When:    a signed operand on the left meets a uint128.
   Expects: s: the signed operand, as __int128. u: the uint128 operand.
   Returns: the comparison's truth.
   Frees:   nothing.
   Fails:   never.
   Panics:  never.
   Applies to: ev_intsign_<T>_su */
static inline bool ev_intsign_eq_su(__int128 s, unsigned __int128 u) { return ev_intsign_cmp3_su(s, u) == 0; }
static inline bool ev_intsign_ne_su(__int128 s, unsigned __int128 u) { return ev_intsign_cmp3_su(s, u) != 0; }
static inline bool ev_intsign_lt_su(__int128 s, unsigned __int128 u) { return ev_intsign_cmp3_su(s, u) <  0; }
static inline bool ev_intsign_le_su(__int128 s, unsigned __int128 u) { return ev_intsign_cmp3_su(s, u) <= 0; }
static inline bool ev_intsign_gt_su(__int128 s, unsigned __int128 u) { return ev_intsign_cmp3_su(s, u) >  0; }
static inline bool ev_intsign_ge_su(__int128 s, unsigned __int128 u) { return ev_intsign_cmp3_su(s, u) >= 0; }

/* Unsigned LHS, signed RHS: the same verdict, read from the other end. The negation is the
   whole of the other order: a three-way comparison is antisymmetric, so there is no second
   guard sequence to get wrong.

   Does:    u OP s by mathematical value; OP: eq, ne, lt, le, gt or ge.
   When:    a uint128 on the left meets a signed operand.
   Expects: u: the uint128 operand. s: the signed operand, as __int128.
   Returns: the comparison's truth.
   Frees:   nothing.
   Fails:   never.
   Panics:  never.
   Applies to: ev_intsign_<T>_us */
static inline bool ev_intsign_eq_us(unsigned __int128 u, __int128 s) { return ev_intsign_cmp3_su(s, u) == 0; }
static inline bool ev_intsign_ne_us(unsigned __int128 u, __int128 s) { return ev_intsign_cmp3_su(s, u) != 0; }
static inline bool ev_intsign_lt_us(unsigned __int128 u, __int128 s) { return ev_intsign_cmp3_su(s, u) >  0; }
static inline bool ev_intsign_le_us(unsigned __int128 u, __int128 s) { return ev_intsign_cmp3_su(s, u) >= 0; }
static inline bool ev_intsign_gt_us(unsigned __int128 u, __int128 s) { return ev_intsign_cmp3_su(s, u) <  0; }
static inline bool ev_intsign_ge_us(unsigned __int128 u, __int128 s) { return ev_intsign_cmp3_su(s, u) <= 0; }

/* ══ (B) ARITHMETIC — one declaration quartet per destination width ══════════════════════
   Externally linked, like EV_chararith_native.c's family and unlike the header-inline
   comparisons above: these return a status and carry the wide accumulator, so they are a
   call, not two instructions. `D` is the destination type it writes.

   Does:    the named op (add, sub, rsub, mul), exact, then range-checked into D.
   When:    mixed-sign `+ - *`; the destination width selects the function.
   Expects: s: widened to __int128. u: widened to unsigned __int128. Source order.
   Returns: 0 ok (*out written), 1 above D's maximum, 2 below its minimum.
   Frees:   nothing.
   Fails:   1 or 2; `*out` is not written.
   Panics:  never; the caller raises MathError.
   Applies to: ev_intsign_add_su_<D>, ev_intsign_sub_su_<D>, ev_intsign_rsub_su_<D>,
               ev_intsign_mul_su_<D> */
#define EV_INTSIGN_DECLS(dsfx, D)                                                      \
    int ev_intsign_add_su_##dsfx (__int128 s, unsigned __int128 u, D *out);             \
    int ev_intsign_sub_su_##dsfx (__int128 s, unsigned __int128 u, D *out);             \
    int ev_intsign_rsub_su_##dsfx(unsigned __int128 u, __int128 s, D *out);             \
    int ev_intsign_mul_su_##dsfx (__int128 s, unsigned __int128 u, D *out);

EV_INTSIGN_DECLS(i8,   int8_t)
EV_INTSIGN_DECLS(i16,  int16_t)
EV_INTSIGN_DECLS(i32,  int32_t)
EV_INTSIGN_DECLS(i64,  int64_t)
EV_INTSIGN_DECLS(i128, __int128)
EV_INTSIGN_DECLS(u8,   uint8_t)
EV_INTSIGN_DECLS(u16,  uint16_t)
EV_INTSIGN_DECLS(u32,  uint32_t)
EV_INTSIGN_DECLS(u64,  uint64_t)
EV_INTSIGN_DECLS(u128, unsigned __int128)

#undef EV_INTSIGN_DECLS

#ifdef __cplusplus
}
#endif
#endif  /* EV_INTSIGN_NATIVE_H */
