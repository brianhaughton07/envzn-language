// EV_chararith_native.h — C intrinsics for the checked char +/- integer offset
// (`char c2 = c + n`, `c - n`), Constitution I.D.i(b.ii).
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// The rule: the only arithmetic a code point admits is an offset and a distance.
// `char +/- integer` yields the char operand's own type (a code point moved by an integer is
// still a code point), range-checked at run time against that width's code-unit range
// (char8 0..0xFF, char16 0..0xFFFF, char32 0..0x10FFFF), exactly as the octet's offset is
// checked against 0x00..0xFF. `char - char` is a distance and is int32; it needs no check
// and no function here.
//
// This file holds the arithmetic and the range decision, in plain C. Nothing here raises,
// and the only include is <stdint.h>. The raise lives one layer up: a caller turns a
// returned status into the MathError PANIC, either through the three-line wrappers of
// EV_chararith.hpp or by calling a function below and then the panic entry.
//
// Per integer partner width T (suffix sfx, the full int8..int128 set, matching
// EV_octetarith_native.h and EV_wraparith_native.h):
//   ev_char8_offset_{add,sub}_<sfx> (uint32_t c, T n, uint8_t*  out)   ceiling 0xFF
//   ev_char16_offset_{add,sub}_<sfx>(uint32_t c, T n, uint16_t* out)   ceiling 0xFFFF
//   ev_char32_offset_{add,sub}_<sfx>(uint32_t c, T n, uint32_t* out)   ceiling 0x10FFFF
//
// Each returns a status, not a value: 0 = ok (`*out` holds the code point), 1 = the exact
// mathematical result is above that width's maximum, 2 = it is below zero. Returning which
// bound was crossed, and not which C operator ran, is what lets `c + n` for a negative `n`
// report the underflow sentence. `*out` is written only on status 0.
//
// Every accumulation runs in `__int128`/`unsigned __int128` through
// `__builtin_{add,sub}_overflow`, the same idiom EV_octetarith_native.h uses: the builtin
// reports overflow of the 128-bit accumulator itself (never true for a code point +/- any
// narrower T, and correctly caught for a `T = __int128` partner within 0x10FFFF of its own
// extreme), so the result is never wrong, even at int128, without a hand-written pre-check
// per operator. No operand is ever compared signed against unsigned: the code point and `n`
// are cast into the same signed or unsigned 128-bit accumulator before any arithmetic or
// comparison.
//
// Every char width has its own family, checked against its own code-unit range. A char8
// offset checked at 32 bits and then narrowed would truncate silently outside 0x00..0xFF.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics. A family generated per type
// shares one comment: above its `#define`, or one carrying an `Applies to:` line.
#ifndef EV_CHARARITH_NATIVE_H
#define EV_CHARARITH_NATIVE_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The three status values, named so every caller reads the same constants and
   not its own copy of 0/1/2. */
#define EV_CHAR_OFFSET_OK        0
#define EV_CHAR_OFFSET_OVERFLOW  1
#define EV_CHAR_OFFSET_UNDERFLOW 2

/* The per-width code-unit ceilings. A surrogate (D800..DFFF) is a well-formedness
   question about a string, not a range question about a code unit, so it is not
   answered here: the codecs own it. */
#define EV_CHAR8_MAX  0xFF
#define EV_CHAR16_MAX 0xFFFF
#define EV_CHAR32_MAX 0x10FFFF

/* One declaration pair per (width, partner). `W` is the char width, `OUTT` the
   code-unit type it writes. An 8- or 16-bit `n` is passed extended per its sign
   (zeroext / signext), as clang declares it.

   Does:    c + n or c - n, checked against the char width's range.
   When:    `char +/- integer`; the caller raises MathError on a non-zero status.
   Expects: c: a code point. n: the offset. out: the result.
   Returns: 0 ok (*out written), 1 above the width's maximum, 2 below zero.
   Frees:   nothing.
   Fails:   1 or 2; `*out` is not written.
   Panics:  never; the caller raises.
   Applies to: ev_char<W>_offset_add_<T>, ev_char<W>_offset_sub_<T> */
#define EV_CHAR_DECLS(W, OUTT, T, sfx)                                                 \
    int ev_char##W##_offset_add_##sfx(uint32_t c, T n, OUTT *out);                     \
    int ev_char##W##_offset_sub_##sfx(uint32_t c, T n, OUTT *out);

#define EV_CHAR_DECLS_ALL(W, OUTT)                                                     \
    EV_CHAR_DECLS(W, OUTT, int8_t,            i8)                                      \
    EV_CHAR_DECLS(W, OUTT, uint8_t,           u8)                                      \
    EV_CHAR_DECLS(W, OUTT, int16_t,           i16)                                     \
    EV_CHAR_DECLS(W, OUTT, uint16_t,          u16)                                     \
    EV_CHAR_DECLS(W, OUTT, int32_t,           i32)                                     \
    EV_CHAR_DECLS(W, OUTT, uint32_t,          u32)                                     \
    EV_CHAR_DECLS(W, OUTT, int64_t,           i64)                                     \
    EV_CHAR_DECLS(W, OUTT, uint64_t,          u64)                                     \
    EV_CHAR_DECLS(W, OUTT, __int128,          i128)                                    \
    EV_CHAR_DECLS(W, OUTT, unsigned __int128, u128)

EV_CHAR_DECLS_ALL(8,  uint8_t)
EV_CHAR_DECLS_ALL(16, uint16_t)
EV_CHAR_DECLS_ALL(32, uint32_t)

#undef EV_CHAR_DECLS
#undef EV_CHAR_DECLS_ALL

#ifdef __cplusplus
}
#endif
#endif  /* EV_CHARARITH_NATIVE_H */
