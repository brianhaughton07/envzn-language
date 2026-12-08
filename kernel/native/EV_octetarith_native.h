// EV_octetarith_native.h — header-inline intrinsics for the checked octet +/- integer offset
// (`binary r = b + n`, `b - n`, `n - b`) and the bare octet narrow.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// The rule (Constitution I.D.i(b.i)): an octet admits an offset against an integer partner,
// `binary r = b + n` / `b - n` / `n - b`, and the exact mathematical result must land in
// 0x00..0xFF, or MathError is raised at run time. A check at the partner's width is not
// enough: `0xFF + 1` is a perfectly good int32, and a plain cast to the octet would then
// truncate it to `0x00` with no PANIC. So the compiler routes the whole `b +/- n` expression
// here, and the octet's own range is what gets checked.
//
// Unlike EV_wraparith_native.h (global scope, because its operations never raise), these
// functions live inside `namespace ENVZN`: this header is included from ENVZN.hpp immediately
// after EV_numeric.hpp, inside `namespace ENVZN { ... }`, ahead of anything that calls them.
// A failing check raises through `_ev_math_throw(const char*)` (declared in EV_numeric.hpp,
// defined in EV_helpers.hpp), which is a member of that namespace.
//
// Per integer partner width T (suffix sfx, full int8..int128 set, matching EV_wraparith_native.h):
//   ev_check_binary_add_<sfx> (uint8_t octet, T n)  -> octet + n
//   ev_check_binary_sub_<sfx> (uint8_t octet, T n)  -> octet - n
//   ev_check_binary_rsub_<sfx>(T n, uint8_t octet)  -> n - octet
//   ev_check_binary_<sfx>     (T v)                 -> bare narrow: v must already be 0x00..0xFF
//
// Every accumulation runs in `__int128`/`unsigned __int128`, the widest integer there is,
// through `__builtin_{add,sub}_overflow`, the idiom EV_numeric.hpp's `EV_CHECKED_BINOP` uses.
// The builtin reports overflow of the 128-bit accumulator itself (never true for octet +/-
// any narrower T, and correctly caught for a `T = __int128` partner within 255 of its own
// extreme), so the result is never wrong, even at int128, without a hand-written pre-check
// per operator. The result is then range-checked against 0x00..0xFF by the two narrowing
// helpers below, which pick the message from which bound the exact mathematical result
// crossed, not from which C operator produced it: `octet + n` for a negative `n` reports the
// underflow message. No operand is ever compared signed against unsigned: octet and n are
// both cast into the same signed or unsigned 128-bit accumulator before any comparison or
// arithmetic. The compiler names these `ENVZN::ev_check_binary_*` at the call site.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics. A family generated per type
// shares one comment: above its `#define`, or one carrying an `Applies to:` line.
#ifndef EV_OCTETARITH_NATIVE_H
#define EV_OCTETARITH_NATIVE_H
#include <stdint.h>

// The shared 0x00..0xFF range check and raise, factored out of the per-width macros below so
// the choice of message (which bound was crossed, not which operator ran) lives in one place.
//
// Does:    narrows an exact signed result to a byte, raising on either bound.
// When:    inside the ev_check_binary_* functions only.
// Expects: r: the exact result, as __int128.
// Returns: the byte.
// Frees:   nothing.
// Fails:   never returns outside 0x00..0xFF.
// Panics:  MathError: "octet addition overflows 0xFF" / "... underflows 0x00".
static inline uint8_t ev_octet_narrow_signed(__int128 r) {
    if (r > 255) _ev_math_throw("octet addition overflows 0xFF");
    if (r < 0)   _ev_math_throw("octet subtraction underflows 0x00");
    return (uint8_t)r;
}

// Does:    narrows an exact unsigned result to a byte, raising above 0xFF.
// When:    inside the ev_check_binary_* functions only.
// Expects: r: the exact result, as unsigned __int128.
// Returns: the byte.
// Frees:   nothing.
// Fails:   never returns above 0xFF.
// Panics:  MathError: "octet addition overflows 0xFF".
static inline uint8_t ev_octet_narrow_unsigned(unsigned __int128 r) {
    // r can never be negative here: an unsigned partner's underflow already
    // surfaces as an overflow of the unsigned __int128 accumulator itself,
    // caught by __builtin_sub_overflow below before r is formed.
    if (r > 255) _ev_math_throw("octet addition overflows 0xFF");
    return (uint8_t)r;
}

// Does:    octet + n, checked into 0x00..0xFF.
// When:    `binary +/- integer`; the compiler writes these calls.
// Expects: octet: the byte. n: any partner T.
// Returns: the byte.
// Frees:   nothing.
// Fails:   never returns when the result leaves 0x00..0xFF.
// Panics:  MathError: "octet addition overflows 0xFF" / "... underflows 0x00".
// Applies to: ev_check_binary_add_<T>

// Does:    octet - n, checked into 0x00..0xFF.
// When:    `binary +/- integer`; the compiler writes these calls.
// Expects: octet: the byte. n: any partner T.
// Returns: the byte.
// Frees:   nothing.
// Fails:   never returns when the result leaves 0x00..0xFF.
// Panics:  MathError: "octet addition overflows 0xFF" / "... underflows 0x00".
// Applies to: ev_check_binary_sub_<T>

// Does:    n - octet, checked into 0x00..0xFF (source order).
// When:    `binary +/- integer`; the compiler writes these calls.
// Expects: n: any partner T. octet: the byte.
// Returns: the byte.
// Frees:   nothing.
// Fails:   never returns when the result leaves 0x00..0xFF.
// Panics:  MathError: "octet addition overflows 0xFF" / "... underflows 0x00".
// Applies to: ev_check_binary_rsub_<T>

// Listed last: its pattern would also match the three above.
//
// Does:    narrows `v` to a byte, which it must already fit.
// When:    a bare narrow to `binary`; the compiler writes these calls.
// Expects: v: any T.
// Returns: the byte.
// Frees:   nothing.
// Fails:   never returns when `v` is outside 0x00..0xFF.
// Panics:  MathError: "octet addition overflows 0xFF" / "... underflows 0x00".
// Applies to: ev_check_binary_<T>

// ---- signed partner T -------------------------------------------------------
// C-EQUIVALENT (#117): ev_octet_{add,sub,rsub,from}_<w>, every partner width, in EV_octet_native.c. Delete with the C++ backend at stage 10.
#define EV_OCTET_OPS_S(T, sfx)                                                             \
    static inline uint8_t ev_check_binary_add_##sfx(uint8_t octet, T n) {                  \
        __int128 r;                                                                        \
        if (__builtin_add_overflow((__int128)octet, (__int128)n, &r))                      \
            _ev_math_throw("octet addition overflows 0xFF");                               \
        return ev_octet_narrow_signed(r);                                                  \
    }                                                                                       \
    static inline uint8_t ev_check_binary_sub_##sfx(uint8_t octet, T n) {                  \
        __int128 r;                                                                        \
        if (__builtin_sub_overflow((__int128)octet, (__int128)n, &r))                      \
            _ev_math_throw("octet subtraction underflows 0x00");                           \
        return ev_octet_narrow_signed(r);                                                  \
    }                                                                                       \
    static inline uint8_t ev_check_binary_rsub_##sfx(T n, uint8_t octet) {                 \
        __int128 r;                                                                        \
        if (__builtin_sub_overflow((__int128)n, (__int128)octet, &r))                      \
            _ev_math_throw("octet subtraction underflows 0x00");                           \
        return ev_octet_narrow_signed(r);                                                  \
    }                                                                                       \
    static inline uint8_t ev_check_binary_##sfx(T v) {                                     \
        return ev_octet_narrow_signed((__int128)v);                                        \
    }

// ---- unsigned partner T -----------------------------------------------------
#define EV_OCTET_OPS_U(T, sfx)                                                             \
    static inline uint8_t ev_check_binary_add_##sfx(uint8_t octet, T n) {                  \
        unsigned __int128 r;                                                               \
        if (__builtin_add_overflow((unsigned __int128)octet, (unsigned __int128)n, &r))    \
            _ev_math_throw("octet addition overflows 0xFF");                               \
        return ev_octet_narrow_unsigned(r);                                                \
    }                                                                                       \
    static inline uint8_t ev_check_binary_sub_##sfx(uint8_t octet, T n) {                  \
        unsigned __int128 r;                                                               \
        if (__builtin_sub_overflow((unsigned __int128)octet, (unsigned __int128)n, &r))    \
            _ev_math_throw("octet subtraction underflows 0x00");                           \
        return ev_octet_narrow_unsigned(r);                                                \
    }                                                                                       \
    static inline uint8_t ev_check_binary_rsub_##sfx(T n, uint8_t octet) {                 \
        unsigned __int128 r;                                                               \
        if (__builtin_sub_overflow((unsigned __int128)n, (unsigned __int128)octet, &r))    \
            _ev_math_throw("octet subtraction underflows 0x00");                           \
        return ev_octet_narrow_unsigned(r);                                                \
    }                                                                                       \
    static inline uint8_t ev_check_binary_##sfx(T v) {                                     \
        return ev_octet_narrow_unsigned((unsigned __int128)v);                             \
    }

EV_OCTET_OPS_S(int8_t,            i8)
EV_OCTET_OPS_U(uint8_t,           u8)
EV_OCTET_OPS_S(int16_t,           i16)
EV_OCTET_OPS_U(uint16_t,          u16)
EV_OCTET_OPS_S(int32_t,           i32)
EV_OCTET_OPS_U(uint32_t,          u32)
EV_OCTET_OPS_S(int64_t,           i64)
EV_OCTET_OPS_U(uint64_t,          u64)
EV_OCTET_OPS_S(__int128,          i128)
EV_OCTET_OPS_U(unsigned __int128, u128)

#undef EV_OCTET_OPS_S
#undef EV_OCTET_OPS_U
#endif  // EV_OCTETARITH_NATIVE_H
