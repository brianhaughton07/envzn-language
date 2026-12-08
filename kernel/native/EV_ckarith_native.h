/* EV_ckarith_native.h — checked integer arithmetic for the hand-written C units.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * WHY THIS FILE EXISTS. The kernel is built without `-fwrapv`. Emitted code
 * carries an `_ev_check*` call at every arithmetic site, so it never needs the
 * flag. The hand-written units in `native/` carry no such calls. This gives them
 * the same guarantee the way the language gives it everywhere else: by checking,
 * not by defining the wrap (Constitution I.F.ii(a.iii)). A flag makes an overflow
 * defined; a check makes it reported.
 *
 * WHY A SEPARATE FILE AND NOT C ENTRY POINTS ONTO `_ev_check*`. The helpers in
 * `EV_numeric.hpp` are templates that raise a kernel `MathError`. C cannot
 * raise, and wrapping each one in an `extern "C"` shim would put a call boundary
 * and an unwind edge in the middle of what should be one instruction and a
 * branch. The C units have a different error discipline anyway: they report
 * failure by return code (`ev_arr_*` returns -1, and the caller PANICs at the
 * Envzn level). So these ask the same question and return the answer.
 *
 * HEADER-INLINE, with no `.c`/`.o`, for the same reason as
 * `EV_wraparith_native.h`: each of these is one `__builtin_*_overflow` plus a
 * branch, and a function call would cost more than the operation.
 *
 * `__builtin_*_overflow` is exact at every width, detects the overflow without
 * ever executing it (so there is no undefined behaviour to detect after the
 * fact), and is available in clang and gcc. It is what `_ev_check*` uses too, so
 * both agree by construction.
 *
 * EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
 * Does, When, Expects, Returns, Frees, Fails, Panics. A family generated per type
 * shares one comment: above its `#define`, or one carrying an `Applies to:` line.
 */
#ifndef EV_CKARITH_NATIVE_H
#define EV_CKARITH_NATIVE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The caller's obligation on 1 is to report failure the way its own surface does.

   Does:    a + b, a - b or a * b (by name), with overflow detected.
   When:    hand-written substrate C computing a size or count; never emitted code.
   Expects: a, b: the operands. out: where an exact result goes.
   Returns: 0 ok (*out written), 1 overflow.
   Frees:   nothing.
   Fails:   1 on overflow; never continue with a wrapped value.
   Panics:  never.
   Applies to: ev_ck_add_<T>, ev_ck_sub_<T>, ev_ck_mul_<T> */

static inline int ev_ck_add_i64(int64_t a, int64_t b, int64_t* out) {
    return __builtin_add_overflow(a, b, out) ? 1 : 0;
}

static inline int ev_ck_sub_i64(int64_t a, int64_t b, int64_t* out) {
    return __builtin_sub_overflow(a, b, out) ? 1 : 0;
}

static inline int ev_ck_mul_i64(int64_t a, int64_t b, int64_t* out) {
    return __builtin_mul_overflow(a, b, out) ? 1 : 0;
}

static inline int ev_ck_add_i32(int32_t a, int32_t b, int32_t* out) {
    return __builtin_add_overflow(a, b, out) ? 1 : 0;
}

static inline int ev_ck_mul_i32(int32_t a, int32_t b, int32_t* out) {
    return __builtin_mul_overflow(a, b, out) ? 1 : 0;
}

/* The size_t forms. These are unsigned, so a wrap is defined, but a wrapped
   byte count is the more dangerous of the two errors: it allocates a small block
   for a huge array, and every later write is out of bounds. They are checked for
   that reason. The family comment above applies to them. */
static inline int ev_ck_mul_size(size_t a, size_t b, size_t* out) {
    return __builtin_mul_overflow(a, b, out) ? 1 : 0;
}

static inline int ev_ck_add_size(size_t a, size_t b, size_t* out) {
    return __builtin_add_overflow(a, b, out) ? 1 : 0;
}

/* Byte count for `n` elements of `esz`, the single most common shape in the
   substrate. Folded into one helper because getting it wrong is an out-of-bounds
   write, and because a caller that must remember to check is a caller that will
   eventually forget.

   Does:    n * esz, the byte count of `n` elements, checked.
   When:    sizing an allocation or copy in the substrate C.
   Expects: n: an element count. esz: the element size. out: the byte count.
   Returns: 0 ok (*out written), 1 refused.
   Frees:   nothing.
   Fails:   1 for a negative n or an overflow.
   Panics:  never.
   */
static inline int ev_ck_bytes(int64_t n, size_t esz, size_t* out) {
    if (n < 0) { return 1; }
    return ev_ck_mul_size((size_t)n, esz, out);
}

#ifdef __cplusplus
}
#endif

#endif /* EV_CKARITH_NATIVE_H */
