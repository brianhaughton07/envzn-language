// EV_buf.h — the storage floor: raw blocks of element slots. Two functions, no
// state, no types.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// It answers one question, "give me storage for N slots, keeping the first
// `live`", and remembers nothing between calls. There is no buffer struct, no
// stored capacity and no init.
//
// Callers: the array substrate (EV_arr.c) and the process-output capture
// (EV_process_native.c). Each keeps its own block pointer and capacity, and
// passes both in.
//
// Why it holds no capacity: the caller decides capacity. The growth rule
// (Constitution I.J.i(g)) lives with the caller, which already knows the number
// before it calls; a second copy down here could only agree or be a bug. Passing
// it in removes that bug class.
//
// Why capacities are `int64_t`: an array's element count is 64 bits wide, and a
// floor narrower than its caller would truncate silently. The bound that binds
// is on bytes, because `capacity * esz` overflows before the slot count does. So
// the byte product is checked here, and the byte ceiling (EV_ARR_MAX_BYTES)
// lives with the array substrate.
//
// The element type is erased: a slot is `esz` bytes at alignment `ealign`.
// Moving the live slots is a plain `memcpy`, valid in C for every element,
// handles included. Cloning and releasing elements is the caller's job, never
// this file's.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics. A family generated per type
// shares one comment: above its `#define`, or one carrying an `Applies to:` line.
#ifndef EV_BUF_H
#define EV_BUF_H
#include <stdint.h>
#include <stddef.h>

/* C linkage: EV_buf.c is compiled as C, and a caller may be C++. Without this a
   C++ caller would mangle `ev_buf_free(void**)` and fail to find the C symbol
   `_ev_buf_free`. */
#ifdef __cplusplus
extern "C" {
#endif

/* Provide exactly `new_cap` slots, preserving the first `live`. There is no
   growth policy here: the caller has already decided the number.

   Does:    gives `*heap` exactly `new_cap` slots, keeping the first `live`; zeroes the rest.
   When:    growing a block whose new capacity the caller already chose.
   Expects: heap:       the address of the caller's block pointer; `*heap` is NULL
                        when there is no block yet.
            old_cap:    the slots the block holds now.
            new_cap:    the slots the caller wants.
            live:       the slots to carry over, counted from the first.
            esz/ealign: one element's size and alignment in bytes. An over-aligned
                        element (a SIMD value, a 32-byte-aligned STRUCT) gets a
                        block at that alignment.
   Returns: 0 already fits (it never shrinks), 1 allocated, -1 refused.
   Frees:   the old block, after copying the `live` slots out of it.
   Fails:   -1 only when a byte count overflows; `*heap` is unchanged.
   Panics:  out of memory (EV_memory.h's choice; never -1).
   */
int ev_buf_resize(void** heap, int64_t old_cap, int64_t new_cap, int64_t live,
                  size_t esz, size_t ealign);

/* Free the block, if there is one, and NULL the pointer. It frees bytes only:
   the caller releases any elements that own something before calling this.
   NULLing the pointer is what makes a second call, or a call on a moved-from
   owner, safe.

   Does:    frees the block `*heap` points at, and sets `*heap` to NULL.
   When:    an array's end of life, after its elements are released.
   Expects: heap: the address of the caller's block pointer; `*heap` may be NULL.
   Returns: nothing.
   Frees:   the block only; elements must be released first.
   Fails:   never; idempotent.
   Panics:  never.
   */
void ev_buf_free(void** heap);

#ifdef __cplusplus
}
#endif

#endif
