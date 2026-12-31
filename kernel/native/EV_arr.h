/* EV_arr.h — the array substrate: one non-generic descriptor, one C policy.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * WHAT THIS IS. The storage under every Envzn array: one descriptor for every
 * element type and every array spelling. kernel/src/NativeArray.ev and
 * NativeNdArray.ev bind these functions. The compiler knows the element type at
 * each use, so the element's size is an argument here, never a type parameter.
 *
 * THE LAYERING RULE, and it is the whole design:
 *
 *     anything that reads an element is the caller's, written per element type;
 *     anything that only counts slots is a call into this file.
 *
 * So the functions in the first half of this file never touch an element. Deep
 * clone, release on overwrite, teardown and filling a gap with EMPTY are the
 * caller's. The second half takes the element's facts (`EvElem`, below) as
 * function pointers, so one C function can serve every element type.
 *
 * WIDTHS ARE int64, AND THE CEILING IS ON BYTES. `length` and `capacity` are 64
 * bits wide. A slot ceiling at that width is not a bound, because
 * `capacity * esz` overflows before the slot count does, and a wrapped product
 * allocates a small block for a huge array: an out-of-bounds write, which breaks
 * the memory-safety floor (Constitution I.A). So the ceiling is
 * EV_ARR_MAX_BYTES and every check is made in bytes.
 *
 * NO INLINE STORAGE. `T[N+]` is `T[]` with a starting size of N; `T[N]` is fixed
 * and not growable, and that distinction is a compile-time fact, never a field
 * here (Constitution I.J.i). Nothing in this file has an inline region or an
 * inline capacity.
 *
 * EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
 * Does, When, Expects, Returns, Frees, Fails, Panics. "Out of memory" in a Panics
 * line means the allocator's build-time choice (EV_memory.c): report and abort by
 * default, or raise OutOfMemoryError under EV_OOM_RAISE.
 */
#ifndef EV_ARR_H
#define EV_ARR_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The 1-D descriptor `{ data, length, capacity, growAt }`, 32 bytes. Its one
   definition is `STRUCT EvArr` in kernel/src/structs.ev, which the compiler
   emits as the C struct `_EV_ENVZN_EvArr` in EV_cstructs.h (staged beside this
   header). These prototypes only need its name; EV_arr.c includes the emitted
   header for its fields. */
typedef struct _EV_ENVZN_EvArr EvArr;

/* 64 TiB, in bytes. See the header note: at int64 slot counts the byte product is
   what overflows first, so this is the only ceiling that bounds anything. */
#define EV_ARR_MAX_BYTES ((int64_t)1 << 46)

/* The 79% growth trigger for a capacity, Constitution I.J.i(g). It has two
   regimes, and both are needed: see EV_arr.c.

   Does:    the growAt slot count for capacity `cap`.
   When:    setting growAt after any capacity change.
   Expects: cap: any capacity; zero or negative gives 0.
   Returns: the trigger, in slots.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
int64_t ev_arr_grow_at_of(int64_t cap);

/* Does:    grows `a` on the geometric schedule until `needed` slots fit under 79%.
   When:    before an incremental write past the length (append, put past the end).
   Expects: a: a live EvArr. needed: >= 0. esz, ealign: the element's.
   Returns: 0 already fits, 1 grown, -1 refused.
   Frees:   the old block when it moves; its contents are carried over.
   Fails:   -1 past the byte ceiling; `a` unchanged. The caller PANICs MathError.
   Panics:  out of memory only. */
int ev_arr_grow_to_fit(EvArr* a, int64_t needed, size_t esz, size_t ealign);

/* reserve and reserveExact are two contracts, and collapsing them is quadratic.
     reserve(n)       the incremental hint. `DynamicString.append` calls it with
                      the running total on every append, so it must leave headroom
                      and the 79% trigger stays in force.
     reserveExact(n)  the stated size. The caller named the final length, so no
                      growth heuristic applies: capacity n, trigger at the whole
                      capacity and never above it.
   Treating a hint as a stated size makes every append reallocate: a JSON
   serialize measured 289 ms one way and more than three minutes the other. */

/* Does:    raises capacity to at least `n`; the 79% trigger stays in force.
   When:    an incremental size hint, such as a running total while appending.
   Expects: a: a live EvArr. n: the hint. esz, ealign: the element's.
   Returns: 0 already fits, 1 grown, -1 refused.
   Frees:   the old block when it moves; its contents are carried over.
   Fails:   -1 past the byte ceiling; `a` unchanged.
   Panics:  out of memory only. */
int ev_arr_reserve(EvArr* a, int64_t n, size_t esz, size_t ealign);

/* Does:    sizes capacity to n + 1 and sets the trigger to the whole capacity.
   When:    the final length is stated (CREATE(n), a terminal fill); never for appends.
   Expects: a: a live EvArr. n: >= 0. esz, ealign: the element's.
   Returns: 0 already fits, 1 grown, -1 refused.
   Frees:   the old block when it moves; its contents are carried over.
   Fails:   -1 for a negative n or past the byte ceiling; the caller PANICs MathError.
   Panics:  out of memory only. */
int ev_arr_reserve_exact(EvArr* a, int64_t n, size_t esz, size_t ealign);

/* ── Bulk operations on bytes ────────────────────────────────────────────────
 *
 * The forms for a blittable element, one whose value is its bytes. Each of these
 * only counts slots and moves bytes, which is the layering rule. An element that
 * owns something goes through the element-wise forms further down; an element
 * type not yet known to be blittable must be treated as one that is not.
 *
 * These own `length`, unlike the reservation calls above, which only touch
 * capacity. A caller that adjusted length itself after calling one of these would
 * be the second owner of that field. */

/* Does:    compares two arrays' lengths and bytes.
   When:    equality of a blittable element type; padding is the caller's problem.
   Expects: a, b: arrays, or NULL. esz: the element's size.
   Returns: 1 equal, 0 not.
   Frees:   nothing.
   Fails:   never; NULL against non-NULL is 0.
   Panics:  never. */
int  ev_arr_equals_bytes(const EvArr* a, const EvArr* b, size_t esz);

/* Sizes `dst` with reserve, not reserveExact: a copy followed by appends must not
   reallocate on every append.

   Does:    replaces dst's contents with the bytes of src's first `n` elements.
   When:    copyTo for a blittable element; nothing owned is cloned.
   Expects: src, dst: live arrays. 0 <= n <= src's length. esz, ealign: the element's.
   Returns: 0 fit already, 1 dst reallocated, -1 refused.
   Frees:   dst's old block when it moves; dst's old elements are overwritten, not dropped.
   Fails:   -1 for NULL, a bad `n`, or past the byte ceiling.
   Panics:  out of memory only. */
int  ev_arr_copy_to_bytes(const EvArr* src, EvArr* dst, int64_t n,
                          size_t esz, size_t ealign);

/* Does:    appends the bytes of every element of `src` to `dst`.
   When:    appendRange for a blittable element; grows on the ordinary schedule.
   Expects: dst, src: live arrays; they may be the same. esz, ealign: the element's.
   Returns: 0 done without growth, 1 grown, -1 refused.
   Frees:   dst's old block when it moves.
   Fails:   -1 for NULL, a length overflow, or past the byte ceiling.
   Panics:  out of memory only. */
int  ev_arr_append_range_bytes(EvArr* dst, const EvArr* src, size_t esz, size_t ealign);

/* Does:    appends the bytes of src's elements `off ..< off + n` to `dst`.
   When:    appendRange(other, off, n) for a blittable element; grows on the
            ordinary schedule.
   Expects: dst, src: live arrays; they may be the same. off, n: any values
            (checked against src's length). esz, ealign: the element's.
   Returns: 0 done without growth, 1 grown, -1 refused.
   Frees:   dst's old block when it moves.
   Fails:   -1 for NULL, a window outside src, a length overflow, or past the
            byte ceiling.
   Panics:  out of memory only. */
int  ev_arr_append_window_bytes(EvArr* dst, const EvArr* src, int64_t off, int64_t n,
                                size_t esz, size_t ealign);

/* Does:    removes slot `i`: slides the tail down one, zeroes the vacated last slot.
   When:    remove(i) after the caller has already released element `i`.
   Expects: a: a live array. i: any index (checked). esz: the element's.
   Returns: 0 removed, -1 out of range.
   Frees:   nothing. An owning element not released first leaks (it is never freed twice).
   Fails:   -1 for NULL or `i` out of range; `a` unchanged.
   Panics:  never. */
int  ev_arr_remove_bytes(EvArr* a, int64_t i, size_t esz);

/* Does:    exchanges slots `i` and `j` byte for byte.
   When:    swap(i, j) for any element: an owner changes address, never owner.
   Expects: a: a live array. i, j: any indexes (checked). esz: the element's.
   Returns: 0 swapped, -1 an index out of range.
   Frees:   nothing; nothing is cloned or dropped.
   Fails:   -1 for an index out of range.
   Panics:  never. */
int  ev_arr_swap_bytes(EvArr* a, int64_t i, int64_t j, size_t esz);

/* ── The cell operations: every element read and write of NativeArray ───────
 *
 * The calls behind `OPERATOR []`, `OPERATOR []=` and every body in
 * NativeArray.ev that reaches an element. They move bytes and nothing else: no
 * element's code runs here, so a value is dropped, cloned and compared in Envzn,
 * by the caller. None checks `i`: the operator that calls it has. `ealign` rides
 * along so each binding matches its prototype, parameter for parameter; only a
 * call that may grow uses it. */

/* Does:    the address of cell `i`: the borrow `a[i]` returns.
   When:    reading an element, after the caller's bounds check.
   Expects: a: a live array. i: in range (unchecked). esz, ealign: the element's.
   Returns: a pointer into a's block; invalid after any growth.
   Frees:   nothing; the cell stays a's.
   Fails:   never; an unchecked out-of-range `i` is undefined behaviour.
   Panics:  never. */
void* ev_arr_at(const EvArr* a, int64_t i, size_t esz, size_t ealign);

/* A REFERENCE is never formed to an EMPTY cell, so a class element's presence is a
   fact about the cell, read here, never a test on the borrow.

   Does:    whether cell `i` holds a value: any non-zero byte.
   When:    before borrowing a cell that may be EMPTY.
   Expects: a: a live array. i: in range (unchecked). esz: the element's.
   Returns: 1 holds a value, 0 EMPTY (all zero bytes).
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
int32_t ev_arr_present(const EvArr* a, int64_t i, size_t esz);

/* Does:    moves `esz` bytes from `value` into cell `i`; grows past the end.
   When:    `a[i] = v`, after the cell's live value has been taken out.
   Expects: a: a live array. i: >= 0. value: `esz` readable bytes.
   Returns: 0 stored, -1 cannot grow.
   Frees:   the old block when it grows. The cell's old value is overwritten, never dropped.
   Fails:   -1 past the byte ceiling. Cells between the old length and `i` read EMPTY.
   Panics:  out of memory only. */
int   ev_arr_put(EvArr* a, int64_t i, const void* value, size_t esz, size_t ealign);

/* `out` is last: the binding is `RETURNS T`, which crosses as a trailing
   out-pointer because C cannot return a value whose size only the caller knows.

   Does:    moves cell `i`'s bytes to `out` and zeroes the cell (EMPTY).
   When:    taking an element out (a move); the length is unchanged.
   Expects: a: a live array. i: in range (unchecked). out: `esz` writable bytes.
   Returns: nothing; the value lands in `out`.
   Frees:   nothing; ownership moves to `out`.
   Fails:   never; an unchecked out-of-range `i` is undefined behaviour.
   Panics:  never. */
void  ev_arr_take(EvArr* a, int64_t i, size_t esz, size_t ealign, void* out);

/* ── The N-D array: a different descriptor, and no policy at all ─────────────
 *
 * N-D has no `length`, no `capacity` and no `growAt`: three of `EvArr`'s four
 * fields would be dead or wrong there. And it needs no growth policy, because
 * `reshapeTo` requires the element count to be unchanged: it re-extents the
 * descriptor and never reallocates or moves data. So an N-D array sizes its
 * storage exactly once, at construction, and never touches `ev_arr_*`. The two
 * descriptors cannot be merged.
 *
 * STRIDES ARE int64. A stride is a product of extents (`strides[k]` is the
 * product of `dims[0..k-1]`), so a cell count that needs 64 bits implies a
 * stride that needs them too. With `dims = [100000, 100000, 2]` the last stride
 * is 10^10; stored in 32 bits it would truncate and index the wrong memory, an
 * out-of-bounds access. `dims` stay int32: a single extent is a dimension
 * someone wrote down, and int32 is ample for one. Only the products widen. */
#define EV_ND_MAX_RANK 15  /* the highest rank; 12 bytes per rank, so an EvNdArr is 200 bytes */

/* `{ data, count, rank, dims[15], strides[15] }`, 200 bytes. Its one definition is
   `STRUCT EvNdArr` in kernel/src/structs.ev, emitted as `_EV_ENVZN_EvNdArr` in
   EV_cstructs.h; `dims` holds EV_ND_MAX_RANK extents (EV_arr.c asserts it). */
typedef struct _EV_ENVZN_EvNdArr EvNdArr;

/* There is no grow counterpart, on purpose: see the note above.

   Does:    computes count and column-major strides from `dims`, then allocates zeroed cells.
   When:    once, when an N-D array is constructed.
   Expects: a: an EvNdArr holding no block. rank: 1..15. dims: each >= 0. esz, ealign.
   Returns: 1 allocated (an empty extent too), -1 refused.
   Frees:   nothing. A block `a` already held is overwritten, not freed.
   Fails:   -1 for a rank out of range, a negative extent, or past the byte ceiling.
   Panics:  out of memory only. */
int ev_ndarr_alloc(EvNdArr* a, int32_t rank, const int32_t* dims,
                   size_t esz, size_t ealign);

/* Does:    frees the block and zeroes count and rank.
   When:    an N-D array's end of life, after its cells are released.
   Expects: a: an EvNdArr, or NULL.
   Returns: nothing.
   Frees:   the block only; owning cells must be released first.
   Fails:   never; idempotent.
   Panics:  never. */
void ev_ndarr_free(EvNdArr* a);

/* Does:    exchanges flat cells `i` and `j` (column-major) byte for byte.
   When:    swapping two N-D cells; nothing is cloned or dropped.
   Expects: a: a live array. i, j: in range (unchecked). esz: the element's.
   Returns: nothing.
   Frees:   nothing.
   Fails:   never; unchecked out-of-range indexes are undefined behaviour.
   Panics:  never. */
void ev_ndarr_swap_bytes(EvNdArr* a, int64_t i, int64_t j, size_t esz);

/* The N-D cell operations, NativeNdArray's twins of ev_arr_at / _put / _take: cell
   `c` is flat and column-major, and the caller has checked it against `count`.
   Every cell exists from the alloc on (zeroed: EMPTY), so a put never grows; it
   overwrites, and a caller replacing a live value takes it out first. */

/* Does:    the address of flat cell `c`.
   When:    reading an N-D element, after the caller's bounds check.
   Expects: a: a live array. c: in range (unchecked). esz, ealign: the element's.
   Returns: a pointer into a's block.
   Frees:   nothing; the cell stays a's.
   Fails:   never; an unchecked out-of-range `c` is undefined behaviour.
   Panics:  never. */
void* ev_ndarr_at(const EvNdArr* a, int64_t c, size_t esz, size_t ealign);

/* Does:    whether flat cell `c` holds a value: any non-zero byte.
   When:    before borrowing an N-D cell that may be EMPTY.
   Expects: a: a live array. c: in range (unchecked). esz: the element's.
   Returns: 1 holds a value, 0 EMPTY (all zero bytes).
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
int32_t ev_ndarr_present(const EvNdArr* a, int64_t c, size_t esz);

/* Does:    moves `esz` bytes from `value` into flat cell `c`; never grows.
   When:    writing an N-D cell, after its live value has been taken out.
   Expects: a: a live array. c: in range (unchecked). value: `esz` readable bytes.
   Returns: nothing.
   Frees:   nothing. The cell's old value is overwritten, never dropped.
   Fails:   never; an unchecked out-of-range `c` is undefined behaviour.
   Panics:  never. */
void  ev_ndarr_put(EvNdArr* a, int64_t c, const void* value, size_t esz, size_t ealign);

/* Does:    moves flat cell `c`'s bytes to `out` and zeroes the cell (EMPTY).
   When:    taking an N-D element out (a move).
   Expects: a: a live array. c: in range (unchecked). out: `esz` writable bytes.
   Returns: nothing; the value lands in `out`.
   Frees:   nothing; ownership moves to `out`.
   Fails:   never; an unchecked out-of-range `c` is undefined behaviour.
   Panics:  never. */
void  ev_ndarr_take(EvNdArr* a, int64_t c, size_t esz, size_t ealign, void* out);

/* Element release happens in the caller's teardown before this: this call only
   frees bytes.

   Does:    frees the block and zeroes length, capacity and growAt.
   When:    an array's end of life, once its owning elements are released.
   Expects: a: an EvArr, or NULL.
   Returns: nothing.
   Frees:   the block only; owning elements must be released first.
   Fails:   never; idempotent, so a moved-from descriptor tears down safely.
   Panics:  never. */
void ev_arr_free(EvArr* a);

/* ── The per-element facts ───────────────────────────────────────────────────
   Everything this file and the `NativeArray` bodies need to know about `T`. The
   compiler fills one in for each element type, from the type's layout and its
   operations. Envzn has no developer-facing SIZEOF, because nothing else needs
   one.
     esz, ealign     the slot's size and alignment (every ev_arr_* call takes them)
     owning          a slot holds a handle: released on clear / drop, cloned on copy
     byte_eq         equality is one memcmp (a unique object representation)
     zero_is_empty   zero bytes are a constructed empty element. True for handles
                     and scalars; false for an element whose slots must be
                     constructed before use
     drop            release one slot (owning only)
     clone           the element's own copy: a deep clone, a retain for SHARED,
                     field by field for a struct with an owning field
     eq              element equality when not byte_eq                            */
typedef struct EvElem {
    size_t esz;
    size_t ealign;
    int    owning;
    int    byte_eq;
    int    zero_is_empty;
    void (*drop)(void* slot);
    void (*clone)(void* dst, const void* src);
    int  (*eq)(const void* a, const void* b);
} EvElem;

/* The one operation an Envzn body could not otherwise say: moving an owning
   element's bits without cloning or dropping it (swap, remove).

   Does:    moves `n` slots' bits from `from` to `to` (memmove; ranges may overlap).
   When:    moving owning slots without clone or drop.
   Expects: to, from: slot addresses. n: a slot count. esz: the element's.
   Returns: nothing.
   Frees:   nothing; the handles change address, not owner.
   Fails:   never; n <= 0, or to == from, does nothing.
   Panics:  never. */
void ev_arr_relocate(void* to, const void* from, int64_t n, size_t esz);

/* A dropped handle reads as EMPTY, never as a dangling pointer.

   Does:    drops each non-EMPTY slot in [from, to), then zeroes every slot.
   When:    releasing a run of slots (owning elements; others are just zeroed).
   Expects: base: slot 0, or NULL. from, to: slot indexes. e: the element's facts.
   Returns: nothing.
   Frees:   each owning element, through e->drop.
   Fails:   never; NULL `base` or an empty range does nothing.
   Panics:  only if e->drop panics. */
void ev_arr_drop_range(void* base, int64_t from, int64_t to, const EvElem* e);

/* Does:    drops every live element, then frees the block (ev_arr_free).
   When:    an array's end of life.
   Expects: a: a live array. e: the element's facts.
   Returns: nothing.
   Frees:   every owning element (e->drop) and the block.
   Fails:   never; idempotent, because a dropped descriptor is all zero.
   Panics:  only if e->drop panics. */
void ev_arr_drop(EvArr* a, const EvElem* e);

/* ── The element-wise 1-D operations NativeArray's methods are thin over ────
 * The heavy lifting is here, in C. Each takes the element's facts, so one C
 * function serves every T, compiled once into libENVZN.
 *
 * A clone function may PANIC (a user class's clone()). The panic unwinds through
 * these frames, which run no cleanup, so every loop leaves the array valid after
 * each element: `length` counts exactly the slots that hold a live element, and
 * every slot past it is zero. Nothing is leaked and nothing is dropped twice.
 *
 * Return codes: 0 done, 1 done and the block was (re)allocated, -1 refused (an
 * index or count out of range, or past the byte ceiling; the caller PANICs). */

/* Does:    drops every live element and sets the length to 0; keeps the block.
   When:    clear() on an array whose elements may own.
   Expects: a: a live array. e: the element's facts.
   Returns: nothing.
   Frees:   every owning element (e->drop); not the block.
   Fails:   never.
   Panics:  only if e->drop panics. */
void ev_arr_clear(EvArr* a, const EvElem* e);

/* Does:    zeroes the live cells in one memset.
   When:    clear() for a value element (a ValuePrimitive T): nothing to drop.
   Expects: a: a live array. esz: the element's.
   Returns: nothing.
   Frees:   nothing. The length is unchanged; the caller resets it.
   Fails:   never.
   Panics:  never. */
void ev_arr_zero_live(EvArr* a, size_t esz);

/* Does:    moves element `i` to `out`, slides the tail down, length minus one.
   When:    remove(i) that returns the element; right for every T (bits only).
   Expects: a: a live array. i: in range (unchecked). out: `esz` writable bytes.
   Returns: nothing; the element lands in `out`.
   Frees:   nothing; ownership moves to `out`.
   Fails:   never; an unchecked out-of-range `i` is undefined behaviour.
   Panics:  never. */
void ev_arr_take_remove(EvArr* a, int64_t i, size_t esz, size_t ealign, void* out);

/* Does:    compares lengths, then every element: one memcmp if byte_eq, else e->eq.
   When:    equals() for any element type.
   Expects: a, b: live arrays. e: the element's facts.
   Returns: 1 equal, 0 not.
   Frees:   nothing.
   Fails:   never.
   Panics:  only if e->eq panics. */
int  ev_arr_equals(const EvArr* a, const EvArr* b, const EvElem* e);

/* Does:    makes `dst` a copy of src's first `n` elements, cloning each that owns.
   When:    copyTo, or a deep copy of an array.
   Expects: src, dst: live arrays; they may be the same. 0 <= n <= src's length. e.
   Returns: 0 done, 1 dst reallocated, -1 refused.
   Frees:   dst's old elements (e->drop); its old block when it moves.
   Fails:   -1 for a bad `n`, or past the byte ceiling (dst is then empty).
   Panics:  if e->clone panics (dst stays valid); out of memory. */
int  ev_arr_copy_to(const EvArr* src, EvArr* dst, int64_t n, const EvElem* e);

/* Does:    appends a copy of every element of `src` to `dst`.
   When:    appendRange for any element type; grows on the ordinary schedule.
   Expects: dst, src: live arrays; `src` may be `dst`. e: the element's facts.
   Returns: 0 done without growth, 1 grown, -1 refused.
   Frees:   dst's old block when it moves.
   Fails:   -1 for a length overflow or past the byte ceiling; dst unchanged.
   Panics:  if e->clone panics (dst stays valid); out of memory. */
int  ev_arr_append_range(EvArr* dst, const EvArr* src, const EvElem* e);

/* Does:    exchanges slots `i` and `j` by relocation.
   When:    swap(i, j) for any element type; no clone, no drop.
   Expects: a: a live array. i, j: any indexes (checked). e: the element's facts.
   Returns: 0 swapped, -1 an index out of range.
   Frees:   nothing.
   Fails:   -1 for an index out of range.
   Panics:  never. */
int  ev_arr_swap(EvArr* a, int64_t i, int64_t j, const EvElem* e);

/* Does:    removes element `i` into `out` (or drops it), slides the tail down.
   When:    remove(i), keeping the element (`out`) or discarding it (NULL).
   Expects: a: a live array. i: any index (checked). out: a slot, or NULL. e.
   Returns: 0 removed, -1 out of range.
   Frees:   out's old value (e->drop); element `i` itself when `out` is NULL.
   Fails:   -1 for `i` out of range; `a` unchanged.
   Panics:  only if e->drop panics. */
int  ev_arr_remove(EvArr* a, int64_t i, void* out, const EvElem* e);

/* ── The element-wise N-D operations NativeNdArray is thin over ──────────────
 * The same contract as the 1-D group above: the element's facts, one C function
 * for every T, and a valid array after every cell (a clone may PANIC). */

/* Does:    drops every cell, then frees the block (ev_ndarr_free).
   When:    an N-D array's end of life.
   Expects: a: a live array. e: the element's facts.
   Returns: nothing.
   Frees:   every owning cell (e->drop) and the block.
   Fails:   never; idempotent.
   Panics:  only if e->drop panics. */
void    ev_ndarr_drop(EvNdArr* a, const EvElem* e);

/* Does:    the extent of axis `k`.
   When:    reading one dimension of an N-D array.
   Expects: a: a live array. k: any axis number.
   Returns: the extent, or -1 when `k` is not an axis.
   Frees:   nothing.
   Fails:   -1 for an axis out of range.
   Panics:  never. */
int32_t ev_ndarr_dim(const EvNdArr* a, int32_t k);

/* Does:    the stride of axis `k`, in cells.
   When:    reading one stride of an N-D array.
   Expects: a: a live array. k: any axis number.
   Returns: the stride, or -1 when `k` is not an axis.
   Frees:   nothing.
   Fails:   -1 for an axis out of range.
   Panics:  never. */
int64_t ev_ndarr_stride(const EvNdArr* a, int32_t k);

/* Does:    makes every cell a copy of `*v`, dropping each old value first.
   When:    fill(v) on an N-D array.
   Expects: a: a live array. v: one element's bytes. e: the element's facts.
   Returns: nothing.
   Frees:   every old cell value (e->drop).
   Fails:   never.
   Panics:  if e->drop or e->clone panics (the cells stay valid). */
void    ev_ndarr_fill(EvNdArr* a, const void* v, const EvElem* e);

/* Does:    exchanges the cells at coordinates `p` and `q`.
   When:    swap by coordinates on an N-D array; no clone, no drop.
   Expects: a: a live array. p, q: one coordinate per axis each (checked). e.
   Returns: 0 swapped, -1 a coordinate outside its axis.
   Frees:   nothing.
   Fails:   -1 for a coordinate outside its axis.
   Panics:  never. */
int     ev_ndarr_swap(EvNdArr* a, const int64_t* p, const int64_t* q, const EvElem* e);

/* Does:    re-extents the array without moving a cell.
   When:    reshapeTo, with the same rank and the same cell count.
   Expects: a: a live array. rank: a's rank. dims: each >= 0.
   Returns: 1 done, 0 refused (a different cell count), -1 bad rank or extent.
   Frees:   nothing.
   Fails:   0 or -1; `a` unchanged.
   Panics:  never. */
int     ev_ndarr_reshape(EvNdArr* a, int32_t rank, const int32_t* dims);

/* Does:    makes `dst` a deep copy of `src`, cloning each cell that owns.
   When:    copying an N-D array.
   Expects: src, dst: live arrays. e: the element's facts.
   Returns: 1 copied, 0 when src is dst, -1 refused.
   Frees:   dst's old cells (e->drop) and its old block.
   Fails:   -1 past the byte ceiling (dst is then empty).
   Panics:  if e->clone panics (dst stays valid); out of memory. */
int     ev_ndarr_copy(const EvNdArr* src, EvNdArr* dst, const EvElem* e);

/* Does:    compares extents, then every cell: one memcmp if byte_eq, else e->eq.
   When:    equals() on two N-D arrays.
   Expects: a, b: live arrays. e: the element's facts.
   Returns: 1 the same extents and every cell equal, 0 not.
   Frees:   nothing.
   Fails:   never.
   Panics:  only if e->eq panics. */
int     ev_ndarr_equals(const EvNdArr* a, const EvNdArr* b, const EvElem* e);

/* ── Proven access: the counters ─────────────────────────────────────────────
   When the compiler proves an index in range (a read inside a counted loop, a
   write in a loop that fills an array to its stated size, the length store after
   that loop), it emits the access with no bounds check. Such an access goes
   through the inline helpers `_ev_arr_proven_at` / `_ev_arr_write_proven_at` /
   `_ev_arr_set_filled` (EV_numeric.hpp), or through the C entry points below.
   Under -DEV_VERIFY_ELISION both forms check anyway and count into these
   counters. The counters are defined in every build (EV_arr.c), so a module built
   with the flag and a library built without it share one set. A violating write
   lands in the per-thread scratch cell, so the heap survives to print the
   counts. */
extern unsigned long long ev_arr_bounds_checked;
extern unsigned long long ev_arr_bounds_violations;
extern unsigned long long ev_arr_fill_writes;

/* Does:    returns this thread's zeroed scratch cell (256 bytes).
   When:    under EV_VERIFY_ELISION, where a violating proven write lands instead.
   Expects: esz: at most 256.
   Returns: the cell; static storage, reused per call.
   Frees:   nothing.
   Fails:   aborts the process when esz > 256.
   Panics:  never; it aborts instead. */
void* ev_arr__scratch_cell(size_t esz);

/* The proven-access cells as C entry points, for a caller that cannot use the
   inline helpers. The same bodies, the same counters and the same
   EV_VERIFY_ELISION behaviour as `_ev_arr_proven_at` / `_ev_ndarr_proven_at` /
   `_ev_arr_write_proven_at` / `_ev_arr_set_filled` in EV_numeric.hpp. */

/* Does:    the address of cell `i`, unchecked; counted under EV_VERIFY_ELISION.
   When:    a read the compiler proved in range.
   Expects: a: a live array. i: proven in range. esz: the element's.
   Returns: a pointer into a's block.
   Frees:   nothing.
   Fails:   never; a violation is only counted (EV_VERIFY_ELISION).
   Panics:  never. */
void* ev_arr_proven_at(const EvArr* a, int64_t i, size_t esz);

/* Does:    the address of the cell at coordinates `c`, unchecked.
   When:    an N-D read the compiler proved in range.
   Expects: a: a live array. c: `rank` coordinates, proven in range. esz.
   Returns: a pointer into a's block.
   Frees:   nothing.
   Fails:   never; a violation is only counted (EV_VERIFY_ELISION).
   Panics:  never. */
void* ev_ndarr_proven_at(const EvNdArr* a, const int64_t* c, int32_t rank, size_t esz);

/* Does:    the address to write cell `i`, unchecked.
   When:    a write the compiler proved within capacity (a loop that fills to a stated size).
   Expects: a: a live array. i: proven below capacity. esz: the element's.
   Returns: the cell; the scratch cell for a violation under EV_VERIFY_ELISION.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
void* ev_arr_write_proven_at(EvArr* a, int64_t i, size_t esz);

/* Does:    sets the length to `n`, clamped to [0, capacity].
   When:    after a proven fill loop has written slots [0, n).
   Expects: a: a live array. n: the number of slots written.
   Returns: nothing.
   Frees:   nothing.
   Fails:   never; an out-of-range `n` is clamped.
   Panics:  never. */
void  ev_arr_set_filled(EvArr* a, int64_t n);

#ifdef __cplusplus
}
#endif

#endif /* EV_ARR_H */
