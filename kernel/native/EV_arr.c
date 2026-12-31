/* EV_arr.c — the array substrate and its growth policy, in C. See EV_arr.h for
 * what this is; every public function's contract is there.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * The policy lives here, compiled into libENVZN as real symbols that emitted
 * code calls by name: one readable copy, and the growth schedule is the part
 * that must stay adjustable as Envzn reaches new platforms.
 */
#include "EV_arr.h"
#include "EV_cstructs.h"   /* EvArr's fields: STRUCT EvArr in structs.ev */
#include "EV_buf.h"
#include "EV_ckarith_native.h"

#include <stdlib.h>
#include <string.h>

/* The threshold has two regimes and needs both (Constitution I.J.i(g)).
 *
 * Neither form is right everywhere. Divide-first is exactly zero below capacity
 * 100, which would make `reserve(n)` below 100 worse than a no-op. Multiply-first
 * is exact, and at int64 it cannot overflow within any capacity this file
 * permits (the byte ceiling caps a char8 array at 2^46 slots, and 79 * 2^46 is
 * nowhere near INT64_MAX).
 *
 * The split is kept because the divide-first branch is what produces the
 * schedule `4 12 20 30 45 67 100 150 225 337 505` above 225, and that schedule
 * is the one the Constitution documents. Using the exact form everywhere would
 * change it.
 *
 * The contract is in EV_arr.h.
 */
int64_t ev_arr_grow_at_of(int64_t cap) {
    if (cap <= 0) { return 0; }
    return cap <= 225 ? (79 * cap) / 100
                      : (cap / 100) * 79;
}

/* The most slots an array of this element size may have, from the byte ceiling.

   Does:    EV_ARR_MAX_BYTES divided by the element size.
   When:    before any capacity is accepted.
   Expects: esz: the element's size; 0 gives the byte ceiling itself.
   Returns: the slot ceiling.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
static int64_t ev_arr__max_cap(size_t esz) {
    return esz == 0 ? EV_ARR_MAX_BYTES : EV_ARR_MAX_BYTES / (int64_t)esz;
}

/* Provide exactly `want` slots, preserving the first `live`.
 *
 * It delegates to the storage floor. `EV_buf` moves bytes and knows nothing
 * about growth, while everything in this file is policy and never touches an
 * allocator. Keeping the bytes in one place is what lets the policy be read and
 * changed on its own, and it keeps one copy of the alignment handling, which is
 * subtle (an over-aligned element needs C11 aligned_alloc, since plain malloc
 * guarantees only max_align_t).
 *
 * Does:    gives `a` a block of exactly `want` slots and records the capacity.
 * When:    every growth and reservation in this file.
 * Expects: a: a live EvArr. want: the new capacity. live: the slots to keep.
 *          esz, ealign: the element's.
 * Returns: 0 already fits, 1 resized, -1 refused.
 * Frees:   the old block, after the live slots are copied out.
 * Fails:   -1 past the byte ceiling; `a` is unchanged.
 * Panics:  out of memory only. */
static int ev_arr__resize(EvArr* a, int64_t want, int64_t live,
                          size_t esz, size_t ealign) {
    if (want <= a->capacity) { return 0; }
    if (want > ev_arr__max_cap(esz)) { return -1; }
    int r = ev_buf_resize(&a->data, a->capacity, want, live, esz, ealign);
    if (r > 0) { a->capacity = want; }
    return r;
}

/* The contract is in EV_arr.h. */
int ev_arr_grow_to_fit(EvArr* a, int64_t needed, size_t esz, size_t ealign) {
    const int64_t max_cap = ev_arr__max_cap(esz);
    if (needed > max_cap) { return -1; }

    /* The termination condition is the load factor, not the capacity.
     *
     * Growth continues until the array is under its 79% trigger, not merely
     * until the slot fits. A loop that tested `cap < needed` would stop one step
     * early: after 26 contiguous writes it would reach capacity 30 where the
     * schedule says 45, and the very next write would grow again. */
    int64_t cap = a->capacity, grow_at = a->growAt;
    while (cap == 0 || needed > grow_at) {
        if (cap == max_cap) {
            /* At the ceiling: fits or fails, but never spins. Without this
               `break`, a `needed` that fits the capacity yet exceeds the 79%
               trigger would loop forever. */
            if (needed > cap) { return -1; }
            break;
        }
        if (cap == 0) {
            cap = 4;                       /* the seed of the documented schedule */
        } else {
            /* The bump saturates. If `cap += max(cap/2, 8)` overflowed, growAt
               would turn negative, `needed > growAt` would stay true, and the
               loop would never end. Signed overflow is undefined behaviour in C,
               not something to catch, so the bump is clamped to the ceiling. */
            int64_t d = cap / 2;
            if (d < 8) { d = 8; }
            if (cap > max_cap - d) { cap = max_cap; }
            else                   { cap += d; }
        }
        grow_at = ev_arr_grow_at_of(cap);
    }
    if (cap == a->capacity) { return 0; }
    int r = ev_arr__resize(a, cap, a->length, esz, ealign);
    if (r < 0) { return -1; }
    a->growAt = ev_arr_grow_at_of(a->capacity);
    return r;
}

/* The contract is in EV_arr.h. */
int ev_arr_reserve(EvArr* a, int64_t n, size_t esz, size_t ealign) {
    /* Incremental: leave headroom and keep the 79% trigger in force. */
    if (n <= a->capacity) { return 0; }
    int r = ev_arr__resize(a, n, a->length, esz, ealign);
    if (r < 0) { return -1; }
    a->growAt = ev_arr_grow_at_of(a->capacity);
    return r;
}

/* The contract is in EV_arr.h. */
int ev_arr_reserve_exact(EvArr* a, int64_t n, size_t esz, size_t ealign) {
    /* Stated size: the caller named the final length, so no growth heuristic
       applies. The trigger is the whole capacity, and never above it.
     *
     * Capacity is n + 1, not n. The extra slot is load-bearing, not slack: it
     * is the `CREATE(N)` reservation exemption of Constitution I.J.i(g), which
     * the text classes are built on. DynamicString and DynamicByteBuffer both
     * reserve their stated size and then rely on one spare, so a write at the
     * stated length does not reallocate. */
    /* A negative stated size is refused, never clamped to 0: the caller PANICs
       MathError. */
    if (n < 0) { return -1; }
    int64_t want;
    if (ev_ck_add_i64(n, 1, &want)) { return -1; }
    /* The early return still sets the stated-size trigger: an incremental
       reserve() may have left the 79% one, and the writes the caller just sized
       for would regrow. */
    if (want <= a->capacity) { a->growAt = a->capacity; return 0; }
    int r = ev_arr__resize(a, want, a->length, esz, ealign);
    if (r < 0) { return -1; }
    a->growAt = a->capacity;
    return r;
}

/* The contract is in EV_arr.h. */
int ev_arr_equals_bytes(const EvArr* a, const EvArr* b, size_t esz) {
    if (a == b) { return 1; }
    if (a == NULL || b == NULL) { return 0; }
    if (a->length != b->length) { return 0; }
    if (a->length == 0) { return 1; }
    size_t bytes;
    if (ev_ck_bytes(a->length, esz, &bytes)) { return 0; }
    return memcmp(a->data, b->data, bytes) == 0 ? 1 : 0;
}

/* The contract is in EV_arr.h. */
int ev_arr_copy_to_bytes(const EvArr* src, EvArr* dst, int64_t n,
                         size_t esz, size_t ealign) {
    if (src == NULL || dst == NULL) { return -1; }
    if (n < 0 || n > src->length) { return -1; }
    /* `reserve`, not `reserveExact`: reserveExact sets the trigger to the whole
       capacity, so a builder that copies and then appends would reallocate on
       every append (EV_arr.h gives the measurement). copyTo is a general
       primitive, not a terminal fill. */
    int r = ev_arr_reserve(dst, n, esz, ealign);
    if (r < 0) { return -1; }
    if (n > 0) {
        size_t bytes;
        if (ev_ck_bytes(n, esz, &bytes)) { return -1; }
        memcpy(dst->data, src->data, bytes);
    }
    dst->length = n;
    return r;
}

/* The contract is in EV_arr.h. */
int ev_arr_append_range_bytes(EvArr* dst, const EvArr* src, size_t esz, size_t ealign) {
    if (dst == NULL || src == NULL) { return -1; }
    if (src->length == 0) { return 0; }
    int64_t need;
    if (ev_ck_add_i64(dst->length, src->length, &need)) { return -1; }
    /* grow_to_fit, not reserve_exact: an append is incremental by definition and
       must leave the 79% trigger in force, or a loop of appends is quadratic. */
    int r = ev_arr_grow_to_fit(dst, need, esz, ealign);
    if (r < 0) { return -1; }
    size_t off, bytes;
    if (ev_ck_bytes(dst->length, esz, &off))    { return -1; }
    if (ev_ck_bytes(src->length, esz, &bytes))  { return -1; }
    memcpy((char*)dst->data + off, src->data, bytes);
    dst->length = need;
    return r;
}

/* The contract is in EV_arr.h. */
int ev_arr_append_window_bytes(EvArr* dst, const EvArr* src, int64_t off, int64_t n,
                               size_t esz, size_t ealign) {
    if (dst == NULL || src == NULL) { return -1; }
    if (off < 0 || n < 0 || off > src->length || n > src->length - off) { return -1; }
    if (n == 0) { return 0; }
    int64_t need;
    if (ev_ck_add_i64(dst->length, n, &need)) { return -1; }
    /* Grow first: when dst is src, growth moves the block, and the copy below reads
       src->data afresh. The window lies below the old length, so the two ranges
       never overlap. */
    int r = ev_arr_grow_to_fit(dst, need, esz, ealign);
    if (r < 0) { return -1; }
    size_t at, from, bytes;
    if (ev_ck_bytes(dst->length, esz, &at))  { return -1; }
    if (ev_ck_bytes(off, esz, &from))        { return -1; }
    if (ev_ck_bytes(n, esz, &bytes))         { return -1; }
    memcpy((char*)dst->data + at, (const char*)src->data + from, bytes);
    dst->length = need;
    return r;
}

/* The contract is in EV_arr.h. */
void* ev_arr_at(const EvArr* a, int64_t i, size_t esz, size_t ealign) {
    (void)ealign;
    return (char*)a->data + (size_t)i * esz;
}

/* The contract is in EV_arr.h. */
int ev_arr_put(EvArr* a, int64_t i, const void* value, size_t esz, size_t ealign) {
    if (i >= a->length) {
        if (ev_arr_grow_to_fit(a, i + 1, esz, ealign) < 0) { return -1; }
        a->length = i + 1;
    }
    memcpy((char*)a->data + (size_t)i * esz, value, esz);
    return 0;
}

/* The contract is in EV_arr.h. */
void ev_arr_take(EvArr* a, int64_t i, size_t esz, size_t ealign, void* out) {
    (void)ealign;
    void* cell = (char*)a->data + (size_t)i * esz;
    memcpy(out, cell, esz);
    memset(cell, 0, esz);
}

/* The contract is in EV_arr.h. */
int ev_arr_remove_bytes(EvArr* a, int64_t i, size_t esz) {
    if (a == NULL || i < 0 || i >= a->length) { return -1; }
    /* The vacated slot's offset, checked before anything moves: a refused remove
       leaves the array as it was. */
    size_t last;
    if (ev_ck_bytes(a->length - 1, esz, &last)) { return -1; }
    const int64_t tail = a->length - 1 - i;
    if (tail > 0) {
        size_t at, next, bytes;
        if (ev_ck_bytes(i, esz, &at))         { return -1; }
        if (ev_ck_bytes(i + 1, esz, &next))   { return -1; }
        if (ev_ck_bytes(tail, esz, &bytes))   { return -1; }
        /* memmove, not memcpy: the ranges overlap by construction. */
        memmove((char*)a->data + at, (char*)a->data + next, bytes);
    }
    a->length -= 1;
    /* Zero the vacated slot: after the shift it still holds the bits of the
       handle now one slot down, and every slot past the length must read EMPTY.
       A later write there assigns into it, and would drop that handle twice. */
    memset((char*)a->data + last, 0, esz);
    return 0;
}

/* The contract is in EV_arr.h. */
int ev_ndarr_alloc(EvNdArr* a, int32_t rank, const int32_t* dims,
                   size_t esz, size_t ealign) {
    if (rank < 1 || rank > EV_ND_MAX_RANK) { return -1; }

    /* Column-major: stride[k] is the product of every extent below k, computed
       and stored in int64 (see the header). A zero extent makes the whole array
       empty. */
    /* A negative extent is refused, never clamped to 0: the caller PANICs
       MathError. It is checked before the descriptor is touched. */
    for (int32_t k = 0; k < rank; k++) { if (dims[k] < 0) { return -1; } }
    int64_t c = 1;
    for (int32_t k = 0; k < rank; k++) {
        a->dims[k] = dims[k];
        a->strides[k] = c;
        const int64_t d = (int64_t)dims[k];
        if (d != 0 && c > ev_arr__max_cap(esz) / d) { return -1; }   /* would exceed the ceiling */
        c *= d;
    }
    a->rank = rank;
    a->count = c;
    a->data = NULL;
    if (c == 0) { return 1; }                 /* an empty extent owns no storage */
    return ev_buf_resize(&a->data, 0, c, 0, esz, ealign);
}

/* The contract is in EV_arr.h. */
void ev_ndarr_free(EvNdArr* a) {
    if (a == NULL) { return; }
    ev_buf_free(&a->data);
    a->count = 0;
    a->rank = 0;
}

/* The proven-access counters (EV_arr.h). Defined in every build: a module built
   with -DEV_VERIFY_ELISION counts into the library's copy. */
unsigned long long ev_arr_bounds_checked    = 0;
unsigned long long ev_arr_bounds_violations = 0;
unsigned long long ev_arr_fill_writes       = 0;

/* Where a violating proven write lands instead of the heap. One per thread, and
   256 bytes: a larger slot cannot be absorbed safely, so it stops the run and
   does not corrupt it. The contract is in EV_arr.h. */
void* ev_arr__scratch_cell(size_t esz) {
    static _Thread_local _Alignas(64) unsigned char scratch[256];
    if (esz > sizeof scratch) abort();
    memset(scratch, 0, esz);
    return scratch;
}

/* The unchecked read of an array subscript. The contract is in EV_arr.h. */
void* ev_arr_proven_at(const EvArr* a, int64_t i, size_t esz) {
#ifdef EV_VERIFY_ELISION
    ++ev_arr_bounds_checked;
    if (i < 0 || i >= a->length) ++ev_arr_bounds_violations;
#endif
    return (char*)a->data + i * (int64_t)esz;
}

/* The unchecked read of an N-D array subscript. The contract is in EV_arr.h. */
void* ev_ndarr_proven_at(const EvNdArr* a, const int64_t* c, int32_t rank, size_t esz) {
    int64_t off = 0;
#ifdef EV_VERIFY_ELISION
    ++ev_arr_bounds_checked;
    for (int32_t k = 0; k < rank; ++k) {
        if (c[k] < 0 || c[k] >= a->dims[k]) { ++ev_arr_bounds_violations; break; }
    }
#endif
    for (int32_t k = 0; k < rank; ++k) off += c[k] * a->strides[k];
    return (char*)a->data + off * (int64_t)esz;
}

/* The unchecked write to an array subscript. The contract is in EV_arr.h. */
void* ev_arr_write_proven_at(EvArr* a, int64_t i, size_t esz) {
#ifdef EV_VERIFY_ELISION
    ++ev_arr_bounds_checked;
    ++ev_arr_fill_writes;
    if (i < 0 || i >= a->capacity) {
        ++ev_arr_bounds_violations;
        return ev_arr__scratch_cell(esz);
    }
#endif
    return (char*)a->data + i * (int64_t)esz;
}

/* The length store after a proven fill loop. The contract is in EV_arr.h. */
void ev_arr_set_filled(EvArr* a, int64_t n) {
    if (n < 0) n = 0;
    if (n > a->capacity) n = a->capacity;
    a->length = n;
}

/* Frees the array's block. The contract is in EV_arr.h. */
void ev_arr_free(EvArr* a) {
    if (a == NULL) { return; }
    ev_buf_free(&a->data);       /* NULLs the pointer; idempotent by contract */
    a->length = 0;
    a->capacity = 0;
    a->growAt = 0;
}


/* ── Moving, testing and dropping slots (EV_arr.h) ───────────────────────────── */

/* The contract is in EV_arr.h. */
void ev_arr_relocate(void* to, const void* from, int64_t n, size_t esz) {
    if (n > 0 && to != from) { memmove(to, from, (size_t)n * esz); }
}

/* Does:    exchanges two slots byte for byte.
   When:    ev_arr_swap_bytes and ev_ndarr_swap_bytes.
   Expects: x, y: two slots of `esz` bytes that do not overlap.
   Returns: nothing.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
static void ev_arr__swap_slots(unsigned char* x, unsigned char* y, size_t esz) {
    for (size_t k = 0; k < esz; ++k) { unsigned char t = x[k]; x[k] = y[k]; y[k] = t; }
}

/* The contract is in EV_arr.h. */
int ev_arr_swap_bytes(EvArr* a, int64_t i, int64_t j, size_t esz) {
    if (i < 0 || j < 0 || i >= a->length || j >= a->length) { return -1; }
    if (i != j) {
        unsigned char* base = (unsigned char*)a->data;
        ev_arr__swap_slots(base + (size_t)i * esz, base + (size_t)j * esz, esz);
    }
    return 0;
}

/* The contract is in EV_arr.h. */
void ev_ndarr_swap_bytes(EvNdArr* a, int64_t i, int64_t j, size_t esz) {
    if (i == j) { return; }
    unsigned char* base = (unsigned char*)a->data;
    ev_arr__swap_slots(base + (size_t)i * esz, base + (size_t)j * esz, esz);
}

/* The contract is in EV_arr.h. */
void* ev_ndarr_at(const EvNdArr* a, int64_t c, size_t esz, size_t ealign) {
    (void)ealign;
    return (char*)a->data + (size_t)c * esz;
}

/* The contract is in EV_arr.h. */
void ev_ndarr_put(EvNdArr* a, int64_t c, const void* value, size_t esz, size_t ealign) {
    (void)ealign;
    memcpy((char*)a->data + (size_t)c * esz, value, esz);
}

/* The contract is in EV_arr.h. */
void ev_ndarr_take(EvNdArr* a, int64_t c, size_t esz, size_t ealign, void* out) {
    (void)ealign;
    void* cell = (char*)a->data + (size_t)c * esz;
    memcpy(out, cell, esz);
    memset(cell, 0, esz);
}

/* Does:    whether every byte of a slot is zero, which is how an EMPTY slot reads.
   When:    the presence tests, and before a drop.
   Expects: p: a slot of `esz` bytes.
   Returns: 1 all zero, 0 not.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
static int ev_arr__slot_is_zero(const unsigned char* p, size_t esz) {
    for (size_t i = 0; i < esz; ++i) { if (p[i]) { return 0; } }
    return 1;
}

/* The contract is in EV_arr.h. */
int32_t ev_arr_present(const EvArr* a, int64_t i, size_t esz) {
    return !ev_arr__slot_is_zero((const unsigned char*)a->data + (size_t)i * esz, esz);
}

/* The contract is in EV_arr.h. */
int32_t ev_ndarr_present(const EvNdArr* a, int64_t c, size_t esz) {
    return !ev_arr__slot_is_zero((const unsigned char*)a->data + (size_t)c * esz, esz);
}

/* The contract is in EV_arr.h. */
void ev_arr_drop_range(void* base, int64_t from, int64_t to, const EvElem* e) {
    if (base == NULL || from >= to) { return; }
    unsigned char* b = (unsigned char*)base;
    for (int64_t i = from; i < to; ++i) {
        unsigned char* slot = b + (size_t)i * e->esz;
        if (e->owning && e->drop != NULL && !ev_arr__slot_is_zero(slot, e->esz)) {
            e->drop(slot);
        }
        memset(slot, 0, e->esz);
    }
}

/* The contract is in EV_arr.h. */
void ev_arr_drop(EvArr* a, const EvElem* e) {
    if (a->data != NULL && a->length > 0) { ev_arr_drop_range(a->data, 0, a->length, e); }
    ev_arr_free(a);
}


/* ── The element-wise 1-D operations (EV_arr.h) ──────────────────────────────── */

/* Does:    the address of slot `i`.
   When:    the element-wise operations, which have checked `i`.
   Expects: a: a live array. i: in range (unchecked). esz: the element's.
   Returns: a pointer into a's block.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
static unsigned char* ev_arr__slot(const EvArr* a, int64_t i, size_t esz) {
    return (unsigned char*)a->data + (size_t)i * esz;
}

/* Does:    releases one slot's element if it owns one, then zeroes the slot.
   When:    clear, remove, and before a slot is overwritten.
   Expects: slot: one slot. e: the element's facts.
   Returns: nothing.
   Frees:   the element, through e->drop, when the slot is not EMPTY.
   Fails:   never.
   Panics:  only if e->drop panics. */
static void ev_arr__drop_one(void* slot, const EvElem* e) {
    if (e->owning && e->drop != NULL && !ev_arr__slot_is_zero((const unsigned char*)slot, e->esz)) {
        e->drop(slot);
    }
    memset(slot, 0, e->esz);
}

/* Copy one element into a zeroed slot: the element's own copy when it owns,
   its bytes otherwise.

Does:    copies one element from `src` into the empty slot `dst`.
   When:    copyTo, appendRange and fill, once per element.
   Expects: dst: a zeroed slot. src: a live element. e: the element's facts.
   Returns: nothing.
   Frees:   nothing.
   Fails:   never.
   Panics:  only if e->clone panics; `dst` is then still zero. */
static void ev_arr__copy_one(void* dst, const void* src, const EvElem* e) {
    if (e->owning && e->clone != NULL) { e->clone(dst, src); }
    else { memcpy(dst, src, e->esz); }
}

/* The contract is in EV_arr.h. */
void ev_arr_clear(EvArr* a, const EvElem* e) {
    if (a->data != NULL && a->length > 0) { ev_arr_drop_range(a->data, 0, a->length, e); }
    a->length = 0;
}

/* The contract is in EV_arr.h. */
int ev_arr_equals(const EvArr* a, const EvArr* b, const EvElem* e) {
    if (a->length != b->length) { return 0; }
    if (a->length == 0) { return 1; }
    if (e->byte_eq || e->eq == NULL) {
        return memcmp(a->data, b->data, (size_t)a->length * e->esz) == 0;
    }
    for (int64_t i = 0; i < a->length; ++i) {
        if (!e->eq(ev_arr__slot(a, i, e->esz), ev_arr__slot(b, i, e->esz))) { return 0; }
    }
    return 1;
}

/* The contract is in EV_arr.h. */
int ev_arr_copy_to(const EvArr* src, EvArr* dst, int64_t n, const EvElem* e) {
    if (n < 0 || n > src->length) { return -1; }
    if (src == dst) {                       /* a prefix of itself: drop the rest */
        if (dst->data != NULL) { ev_arr_drop_range(dst->data, n, dst->length, e); }
        dst->length = n;
        return 0;
    }
    ev_arr_clear(dst, e);
    int r = ev_arr_reserve_exact(dst, n, e->esz, e->ealign);
    if (r < 0) { return -1; }
    for (int64_t i = 0; i < n; ++i) {
        ev_arr__copy_one(ev_arr__slot(dst, i, e->esz), ev_arr__slot(src, i, e->esz), e);
        dst->length = i + 1;                /* valid after every element */
    }
    return r;
}

/* The contract is in EV_arr.h. */
int ev_arr_append_range(EvArr* dst, const EvArr* src, const EvElem* e) {
    const int64_t n = src->length;          /* before any growth: src may be dst */
    if (n == 0) { return 0; }
    const int64_t base = dst->length;
    if (base > INT64_MAX - n) { return -1; }
    int r = ev_arr_grow_to_fit(dst, base + n, e->esz, e->ealign);
    if (r < 0) { return -1; }
    for (int64_t i = 0; i < n; ++i) {
        ev_arr__copy_one(ev_arr__slot(dst, base + i, e->esz), ev_arr__slot(src, i, e->esz), e);
        dst->length = base + i + 1;
    }
    return r;
}

/* The contract is in EV_arr.h. */
int ev_arr_swap(EvArr* a, int64_t i, int64_t j, const EvElem* e) {
    const size_t esz = e->esz;
    if (i < 0 || j < 0 || i >= a->length || j >= a->length) { return -1; }
    if (i == j) { return 0; }
    unsigned char* x = ev_arr__slot(a, i, esz);
    unsigned char* y = ev_arr__slot(a, j, esz);
    unsigned char t[64];
    for (size_t off = 0; off < esz; off += sizeof t) {      /* bits only: relocation */
        size_t k = esz - off < sizeof t ? esz - off : sizeof t;
        memcpy(t, x + off, k); memcpy(x + off, y + off, k); memcpy(y + off, t, k);
    }
    return 0;
}

/* The contract is in EV_arr.h. */
int ev_arr_remove(EvArr* a, int64_t i, void* out, const EvElem* e) {
    if (i < 0 || i >= a->length) { return -1; }
    unsigned char* slot = ev_arr__slot(a, i, e->esz);
    if (out != NULL) {
        ev_arr__drop_one(out, e);
        memcpy(out, slot, e->esz);           /* the element changes address, not owner */
    } else {
        ev_arr__drop_one(slot, e);
    }
    ev_arr_relocate(slot, slot + e->esz, a->length - i - 1, e->esz);
    memset(ev_arr__slot(a, a->length - 1, e->esz), 0, e->esz);
    a->length -= 1;
    return 0;
}


/* ── The element-wise N-D operations NativeNdArray is thin over (EV_arr.h) ───── */

_Static_assert(sizeof(((EvNdArr*)0)->dims) / sizeof(int32_t) == EV_ND_MAX_RANK,
               "STRUCT EvNdArr's int32[15] dims must hold EV_ND_MAX_RANK extents");

/* Does:    the address of flat cell `i`.
   When:    the N-D operations, which have checked `i`.
   Expects: a: a live array. i: in range (unchecked). esz: the element's.
   Returns: a pointer into a's block.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
static unsigned char* ev_ndarr__cell(const EvNdArr* a, int64_t i, size_t esz) {
    return (unsigned char*)a->data + (size_t)i * esz;
}

/* The column-major offset of `coords` (one per axis), or -1 when one is outside its axis.

Does:    turns one coordinate per axis into a flat cell index.
   When:    ev_ndarr_swap, before it touches a cell.
   Expects: a: a live array. coords: `rank` coordinates.
   Returns: the flat index, or -1.
   Frees:   nothing.
   Fails:   -1 when a coordinate is outside its axis.
   Panics:  never. */
static int64_t ev_ndarr__offset(const EvNdArr* a, const int64_t* coords) {
    int64_t off = 0;
    for (int32_t k = 0; k < a->rank; k++) {
        if (coords[k] < 0 || coords[k] >= (int64_t)a->dims[k]) { return -1; }
        off += coords[k] * a->strides[k];
    }
    return off;
}

/* The contract is in EV_arr.h. */
void ev_ndarr_drop(EvNdArr* a, const EvElem* e) {
    if (a->data != NULL && a->count > 0) { ev_arr_drop_range(a->data, 0, a->count, e); }
    ev_ndarr_free(a);
}

/* The contract is in EV_arr.h. */
int32_t ev_ndarr_dim(const EvNdArr* a, int32_t k) {
    return (k < 0 || k >= a->rank) ? -1 : a->dims[k];
}

/* The contract is in EV_arr.h. */
int64_t ev_ndarr_stride(const EvNdArr* a, int32_t k) {
    return (k < 0 || k >= a->rank) ? -1 : a->strides[k];
}

/* The contract is in EV_arr.h. */
void ev_ndarr_fill(EvNdArr* a, const void* v, const EvElem* e) {
    for (int64_t i = 0; i < a->count; i++) {
        unsigned char* cell = ev_ndarr__cell(a, i, e->esz);
        ev_arr__drop_one(cell, e);                     /* zeroed: valid if the copy PANICs */
        ev_arr__copy_one(cell, v, e);
    }
}

/* The contract is in EV_arr.h. */
int ev_ndarr_swap(EvNdArr* a, const int64_t* p, const int64_t* q, const EvElem* e) {
    const int64_t i = ev_ndarr__offset(a, p), j = ev_ndarr__offset(a, q);
    if (i < 0 || j < 0) { return -1; }
    if (i == j) { return 0; }
    unsigned char* x = ev_ndarr__cell(a, i, e->esz);
    unsigned char* y = ev_ndarr__cell(a, j, e->esz);
    unsigned char t[64];
    for (size_t off = 0; off < e->esz; off += sizeof t) {   /* bits only: relocation */
        size_t k = e->esz - off < sizeof t ? e->esz - off : sizeof t;
        memcpy(t, x + off, k); memcpy(x + off, y + off, k); memcpy(y + off, t, k);
    }
    return 0;
}

/* The contract is in EV_arr.h. */
int ev_ndarr_reshape(EvNdArr* a, int32_t rank, const int32_t* dims) {
    if (rank != a->rank) { return -1; }
    int64_t c = 1;
    for (int32_t k = 0; k < rank; k++) {
        if (dims[k] < 0) { return -1; }
        if (dims[k] != 0 && c > INT64_MAX / dims[k]) { return -1; }
        c *= dims[k];
    }
    if (c != a->count) { return 0; }                   /* not the same cells: refused, unchanged */
    int64_t s = 1;
    for (int32_t k = 0; k < rank; k++) { a->dims[k] = dims[k]; a->strides[k] = s; s *= dims[k]; }
    return 1;
}

/* The contract is in EV_arr.h. */
int ev_ndarr_copy(const EvNdArr* src, EvNdArr* dst, const EvElem* e) {
    if (src == dst) { return 0; }
    ev_ndarr_drop(dst, e);
    if (ev_ndarr_alloc(dst, src->rank, src->dims, e->esz, e->ealign) < 0) { return -1; }
    /* dst's cells start zeroed (EMPTY), so a clone that PANICs leaves a valid array */
    for (int64_t i = 0; i < src->count; i++) {
        ev_arr__copy_one(ev_ndarr__cell(dst, i, e->esz), ev_ndarr__cell(src, i, e->esz), e);
    }
    return 1;
}

/* The contract is in EV_arr.h. */
int ev_ndarr_equals(const EvNdArr* a, const EvNdArr* b, const EvElem* e) {
    if (a->rank != b->rank) { return 0; }
    for (int32_t k = 0; k < a->rank; k++) { if (a->dims[k] != b->dims[k]) { return 0; } }
    if (a->count == 0) { return 1; }
    if (e->byte_eq || e->eq == NULL) {
        return memcmp(a->data, b->data, (size_t)a->count * e->esz) == 0;
    }
    for (int64_t i = 0; i < a->count; i++) {
        if (!e->eq(ev_ndarr__cell(a, i, e->esz), ev_ndarr__cell(b, i, e->esz))) { return 0; }
    }
    return 1;
}

/* clear() for an element whose bytes are its value (NativeArray's `WHEN T IS ValuePrimitive`):
   nothing to drop, and one memset keeps every slot past the length reading as zero. One call
   for the whole array, where a call per element measured four times slower. The contract is
   in EV_arr.h. */
void ev_arr_zero_live(EvArr* a, size_t esz) {
    if (a->data != NULL && a->length > 0) { memset(a->data, 0, (size_t)a->length * esz); }
}

/* remove(i) in one call: copy element i out to `out`, slide the tail down one, zero the
   freed last slot, length - 1. The caller has bounds-checked i. Bits only, so it is right
   for every T: the element changes address, not owner. The contract is in EV_arr.h. */
void ev_arr_take_remove(EvArr* a, int64_t i, size_t esz, size_t ealign, void* out) {
    (void)ealign;
    unsigned char* base = (unsigned char*)a->data;
    unsigned char* cell = base + (size_t)i * esz;
    memcpy(out, cell, esz);
    const int64_t tail = a->length - 1 - i;
    if (tail > 0) { memmove(cell, cell + esz, (size_t)tail * esz); }
    memset(base + (size_t)(a->length - 1) * esz, 0, esz);
    a->length -= 1;
}
