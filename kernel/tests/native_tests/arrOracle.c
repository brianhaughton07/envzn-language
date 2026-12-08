/* arrOracle.c — the C oracle for the LLVM array substrate (EV_arr.c).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Built as C11 with the kernel's own flags, exactly like bufOracle.c. Exits
 * non-zero on any failed check.
 *
 * WHAT IT PINS, and why each one is here rather than assumed:
 *   1. the I.J.i(g) capacity schedule, all 11 documented values
 *   2. the trigger is NON-ZERO below capacity 100 — the divide-first bug that
 *      silently defeated SBO and made reserve(n) worse than a no-op
 *   3. the bump SATURATES at the ceiling instead of wrapping (gh #243: a wrapped
 *      trigger goes negative and the growth loop never terminates)
 *   4. reserve and reserveExact leave DIFFERENT triggers — collapsing them took
 *      JSON serialize from 289 ms to 3+ minutes
 *   5. the ceiling is on BYTES, so a large element hits it at a small slot count
 *   6. free is idempotent, and a freed descriptor is reusable
 *
 * Check 5 is why the ceiling tests use a huge esz: it exercises exhaustion
 * WITHOUT ever asking the allocator for 64 TiB.
 */
#include "../../native/EV_arr.h"
#include "EV_cstructs.h"   /* EvArr's fields: STRUCT EvArr, emitted (6a′) */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

static void check(int ok, const char* what) {
    if (!ok) { printf("  FAIL %s\n", what); failures++; }
}

static void check_i64(int64_t got, int64_t want, const char* what) {
    if (got != want) {
        printf("  FAIL %s: got %lld, want %lld\n", what,
               (long long)got, (long long)want);
        failures++;
    }
}

/* ── 1. the documented schedule ─────────────────────────────────────────────── */
static void test_schedule(void) {
    static const int64_t WANT[] = {4, 12, 20, 30, 45, 67, 100, 150, 225, 337, 505};
    EvArr a; memset(&a, 0, sizeof a);
    for (size_t i = 0; i < sizeof WANT / sizeof WANT[0]; i++) {
        int r = ev_arr_grow_to_fit(&a, a.capacity + 1, sizeof(int), _Alignof(int));
        check(r == 1, "schedule: grow_to_fit reports an allocation");
        check_i64(a.capacity, WANT[i], "schedule: capacity");
    }
    ev_arr_free(&a);
}

/* ── 2. the trigger is non-zero below capacity 100 ──────────────────────────── */
static void test_trigger_regimes(void) {
    check_i64(ev_arr_grow_at_of(4),   3,   "trigger at cap 4");
    check_i64(ev_arr_grow_at_of(50),  39,  "trigger at cap 50 (divide-first gives 0)");
    check_i64(ev_arr_grow_at_of(99),  78,  "trigger at cap 99 (divide-first gives 0)");
    check_i64(ev_arr_grow_at_of(225), 177, "trigger at the regime boundary");
    check_i64(ev_arr_grow_at_of(226), 158, "trigger just above the boundary");
    check_i64(ev_arr_grow_at_of(0),   0,   "trigger at cap 0");
    /* The upper regime must stay divide-first: multiply-first would give 7900 at
       cap 10000 and change every capacity already banked in a benchmark. */
    check_i64(ev_arr_grow_at_of(10000), 7900, "trigger at cap 10000");
}

/* ── 3. saturation, without asking for 64 TiB ───────────────────────────────── */
static void test_saturation(void) {
    const size_t huge = (size_t)1 << 40;          /* max_cap = 2^46 / 2^40 = 64 */
    EvArr a; memset(&a, 0, sizeof a);
    a.capacity = 60;                              /* pretend we are near the top */
    int r = ev_arr_grow_to_fit(&a, 65, huge, 8);
    check(r == -1, "saturation: exceeding the ceiling is refused, not wrapped");
    check(a.capacity == 60, "saturation: a refused grow leaves capacity alone");
    /* And the loop TERMINATES — reaching this line at all is the assertion. */
    a.capacity = 0; a.data = NULL;
    r = ev_arr_grow_to_fit(&a, 1 << 20, huge, 8);
    check(r == -1, "saturation: a request far past the ceiling terminates");
}

/* ── 4. two reservation contracts, two triggers ─────────────────────────────── */
static void test_reserve_contracts(void) {
    EvArr a; memset(&a, 0, sizeof a);
    check(ev_arr_reserve(&a, 200, sizeof(int), _Alignof(int)) == 1, "reserve allocates");
    check_i64(a.capacity, 200, "reserve: capacity is what was asked");
    check_i64(a.growAt, ev_arr_grow_at_of(200), "reserve: the 79% trigger stays in force");
    check(a.growAt < a.capacity, "reserve: headroom remains — this is the INCREMENTAL contract");
    ev_arr_free(&a);

    EvArr b; memset(&b, 0, sizeof b);
    check(ev_arr_reserve_exact(&b, 200, sizeof(int), _Alignof(int)) == 1, "reserveExact allocates");
    /* n+1, mirroring `_ValueArray::reserveExact` (EV_value_array.hpp:340) — the
       I.J.i(g) CREATE(N) reservation exemption the text classes rely on. Pinned
       because the two backends diverging here is invisible to either one alone:
       each is internally consistent and only a cross-backend comparison shows it. */
    check_i64(b.capacity, 201, "reserveExact: capacity is n+1, matching the C++ contract");
    check_i64(b.growAt, b.capacity, "reserveExact: trigger IS the capacity, no heuristic");
    check(ev_arr_reserve_exact(&b, 200, sizeof(int), _Alignof(int)) == 0,
          "reserveExact: a second call at the same size does not reallocate");
    ev_arr_free(&b);
}

/* ── 5. the ceiling is on bytes, not slots ──────────────────────────────────── */
static void test_byte_ceiling(void) {
    EvArr a; memset(&a, 0, sizeof a);
    /* 2^46 / 2^40 = 64 slots. A slot ceiling would have allowed billions. */
    check(ev_arr_grow_to_fit(&a, 65, (size_t)1 << 40, 8) == -1,
          "byte ceiling: a huge element exhausts at a small slot count");
    check(ev_arr_reserve(&a, 65, (size_t)1 << 40, 8) == -1,
          "byte ceiling: reserve refuses past it too");
}

/* ── 6. free is idempotent and the descriptor is reusable ───────────────────── */
static void test_free(void) {
    EvArr a; memset(&a, 0, sizeof a);
    check(ev_arr_reserve(&a, 16, sizeof(double), _Alignof(double)) == 1, "free: setup");
    ev_arr_free(&a);
    check(a.data == NULL && a.capacity == 0 && a.growAt == 0, "free: descriptor reset");
    ev_arr_free(&a);                              /* idempotent — must not crash */
    check(ev_arr_reserve(&a, 8, sizeof(double), _Alignof(double)) == 1, "free: reusable after");
    ev_arr_free(&a);
    ev_arr_free(NULL);                            /* NULL-safe */
}

/* ── over-aligned elements route to aligned_alloc ───────────────────────────── */
static void test_overaligned(void) {
    EvArr a; memset(&a, 0, sizeof a);
    check(ev_arr_reserve(&a, 10, 32, 32) == 1, "overaligned: allocates");
    check(((uintptr_t)a.data % 32) == 0, "overaligned: the block is 32-byte aligned");
    ev_arr_free(&a);
}

/* ── bulk operations (B1 bucket ii) ─────────────────────────────────────────── */
static void seed(EvArr* a, const int32_t* v, int64_t n) {
    memset(a, 0, sizeof *a);
    ev_arr_reserve_exact(a, n, sizeof(int32_t), _Alignof(int32_t));
    memcpy(a->data, v, (size_t)n * sizeof(int32_t));
    a->length = n;
}

static void test_bulk_equals(void) {
    const int32_t x[] = {1, 2, 3}, y[] = {1, 2, 3}, z[] = {1, 2, 4};
    EvArr a, b, c, empty;
    seed(&a, x, 3); seed(&b, y, 3); seed(&c, z, 3);
    memset(&empty, 0, sizeof empty);
    check(ev_arr_equals_bytes(&a, &b, sizeof(int32_t)) == 1, "equals: same bytes");
    check(ev_arr_equals_bytes(&a, &c, sizeof(int32_t)) == 0, "equals: one byte differs");
    check(ev_arr_equals_bytes(&a, &a, sizeof(int32_t)) == 1, "equals: identity");
    check(ev_arr_equals_bytes(&empty, &empty, sizeof(int32_t)) == 1, "equals: two empties");
    check(ev_arr_equals_bytes(&a, &empty, sizeof(int32_t)) == 0, "equals: length differs");
    ev_arr_free(&a); ev_arr_free(&b); ev_arr_free(&c);
}

static void test_bulk_copy_to(void) {
    const int32_t x[] = {7, 8, 9, 10};
    EvArr src, dst;
    seed(&src, x, 4);
    memset(&dst, 0, sizeof dst);
    check(ev_arr_copy_to_bytes(&src, &dst, 4, sizeof(int32_t), _Alignof(int32_t)) >= 0, "copyTo: runs");
    check_i64(dst.length, 4, "copyTo: length follows the count");
    check(ev_arr_equals_bytes(&src, &dst, sizeof(int32_t)) == 1, "copyTo: contents match");
    /* INCREMENTAL, so HEADROOM REMAINS — and this is the assertion that matters.
       `copyTo` mirrors `_ValueArray::copyTo`, which uses `reserve` and NOT
       `reserveExact`: the trigger must stay at 79%, because copyTo has 16 callers
       and is a general primitive, not a terminal fill. A builder that copies and
       then APPENDS would otherwise reallocate on every append — the 289 ms -> 3
       minute JSON-serialize regression. This assertion previously demanded the
       opposite; it was pinning a misreading, and the differential probe against
       the real `_ValueArray` is what exposed it. */
    check(dst.growAt < dst.capacity, "copyTo: reserve semantics — headroom REMAINS");
    check_i64(dst.growAt, ev_arr_grow_at_of(dst.capacity), "copyTo: trigger is the 79% form");
    check(ev_arr_copy_to_bytes(&src, &dst, 5, sizeof(int32_t), _Alignof(int32_t)) == -1,
          "copyTo: n past the source length is refused");
    check(ev_arr_copy_to_bytes(&src, &dst, -1, sizeof(int32_t), _Alignof(int32_t)) == -1,
          "copyTo: a negative count is refused");
    ev_arr_free(&src); ev_arr_free(&dst);
}

static void test_bulk_append_range(void) {
    const int32_t x[] = {1, 2}, y[] = {3, 4, 5};
    EvArr a, b;
    seed(&a, x, 2); seed(&b, y, 3);
    check(ev_arr_append_range_bytes(&a, &b, sizeof(int32_t), _Alignof(int32_t)) >= 0, "append: runs");
    check_i64(a.length, 5, "append: lengths add");
    const int32_t* d = (const int32_t*)a.data;
    check(d[0] == 1 && d[1] == 2 && d[2] == 3 && d[3] == 4 && d[4] == 5, "append: order preserved");
    /* INCREMENTAL, so headroom remains — an append loop must not be quadratic. */
    check(a.growAt < a.capacity, "append: reserve semantics, the 79% trigger stays in force");
    EvArr empty; memset(&empty, 0, sizeof empty);
    check(ev_arr_append_range_bytes(&a, &empty, sizeof(int32_t), _Alignof(int32_t)) == 0,
          "append: an empty source is a no-op");
    check_i64(a.length, 5, "append: the no-op changed nothing");
    ev_arr_free(&a); ev_arr_free(&b);
}

static void test_bulk_remove(void) {
    const int32_t x[] = {10, 20, 30, 40};
    EvArr a;
    seed(&a, x, 4);
    check(ev_arr_remove_bytes(&a, 1, sizeof(int32_t)) == 0, "remove: runs");
    check_i64(a.length, 3, "remove: length drops by one");
    const int32_t* d = (const int32_t*)a.data;
    check(d[0] == 10 && d[1] == 30 && d[2] == 40, "remove: the tail slid down");
    check(d[3] == 0, "remove: the vacated slot is zeroed, so no slot past the length holds a handle");
    check(ev_arr_remove_bytes(&a, 2, sizeof(int32_t)) == 0, "remove: the last index");
    check_i64(a.length, 2, "remove: last index dropped the length");
    check(d[2] == 0, "remove: removing the last index zeroes it too");
    check(ev_arr_remove_bytes(&a, 2, sizeof(int32_t)) == -1, "remove: past the end is refused");
    check(ev_arr_remove_bytes(&a, -1, sizeof(int32_t)) == -1, "remove: a negative index is refused");
    ev_arr_free(&a);
}

/* ev_arr_zero_live: clear()'s floor for a value element — the live cells read 0, the length
   and the block are left to the caller, and an empty or never-allocated array is a no-op. */
static void test_zero_live(void) {
    const int32_t x[] = {5, -6, 7, 8};
    EvArr a;
    seed(&a, x, 4);
    void* block = a.data;
    int64_t cap = a.capacity;
    ev_arr_zero_live(&a, sizeof(int32_t));
    const int32_t* d = (const int32_t*)a.data;
    check(d[0] == 0 && d[1] == 0 && d[2] == 0 && d[3] == 0, "zero_live: every live cell reads 0");
    check_i64(a.length, 4, "zero_live: the length is the caller's to reset");
    check(a.data == block && a.capacity == cap, "zero_live: the block is kept");
    a.length = 2;
    ((int32_t*)a.data)[0] = 9; ((int32_t*)a.data)[1] = 9; ((int32_t*)a.data)[2] = 9;
    ev_arr_zero_live(&a, sizeof(int32_t));
    check(d[0] == 0 && d[1] == 0 && d[2] == 9, "zero_live: only the live prefix is touched");
    a.length = 0;
    ev_arr_zero_live(&a, sizeof(int32_t));
    check(d[2] == 9, "zero_live: length 0 touches nothing");
    ev_arr_free(&a);
    EvArr none; memset(&none, 0, sizeof none);
    ev_arr_zero_live(&none, sizeof(int32_t));
    check(none.data == NULL && none.length == 0, "zero_live: a never-allocated array is a no-op");
    int64_t big[3] = {1LL << 40, -1, 3};
    EvArr w; memset(&w, 0, sizeof w);
    ev_arr_reserve_exact(&w, 3, sizeof(int64_t), _Alignof(int64_t));
    memcpy(w.data, big, sizeof big); w.length = 3;
    ev_arr_zero_live(&w, sizeof(int64_t));
    const int64_t* wd = (const int64_t*)w.data;
    check(wd[0] == 0 && wd[1] == 0 && wd[2] == 0, "zero_live: an 8-byte element is zeroed whole");
    ev_arr_free(&w);
}

/* ev_arr_present / ev_ndarr_present: a cell holds a value iff any of its bytes is
   non-zero — the floor's one definition of EMPTY (alloc, gap fill and take all leave
   zeros). Asked before a borrow, so a REFERENCE is never formed to an EMPTY cell.
   A handle-sized cell is the case that matters: one set byte anywhere is present. */
static void test_present(void) {
    EvArr a; memset(&a, 0, sizeof a);
    void* h = &a;                                    /* any non-NULL handle word */
    check(ev_arr_put(&a, 2, &h, sizeof(void*), _Alignof(void*)) == 0, "present: a put past the end grows");
    check(ev_arr_present(&a, 0, sizeof(void*)) == 0, "present: a gap cell is EMPTY");
    check(ev_arr_present(&a, 1, sizeof(void*)) == 0, "present: every gap cell is EMPTY");
    check(ev_arr_present(&a, 2, sizeof(void*)) == 1, "present: a stored handle is present");
    void* out = NULL;
    ev_arr_take(&a, 2, sizeof(void*), _Alignof(void*), &out);
    check(out == h && ev_arr_present(&a, 2, sizeof(void*)) == 0, "present: a taken cell is EMPTY");
    unsigned char last[sizeof(void*)]; memset(last, 0, sizeof last); last[sizeof last - 1] = 1;
    memcpy((char*)a.data + sizeof(void*), last, sizeof last);
    check(ev_arr_present(&a, 1, sizeof(void*)) == 1, "present: the last byte alone is enough");
    ev_arr_free(&a);

    EvNdArr n; memset(&n, 0, sizeof n);
    const int32_t d2[2] = {2, 3};
    check(ev_ndarr_alloc(&n, 2, d2, sizeof(void*), _Alignof(void*)) == 1, "nd present: allocates");
    for (int64_t c = 0; c < 6; ++c) {
        check(ev_ndarr_present(&n, c, sizeof(void*)) == 0, "nd present: every cell starts EMPTY");
    }
    ev_ndarr_put(&n, 4, &h, sizeof(void*), _Alignof(void*));
    check(ev_ndarr_present(&n, 4, sizeof(void*)) == 1, "nd present: a stored handle is present");
    check(ev_ndarr_present(&n, 3, sizeof(void*)) == 0 && ev_ndarr_present(&n, 5, sizeof(void*)) == 0,
          "nd present: its neighbours stay EMPTY");
    ev_ndarr_take(&n, 4, sizeof(void*), _Alignof(void*), &out);
    check(ev_ndarr_present(&n, 4, sizeof(void*)) == 0, "nd present: a taken cell is EMPTY");
    ev_ndarr_free(&n);
}

/* ev_arr_take_remove: remove(i) in one call — the element comes out whole, the tail slides
   down, the freed last slot is zero, length - 1; first, middle and last index; a 16-byte
   element; and 1000 removes from the front leave the right survivors. */
static void test_take_remove(void) {
    const int32_t x[] = {10, 20, 30, 40};
    EvArr a;
    seed(&a, x, 4);
    int32_t out = -1;
    ev_arr_take_remove(&a, 1, sizeof(int32_t), _Alignof(int32_t), &out);
    const int32_t* d = (const int32_t*)a.data;
    check(out == 20, "take_remove: the middle element comes out");
    check_i64(a.length, 3, "take_remove: length drops by one");
    check(d[0] == 10 && d[1] == 30 && d[2] == 40, "take_remove: the tail slid down");
    check(d[3] == 0, "take_remove: the freed slot is zero");
    ev_arr_take_remove(&a, 2, sizeof(int32_t), _Alignof(int32_t), &out);
    check(out == 40 && a.length == 2 && d[2] == 0, "take_remove: the last index, zeroed");
    ev_arr_take_remove(&a, 0, sizeof(int32_t), _Alignof(int32_t), &out);
    check(out == 10 && a.length == 1 && d[0] == 30 && d[1] == 0, "take_remove: the first index");
    ev_arr_take_remove(&a, 0, sizeof(int32_t), _Alignof(int32_t), &out);
    check(out == 30 && a.length == 0 && d[0] == 0, "take_remove: the only element");
    ev_arr_free(&a);

    typedef struct { int64_t lo; int64_t hi; } Pair;
    EvArr p; memset(&p, 0, sizeof p);
    ev_arr_reserve_exact(&p, 3, sizeof(Pair), _Alignof(Pair));
    Pair* pd = (Pair*)p.data;
    for (int k = 0; k < 3; k++) { pd[k].lo = k; pd[k].hi = 100 + k; }
    p.length = 3;
    Pair po = {0, 0};
    ev_arr_take_remove(&p, 0, sizeof(Pair), _Alignof(Pair), &po);
    check(po.lo == 0 && po.hi == 100, "take_remove: a 16-byte element comes out whole");
    check(pd[0].lo == 1 && pd[0].hi == 101 && pd[1].lo == 2 && pd[1].hi == 102, "take_remove: 16-byte tail slid");
    check(pd[2].lo == 0 && pd[2].hi == 0, "take_remove: the 16-byte freed slot is zero");
    ev_arr_free(&p);

    EvArr big; memset(&big, 0, sizeof big);
    ev_arr_reserve_exact(&big, 2000, sizeof(int32_t), _Alignof(int32_t));
    for (int k = 0; k < 2000; k++) ((int32_t*)big.data)[k] = k;
    big.length = 2000;
    long wrong = 0;
    for (int k = 0; k < 1000; k++) {
        int32_t o = -1;
        ev_arr_take_remove(&big, 0, sizeof(int32_t), _Alignof(int32_t), &o);
        wrong += o != k;
    }
    const int32_t* bd = (const int32_t*)big.data;
    for (int k = 0; k < 1000; k++) wrong += bd[k] != 1000 + k;
    for (int k = 1000; k < 2000; k++) wrong += bd[k] != 0;
    check(wrong == 0 && big.length == 1000, "take_remove: 1000 removes from the front");
    ev_arr_free(&big);
}

/* ── the N-D descriptor: strides are PRODUCTS, so they need 64 bits ─────────── */
static void test_ndarray(void) {
    EvNdArr a; memset(&a, 0, sizeof a);
    const int32_t d3[] = {2, 3, 4};
    check(ev_ndarr_alloc(&a, 3, d3, sizeof(int32_t), _Alignof(int32_t)) == 1, "nd: allocates");
    check_i64(a.count, 24, "nd: count is the product of the extents");
    check_i64(a.strides[0], 1, "nd: column-major stride 0");
    check_i64(a.strides[1], 2, "nd: column-major stride 1");
    check_i64(a.strides[2], 6, "nd: column-major stride 2");
    ev_ndarr_free(&a);

    /* THE DEFECT §7 would have inherited, and the shipped C++ still has
       (`EV_ndarray.hpp:126` stores an int64 running product through
       `static_cast<int32_t>`). The final stride here is 10^10, which does not fit
       int32: truncated it becomes 1,410,065,408 and every index past the second
       dimension reads the wrong memory. A 1-byte element keeps the allocation
       inside the byte ceiling, so this shape is representable, not hypothetical. */
    EvNdArr b; memset(&b, 0, sizeof b);
    const int32_t big[] = {100000, 100000, 100000};
    /* Shaped to exceed the BYTE ceiling on the last extent, so it is refused before
       any allocation — a test in a one-second pre-commit gate must not ask for
       tens of GB, even where the OS would overcommit and never fault it in. The
       strides are written as the loop walks, so the assertion below is about the
       value that was computed, not about a successful allocation. */
    check(ev_ndarr_alloc(&b, 3, big, 1, 1) == -1, "nd: past the byte ceiling is refused");
    check(b.data == NULL, "nd: a refused shape allocates nothing");
    check_i64(b.strides[2], 10000000000LL, "nd: a stride past int32 is NOT truncated");
    check(b.strides[2] > 2147483647LL, "nd: the stride genuinely exceeds int32");
    ev_ndarr_free(&b);

    /* rank bounds, and an empty extent owns no storage */
    EvNdArr c; memset(&c, 0, sizeof c);
    check(ev_ndarr_alloc(&c, 0, d3, 4, 4) == -1, "nd: rank 0 refused");
    check(ev_ndarr_alloc(&c, EV_ND_MAX_RANK + 1, d3, 4, 4) == -1, "nd: rank past the bound refused");
    const int32_t z[] = {3, 0, 5};
    check(ev_ndarr_alloc(&c, 3, z, 4, 4) == 1, "nd: a zero extent is legal");
    check_i64(c.count, 0, "nd: a zero extent makes the array empty");
    check(c.data == NULL, "nd: an empty N-D array owns no storage");
    ev_ndarr_free(&c);
}

/* ── the boundaries: each `<` / `<=` sits where one value changes the answer ── */
static void test_boundaries(void) {
    /* grow_to_fit stops AT the trigger: needed == growAt is under load, not over */
    EvArr a; memset(&a, 0, sizeof a);
    check(ev_arr_grow_to_fit(&a, 3, sizeof(int), _Alignof(int)) == 1, "boundary: first grow allocates");
    check_i64(a.capacity, 4, "boundary: needed == grow_at(4) == 3 stops at capacity 4");
    check(ev_arr_grow_to_fit(&a, 3, sizeof(int), _Alignof(int)) == 0, "boundary: needed == growAt fits");
    check_i64(a.capacity, 4, "boundary: ...and does not grow");
    ev_arr_free(&a);

    /* at the ceiling: needed == max_cap == capacity fits (EXACTLY the ceiling is in range) */
    const size_t huge = (size_t)1 << 40;          /* max_cap = 64 */
    memset(&a, 0, sizeof a);
    a.capacity = 64; a.growAt = ev_arr_grow_at_of(64);   /* pretend we sit at the top */
    check(ev_arr_grow_to_fit(&a, 64, huge, 8) == 0, "boundary: needed == the ceiling fits a full descriptor");
    check_i64(a.capacity, 64, "boundary: ...and leaves it alone");

    /* a descriptor holding MORE than this esz's ceiling is never shrunk: it fits */
    memset(&a, 0, sizeof a);
    a.capacity = 70; a.growAt = 0;
    check(ev_arr_grow_to_fit(&a, 60, huge, 8) == 0, "boundary: a descriptor past the ceiling reports 'fits'");
    check_i64(a.capacity, 70, "boundary: ...and is not shrunk");

    /* reserving EXACTLY the ceiling is in range. A zero-size element (the ceiling is
       then on slots) makes it a 0-byte request, so nothing is allocated. */
    memset(&a, 0, sizeof a);
    check(ev_arr_reserve(&a, EV_ARR_MAX_BYTES, 0, 1) == 1, "boundary: reserve(the ceiling) of a 0-byte element");
    check_i64(a.capacity, EV_ARR_MAX_BYTES, "boundary: ...is granted in full");
    check(ev_arr_reserve(&a, EV_ARR_MAX_BYTES + 1, 0, 1) == -1, "boundary: one past the ceiling is refused");
    ev_arr_free(&a);

    /* reserve at the current capacity is a no-op: it does NOT reset the trigger */
    EvArr b; memset(&b, 0, sizeof b);
    check(ev_arr_reserve_exact(&b, 200, sizeof(int), _Alignof(int)) == 1, "boundary: reserveExact setup");
    check(ev_arr_reserve(&b, 201, sizeof(int), _Alignof(int)) == 0, "boundary: reserve(capacity) fits");
    check_i64(b.growAt, 201, "boundary: reserve(capacity) kept reserveExact's trigger");
    ev_arr_free(&b);

    /* reserveExact whose n+1 fits the capacity does not reallocate, but it DOES state
       the full-capacity trigger, as `_ValueArray::reserveExact` does (EV_value_array.hpp
       `grow_at_ = capacity_` on every call). This check pinned the opposite until
       2026-11-02, so the two backends disagreed: after reserve(200), reserveExact(199)
       left the 79% trigger here and the stated-size one in C++ (NativeArray round 1;
       fixed in Phase 2, Brian-approved). */
    memset(&b, 0, sizeof b);
    check(ev_arr_reserve(&b, 200, sizeof(int), _Alignof(int)) == 1, "boundary: reserve setup");
    check(ev_arr_reserve_exact(&b, 199, sizeof(int), _Alignof(int)) == 0, "boundary: reserveExact(capacity - 1) fits");
    check_i64(b.capacity, 200, "boundary: ...capacity unchanged");
    check_i64(b.growAt, 200, "boundary: ...the stated-size trigger, as in C++");
    ev_arr_free(&b);
}

static void test_bulk_edges(void) {
    const int32_t x[] = {7, 8, 9, 10};
    EvArr src, dst;
    seed(&src, x, 4);

    /* a NULL side is refused, never dereferenced */
    check(ev_arr_equals_bytes(NULL, &src, sizeof(int32_t)) == 0, "edges: equals(NULL, a) is 0");
    check(ev_arr_equals_bytes(&src, NULL, sizeof(int32_t)) == 0, "edges: equals(a, NULL) is 0");
    check(ev_arr_equals_bytes(NULL, NULL, sizeof(int32_t)) == 1, "edges: equals(NULL, NULL) is identity");
    memset(&dst, 0, sizeof dst);
    check(ev_arr_copy_to_bytes(NULL, &dst, 0, sizeof(int32_t), _Alignof(int32_t)) == -1, "edges: copyTo from NULL refused");
    check(ev_arr_copy_to_bytes(&src, NULL, 0, sizeof(int32_t), _Alignof(int32_t)) == -1, "edges: copyTo into NULL refused");
    check(ev_arr_append_range_bytes(NULL, &src, sizeof(int32_t), _Alignof(int32_t)) == -1, "edges: append into NULL refused");
    check(ev_arr_append_range_bytes(&src, NULL, sizeof(int32_t), _Alignof(int32_t)) == -1, "edges: append from NULL refused");
    check_i64(src.length, 4, "edges: the refused calls changed nothing");

    /* copyTo of 0 elements is legal: an empty result, nothing allocated */
    check(ev_arr_copy_to_bytes(&src, &dst, 0, sizeof(int32_t), _Alignof(int32_t)) == 0, "edges: copyTo(0) fits");
    check_i64(dst.length, 0, "edges: copyTo(0) leaves an empty array");

    /* copyTo into a destination that already fits reports 0 and still copies */
    check(ev_arr_copy_to_bytes(&src, &dst, 4, sizeof(int32_t), _Alignof(int32_t)) == 1, "edges: copyTo allocates");
    const int32_t y[] = {1, 2};
    EvArr two; seed(&two, y, 2);
    check(ev_arr_copy_to_bytes(&two, &dst, 2, sizeof(int32_t), _Alignof(int32_t)) == 0, "edges: copyTo that fits reports 0");
    check(dst.length == 2 && ((int32_t*)dst.data)[0] == 1 && ((int32_t*)dst.data)[1] == 2,
          "edges: ...and still copies");
    ev_arr_free(&two); ev_arr_free(&dst);

    /* remove at index 0, and NULL */
    check(ev_arr_remove_bytes(&src, 0, sizeof(int32_t)) == 0, "edges: remove index 0");
    const int32_t* d = (const int32_t*)src.data;
    check(src.length == 3 && d[0] == 8 && d[1] == 9 && d[2] == 10, "edges: remove(0) slid everything down");
    check(ev_arr_remove_bytes(NULL, 0, sizeof(int32_t)) == -1, "edges: remove from NULL refused");
    ev_arr_free(&src);

    /* the slide moves exactly the tail: the slot past the old length is never read
       (seed's reserveExact leaves one spare slot; a sentinel sits in it) */
    const int32_t z[] = {10, 20, 30, 40};
    EvArr s; seed(&s, z, 4);
    ((int32_t*)s.data)[4] = 99;
    check(ev_arr_remove_bytes(&s, 1, sizeof(int32_t)) == 0, "edges: remove(1) with a sentinel past the end");
    d = (const int32_t*)s.data;
    check(d[0] == 10 && d[1] == 30 && d[2] == 40, "edges: the tail slid down");
    check(d[3] == 0, "edges: the vacated slot reads EMPTY (zeroed, §7)");
    check(((const int32_t*)s.data)[4] == 99, "edges: nothing past the old length was touched");
    ev_arr_free(&s);
    /* ...and with no spare slot, removing the last element reads nothing past the block
       (ASan sees an over-read here) */
    EvArr full; memset(&full, 0, sizeof full);
    check(ev_arr_reserve(&full, 4, sizeof(int32_t), _Alignof(int32_t)) == 1, "edges: exact-capacity setup");
    memcpy(full.data, z, sizeof z); full.length = 4;
    check(ev_arr_remove_bytes(&full, 3, sizeof(int32_t)) == 0, "edges: remove the last of a full block");
    check_i64(full.length, 3, "edges: ...length dropped");
    ev_arr_free(&full);
    /* removing the last element moves no bytes, but it zeroes the slot it vacates
       (§7), so it states that slot's offset: a descriptor whose byte size would
       overflow size_t (no block could have it) is refused, and left as it was */
    EvArr wide; memset(&wide, 0, sizeof wide);
    wide.length = (int64_t)1 << 30; wide.capacity = wide.length;
    check(ev_arr_remove_bytes(&wide, wide.length - 1, (size_t)1 << 40) == -1, "edges: an overflowing slot offset is refused");
    check_i64(wide.length, (int64_t)1 << 30, "edges: ...and the array is unchanged");
}

static void test_nd_edges(void) {
    /* rank 1 and rank EV_ND_MAX_RANK are both in range */
    EvNdArr a; memset(&a, 0, sizeof a);
    const int32_t one[] = {5};
    check(ev_ndarr_alloc(&a, 1, one, 4, 4) == 1, "nd edges: rank 1 allocates");
    check_i64(a.count, 5, "nd edges: rank 1 count");
    ev_ndarr_free(&a);
    check(a.data == NULL && a.count == 0 && a.rank == 0, "nd edges: free resets the descriptor");
    const int32_t eight[EV_ND_MAX_RANK] = {2, 1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1};
    check(ev_ndarr_alloc(&a, EV_ND_MAX_RANK, eight, 4, 4) == 1, "nd edges: rank EV_ND_MAX_RANK allocates");
    check_i64(a.count, 16, "nd edges: rank EV_ND_MAX_RANK count");
    ev_ndarr_free(&a);
    ev_ndarr_free(NULL);                          /* NULL-safe */

    /* a shape of EXACTLY the ceiling is in range: 2^23 x 2^23 = 2^46 zero-size slots */
    const int32_t top[] = {1 << 23, 1 << 23};
    check(ev_ndarr_alloc(&a, 2, top, 0, 1) == 1, "nd edges: a shape of exactly the ceiling is legal");
    check_i64(a.count, EV_ARR_MAX_BYTES, "nd edges: ...count is the ceiling");
    ev_ndarr_free(&a);
}


/* ── NativeArray Phase 2 (2026-11-02): the floor the NativeArray bodies call ── */

/* reserveExact after an incremental reserve: the early return (capacity already
   enough) must still leave the STATED-size trigger, as `_ValueArray::reserveExact`
   does. It left reserve()'s 79% trigger, so the next writes regrew (round 1 of the
   NativeArray experiment). */
static void test_reserve_exact_early_return(void) {
    EvArr a; memset(&a, 0, sizeof a);
    check(ev_arr_reserve(&a, 200, sizeof(int), _Alignof(int)) == 1, "p2: reserve allocates");
    check(a.growAt < a.capacity, "p2: reserve leaves headroom");
    check(ev_arr_reserve_exact(&a, 100, sizeof(int), _Alignof(int)) == 0,
          "p2: reserveExact within capacity does not reallocate");
    check_i64(a.growAt, a.capacity, "p2: reserveExact's early return states the full-capacity trigger");
    ev_arr_free(&a);
}

/* Rank ceiling 15 (Brian, 2026-10-30), _NdArray's own. */
static void test_rank_ceiling(void) {
    int32_t dims[16];
    for (int i = 0; i < 16; ++i) dims[i] = 1;
    dims[0] = 2; dims[14] = 3;
    EvNdArr n; memset(&n, 0, sizeof n);
    check(ev_ndarr_alloc(&n, 15, dims, sizeof(double), _Alignof(double)) == 1, "p2: rank 15 allocates");
    check_i64(n.rank, 15, "p2: rank 15 recorded");
    check_i64(n.count, 6, "p2: rank-15 count multiplies every extent");
    ev_ndarr_free(&n);
    EvNdArr m; memset(&m, 0, sizeof m);
    check(ev_ndarr_alloc(&m, 16, dims, sizeof(double), _Alignof(double)) == -1, "p2: rank 16 is refused");
    check_i64(EV_ND_MAX_RANK, 15, "p2: EV_ND_MAX_RANK is 15");
}

/* relocate(): a slot's bits move, nothing runs. Overlapping both ways (memmove). */
static void test_relocate(void) {
    int64_t v[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    ev_arr_relocate(&v[0], &v[1], 7, sizeof v[0]);           /* remove(0): the tail slides down */
    check(v[0] == 2 && v[6] == 8 && v[7] == 8, "p2: relocate down over an overlap");
    ev_arr_relocate(&v[1], &v[0], 6, sizeof v[0]);           /* insert at 0: slides up */
    check(v[1] == 2 && v[6] == 7 && v[7] == 8, "p2: relocate up over an overlap");
    ev_arr_relocate(&v[0], &v[4], 0, sizeof v[0]);           /* n == 0: nothing */
    check(v[0] == 2, "p2: relocate of 0 slots is a no-op");
}

/* The element facts: an owning element is dropped slot by slot, and the slot is
   zeroed after its drop (a dropped handle reads as EMPTY, never dangles). */
static int drops = 0;
static void drop_box(void* slot) {
    int64_t** p = (int64_t**)slot;
    if (*p) { drops++; free(*p); }
}
static void test_element_drop(void) {
    EvElem box = { sizeof(int64_t*), _Alignof(int64_t*), 1, 0, 1, drop_box, NULL, NULL };
    EvArr a; memset(&a, 0, sizeof a);
    check(ev_arr_reserve_exact(&a, 4, box.esz, box.ealign) == 1, "p2: owning array allocates");
    int64_t** slots = (int64_t**)a.data;
    for (int i = 0; i < 4; ++i) { slots[i] = (int64_t*)malloc(sizeof(int64_t)); *slots[i] = i; }
    slots[2] = (free(slots[2]), NULL);                        /* an EMPTY slot is not dropped */
    a.length = 4;
    drops = 0;
    ev_arr_drop_range(a.data, 1, 4, &box);
    check(drops == 2, "p2: drop_range drops each live handle once, skipping EMPTY");
    check(slots[1] == NULL && slots[3] == NULL, "p2: a dropped slot is zeroed");
    check(slots[0] != NULL, "p2: drop_range leaves slots outside the range");
    drops = 0;
    ev_arr_drop(&a, &box);
    check(drops == 1, "p2: drop drops the remaining live slot");
    check(a.data == NULL && a.length == 0 && a.capacity == 0 && a.growAt == 0,
          "p2: drop frees the block and zeroes the descriptor");
    ev_arr_drop(&a, &box);                                    /* idempotent */
    check(drops == 1, "p2: a second drop is a no-op");

    EvElem i64 = { sizeof(int64_t), _Alignof(int64_t), 0, 1, 1, NULL, NULL, NULL };
    EvArr b; memset(&b, 0, sizeof b);
    check(ev_arr_reserve_exact(&b, 4, i64.esz, i64.ealign) == 1, "p2: value array allocates");
    b.length = 4;
    ev_arr_drop(&b, &i64);                                    /* no drop function: none called */
    check(b.data == NULL, "p2: a value array's drop only frees");
}

/* Phase 6b: the element-wise operations NativeArray is thin over. A "box" element
   is an owning int64_t* (clone = a fresh box with the same value, eq = same value). */
static int clones = 0;
static void clone_box(void* d, const void* s) {
    int64_t* src = *(int64_t* const*)s;
    int64_t* n = NULL;
    if (src) { n = (int64_t*)malloc(sizeof *n); *n = *src; clones++; }
    *(int64_t**)d = n;
}
static int eq_box(const void* a, const void* b) {
    int64_t* x = *(int64_t* const*)a; int64_t* y = *(int64_t* const*)b;
    if (!x || !y) { return !x && !y; }
    return *x == *y;
}
static void fill_boxes(EvArr* a, const EvElem* e, int64_t n, int64_t base) {
    check(ev_arr_reserve_exact(a, n, e->esz, e->ealign) >= 0, "6b: reserve");
    int64_t** s = (int64_t**)a->data;
    for (int64_t i = 0; i < n; ++i) { s[i] = (int64_t*)malloc(sizeof(int64_t)); *s[i] = base + i; }
    a->length = n;
}
static int64_t box_at(const EvArr* a, int64_t i) { return *((int64_t**)a->data)[i]; }

static void test_element_wise(void) {
    EvElem box = { sizeof(int64_t*), _Alignof(int64_t*), 1, 0, 1, drop_box, clone_box, eq_box };
    EvElem i32 = { sizeof(int32_t), _Alignof(int32_t), 0, 1, 1, NULL, NULL, NULL };

    /* clear: every live element dropped once, block kept, length 0 */
    EvArr a; memset(&a, 0, sizeof a);
    fill_boxes(&a, &box, 5, 10);
    int64_t cap = a.capacity;
    drops = 0; ev_arr_clear(&a, &box);
    check(drops == 5 && a.length == 0 && a.capacity == cap && a.data != NULL, "6b: clear drops, keeps the block");

    /* copy_to: dst's old elements dropped, a deep copy of the first n, exact size */
    EvArr src; memset(&src, 0, sizeof src); fill_boxes(&src, &box, 6, 100);
    EvArr dst; memset(&dst, 0, sizeof dst); fill_boxes(&dst, &box, 3, 900);
    drops = 0; clones = 0;
    check(ev_arr_copy_to(&src, &dst, 4, &box) >= 0, "6b: copy_to succeeds");
    check(drops == 3 && clones == 4 && dst.length == 4, "6b: copy_to drops the old three, clones four");
    check(box_at(&dst, 0) == 100 && box_at(&dst, 3) == 103, "6b: copy_to copies values");
    check(((int64_t**)dst.data)[0] != ((int64_t**)src.data)[0], "6b: copy_to is deep");
    check(ev_arr_copy_to(&src, &dst, 7, &box) == -1 && dst.length == 4, "6b: copy_to past the source is refused, dst unchanged");
    check(ev_arr_copy_to(&src, &dst, -1, &box) == -1, "6b: a negative count is refused");

    /* equals: per element through eq, then a difference found */
    EvArr c; memset(&c, 0, sizeof c); fill_boxes(&c, &box, 4, 100);
    check(ev_arr_equals(&dst, &c, &box) == 1, "6b: equals by value, not by handle");
    *((int64_t**)c.data)[2] = -1;
    check(ev_arr_equals(&dst, &c, &box) == 0, "6b: equals sees a differing element");
    c.length = 3;
    check(ev_arr_equals(&dst, &c, &box) == 0, "6b: equals sees a differing length");
    c.length = 4;

    /* append_range, including onto itself */
    drops = 0; clones = 0;
    check(ev_arr_append_range(&dst, &src, &box) >= 0 && dst.length == 10 && clones == 6, "6b: append_range clones each");
    check(box_at(&dst, 4) == 100 && box_at(&dst, 9) == 105, "6b: append_range appends in order");
    clones = 0;
    check(ev_arr_append_range(&dst, &dst, &box) >= 0 && dst.length == 20 && clones == 10, "6b: append_range onto itself");
    check(box_at(&dst, 10) == 100 && box_at(&dst, 19) == 105, "6b: self-append copies the original ten");

    /* swap: bits only — no clone, no drop */
    drops = 0; clones = 0;
    int64_t* h0 = ((int64_t**)dst.data)[0]; int64_t* h5 = ((int64_t**)dst.data)[5];
    check(ev_arr_swap(&dst, 0, 5, &box) == 0, "6b: swap succeeds");
    check(((int64_t**)dst.data)[0] == h5 && ((int64_t**)dst.data)[5] == h0 && drops == 0 && clones == 0, "6b: swap relocates");
    check(ev_arr_swap(&dst, 0, 20, &box) == -1 && ev_arr_swap(&dst, -1, 0, &box) == -1, "6b: swap out of range refused");

    /* remove: the element moves out (no clone), tail slides, last slot zeroed */
    int64_t* out = NULL;
    int64_t* h1 = ((int64_t**)dst.data)[1]; int64_t* h2 = ((int64_t**)dst.data)[2];
    drops = 0; clones = 0;
    check(ev_arr_remove(&dst, 1, &out, &box) == 0 && out == h1 && dst.length == 19, "6b: remove moves the element out");
    check(((int64_t**)dst.data)[1] == h2 && ((int64_t**)dst.data)[19] == NULL && drops == 0 && clones == 0, "6b: remove slides and zeroes");
    check(ev_arr_remove(&dst, 19, &out, &box) == -1, "6b: remove past the end refused");
    int64_t* prior = out;
    check(ev_arr_remove(&dst, 0, &out, &box) == 0 && drops == 1 && out != prior, "6b: remove drops out's old value first");
    free(out);
    drops = 0;
    check(ev_arr_remove(&dst, 0, NULL, &box) == 0 && drops == 1, "6b: remove with no out drops the element");

    /* a value element: bytes, memcmp */
    EvArr v; memset(&v, 0, sizeof v); EvArr w; memset(&w, 0, sizeof w);
    check(ev_arr_reserve_exact(&v, 3, i32.esz, i32.ealign) >= 0, "6b: i32 reserve");
    int32_t* vs = (int32_t*)v.data; vs[0] = 1; vs[1] = 2; vs[2] = 3; v.length = 3;
    check(ev_arr_copy_to(&v, &w, 3, &i32) >= 0 && ev_arr_equals(&v, &w, &i32) == 1, "6b: i32 copy_to + memcmp equals");
    check(ev_arr_copy_to(&w, &w, 1, &i32) == 0 && w.length == 1, "6b: copy_to onto itself keeps a prefix");

    ev_arr_drop(&a, &box); ev_arr_drop(&src, &box); ev_arr_drop(&dst, &box); ev_arr_drop(&c, &box);
    ev_arr_drop(&v, &i32); ev_arr_drop(&w, &i32);
}

/* §11 (Brian, 2026-11-02): a negative size or extent is refused, never clamped to 0. */
static void test_no_clamps(void) {
    EvArr a; memset(&a, 0, sizeof a);
    check(ev_arr_reserve_exact(&a, -1, 4, 4) == -1 && a.data == NULL, "clamp: a negative stated size is refused");
    EvNdArr n; memset(&n, 0, sizeof n);
    const int32_t neg[] = {3, -2};
    check(ev_ndarr_alloc(&n, 2, neg, 4, 4) == -1 && n.data == NULL && n.rank == 0,
          "clamp: a negative extent is refused, the descriptor untouched");
}

/* The element-wise N-D operations NativeNdArray is thin over (box = owning int64_t*). */
static void test_nd_element_wise(void) {
    EvElem box = { sizeof(int64_t*), _Alignof(int64_t*), 1, 0, 1, drop_box, clone_box, eq_box };
    EvElem f64 = { sizeof(double), _Alignof(double), 0, 0, 1, NULL, NULL, NULL };
    const int32_t d23[] = {2, 3};
    EvNdArr a; memset(&a, 0, sizeof a);
    check(ev_ndarr_alloc(&a, 2, d23, box.esz, box.ealign) == 1, "nd6: allocates");
    check(ev_ndarr_dim(&a, 0) == 2 && ev_ndarr_dim(&a, 1) == 3 && ev_ndarr_dim(&a, 2) == -1 && ev_ndarr_dim(&a, -1) == -1,
          "nd6: dim, and -1 past the rank");
    check(ev_ndarr_stride(&a, 1) == 2 && ev_ndarr_stride(&a, 5) == -1, "nd6: stride");

    /* fill: a copy per cell, an old value dropped first */
    int64_t seven = 7; int64_t* v = &seven;
    clones = 0; drops = 0;
    ev_ndarr_fill(&a, &v, &box);
    check(clones == 6 && drops == 0, "nd6: fill clones into every cell");
    clones = 0; drops = 0;
    ev_ndarr_fill(&a, &v, &box);
    check(clones == 6 && drops == 6, "nd6: a second fill drops each old value");

    /* copy (clone) and equals */
    EvNdArr b; memset(&b, 0, sizeof b);
    clones = 0;
    check(ev_ndarr_copy(&a, &b, &box) == 1 && clones == 6 && b.count == 6 && b.rank == 2, "nd6: copy is deep");
    check(((int64_t**)b.data)[0] != ((int64_t**)a.data)[0], "nd6: copy owns its cells");
    check(ev_ndarr_equals(&a, &b, &box) == 1, "nd6: equal by value");
    **((int64_t**)b.data + 4) = 8;
    check(ev_ndarr_equals(&a, &b, &box) == 0, "nd6: a differing cell");

    /* swap by coordinates: bits only */
    const int64_t p[] = {0, 2}, q[] = {1, 0}, out[] = {2, 0};
    int64_t* h4 = ((int64_t**)b.data)[4]; int64_t* h1 = ((int64_t**)b.data)[1];
    clones = 0; drops = 0;
    check(ev_ndarr_swap(&b, p, q, &box) == 0 && ((int64_t**)b.data)[4] == h1 && ((int64_t**)b.data)[1] == h4
          && clones == 0 && drops == 0, "nd6: swap relocates (0,2) <-> (1,0)");
    check(ev_ndarr_swap(&b, p, out, &box) == -1, "nd6: a coordinate outside its axis is refused");

    /* reshape: same cells only, never a move */
    void* blk = b.data;
    const int32_t d32[] = {3, 2}, d24[] = {2, 4}, d6[] = {6};
    check(ev_ndarr_reshape(&b, 2, d32) == 1 && b.dims[0] == 3 && b.strides[1] == 3 && b.data == blk, "nd6: reshape 2x3 -> 3x2");
    check(ev_ndarr_reshape(&b, 2, d24) == 0 && b.dims[0] == 3, "nd6: a different cell count is refused, unchanged");
    check(ev_ndarr_reshape(&b, 1, d6) == -1, "nd6: a different rank is refused");

    /* drop: each live cell once, then free; idempotent */
    drops = 0;
    ev_ndarr_drop(&b, &box);
    check(drops == 6 && b.data == NULL && b.count == 0, "nd6: drop drops each cell, frees");
    ev_ndarr_drop(&b, &box);
    check(drops == 6, "nd6: a second drop is a no-op");
    ev_ndarr_drop(&a, &box);

    /* a float element: IEEE, not bytes — -0.0 equals 0.0 through eq-less memcmp? no: byte_eq is 0 */
    EvNdArr x; memset(&x, 0, sizeof x); EvNdArr y; memset(&y, 0, sizeof y);
    const int32_t d2[] = {2};
    check(ev_ndarr_alloc(&x, 1, d2, f64.esz, f64.ealign) == 1 && ev_ndarr_alloc(&y, 1, d2, f64.esz, f64.ealign) == 1, "nd6: f64");
    double one = 1.0;
    ev_ndarr_fill(&x, &one, &f64); ev_ndarr_fill(&y, &one, &f64);
    check(ev_ndarr_equals(&x, &y, &f64) == 1, "nd6: equal float cells");
    ev_ndarr_drop(&x, &f64); ev_ndarr_drop(&y, &f64);
}


/* ── cell access, swaps and proven access through the C entry points ─────────
   ev_arr_at / ev_ndarr_at (the borrow behind OPERATOR []), the byte swaps, and
   the proven-access cells the compiler emits when it has proved an index in
   range. The suite runs this file twice: as `arr`, where the proven cells are
   plain unchecked addresses, and as `arr.elision` (-DEV_VERIFY_ELISION), where
   they also count, and a violating write lands in the scratch cell. */
static void test_cell_access(void) {
    EvArr a;
    const int32_t v[] = {10, 20, 30, 40};
    seed(&a, v, 4);
    int32_t* d = (int32_t*)a.data;
    check(*(int32_t*)ev_arr_at(&a, 2, sizeof(int32_t), _Alignof(int32_t)) == 30, "at: cell 2");
    check(ev_arr_swap_bytes(&a, 0, 3, sizeof(int32_t)) == 0 && d[0] == 40 && d[3] == 10, "swap: cells 0 and 3");
    check(ev_arr_swap_bytes(&a, 1, 1, sizeof(int32_t)) == 0 && d[1] == 20, "swap: a cell with itself");
    check(ev_arr_swap_bytes(&a, -1, 0, sizeof(int32_t)) == -1, "swap: i < 0 refused");
    check(ev_arr_swap_bytes(&a, 0, -1, sizeof(int32_t)) == -1, "swap: j < 0 refused");
    check(ev_arr_swap_bytes(&a, 4, 0, sizeof(int32_t)) == -1, "swap: i = length refused");
    check(ev_arr_swap_bytes(&a, 0, 4, sizeof(int32_t)) == -1, "swap: j = length refused");
    check(d[0] == 40 && d[1] == 20 && d[2] == 30 && d[3] == 10, "swap: a refusal changes nothing");

    check(*(int32_t*)ev_arr_proven_at(&a, 1, sizeof(int32_t)) == 20, "proven read: cell 1");
    *(int32_t*)ev_arr_write_proven_at(&a, 2, sizeof(int32_t)) = 99;
    check(d[2] == 99, "proven write: cell 2");
    const int64_t cap = a.capacity;
    ev_arr_set_filled(&a, 2);
    check_i64(a.length, 2, "set_filled: 2");
    ev_arr_set_filled(&a, -5);
    check_i64(a.length, 0, "set_filled: a negative count clamps to 0");
    ev_arr_set_filled(&a, cap + 10);
    check_i64(a.length, cap, "set_filled: past capacity clamps to capacity");

    unsigned char* s = (unsigned char*)ev_arr__scratch_cell(16);
    int zero = 1;
    for (int k = 0; k < 16; ++k) { zero &= s[k] == 0; }
    check(s != NULL && zero, "scratch cell: zeroed");
    s[0] = 7;
    check(ev_arr__scratch_cell(16) == (void*)s && s[0] == 0, "scratch cell: the same cell, zeroed again");
    check(ev_arr__scratch_cell(256) == (void*)s, "scratch cell: 256 bytes is the largest that fits");

#ifdef EV_VERIFY_ELISION
    ev_arr_set_filled(&a, 4);
    const unsigned long long c0 = ev_arr_bounds_checked, v0 = ev_arr_bounds_violations, f0 = ev_arr_fill_writes;
    (void)ev_arr_proven_at(&a, 3, sizeof(int32_t));
    check(ev_arr_bounds_checked == c0 + 1 && ev_arr_bounds_violations == v0, "elision: an in-range read is counted, not a violation");
    (void)ev_arr_proven_at(&a, 4, sizeof(int32_t));         /* one past the end: an address, never read */
    check(ev_arr_bounds_violations == v0 + 1, "elision: an out-of-range read is a violation");
    void* w = ev_arr_write_proven_at(&a, 1, sizeof(int32_t));
    check(w == (void*)(d + 1) && ev_arr_fill_writes == f0 + 1, "elision: an in-range write is counted");
    w = ev_arr_write_proven_at(&a, cap, sizeof(int32_t));
    check(w == ev_arr__scratch_cell(sizeof(int32_t)) && ev_arr_bounds_violations == v0 + 2,
          "elision: a write past capacity lands in the scratch cell");
    w = ev_arr_write_proven_at(&a, -1, sizeof(int32_t));
    check(w == ev_arr__scratch_cell(sizeof(int32_t)) && ev_arr_bounds_violations == v0 + 3,
          "elision: a negative write lands in the scratch cell");
#endif
    ev_arr_free(&a);

    EvNdArr n;
    memset(&n, 0, sizeof n);
    const int32_t dims[2] = {3, 2};
    check(ev_ndarr_alloc(&n, 2, dims, sizeof(int32_t), _Alignof(int32_t)) == 1, "nd cells: allocates 3 x 2");
    for (int64_t c = 0; c < 6; ++c) {
        const int32_t val = (int32_t)(c * 10);
        ev_ndarr_put(&n, c, &val, sizeof(int32_t), _Alignof(int32_t));
    }
    check(*(int32_t*)ev_ndarr_at(&n, 4, sizeof(int32_t), _Alignof(int32_t)) == 40, "nd at: flat cell 4");
    const int64_t co[2] = {1, 1};                              /* column-major: 1 + 1 * 3 = flat 4 */
    check(*(int32_t*)ev_ndarr_proven_at(&n, co, 2, sizeof(int32_t)) == 40, "nd proven read: (1, 1) is flat 4");
    ev_ndarr_swap_bytes(&n, 0, 5, sizeof(int32_t));
    check(*(int32_t*)ev_ndarr_at(&n, 0, 4, 4) == 50 && *(int32_t*)ev_ndarr_at(&n, 5, 4, 4) == 0, "nd swap: flat 0 and 5");
    ev_ndarr_swap_bytes(&n, 2, 2, sizeof(int32_t));
    check(*(int32_t*)ev_ndarr_at(&n, 2, 4, 4) == 20, "nd swap: a cell with itself");
#ifdef EV_VERIFY_ELISION
    const unsigned long long v1 = ev_arr_bounds_violations;
    const int64_t past[2] = {3, 0};                            /* row 3 of 3: out of range, flat 3 is in the block */
    (void)ev_ndarr_proven_at(&n, past, 2, sizeof(int32_t));
    check(ev_arr_bounds_violations == v1 + 1, "elision: an out-of-range N-D read is a violation");
    const int64_t neg[2] = {0, -1};
    (void)ev_ndarr_proven_at(&n, neg, 1, sizeof(int32_t));    /* rank 1: only c[0] is read, and it is in range */
    check(ev_arr_bounds_violations == v1 + 1, "elision: an in-range N-D read is not a violation");
#endif
    ev_ndarr_free(&n);
}

int main(void) {
    test_zero_live();
    test_present();
    test_take_remove();
    printf("arrOracle: the LLVM array substrate\n");
    test_no_clamps();
    test_nd_element_wise();
    test_element_wise();
    test_reserve_exact_early_return();
    test_rank_ceiling();
    test_relocate();
    test_element_drop();
    test_boundaries();
    test_bulk_edges();
    test_nd_edges();
    test_schedule();
    test_trigger_regimes();
    test_saturation();
    test_reserve_contracts();
    test_byte_ceiling();
    test_free();
    test_overaligned();
    test_bulk_equals();
    test_bulk_copy_to();
    test_bulk_append_range();
    test_bulk_remove();
    test_ndarray();
    test_cell_access();
    if (failures) { printf("arrOracle: FAIL — %d check(s)\n", failures); return 1; }
    printf("arrOracle: PASS\n");
    return 0;
}
