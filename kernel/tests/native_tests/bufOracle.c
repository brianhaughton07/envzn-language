// bufOracle.c — behaviour regression for EV_buf.c, the all-C storage substrate.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Models what the COMPILER EMITS per T. There is no RawBuffer type here, and
// there is none in generated code either: the veneer's own fields ARE the
// buffer — a heap pointer, a capacity, a length, and the embedded inline region
// — and `[i]` is a direct expression over them. `int` stands in for the
// blittable case, a refcount-free owning `Handle` for the object case.
//
// Proves: the NORMATIVE I.J.i(g) growth schedule — computed by the VENEER model
// below, never the substrate — with capacities and TRIGGER LENGTHS asserted
// against the real kernel _ValueArray (captured empirically); CREATE(N)/
// reserve(n) exactness; SBO inline->heap spill; values surviving the spill; move
// NULLing the source; blittable copy vs object deep-clone independence; and
// object teardown releasing exactly once.
//
// Build: see run.sh (clang++ -std=c++20 -fwrapv, matching production).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef __cplusplus
#include <stdalign.h>          /* alignof/alignas as macros in C11; keywords in C++ */
#endif
#include <stdint.h>
#include "EV_buf.h"
#include "EV_memory.h"
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#include <sanitizer/allocator_interface.h>
#define BUF_ORACLE_ASAN 1
#endif
#endif

/* ── THE VENEER'S JOB (Constitution I.J.i(g)) ────────────────────────────────
   Growth policy lives in the veneer, NOT the substrate. In the shipped compiler
   these are `.ev` — readable Envzn that auto-generates. Modelled here in C so
   this oracle exercises the same split the veneer will:
     grow trigger : (length + 1) > 0.79 x capacity
     new capacity : capacity + max(capacity / 2, 8), repeated
   The substrate is then told an EXACT number and nothing else — and does not
   even remember it afterwards. */
static int32_t veneer_grow_at(int32_t capacity) { return (79 * capacity) / 100; }

static int32_t veneer_scheduled_capacity(int32_t capacity, int32_t need) {
    int32_t cap = capacity;
    while (cap == 0 || need > veneer_grow_at(cap)) {
        int32_t step = cap / 2;
        if (step < 8) { step = 8; }
        cap += step;
    }
    return cap;
}

/* The veneer's grow: decide, ask the substrate for that exact size, then record
   the new capacity ITSELF — the substrate holds no capacity to read back.
   Mirrors `_ValueArray._growToFit`: the compare is inline, the call is rare. */
static int veneer_grow(void** heap, int32_t* cap,
                       int32_t need, int32_t live, size_t esz, size_t ealign) {
    if (*cap != 0 && need <= veneer_grow_at(*cap)) { return 0; }
    int32_t want = veneer_scheduled_capacity(*cap, need);
    int r = ev_buf_resize(heap, *cap, want, live, esz, ealign);
    if (r >= 0) { *cap = want; }
    return r;
}

/* The veneer's reserve: an EXACT request, no schedule. */
static int veneer_reserve(void** heap, int32_t* cap,
                          int32_t want, int32_t live, size_t esz, size_t ealign) {
    int r = ev_buf_resize(heap, *cap, want, live, esz, ealign);
    if (r == 1) { *cap = want; }
    return r;
}

static int g_checks = 0, g_fail = 0;
static void ok(int c, const char* m) {
    ++g_checks; if (!c) { ++g_fail; printf("  *** FAIL: %s\n", m); }
}
static void eq(int32_t got, int32_t want, const char* m) {
    ++g_checks; if (got != want) { ++g_fail;
        printf("  *** FAIL: %s (got %d, want %d)\n", m, got, want); }
}

/* ═══ the NORMATIVE growth schedule ═══════════════════════════════════════════
   Captured from the real kernel `_ValueArray<int32_t,0>` — see b1_schedule.cpp.
   This is the contract I.J.i(g) describes; the doc's "4 -> 12 -> 20" example line
   assumes an eager start of 4 and is stale (CREATE() is lazy, capacity 0).       */
static void test_schedule_heap(void) {
    printf("lazy heap form — I.J.i(g) schedule\n");
    /* (trigger_length, resulting_capacity) captured from the real kernel
       `_ValueArray<int32_t,0>`. BOTH halves matter: the capacity sequence alone is
       insensitive to the load factor (cap + max(cap/2,8) lands on the same values),
       so it is the TRIGGER LENGTH that pins 0.79 specifically — at capacity 36,
       grow_at(36) is 28 for 79% but 27 for 75%. */
    static const int32_t TRIG[] = {  1,  7, 13, 19, 29, 43,  64,  96, 143};
    static const int32_t CAP [] = {  8, 16, 24, 36, 54, 81, 121, 181, 271};
    enum { STEPS = 9 };

    void* heap = NULL; int32_t cap = 0;
    eq(cap, 0, "fresh lazy array reports capacity 0");
    ok(heap == NULL, "fresh lazy array is not on heap");

    int32_t len = 0, seen = 0;
    for (int32_t i = 0; i < 400 && seen < STEPS; ++i) {
        /* call grow UNCONDITIONALLY, exactly as the emitted append does — the
           VENEER owns the 79%-load decision */
        int r = veneer_grow(&heap, &cap, len + 1, len,
                            sizeof(int32_t), alignof(int32_t));
        ok(r >= 0, "grow did not OOM");
        if (r == 1) {
            char m[80];
            snprintf(m, sizeof m, "step %d triggered at length", seen);
            eq(len + 1, TRIG[seen], m);
            snprintf(m, sizeof m, "step %d resulting capacity", seen);
            eq(cap, CAP[seen], m);
            ++seen;
        }
        ++len;
    }
    eq(seen, STEPS, "observed every documented capacity step");
    ev_buf_free(&heap);
}

static void test_exactness(void) {
    printf("CREATE(N) / reserve(n) exactness\n");
    const int32_t ns[] = {1, 5, 10, 37, 100};
    for (unsigned k = 0; k < sizeof ns / sizeof *ns; ++k) {
        void* heap = NULL; int32_t cap = 0;
        ok(veneer_reserve(&heap, &cap, ns[k], 0,
                          sizeof(int32_t), alignof(int32_t)) == 1, "reserve allocated");
        char m[64]; snprintf(m, sizeof m, "reserve(%d) is EXACT", ns[k]);
        eq(cap, ns[k], m);
        ev_buf_free(&heap);
    }
    /* reserve must NOT shrink, and must not reallocate when it already fits */
    void* heap = NULL; int32_t cap = 0;
    veneer_reserve(&heap, &cap, 50, 0, sizeof(int32_t), alignof(int32_t));
    eq(veneer_reserve(&heap, &cap, 10, 0, sizeof(int32_t), alignof(int32_t)),
       0, "reserve(smaller) is a no-op");
    eq(cap, 50, "reserve(smaller) left capacity alone");
    ev_buf_free(&heap);
}

/* ═══ RawBuffer[int] — blittable ══════════════════════════════════════════════
   The SYNTHESIZED FIELD SET. There is no buffer struct: these are the veneer's
   own fields, exactly as the emitter will lay them out. Field ORDER is
   load-bearing for the FIXED form (the element array must start at offset 0 —
   measured at a ~35% swing).

   NO INLINE REGION, since 2026-08-25. This simulated the SBO veneer, and SBO was
   removed from the language 2026-08-22 (`T[N+]` is now `T[]` with a starting
   size). The heap/inline branch it exercised does not exist in any emitted shape
   any more, and `ev_buf_resize` no longer takes an inline region to fall back to.
   What the oracle actually tests — that the substrate moves the right bytes and
   preserves the live prefix across a growth schedule — is unchanged. */
typedef struct {
    void*   heap;
    int32_t capacity;              /* CALLER-owned; the substrate has none */
    int32_t length;
} ArrInt;
static void ai_init(ArrInt* a){ a->heap = NULL; a->capacity = 0; a->length = 0; }
static inline int32_t* ai_slot(ArrInt* a, int32_t i){          /* COMPILER-EMITTED [i] */
    return &((int32_t*)a->heap)[i];
}
static void ai_append(ArrInt* a, int32_t v){
    veneer_grow(&a->heap, &a->capacity, a->length + 1, a->length,
                sizeof(int32_t), alignof(int32_t));
    *ai_slot(a, a->length) = v; a->length++;
}
static void ai_move(ArrInt* dst, ArrInt* src){                 /* neutralizing move */
    memcpy(dst, src, sizeof *dst);
    src->heap = NULL; src->length = 0; src->capacity = 0;
}
static void ai_copy(ArrInt* dst, ArrInt* src){
    ai_init(dst); for (int32_t i = 0; i < src->length; ++i) ai_append(dst, *ai_slot(src, i));
}
static void ai_free(ArrInt* a){ ev_buf_free(&a->heap); a->capacity = 0; }

/* ═══ OABuffer[Handle] — object / owning handle ═══════════════════════════════ */
static long g_alloc = 0, g_free = 0;
typedef struct { long* p; } Handle;
static Handle h_make(long v){ Handle h; h.p = (long*)malloc(sizeof(long)); *h.p = v; ++g_alloc; return h; }
static Handle h_clone(const Handle* s){ Handle h; h.p = (long*)malloc(sizeof(long)); *h.p = *s->p; ++g_alloc; return h; }
static void   h_release(Handle* h){ if (h->p) { free(h->p); ++g_free; h->p = NULL; } }

typedef struct {
    void*   heap;
    int32_t capacity;
    int32_t length;
} ArrH;
static void ah_init(ArrH* a){ a->heap = NULL; a->capacity = 0; a->length = 0; }
static inline Handle* ah_slot(ArrH* a, int32_t i){
    return &((Handle*)a->heap)[i];
}
static void ah_append(ArrH* a, Handle h){
    veneer_grow(&a->heap, &a->capacity, a->length + 1, a->length,
                sizeof(Handle), alignof(Handle));
    *ah_slot(a, a->length) = h; a->length++;                   /* MOVE the handle in */
}
static void ah_move(ArrH* dst, ArrH* src){
    memcpy(dst, src, sizeof *dst);
    src->heap = NULL; src->length = 0; src->capacity = 0;
}
static void ah_clone(ArrH* dst, ArrH* src){
    ah_init(dst); for (int32_t i = 0; i < src->length; ++i) ah_append(dst, h_clone(ah_slot(src, i)));
}
static void ah_free(ArrH* a){                                  /* emitted teardown */
    for (int32_t i = 0; i < a->length; ++i) h_release(ah_slot(a, i));
    ev_buf_free(&a->heap); a->capacity = 0;
}

static ArrInt makeInts(int32_t n){ ArrInt a; ai_init(&a); for(int32_t i=0;i<n;++i) ai_append(&a,i*7-3);
                                   ArrInt r; ai_move(&r,&a); return r; }
static ArrH   makeHandles(int32_t n){ ArrH a; ah_init(&a); for(int32_t i=0;i<n;++i) ah_append(&a,h_make(i*7-3));
                                      ArrH r; ah_move(&r,&a); return r; }

/* free must be IDEMPOTENT: a moved-from array still runs its teardown, and the
   veneer has no "already freed" flag. Nulling `heap` in ev_buf_free is what makes
   the second call a no-op rather than a double free. */
static void test_free_idempotent(void) {
    printf("free is idempotent (moved-from teardown safety)\n");
    void* heap = NULL; int32_t cap = 0;
    ok(veneer_reserve(&heap, &cap, 32, 0,
                      sizeof(int32_t), alignof(int32_t)) == 1, "allocated");
    ok(heap != NULL, "on heap");
    ev_buf_free(&heap);
    ok(heap == NULL, "free cleared the heap pointer");
    ev_buf_free(&heap);                    /* double free -> ASan trap if not nulled */
    ok(heap == NULL, "second free is a no-op");
}

/* Over-aligned elements: a blittable STRUCT may carry `alignas(32)` (SIMD, cache-line
   padding). C++ `new T[n]` honours that via aligned-new, so the engine must too —
   plain malloc guarantees only max_align_t (16 on arm64) and would silently
   under-align. Proof A validated this against a 32-byte `Avx` element type. */
typedef struct { alignas(32) double v[4]; } Avx32;
typedef struct { alignas(64) char pad[64]; } Line64;

static void test_overaligned(void) {
    printf("over-aligned elements route to aligned_alloc\n");
    { void* heap = NULL; int32_t cap = 0;
      ok(veneer_reserve(&heap, &cap, 40, 0,
                        sizeof(Avx32), alignof(Avx32)) == 1, "Avx32 allocated");
      ok(((uintptr_t)heap % 32u) == 0, "Avx32 buffer is 32-byte aligned");
      /* write through it: UBSan flags a misaligned store if the alignment is wrong */
      Avx32* p = (Avx32*)heap;
      for (int i = 0; i < 40; ++i) { p[i].v[0] = i; p[i].v[3] = -i; }
      int good = 1; for (int i = 0; i < 40; ++i) if (p[i].v[0] != i || p[i].v[3] != -i) good = 0;
      ok(good, "Avx32 values round-trip");
      ok(veneer_grow(&heap, &cap, 400, 40,
                     sizeof(Avx32), alignof(Avx32)) == 1, "Avx32 grew");
      ok(((uintptr_t)heap % 32u) == 0, "Avx32 stays aligned after grow");
      good = 1; for (int i = 0; i < 40; ++i) { Avx32* q = (Avx32*)heap;
                  if (q[i].v[0] != i || q[i].v[3] != -i) good = 0; }
      ok(good, "Avx32 values survived the relocate");
      ev_buf_free(&heap); }
    { void* heap = NULL; int32_t cap = 0;
      ok(veneer_reserve(&heap, &cap, 9, 0,
                        sizeof(Line64), alignof(Line64)) == 1, "Line64 allocated");
      ok(((uintptr_t)heap % 64u) == 0, "Line64 buffer is 64-byte aligned");
      ev_buf_free(&heap); }
}

/* The boundaries of ev_buf_resize's own two decisions: "already fits" is
   new_cap <= old_cap INCLUDING equality, and the live prefix is copied only from
   a block that exists. */
static void test_resize_edges(void) {
    printf("resize: equal capacity is a no-op; no block means nothing to copy\n");
    { void* heap = NULL; int32_t cap = 0;
      ok(veneer_reserve(&heap, &cap, 16, 0, sizeof(int32_t), alignof(int32_t)) == 1, "setup allocated");
      for (int32_t i = 0; i < 16; ++i) ((int32_t*)heap)[i] = i * 3;
      void* before = heap;
      eq(ev_buf_resize(&heap, 16, 16, 16, sizeof(int32_t), alignof(int32_t)), 0,
         "resize to the SAME capacity reports 'already fits'");
      ok(heap == before, "resize to the same capacity kept the block (no reallocation)");
      int good = 1; for (int32_t i = 0; i < 16; ++i) if (((int32_t*)heap)[i] != i * 3) good = 0;
      ok(good, "resize to the same capacity left the contents alone");
      ev_buf_free(&heap); }
    { /* `live` names slots to carry over, but there is no block to carry them from:
         the new block is allocated and nothing is read through the NULL */
      void* heap = NULL;
      eq(ev_buf_resize(&heap, 0, 8, 4, sizeof(int32_t), alignof(int32_t)), 1,
         "resize from no block with live > 0 allocates");
      ok(heap != NULL, "resize from no block produced a block");
      ev_buf_free(&heap); }
}

/* The allocator under this floor (EV_memory.c) sizes a block EXACTLY when the
   alignment is at most two words — plain malloc/calloc of `size` bytes, up to and
   including align 16 — and rounds up to the alignment only above that, where C11
   aligned_alloc requires it. Only ASan can see a block's requested size, and the
   memory row has no ASan configuration, so the check lives here, where the floor's
   allocator runs under ASan. It matters: a block rounded up from 5 to 16 bytes
   hides an 11-byte overrun from ASan. */
static void test_allocator_exact_size(void) {
#if defined(BUF_ORACLE_ASAN)
    printf("allocator: exact block size up to two-word alignment (ASan)\n");
    static const size_t aligns[] = {0, 8, 16};
    for (unsigned k = 0; k < sizeof aligns / sizeof *aligns; ++k) {
        char m[96];
        void* p = ev_malloc(5, aligns[k]);
        snprintf(m, sizeof m, "ev_malloc(5, %zu) is a 5-byte block", aligns[k]);
        ok(p != NULL && __sanitizer_get_allocated_size(p) == 5, m);
        ev_free(p);
        p = ev_alloc(5, aligns[k]);
        snprintf(m, sizeof m, "ev_alloc(5, %zu) is a 5-byte block", aligns[k]);
        ok(p != NULL && __sanitizer_get_allocated_size(p) == 5, m);
        ev_free(p);
    }
    void* p = ev_malloc(5, 32);
    ok(p != NULL && __sanitizer_get_allocated_size(p) == 32, "ev_malloc(5, 32) rounds up to the alignment");
    ev_free(p);
    p = ev_alloc(5, 32);
    ok(p != NULL && __sanitizer_get_allocated_size(p) == 32, "ev_alloc(5, 32) rounds up to the alignment");
    ev_free(p);
#endif
}


/* NativeArray Phase 2 (Brian, 2026-10-30): every block is zeroed — a fresh block
   whole, and a grown block past the live bytes, so no array ever exposes stale
   heap bytes. */
static void test_zeroed_tail(void) {
    void* heap = NULL;
    ok(ev_buf_resize(&heap, 0, 16, 0, 8, 8) == 1, "p2: a fresh block allocates");
    unsigned char* b = (unsigned char*)heap;
    int zero = 1;
    for (int i = 0; i < 16 * 8; ++i) zero &= (b[i] == 0);
    ok(zero, "p2: a fresh block is zeroed");
    memset(heap, 0xAB, 16 * 8);
    ok(ev_buf_resize(&heap, 16, 64, 5, 8, 8) == 1, "p2: a grow reallocates");
    b = (unsigned char*)heap;
    int kept = 1, tail = 1;
    for (int i = 0; i < 5 * 8; ++i) kept &= (b[i] == 0xAB);
    for (int i = 5 * 8; i < 64 * 8; ++i) tail &= (b[i] == 0);
    ok(kept, "p2: the live slots are copied");
    ok(tail, "p2: everything past the live slots is zeroed");
    ev_buf_free(&heap);
}

/* The calloc path (2026-11-11): a block with nothing live to carry over comes from ev_alloc and
   skips the tail memset, so it must still read all-zero — a large one (the OS's zero pages), one
   that replaces an existing block with live = 0, and an over-aligned one. A grow with live
   elements keeps the old path. */
static void test_fresh_calloc(void) {
    void* heap = NULL;
    const int64_t big = (int64_t)1 << 20;                       /* 1M x 8 bytes = 8 MiB */
    ok(ev_buf_resize(&heap, 0, big, 0, 8, 8) == 1, "calloc: a large fresh block allocates");
    const unsigned char* b = (const unsigned char*)heap;
    long nonzero = 0;
    for (int64_t i = 0; i < big * 8; ++i) nonzero += b[i] != 0;
    ok(nonzero == 0, "calloc: a large fresh block reads all-zero");
    ev_buf_free(&heap);
    ok(ev_buf_resize(&heap, 0, 16, 0, 8, 8) == 1, "calloc: a small block allocates");
    memset(heap, 0xCD, 16 * 8);
    ok(ev_buf_resize(&heap, 16, 4096, 0, 8, 8) == 1, "calloc: live 0 over an existing block reallocates");
    b = (const unsigned char*)heap;
    nonzero = 0;
    for (int i = 0; i < 4096 * 8; ++i) nonzero += b[i] != 0;
    ok(nonzero == 0, "calloc: nothing of the old block leaks into the new one");
    ev_buf_free(&heap);
    ok(ev_buf_resize(&heap, 0, 100, 0, 64, 64) == 1, "calloc: an over-aligned fresh block allocates");
    ok(((uintptr_t)heap % 64) == 0, "calloc: the over-aligned block is aligned");
    b = (const unsigned char*)heap;
    nonzero = 0;
    for (int i = 0; i < 100 * 64; ++i) nonzero += b[i] != 0;
    ok(nonzero == 0, "calloc: the over-aligned fresh block reads all-zero");
    ev_buf_free(&heap);
}

int main(void) {
    test_fresh_calloc();
    test_zeroed_tail();
    printf("EV_buf.c oracle — the synthesized veneer fields\n\n");
    test_resize_edges();
    test_allocator_exact_size();
    test_schedule_heap();
    test_free_idempotent();
    test_overaligned();
    test_exactness();

    /* WAS "SBO inline -> heap spill", rewritten 2026-08-25. SBO left the language
       2026-08-22 and `ev_buf_resize` no longer takes an inline region, so the
       spill it tested cannot happen. What REPLACED it is `T[N+]` — a STARTING
       SIZE — and the property worth keeping is the same one the old block really
       pinned: an array that begins at a non-zero capacity still grows on schedule
       at the 79% threshold, and its live prefix survives the move. */
    printf("T[N+] starting size -> growth at the 79%% threshold\n");
    { ArrInt a; ai_init(&a);
      veneer_reserve(&a.heap, &a.capacity, 8, 0, sizeof(int32_t), alignof(int32_t));
      eq(a.capacity, 8, "T[8+] starts at the requested capacity");
      /* 79% LOAD: a capacity-8 array holds grow_at(8)=6 before the 7th append
         crosses the threshold. Verified against the real kernel
         `_ValueArray<int32_t>`, which grows 8->16 on the write at index 6. */
      const int32_t hold = veneer_grow_at(8);
      eq(hold, 6, "grow_at(8) is 6");
      for (int32_t i = 0; i < hold; ++i) ai_append(&a, i);
      eq(a.capacity, 8, "still at the starting capacity on the threshold");
      ai_append(&a, 99);
      eq(a.capacity, 16, "grew on the threshold-crossing append (8 -> 16)");
      for (int32_t i = 0; i < hold; ++i) eq(*ai_slot(&a,i), i, "value survived the grow");
      eq(*ai_slot(&a, hold), 99, "the growing append landed");
      ai_free(&a); }

    printf("blittable move + copy\n");
    { ArrInt a = makeInts(20);
      int good = 1; for (int32_t i=0;i<20;++i) if (*ai_slot(&a,i) != i*7-3) good = 0;
      ok(good, "values survived return-by-value move");
      ArrInt b; ai_move(&b,&a);
      ok(a.heap == NULL && a.length == 0, "move NULLED the source");
      ArrInt c; ai_copy(&c,&b); *ai_slot(&c,0) = 999;
      ok(*ai_slot(&b,0) != 999, "copy is independent");
      ai_free(&b); ai_free(&c); }

    printf("object ownership across spill + move\n");
    g_alloc = g_free = 0;
    { ArrH a = makeHandles(20);
      int good = 1; for (int32_t i=0;i<20;++i) if (*ah_slot(&a,i)->p != i*7-3) good = 0;
      ok(good, "handle values survived spill + move");
      ArrH b; ah_move(&b,&a);
      ok(a.heap == NULL && a.length == 0, "move NULLED the source");
      ArrH c; ah_clone(&c,&b); *ah_slot(&c,0)->p = 777;
      ok(*ah_slot(&b,0)->p != 777, "clone is independent (deep)");
      ah_free(&b); ah_free(&c); }
    ok(g_alloc == g_free, "every payload freed exactly once (no leak, no double-free)");

    printf("40-array churn\n");
    g_alloc = g_free = 0;
    { ArrH v[40];
      for (int k=0;k<40;++k) v[k] = makeHandles(12);
      int good = 1;
      for (int k=0;k<40;++k) for (int32_t i=0;i<12;++i) if (*ah_slot(&v[k],i)->p != i*7-3) good = 0;
      ok(good, "40 arrays survived construction + moves");
      for (int k=0;k<40;++k) ah_free(&v[k]); }
    ok(g_alloc == g_free, "churn balanced");

    printf("\n%d checks, %d failures — %s\n", g_checks, g_fail,
           g_fail == 0 ? "PROVEN — veneer owns schedule AND capacity; substrate only sizes storage"
                       : "*** SOMETHING FAILED ***");
    return g_fail ? 1 : 0;
}
