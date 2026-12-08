/* atomicOracle.c — the C oracle for the C11 atomic shims (EV_atomic_native.c).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Every AtomicX kernel class holds a heap `_Atomic T` behind five shims (create,
 * destroy, load, store, cas), one family per suffix the .c defines — bool, i8..i64,
 * u8..u64, and the name-aliased byte/char8/char16/char32. For every family this pins
 * the single-thread contract at the type's corners (0, 1, MIN, MAX): create then
 * load returns the initial value; store then load returns the stored one; cas with
 * the current value as `expected` succeeds and swaps; cas with any other `expected`
 * fails and changes nothing. Then the properties only threads show: 4 x 100,000
 * load/cas-increment loops on i64 and i32 lose no update (exactly 400,000), and 4
 * threads storing and loading u64 values whose two 32-bit halves are equal never
 * see a torn value. The tsan configuration checks the shims are race-free as used.
 */
#include "ev_oracle.h"
#include "EV_atomic_native.hpp"

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

/* One family at four initial values. OTHER(x) must differ from x for every x. */
#define FAMILY(sfx, T, MINV, MAXV, OTHER, FMT)                                                 \
    static void family_##sfx(void)                                                            \
    {                                                                                         \
        const T inits[4] = {(T)0, (T)1, (T)(MINV), (T)(MAXV)};                                \
        for (int i = 0; i < 4; i++) {                                                         \
            T init = inits[i];                                                                \
            T other = OTHER(init);                                                            \
            void *h = ev_atomic_##sfx##_create(init);                                         \
            EV_CHECK(h != NULL, #sfx " create(" FMT ") returned NULL", init);                 \
            EV_CHECK(ev_atomic_##sfx##_load(h) == init, #sfx " create(" FMT ") then load", init); \
            ev_atomic_##sfx##_store(h, other);                                                \
            EV_CHECK(ev_atomic_##sfx##_load(h) == other, #sfx " store(" FMT ") then load", other); \
            EV_CHECK(ev_atomic_##sfx##_cas(h, other, init), #sfx " cas with the right expected"); \
            EV_CHECK(ev_atomic_##sfx##_load(h) == init, #sfx " right cas swapped in " FMT, init); \
            EV_CHECK(!ev_atomic_##sfx##_cas(h, other, other), #sfx " cas with a wrong expected"); \
            EV_CHECK(ev_atomic_##sfx##_load(h) == init, #sfx " wrong cas left " FMT, init);   \
            ev_atomic_##sfx##_destroy(h);                                                     \
        }                                                                                     \
    }

#define NOT(x) (!(x))
#define FLIP(x) ((__typeof__(x))~(x))

FAMILY(bool, bool, false, true, NOT, "%d")
FAMILY(i8, int8_t, INT8_MIN, INT8_MAX, FLIP, "%d")
FAMILY(i16, int16_t, INT16_MIN, INT16_MAX, FLIP, "%d")
FAMILY(i32, int32_t, INT32_MIN, INT32_MAX, FLIP, "%d")
FAMILY(i64, int64_t, INT64_MIN, INT64_MAX, FLIP, "%lld")
FAMILY(u8, uint8_t, 0, UINT8_MAX, FLIP, "%u")
FAMILY(u16, uint16_t, 0, UINT16_MAX, FLIP, "%u")
FAMILY(u32, uint32_t, 0, UINT32_MAX, FLIP, "%u")
FAMILY(u64, uint64_t, 0, UINT64_MAX, FLIP, "%llu")
FAMILY(byte, uint8_t, 0, UINT8_MAX, FLIP, "%u")
FAMILY(char8, uint8_t, 0, UINT8_MAX, FLIP, "%u")
FAMILY(char16, uint16_t, 0, UINT16_MAX, FLIP, "%u")
FAMILY(char32, uint32_t, 0, UINT32_MAX, FLIP, "%u")

#define THREADS 4
#define ITERS 100000

static atomic_int gate_ready;
static atomic_int gate_go;

static void gate_wait(void)
{
    atomic_fetch_add(&gate_ready, 1);
    while (!atomic_load(&gate_go)) {
    }
}

static void gate_open(void)
{
    while (atomic_load(&gate_ready) < THREADS) {
    }
    atomic_store(&gate_go, 1);
}

static void gate_reset(void)
{
    atomic_store(&gate_ready, 0);
    atomic_store(&gate_go, 0);
}

static void *inc_i64(void *h)
{
    gate_wait();
    for (int i = 0; i < ITERS; i++) {
        int64_t old;
        do {
            old = ev_atomic_i64_load(h);
        } while (!ev_atomic_i64_cas(h, old, old + 1));
    }
    return NULL;
}

static void *inc_i32(void *h)
{
    gate_wait();
    for (int i = 0; i < ITERS; i++) {
        int32_t old;
        do {
            old = ev_atomic_i32_load(h);
        } while (!ev_atomic_i32_cas(h, old, old + 1));
    }
    return NULL;
}

static void *tear_u64(void *h)
{
    long torn = 0;
    gate_wait();
    for (uint64_t i = 0; i < ITERS; i++) {
        uint64_t x = (i * 7919u) & 0xFFFFFFFFu;
        ev_atomic_u64_store(h, x * 0x100000001ull);
        uint64_t v = ev_atomic_u64_load(h);
        if ((uint32_t)v != (uint32_t)(v >> 32)) {
            torn++;
        }
    }
    return (void *)(intptr_t)torn;
}

static void run_threads(void *(*fn)(void *), void *h, long *sum)
{
    pthread_t t[THREADS];
    gate_reset();
    for (int i = 0; i < THREADS; i++) {
        pthread_create(&t[i], NULL, fn, h);
    }
    gate_open();
    for (int i = 0; i < THREADS; i++) {
        void *r = NULL;
        pthread_join(t[i], &r);
        if (sum != NULL) {
            *sum += (long)(intptr_t)r;
        }
    }
}

int main(void)
{
    family_bool();
    family_i8();
    family_i16();
    family_i32();
    family_i64();
    family_u8();
    family_u16();
    family_u32();
    family_u64();
    family_byte();
    family_char8();
    family_char16();
    family_char32();

    void *h64 = ev_atomic_i64_create(0);
    run_threads(inc_i64, h64, NULL);
    EV_CHECK(ev_atomic_i64_load(h64) == (int64_t)THREADS * ITERS,
             "i64: %d x %d cas-increments gave %lld", THREADS, ITERS, (long long)ev_atomic_i64_load(h64));
    ev_atomic_i64_destroy(h64);

    void *h32 = ev_atomic_i32_create(0);
    run_threads(inc_i32, h32, NULL);
    EV_CHECK(ev_atomic_i32_load(h32) == THREADS * ITERS,
             "i32: %d x %d cas-increments gave %d", THREADS, ITERS, ev_atomic_i32_load(h32));
    ev_atomic_i32_destroy(h32);

    void *hu = ev_atomic_u64_create(0);
    long torn = 0;
    run_threads(tear_u64, hu, &torn);
    EV_CHECK(torn == 0, "u64: %ld torn loads (halves unequal)", torn);
    ev_atomic_u64_destroy(hu);

    return ev_oracle_finish("atomicOracle");
}
