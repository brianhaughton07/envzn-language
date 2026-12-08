/* concurrencyOracle.c — the C oracle for the pthread shims (EV_unsafe_concurrency_native.c).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * The shims behind UNSAFE.MUTEX / UNSAFE.CONDVAR (Mutex.ev, ThreadCondition.ev) and
 * Task.sleep. Pinned: the mutex excludes (4 threads x 100,000 increments of a plain
 * int64 under lock/unlock total exactly 400,000, and the tsan configuration sees no
 * race on it); trylock fails on a mutex another thread holds and succeeds on a free
 * one; a waiter in ev_cond_wait is woken by notify_one; notify_all wakes three; a
 * timed wait with no notify returns false (timed out) and not before the requested
 * 50 ms, while one notified at ~10 ms returns true; ev_thread_sleep_ms(20) sleeps at
 * least 20 ms; and 1000 mutexes and condition variables create and destroy cleanly.
 * Every wait loops on a predicate under the mutex, as condition variables require.
 * Timing-sensitive, so the row is serial.
 */
#include "ev_oracle.h"
#include "EV_unsafe_concurrency_native.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <time.h>

static int64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

/* ── mutual exclusion ──────────────────────────────────────────────────── */

#define THREADS 4
#define ITERS 100000

static void *mtx;
static int64_t counter;

static void *incrementer(void *arg)
{
    (void)arg;
    for (int i = 0; i < ITERS; i++) {
        ev_mutex_lock(mtx);
        counter++;
        ev_mutex_unlock(mtx);
    }
    return NULL;
}

static void test_exclusion(void)
{
    mtx = ev_mutex_create();
    counter = 0;
    pthread_t t[THREADS];
    for (int i = 0; i < THREADS; i++) pthread_create(&t[i], NULL, incrementer, NULL);
    for (int i = 0; i < THREADS; i++) pthread_join(t[i], NULL);
    EV_CHECK(counter == (int64_t)THREADS * ITERS, "%d x %d locked increments gave %lld",
             THREADS, ITERS, (long long)counter);
    ev_mutex_destroy(mtx);
}

/* ── trylock ───────────────────────────────────────────────────────────── */

static atomic_int holder_has_it;
static atomic_int holder_may_release;

static void *holder(void *m)
{
    ev_mutex_lock(m);
    atomic_store(&holder_has_it, 1);
    while (!atomic_load(&holder_may_release)) {
    }
    ev_mutex_unlock(m);
    return NULL;
}

static void test_trylock(void)
{
    void *m = ev_mutex_create();
    pthread_t t;
    pthread_create(&t, NULL, holder, m);
    while (!atomic_load(&holder_has_it)) {
    }
    EV_CHECK(!ev_mutex_trylock(m), "trylock on a mutex another thread holds returns false");
    atomic_store(&holder_may_release, 1);
    pthread_join(t, NULL);
    EV_CHECK(ev_mutex_trylock(m), "trylock on a free mutex returns true");
    ev_mutex_unlock(m);
    ev_mutex_destroy(m);
}

/* ── condition variables ───────────────────────────────────────────────── */

static void *cm;
static void *cv;
static int flag;     /* guarded by cm */
static int entered;  /* guarded by cm */
static int woke;     /* guarded by cm */

static void *waiter(void *arg)
{
    (void)arg;
    ev_mutex_lock(cm);
    entered++;
    while (!flag) {
        ev_cond_wait(cv, cm);
    }
    woke++;
    ev_mutex_unlock(cm);
    return NULL;
}

/* Wait (outside the lock) until `n` waiters have entered and released the mutex
   into ev_cond_wait. Taking the mutex and seeing entered == n proves each is waiting. */
static void await_entered(int n)
{
    for (;;) {
        ev_mutex_lock(cm);
        int e = entered;
        ev_mutex_unlock(cm);
        if (e >= n) return;
        ev_thread_sleep_ms(1);
    }
}

static void test_notify_one(void)
{
    cm = ev_mutex_create();
    cv = ev_cond_create();
    flag = entered = woke = 0;
    pthread_t t;
    pthread_create(&t, NULL, waiter, NULL);
    await_entered(1);
    ev_mutex_lock(cm);
    flag = 1;
    ev_cond_notify_one(cv);
    ev_mutex_unlock(cm);
    pthread_join(t, NULL);
    EV_CHECK(woke == 1, "notify_one woke the waiter (woke=%d)", woke);
    ev_cond_destroy(cv);
    ev_mutex_destroy(cm);
}

static void test_notify_all(void)
{
    cm = ev_mutex_create();
    cv = ev_cond_create();
    flag = entered = woke = 0;
    pthread_t t[3];
    for (int i = 0; i < 3; i++) pthread_create(&t[i], NULL, waiter, NULL);
    await_entered(3);
    ev_mutex_lock(cm);
    flag = 1;
    ev_cond_notify_all(cv);   /* one broadcast; a notify_one here would strand two */
    ev_mutex_unlock(cm);
    for (int i = 0; i < 3; i++) pthread_join(t[i], NULL);
    EV_CHECK(woke == 3, "notify_all woke all three waiters (woke=%d)", woke);
    ev_cond_destroy(cv);
    ev_mutex_destroy(cm);
}

static void test_wait_for_timeout(void)
{
    void *m = ev_mutex_create();
    void *c = ev_cond_create();
    ev_mutex_lock(m);
    int64_t t0 = now_ns();
    int got = ev_cond_wait_for(c, m, 50);
    int64_t dt = now_ns() - t0;
    ev_mutex_unlock(m);
    EV_CHECK(!got, "wait_for with no notify returns false");
    EV_CHECK(dt >= 50000000LL, "wait_for(50) returned after only %lld ns", (long long)dt);
    ev_cond_destroy(c);
    ev_mutex_destroy(m);
}

static void *late_signaller(void *arg)
{
    (void)arg;
    ev_thread_sleep_ms(10);
    ev_mutex_lock(cm);
    flag = 1;
    ev_cond_notify_one(cv);
    ev_mutex_unlock(cm);
    return NULL;
}

static void test_wait_for_signalled(void)
{
    cm = ev_mutex_create();
    cv = ev_cond_create();
    flag = 0;
    /* Hold the mutex before the signaller exists, so its notify cannot land
       before this thread is inside the wait. */
    ev_mutex_lock(cm);
    pthread_t t;
    pthread_create(&t, NULL, late_signaller, NULL);
    int got = ev_cond_wait_for(cv, cm, 2000);
    int seen = flag;
    ev_mutex_unlock(cm);
    pthread_join(t, NULL);
    EV_CHECK(got, "wait_for notified at ~10 ms returns true");
    EV_CHECK(seen == 1, "the notified waiter sees the flag the signaller set");
    ev_cond_destroy(cv);
    ev_mutex_destroy(cm);
}

static void test_sleep(void)
{
    int64_t t0 = now_ns();
    ev_thread_sleep_ms(20);
    int64_t dt = now_ns() - t0;
    EV_CHECK(dt >= 20000000LL, "sleep_ms(20) took only %lld ns", (long long)dt);
}

static void test_churn(void)
{
    for (int i = 0; i < 1000; i++) {
        void *m = ev_mutex_create();
        void *c = ev_cond_create();
        ev_mutex_lock(m);
        ev_cond_notify_all(c);
        ev_mutex_unlock(m);
        ev_cond_destroy(c);
        ev_mutex_destroy(m);
    }
    EV_CHECK(1, "1000 mutex + cond create/destroy cycles completed");
}

int main(void)
{
    test_exclusion();
    test_trylock();
    test_notify_one();
    test_notify_all();
    test_wait_for_timeout();
    test_wait_for_signalled();
    test_sleep();
    test_churn();
    return ev_oracle_finish("concurrencyOracle");
}
