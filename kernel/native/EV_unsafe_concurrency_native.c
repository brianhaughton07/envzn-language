// EV_unsafe_concurrency_native.c — pthread implementations for the
// ev_mutex_* / ev_cond_* / ev_thread_sleep_ms declarations (see
// EV_unsafe_concurrency_native.h). Written as C. pthread is a kernel link
// dependency.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Each create() allocates the pthread structure, initialises it and returns the
// pointer as void*. The Envzn side stores it in an UNSAFE.MUTEX / UNSAFE.CONDVAR
// field, and destroy() destroys and frees it. Lock, signal and wait take the
// handle.

#include "EV_unsafe_concurrency_native.h"
#include "EV_memory.h"

#include <pthread.h>
#include <errno.h>
#include <stdlib.h>
#include <time.h>

// ── Mutex ───────────────────────────────────────────────────────────────

/* The contract is in EV_unsafe_concurrency_native.h. */
void* ev_mutex_create(void) {
    pthread_mutex_t* m = (pthread_mutex_t*) ev_malloc(sizeof(pthread_mutex_t), 0);
    pthread_mutex_init(m, NULL);
    return m;
}

/* The contract is in EV_unsafe_concurrency_native.h. */
void ev_mutex_destroy(void* h) {
    if (!h) return;
    pthread_mutex_t* m = (pthread_mutex_t*) h;
    pthread_mutex_destroy(m);
    ev_free(m);
}

/* The contract is in EV_unsafe_concurrency_native.h. */
void ev_mutex_lock(void* h) {
    pthread_mutex_lock((pthread_mutex_t*) h);
}

/* The contract is in EV_unsafe_concurrency_native.h. */
void ev_mutex_unlock(void* h) {
    pthread_mutex_unlock((pthread_mutex_t*) h);
}

/* The contract is in EV_unsafe_concurrency_native.h. */
bool ev_mutex_trylock(void* h) {
    return pthread_mutex_trylock((pthread_mutex_t*) h) == 0;
}

// ── Cond ────────────────────────────────────────────────────────────────

/* The contract is in EV_unsafe_concurrency_native.h. */
void* ev_cond_create(void) {
    pthread_cond_t* c = (pthread_cond_t*) ev_malloc(sizeof(pthread_cond_t), 0);
    pthread_cond_init(c, NULL);
    return c;
}

/* The contract is in EV_unsafe_concurrency_native.h. */
void ev_cond_destroy(void* h) {
    if (!h) return;
    pthread_cond_t* c = (pthread_cond_t*) h;
    pthread_cond_destroy(c);
    ev_free(c);
}

/* The contract is in EV_unsafe_concurrency_native.h. */
void ev_cond_wait(void* c, void* m) {
    pthread_cond_wait((pthread_cond_t*) c, (pthread_mutex_t*) m);
}

/* The contract is in EV_unsafe_concurrency_native.h. */
bool ev_cond_wait_for(void* c, void* m, int32_t millis) {
    // The absolute deadline: now + millis.
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec  += millis / 1000;
    ts.tv_nsec += (millis % 1000) * 1000000;
    if (ts.tv_nsec >= 1000000000) {
        ts.tv_sec  += 1;
        ts.tv_nsec -= 1000000000;
    }
    int rc = pthread_cond_timedwait((pthread_cond_t*) c, (pthread_mutex_t*) m, &ts);
    // true: signalled. false: a timeout (ETIMEDOUT) or any other error.
    return rc == 0;
}

/* The contract is in EV_unsafe_concurrency_native.h. */
void ev_cond_notify_one(void* c) {
    pthread_cond_signal((pthread_cond_t*) c);
}

/* The contract is in EV_unsafe_concurrency_native.h. */
void ev_cond_notify_all(void* c) {
    pthread_cond_broadcast((pthread_cond_t*) c);
}

// ── Thread system ───────────────────────────────────────────────────────

/* The contract is in EV_unsafe_concurrency_native.h. */
void ev_thread_sleep_ms(int64_t millis) {
    if (millis <= 0) return;
    struct timespec req;
    req.tv_sec  = (time_t) (millis / 1000);
    req.tv_nsec = (long) ((millis % 1000) * 1000000);
    // Interrupted by a signal: sleep again for the remaining time.
    struct timespec rem;
    while (nanosleep(&req, &rem) == -1 && errno == EINTR) {
        req = rem;
    }
}
