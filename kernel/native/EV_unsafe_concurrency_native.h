// EV_unsafe_concurrency_native.h — C-ABI declarations for the pthread shims
// behind the `UNSAFE.MUTEX` / `UNSAFE.CONDVAR` Envzn surface (Mutex.ev /
// ThreadCondition.ev) and `Task.sleep` (ev_thread_sleep_ms).
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// The bodies are in EV_unsafe_concurrency_native.c, written as C. This header is
// read two ways: by that file as C, and as C++ by
// EV_unsafe_concurrency_native.hpp (which adds the scope guard `_ev_lock_guard`
// that a SYNCHRONIZED block uses) and so by ENVZN.hpp.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
// pthread's own error returns are not reported: a misuse (a NULL handle, an unlocked
// unlock) is undefined behaviour, as it is in pthread.
#ifndef EV_UNSAFE_CONCURRENCY_NATIVE_H
#define EV_UNSAFE_CONCURRENCY_NATIVE_H

#ifdef __cplusplus
#include <cstdint>
extern "C" {
#else
#include <stdint.h>
#include <stdbool.h>
#endif

// Mutex. create allocates and initialises a pthread_mutex_t and returns it as
// void*; destroy destroys and frees it; lock, unlock and trylock take the handle.

// Does:    allocates and initialises a mutex (default attributes, not recursive).
// When:    creating an UNSAFE.MUTEX field's handle.
// Expects: nothing.
// Returns: the mutex handle.
// Frees:   nothing. The caller ends it with ev_mutex_destroy.
// Fails:   never returns NULL.
// Panics:  out of memory only.
void* ev_mutex_create(void);

// Does:    destroys and frees a mutex.
// When:    the mutex's owner reaches its end of life.
// Expects: h: an unlocked mutex from ev_mutex_create, or NULL.
// Returns: nothing.
// Frees:   the mutex.
// Fails:   never; NULL does nothing.
// Panics:  never.
void  ev_mutex_destroy(void* h);

// Does:    locks the mutex, blocking until it is free.
// When:    entering a critical section (SYNCHRONIZED, Lock.acquire).
// Expects: h: a live mutex this thread does not already hold.
// Returns: nothing.
// Frees:   nothing.
// Fails:   never reports; relocking from the same thread deadlocks.
// Panics:  never.
void  ev_mutex_lock(void* h);

// Does:    unlocks the mutex.
// When:    leaving a critical section.
// Expects: h: a mutex this thread holds.
// Returns: nothing.
// Frees:   nothing.
// Fails:   never reports.
// Panics:  never.
void  ev_mutex_unlock(void* h);

// Does:    locks the mutex only if it is free; never blocks.
// When:    a critical section that can be skipped when busy.
// Expects: h: a live mutex.
// Returns: true when locked, false when busy.
// Frees:   nothing.
// Fails:   false for any pthread error too.
// Panics:  never.
bool  ev_mutex_trylock(void* h);

// Condition variable.

// Does:    allocates and initialises a condition variable.
// When:    creating an UNSAFE.CONDVAR field's handle.
// Expects: nothing.
// Returns: the condition variable's handle.
// Frees:   nothing. The caller ends it with ev_cond_destroy.
// Fails:   never returns NULL.
// Panics:  out of memory only.
void* ev_cond_create(void);

// Does:    destroys and frees a condition variable.
// When:    its owner reaches its end of life.
// Expects: h: a condition variable no thread waits on, or NULL.
// Returns: nothing.
// Frees:   the condition variable.
// Fails:   never; NULL does nothing.
// Panics:  never.
void  ev_cond_destroy(void* h);

// Does:    releases `m`, waits for a notify on `c`, then retakes `m`.
// When:    waiting for a state change (ThreadCondition.wait).
// Expects: c: a live condition variable. m: a mutex this thread holds.
// Returns: nothing; `m` is held again.
// Frees:   nothing.
// Fails:   never reports; it may wake spuriously, so recheck the condition.
// Panics:  never.
void  ev_cond_wait(void* c, void* m);

// Does:    as ev_cond_wait, but gives up after `millis` milliseconds.
// When:    a wait with a timeout (ThreadCondition.waitFor).
// Expects: c, m: as ev_cond_wait. millis: >= 0.
// Returns: true when notified, false on timeout or error.
// Frees:   nothing.
// Fails:   false; the deadline is wall-clock (CLOCK_REALTIME).
// Panics:  never.
bool  ev_cond_wait_for(void* c, void* m, int32_t millis);  // TRUE = signalled, FALSE = timeout

// Does:    wakes one thread waiting on `c`.
// When:    a state change one waiter can handle.
// Expects: c: a live condition variable.
// Returns: nothing.
// Frees:   nothing.
// Fails:   never; with no waiter it does nothing.
// Panics:  never.
void  ev_cond_notify_one(void* c);

// Does:    wakes every thread waiting on `c`.
// When:    a state change every waiter must see.
// Expects: c: a live condition variable.
// Returns: nothing.
// Frees:   nothing.
// Fails:   never; with no waiter it does nothing.
// Panics:  never.
void  ev_cond_notify_all(void* c);

// Task.sleep(int64 millis): POSIX nanosleep, retried after EINTR.
//
// Does:    sleeps this thread for `millis` milliseconds, resuming after a signal.
// When:    Task.sleep.
// Expects: millis: the duration; zero or negative returns at once.
// Returns: nothing.
// Frees:   nothing.
// Fails:   never; an interrupted sleep continues for the remaining time.
// Panics:  never.
void  ev_thread_sleep_ms(int64_t millis);

#ifdef __cplusplus
}
#endif

#endif  // EV_UNSAFE_CONCURRENCY_NATIVE_H
