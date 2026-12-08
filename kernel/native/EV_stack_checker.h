/* EV_stack_checker.h — the stack-exhaustion runtime, and the threads it watches.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Prototypes and nothing else: EV_concurrency.hpp, the handles and emitted code
 * all include this one set, and EV_stack_checker.c defines it. It is read as C
 * and as C++. The thread-local is spelled the C way in both: a C++
 * `extern thread_local` goes through a wrapper routine (_ZTW) that a C
 * definition never provides, and fails to link, while `_Thread_local` compiled
 * as C++ links on Apple's clang and on upstream clang alike. ENVZN.hpp includes this
 * at global scope, never from inside namespace ENVZN.
 *
 * EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
 * Does, When, Expects, Returns, Frees, Fails, Panics. */
#ifndef EV_STACK_CHECKER_H
#define EV_STACK_CHECKER_H

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* This thread's lowest stack address; 0 on a thread Envzn did not start. */
extern _Thread_local uintptr_t ev_stack_floor;

/* Does:    sets up the main thread's overflow detection and the worker stack size.
   When:    once, at program entry (main), before anything else runs.
   Expects: stack_bytes: worker threads' stack size; 0 keeps the default (8 MB).
   Returns: nothing.
   Frees:   nothing.
   Fails:   never; under a sanitizer the handler is not installed.
   Panics:  out of memory only. */
void ev_stack_main_enter(size_t stack_bytes);

/* Does:    starts a thread running entry(arg), with the configured stack and a 64 KB guard.
   When:    the thread type in EV_concurrency.hpp (_ev_thread); Envzn code uses ev_raw_thread_start.
   Expects: h: where the thread goes. entry, arg: what it runs.
   Returns: 0 started, else the pthread error (also left in errno).
   Frees:   nothing.
   Fails:   a non-zero code; nothing is started.
   Panics:  out of memory only. */
int  ev_thread_start(pthread_t* h, void (*entry)(void*), void* arg);

/* Does:    waits for thread `h` to finish.
   When:    after ev_thread_start, to collect the thread.
   Expects: h: a started, not-yet-joined, not-detached thread.
   Returns: 0, or the pthread error.
   Frees:   the thread's resources.
   Fails:   a non-zero code.
   Panics:  never. */
int  ev_thread_join(pthread_t h);

/* Does:    lets thread `h` run on unjoined; it frees itself when it ends.
   When:    after ev_thread_start, when nobody will join it.
   Expects: h: a started, not-yet-joined, not-detached thread.
   Returns: 0, or the pthread error.
   Frees:   nothing now; the thread at its end.
   Fails:   a non-zero code.
   Panics:  never. */
int  ev_thread_detach(pthread_t h);

/* The raw thread Envzn starts (kernel/src/RawThread.ev). The thread is a C-owned box around
   its pthread_t, which Envzn holds as an UNSAFE.HANDLE: start returns it (NULL with errno set:
   SETS_ERRNO(EMPTY)), and join or detach frees it. Only the work's int64 id crosses C: the
   work itself waits, owned, in the kernel's ThreadHandoff, so no Envzn object is ever behind
   a C pointer. The new thread runs `ev_thread_entry(work)` after the trampoline's stack setup.

   Does:    starts a thread running ev_thread_entry(work).
   When:    RawThread.start, with the id of work waiting in ThreadHandoff.
   Expects: work: the work's id; only an integer crosses C.
   Returns: the thread's handle, or NULL with errno set.
   Frees:   nothing. Join or detach frees the handle.
   Fails:   NULL; errno is pthread_create's code.
   Panics:  out of memory only. */
void *ev_raw_thread_start(int64_t work);

/* Does:    waits for a raw thread to finish, then frees its handle.
   When:    RawThread.join.
   Expects: t: a handle from ev_raw_thread_start, not yet joined or detached.
   Returns: 0, or the pthread error.
   Frees:   the handle, always.
   Fails:   a non-zero code; the handle is freed anyway.
   Panics:  never. */
int   ev_raw_thread_join(void *t);

/* Does:    lets a raw thread run on unjoined, and frees its handle.
   When:    RawThread when the thread will not be joined.
   Expects: t: a handle from ev_raw_thread_start, not yet joined or detached.
   Returns: 0, or the pthread error.
   Frees:   the handle, always.
   Fails:   a non-zero code; the handle is freed anyway.
   Panics:  never. */
int   ev_raw_thread_detach(void *t);

/* The C entry of a raw thread. It is not defined in this folder: the compiler emits its body
   when it builds the kernel, the way it emits `main` for a program. It calls the kernel's
   `ThreadEntry.run(work)` and, should a panic escape it, reports it with `main`'s words and
   exits 1. So no hand-written C names an Envzn symbol.

   Does:    runs ThreadEntry.run(work) on a raw thread; reports an escaping panic and exits 1.
   When:    never called by hand: each raw thread's first frame.
   Expects: work: the work's id.
   Returns: nothing.
   Frees:   nothing.
   Fails:   an escaping panic is reported, then exit(1).
   Panics:  never escapes; it reports instead. */
void  ev_thread_entry(int64_t work);

/* Two more functions are planned and not declared yet, because neither has a body:
   ev_stack_drop(p, destroy), which would free an object through its destructor, and
   ev_panic_stack_overflow(where), which would raise for the overflowing task `where`. */

#ifdef __cplusplus
}
#endif

#endif /* EV_STACK_CHECKER_H */
