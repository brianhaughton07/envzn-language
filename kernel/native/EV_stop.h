/* EV_stop.h — program stopping: the flag, the first reason, the live kernel threads,
 * the stop deadline and the drop depth.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * A PANIC nothing recovers puts the program into STOPPING (graceful-exit design,
 * docs/specifications-drafted/graceful-exit-on-panic-design.md, P2-P8). From then on
 * every kernel wait outside a drop raises ProgramStop, so each thread unwinds and runs
 * its CLEANUPs; no thread but main ends the process. Main's entry frame waits for the
 * kernel threads to finish (to the stop deadline), writes the first reason once, with
 * " (and <n> more)" when later failures were counted, and returns the exit code. A
 * supervisor thread, started with the stop, ends the process if the deadline passes
 * first.
 *
 * The state is process-wide and has no destructor (P1): every field is a C scalar or
 * a block that is never freed. The drop depth is per thread. The header is C in both
 * languages; ENVZN.hpp includes it at global scope, and EV_stack_checker.c calls it to
 * count the threads it starts.
 *
 * EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
 * Does, When, Expects, Returns, Frees, Fails, Panics. */
#ifndef EV_STOP_H
#define EV_STOP_H

#include <stdbool.h>
#include <stdint.h>

#include "EV_arr.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The text an uncaught Envzn error's report begins with. Defined once, here: the
   raise writes it into the first reason, and the compiler's entry frame uses the same
   text (compiler/evir/build_ir/entry_main.py ERROR_REPORT; tests/test_graceful_exit.py
   checks the two agree). */
#define EV_STOP_REPORT_PREFIX "uncaught Envzn error: "

/* The stop deadline when EV_STOP_DEADLINE_MS is unset: milliseconds from the start of
   stopping until the supervisor ends the process. */
#define EV_STOP_DEFAULT_DEADLINE_MS 5000

/* Does:    begins stopping. The first caller (by compare-and-swap) records the start time
            and starts the supervisor thread; later calls do nothing.
   When:    a raise nothing recovers (_ev_raise), and the entry frames.
   Expects: nothing.
   Returns: nothing.
   Frees:   nothing.
   Fails:   never. If the supervisor cannot be started, main's timed wait still bounds
            the process.
   Panics:  never. */
void ev_stop_begin(void);

/* Does:    tells whether the program is stopping.
   When:    ev_may_raise_stop and ev_stop_main_finish.
   Expects: nothing.
   Returns: true once ev_stop_begin has run.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
bool ev_stop_is_stopping(void);

/* Does:    records a failure: begins stopping, and stores a copy of `utf8_report_line`
            as the first reason when it is the first; every later failure only adds one
            to the count of others.
   When:    ev_stop_begin_with_msg.
   Expects: utf8_report_line: the whole report line, newline included. exit_code: the
            code main returns when this reason is the first.
   Returns: nothing.
   Frees:   nothing; the stored copy is kept until the process ends.
   Fails:   never.
   Panics:  out of memory only (EV_memory.h). */
void ev_stop_begin_with(const char *utf8_report_line, int exit_code);

/* Does:    as ev_stop_begin_with, the line composed as "<prefix><message>\n" from a
            char32 array.
   When:    _ev_raise, for an error that carries a message, when nothing will recover it.
   Expects: prefix: UTF-8 (EV_STOP_REPORT_PREFIX). message: a char32 EvArr, or NULL.
            exit_code: as ev_stop_begin_with.
   Returns: nothing.
   Frees:   the temporary UTF-8 copy of the message.
   Fails:   never; a message that cannot be encoded reads "(message not printable)".
   Panics:  out of memory only. */
void ev_stop_begin_with_msg(const char *prefix, const EvArr *message, int exit_code);

/* Does:    an entry frame's report text: begins stopping, and stores the line as the
            first reason only when no reason is stored yet. It never counts as one more
            failure, because the raise that reached the frame already counted it.
   When:    the main and thread entry frames, for the exception they caught.
   Expects: utf8_report_line, exit_code: as ev_stop_begin_with.
   Returns: nothing.
   Frees:   nothing.
   Fails:   never.
   Panics:  out of memory only. */
void ev_stop_supply(const char *utf8_report_line, int exit_code);

/* Does:    as ev_stop_supply, the line composed as in ev_stop_begin_with_msg.
   When:    the entry frames, for an Error they caught.
   Expects: as ev_stop_begin_with_msg.
   Returns: nothing.
   Frees:   the temporary composed line.
   Fails:   never.
   Panics:  out of memory only. */
void ev_stop_supply_msg(const char *prefix, const EvArr *message, int exit_code);

/* Does:    enters / leaves a drop on this thread. Inside a drop no wait raises
            ProgramStop: a raise from a destructor would end the process.
   When:    _ev_drop_guard (EV_handles.hpp), the first statement of every CLEANUP body
            and CLEANUP destructor.
   Expects: each leave matches an earlier enter on the same thread.
   Returns: nothing.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
void ev_drop_enter(void);
void ev_drop_leave(void);

/* Does:    this thread's drop depth.
   When:    a CONCURRENT scope's construction (EV_task_native.hpp), so a task spawned
            inside a drop runs as inside one.
   Expects: nothing.
   Returns: 0 outside every drop.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
int32_t ev_drop_depth(void);

/* Does:    tells whether a kernel wait on this thread must raise ProgramStop now.
   When:    on entry to and on the way out of every blocking kernel call (ThreadCondition,
            Channel, Future, Task.sleep, WorkerPoolCore).
   Expects: nothing.
   Returns: true when the program is stopping and this thread is outside every drop.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
bool ev_may_raise_stop(void);

/* Does:    counts a kernel thread in / out of the live count that main waits on.
   When:    ev_thread_start, before pthread_create (in), and on a failed create or at the
            end of the thread's trampoline (out). Nothing else calls them.
   Expects: each out matches an earlier in.
   Returns: nothing.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
void ev_stop_thread_started(void);
void ev_stop_thread_ended(void);

/* Does:    waits until no kernel thread is live, or timeout_ms passes.
   When:    ev_stop_main_finish.
   Expects: timeout_ms: at least 0.
   Returns: the number of kernel threads still live when it returns.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
int64_t ev_stop_wait_threads(int64_t timeout_ms);

/* Does:    main's end. When stopping: waits for the kernel threads to the deadline,
            claims the one-time report, writes the first reason (with " (and <n> more)"
            when later failures were counted), and returns the first reason's exit code.
            When threads are still running at the deadline it also writes the deadline
            line and ends the process with _exit instead of returning, so exit()'s
            teardown never runs under them (gh #752). When not stopping: returns rc and
            writes nothing.
   When:    the last statement of the emitted `int main`, after the entry object is gone.
   Expects: rc: the code main would return without a stop.
   Returns: the exit code.
   Frees:   nothing.
   Fails:   never. If the supervisor has claimed the report, it never returns: the
            supervisor ends the process.
   Panics:  never. */
int ev_stop_main_finish(int rc);

#ifdef __cplusplus
}
#endif

#endif /* EV_STOP_H */
