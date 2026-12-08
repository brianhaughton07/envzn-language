/* EV_shadow.h — the call-frame shadow stack behind STACKTRACE, in C.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Each thread has its own stack of frames. Emitted code pushes a frame at a body's entry and
 * pops it at each exit and in the cleanup pad, either by calling these directly or through the
 * scope guard `_ev_frame_guard` (EV_shadowstack.hpp), which is a shim over them. Only code built
 * with `-debug` calls them.
 *
 * EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
 * Does, When, Expects, Returns, Frees, Fails, Panics.
 */
#ifndef EV_SHADOW_H
#define EV_SHADOW_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Does:    pushes a frame onto this thread's shadow stack.
   When:    at the entry of every body, in a -debug build.
   Expects: where, file: literals that outlive the frame (not copied). line: the line.
   Returns: nothing.
   Frees:   nothing.
   Fails:   silently: past the array ceiling the frame is not recorded.
   Panics:  out of memory only. */
void ev_shadow_push(const char *where, const char *file, int32_t line);

/* Does:    pops this thread's innermost frame.
   When:    at every exit of a body and in its cleanup pad, in a -debug build.
   Expects: nothing.
   Returns: nothing.
   Frees:   nothing; the slot is reused.
   Fails:   never; an empty stack does nothing.
   Panics:  never. */
void ev_shadow_pop(void);

/* Does:    this thread's frame count.
   When:    inspecting the stack's depth (tests, guards).
   Expects: nothing.
   Returns: the depth; 0 when nothing was pushed.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
int64_t ev_shadow_depth(void);

/* Write this thread's stack to fd 2, innermost first:
     STACKTRACE (innermost first):
       at <where> (<file>:<line>)            one line per frame

   Does:    writes this thread's stack to stderr (fd 2), innermost first.
   When:    STACKTRACE, and an ASSERT's dump (DebugDump).
   Expects: nothing.
   Returns: nothing.
   Frees:   nothing.
   Fails:   silently: a write error is dropped.
   Panics:  never. */
void ev_shadow_print(void);

#ifdef __cplusplus
}
#endif

#endif /* EV_SHADOW_H */
