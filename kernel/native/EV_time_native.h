/* EV_time_native.h — the wall clock, in C.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * The C equivalent of EV_datetime_native.hpp's ev_datetime_now_ms. It has its own
 * name because that one is `extern "C" inline`: a C function under the same name
 * would be merged with it at link, and one body would silently replace the other.
 *
 * Only the wall clock is here, because it is a syscall. The calendar split and join are
 * integer arithmetic, written in Envzn in kernel/src/Calendar.ev.
 *
 * EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
 * Does, When, Expects, Returns, Frees, Fails, Panics.
 */
#ifndef EV_TIME_NATIVE_H
#define EV_TIME_NATIVE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Does:    the wall clock: milliseconds since the Unix epoch, UTC.
   When:    DateTime's INIT() (the current time); never for timing.
   Expects: nothing.
   Returns: the milliseconds; it can jump when the system clock is set.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
int64_t ev_time_now_ms(void);

#ifdef __cplusplus
}
#endif

#endif /* EV_TIME_NATIVE_H */
