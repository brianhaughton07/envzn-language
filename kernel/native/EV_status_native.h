/* EV_status_native.h — the STATUS block in C, and the two C writers that fill it.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * `EvStatus` is the C layout of the Envzn STATUS value: `{ int32 kind, int32 code,
 * char msg[128] }`, align 4, 136 bytes, the message inline. It has exactly the layout of
 * `_EvStatus` (EV_status.hpp), and the kind ordinals follow that header's enum; the two
 * must never diverge.
 *
 * Two entry points, so the platform's errno and the UTF-8 cut are written once, in C:
 *
 *   ev_status_set_errno       a SETS_ERRNO binding's failure edge: FAILURE, errno,
 *                             strerror(errno). errno is `__error()` on Darwin and
 *                             `__errno_location()` on glibc; naming it here keeps every
 *                             caller platform-free.
 *   ev_status_msg_from_chars  a run-time String message (`FAILURE(("…$1")->format(x))`)
 *                             into the inline buffer: UTF-8, cut on a character
 *                             boundary at 127 bytes.
 *
 * EV_status.hpp has inline forms of the same two jobs (`_STATUS_FAILURE`,
 * `_ev_status_msg`); these are their C equivalents, for a caller that is not C++.
 *
 * EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
 * Does, When, Expects, Returns, Frees, Fails, Panics.
 */
#ifndef EV_STATUS_NATIVE_H
#define EV_STATUS_NATIVE_H

#include <stdint.h>
#include "EV_arr.h"

#ifdef __cplusplus
extern "C" {
#endif

#define EV_STATUS_MSG_CAP 128   /* bytes, the NUL included: a message is at most 127 */

enum {
    EV_STATUS_SUCCESS = 0,
    EV_STATUS_PARTIAL_SUCCESS = 1,
    EV_STATUS_FAILURE = 2
};

typedef struct EvStatus {
    int32_t kind;                      /* EV_STATUS_SUCCESS / _PARTIAL_SUCCESS / _FAILURE */
    int32_t code;                      /* 0 = no numeric code */
    char    msg[EV_STATUS_MSG_CAP];    /* UTF-8, NUL-terminated */
} EvStatus;

/* errno is read first, so nothing this call does can change what it reports.

   Does:    makes `st` FAILURE, code = errno, message = strerror(errno).
   When:    a SETS_ERRNO binding's failure edge, right after the C call failed.
   Expects: st: the STATUS block to fill.
   Returns: nothing. The message is cut at 127 bytes, then a NUL.
   Frees:   nothing.
   Fails:   never; an errno strerror does not know reads "errno <n>".
   Panics:  never. */
void ev_status_set_errno(EvStatus *st);

/* A character is never split. U+0000 is written as a 0x00 byte, which a reader sees as
   the message's end.

   Does:    writes a String's code points into `msg` as UTF-8: whole characters, at most 127 bytes.
   When:    a run-time STATUS message, such as FAILURE(("...$1")->format(x)).
   Expects: msg: a STATUS block's message. chars: a char32 array, or NULL.
   Returns: nothing. NULL or empty gives "". A non-scalar is written as U+FFFD.
   Frees:   nothing; allocates nothing.
   Fails:   never.
   Panics:  never. */
void ev_status_msg_from_chars(char msg[EV_STATUS_MSG_CAP], const EvArr *chars);

#ifdef __cplusplus
}
#endif

#endif /* EV_STATUS_NATIVE_H */
