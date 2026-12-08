/* EV_shadow.c — the call-frame shadow stack behind STACKTRACE. Contract in EV_shadow.h.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Each thread's frames are an EvArr in a small block the thread reaches through a pthread key.
 * Not `_Thread_local`: C gives a thread-local object no destructor, and the key's destructor —
 * which frees the frames when the thread ends — may run after the thread's TLS is gone on macOS.
 * The main thread's block is never freed (process exit reclaims it).
 */
#include "EV_shadow.h"
#include "EV_cstructs.h"   /* EvArr's fields: STRUCT EvArr, emitted */
#include "EV_arr.h"
#include "EV_memory.h"

#include <pthread.h>
#include <stdio.h>

typedef struct {
    const char *where;
    const char *file;
    int32_t line;
} ev_shadow__frame;

typedef struct {
    EvArr frames;
} ev_shadow__stack;

static pthread_key_t ev_shadow__key;
static pthread_once_t ev_shadow__once = PTHREAD_ONCE_INIT;

/* Does:    frees a thread's frame array and its block.
   When:    the pthread key's destructor, as a thread ends.
   Expects: p: the thread's ev_shadow__stack.
   Returns: nothing.
   Frees:   the frames and the block.
   Fails:   never.
   Panics:  never. */
static void ev_shadow__drop(void *p)
{
    ev_shadow__stack *s = (ev_shadow__stack *)p;
    ev_arr_free(&s->frames);
    ev_free(s);
}

/* Does:    creates the pthread key that holds each thread's stack.
   When:    once per process, through pthread_once.
   Expects: nothing.
   Returns: nothing.
   Frees:   nothing.
   Fails:   silently: a failed key creation is not reported.
   Panics:  never. */
static void ev_shadow__make_key(void)
{
    pthread_key_create(&ev_shadow__key, ev_shadow__drop);
}

/* This thread's stack, made on first use when `make` is set; NULL otherwise.

Does:    finds this thread's stack, creating it when asked.
   When:    every push, pop, depth and print.
   Expects: make: non-zero to create a missing stack.
   Returns: the stack; NULL when there is none and `make` is 0.
   Frees:   nothing. The key's destructor frees the stack when the thread ends.
   Fails:   never.
   Panics:  out of memory, when it creates the stack. */
static ev_shadow__stack *ev_shadow__get(int make)
{
    pthread_once(&ev_shadow__once, ev_shadow__make_key);
    ev_shadow__stack *s = (ev_shadow__stack *)pthread_getspecific(ev_shadow__key);
    if (s == NULL && make) {
        s = (ev_shadow__stack *)ev_alloc(sizeof *s, 0);   /* zeroed: an empty EvArr */
        pthread_setspecific(ev_shadow__key, s);
    }
    return s;
}

/* The contract is in EV_shadow.h. */
void ev_shadow_push(const char *where, const char *file, int32_t line)
{
    ev_shadow__stack *s = ev_shadow__get(1);
    EvArr *a = &s->frames;
    if (ev_arr_reserve(a, a->length + 1, sizeof(ev_shadow__frame), _Alignof(ev_shadow__frame)) < 0) {
        return;   /* past the array ceiling: the frame is not recorded; a debug aid never aborts */
    }
    ev_shadow__frame *f = (ev_shadow__frame *)a->data + a->length;
    f->where = where;
    f->file = file;
    f->line = line;
    a->length += 1;
}

/* The contract is in EV_shadow.h. */
void ev_shadow_pop(void)
{
    ev_shadow__stack *s = ev_shadow__get(0);
    if (s != NULL && s->frames.length > 0) s->frames.length -= 1;
}

/* The contract is in EV_shadow.h. */
int64_t ev_shadow_depth(void)
{
    ev_shadow__stack *s = ev_shadow__get(0);
    return s == NULL ? 0 : s->frames.length;
}

/* The contract is in EV_shadow.h. */
void ev_shadow_print(void)
{
    dprintf(2, "STACKTRACE (innermost first):\n");
    ev_shadow__stack *s = ev_shadow__get(0);
    if (s == NULL) return;
    const ev_shadow__frame *f = (const ev_shadow__frame *)s->frames.data;
    for (int64_t i = s->frames.length - 1; i >= 0; --i) {
        dprintf(2, "  at %s (%s:%d)\n", f[i].where, f[i].file, (int)f[i].line);
    }
}
