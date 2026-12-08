/* EV_memory.c — the Envzn runtime's one allocator (see EV_memory.h).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * It depends on the C library only. The alignment rule is the kernel's one
 * implementation: malloc up to two words, C11 aligned_alloc above (its size
 * must be a multiple of the alignment). free reclaims both.
 *
 * ev_realloc is allocate + copy + free, never C realloc: C has no aligned
 * realloc, and the caller passes old_size, so no platform malloc_size is needed. */
#include "EV_memory.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(EV_OOM_RAISE)
#include "EV_personality.h"
#endif

#define EV_MEMORY_DEFAULT_ALIGN (2 * sizeof(void *))

/* The contract is in EV_memory.h. */
void *ev_memory__try_malloc(size_t size, size_t align)
{
    if (size == 0) {
        return NULL;
    }
    if (align <= EV_MEMORY_DEFAULT_ALIGN) { /* 0 is the default, and is below it */
        return malloc(size);
    }
    size_t rem = size % align;
    if (rem != 0) {
        if (size > SIZE_MAX - (align - rem)) {
            return NULL; /* the round-up would wrap */
        }
        size += align - rem;
    }
    return aligned_alloc(align, size);
}

#if !defined(EV_OOM_RAISE)
/* The abort path's report. write(2) only — no stdio, no formatting library, no
 * allocation — because the one thing this path knows is that memory ran out.
 * The text is the uncaught-PANIC line EV_personality.c prints for the raise
 * build, byte for byte, so a reader sees one message whichever way the kernel
 * was built.
 *
 * Does:    writes the out-of-memory line, naming `size`, to standard error.
 * When:    the abort build only, just before abort().
 * Expects: size: the bytes the failed allocation asked for.
 * Returns: nothing.
 * Frees:   nothing; it allocates nothing.
 * Fails:   silently: a failed write is ignored.
 * Panics:  never. */
static void ev_memory__write_oom(size_t size)
{
    static const char head[] =
        "envzn: uncaught PANIC ENVZN:OutOfMemoryError: out of memory allocating ";
    static const char tail[] = " bytes — no handler\n";
    char digits[24];
    size_t nd = 0;
    do {
        digits[nd++] = (char)('0' + (int)(size % 10));
        size /= 10;
    } while (size != 0);

    char line[sizeof head + sizeof digits + sizeof tail];
    size_t len = sizeof head - 1;
    memcpy(line, head, len);
    while (nd > 0) {
        line[len++] = digits[--nd];
    }
    memcpy(line + len, tail, sizeof tail - 1);
    len += sizeof tail - 1;
    (void)!write(2, line, len);
}
#endif

/* Out of memory for a non-zero `size`. What happens is a build-time choice.
 * Default: report and abort, which never unwinds. EV_OOM_RAISE: raise
 * ENVZN:OutOfMemoryError, which a RECOVER of it or of ResourceExhaustedError
 * catches.
 *
 * Does:    ends the failed allocation: reports and aborts, or raises.
 * When:    an allocation of a non-zero `size` got no memory.
 * Expects: size: the bytes that were asked for.
 * Returns: never.
 * Frees:   nothing.
 * Fails:   always: it aborts or raises.
 * Panics:  OutOfMemoryError under EV_OOM_RAISE; otherwise it aborts. */
_Noreturn static void ev_memory__oom(size_t size)
{
#if defined(EV_OOM_RAISE)
    ev_panic_oom(size);
#else
    ev_memory__write_oom(size);
    abort();
#endif
}

/* The contract is in EV_memory.h. */
void *ev_malloc(size_t size, size_t align)
{
    void *p = ev_memory__try_malloc(size, align);
    if (p == NULL && size != 0) {
        ev_memory__oom(size);
    }
    return p;
}

/* The contract is in EV_memory.h. */
void *ev_alloc(size_t size, size_t align)
{
    if (size == 0) {
        return NULL;
    }
    void *p;
    if (align <= EV_MEMORY_DEFAULT_ALIGN) {
        p = calloc(1, size);
    } else {
        /* there is no aligned calloc */
        p = ev_memory__try_malloc(size, align);
        if (p != NULL) {
            memset(p, 0, size);
        }
    }
    if (p == NULL) {
        ev_memory__oom(size);
    }
    return p;
}

/* The contract is in EV_memory.h. */
void *ev_realloc(void *ptr, size_t old_size, size_t new_size, size_t align)
{
    void *nd = ev_malloc(new_size, align);
    if (ptr != NULL) {
        size_t keep = old_size < new_size ? old_size : new_size;
        if (keep > 0) {
            memcpy(nd, ptr, keep);
        }
        free(ptr);
    }
    return nd;
}

/* The contract is in EV_memory.h. */
void ev_free(void *ptr) { free(ptr); }
