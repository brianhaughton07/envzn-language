/* ctrlAllocFixture.c — a counting stand-in for EV_memory.c, linked by the ctrl.alloc row in
 * its place, so ctrlAllocOracle.c can see every allocation the control block makes.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Only ev_malloc and ev_free are defined: a control block that reached for ev_alloc,
 * ev_realloc, or libc malloc/free directly would either fail to link or slip past these
 * counters, and the oracle's per-call counts catch the second. Every count is atomic, because
 * the oracle drops one block from four threads at once.
 */
#include "ctrlAllocFixture.h"

#include <stdatomic.h>
#include <stdlib.h>

static atomic_long fx_mallocs;
static atomic_long fx_frees;
static _Atomic size_t fx_last_size;
static _Atomic size_t fx_last_align;
static void *_Atomic fx_last_freed;

void *ev_malloc(size_t size, size_t align)
{
    atomic_fetch_add(&fx_mallocs, 1);
    atomic_store(&fx_last_size, size);
    atomic_store(&fx_last_align, align);
    return malloc(size);
}

void ev_free(void *ptr)
{
    atomic_fetch_add(&fx_frees, 1);
    atomic_store(&fx_last_freed, ptr);
    free(ptr);
}

long fx_malloc_count(void) { return atomic_load(&fx_mallocs); }
long fx_free_count(void) { return atomic_load(&fx_frees); }
size_t fx_last_malloc_size(void) { return atomic_load(&fx_last_size); }
size_t fx_last_malloc_align(void) { return atomic_load(&fx_last_align); }
void *fx_last_free_ptr(void) { return atomic_load(&fx_last_freed); }
