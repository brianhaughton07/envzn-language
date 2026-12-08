/* EV_memory.h — the Envzn runtime's one allocator. Every block the runtime owns
 * comes from ev_malloc or ev_alloc and is returned through ev_free.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * The contract: `align` is a power of two, 0 meaning the default
 * (2 * sizeof(void*)). Size 0 returns NULL. A non-zero size never returns NULL:
 * out of memory ends the program. By default it writes one line and aborts,
 * which never unwinds, so the failure cannot cross a frame that has no unwind
 * tables. Built with EV_OOM_RAISE it raises ENVZN:OutOfMemoryError, which
 * RECOVER can catch (Constitution I.M.ii(b.iv)). Both paths print the same line.
 * A block from here is freed by ev_free and nothing else.
 *
 * EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
 * Does, When, Expects, Returns, Frees, Fails, Panics. "Out of memory" in a Panics
 * line means the build-time choice above: report and abort by default, or raise
 * OutOfMemoryError under EV_OOM_RAISE. */
#ifndef EV_MEMORY_H
#define EV_MEMORY_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Does:    allocates `size` bytes at `align`; the contents are unspecified.
   When:    a block the caller fills completely before reading it.
   Expects: size: any. align: a power of two, or 0 for the default.
   Returns: the block; NULL only for size 0.
   Frees:   nothing. The caller frees the block with ev_free.
   Fails:   never returns NULL for a non-zero size.
   Panics:  out of memory. */
void *ev_malloc (size_t size, size_t align);

/* Does:    allocates `size` zeroed bytes at `align`.
   When:    a block that must read as zero (an EMPTY cell, a fresh struct).
   Expects: size: any. align: a power of two, or 0 for the default.
   Returns: the zeroed block; NULL only for size 0.
   Frees:   nothing. The caller frees the block with ev_free.
   Fails:   never returns NULL for a non-zero size.
   Panics:  out of memory. */
void *ev_alloc  (size_t size, size_t align);

/* Allocate, copy, free: never C realloc, which has no aligned form.

   Does:    moves a block to a new one of `new_size`, keeping the shorter prefix.
   When:    resizing a block from this allocator; its address always changes.
   Expects: ptr: an ev_ block, or NULL. old_size: its size. new_size, align.
   Returns: the new block (bytes past old_size unspecified); NULL for new_size 0.
   Frees:   `ptr`. The caller frees the new block with ev_free.
   Fails:   never returns NULL for a non-zero size.
   Panics:  out of memory, before `ptr` is freed. */
void *ev_realloc(void *ptr, size_t old_size, size_t new_size, size_t align);

/* Does:    returns a block to the allocator.
   When:    a block from ev_malloc, ev_alloc or ev_realloc is no longer needed.
   Expects: ptr: such a block, or NULL.
   Returns: nothing.
   Frees:   the block.
   Fails:   never; NULL does nothing.
   Panics:  never. */
void  ev_free   (void *ptr);

/* Internal: EV_personality.c allocates the exception with this, so an
   out-of-memory raise cannot recurse into another out-of-memory raise.

   Does:    allocates like ev_malloc, but returns NULL when memory runs out.
   When:    the raise path only; everything else uses ev_malloc.
   Expects: size: any. align: a power of two, or 0 for the default.
   Returns: the block, or NULL (size 0, out of memory, or a size that wraps).
   Frees:   nothing. The caller frees the block with ev_free.
   Fails:   returns NULL.
   Panics:  never. */
void *ev_memory__try_malloc(size_t size, size_t align);

#ifdef __cplusplus
}
#endif

#endif /* EV_MEMORY_H */
