/* ctrlAllocFixture.h — the counters ctrlAllocFixture.c keeps over ev_malloc / ev_free.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 */
#ifndef CTRL_ALLOC_FIXTURE_H
#define CTRL_ALLOC_FIXTURE_H

#include <stddef.h>

long fx_malloc_count(void);
long fx_free_count(void);
size_t fx_last_malloc_size(void);
size_t fx_last_malloc_align(void);
void *fx_last_free_ptr(void);

#endif
