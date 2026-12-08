// EV_buf.c — implementation of the all-C storage substrate (see EV_buf.h).
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// It depends on the C library, the checked byte arithmetic (EV_ckarith_native.h)
// and the kernel allocator (EV_memory.h), and on nothing else. Growth policy is
// not here by design: it is the caller's. Neither is capacity: the caller owns
// that number and passes it in.
#include "EV_buf.h"
#include "EV_ckarith_native.h"
#include "EV_memory.h"
#include <stdlib.h>
#include <string.h>

/* The contract is in EV_buf.h. */
int ev_buf_resize(void** heap, int64_t old_cap, int64_t new_cap, int64_t live,
                  size_t esz, size_t ealign) {
    if (new_cap <= old_cap) { return 0; }        /* already fits — never shrinks */

    /* Checked byte products. `capacity * esz` is the product that overflows
       before the slot count does, and a wrapped product allocates a small block
       for a huge array: every later write is then out of bounds, which breaks
       the memory-safety floor (Constitution I.A). One caller, `ev_arr__resize`,
       bounds `new_cap` against the byte ceiling first, but this is a public
       entry point with another caller that does not (`EV_process_native.c`), so
       the check belongs here, at the allocation, and not in one of the callers. */
    size_t want_bytes, live_bytes;
    if (ev_ck_bytes(new_cap, esz, &want_bytes)) { return -1; }
    if (ev_ck_bytes(live, esz, &live_bytes))    { return -1; }

    /* A fresh block (nothing live to carry over) comes zeroed from ev_alloc. For
       a large block the OS hands back zero pages, so the memset below is skipped
       for it. */
    const int fresh = !(live > 0 && *heap);
    void* nd = fresh ? ev_alloc(want_bytes, ealign) : ev_malloc(want_bytes, ealign);

    if (live > 0 && *heap) { memcpy(nd, *heap, live_bytes); }
    /* Every block is zeroed past its live slots, so a fresh or grown array never
       exposes stale heap bytes: a value slot reads as zero and a handle slot as
       EMPTY. It is one memset, measured at 0-8% on fill workloads. */
    if (!fresh) { memset((char*)nd + live_bytes, 0, want_bytes - live_bytes); }
    ev_free(*heap);                              /* ev_free(NULL) is a no-op */

    *heap = nd;
    return 1;
}

/* The contract is in EV_buf.h. */
void ev_buf_free(void** heap) {
    if (*heap) { ev_free(*heap); *heap = NULL; }
}
