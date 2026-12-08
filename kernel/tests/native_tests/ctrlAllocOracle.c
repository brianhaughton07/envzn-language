/* ctrlAllocOracle.c — the control block allocates from the runtime's one allocator.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * kernel/CLAUDE.md: every block the runtime owns comes from ev_malloc and goes back through
 * ev_free. Until 2026-11-11 the control block used libc malloc + abort() and free(), which
 * skipped the out-of-memory report and the EV_OOM_RAISE path. This row links
 * ctrlAllocFixture.c in place of EV_memory.c and counts.
 *
 * Pinned: each ev_ctrl_new is exactly one ev_malloc, of the block's own size, at the default
 * alignment (0, which EV_memory.h defines as 2 * sizeof(void*) — enough for the block's
 * atomics); a drop that leaves a slot frees nothing; the drop that takes the last slot is
 * exactly one ev_free, of the pointer new returned; publish and expire allocate and free
 * nothing; four threads dropping a weak=4 block free it exactly once; and 1000 full cycles
 * balance to 1000 mallocs and 1000 frees.
 */
#include "ev_oracle.h"
#include "EV_ctrl_native.hpp"
#include "ctrlAllocFixture.h"

#include <pthread.h>
#include <stdalign.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

struct ctrl_mirror {
    _Atomic bool alive;
    _Atomic uint32_t weak_count;
    _Atomic uint32_t strong_count;
};

#define DROPPERS 4

static atomic_int gate_ready;
static atomic_int gate_go;

static void *dropper(void *c)
{
    atomic_fetch_add(&gate_ready, 1);
    while (!atomic_load(&gate_go)) {
    }
    ev_ctrl_drop(c);
    return NULL;
}

int main(void)
{
    long m0 = fx_malloc_count(), f0 = fx_free_count();
    void *c = ev_ctrl_new(false, 1, 0);
    EV_CHECK(fx_malloc_count() == m0 + 1, "new: exactly one ev_malloc (got %ld)", fx_malloc_count() - m0);
    EV_CHECK(fx_last_malloc_size() == sizeof(struct ctrl_mirror),
             "new: ev_malloc of the block's size, %zu (got %zu)", sizeof(struct ctrl_mirror),
             fx_last_malloc_size());
    EV_CHECK(fx_last_malloc_align() == 0, "new: default alignment, 0 (got %zu)", fx_last_malloc_align());
    EV_CHECK(2 * sizeof(void *) >= alignof(struct ctrl_mirror),
             "the default alignment covers the block's atomics");
    EV_CHECK(((uintptr_t)c % alignof(struct ctrl_mirror)) == 0, "new: the block is aligned");

    ev_ctrl_publish(c);
    ev_ctrl_expire(c);
    EV_CHECK(fx_malloc_count() == m0 + 1 && fx_free_count() == f0,
             "publish and expire neither allocate nor free");
    ev_ctrl_drop(c);
    EV_CHECK(fx_free_count() == f0 + 1, "last drop: exactly one ev_free (got %ld)", fx_free_count() - f0);
    EV_CHECK(fx_last_free_ptr() == c, "last drop: ev_free of the pointer new returned");

    m0 = fx_malloc_count();
    f0 = fx_free_count();
    c = ev_ctrl_new(true, 3, 1);
    ev_ctrl_drop(c);
    EV_CHECK(fx_free_count() == f0, "drop on weak=3: no ev_free");
    ev_ctrl_drop(c);
    EV_CHECK(fx_free_count() == f0, "drop on weak=2: no ev_free");
    ev_ctrl_drop(c);
    EV_CHECK(fx_free_count() == f0 + 1, "drop on weak=1: one ev_free (got %ld)", fx_free_count() - f0);
    EV_CHECK(fx_last_free_ptr() == c, "the third drop frees the block new returned");
    EV_CHECK(fx_malloc_count() == m0 + 1, "one block, one ev_malloc");

    f0 = fx_free_count();
    void *shared = ev_ctrl_new(true, DROPPERS, 0);
    pthread_t t[DROPPERS];
    for (int i = 0; i < DROPPERS; i++) {
        pthread_create(&t[i], NULL, dropper, shared);
    }
    while (atomic_load(&gate_ready) < DROPPERS) {
    }
    atomic_store(&gate_go, 1);
    for (int i = 0; i < DROPPERS; i++) {
        pthread_join(t[i], NULL);
    }
    EV_CHECK(fx_free_count() == f0 + 1, "%d concurrent drops of a weak=%d block: one ev_free (got %ld)",
             DROPPERS, DROPPERS, fx_free_count() - f0);
    EV_CHECK(fx_last_free_ptr() == shared, "the concurrent drops free the shared block");

    m0 = fx_malloc_count();
    f0 = fx_free_count();
    for (int i = 0; i < 1000; i++) {
        void *k = ev_ctrl_new(false, 1, 0);
        ev_ctrl_publish(k);
        ev_ctrl_expire(k);
        ev_ctrl_drop(k);
    }
    EV_CHECK(fx_malloc_count() - m0 == 1000 && fx_free_count() - f0 == 1000,
             "1000 cycles: 1000 ev_malloc, 1000 ev_free (got %ld, %ld)", fx_malloc_count() - m0,
             fx_free_count() - f0);

    return ev_oracle_finish("ctrlAllocOracle");
}
