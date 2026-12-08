/* ctrlOracle.c — the C oracle for the heap control block (EV_ctrl_native.c).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * ev_ctrl_new hands back an opaque pointer to a 12-byte block — `alive` (an atomic
 * bool) at 0, `weak_count` at 4, `strong_count` at 8 — which the C++ handles in
 * EV_handles.hpp also read. This oracle declares a THIRD copy of that layout and
 * _Static_asserts it, then reads the block through it, so a field that moves in
 * the .c without the mirrors moving too is a test failure as well as a build one.
 *
 * Pinned: new() stores the three fields it is given; publish sets alive, expire
 * clears it; drop releases one weak slot and leaves a block with slots remaining
 * readable; the drop that takes the last slot frees the block. Freeing is proven
 * by the sanitizers rather than by a read — the oracle never touches a block after
 * its last drop, so a double free or a use after free in the shim is an ASan
 * report, and four threads each dropping one slot of a weak=4 block must free it
 * exactly once with neither ASan nor TSan complaining. (A block that is never
 * freed is not caught here: leak detection is off in the runner and unsupported on
 * macOS.) Then 1000 new/publish/expire/drop cycles.
 */
#include "ev_oracle.h"
#include "EV_ctrl_native.hpp"

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct ctrl_mirror {
    _Atomic bool alive;
    _Atomic uint32_t weak_count;
    _Atomic uint32_t strong_count;
};

_Static_assert(sizeof(struct ctrl_mirror) == 12, "the control block is 12 bytes");
_Static_assert(offsetof(struct ctrl_mirror, alive) == 0, "alive at offset 0");
_Static_assert(offsetof(struct ctrl_mirror, weak_count) == 4, "weak_count at offset 4");
_Static_assert(offsetof(struct ctrl_mirror, strong_count) == 8, "strong_count at offset 8");

static bool alive_of(void *c) { return atomic_load(&((struct ctrl_mirror *)c)->alive); }
static uint32_t weak_of(void *c) { return atomic_load(&((struct ctrl_mirror *)c)->weak_count); }
static uint32_t strong_of(void *c) { return atomic_load(&((struct ctrl_mirror *)c)->strong_count); }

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
    void *c = ev_ctrl_new(false, 1, 0);
    EV_CHECK(c != NULL, "ev_ctrl_new returned a block");
    EV_CHECK(alive_of(c) == false, "new(false,1,0): alive false");
    EV_CHECK(weak_of(c) == 1, "new(false,1,0): weak 1 (got %u)", weak_of(c));
    EV_CHECK(strong_of(c) == 0, "new(false,1,0): strong 0 (got %u)", strong_of(c));
    ev_ctrl_publish(c);
    EV_CHECK(alive_of(c) == true, "publish sets alive");
    ev_ctrl_expire(c);
    EV_CHECK(alive_of(c) == false, "expire clears alive");
    ev_ctrl_drop(c);   /* last slot: freed; not touched again */

    c = ev_ctrl_new(true, 2, 5);
    EV_CHECK(alive_of(c) == true, "new(true,2,5): alive true");
    EV_CHECK(weak_of(c) == 2, "new(true,2,5): weak 2 (got %u)", weak_of(c));
    EV_CHECK(strong_of(c) == 5, "new(true,2,5): strong 5 (got %u)", strong_of(c));
    ev_ctrl_drop(c);
    EV_CHECK(weak_of(c) == 1, "drop on weak=2 leaves weak 1 (got %u)", weak_of(c));
    EV_CHECK(alive_of(c) == true && strong_of(c) == 5,
             "drop on weak=2 leaves the block readable and its other fields alone");
    ev_ctrl_drop(c);   /* second drop frees it; ASan reports a double free / UAF here */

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
    EV_CHECK(1, "%d concurrent drops of a weak=%d block completed (ASan/TSan judge the free)",
             DROPPERS, DROPPERS);

    long bad = 0;
    for (int i = 0; i < 1000; i++) {
        void *k = ev_ctrl_new(false, 1, 0);
        ev_ctrl_publish(k);
        if (!alive_of(k)) bad++;
        ev_ctrl_expire(k);
        if (alive_of(k)) bad++;
        ev_ctrl_drop(k);
    }
    EV_CHECK(bad == 0, "1000 new/publish/expire/drop cycles: %ld wrong alive reads", bad);

    return ev_oracle_finish("ctrlOracle");
}
