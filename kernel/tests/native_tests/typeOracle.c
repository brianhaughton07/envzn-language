/* typeOracle.c — EV_type.c: the IS-A question (ev_is) and the dispatch-miss trap.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * What is pinned:
 *   - ev_is answers by CONTENT, never by address: two descriptors of one type (one per
 *     image, since libENVZN is a dylib) are the same type; a matching hash with a
 *     different name is not;
 *   - the EXTENDS chain and the lens list both answer yes, and nothing else does; NULL on
 *     either side is no;
 *   - ev_panic_dispatch_miss writes one line naming the class and the method to standard
 *     error and dies by SIGABRT, for a tagged object, an untagged one, a class with no
 *     display name, a missing method name, and with standard error closed (the write fails
 *     and the abort still comes). Each runs in a forked child.
 */
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "EV_type.h"
#include "ev_oracle.h"

/* Two hashes: the identity rule reads the hash first, so equal names share one here. */
#define H_SHAPE  0x1111111111111111ull
#define H_CIRCLE 0x2222222222222222ull
#define H_DRAW   0x3333333333333333ull
#define H_OTHER  0x4444444444444444ull

static const EvType T_DRAWABLE = {H_DRAW, "app:Drawable", NULL, NULL, 0, "Drawable", "app::Drawable", NULL};
static const EvType *const SHAPE_LENSES[] = {&T_DRAWABLE};
static const EvType T_SHAPE = {H_SHAPE, "app:Shape", NULL, SHAPE_LENSES, 1, "Shape", "app::Shape", NULL};
static const EvType T_CIRCLE = {H_CIRCLE, "app:Circle", &T_SHAPE, NULL, 0, "Circle", "app::Circle", NULL};
/* the same type as T_SHAPE, as a second image would hold it: another address, same content */
static const EvType T_SHAPE_COPY = {H_SHAPE, "app:Shape", NULL, NULL, 0, "Shape", "app::Shape", NULL};
/* a hash collision with T_SHAPE under another name: must never answer yes */
static const EvType T_COLLIDES = {H_SHAPE, "app:Impostor", NULL, NULL, 0, "Impostor", "app::Impostor", NULL};
static const EvType T_UNRELATED = {H_OTHER, "app:Other", NULL, NULL, 0, "Other", "app::Other", NULL};
static const EvType T_NO_DISPLAY = {H_OTHER, "app:Hidden", NULL, NULL, 0, NULL, NULL, NULL};

/* An object: its first word is its concrete class's descriptor. */
typedef struct { const EvType *classname; int payload; } object;

/* Run ev_panic_dispatch_miss in a forked child; return its stderr in `out` and whether it
   died by SIGABRT. `close_stderr` closes fd 2 first, so the trap's write fails. */
static int dispatch_miss_in_child(const void *self, const char *method, int close_stderr, char *out, size_t cap) {
    int fds[2];
    if (pipe(fds) != 0) { return 0; }
    fflush(NULL);
    const pid_t pid = fork();
    if (pid == 0) {
        close(fds[0]);
        if (close_stderr) { close(2); } else { dup2(fds[1], 2); }
        close(fds[1]);
        ev_panic_dispatch_miss(self, method);
    }
    close(fds[1]);
    size_t n = 0;
    ssize_t r;
    while (n + 1 < cap && (r = read(fds[0], out + n, cap - 1 - n)) > 0) { n += (size_t)r; }
    out[n] = '\0';
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

int main(void) {
    /* ── ev_is ─────────────────────────────────────────────────────────── */
    EV_CHECK(ev_is(&T_CIRCLE, &T_CIRCLE) == 1, "a type is itself");
    EV_CHECK(ev_is(&T_CIRCLE, &T_SHAPE) == 1, "a type is its parent");
    EV_CHECK(ev_is(&T_SHAPE, &T_DRAWABLE) == 1, "a type is each of its lenses");
    EV_CHECK(ev_is(&T_SHAPE, &T_CIRCLE) == 0, "a parent is not its child");
    EV_CHECK(ev_is(&T_CIRCLE, &T_SHAPE_COPY) == 1, "identity is by content: another descriptor of the same type");
    EV_CHECK(ev_is(&T_SHAPE, &T_COLLIDES) == 0, "a matching hash under another name is not the type");
    EV_CHECK(ev_is(&T_SHAPE, &T_UNRELATED) == 0, "an unrelated type is not the type");
    EV_CHECK(ev_is(NULL, &T_SHAPE) == 0, "NULL type is 0");
    EV_CHECK(ev_is(&T_SHAPE, NULL) == 0, "NULL target is 0");
    EV_CHECK(ev_is(NULL, NULL) == 0, "NULL on both sides is 0");

    /* ── ev_tag_of ─────────────────────────────────────────────────────── */
    const object circle = {&T_CIRCLE, 7};
    EV_CHECK(ev_tag_of(&circle) == &T_CIRCLE, "an object's tag is its first word");
    EV_CHECK(ev_tag_of(NULL) == NULL, "NULL has no tag");

    /* ── ev_panic_dispatch_miss ────────────────────────────────────────── */
    char text[512];
    EV_CHECK(dispatch_miss_in_child(&circle, "draw", 0, text, sizeof text), "dispatch miss dies by SIGABRT");
    EV_CHECK(strstr(text, "no dispatch case for app::Circle in draw") != NULL,
             "dispatch miss names the class and the method: %s", text);
    EV_CHECK(strstr(text, "a compiler defect") != NULL, "dispatch miss says it is a compiler defect: %s", text);

    EV_CHECK(dispatch_miss_in_child(NULL, "draw", 0, text, sizeof text), "dispatch miss on NULL dies by SIGABRT");
    EV_CHECK(strstr(text, "for an untagged object in draw") != NULL, "NULL reads as an untagged object: %s", text);

    const object hidden = {&T_NO_DISPLAY, 0};
    EV_CHECK(dispatch_miss_in_child(&hidden, NULL, 0, text, sizeof text), "dispatch miss, no display name, dies by SIGABRT");
    EV_CHECK(strstr(text, "for an untagged object in ?") != NULL,
             "a class with no display name reads as untagged, a missing method as ?: %s", text);

    EV_CHECK(dispatch_miss_in_child(&circle, "draw", 1, text, sizeof text),
             "dispatch miss with standard error closed still dies by SIGABRT");
    EV_CHECK(text[0] == '\0', "nothing reaches a closed standard error");

    return ev_oracle_finish("typeOracle");
}
