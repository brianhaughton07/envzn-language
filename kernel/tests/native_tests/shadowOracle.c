/* shadowOracle.c — the call-frame shadow stack behind STACKTRACE (EV_shadow.c).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Pinned: push / pop track the depth; print writes, to fd 2, the header line and one
 * `  at <where> (<file>:<line>)` line per frame, innermost first, byte for byte; an empty stack
 * prints the header alone; a pop on an empty stack does nothing; 10,000 nested frames push, print
 * (the last and first lines checked) and pop back to zero; four threads each keep their own stack
 * (their depths never see each other's frames), and a thread that ends with frames still pushed
 * has them freed by the key destructor (ASan/LSan where supported). fd 2 is redirected into a
 * temporary file for each print and restored after.
 */
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "EV_shadow.h"
#include "ev_oracle.h"

/* fd 2 goes to a temporary file for the print (a pipe would block once the 10,000-frame trace
   passes the pipe's buffer, with nobody reading yet). */
static char *capture_print(void)
{
    FILE *tmp = tmpfile();
    if (tmp == NULL) exit(2);
    int saved = dup(2);
    dup2(fileno(tmp), 2);
    ev_shadow_print();
    dup2(saved, 2);
    close(saved);
    long len = ftell(tmp) >= 0 ? (fseek(tmp, 0, SEEK_END), ftell(tmp)) : 0;
    rewind(tmp);
    char *buf = malloc((size_t)len + 1);
    size_t got = fread(buf, 1, (size_t)len, tmp);
    buf[got] = '\0';
    fclose(tmp);
    return buf;
}

#define THREADS 4
#define PER 500
static atomic_int bad_depth;

static void *worker(void *arg)
{
    int id = (int)(intptr_t)arg;
    for (int k = 0; k < PER; k++) {
        ev_shadow_push("W.step", "worker.ev", id * 1000 + k);
        if (ev_shadow_depth() != k + 1) atomic_fetch_add(&bad_depth, 1);
    }
    for (int k = PER; k > PER / 2; k--) {
        ev_shadow_pop();
        if (ev_shadow_depth() != k - 1) atomic_fetch_add(&bad_depth, 1);
    }
    return NULL;   /* ends with PER/2 frames pushed: the key destructor frees them */
}

int main(void)
{
    EV_CHECK(ev_shadow_depth() == 0, "a new thread's stack is empty");
    char *out = capture_print();
    EV_CHECK(strcmp(out, "STACKTRACE (innermost first):\n") == 0,
             "an empty stack prints the header alone, got \"%s\"", out);
    free(out);

    ev_shadow_pop();
    EV_CHECK(ev_shadow_depth() == 0, "a pop on an empty stack does nothing");

    ev_shadow_push("Main.start", "app.ev", 12);
    ev_shadow_push("Account.INIT", "Account.ev", 7);
    ev_shadow_push("Account.deposit", "Account.ev", 30);
    EV_CHECK(ev_shadow_depth() == 3, "three pushes, depth 3");
    out = capture_print();
    EV_CHECK(strcmp(out, "STACKTRACE (innermost first):\n"
                         "  at Account.deposit (Account.ev:30)\n"
                         "  at Account.INIT (Account.ev:7)\n"
                         "  at Main.start (app.ev:12)\n") == 0,
             "three frames print innermost first, got \"%s\"", out);
    free(out);
    ev_shadow_pop();
    out = capture_print();
    EV_CHECK(strstr(out, "Account.deposit") == NULL && strstr(out, "Account.INIT") != NULL,
             "a popped frame no longer prints");
    free(out);
    ev_shadow_pop();
    ev_shadow_pop();
    EV_CHECK(ev_shadow_depth() == 0, "every push popped, depth 0");

    for (int k = 0; k < 10000; k++) ev_shadow_push("Deep.recurse", "deep.ev", k);
    EV_CHECK(ev_shadow_depth() == 10000, "10,000 nested frames");
    out = capture_print();
    const char *head = "STACKTRACE (innermost first):\n  at Deep.recurse (deep.ev:9999)\n";
    const char *tail = "  at Deep.recurse (deep.ev:0)\n";
    size_t n = strlen(out), tl = strlen(tail);
    EV_CHECK(strncmp(out, head, strlen(head)) == 0, "the innermost of 10,000 prints first");
    EV_CHECK(n > tl && strcmp(out + n - tl, tail) == 0, "the outermost of 10,000 prints last");
    free(out);
    for (int k = 0; k < 10000; k++) ev_shadow_pop();
    EV_CHECK(ev_shadow_depth() == 0, "10,000 pops back to depth 0");

    ev_shadow_push("Main.start", "app.ev", 12);
    pthread_t t[THREADS];
    for (int i = 0; i < THREADS; i++) pthread_create(&t[i], NULL, worker, (void *)(intptr_t)i);
    for (int i = 0; i < THREADS; i++) pthread_join(t[i], NULL);
    EV_CHECK(atomic_load(&bad_depth) == 0, "%d threads keep separate stacks (%d wrong depths)",
             THREADS, atomic_load(&bad_depth));
    EV_CHECK(ev_shadow_depth() == 1, "the main thread's stack is untouched by the workers");
    ev_shadow_pop();
    return ev_oracle_finish("shadowOracle");
}
