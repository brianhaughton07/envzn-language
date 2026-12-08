/* memoryOracle.c — the C oracle for the Envzn runtime's one allocator (EV_memory.c).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Built twice by run.sh: once as-is (the abort build) and once with
 * -DEV_OOM_RAISE (the raise build, linked with EV_personality.c). The
 * expectations are identical in both: an uncaught out-of-memory raise prints the
 * same line the abort path writes, and both end in SIGABRT. The out-of-memory
 * cases run in a forked child so the parent can read the child's stderr and
 * its terminating signal. Exits non-zero on any failed check.
 */
#include "EV_memory.h"

#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int failures;

static void check(int cond, const char *what)
{
    if (cond) {
        printf("  ok    %s\n", what);
    } else {
        printf("  FAIL  %s\n", what);
        failures++;
    }
}

static const size_t aligns[] = {0, 1, 8, 16, 64, 4096};
static const size_t sizes[] = {1, 24, 100, 4097};
#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

static void test_malloc_alignment(void)
{
    int ok = 1;
    for (size_t i = 0; i < COUNT(aligns); i++) {
        for (size_t j = 0; j < COUNT(sizes); j++) {
            void *p = ev_malloc(sizes[j], aligns[i]);
            if (p == NULL) {
                ok = 0;
                continue;
            }
            if (aligns[i] > 0 && (uintptr_t)p % aligns[i] != 0) {
                ok = 0;
            }
            ev_free(p);
        }
    }
    check(ok, "ev_malloc returns a non-NULL block aligned as asked, for every align/size");
}

static void test_alloc_zeroed(void)
{
    int ok = 1;
    for (size_t i = 0; i < COUNT(aligns); i++) {
        for (size_t j = 0; j < COUNT(sizes); j++) {
            /* dirty a block of the same shape first, so stale memory is likely */
            unsigned char *d = (unsigned char *)ev_malloc(sizes[j], aligns[i]);
            if (d != NULL) {
                memset(d, 0xAB, sizes[j]);
                ev_free(d);
            }
            unsigned char *p = (unsigned char *)ev_alloc(sizes[j], aligns[i]);
            if (p == NULL) {
                ok = 0;
                continue;
            }
            if (aligns[i] > 0 && (uintptr_t)p % aligns[i] != 0) {
                ok = 0;
            }
            for (size_t k = 0; k < sizes[j]; k++) {
                if (p[k] != 0) {
                    ok = 0;
                    break;
                }
            }
            ev_free(p);
        }
    }
    check(ok, "ev_alloc returns a zeroed block aligned as asked, for every align/size");
}

static void test_realloc(void)
{
    unsigned char *p = (unsigned char *)ev_malloc(64, 64);
    for (int i = 0; i < 64; i++) {
        p[i] = (unsigned char)i;
    }
    unsigned char *q = (unsigned char *)ev_realloc(p, 64, 200, 64);
    int ok = q != NULL && (uintptr_t)q % 64 == 0;
    for (int i = 0; ok && i < 64; i++) {
        if (q[i] != (unsigned char)i) {
            ok = 0;
        }
    }
    check(ok, "ev_realloc grow keeps the first 64 bytes and the 64 alignment");

    unsigned char *r = (unsigned char *)ev_realloc(q, 200, 10, 0);
    ok = r != NULL;
    for (int i = 0; ok && i < 10; i++) {
        if (r[i] != (unsigned char)i) {
            ok = 0;
        }
    }
    check(ok, "ev_realloc shrink keeps the first 10 bytes");
    ev_free(r);

    void *n = ev_realloc(NULL, 0, 32, 16);
    check(n != NULL && (uintptr_t)n % 16 == 0, "ev_realloc(NULL, 0, 32, 16) allocates, aligned to 16");
    ev_free(n);
}

static void test_zero_and_null(void)
{
    check(ev_malloc(0, 0) == NULL, "ev_malloc(0, 0) is NULL");
    check(ev_alloc(0, 64) == NULL, "ev_alloc(0, 64) is NULL");
    ev_free(NULL);
    check(1, "ev_free(NULL) returns");
}

static void test_try_malloc(void)
{
    check(ev_memory__try_malloc(SIZE_MAX >> 1, 0) == NULL,
          "ev_memory__try_malloc(SIZE_MAX >> 1, 0) is NULL");
    check(ev_memory__try_malloc(SIZE_MAX >> 1, 64) == NULL,
          "ev_memory__try_malloc(SIZE_MAX >> 1, 64) is NULL");
    check(ev_memory__try_malloc(SIZE_MAX - 8, 4096) == NULL,
          "ev_memory__try_malloc(SIZE_MAX - 8, 4096) is NULL (the round-up would wrap)");
}

/* ── the out-of-memory path, in a child ────────────────────────────────────*/

static void run_child(int which, char *err, size_t errcap, int *sig)
{
    int fds[2];
    err[0] = '\0';
    *sig = 0;
    if (pipe(fds) != 0) {
        return;
    }
    fflush(stdout);
    pid_t pid = fork();
    if (pid < 0) {
        close(fds[0]);
        close(fds[1]);
        return;
    }
    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], 2);
        close(fds[1]);
        switch (which) {
        case 0:
            (void)ev_malloc(SIZE_MAX >> 1, 0);
            break;
        case 1:
            (void)ev_alloc(SIZE_MAX >> 1, 0);
            break;
        case 2:
            (void)ev_realloc(NULL, 0, SIZE_MAX >> 1, 0);
            break;
        case 3:
            (void)ev_malloc(SIZE_MAX >> 1, 64);
            break;
        default:
            break;
        }
        _exit(0);
    }
    close(fds[1]);
    size_t len = 0;
    for (;;) {
        ssize_t n = read(fds[0], err + len, errcap - 1 - len);
        if (n <= 0) {
            break;
        }
        len += (size_t)n;
        if (len >= errcap - 1) {
            break;
        }
    }
    err[len] = '\0';
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    *sig = WIFSIGNALED(status) ? WTERMSIG(status) : 0;
}

static void test_oom(void)
{
    static const char *names[] = {
        "ev_malloc(SIZE_MAX >> 1, 0)",
        "ev_alloc(SIZE_MAX >> 1, 0)",
        "ev_realloc(NULL, 0, SIZE_MAX >> 1, 0)",
        "ev_malloc(SIZE_MAX >> 1, 64)",
    };
    char expected[256];
    snprintf(expected, sizeof expected,
             "envzn: uncaught PANIC ENVZN:OutOfMemoryError: out of memory allocating %zu bytes "
             "— no handler\n",
             SIZE_MAX >> 1);
    for (int which = 0; which < 4; which++) {
        char err[1024];
        int sig = 0;
        char what[160];
        run_child(which, err, sizeof err, &sig);
        snprintf(what, sizeof what, "%s dies by SIGABRT", names[which]);
        check(sig == SIGABRT, what);
        snprintf(what, sizeof what, "%s writes the uncaught-PANIC line, exactly", names[which]);
        check(strcmp(err, expected) == 0, what);
        if (strcmp(err, expected) != 0) {
            printf("        got: %s", err);
        }
    }
}

int main(void)
{
#if defined(EV_OOM_RAISE)
    printf("memoryOracle (raise build)\n");
#else
    printf("memoryOracle (abort build)\n");
#endif
    test_malloc_alignment();
    test_alloc_zeroed();
    test_realloc();
    test_zero_and_null();
    test_try_malloc();
    test_oom();

    if (failures != 0) {
        printf("memoryOracle: %d FAILED\n", failures);
        return 1;
    }
    printf("memoryOracle: PASS\n");
    return 0;
}
