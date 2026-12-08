/* panicsOracle.c — the C oracle for the four LLVM-side math panics
 * (EV_checks_native.c) and the out-of-memory raise (EV_personality.c).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Each panic runs in a forked child with no handler on the stack, so the
 * raise is uncaught: the parent checks the child died by SIGABRT and that its
 * stderr is exactly the uncaught-PANIC line, error type and message included.
 * Design: docs/specifications-drafted/kernel-runtime-natives-design.md §3.
 * Exits non-zero on any failed check.
 */
#include "EV_personality.h"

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
            ev_panic_overflow();
        case 1:
            ev_panic_divide_by_zero();
        case 2:
            ev_panic_divide_overflow();
        case 3:
            ev_panic_shift_count();
        case 4:
            ev_panic_oom(4096);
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

int main(void)
{
    static const char *names[] = {
        "ev_panic_overflow()",       "ev_panic_divide_by_zero()", "ev_panic_divide_overflow()",
        "ev_panic_shift_count()",    "ev_panic_oom(4096)",
    };
    static const char *expected[] = {
        "envzn: uncaught PANIC ENVZN:MathError: integer arithmetic overflow — no handler\n",
        "envzn: uncaught PANIC ENVZN:MathError: division by zero — no handler\n",
        "envzn: uncaught PANIC ENVZN:MathError: division overflow (minimum value divided by -1) "
        "— no handler\n",
        "envzn: uncaught PANIC ENVZN:MathError: shift count out of range for the operand's width "
        "— no handler\n",
        "envzn: uncaught PANIC ENVZN:OutOfMemoryError: out of memory allocating 4096 bytes "
        "— no handler\n",
    };
    for (int which = 0; which < 5; which++) {
        char err[1024];
        int sig = 0;
        char what[160];
        run_child(which, err, sizeof err, &sig);
        snprintf(what, sizeof what, "%s dies by SIGABRT", names[which]);
        check(sig == SIGABRT, what);
        snprintf(what, sizeof what, "%s writes the uncaught-PANIC line, exactly", names[which]);
        check(strcmp(err, expected[which]) == 0, what);
        if (strcmp(err, expected[which]) != 0) {
            printf("        got: %s", err);
        }
    }

    /* Reading a panic without binding it, as an entry frame's uncaught report does:
       neither read aborts, and neither returns NULL where the contract says it cannot. */
    {
        EvPanic p;
        memset(&p, 0, sizeof p);
        int payload = 42;
        p.payload = &payload;
        snprintf(p.message, sizeof p.message, "%s", "index 9 out of range");
        check(ev_panic_payload(&p) == &payload, "ev_panic_payload returns the Error instance");
        check(strcmp(ev_panic_message(&p), "index 9 out of range") == 0, "ev_panic_message returns the check's words");
        p.payload = NULL;
        p.message[0] = '\0';
        check(ev_panic_payload(&p) == NULL, "ev_panic_payload is NULL for an injected check's panic");
        check(strcmp(ev_panic_message(&p), "") == 0, "ev_panic_message is empty when there are no words");
        check(ev_panic_payload(NULL) == NULL, "ev_panic_payload of NULL is NULL");
        check(ev_panic_message(NULL) != NULL && ev_panic_message(NULL)[0] == '\0', "ev_panic_message of NULL is \"\", never NULL");
    }

    if (failures != 0) {
        printf("panicsOracle: %d FAILED\n", failures);
        return 1;
    }
    printf("panicsOracle: PASS\n");
    return 0;
}
