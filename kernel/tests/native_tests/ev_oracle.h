/* ev_oracle.h — the shared check and observation macros for the kernel's C oracles.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Header-only, C11 and C++20 clean. One oracle is one translation unit with a
 * `main`, so the state below is `static` and each oracle has its own.
 *
 * EV_CHECK(cond, fmt, ...)    a failed check prints `FAIL file:line: <message>` and
 *                             is counted; the oracle keeps going, so one run reports
 *                             every failure rather than the first.
 * EV_OBSERVE(key, fmt, ...)   records a value the oracle computed, as `key<TAB>value`,
 *                             to the file named by $EV_OBSERVE_LOG (a no-op when it is
 *                             unset). The runner diffs the ref log against the impl
 *                             log, so a value nobody thought to assert still has to
 *                             agree between today's C++ and the new C. A key must be
 *                             unique and stable: it is the diff's join column, and
 *                             `allowed_diffs.tsv` names ruled differences by it.
 * ev_oracle_finish(name)      prints `<name>: PASS (<n> checks)` or
 *                             `<name>: FAIL (<f> of <n> checks)` as the LAST line
 *                             (the runner reports that line) and returns the exit code.
 *
 * Values that vary run to run (an mtime, a random draw, a temp path) must be
 * observed as properties (`set`, `in-range`, a path relative to the test root),
 * never raw, or the differential fails on noise.
 */
#ifndef EV_ORACLE_H
#define EV_ORACLE_H

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

static long ev_oracle_checks = 0;
static long ev_oracle_failures = 0;
static FILE *ev_oracle_log = NULL;
static int ev_oracle_log_opened = 0;

static inline void ev_oracle_fail(const char *file, int line, const char *fmt, ...) {
    va_list ap;
    ev_oracle_failures++;
    fprintf(stderr, "FAIL %s:%d: ", file, line);
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
}

static inline void ev_oracle_observe(const char *key, const char *fmt, ...) {
    va_list ap;
    if (!ev_oracle_log_opened) {
        const char *path = getenv("EV_OBSERVE_LOG");
        ev_oracle_log_opened = 1;
        if (path != NULL && path[0] != '\0') {
            ev_oracle_log = fopen(path, "w");
            if (ev_oracle_log == NULL) {
                fprintf(stderr, "ev_oracle: cannot open observation log %s\n", path);
                exit(2);
            }
        }
    }
    if (ev_oracle_log == NULL) {
        return;
    }
    fprintf(ev_oracle_log, "%s\t", key);
    va_start(ap, fmt);
    vfprintf(ev_oracle_log, fmt, ap);
    va_end(ap);
    fputc('\n', ev_oracle_log);
}

#define EV_CHECK(cond, ...)                                         \
    do {                                                            \
        ev_oracle_checks++;                                         \
        if (!(cond)) {                                              \
            ev_oracle_fail(__FILE__, __LINE__, __VA_ARGS__);        \
        }                                                           \
    } while (0)

#define EV_OBSERVE(key, ...) ev_oracle_observe((key), __VA_ARGS__)

static inline int ev_oracle_finish(const char *name) {
    if (ev_oracle_log != NULL) {
        fclose(ev_oracle_log);
        ev_oracle_log = NULL;
    }
    if (ev_oracle_failures == 0) {
        printf("%s: PASS (%ld checks)\n", name, ev_oracle_checks);
        return 0;
    }
    printf("%s: FAIL (%ld of %ld checks)\n", name, ev_oracle_failures, ev_oracle_checks);
    return 1;
}

#endif /* EV_ORACLE_H */
