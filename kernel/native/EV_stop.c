/* EV_stop.c — program stopping. The contracts are in EV_stop.h.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Every field below is a C scalar with static storage, so nothing here registers a
 * destructor (graceful-exit design, P1). The stored first-reason line is allocated
 * once and kept until the process ends. Writes go to file descriptor 2 with
 * write(2), unbuffered, so nothing is lost when the supervisor calls _exit. */
#include "EV_stop.h"

#include "EV_cstr.h"
#include "EV_memory.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static _Atomic int g_stopping;
static _Atomic int64_t g_stop_start_ms;
static _Atomic(char *) g_line;          /* the first reason's report line, or NULL */
static _Atomic int g_more;              /* failures after the first */
static _Atomic int g_exit_code = 1;
static _Atomic int g_reported;          /* claimed once, by main or the supervisor */
static _Thread_local int32_t t_drop_depth;

static pthread_mutex_t g_count_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_count_cv = PTHREAD_COND_INITIALIZER;
static int64_t g_live_threads;          /* kernel threads started and not yet ended */

/* Does:    the monotonic clock in milliseconds.
   When:    the stop's start time and the time left to its deadline.
   Expects: nothing.
   Returns: milliseconds since an arbitrary fixed point.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
static int64_t ev_stop__now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

/* Does:    the stop deadline: EV_STOP_DEADLINE_MS when it is set to a positive number,
            else EV_STOP_DEFAULT_DEADLINE_MS.
   When:    the supervisor's sleep and main's wait.
   Expects: nothing.
   Returns: milliseconds, above 0.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
static int64_t ev_stop__deadline_ms(void)
{
    const char *e = getenv("EV_STOP_DEADLINE_MS");
    if (e != NULL && *e != '\0') {
        long long v = atoll(e);
        if (v > 0) {
            return (int64_t)v;
        }
    }
    return EV_STOP_DEFAULT_DEADLINE_MS;
}

/* Does:    writes n bytes of p to standard error, retrying a short write.
   When:    every report line.
   Expects: p: n readable bytes.
   Returns: nothing.
   Frees:   nothing.
   Fails:   silently, on a write error: there is nowhere left to report it.
   Panics:  never. */
static void ev_stop__write_all(const char *p, size_t n)
{
    while (n > 0) {
        ssize_t w = write(2, p, n);
        if (w <= 0) {
            return;
        }
        p += w;
        n -= (size_t)w;
    }
}

/* Does:    the stored first-reason line, or a fallback when no reason was recorded.
   When:    the report, by main or the supervisor.
   Expects: nothing.
   Returns: a NUL-terminated line ending in a newline.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
static const char *ev_stop__stored_line(void)
{
    const char *l = atomic_load(&g_line);
    return l != NULL ? l : EV_STOP_REPORT_PREFIX "(unknown)\n";
}

/* Does:    the number of kernel threads still live.
   When:    the deadline line.
   Expects: nothing.
   Returns: the count.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
static int64_t ev_stop__live_threads(void)
{
    pthread_mutex_lock(&g_count_mu);
    int64_t n = g_live_threads;
    pthread_mutex_unlock(&g_count_mu);
    return n;
}

/* Does:    writes the line that says the deadline passed with n threads still running.
   When:    the supervisor's report, and main's when its wait timed out.
   Expects: n: the live count.
   Returns: nothing.
   Frees:   nothing.
   Fails:   as ev_stop__write_all.
   Panics:  never. */
static void ev_stop__write_deadline(long long n)
{
    char buf[96];
    int len = snprintf(buf, sizeof buf, "stop deadline passed: %lld threads still running\n", n);
    if (len > 0) {
        ev_stop__write_all(buf, (size_t)len < sizeof buf ? (size_t)len : sizeof buf - 1);
    }
}

/* Does:    the supervisor: sleeps until the deadline, then, unless main has claimed the
            report, writes the first reason and the deadline line and ends the process.
   When:    started, detached, by the first ev_stop_begin.
   Expects: unused: ignored.
   Returns: NULL, when main claimed the report first.
   Frees:   nothing.
   Fails:   never.
   Panics:  never; it ends the process with _exit(1). */
static void *ev_stop__supervisor(void *unused)
{
    (void)unused;
    int64_t d = ev_stop__deadline_ms();
    struct timespec ts = { (time_t)(d / 1000), (long)((d % 1000) * 1000000) };
    while (nanosleep(&ts, &ts) != 0) {
    }
    int expected = 0;
    if (atomic_compare_exchange_strong(&g_reported, &expected, 1)) {
        const char *line = ev_stop__stored_line();
        ev_stop__write_all(line, strlen(line));
        ev_stop__write_deadline((long long)ev_stop__live_threads());
        _exit(1);
    }
    return NULL;
}

/* The contract is in EV_stop.h. */
void ev_stop_begin(void)
{
    int expected = 0;
    if (atomic_compare_exchange_strong(&g_stopping, &expected, 1)) {
        atomic_store(&g_stop_start_ms, ev_stop__now_ms());
        pthread_t t;
        pthread_attr_t at;
        if (pthread_attr_init(&at) == 0) {
            pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
            /* A failed start leaves main's timed wait as the only bound. */
            (void)pthread_create(&t, &at, ev_stop__supervisor, NULL);
            pthread_attr_destroy(&at);
        }
    }
}

/* The contract is in EV_stop.h. */
bool ev_stop_is_stopping(void) { return atomic_load(&g_stopping) != 0; }

/* Does:    an owned copy of a NUL-terminated string.
   When:    storing a report line.
   Expects: s: NUL-terminated.
   Returns: the copy, from ev_malloc.
   Frees:   nothing. The caller keeps it or frees it with ev_free.
   Fails:   never.
   Panics:  out of memory only. */
static char *ev_stop__copy(const char *s)
{
    size_t n = strlen(s);
    char *copy = (char *)ev_malloc(n + 1, 0);
    memcpy(copy, s, n + 1);
    return copy;
}

/* Does:    "<prefix><message as UTF-8>\n".
   When:    ev_stop_begin_with_msg and ev_stop_supply_msg.
   Expects: prefix: UTF-8. message: a char32 EvArr, or NULL.
   Returns: the line, from ev_malloc.
   Frees:   the temporary UTF-8 copy of the message.
   Fails:   never; an unencodable message reads "(message not printable)".
   Panics:  out of memory only. */
static char *ev_stop__compose(const char *prefix, const EvArr *message)
{
    char *m = NULL;
    if (message == NULL || ev_utf32_to_cstr(message, &m) != EV_CSTR_OK) {
        m = NULL;
    }
    const char *body = m != NULL ? m : "(message not printable)";
    size_t n = strlen(prefix) + strlen(body) + 2;
    char *line = (char *)ev_malloc(n, 0);
    snprintf(line, n, "%s%s\n", prefix, body);
    if (m != NULL) {
        ev_free(m);
    }
    return line;
}

/* Does:    stores `line` (owned) as the first reason if none is stored yet.
   When:    every way of recording a reason.
   Expects: line: from ev_malloc; this takes it over.
   Returns: true when it was stored; false when another reason was already stored, in
            which case `line` has been freed.
   Frees:   `line`, when it is not stored.
   Fails:   never.
   Panics:  never. */
static bool ev_stop__store_first(char *line, int exit_code)
{
    char *expected = NULL;
    if (atomic_compare_exchange_strong(&g_line, &expected, line)) {
        atomic_store(&g_exit_code, exit_code);
        return true;
    }
    ev_free(line);
    return false;
}

/* The contract is in EV_stop.h. */
void ev_stop_begin_with(const char *utf8_report_line, int exit_code)
{
    ev_stop_begin();
    if (!ev_stop__store_first(ev_stop__copy(utf8_report_line), exit_code)) {
        atomic_fetch_add(&g_more, 1);
    }
}

/* The contract is in EV_stop.h. */
void ev_stop_begin_with_msg(const char *prefix, const EvArr *message, int exit_code)
{
    ev_stop_begin();
    if (!ev_stop__store_first(ev_stop__compose(prefix, message), exit_code)) {
        atomic_fetch_add(&g_more, 1);
    }
}

/* The contract is in EV_stop.h. */
void ev_stop_supply(const char *utf8_report_line, int exit_code)
{
    ev_stop_begin();
    if (atomic_load(&g_line) == NULL) {
        (void)ev_stop__store_first(ev_stop__copy(utf8_report_line), exit_code);
    }
}

/* The contract is in EV_stop.h. */
void ev_stop_supply_msg(const char *prefix, const EvArr *message, int exit_code)
{
    ev_stop_begin();
    if (atomic_load(&g_line) == NULL) {
        (void)ev_stop__store_first(ev_stop__compose(prefix, message), exit_code);
    }
}

/* The contract is in EV_stop.h. */
void ev_drop_enter(void) { ++t_drop_depth; }

/* The contract is in EV_stop.h. */
void ev_drop_leave(void) { --t_drop_depth; }

/* The contract is in EV_stop.h. */
int32_t ev_drop_depth(void) { return t_drop_depth; }

/* The contract is in EV_stop.h. */
bool ev_may_raise_stop(void) { return atomic_load(&g_stopping) != 0 && t_drop_depth == 0; }

/* The contract is in EV_stop.h. */
void ev_stop_thread_started(void)
{
    pthread_mutex_lock(&g_count_mu);
    g_live_threads += 1;
    pthread_mutex_unlock(&g_count_mu);
}

/* The contract is in EV_stop.h. */
void ev_stop_thread_ended(void)
{
    pthread_mutex_lock(&g_count_mu);
    g_live_threads -= 1;
    if (g_live_threads == 0) {
        pthread_cond_broadcast(&g_count_cv);
    }
    pthread_mutex_unlock(&g_count_mu);
}

/* The contract is in EV_stop.h. The absolute time is on the realtime clock, because
   macOS has no pthread_condattr_setclock; the time left to the deadline is measured on
   the monotonic clock (ev_stop__remaining_ms), so a clock step shortens or lengthens
   this one wait only. */
int64_t ev_stop_wait_threads(int64_t timeout_ms)
{
    struct timespec abs;
    clock_gettime(CLOCK_REALTIME, &abs);
    int64_t ns = (int64_t)abs.tv_nsec + (timeout_ms % 1000) * 1000000;
    abs.tv_sec += (time_t)(timeout_ms / 1000 + ns / 1000000000);
    abs.tv_nsec = (long)(ns % 1000000000);
    pthread_mutex_lock(&g_count_mu);
    while (g_live_threads > 0) {
        if (pthread_cond_timedwait(&g_count_cv, &g_count_mu, &abs) != 0) {
            break;
        }
    }
    int64_t left = g_live_threads;
    pthread_mutex_unlock(&g_count_mu);
    return left;
}

/* Does:    milliseconds left until the stop deadline.
   When:    ev_stop_main_finish, to bound its wait.
   Expects: the program is stopping.
   Returns: the time left; 0 once the deadline has passed.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
static int64_t ev_stop__remaining_ms(void)
{
    int64_t left = atomic_load(&g_stop_start_ms) + ev_stop__deadline_ms() - ev_stop__now_ms();
    return left > 0 ? left : 0;
}

/* The contract is in EV_stop.h. */
int ev_stop_main_finish(int rc)
{
    if (!ev_stop_is_stopping()) {
        return rc;
    }
    int64_t left = ev_stop_wait_threads(ev_stop__remaining_ms());
    int expected = 0;
    if (!atomic_compare_exchange_strong(&g_reported, &expected, 1)) {
        /* The supervisor claimed the report; it writes it and ends the process. */
        for (;;) {
            pause();
        }
    }
    const char *line = ev_stop__stored_line();
    int more = atomic_load(&g_more);
    if (more > 0) {
        size_t n = strlen(line);
        if (n > 0 && line[n - 1] == '\n') {
            n -= 1;
        }
        ev_stop__write_all(line, n);
        char buf[48];
        int len = snprintf(buf, sizeof buf, " (and %d more)\n", more);
        if (len > 0) {
            ev_stop__write_all(buf, (size_t)len < sizeof buf ? (size_t)len : sizeof buf - 1);
        }
    } else {
        ev_stop__write_all(line, strlen(line));
    }
    if (left > 0) {
        ev_stop__write_deadline((long long)left);
        /* Threads are still running, so the process must not run exit()'s teardown
           under them (gh #752): end it here, as the supervisor does. */
        _exit(atomic_load(&g_exit_code));
    }
    return atomic_load(&g_exit_code);
}
