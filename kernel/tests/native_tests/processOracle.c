/* processOracle.c — the C oracle for the synchronous shell-out shim (EV_process_native.c).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * ev_process_run(blob, blobLen, argCount) splits `blob` into argCount NUL-terminated
 * strings (argv[0] is the program, found by execvp), forks, captures the child's
 * stdout and stderr in full, and returns a result handle. What this pins, always
 * through `/bin/sh -c <script>`:
 *   - exit code, stdout and stderr come back separately and exactly;
 *   - an empty run captures zero bytes on both;
 *   - capture is binary-safe (a NUL in the output survives, length counts it);
 *   - 1 MiB on stdout AND 1 MiB on stderr from one child arrive in full, without
 *     the parent and child blocking on each other — run in a forked watchdog
 *     child with a 30 s limit so a deadlock is a FAIL, not a hung suite;
 *   - a signal death reports -1 (`WIFEXITED ? WEXITSTATUS : -1`, the .c's rule);
 *   - a program execvp cannot run reports 127 with "execvp failed: " on stderr
 *     (the child's fallback after execvp returns);
 *   - ev_process_out/err copy min(len, cap) bytes and return that count, writing
 *     nothing past `cap`; a NULL handle reads as exit -1, lengths 0, copies 0.
 * Every handle is freed with ev_process_free.
 */
#include "ev_oracle.h"
#include "EV_process_native.hpp"

#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* "/bin/sh\0-c\0<script>\0" — the NUL-separated blob the .c splits. */
static void *run_sh(const char *script)
{
    static char blob[512];
    size_t n = 0;
    const char *parts[3] = {"/bin/sh", "-c", script};
    for (int i = 0; i < 3; i++) {
        size_t len = strlen(parts[i]) + 1;
        memcpy(blob + n, parts[i], len);
        n += len;
    }
    return ev_process_run(blob, (int64_t)n, 3);
}

/* The whole captured stream, as a malloc'd copy (caller frees). */
static unsigned char *grab_out(void *h, int64_t *len)
{
    *len = ev_process_out_len(h);
    unsigned char *b = malloc(*len > 0 ? (size_t)*len : 1);
    int64_t got = ev_process_out(h, b, *len);
    EV_CHECK(got == *len, "ev_process_out copied %lld of %lld", (long long)got, (long long)*len);
    return b;
}

static unsigned char *grab_err(void *h, int64_t *len)
{
    *len = ev_process_err_len(h);
    unsigned char *b = malloc(*len > 0 ? (size_t)*len : 1);
    int64_t got = ev_process_err(h, b, *len);
    EV_CHECK(got == *len, "ev_process_err copied %lld of %lld", (long long)got, (long long)*len);
    return b;
}

static void basic(void)
{
    void *h = run_sh("printf out; printf err >&2; exit 3");
    EV_CHECK(h != NULL, "run returned a handle");
    if (h == NULL) return;
    EV_CHECK(ev_process_exit(h) == 3, "exit 3 reported (got %d)", ev_process_exit(h));
    int64_t ol, el;
    unsigned char *o = grab_out(h, &ol);
    unsigned char *e = grab_err(h, &el);
    EV_CHECK(ol == 3 && memcmp(o, "out", 3) == 0, "stdout is exactly \"out\" (len %lld)", (long long)ol);
    EV_CHECK(el == 3 && memcmp(e, "err", 3) == 0, "stderr is exactly \"err\" (len %lld)", (long long)el);

    /* A cap below the length copies `cap` bytes, returns `cap`, and stops there. */
    unsigned char small[4] = {'#', '#', '#', '#'};
    EV_CHECK(ev_process_out(h, small, 2) == 2, "out with cap 2 returns 2");
    EV_CHECK(memcmp(small, "ou##", 4) == 0, "out with cap 2 copied \"ou\" and nothing past it");
    memset(small, '#', 4);
    EV_CHECK(ev_process_err(h, small, 1) == 1, "err with cap 1 returns 1");
    EV_CHECK(memcmp(small, "e###", 4) == 0, "err with cap 1 copied \"e\" and nothing past it");
    EV_CHECK(ev_process_out(h, small, 0) == 0, "out with cap 0 returns 0");
    EV_CHECK(ev_process_out(h, small, 100) == 3, "out with cap above the length returns the length");
    free(o);
    free(e);
    ev_process_free(h);
}

static void empty(void)
{
    void *h = run_sh("exit 0");
    EV_CHECK(h != NULL, "run returned a handle");
    if (h == NULL) return;
    EV_CHECK(ev_process_exit(h) == 0, "exit 0 reported");
    EV_CHECK(ev_process_out_len(h) == 0, "empty stdout (len %lld)", (long long)ev_process_out_len(h));
    EV_CHECK(ev_process_err_len(h) == 0, "empty stderr (len %lld)", (long long)ev_process_err_len(h));
    unsigned char b[1] = {'#'};
    EV_CHECK(ev_process_out(h, b, 1) == 0 && b[0] == '#', "out on an empty capture copies nothing");
    ev_process_free(h);
}

static void binary(void)
{
    void *h = run_sh("printf 'a\\000b'");
    EV_CHECK(h != NULL, "run returned a handle");
    if (h == NULL) return;
    int64_t ol;
    unsigned char *o = grab_out(h, &ol);
    EV_CHECK(ol == 3, "a NUL in stdout is counted (len %lld, want 3)", (long long)ol);
    EV_CHECK(ol == 3 && o[0] == 'a' && o[1] == 0 && o[2] == 'b', "the bytes are exactly a NUL b");
    free(o);
    ev_process_free(h);
}

/* A big-output child, run in a forked child under a 30 s watchdog: if the shim
   drains the two pipes one after the other, a child that fills the stderr pipe
   blocks writing it while the shim waits for stdout's EOF, and that is a deadlock
   (gh #492: it hung at 65,537 bytes of stderr, whatever stdout held). */
static void big_output(const char *label, const char *script, int64_t want_out, int64_t want_err)
{
    int p[2];
    if (pipe(p) != 0) {
        EV_CHECK(0, "pipe for the watchdog child");
        return;
    }
    fflush(NULL);
    pid_t pid = fork();
    if (pid == 0) {
        close(p[0]);
        (void)fcntl(p[1], F_SETFD, FD_CLOEXEC);
        void *h = run_sh(script);
        int64_t msg[3] = {-2, -2, -2};
        if (h != NULL) {
            msg[0] = ev_process_out_len(h);
            msg[1] = ev_process_err_len(h);
            msg[2] = ev_process_exit(h);
            ev_process_free(h);
        }
        (void)!write(p[1], msg, sizeof msg);
        _exit(0);
    }
    close(p[1]);
    int status = 0;
    int done = 0;
    for (int i = 0; i < 3000 && !done; i++) {          /* 30 s in 10 ms steps */
        if (waitpid(pid, &status, WNOHANG) == pid) {
            done = 1;
            break;
        }
        struct timespec ts = {0, 10000000L};
        nanosleep(&ts, NULL);
    }
    if (!done) {
        kill(pid, SIGKILL);
        waitpid(pid, &status, 0);
        EV_CHECK(0, "%s: ev_process_run did not return within 30 s (deadlock)", label);
        close(p[0]);
        return;
    }
    int64_t msg[3] = {-3, -3, -3};
    ssize_t got = read(p[0], msg, sizeof msg);
    close(p[0]);
    EV_CHECK(got == (ssize_t)sizeof msg, "the watchdog child reported");
    EV_CHECK(msg[0] == want_out, "%s: stdout captured in full (got %lld, want %lld)", label,
             (long long)msg[0], (long long)want_out);
    EV_CHECK(msg[1] == want_err, "%s: stderr captured in full (got %lld, want %lld)", label,
             (long long)msg[1], (long long)want_err);
    EV_CHECK(msg[2] == 0, "%s: the big child exited 0 (got %lld)", label, (long long)msg[2]);
}

static void signalled(void)
{
    void *h = run_sh("kill -TERM $$");
    EV_CHECK(h != NULL, "run returned a handle");
    if (h == NULL) return;
    EV_CHECK(ev_process_exit(h) == -1, "a signal death reports -1 (got %d)", ev_process_exit(h));
    ev_process_free(h);
}

static void no_such_program(void)
{
    static const char blob[] = "/nonexistent/prog";
    void *h = ev_process_run(blob, (int64_t)sizeof blob, 1);
    EV_CHECK(h != NULL, "run of a missing program still returns a handle");
    if (h == NULL) return;
    EV_CHECK(ev_process_exit(h) == 127, "a failed execvp reports 127 (got %d)", ev_process_exit(h));
    EV_CHECK(ev_process_out_len(h) == 0, "nothing on stdout");
    int64_t el;
    unsigned char *e = grab_err(h, &el);
    static const char prefix[] = "execvp failed: ";
    EV_CHECK(el > (int64_t)(sizeof prefix - 1) && memcmp(e, prefix, sizeof prefix - 1) == 0,
             "stderr begins \"execvp failed: \" (len %lld)", (long long)el);
    free(e);
    ev_process_free(h);
}

static void null_handle(void)
{
    unsigned char b[1] = {'#'};
    EV_CHECK(ev_process_exit(NULL) == -1, "NULL handle: exit -1");
    EV_CHECK(ev_process_out_len(NULL) == 0 && ev_process_err_len(NULL) == 0, "NULL handle: lengths 0");
    EV_CHECK(ev_process_out(NULL, b, 1) == 0 && ev_process_err(NULL, b, 1) == 0 && b[0] == '#',
             "NULL handle: copies 0 and writes nothing");
    ev_process_free(NULL);
}

int main(void)
{
    basic();
    empty();
    binary();
    signalled();
    no_such_program();
    null_handle();
    big_output("1 MiB stdout + 1 MiB stderr",
               "head -c 1048576 /dev/zero; head -c 1048576 /dev/zero >&2", 1048576, 1048576);
    big_output("1 MiB stderr alone", "head -c 1048576 /dev/zero >&2", 0, 1048576);
    big_output("65,537 bytes of stderr (the first size that hung)",
               "head -c 65537 /dev/zero >&2", 0, 65537);
    big_output("200 interleaved 8 KiB writes to each stream",
               "i=0; while [ $i -lt 200 ]; do head -c 8192 /dev/zero; head -c 8192 /dev/zero >&2; "
               "i=$((i+1)); done", 1638400, 1638400);
    return ev_oracle_finish("processOracle");
}
