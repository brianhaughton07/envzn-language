/* stackOracle.c — the C oracle for M5.D, the stack-exhaustion runtime (EV_stack_checker.c).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Built twice by run.sh. The ordinary build checks the recorded stack floors,
 * the thread start/join/detach wrappers and the installed handler in process,
 * then runs the overflow and fault paths in forked children so the parent can
 * read each child's stderr and how it ended. The -DEV_ORACLE_ASAN build runs
 * one check only: under a sanitizer runtime the handler stands aside, and the
 * floor is still recorded. Exits non-zero on any failed check.
 */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#else
#define _GNU_SOURCE
#endif
#include "EV_stack_checker.h"

#include <pthread.h>
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

/* EV_stack_checker.c's raw-thread trampoline calls `ev_thread_entry(work)`, which
   the kernel EMITS from its EvIR (`IrThreadEntry`, EV_stack_checker.h) and this
   oracle does not have. This stand-in records the work id it was handed, so the
   raw-thread checks can see that the id crossed C intact and on another thread. */
static volatile int64_t raw_seen_work = -1;
static volatile uintptr_t raw_seen_floor;

void ev_thread_entry(int64_t work)
{
    raw_seen_floor = ev_stack_floor;
    raw_seen_work = work;
}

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

#if !defined(EV_ORACLE_ASAN)

/* Through a volatile function pointer, or clang turns the recursion into a loop. */
static int64_t rec(int64_t n);
static int64_t bigrec(int64_t n);
static int64_t (*volatile rec_p)(int64_t) = rec;
static int64_t (*volatile bigrec_p)(int64_t) = bigrec;
__attribute__((noinline)) static int64_t rec(int64_t n) { volatile char pad[256]; pad[0] = (char)n; return 1 + rec_p(n + 1) + pad[0]; }
/* The 256 KB array is handed to a function reached through a volatile pointer, so
 * the optimizer cannot see what is done with it and must allocate all of it. With
 * the two stores written inline, llvm@22 -O3 shrank the frame to 48 bytes and
 * the prod build of *-big never had a large frame to test (gh #464). The store to
 * a[0], the frame's LOWEST address, comes first: unprobed, it is the one that
 * steps over the guard. */
static void touch(volatile int64_t *a, int64_t n) { a[0] = n; a[32767] = n; }
static void (*volatile touch_p)(volatile int64_t *, int64_t) = touch;
__attribute__((noinline)) static int64_t bigrec(int64_t n) { volatile int64_t a[32768]; touch_p(a, n); return a[0] + bigrec_p(n + 1); }

static volatile int sink;

static void worker_rec(void *a) { (void)a; rec(0); }
static void worker_big(void *a) { (void)a; bigrec(0); }

static void prev_h(int s) { (void)s; (void)!write(2, "chained\n", 8); _exit(77); }
static void prev_info(int s, siginfo_t *si, void *uc) { (void)s; (void)si; (void)uc; (void)!write(2, "chained-info\n", 13); _exit(78); }
static void nothing_at_all(void *a) { (void)a; }

static void child_main(const char *mode)
{
    if (strcmp(mode, "chain") == 0) {
        signal(SIGSEGV, prev_h);
        signal(SIGBUS, prev_h);
        ev_stack_main_enter(0);
        volatile int *p = (int *)16;
        sink = *p;
        return;
    }
    if (strcmp(mode, "chain-info") == 0) {
        struct sigaction sa;
        memset(&sa, 0, sizeof sa);
        sa.sa_sigaction = prev_info;
        sa.sa_flags = SA_SIGINFO;
        sigemptyset(&sa.sa_mask);
        sigaction(SIGSEGV, &sa, NULL);
        sigaction(SIGBUS, &sa, NULL);
        ev_stack_main_enter(0);
        volatile int *p = (int *)16;
        sink = *p;
        return;
    }
    if (strcmp(mode, "thread-fail") == 0) {
        /* A stack no machine can map: pthread_attr_setstacksize accepts it and
           pthread_create refuses it, so both starts must fail cleanly, errno set. */
        ev_stack_main_enter((size_t)1 << 50);
        pthread_t t;
        errno = 0;
        const int rc = ev_thread_start(&t, nothing_at_all, NULL);
        const int start_ok = rc != 0 && errno == rc;
        errno = 0;
        void *r = ev_raw_thread_start(5);
        const int raw_ok = r == NULL && errno != 0;
        _exit(start_ok && raw_ok ? 0 : (start_ok ? 2 : 1) + (raw_ok ? 0 : 4));
    }
    if (strcmp(mode, "worker-rec") == 0 || strcmp(mode, "worker-big") == 0) {
        pthread_t t;
        ev_stack_main_enter(512 * 1024);
        ev_thread_start(&t, strcmp(mode, "worker-rec") == 0 ? worker_rec : worker_big, NULL);
        ev_thread_join(t);
        return;
    }
    ev_stack_main_enter(0);
    if (strcmp(mode, "main-rec") == 0) {
        rec(0);
    } else if (strcmp(mode, "main-big") == 0) {
        bigrec(0);
    } else if (strcmp(mode, "null") == 0) {
        volatile int *p = (int *)16;
        sink = *p;
    }
}

static void run_child(const char *mode, char *err, size_t cap, int *exited, int *code, int *sig)
{
    int fds[2];
    err[0] = '\0';
    *exited = 0;
    *code = 0;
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
        child_main(mode);
        _exit(0);
    }
    close(fds[1]);
    size_t len = 0;
    for (;;) {
        ssize_t n = read(fds[0], err + len, cap - 1 - len);
        if (n <= 0) {
            break;
        }
        len += (size_t)n;
        if (len >= cap - 1) {
            break;
        }
    }
    err[len] = '\0';
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    *exited = WIFEXITED(status);
    *code = *exited ? WEXITSTATUS(status) : 0;
    *sig = WIFSIGNALED(status) ? WTERMSIG(status) : 0;
}

static uintptr_t w_floor;
static uintptr_t w_local;
static size_t w_size;
static uintptr_t raw_floor = 1;
static volatile int joined_flag;

static void worker_probe(void *a)
{
    (void)a;
    int x;
    w_floor = ev_stack_floor;
    w_local = (uintptr_t)&x;
#if defined(__APPLE__)
    w_size = pthread_get_stacksize_np(pthread_self());
#else
    pthread_attr_t at;
    void *lo = NULL;
    size_t sz = 0;
    if (pthread_getattr_np(pthread_self(), &at) == 0) {
        pthread_attr_getstack(&at, &lo, &sz);
        pthread_attr_destroy(&at);
    }
    w_size = sz;
#endif
}

static void *raw_probe(void *a)
{
    (void)a;
    raw_floor = ev_stack_floor;
    return NULL;
}

static void set_flag(void *a) { (void)a; joined_flag = 1; }
static void nothing(void *a) { (void)a; }

static void test_in_process(void)
{
    int x;
    check(ev_stack_floor != 0 && ev_stack_floor < (uintptr_t)&x &&
              (uintptr_t)&x - ev_stack_floor < ((uintptr_t)64 << 20),
          "main floor: recorded, below a local, within 64 MB of it");

    pthread_t t;
    ev_stack_main_enter(512 * 1024);
    check(ev_thread_start(&t, worker_probe, NULL) == 0, "worker floor + size: ev_thread_start returns 0");
    ev_thread_join(t);
    check(w_floor != 0, "worker floor + size: the floor is recorded");
    check(w_floor < w_local, "worker floor + size: the floor is below a local");
    check(w_local - w_floor <= 512 * 1024 + 65536, "worker floor + size: a local sits within the stack size");
    check(w_size >= 512 * 1024 && w_size <= 512 * 1024 + 131072, "worker floor + size: the stack is the configured 512 KB");

    pthread_t r;
    pthread_create(&r, NULL, raw_probe, NULL);
    pthread_join(r, NULL);
    check(raw_floor == 0, "raw pthread floor is 0");

    check(ev_thread_start(&t, set_flag, NULL) == 0 && ev_thread_join(t) == 0 && joined_flag,
          "join and detach: ev_thread_join returns 0 after the thread ran");
    pthread_t d;
    int rc = ev_thread_start(&d, nothing, NULL);
    check(rc == 0 && ev_thread_detach(d) == 0, "join and detach: ev_thread_detach returns 0");
    usleep(50 * 1000);

    /* raw threads: the work id crosses C as an integer, the thread runs with a stack
       record of its own, and join or detach frees the handle (ASan sees a leak if not) */
    raw_seen_work = -1;
    void *rt = ev_raw_thread_start(42);
    check(rt != NULL, "raw thread: ev_raw_thread_start returns a handle");
    check(rt != NULL && ev_raw_thread_join(rt) == 0, "raw thread: ev_raw_thread_join returns 0");
    check(raw_seen_work == 42, "raw thread: ev_thread_entry ran with the work id");
    check(raw_seen_floor != 0, "raw thread: it ran with a stack floor recorded");
    raw_seen_work = -1;
    void *rd = ev_raw_thread_start(43);
    check(rd != NULL && ev_raw_thread_detach(rd) == 0, "raw thread: ev_raw_thread_detach returns 0");
    for (int spin = 0; spin < 200 && raw_seen_work != 43; ++spin) {
        usleep(5 * 1000);
    }
    check(raw_seen_work == 43, "raw thread: a detached thread runs its work");

    struct sigaction cur;
    sigaction(SIGSEGV, NULL, &cur);
    check((cur.sa_flags & SA_SIGINFO) && (cur.sa_flags & SA_ONSTACK), "the handler is installed (SA_SIGINFO | SA_ONSTACK)");
}

static void test_children(void)
{
    static const char *const overflow[] = {"main-rec", "main-big", "worker-rec", "worker-big"};
    char err[1024];
    char what[160];
    int exited, code, sig;
    for (size_t i = 0; i < sizeof overflow / sizeof overflow[0]; i++) {
        const char *expected = i < 2 ? "fatal: stack overflow in task main\n" : "fatal: stack overflow in task worker\n";
        run_child(overflow[i], err, sizeof err, &exited, &code, &sig);
        snprintf(what, sizeof what, "%s exits with code 134", overflow[i]);
        check(exited && code == 134, what);
        snprintf(what, sizeof what, "%s writes the overflow line, exactly", overflow[i]);
        check(strcmp(err, expected) == 0, what);
        if (strcmp(err, expected) != 0) {
            printf("        got: exited=%d code=%d sig=%d stderr=%s\n", exited, code, sig, err);
        }
    }

    run_child("null", err, sizeof err, &exited, &code, &sig);
    check(!exited && (sig == SIGSEGV || sig == SIGBUS), "null dies by SIGSEGV or SIGBUS");
    check(strncmp(err, "fatal: memory fault at 0x", 25) == 0 &&
              strstr(err, " — a compiler or runtime defect; please report it\n") != NULL,
          "null writes the memory-fault line");
    if (strncmp(err, "fatal: memory fault at 0x", 25) != 0) {
        printf("        got: exited=%d code=%d sig=%d stderr=%s\n", exited, code, sig, err);
    }

    run_child("chain", err, sizeof err, &exited, &code, &sig);
    check(exited && code == 77, "chain exits with the earlier handler's code 77");
    check(strcmp(err, "chained\n") == 0, "chain writes the earlier handler's line, exactly");

    run_child("chain-info", err, sizeof err, &exited, &code, &sig);
    check(exited && code == 78, "chain-info exits with the earlier SA_SIGINFO handler's code 78");
    check(strcmp(err, "chained-info\n") == 0, "chain-info writes the earlier handler's line, exactly");

    run_child("thread-fail", err, sizeof err, &exited, &code, &sig);
    check(exited && code == 0, "thread-fail: an unmappable stack fails both starts, errno set");
    if (!(exited && code == 0)) {
        printf("        got: exited=%d code=%d sig=%d\n", exited, code, sig);
    }
}

int main(void)
{
    printf("stackOracle\n");
    /* The fork checks run FIRST, before this process has entered: each child
     * then installs the handler itself, so "chain" really exercises chaining
     * (installed after the child's own earlier handler, not replaced by it). */
    test_children();
    ev_stack_main_enter(0);
    test_in_process();
    /* And once more AFTER the parent armed its alternate stack. A forked child
     * inherits the thread-local pointer but not the armed stack (macOS), so a
     * re-enter that trusted the pointer left the child with nowhere to take the
     * signal: a guard-page overflow died by SIGILL, silently. */
    {
        char err[1024];
        int exited, code, sig;
        run_child("main-rec", err, sizeof err, &exited, &code, &sig);
        check(exited && code == 134 && strcmp(err, "fatal: stack overflow in task main\n") == 0,
              "main-rec in a child forked after the parent armed its alt stack");
        if (!(exited && code == 134)) {
            printf("        got: exited=%d code=%d sig=%d stderr=%s\n", exited, code, sig, err);
        }
    }
#else

int main(void)
{
    printf("stackOracle (asan build)\n");
    struct sigaction before, after;
    sigaction(SIGSEGV, NULL, &before);
    ev_stack_main_enter(0);
    sigaction(SIGSEGV, NULL, &after);
    check(before.sa_sigaction == after.sa_sigaction && before.sa_handler == after.sa_handler &&
              before.sa_flags == after.sa_flags,
          "not installed under ASan");
    check(ev_stack_floor != 0, "the floor is still recorded under ASan");
#endif

    if (failures != 0) {
        printf("stackOracle: %d FAILED\n", failures);
        return 1;
    }
    printf("stackOracle: PASS\n");
    return 0;
}
