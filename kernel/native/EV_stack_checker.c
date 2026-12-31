/* EV_stack_checker.c — stack bounds, the fault handler and the threads Envzn starts.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Every thread Envzn starts — the main thread through ev_stack_main_enter, a task
 * thread through ev_thread_start — records its real stack bounds in
 * ev_stack_floor and gets an alternate signal stack. One SIGSEGV/SIGBUS handler
 * then tells the two faults apart:
 *   - inside this thread's guard band: a stack overflow. It writes
 *     `fatal: stack overflow in task <name>` with write(2) only and _exit(134).
 *     It aborts rather than unwinds: a signal handler cannot unwind safely.
 *   - anywhere else: in safe code, a defect in Envzn itself. It chains to any
 *     handler installed earlier, or writes `fatal: memory fault at <addr>` and
 *     re-raises with the default action.
 * Not installed when a sanitizer runtime is present: its own report is better.
 * A thread Envzn did not start keeps ev_stack_floor at 0, so the handler treats
 * none of its faults as an overflow. */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#else
#define _GNU_SOURCE
#endif

#include "EV_stack_checker.h"
#include "EV_stop.h"

#include "EV_memory.h"

#include <dlfcn.h>
#include <errno.h>
#include <signal.h>
#include <string.h>
#include <unistd.h>

_Thread_local uintptr_t ev_stack_floor; /* this thread's lowest stack address; 0 = not ours */
static _Thread_local const char *ev_stack__name;
static _Thread_local void *ev_stack__altstack;

#define EV_STACK_DEFAULT_BYTES ((size_t)8 << 20)   /* 8 MB, the default thread stack */
#define EV_STACK_GUARD_BYTES ((size_t)64 << 10)    /* task threads' guard */
#define EV_STACK_ALT_BYTES ((size_t)64 << 10)      /* the handler's own stack */
/* The guard band: a fault this far below the floor is still an overflow (a big
 * frame's probe lands well below it), and so is one just above it (the
 * reported bounds can sit a guard page off the first faulting address). */
#define EV_STACK_BAND_BELOW ((uintptr_t)1 << 20)
#define EV_STACK_BAND_ABOVE ((uintptr_t)64 << 10)

static size_t ev_stack__thread_bytes = EV_STACK_DEFAULT_BYTES;
static struct sigaction ev_stack__prev_segv;
static struct sigaction ev_stack__prev_bus;
static pthread_once_t ev_stack__once = PTHREAD_ONCE_INIT;
static int ev_stack__installed;

/* Does:    writes `s` to standard error with write(2).
   When:    inside the signal handler, where stdio is not safe.
   Expects: s: a NUL-terminated string.
   Returns: nothing.
   Frees:   nothing.
   Fails:   silently: a failed write is ignored.
   Panics:  never. */
static void ev_stack__write(const char *s) { (void)!write(2, s, strlen(s)); }

/* Does:    writes `v` to standard error as 0x and sixteen hex digits.
   When:    the handler's memory-fault line.
   Expects: v: the address.
   Returns: nothing.
   Frees:   nothing; it allocates nothing.
   Fails:   silently: a failed write is ignored.
   Panics:  never. */
static void ev_stack__write_hex(uintptr_t v)
{
    char b[2 + 2 * sizeof v];
    b[0] = '0';
    b[1] = 'x';
    for (size_t i = 0; i < 2 * sizeof v; ++i) {
        b[2 + i] = "0123456789abcdef"[(v >> (4 * (2 * sizeof v - 1 - i))) & 15];
    }
    (void)!write(2, b, sizeof b);
}

/* Does:    tells a stack overflow from any other memory fault, and reports it.
   When:    SIGSEGV or SIGBUS, on the alternate signal stack.
   Expects: sig, si, uc: what sigaction passes a handler.
   Returns: only when an earlier handler it chained to returns.
   Frees:   nothing.
   Fails:   always ends the process, unless an earlier handler takes the fault: exit 134 for an
            overflow, the signal's default action otherwise.
   Panics:  never; a signal handler cannot unwind. */
static void ev_stack__handler(int sig, siginfo_t *si, void *uc)
{
    uintptr_t a = (uintptr_t)si->si_addr;
    uintptr_t low = ev_stack_floor;
    if (low != 0 && a + EV_STACK_BAND_BELOW >= low && a < low + EV_STACK_BAND_ABOVE) {
        ev_stack__write("fatal: stack overflow in task ");
        ev_stack__write(ev_stack__name != NULL ? ev_stack__name : "?");
        ev_stack__write("\n");
        _exit(134);
    }
    const struct sigaction *p = sig == SIGSEGV ? &ev_stack__prev_segv : &ev_stack__prev_bus;
    if ((p->sa_flags & SA_SIGINFO) && p->sa_sigaction != NULL) {
        p->sa_sigaction(sig, si, uc);
        return;
    }
    if (p->sa_handler != SIG_DFL && p->sa_handler != SIG_IGN && p->sa_handler != NULL) {
        p->sa_handler(sig);
        return;
    }
    ev_stack__write("fatal: memory fault at ");
    ev_stack__write_hex(a);
    ev_stack__write(" — a compiler or runtime defect; please report it\n");
    signal(sig, SIG_DFL);
    raise(sig);
}

/* A sanitizer runtime installs its own SIGSEGV handler and reports more than
 * this one can. Looked up at run time: the kernel is built once, and the
 * program linking it may or may not be sanitized.
 *
 * Does:    whether a sanitizer runtime is loaded in this process.
 * When:    once, before the handler would be installed.
 * Expects: nothing.
 * Returns: non-zero when an ASan, TSan or UBSan symbol is found.
 * Frees:   nothing.
 * Fails:   never.
 * Panics:  never. */
static int ev_stack__sanitized(void)
{
    return dlsym(RTLD_DEFAULT, "__asan_init") != NULL || dlsym(RTLD_DEFAULT, "__tsan_init") != NULL ||
           dlsym(RTLD_DEFAULT, "__ubsan_handle_builtin_unreachable") != NULL;
}

/* Does:    installs the SIGSEGV and SIGBUS handler, keeping the previous ones to chain to.
   When:    once per process, through pthread_once.
   Expects: nothing.
   Returns: nothing.
   Frees:   nothing.
   Fails:   never; under a sanitizer it installs nothing.
   Panics:  never. */
static void ev_stack__install(void)
{
    if (ev_stack__sanitized()) {
        return;
    }
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = ev_stack__handler;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, &ev_stack__prev_segv);
    sigaction(SIGBUS, &sa, &ev_stack__prev_bus);
    ev_stack__installed = 1;
}

/* Does:    records this thread's stack floor and name, and arms its alternate signal stack.
   When:    first, on every thread Envzn starts.
   Expects: name: a literal that outlives the thread ("main", "worker").
   Returns: nothing.
   Frees:   nothing. ev_stack__thread_exit frees the alternate stack.
   Fails:   silently: without an alternate stack an overflow goes unreported.
   Panics:  out of memory only. */
static void ev_stack__thread_enter(const char *name)
{
    pthread_once(&ev_stack__once, ev_stack__install);
    uintptr_t low = 0;
#if defined(__APPLE__)
    pthread_t me = pthread_self();
    low = (uintptr_t)pthread_get_stackaddr_np(me) - pthread_get_stacksize_np(me);
#else
    pthread_attr_t at;
    void *lo = NULL;
    size_t sz = 0;
    if (pthread_getattr_np(pthread_self(), &at) == 0) {
        pthread_attr_getstack(&at, &lo, &sz);
        pthread_attr_destroy(&at);
    }
    low = (uintptr_t)lo;
#endif
    ev_stack_floor = low;
    ev_stack__name = name;
    /* Ask the OS whether an alternate stack is armed, and do not trust
     * ev_stack__altstack: a forked child inherits the thread-local (and the
     * block, still mapped) but not the armed alternate stack, at least on macOS. Then
     * an overflow at the guard page has no stack to report on, and the child
     * dies by SIGILL with nothing said. Re-arm the inherited block if there is
     * one, so the re-arm allocates nothing. */
    stack_t cur;
    if (ev_stack__installed && (sigaltstack(NULL, &cur) != 0 || (cur.ss_flags & SS_DISABLE))) {
        void *alt = ev_stack__altstack != NULL ? ev_stack__altstack : ev_malloc(EV_STACK_ALT_BYTES, 0);
        stack_t ss;
        memset(&ss, 0, sizeof ss);
        ss.ss_sp = alt;
        ss.ss_size = EV_STACK_ALT_BYTES;
        if (sigaltstack(&ss, NULL) == 0) {
            ev_stack__altstack = alt;
        } else if (alt != ev_stack__altstack) {
            ev_free(alt);
        }
    }
}

/* Does:    disarms and frees this thread's alternate stack, and clears its floor.
   When:    last, on a worker thread, after its entry returns.
   Expects: nothing.
   Returns: nothing.
   Frees:   the alternate signal stack.
   Fails:   never.
   Panics:  never. */
static void ev_stack__thread_exit(void)
{
    if (ev_stack__altstack != NULL) {
        stack_t ss;
        memset(&ss, 0, sizeof ss);
        ss.ss_flags = SS_DISABLE;
        sigaltstack(&ss, NULL);
        ev_free(ev_stack__altstack);
        ev_stack__altstack = NULL;
    }
    ev_stack_floor = 0;
}

/* The contract is in EV_stack_checker.h. */
void ev_stack_main_enter(size_t stack_bytes)
{
    if (stack_bytes != 0) {
        ev_stack__thread_bytes = stack_bytes;
    }
    ev_stack__thread_enter("main");
}

typedef struct {
    void (*entry)(void *);
    void *arg;
} ev_stack__start;

/* Does:    a new thread's first frame: sets up its stack record, runs the entry, tears down.
   When:    passed to pthread_create by ev_thread_start.
   Expects: p: an ev_stack__start from ev_malloc, which it takes over.
   Returns: NULL.
   Frees:   `p`, before the entry runs.
   Fails:   never.
   Panics:  whatever the entry lets escape. */
static void *ev_stack__trampoline(void *p)
{
    ev_stack__start s = *(ev_stack__start *)p;
    ev_free(p);
    ev_stack__thread_enter("worker");
    s.entry(s.arg);
    ev_stack__thread_exit();
    /* Counted out of the live kernel threads main waits on while stopping (EV_stop.h). */
    ev_stop_thread_ended();
    return NULL;
}

/* pthread_create with the configured size and a 64 KB guard. It returns 0 or the
 * error code, which it also leaves in errno, because _ev_thread reports errno.
 * The contract is in EV_stack_checker.h. */
int ev_thread_start(pthread_t *h, void (*entry)(void *), void *arg)
{
    pthread_attr_t at;
    int rc = pthread_attr_init(&at);
    if (rc == 0) {
        rc = pthread_attr_setstacksize(&at, ev_stack__thread_bytes);
        if (rc == 0) {
            rc = pthread_attr_setguardsize(&at, EV_STACK_GUARD_BYTES);
        }
        if (rc == 0) {
            ev_stack__start *s = (ev_stack__start *)ev_malloc(sizeof *s, 0);
            s->entry = entry;
            s->arg = arg;
            /* Counted in before the thread exists, so main never sees it live-but-uncounted;
               counted out again if it never starts. */
            ev_stop_thread_started();
            rc = pthread_create(h, &at, ev_stack__trampoline, s);
            if (rc != 0) {
                ev_stop_thread_ended();
                ev_free(s);
            }
        }
        pthread_attr_destroy(&at);
    }
    if (rc != 0) {
        errno = rc;
    }
    return rc;
}

/* The contract is in EV_stack_checker.h. */
int ev_thread_join(pthread_t h) { return pthread_join(h, NULL); }

/* The contract is in EV_stack_checker.h. */
int ev_thread_detach(pthread_t h) { return pthread_detach(h); }

/* The raw thread's box: one pthread_t, allocated at the start and freed by join or detach. */
typedef struct {
    pthread_t h;
} ev_raw_thread;

/* pthread's entry takes a pointer; the work's id rides in it as an integer, never as an address.

   Does:    runs ev_thread_entry on the work id carried in `work`.
   When:    a raw thread's entry, called by the trampoline.
   Expects: work: the id, cast to a pointer by ev_raw_thread_start.
   Returns: nothing.
   Frees:   nothing.
   Fails:   never.
   Panics:  never; ev_thread_entry reports an escaping panic and exits. */
static void ev_raw_thread__entry(void *work)
{
    ev_thread_entry((int64_t)(intptr_t)work);
}

/* The contract is in EV_stack_checker.h. */
void *ev_raw_thread_start(int64_t work)
{
    ev_raw_thread *t = (ev_raw_thread *)ev_malloc(sizeof *t, 0);
    if (ev_thread_start(&t->h, ev_raw_thread__entry, (void *)(intptr_t)work) != 0) {
        int e = errno;                  /* ev_free must not be what the caller reads */
        ev_free(t);
        errno = e;
        return NULL;                    /* errno is pthread_create's code */
    }
    return t;
}

/* The contract is in EV_stack_checker.h. */
int ev_raw_thread_join(void *t)
{
    int rc = pthread_join(((ev_raw_thread *)t)->h, NULL);
    ev_free(t);
    return rc;
}

/* The contract is in EV_stack_checker.h. */
int ev_raw_thread_detach(void *t)
{
    int rc = pthread_detach(((ev_raw_thread *)t)->h);
    ev_free(t);
    return rc;
}
