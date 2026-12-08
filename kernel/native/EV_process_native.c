// EV_process_native.c — synchronous shell-out shim behind `Process.run`
// (declarations in EV_process_native.hpp). Written as C.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// fork+execvp, drain both pipes in full, waitpid. argv is rebuilt from the
// NUL-separated blob the caller passes, and stdout and stderr drain into byte
// buffers from `EV_buf` (ev_buf_*, element size 1).

#include "EV_process_native.hpp"   // extern "C" declarations
#include <limits.h>
#include "EV_ckarith_native.h"
#include "EV_buf.h"                // ev_buf_resize / ev_buf_free (stateless)
#include "EV_memory.h"             // ev_malloc / ev_alloc / ev_free

#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <fcntl.h>               // fcntl / FD_CLOEXEC on the pipe fds
#include <poll.h>                // both pipes drained at once
#include <sys/wait.h>
#include <errno.h>

// The result: two byte buffers, their capacities and live lengths, and the exit
// code. This file owns each buffer's pointer and capacity, because the storage
// floor holds no state (EV_buf.h). The result is allocated zeroed, which is the
// initial state: pointer NULL, capacity 0, allocating on the first grow.
typedef struct {
    void* out; int32_t out_cap; int32_t out_len;
    void* err; int32_t err_cap; int32_t err_len;
    int32_t  exitCode;
} ev_proc_result;

// One read from a ready fd into a byte buffer (element size and alignment 1).
// Binary-safe.
//
// One read, not a drain to EOF. Draining stdout completely before reading stderr
// would deadlock: a child that wrote more than a pipe buffer (64 KiB on macOS) to
// stderr would block in write and never exit, so stdout would never reach EOF,
// and parent and child would wait on each other forever. So the caller polls
// both fds and calls this for whichever is ready.
//
// `*full` is set once the buffer cannot grow (it is past the int32 range). From
// then on the bytes are read and discarded, not left in the pipe: a drain that
// stopped reading would block the child on a full pipe, which is the same
// deadlock by another road. The capture is best-effort: what fit is kept.
//
// Does:    reads once from `fd` and appends the bytes to a growing buffer.
// When:    ev_process_run's poll loop, for each pipe that is ready.
// Expects: fd: a readable pipe end. store, cap, len: the buffer's pointer,
//          capacity and live length. full: set once the buffer stops growing.
// Returns: 1 while the stream is open (also after EINTR); 0 at end of stream or
//          on any other read error.
// Frees:   nothing; a grow replaces `*store` through ev_buf_resize.
// Fails:   never; past the size limit it sets `*full` and discards the bytes.
// Panics:  out of memory only.
static int ev_proc_read_once(int fd, void** store, int32_t* cap, int32_t* len, int* full) {
    char tmp[4096];
    {
        ssize_t n = read(fd, tmp, sizeof tmp);
        if (n > 0 && *full) {
            return 1;
        }
        if (n > 0) {
            /* Capacity policy is this caller's (EV_buf.h): the storage floor only
               sizes storage. A pipe drain is not an Envzn array and does not owe
               the array growth rule (Constitution I.J.i(g)), so plain doubling is
               right here: exact-size resizing per 4 KB read would make the drain
               quadratic. */
            /* The sum is checked. Unchecked, a subprocess that writes more than
               about 1 GB to a pipe would wrap an int32 length, and the failure
               would be silent corruption instead of a clean stop. */
            int32_t need;
            if (ev_ck_add_i32(*len, (int32_t)n, &need)) { *full = 1; return 1; }
            if (need > *cap) {
                /* `want` is int64 deliberately. Doubling in int32 overflows on the
                   last step before a large `need`: `want` goes negative,
                   `want < need` stays true, and the loop either spins or hands a
                   negative capacity to the allocator. At int64 the doubling has
                   room by construction, since `need` is int32 and the loop stops
                   within one doubling of it. The `want > 0` guard makes the loop
                   terminate on any non-positive value without trusting the
                   width, so the code stays correct if either type changes. */
                int64_t want = *cap ? (int64_t)*cap : 8192;
                while (want > 0 && want < need) { want *= 2; }
                /* Keep what there is and stop growing. The capture is best-effort,
                   so a partial capture is the honest outcome, never a wrapped or
                   truncated capacity handed to the allocator. The INT32_MAX test
                   is the narrowing guard: `*cap` is int32, so a `want` past that
                   range cannot be stored even though it is representable here. */
                if (want <= 0 || want > INT32_MAX) { *full = 1; return 1; }
                if (ev_buf_resize(store, *cap, want, *len, 1, 1) < 0) {
                    *full = 1;              /* refused: keep what there is, discard the rest */
                    return 1;
                }
                *cap = (int32_t)want;       /* this file owns the capacity; bounded above */
            }
            memcpy((char*)*store + *len, tmp, (size_t)n);
            *len += (int32_t)n;
            return 1;
        }
        if (n < 0 && errno == EINTR) {
            return 1;
        }
        return 0;                           /* EOF, or a read error treated as EOF */
    }
}

/* The contract is in EV_process_native.hpp. */
void* ev_process_run(const char* argvBlob, int64_t blobLen, int64_t argCount) {
    // rebuild char** argv by splitting the NUL-separated blob (each entry is a
    // NUL-terminated C string within it; execvp needs a NULL terminator).
    char** argv = (char**)ev_malloc(sizeof(char*) * (size_t)(argCount + 1), 0);
    {
        const char* p   = argvBlob;
        const char* end = p + blobLen;
        int32_t i = 0;
        for (; i < argCount && p < end; ++i) {
            argv[i] = (char*)p;
            p += strlen(p) + 1;
        }
        argv[argCount] = NULL;
    }

    int outPipe[2];
    int errPipe[2];
    if (pipe(outPipe) != 0) { ev_free(argv); return NULL; }
    if (pipe(errPipe) != 0) { close(outPipe[0]); close(outPipe[1]); ev_free(argv); return NULL; }

    /* Close-on-exec, and this is for concurrency, not hygiene.
     *
     * Between the pipe() above and the fork() below there is a window in which
     * another thread calling this same function can fork. That child inherits
     * this call's pipe write ends, and nothing closes them: it is not our child,
     * it never runs the close() calls below, and it holds the descriptors until
     * it exits. Our own drain then waits on a read end whose last writer is an
     * unrelated process, so it does not see EOF when our child finishes. It
     * sees it when the other one does.
     *
     * The result is not a deadlock and not corruption. Both children run and
     * both eventually exit, so every call returns the right bytes and the right
     * exit code; what is lost is the overlap, because each drain is pinned to
     * the slowest process that happened to be running when its pipes were made.
     * A parallel build stays correct and quietly stops being parallel.
     *
     * FD_CLOEXEC closes the window: an inherited descriptor is dropped at the
     * other child's execvp, so it can never become an unexpected writer. This
     * call's own child is unaffected: dup2 clears the flag on the new
     * descriptor, so stdout and stderr survive its exec, and the four originals
     * are closed explicitly below regardless.
     *
     * pipe2(O_CLOEXEC) would set it atomically and is what Linux would use, but
     * it does not exist on macOS; fcntl leaves a window one instruction wide,
     * which is the best portable answer.
     */
    (void)fcntl(outPipe[0], F_SETFD, FD_CLOEXEC);
    (void)fcntl(outPipe[1], F_SETFD, FD_CLOEXEC);
    (void)fcntl(errPipe[0], F_SETFD, FD_CLOEXEC);
    (void)fcntl(errPipe[1], F_SETFD, FD_CLOEXEC);

    pid_t pid = fork();
    if (pid < 0) {
        close(outPipe[0]); close(outPipe[1]);
        close(errPipe[0]); close(errPipe[1]);
        ev_free(argv);
        return NULL;
    }
    if (pid == 0) {                       // child
        dup2(outPipe[1], STDOUT_FILENO);
        dup2(errPipe[1], STDERR_FILENO);
        close(outPipe[0]); close(outPipe[1]);
        close(errPipe[0]); close(errPipe[1]);
        execvp(argv[0], argv);
        fprintf(stderr, "execvp failed: %s\n", strerror(errno));
        _exit(127);
    }

    // parent
    close(outPipe[1]); close(errPipe[1]);
    ev_free(argv);
    ev_proc_result* r = (ev_proc_result*)ev_alloc(sizeof *r, 0);
    /* Both pipes at once: whichever is ready is read, until both are at
       EOF. poll skips an fd set to -1, which is how a finished stream leaves the set. */
    {
        struct pollfd pf[2];
        int full[2] = {0, 0};
        int open_fds = 2;
        pf[0].fd = outPipe[0]; pf[0].events = POLLIN; pf[0].revents = 0;
        pf[1].fd = errPipe[0]; pf[1].events = POLLIN; pf[1].revents = 0;
        while (open_fds > 0) {
            if (poll(pf, 2, -1) < 0) {
                if (errno == EINTR) { continue; }
                break;                      /* best-effort, as a read error is */
            }
            for (int i = 0; i < 2; ++i) {
                if (pf[i].fd < 0 || pf[i].revents == 0) { continue; }
                int more = i == 0
                    ? ev_proc_read_once(pf[i].fd, &r->out, &r->out_cap, &r->out_len, &full[0])
                    : ev_proc_read_once(pf[i].fd, &r->err, &r->err_cap, &r->err_len, &full[1]);
                if (!more) { pf[i].fd = -1; --open_fds; }
            }
        }
    }
    close(outPipe[0]); close(errPipe[0]);

    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            ev_buf_free(&r->out);
            ev_buf_free(&r->err);
            ev_free(r);
            return NULL;
        }
    }
    r->exitCode = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return r;
}

/* The contract is in EV_process_native.hpp. */
int32_t ev_process_exit(void* handle) {
    return handle ? ((ev_proc_result*)handle)->exitCode : -1;
}

/* The contract is in EV_process_native.hpp. */
int64_t ev_process_out_len(void* handle) {
    return handle ? ((ev_proc_result*)handle)->out_len : 0;
}

/* The contract is in EV_process_native.hpp. */
int64_t ev_process_err_len(void* handle) {
    return handle ? ((ev_proc_result*)handle)->err_len : 0;
}

/* The contract is in EV_process_native.hpp. */
int64_t ev_process_out(void* handle, void* buf, int64_t cap) {
    if (handle == NULL) return 0;
    ev_proc_result* r = (ev_proc_result*)handle;
    int32_t n = r->out_len < cap ? r->out_len : cap;
    if (n > 0) memcpy(buf, r->out, (size_t)n);   /* n==0 leaves heap NULL */
    return n;
}

/* The contract is in EV_process_native.hpp. */
int64_t ev_process_err(void* handle, void* buf, int64_t cap) {
    if (handle == NULL) return 0;
    ev_proc_result* r = (ev_proc_result*)handle;
    int32_t n = r->err_len < cap ? r->err_len : cap;
    if (n > 0) memcpy(buf, r->err, (size_t)n);   /* n==0 leaves heap NULL */
    return n;
}

/* The contract is in EV_process_native.hpp. */
void ev_process_free(void* handle) {
    if (handle == NULL) return;
    ev_proc_result* r = (ev_proc_result*)handle;
    ev_buf_free(&r->out);
    ev_buf_free(&r->err);
    ev_free(r);
}
