// EV_process_native.hpp — declarations for the synchronous shell-out shim behind
// `Process.run` (bodies in EV_process_native.c). Written as C; Process.ev reaches
// it through `FOREIGN BIND`.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// The child is spawned with fork+execvp; stdout/stderr are drained in full into
// byte buffers (EV_buf), then waitpid collects the exit code. The result
// {out bytes, err bytes, exitCode} is allocated and handed back as an opaque
// `void*` handle (Envzn holds it as an `UNSAFE.HANDLE`, null-checked). The caller
// reads exit/out/err through the accessors. out and err use the LOAD fill-buffer
// idiom (query the length, then fill a caller array), so capture is binary-safe:
// an embedded NUL in the child's output survives, where a plain `RETURNS String`
// would truncate at it. `ev_process_run` returns NULL on a pipe/fork/waitpid
// failure; Envzn tests the handle and raises.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#pragma once

#ifdef __cplusplus
#include <cstdint>
extern "C" {
#else
#include <stdint.h>
// Not <uchar.h>: macOS ships none for C, and even where it exists (glibc) it is
// C11 and so does not define char8_t, which is C23. In C++ char8_t's underlying
// type is unsigned char, so aliasing it to that gives the extern "C"
// declarations below the same ABI under either language, on every platform.
typedef unsigned char char8_t;
#endif

// The child is found on PATH (execvp). Output past ~2 GB stops the capture silently.
//
// Does:    runs a command to completion, capturing its stdout, stderr and exit code.
// When:    Process.run.
// Expects: argvBlob: argCount NUL-separated UTF-8 strings, blobLen bytes; the first is the command.
// Returns: the result handle, or NULL.
// Frees:   nothing. The caller frees the handle with ev_process_free.
// Fails:   NULL on a pipe, fork or waitpid failure. A failed exec exits 127.
// Panics:  out of memory only.
void*   ev_process_run(const char* argvBlob, int64_t blobLen, int64_t argCount);

// Does:    the finished child's exit code.
// When:    after ev_process_run, reading the result.
// Expects: handle: a result, or NULL.
// Returns: the code; -1 when signal-killed or for NULL.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
int32_t ev_process_exit(void* handle);

// Does:    the number of stdout bytes captured.
// When:    sizing the buffer for ev_process_out.
// Expects: handle: a result, or NULL.
// Returns: the count; 0 for NULL.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
int64_t ev_process_out_len(void* handle);

// Does:    the number of stderr bytes captured.
// When:    sizing the buffer for ev_process_err.
// Expects: handle: a result, or NULL.
// Returns: the count; 0 for NULL.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
int64_t ev_process_err_len(void* handle);

// The two LOAD fills: each copies up to `cap` captured bytes into `buf` and
// returns the count copied (0 for a NULL handle). Binary-safe: a NUL is a byte.
// `buf` is `void*`, matching read/pread/recv and every other buffer-filling C
// function: an Envzn `LOAD binary[]` crosses the boundary as `void*`, which is
// the C spelling for "raw bytes the callee fills in".
//
// Does:    copies up to `cap` captured stdout bytes into `buf`; binary-safe, no NUL.
// When:    the LOAD fill after ev_process_out_len.
// Expects: handle: a result, or NULL. buf: `cap` writable bytes.
// Returns: the count copied; 0 for NULL.
// Frees:   nothing; the handle keeps its copy.
// Fails:   never.
// Panics:  never.
int64_t ev_process_out(void* handle, void* buf, int64_t cap);

// Does:    copies up to `cap` captured stderr bytes into `buf`; binary-safe, no NUL.
// When:    the LOAD fill after ev_process_err_len.
// Expects: handle: a result, or NULL. buf: `cap` writable bytes.
// Returns: the count copied; 0 for NULL.
// Frees:   nothing; the handle keeps its copy.
// Fails:   never.
// Panics:  never.
int64_t ev_process_err(void* handle, void* buf, int64_t cap);

// Does:    releases a result and its two captured buffers.
// When:    once the caller has read the result.
// Expects: handle: a result from ev_process_run, or NULL.
// Returns: nothing.
// Frees:   the handle and both buffers.
// Fails:   never; NULL does nothing.
// Panics:  never.
void    ev_process_free(void* handle);

#ifdef __cplusplus
}
#endif
