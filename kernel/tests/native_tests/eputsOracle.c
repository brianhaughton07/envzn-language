/* eputsOracle.c — the error-report writer (ev_write_utf32_as_utf8), byte for byte.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Born a dual-mode oracle (kernel-c-exit-plan.md Phase 5a): `ref` linked
 * ref_eputs.cpp, the C++ `_ev_eputs_u32`, and the two logs were diffed. That writer
 * was retired on 2026-11-04, so EV_cstr.c is the one implementation and the row is
 * impl-only (2026-11-11). Each case writes through a pipe, a reader thread drains it
 * (a 100 KB message is larger than a pipe holds), and the bytes are compared with an
 * independent encoder written here.
 *
 * The cases sit where this writer can go wrong: every UTF-8 length class, U+0000
 * (a raw 0x00 byte, as today), values no valid string holds (a surrogate, past
 * U+10FFFF, 0xFFFFFFFF — encoded as today, not validated), and the 512-byte stack
 * buffer's flush boundary from both sides, including a 4-byte character that
 * straddles it.
 *
 * ALLOCATION-FREE, proved rather than asserted: every allocator
 * the unit could reach is a stub here that aborts the process. EV_cstr.c is linked
 * ALONE, so a writer that allocated would either fail to link against a real
 * allocator or die in a stub. That is why an uncaught OutOfMemoryError can still be
 * reported through it.
 */
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "EV_cstr.h"
#include "EV_utf_native.h"  /* the encoder stubs below take its types */
#include "EV_utf_simd.h"    /* and the engine stubs, its prototypes */
#include "EV_cstructs.h"   /* EvArr's fields: STRUCT EvArr, emitted (6a′) */
#include "ev_oracle.h"

static void ev_oracle_no_alloc(const char *fn) {
    (void)!write(2, "eputsOracle: the writer called ", 31);
    (void)!write(2, fn, strlen(fn));
    (void)!write(2, "\n", 1);
    abort();
}
void *ev_malloc(size_t size, size_t align) { (void)size; (void)align; ev_oracle_no_alloc("ev_malloc"); return NULL; }
void *ev_alloc(size_t size, size_t align) { (void)size; (void)align; ev_oracle_no_alloc("ev_alloc"); return NULL; }
void *ev_realloc(void *p, size_t o, size_t n, size_t a) { (void)p; (void)o; (void)n; (void)a; ev_oracle_no_alloc("ev_realloc"); return NULL; }
void ev_free(void *p) { (void)p; ev_oracle_no_alloc("ev_free"); }
int ev_arr_reserve_exact(EvArr *a, int64_t n, size_t e, size_t al) { (void)a; (void)n; (void)e; (void)al; ev_oracle_no_alloc("ev_arr_reserve_exact"); return -1; }
int ev_arr_append_range_bytes(EvArr *d, const EvArr *s, size_t e, size_t al) { (void)d; (void)s; (void)e; (void)al; ev_oracle_no_alloc("ev_arr_append_range_bytes"); return -1; }
void ev_arr_free(EvArr *a) { (void)a; ev_oracle_no_alloc("ev_arr_free"); }
/* ev_utf32_to_cstr's measure and encode (the engine, EV_utf_simd) and ev_bytes_to_utf32's decoder: the
   writer encodes on its own, into a stack buffer, and never reaches any of them */
ssize_t ev_utf8_to_utf32(const uint8_t *s, size_t l, int64_t o, int64_t n, ev_utf_char32_t *d, size_t c) { (void)s; (void)l; (void)o; (void)n; (void)d; (void)c; ev_oracle_no_alloc("ev_utf8_to_utf32"); return -1; }
int64_t ev_utf8_length_from_utf32(const ev_utf_char32_t *s, size_t l, int64_t o, int64_t n) { (void)s; (void)l; (void)o; (void)n; ev_oracle_no_alloc("ev_utf8_length_from_utf32"); return -1; }
ssize_t ev_utf32_to_utf8(const ev_utf_char32_t *s, size_t l, int64_t o, int64_t n, uint8_t *d, size_t c) { (void)s; (void)l; (void)o; (void)n; (void)d; (void)c; ev_oracle_no_alloc("ev_utf32_to_utf8"); return -1; }
int64_t ev_utf_simd_utf8_length_ascii(const uint32_t *s, size_t n, int *a) { (void)s; (void)n; (void)a; ev_oracle_no_alloc("ev_utf_simd_utf8_length_ascii"); return -1; }
int64_t ev_utf_simd_narrow_ascii(const uint32_t *s, size_t n, uint8_t *d, size_t c) { (void)s; (void)n; (void)d; (void)c; ev_oracle_no_alloc("ev_utf_simd_narrow_ascii"); return -1; }
int64_t ev_utf_simd_encode(const uint32_t *s, size_t n, uint8_t *d, size_t c) { (void)s; (void)n; (void)d; (void)c; ev_oracle_no_alloc("ev_utf_simd_encode"); return -1; }

/* A SCRIPTED write(2). EV_cstr.c is linked into this executable,
 * so its `write` binds to this definition; every call is forwarded to the real
 * write(2) except the next few on `script_fd`, which act out what a pipe, a
 * terminal or a signal can do to a writer: accept fewer bytes than asked, accept
 * none, or fail with EINTR. The contract (EV_cstr.h) is that the writer retries
 * all three until every byte is out — where the retired `_ev_eputs_u32` dropped a
 * short write and an EINTR (EV_cstr.h: "Unlike it, a short write or EINTR is
 * retried"). */
enum { SCRIPT_EINTR = -1 };
static int script_fd = -1;
static long script[8];          /* SCRIPT_EINTR, 0 (accept nothing), or k > 0 (accept at most k) */
static int script_len = 0, script_at = 0;
ssize_t write(int fd, const void *buf, size_t n) {
    static ssize_t (*real)(int, const void *, size_t) = NULL;
    if (real == NULL) {
        void *sym = dlsym(RTLD_NEXT, "write");
        memcpy(&real, &sym, sizeof real);
    }
    if (fd == script_fd && script_at < script_len) {
        long step = script[script_at++];
        if (step == SCRIPT_EINTR) {
            errno = EINTR;
            return -1;
        }
        if (step == 0) {
            errno = 0;   /* a stale EINTR must not be what makes a retry happen */
            return 0;
        }
        if ((size_t)step < n) {
            n = (size_t)step;
        }
    }
    return real(fd, buf, n);
}

typedef struct {
    int fd;
    unsigned char *buf;
    size_t len, cap;
} drain_t;

static void *drain(void *p) {
    drain_t *d = (drain_t *)p;
    for (;;) {
        if (d->len == d->cap) {
            d->cap = d->cap ? d->cap * 2 : 4096;
            d->buf = (unsigned char *)realloc(d->buf, d->cap);
        }
        ssize_t r = read(d->fd, d->buf + d->len, d->cap - d->len);
        if (r <= 0) { break; }
        d->len += (size_t)r;
    }
    return NULL;
}

/* The reference: today's branch structure, written independently. */
static size_t encode(const uint32_t *s, size_t n, unsigned char *out) {
    size_t k = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t c = s[i];
        if (c < 0x80u) {
            out[k++] = (unsigned char)c;
        } else if (c < 0x800u) {
            out[k++] = (unsigned char)(0xC0u | (c >> 6));
            out[k++] = (unsigned char)(0x80u | (c & 0x3Fu));
        } else if (c < 0x10000u) {
            out[k++] = (unsigned char)(0xE0u | (c >> 12));
            out[k++] = (unsigned char)(0x80u | ((c >> 6) & 0x3Fu));
            out[k++] = (unsigned char)(0x80u | (c & 0x3Fu));
        } else {
            out[k++] = (unsigned char)(0xF0u | (c >> 18));
            out[k++] = (unsigned char)(0x80u | ((c >> 12) & 0x3Fu));
            out[k++] = (unsigned char)(0x80u | ((c >> 6) & 0x3Fu));
            out[k++] = (unsigned char)(0x80u | (c & 0x3Fu));
        }
    }
    return k;
}

static uint64_t fnv(const unsigned char *b, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) { h = (h ^ b[i]) * 1099511628211ULL; }
    return h;
}

static void write_case(const char *key, const uint32_t *chars, size_t n) {
    int fds[2];
    if (pipe(fds) != 0) { EV_CHECK(0, "%s: pipe", key); return; }
    drain_t d = {fds[0], NULL, 0, 0};
    pthread_t t;
    pthread_create(&t, NULL, drain, &d);
    EvArr a = {(void *)chars, (int64_t)n, (int64_t)n, (int64_t)n};
    ev_write_utf32_as_utf8(fds[1], n ? &a : NULL);
    close(fds[1]);
    pthread_join(t, NULL);
    close(fds[0]);

    unsigned char *want = (unsigned char *)malloc(4 * n + 1);
    size_t wn = encode(chars, n, want);
    EV_CHECK(d.len == wn, "%s: wrote %zu bytes, want %zu", key, d.len, wn);
    EV_CHECK(d.len == wn && (wn == 0 || memcmp(d.buf, want, wn) == 0), "%s: bytes differ", key);
    char k[96];
    snprintf(k, sizeof k, "write.%s", key);
    EV_OBSERVE(k, "%zu %016llx", d.len, (unsigned long long)fnv(d.buf, d.len));
    free(want);
    free(d.buf);
}

/* write_case under a write(2) script: the bytes must still all arrive, in order. */
static void scripted_case(const char *key, const uint32_t *chars, size_t n, const long *steps, int nsteps) {
    int fds[2];
    if (pipe(fds) != 0) { EV_CHECK(0, "%s: pipe", key); return; }
    drain_t d = {fds[0], NULL, 0, 0};
    pthread_t t;
    pthread_create(&t, NULL, drain, &d);
    memcpy(script, steps, (size_t)nsteps * sizeof *steps);
    script_len = nsteps;
    script_at = 0;
    script_fd = fds[1];
    EvArr a = {(void *)chars, (int64_t)n, (int64_t)n, (int64_t)n};
    ev_write_utf32_as_utf8(fds[1], &a);
    script_fd = -1;
    close(fds[1]);
    pthread_join(t, NULL);
    close(fds[0]);

    unsigned char *want = (unsigned char *)malloc(4 * n + 1);
    size_t wn = encode(chars, n, want);
    EV_CHECK(script_at == nsteps, "%s: the writer stopped after %d of %d scripted writes", key, script_at, nsteps);
    EV_CHECK(d.len == wn, "%s: wrote %zu bytes, want %zu", key, d.len, wn);
    EV_CHECK(d.len == wn && memcmp(d.buf, want, wn) == 0, "%s: bytes differ", key);
    free(want);
    free(d.buf);
}

static uint32_t *ascii_run(size_t n) {
    uint32_t *s = (uint32_t *)malloc((n + 1) * sizeof *s);
    for (size_t i = 0; i < n; ++i) { s[i] = (uint32_t)('a' + (i % 26)); }
    return s;
}

int main(void) {
    write_case("empty", NULL, 0);
    {
        const uint32_t s[] = {'h', 'e', 'l', 'l', 'o'};
        write_case("ascii", s, 5);
    }
    {
        const uint32_t s[] = {0x7F, 0x80, 0x7FF, 0x800, 0xFFFF, 0x10000, 0x10FFFF};
        write_case("length-class-edges", s, 7);
    }
    {
        const uint32_t s[] = {0xE9, 0x20AC, 0x1F600};
        write_case("e-acute-euro-emoji", s, 3);
    }
    {
        const uint32_t s[] = {'a', 0x0000, 'b'};
        write_case("nul", s, 3);
    }
    {
        const uint32_t s[] = {0xD800, 0xDFFF, 0x110000, 0x1FFFFF, 0x7FFFFFFF, 0xFFFFFFFF};
        write_case("not-a-scalar", s, 6);
    }
    /* the 512-byte stack buffer, from both sides */
    for (size_t n = 510; n <= 514; ++n) {
        uint32_t *s = ascii_run(n);
        char key[32];
        snprintf(key, sizeof key, "ascii-%zu", n);
        write_case(key, s, n);
        free(s);
    }
    {
        /* 510 ASCII bytes, then a 4-byte character straddling byte 512 */
        uint32_t *s = ascii_run(511);
        s[510] = 0x1F600;
        write_case("straddle-512", s, 511);
        free(s);
    }
    {
        /* 1024 two-byte characters: exactly four flushes' worth */
        uint32_t *s = (uint32_t *)malloc(1024 * sizeof *s);
        for (size_t i = 0; i < 1024; ++i) { s[i] = 0xE9; }
        write_case("e-acute-1024", s, 1024);
        free(s);
    }
    {
        /* 100,000 characters of every class: more than a pipe holds */
        const size_t n = 100000;
        uint32_t *s = (uint32_t *)malloc(n * sizeof *s);
        const uint32_t cls[] = {'z', 0xE9, 0x20AC, 0x1F600};
        for (size_t i = 0; i < n; ++i) { s[i] = cls[i % 4]; }
        write_case("mixed-100k", s, n);
        free(s);
    }
    {
        /* no storage writes nothing, whatever `length` claims: `data` is never read */
        int fds[2];
        if (pipe(fds) != 0) {
            EV_CHECK(0, "null-data: pipe");
        } else {
            drain_t d = {fds[0], NULL, 0, 0};
            pthread_t t;
            pthread_create(&t, NULL, drain, &d);
            EvArr a = {NULL, 3, 3, 3};
            ev_write_utf32_as_utf8(fds[1], &a);
            close(fds[1]);
            pthread_join(t, NULL);
            close(fds[0]);
            EV_CHECK(d.len == 0, "null-data: wrote %zu bytes, want 0", d.len);
            EV_OBSERVE("write.null-data", "%zu", d.len);
            free(d.buf);
        }
    }
    /* short writes, zero-byte writes and EINTR are retried until every byte is out */
    {
        static const long eintr[] = {SCRIPT_EINTR};
        static const long zero[] = {0};
        static const long shorts[] = {1, 2, 511};
        static const long mixed[] = {SCRIPT_EINTR, 0, 3, SCRIPT_EINTR, 0, 1, 0};
        const uint32_t hello[] = {'h', 'e', 'l', 'l', 'o'};
        uint32_t *run = ascii_run(600);   /* two flushes: 512, then 88 */
        scripted_case("retry-eintr", hello, 5, eintr, 1);
        scripted_case("retry-zero", hello, 5, zero, 1);
        scripted_case("retry-short", run, 600, shorts, 3);
        scripted_case("retry-mixed", run, 600, mixed, 7);
        free(run);
    }
    return ev_oracle_finish("eputsOracle");
}
