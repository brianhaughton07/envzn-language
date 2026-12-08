/* EV_fs_native.c — filesystem paths and environment presence. Contracts in EV_fs_native.h;
 * each body returns what its counterpart in EV_path_native.hpp returns, except the one
 * deliberate difference named there (canonical("") is NULL).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 */
/* Above every include: glibc hides nftw and realpath under a strict -std=c11, and macOS
   hides its st_mtimespec spelling without _DARWIN_C_SOURCE. */
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE

#include "EV_fs_native.h"
#include "EV_memory.h"

#include <dirent.h>
#include <errno.h>
#include <ftw.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* ── Existence / type predicates. stat follows links. */

/* The contract is in EV_fs_native.h. */
int32_t ev_fs_exists(const char *path)
{
    struct stat st;
    return stat(path, &st) == 0 ? 1 : 0;
}

/* The contract is in EV_fs_native.h. */
int32_t ev_fs_is_directory(const char *path)
{
    struct stat st;
    return (stat(path, &st) == 0 && S_ISDIR(st.st_mode)) ? 1 : 0;
}

/* The contract is in EV_fs_native.h. */
int32_t ev_fs_is_regular_file(const char *path)
{
    struct stat st;
    return (stat(path, &st) == 0 && S_ISREG(st.st_mode)) ? 1 : 0;
}

/* A NUL-terminated ev_malloc copy of `n` bytes.

   Does:    copies `n` bytes of `s` into a new block and terminates it.
   When:    ev_fs_canonical, returning its result.
   Expects: s: at least `n` readable bytes. n: the count.
   Returns: the copy.
   Frees:   nothing. The caller frees the copy with ev_free.
   Fails:   never.
   Panics:  out of memory only. */
static char *ev_fs__dup(const char *s, size_t n)
{
    char *out = (char *)ev_malloc(n + 1, 1);
    memcpy(out, s, n);
    out[n] = '\0';
    return out;
}

/* ── canonical: realpath. "" is NULL, where it could have resolved to the current
   directory. The contract is in EV_fs_native.h. */
const char *ev_fs_canonical(const char *path)
{
    char buf[PATH_MAX + 1];
    if (path[0] == '\0') return NULL;
    if (realpath(path, buf) == NULL) return NULL;
    return ev_fs__dup(buf, strlen(buf));
}

/* ── the directory reader: Path.listFiles loops over these in Envzn. One entry per call,
   so a name may hold any byte but '/' and NUL: a '\n' in a name is still one entry. */
struct ev_fs_dir {
    DIR *dir;
    struct dirent *entry; /* the current entry; NULL before the first next and after the end */
};

/* The contract is in EV_fs_native.h. */
void *ev_fs_dir_open(const char *path)
{
    DIR *d = opendir(path);
    if (d == NULL) return NULL;
    struct ev_fs_dir *h = (struct ev_fs_dir *)ev_malloc(sizeof *h, 0);
    h->dir = d;
    h->entry = NULL;
    return h;
}

/* The contract is in EV_fs_native.h. */
int32_t ev_fs_dir_next(void *handle)
{
    struct ev_fs_dir *h = (struct ev_fs_dir *)handle;
    for (;;) {
        errno = 0;
        struct dirent *e = readdir(h->dir);
        if (e == NULL) {
            h->entry = NULL;
            return errno != 0 ? -1 : 0;
        }
        if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) continue;
        h->entry = e;
        return 1;
    }
}

/* Borrowed, not copied: the caller (the binding's String conversion) copies it before the
   next call, so each entry costs no allocation here. The contract is in EV_fs_native.h. */
const char *ev_fs_dir_name(void *handle)
{
    struct ev_fs_dir *h = (struct ev_fs_dir *)handle;
    if (h->entry == NULL) return NULL;
    return h->entry->d_name;
}

/* The contract is in EV_fs_native.h. */
void ev_fs_dir_close(void *handle)
{
    struct ev_fs_dir *h = (struct ev_fs_dir *)handle;
    if (h == NULL) return;
    closedir(h->dir);
    ev_free(h);
}

/* ── make_dir: one mkdir. Path.makeDir walks the missing parents in Envzn, so this never
   creates more than the last component. EEXIST is success when what is there is a directory
   (links followed), which is also what two creators racing for the same directory see, and
   1 when it is anything else. "" fails ENOENT, so -1. The contract is in EV_fs_native.h. */
int32_t ev_fs_make_dir(const char *path)
{
    struct stat st;
    if (mkdir(path, 0777) == 0) return 0;
    if (errno != EEXIST) return -1;
    return (stat(path, &st) == 0 && S_ISDIR(st.st_mode)) ? 0 : 1;
}

/* ── mtime in nanoseconds; -1 on failure. The contract is in EV_fs_native.h. */
int64_t ev_fs_mtime_ns(const char *path)
{
    struct stat st;
    if (stat(path, &st) != 0) return -1;
#ifdef __APPLE__
    const struct timespec ts = st.st_mtimespec;
#else
    const struct timespec ts = st.st_mtim;
#endif
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

/* Does:    removes one entry of the tree: rmdir for a directory, unlink otherwise.
   When:    nftw's callback, once per entry, children before their directory.
   Expects: p: the entry's path. flag: nftw's type flag. sb, ftw: unused.
   Returns: 0 to continue the walk, -1 to stop it.
   Frees:   nothing in memory; the entry on disk.
   Fails:   -1 when the removal fails for any reason but the entry being gone already.
   Panics:  never. */
static int ev_fs__remove_one(const char *p, const struct stat *sb, int flag, struct FTW *ftw)
{
    (void)sb;
    (void)ftw;
    int r = (flag == FTW_DP) ? rmdir(p) : unlink(p);
    if (r != 0 && errno != ENOENT) return -1;
    return 0;
}

/* ── remove_all: a missing path (and "") is 0. A non-directory (a file, or a symlink,
   which is never followed even when it names a directory) is unlinked: macOS nftw fails
   ENOTDIR on a non-directory root. A directory is walked depth-first, physically. The
   contract is in EV_fs_native.h. */
int32_t ev_fs_remove_all(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return errno == ENOENT ? 0 : -1;
    if (!S_ISDIR(st.st_mode)) {
        if (unlink(path) != 0 && errno != ENOENT) return -1;
        return 0;
    }
    return nftw(path, ev_fs__remove_one, 64, FTW_DEPTH | FTW_PHYS) == 0 ? 0 : -1;
}

/* ── environment presence: "" is set. The contract is in EV_fs_native.h. */
bool ev_env_is_set(const char *name)
{
    return getenv(name) != NULL;
}
