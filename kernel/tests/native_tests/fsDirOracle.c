/* fsDirOracle.c — the single-step filesystem primitives that Path.ev composes
 * (EV_fs_native.c): ev_fs_make_dir, and the directory reader ev_fs_dir_open / _next / _name /
 * _close.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Impl-only: these primitives have no C++ original. They replace ev_fs_make_dirs (and the
 * C++ ev_path_make_dir), whose walk over the parents moved into Path.makeDir
 * (kernel-c-promotion-worklist.md item 3), and ev_fs_list_dir (and the C++
 * ev_path_list_dir), whose newline-joined string could not carry a name holding '\n'
 * (item 1). Each group runs in a fresh mkdtemp root, entered
 * with chdir, so every path is relative to it; the root is removed with nftw here, never
 * with a function under test.
 *
 * Pinned, ev_fs_make_dir: 0 for a directory it made, for an existing directory, for a
 * trailing slash, for a link to a directory; 1 when something that is not a directory is
 * in the way (a file, a link to a file, a dangling link); -1 for a missing parent, a path
 * through a file, and `""` — and a -1 or 1 creates nothing. It makes ONE level: `a/b` with
 * no `a` creates neither. Eight threads racing to make the same 64 directories all see 0
 * (the EEXIST tolerance), and every directory exists afterwards.
 *
 * Pinned, the reader: open of a file, a missing path, `""` is NULL; an empty directory's
 * first next is 0; a directory's names come back exactly once each, never `.` or `..`,
 * including a name holding '\n', a non-ASCII name and a 255-byte name; a link to a
 * directory reads the target; next after the end stays 0; name is borrowed (the same
 * pointer until the next call, and NULL once the end is reached); close(NULL) is a no-op;
 * 2000 open/read/close cycles.
 */
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE

#include <fcntl.h>
#include <ftw.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "EV_fs_native.h"
#include "EV_memory.h"
#include "ev_oracle.h"

static char root[PATH_MAX + 1];
static char home[PATH_MAX + 1];

static void enter_root(void)
{
    const char *tmp = getenv("TMPDIR");
    snprintf(root, sizeof root, "%s/fsDirOracle.XXXXXX", (tmp != NULL && tmp[0] != '\0') ? tmp : "/tmp");
    if (mkdtemp(root) == NULL || chdir(root) != 0) {
        fprintf(stderr, "fsDirOracle: cannot make a root under TMPDIR\n");
        exit(2);
    }
}

static int scrub_one(const char *p, const struct stat *sb, int flag, struct FTW *ftw)
{
    (void)sb;
    (void)flag;
    (void)ftw;
    chmod(p, 0700);
    return remove(p) == 0 ? 0 : 0;
}

static void leave_root(void)
{
    if (chdir(home) != 0) exit(2);
    nftw(root, scrub_one, 16, FTW_DEPTH | FTW_PHYS);
}

static void touch(const char *p)
{
    int fd = open(p, O_CREAT | O_WRONLY, 0644);
    if (fd < 0) exit(2);
    close(fd);
}

static void mkd(const char *p)
{
    if (mkdir(p, 0777) != 0) exit(2);
}

static void lnk(const char *target, const char *p)
{
    if (symlink(target, p) != 0) exit(2);
}

static int lexists(const char *p)
{
    struct stat st;
    return lstat(p, &st) == 0;
}

static int isdir(const char *p)
{
    struct stat st;
    return stat(p, &st) == 0 && S_ISDIR(st.st_mode);
}

/* ── make_dir ────────────────────────────────────────────────────────────── */

static void mk(const char *label, const char *p, int want, const char *dir_after, const char *absent_after)
{
    int32_t r = ev_fs_make_dir(p);
    EV_CHECK(r == want, "make_dir %s: %d, not %d", label, r, want);
    if (dir_after != NULL) EV_CHECK(isdir(dir_after), "make_dir %s: %s is not a directory", label, dir_after);
    if (absent_after != NULL) EV_CHECK(!lexists(absent_after), "make_dir %s: %s was created", label, absent_after);
}

#define RACERS 8
#define RACE_DIRS 64

static atomic_int race_ready;
static atomic_int race_go;
static atomic_int race_bad;

static void *racer(void *arg)
{
    (void)arg;
    atomic_fetch_add(&race_ready, 1);
    while (!atomic_load(&race_go)) {
    }
    char p[64];
    for (int i = 0; i < RACE_DIRS; i++) {
        snprintf(p, sizeof p, "race/d%02d", i);
        if (ev_fs_make_dir(p) != 0) atomic_fetch_add(&race_bad, 1);
    }
    return NULL;
}

static void makes(void)
{
    enter_root();
    mkd("dir");
    touch("file");
    lnk("dir", "linkdir");
    lnk("file", "linkfile");
    lnk("nowhere", "dangling");

    mk("new", "fresh", 0, "fresh", NULL);
    mk("existing-dir", "dir", 0, "dir", NULL);
    mk("again", "fresh", 0, "fresh", NULL);
    mk("trailing-slash", "slashy/", 0, "slashy", NULL);
    mk("link-to-dir", "linkdir", 0, "linkdir", NULL);
    mk("existing-file", "file", 1, NULL, NULL);
    mk("link-to-file", "linkfile", 1, NULL, NULL);
    mk("dangling-link", "dangling", 1, NULL, "nowhere");
    mk("missing-parent", "a/b", -1, NULL, "a");
    mk("through-file", "file/sub", -1, NULL, NULL);
    mk("empty", "", -1, NULL, NULL);
    mk("child-of-made", "fresh/kid", 0, "fresh/kid", NULL);
    mk("dot", ".", 0, ".", NULL);

    mkd("race");
    pthread_t t[RACERS];
    for (int i = 0; i < RACERS; i++) pthread_create(&t[i], NULL, racer, NULL);
    while (atomic_load(&race_ready) < RACERS) {
    }
    atomic_store(&race_go, 1);
    for (int i = 0; i < RACERS; i++) pthread_join(t[i], NULL);
    EV_CHECK(atomic_load(&race_bad) == 0, "%d racers x %d dirs: %d calls did not return 0", RACERS,
             RACE_DIRS, atomic_load(&race_bad));
    int missing = 0;
    char p[64];
    for (int i = 0; i < RACE_DIRS; i++) {
        snprintf(p, sizeof p, "race/d%02d", i);
        missing += !isdir(p);
    }
    EV_CHECK(missing == 0, "after the race, %d of %d directories are missing", missing, RACE_DIRS);
    leave_root();
}

/* ── the directory reader ────────────────────────────────────────────────── */

/* Read every name of `p` into `names` (joined by '/', which no name holds), sorted, so a
   listing compares as one string whatever readdir's order. -2 when open fails. */
static int read_all(const char *p, char *out, size_t cap)
{
    void *h = ev_fs_dir_open(p);
    if (h == NULL) return -2;
    char *names[64];
    int n = 0, r;
    while ((r = ev_fs_dir_next(h)) == 1 && n < 64) names[n++] = strdup(ev_fs_dir_name(h));
    int after = ev_fs_dir_next(h);
    ev_fs_dir_close(h);
    if (r != 0 || after != 0) n = -1;
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && strcmp(names[j - 1], names[j]) > 0; j--) {
            char *t = names[j];
            names[j] = names[j - 1];
            names[j - 1] = t;
        }
    out[0] = '\0';
    for (int i = 0; i < (n < 0 ? 0 : n); i++) {
        if (i > 0) strncat(out, "/", cap - strlen(out) - 1);
        strncat(out, names[i], cap - strlen(out) - 1);
    }
    for (int i = 0; i < (n < 0 ? 0 : n); i++) free(names[i]);
    return n;
}

static void reads(void)
{
    enter_root();
    mkd("empty");
    mkd("full");
    touch("full/a");
    touch("full/b");
    touch("full/c");
    mkd("full/sub");
    mkd("odd");
    touch("odd/line\nbreak");
    touch("odd/caf\xc3\xa9");
    char longname[300] = "odd/";
    memset(longname + 4, 'L', 255);
    longname[259] = '\0';
    touch(longname);
    touch("file");
    lnk("full", "linkdir");

    char got[4096];
    EV_CHECK(read_all("empty", got, sizeof got) == 0, "empty directory: no names");
    EV_CHECK(read_all("full", got, sizeof got) == 4 && strcmp(got, "a/b/c/sub") == 0,
             "four children: a/b/c/sub, got \"%s\"", got);
    EV_CHECK(read_all("linkdir", got, sizeof got) == 4 && strcmp(got, "a/b/c/sub") == 0,
             "a link to a directory reads the target, got \"%s\"", got);
    int n = read_all("odd", got, sizeof got);
    char want[4096];
    snprintf(want, sizeof want, "%s/caf\xc3\xa9/line\nbreak", longname + 4);
    EV_CHECK(n == 3 && strcmp(got, want) == 0,
             "a name with a newline, a non-ASCII name and a 255-byte name, one entry each (%d)", n);
    EV_CHECK(read_all("file", got, sizeof got) == -2, "open of a file is NULL");
    EV_CHECK(read_all("missing", got, sizeof got) == -2, "open of a missing path is NULL");
    EV_CHECK(read_all("", got, sizeof got) == -2, "open of \"\" is NULL");

    /* The name is borrowed: the same pointer while the entry is current, NULL at the end. */
    void *h = ev_fs_dir_open("full");
    EV_CHECK(h != NULL, "open full");
    EV_CHECK(ev_fs_dir_name(h) == NULL, "no name before the first next");
    EV_CHECK(ev_fs_dir_next(h) == 1, "first next is an entry");
    const char *first = ev_fs_dir_name(h);
    EV_CHECK(first != NULL && first[0] != '\0', "the current entry has a name");
    EV_CHECK(ev_fs_dir_name(h) == first, "asking twice gives the same borrowed name");
    while (ev_fs_dir_next(h) == 1) {
    }
    EV_CHECK(ev_fs_dir_name(h) == NULL, "no name at the end");
    EV_CHECK(ev_fs_dir_next(h) == 0 && ev_fs_dir_next(h) == 0, "next after the end stays 0");
    ev_fs_dir_close(h);
    ev_fs_dir_close(NULL);

    long bad = 0;
    for (int i = 0; i < 2000; i++) {
        bad += read_all("full", got, sizeof got) != 4;
    }
    EV_CHECK(bad == 0, "2000 open/read/close cycles: %ld wrong", bad);
    leave_root();
}

int main(void)
{
    if (getcwd(home, sizeof home) == NULL) return 2;
    makes();
    reads();
    return ev_oracle_finish("fsDirOracle");
}
