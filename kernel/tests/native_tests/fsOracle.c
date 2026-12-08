/* fsOracle.c — filesystem paths and environment presence (EV_fs_native.c) against today's
 * C++ (EV_path_native.hpp, std::filesystem).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Dual mode (kernel-c-exit-plan.md Phase 8): `ref` is ref_fs.cpp, `impl` is EV_fs_native.c.
 * Each case group runs in a fresh mkdtemp root under $TMPDIR, entered with chdir, so every
 * path the functions see is relative to it, and every path observed is written relative to
 * it (a canonical result has the root replaced by `<root>`): the root differs per run. The
 * root is removed at the end with nftw here, never with the function under test.
 *
 * Pinned: the kinds (exists / is_directory / is_regular_file) of a file, a directory, `dir/`,
 * `file/`, links to a file and to a directory, a dangling link, a non-ASCII name, `.`, `""`,
 * a missing path; canonical through `..` and through a link, of a missing path, a dangling
 * link, and `""` (THE ruled difference: NULL in C, the current directory in C++); remove_all of a tree holding a read-only file
 * and a link pointing out of the tree (whose target must survive), a missing path, a file,
 * a dangling link, `""`; mtime of a file and a missing path; env presence unset, "" and "x".
 */
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE

#include <fcntl.h>
#include <ftw.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "EV_fs_native.h"
#include "EV_memory.h"
#include "ev_oracle.h"

static char root[PATH_MAX + 1];
static char home[PATH_MAX + 1];

/* ── scaffolding, all plain libc ─────────────────────────────────────────── */

static void enter_root(void)
{
    const char *tmp = getenv("TMPDIR");
    char tmpl[PATH_MAX + 1];
    snprintf(tmpl, sizeof tmpl, "%s/evfs.XXXXXX", (tmp != NULL && tmp[0] != '\0') ? tmp : "/tmp");
    if (mkdtemp(tmpl) == NULL || realpath(tmpl, root) == NULL || chdir(root) != 0) {
        fprintf(stderr, "fsOracle: cannot make a scratch root\n");
        exit(2);
    }
}

static int scrub_one(const char *p, const struct stat *sb, int flag, struct FTW *ftw)
{
    (void)sb;
    (void)ftw;
    if (flag == FTW_DP) return rmdir(p);
    return unlink(p);
}

static void leave_root(void)
{
    if (chdir(home) != 0) exit(2);
    EV_CHECK(nftw(root, scrub_one, 64, FTW_DEPTH | FTW_PHYS) == 0, "scrub %s", root);
}

static void touch(const char *p)
{
    int fd = open(p, O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd < 0 || write(fd, "x", 1) != 1) {
        fprintf(stderr, "fsOracle: cannot write %s\n", p);
        exit(2);
    }
    close(fd);
}

static void mkd(const char *p)
{
    if (mkdir(p, 0755) != 0) {
        fprintf(stderr, "fsOracle: cannot mkdir %s\n", p);
        exit(2);
    }
}

static void lnk(const char *target, const char *p)
{
    if (symlink(target, p) != 0) {
        fprintf(stderr, "fsOracle: cannot symlink %s\n", p);
        exit(2);
    }
}

static int lexists(const char *p)
{
    struct stat st;
    return lstat(p, &st) == 0;
}

/* A returned string, observable: NULL spelled out, the root replaced by <root>, '\n' as \n. */
static void show(char *buf, size_t cap, const char *s)
{
    if (s == NULL) {
        snprintf(buf, cap, "NULL");
        return;
    }
    size_t rl = strlen(root), o = 0;
    if (strncmp(s, root, rl) == 0 && (s[rl] == '\0' || s[rl] == '/')) {
        o += (size_t)snprintf(buf, cap, "<root>");
        s += rl;
    }
    for (; *s != '\0' && o + 3 < cap; ++s) {
        if (*s == '\n') {
            buf[o++] = '\\';
            buf[o++] = 'n';
        } else {
            buf[o++] = *s;
        }
    }
    buf[o] = '\0';
}

/* ── kinds ───────────────────────────────────────────────────────────────── */

static void kind(const char *label, const char *p, int e, int d, int f)
{
    int ge = ev_fs_exists(p), gd = ev_fs_is_directory(p), gf = ev_fs_is_regular_file(p);
    EV_CHECK(ge == e && gd == d && gf == f, "kind %s: exists %d dir %d file %d", label, ge, gd, gf);
    char k[96];
    snprintf(k, sizeof k, "fs.kind.%s", label);
    EV_OBSERVE(k, "%d %d %d", ge, gd, gf);
}

static void kinds(void)
{
    enter_root();
    touch("file");
    mkd("dir");
    lnk("file", "linkfile");
    lnk("dir", "linkdir");
    lnk("nowhere", "dangling");
    touch("h\xC3\xA9llo");
    kind("file", "file", 1, 0, 1);
    kind("dir", "dir", 1, 1, 0);
    kind("dir-slash", "dir/", 1, 1, 0);
    kind("file-slash", "file/", 0, 0, 0);
    kind("link-to-file", "linkfile", 1, 0, 1);
    kind("link-to-dir", "linkdir", 1, 1, 0);
    kind("dangling", "dangling", 0, 0, 0);
    kind("non-ascii", "h\xC3\xA9llo", 1, 0, 1);
    kind("dot", ".", 1, 1, 0);
    kind("empty", "", 0, 0, 0);
    kind("missing", "missing", 0, 0, 0);
    leave_root();
}

/* ── canonical ───────────────────────────────────────────────────────────── */

static void canon(const char *label, const char *p, const char *want)
{
    const char *got = ev_fs_canonical(p);
    char b[PATH_MAX + 32];
    show(b, sizeof b, got);
    EV_CHECK(strcmp(b, want) == 0, "canonical %s: %s, not %s", label, b, want);
    char k[96];
    snprintf(k, sizeof k, "fs.canonical.%s", label);
    EV_OBSERVE(k, "%s", b);
    if (got != NULL) ev_free((void *)got);
}

static void canonicals(void)
{
    enter_root();
    touch("file");
    mkd("dir");
    touch("dir/inner");
    lnk("dir", "linkdir");
    lnk("nowhere", "dangling");
    canon("dotdot", "dir/../file", "<root>/file");
    canon("through-link", "linkdir/inner", "<root>/dir/inner");
    canon("missing", "missing", "NULL");
    /* Not a ruling, a platform fact both sides share: macOS realpath accepts a trailing
       slash on a file (though stat refuses it, so the kinds say "file/" does not exist);
       glibc's refuses it with ENOTDIR. */
#if defined(__APPLE__)
    canon("file-slash", "file/", "<root>/file");
#else
    canon("file-slash", "file/", "NULL");
#endif
    canon("dir-dot", "dir/.", "<root>/dir");
    canon("dangling", "dangling", "NULL");
#if defined(EV_ORACLE_REF)
    canon("empty", "", "<root>");
#else
    canon("empty", "", "NULL");
#endif
    leave_root();
}

/* ── remove_all ──────────────────────────────────────────────────────────── */

static void rm(const char *label, const char *p, int want, const char *gone, const char *kept)
{
    int32_t r = ev_fs_remove_all(p);
    int g = gone != NULL ? lexists(gone) : -1;
    int kp = kept != NULL ? lexists(kept) : -1;
    EV_CHECK(r == want, "remove_all %s: %d, not %d", label, r, want);
    if (gone != NULL) EV_CHECK(g == 0, "remove_all %s: %s is still there", label, gone);
    if (kept != NULL) EV_CHECK(kp == 1, "remove_all %s: %s did not survive", label, kept);
    char k[96];
    snprintf(k, sizeof k, "fs.remove.%s", label);
    EV_OBSERVE(k, "%d %d %d", r, g, kp);
}

static void removes(void)
{
    enter_root();
    touch("keep");
    mkd("tree");
    mkd("tree/sub");
    touch("tree/sub/f");
    touch("tree/ro");
    chmod("tree/ro", 0444);
    lnk("../keep", "tree/out");
    mkd("target");
    touch("target/stays");
    lnk("../target", "tree/sub/outdir");
    touch("single");
    touch("single2");
    lnk("nowhere", "dangling");
    rm("tree", "tree", 0, "tree", "keep");
    EV_CHECK(lexists("target/stays"), "remove_all tree followed a link to a directory");
    EV_OBSERVE("fs.remove.tree.link-target", "%d", lexists("target/stays"));
    rm("missing", "missing", 0, NULL, NULL);
    rm("single-file", "single", 0, "single", NULL);
    rm("dangling", "dangling", 0, "dangling", NULL);
    rm("empty", "", 0, NULL, "keep");
    rm("through-file", "single2/sub", -1, NULL, "single2");
    leave_root();
}

/* ── mtime ───────────────────────────────────────────────────────────────── */

static void mtimes(void)
{
    enter_root();
    touch("file");
    int64_t t = ev_fs_mtime_ns("file");
    EV_CHECK(t > 0, "mtime of a file: %lld", (long long)t);
    EV_OBSERVE("fs.mtime.file", "%s", t > 0 ? "set" : "unset");
    int64_t m = ev_fs_mtime_ns("missing");
    EV_CHECK(m == -1, "mtime of a missing path: %lld", (long long)m);
    EV_OBSERVE("fs.mtime.missing", "%lld", (long long)m);
    leave_root();
}

/* ── env ─────────────────────────────────────────────────────────────────── */

static void envs(void)
{
    const char *v = "EV_FS_ORACLE_PROBE";
    unsetenv(v);
    bool a = ev_env_is_set(v);
    setenv(v, "", 1);
    bool b = ev_env_is_set(v);
    setenv(v, "x", 1);
    bool c = ev_env_is_set(v);
    unsetenv(v);
    EV_CHECK(!a, "an unset variable reads as set");
    EV_CHECK(b, "a variable set to \"\" reads as unset");
    EV_CHECK(c, "a variable set to \"x\" reads as unset");
    EV_OBSERVE("fs.env.unset", "%d", (int)a);
    EV_OBSERVE("fs.env.empty", "%d", (int)b);
    EV_OBSERVE("fs.env.x", "%d", (int)c);
}

int main(void)
{
    if (getcwd(home, sizeof home) == NULL) return 2;
    kinds();
    canonicals();
    removes();
    mtimes();
    envs();
    return ev_oracle_finish("fsOracle");
}
