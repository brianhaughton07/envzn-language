#!/usr/bin/env bash
# TarWriter check (design §6.5, §24.20; P1b step 1b.1): runs `epm selftest tar`
# over a fixture tree built here, and diffs the transcript against expected.txt.
# Usage: run.sh <epm>   (from epm/)
#
# The fixture is built at run time, not committed: git keeps neither an empty
# directory nor a mode other than 644/755, and both are what is being tested.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
set -u
epm="${1:?usage: run.sh <epm>}"
here="test_data/tar"
scratch="$(mktemp -d)"
trap 'chmod -R u+rwx "$scratch" 2>/dev/null; rm -rf "$scratch"' EXIT
export SOURCE_DATE_EPOCH=1700000000

# hello-tree: every shape a package holds, plus the ustar edges.
tree="$scratch/hello-tree"
long="$tree/$(printf 'p%.0s' $(seq 60))"
mkdir -p "$tree/bin" "$tree/share/doc" "$tree/empty" "$long"
printf '#!/bin/sh\necho hi\n' > "$tree/bin/run.sh"
chmod 0750 "$tree/bin/run.sh"                     # executable → 0755
printf 'hello\n' > "$tree/share/doc/README.md"
chmod 0600 "$tree/share/doc/README.md"            # plain → 0644
chmod 0700 "$tree/empty"                          # directory → 0755
head -c 512 /dev/zero | tr '\0' 'b' > "$tree/block.bin"   # exactly one block: no padding
: > "$tree/zero"                                  # empty file
printf 'x' > "$tree/café.txt"                     # non-ASCII name, as UTF-8
printf 'q\n' > "$long/$(printf 'q%.0s' $(seq 50)).txt"   # 126 bytes: needs the prefix field

# One line per header, read back by Python's tarfile (which verifies every
# checksum as it reads), plus the ustar magic of each header and the record end.
list() {
  python3 -I - "$1" <<'PY'
import gzip, sys, tarfile
raw = gzip.open(sys.argv[1]).read()
with tarfile.open(sys.argv[1], "r:gz") as t:
    members = t.getmembers()
    for m in members:
        kind = "d" if m.isdir() else "f"
        print(f"{kind} {m.mode:04o} {m.uid} {m.gid} '{m.uname}' '{m.gname}' {m.mtime} {m.size} {m.name}")
    bad = [m.name for m in members if raw[m.offset + 257:m.offset + 265] != b"ustar\x0000"]
print(f"ustar magic: {'all headers' if not bad else bad}")
print(f"record: {'multiple of 10240' if len(raw) % 10240 == 0 else len(raw)}")
PY
}

{
  echo "# format"
  "$epm" selftest tar "$tree" "$scratch/a.tar.gz" | sed "s#$scratch#SCRATCH#g"
  echo "exit=${PIPESTATUS[0]}"
  list "$scratch/a.tar.gz"

  echo "# bsdtar extracts the tree unchanged"
  mkdir "$scratch/x"
  bsdtar -xf "$scratch/a.tar.gz" -C "$scratch/x" && diff -r "$tree" "$scratch/x/hello-tree" && echo "extract: identical"

  echo "# deterministic"
  same() { cmp -s "$1" "$2" && echo "yes" || echo "NO"; }
  "$epm" selftest tar "$tree" "$scratch/b.tar.gz" > /dev/null
  echo "second run byte-equal: $(same "$scratch/a.tar.gz" "$scratch/b.tar.gz")"
  # The tree's own times and the umask are the machine's, not the archive's.
  find "$tree" -exec touch -t 202001020304 {} +
  ( umask 077; "$epm" selftest tar "$tree" "$scratch/c.tar.gz" > /dev/null )
  echo "after touch + umask 077 byte-equal: $(same "$scratch/a.tar.gz" "$scratch/c.tar.gz")"
  # Control: the check above can fail — a different mtime is different bytes.
  SOURCE_DATE_EPOCH=1 "$epm" selftest tar "$tree" "$scratch/d.tar.gz" > /dev/null
  echo "another mtime byte-equal: $(same "$scratch/a.tar.gz" "$scratch/d.tar.gz")"
  ( unset SOURCE_DATE_EPOCH; "$epm" selftest tar "$tree" "$scratch/e.tar.gz" > /dev/null )
  python3 -I -c 'import sys, tarfile; print("SOURCE_DATE_EPOCH unset, mtimes:", sorted({m.mtime for m in tarfile.open(sys.argv[1]).getmembers()}))' "$scratch/e.tar.gz"
  # gzip -n: FLG has no FNAME bit, and MTIME (bytes 4-7) is zero.
  python3 -I -c 'import sys; h = open(sys.argv[1], "rb").read(10); print("gzip header: flags", h[3], "mtime", int.from_bytes(h[4:8], "little"))' "$scratch/a.tar.gz"
  echo "no .tar left beside it: $([ -e "$scratch/a.tar" ] && echo NO || echo yes)"

  # Each refusal exits 1 (2 when called wrong: the word count, an archive name not
  # ending in .tar.gz, a folder that is not one, a bad SOURCE_DATE_EPOCH), names
  # the path, and leaves
  # neither the .tar.gz nor the .tar behind: every header is checked first.
  echo "# refusals"
  # A refusal is a CES report on stderr, whose location may name the
  # resolved scratch path (/private/var/… for /var/…): both become SCRATCH.
  real="$(cd "$scratch" && pwd -P)"
  refuse() {
    "$epm" selftest tar "$@" 2>&1 | sed -e "s#$real#SCRATCH#g" -e "s#$scratch#SCRATCH#g"
    local code=${PIPESTATUS[0]} left=0 f
    for f in "$scratch"/r.tar*; do [ -e "$f" ] && left=$((left + 1)); done
    echo "exit=$code left: $left"
  }
  # The long name is reported whole: a CES report is not a STATUS message, so the
  # 127-byte cut (gh #241) no longer reaches it.
  mkdir -p "$scratch/long-tree" "$scratch/fifo-tree" "$scratch/big-tree"
  : > "$scratch/long-tree/$(printf 'n%.0s' $(seq 101))"          # one name, no '/' to split at
  mkfifo "$scratch/fifo-tree/pipe"
  dd if=/dev/null of="$scratch/big-tree/huge" bs=1 seek=8589934592 2>/dev/null   # sparse, 8 GiB
  # A symlink to a directory: one out of the tree, and one back up it (a cycle).
  mkdir -p "$scratch/out-tree/sub" "$scratch/elsewhere" "$scratch/loop-tree/a"
  printf 'secret\n' > "$scratch/elsewhere/secret.txt"
  ln -s "$scratch/elsewhere" "$scratch/out-tree/sub/away"
  ln -s .. "$scratch/loop-tree/a/up"
  refuse "$scratch/out-tree" "$scratch/r.tar.gz"
  refuse "$scratch/loop-tree" "$scratch/r.tar.gz"
  refuse "$scratch/long-tree" "$scratch/r.tar.gz"
  refuse "$scratch/fifo-tree" "$scratch/r.tar.gz"
  refuse "$scratch/big-tree" "$scratch/r.tar.gz"
  refuse "$tree" "$scratch/r.tar"
  refuse "$scratch/nosuch" "$scratch/r.tar.gz"
  refuse "$tree"
  SOURCE_DATE_EPOCH=soon refuse "$tree" "$scratch/r.tar.gz"
} 2>&1 | diff -u "$here/expected.txt" - && echo "tar: all checks passed"
