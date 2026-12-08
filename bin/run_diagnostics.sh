#!/bin/sh
# run_diagnostics.sh (DEV in compiler-development/, PROD in bin/ — promote payload since 2026-10-17)
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Run the LANGUAGE DIAGNOSTICS at a given level.
#
# These answer a different question from every other harness in this folder.
# run_smokes / run_negatives / run_golden / run_compiler_battery all ask "did my
# change break the language?" — they are regression tests for compiler work and
# they are good at it. The diagnostics ask "does this build, ON THIS MACHINE,
# implement the language?" A user's Mac will not reintroduce an emitter bug; it
# will have a different clang, a different arch, a different libc.
#
# LEVELS ASCEND INTO DEPTH: level 1 is the QUICKEST, not the most thorough.
# That inverts the Trek convention, so it is said wherever levels are printed.
#
# PLURAL, deliberately: run_diagnostic_protocol.sh (singular) is the promote
# gate on the CES protocol. "A diagnostic" remains an E#### message; "the
# diagnostics" are these.
#
# TWO BINARIES AT LEVEL 1, AND BOTH MUST PASS.
#   diagnostics/            standalone, ZERO dependencies, its own counting
#   diagnostics/evtestcheck depends on evTest
# The split buys ATTRIBUTION, not exoneration. L1 reports whether the language
# works here, so it cannot route that answer through a module that might itself
# be broken — but every level above L1 runs through evTest::TestRunner, so an
# evTest failure means the whole ladder above the functional tier is
# unavailable. Either binary failing fails this script.
#
# LEVEL 2 IS diagnostics/core, ONE BINARY THROUGH evTest, RUN AFTER LEVEL 1.
# Levels are cumulative. If evtestcheck fails, level 2 is reported NOT RUN.
# --clause narrows level 2 to one part of Article I (the gate policy while a
# design is in progress). Its budget is 2 minutes, build included; overrunning
# it warns until the number is re-pinned (diagnostics-levels-2-3-design.md §4).
#
# LEVEL 3 IS diagnostics/surface, RUN AFTER LEVELS 1 AND 2: every documented
# rule, one case each (design §5; diagnostics-level3-build-plan.md). It depends
# on evTest and on surface/linkpeer, the other module its I.N cases link
# against. --clause narrows level 3 as it narrows level 2; at level 3 a clause
# only has to match a case in one of the tiers. Its budget is 5 minutes,
# build included, cumulative over levels 1-3.
#
# LEVEL 3 ALSO RUNS diagnostics/foreignmacro, a surf_ case in its own module:
# it binds `write` differently from surface, and E2097 allows one Envzn
# signature per C symbol per module (build plan §7, question 5). It is linted,
# built and run beside surface, with the same tier prefix.
#
# LEVEL 3 ALSO RUNS diagnostics/foreignscalar, for the same reason: it binds
# `poll`, `stat` and `write`'s neighbours with FOREIGN_TYPE scalars (`nfds_t`,
# `dev_t`, ...), whose width is the platform's. It is the run that proves, on
# Darwin and glibc alike, that the platform's width is the one used
# (foreign-scalar-type-design §6, L5).
#
# LEVEL 4 IS diagnostics/exhaustive, RUN AFTER LEVELS 1, 2 AND 3: the same
# rules pressed at their boundary values — the minimum of each signed width,
# the surrogate gap, the exponent past every width, the float that needs every
# digit. It depends on evTest alone. --clause narrows it as it narrows levels
# 2 and 3. It has no budget.
#
# LEVEL 5 IS diagnostics/robustness, RUN AFTER LEVELS 1, 2, 3 AND 4, like every
# level before it. Its cases run last and one at a time, so each timing is
# taken with no other level running. It MEASURES COST, NOT
# CORRECTNESS — growth ratios (time at 2n over time at n) and termination
# bounds. A green level 5 says the measured operations grow as their documented
# Cost: lines say, and nothing more. It has no budget.

set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# The lint checks every case's clause against the Constitution's headings. The
# public repo publishes it as docs/constitution.md (public-routing.tsv); this
# repo keeps it at the root as ENVZN_CONSTITUTION.md. Look in docs/ first.
CONSTITUTION="$ROOT/docs/constitution.md"
[ -f "$CONSTITUTION" ] || CONSTITUTION="$ROOT/ENVZN_CONSTITUTION.md"
LEVEL=1
BUILD_ONLY=0
COLD=0
CLAUSE=""

usage() {
    sed -n '7,67p' "$0" | sed 's/^# \{0,1\}//'
    cat <<EOF

usage: run_diagnostics.sh [--level N] [--clause I.X[.y]] [--build-only] [-h]

  --level N     which level to run, 1 to 5 (default 1). Ascending is DEEPER,
                and every level is cumulative: --level 2 runs level 1 first,
                and --level 5 runs levels 1 to 4 before level 5.
  --clause C    level 2 and up: run only the cases inside clause C (I.G,
                I.D.iv), in every tier the level reaches. Everything is still
                built; level 1 always runs whole.
  --build-only  build the binaries, run nothing.
  --cold        rebuild everything (epm --force). Use it to measure a budget:
                a warm run skips unchanged builds and times only the run.
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --level) LEVEL="${2:?--level needs a number}"; shift 2 ;;
        --level=*) LEVEL="${1#*=}"; shift ;;
        --build-only) BUILD_ONLY=1; shift ;;
        --cold) COLD=1; shift ;;
        --clause) CLAUSE="${2:?--clause needs a clause, e.g. I.G}"; shift 2 ;;
        --clause=*) CLAUSE="${1#*=}"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "run_diagnostics.sh: unknown argument $1" >&2; exit 2 ;;
    esac
done

case "$LEVEL" in
    ''|*[!0-9]*) echo "run_diagnostics.sh: --level takes a number, got '$LEVEL'" >&2; exit 2 ;;
esac

# epm, not evc. A module is built by the package manager; a direct evc call is
# for inspection only, and evc emits C++ without compiling or linking it.
EPM="$ROOT/bin/epm"
[ -x "$EPM" ] || EPM="$ROOT/epm/build/epm"
[ -x "$EPM" ] || {
    echo "run_diagnostics.sh: no epm found — run 'make bootstrap' first" >&2
    exit 1
}

# The compiler under test follows this script's own location, like run_smokes.sh:
# compiler-development/ builds with the DEV compiler, bin/ with PROD. Before it
# rode the promote payload this script lived only in bin/ and left the choice to
# epm, which is PROD.
case "$(cd "$(dirname "$0")" && pwd)" in
    */compiler-development) EV_COMPILER="$ROOT/compiler-development/evc" ;;
    *)                      EV_COMPILER="$ROOT/bin/evc" ;;
esac
export EV_COMPILER

# build <module-dir> <binary-path> <label>
build() {
    _dir="$1"; _bin="$2"; _label="$3"
    [ -d "$_dir" ] || { echo "  MISSING  $_label ($_dir)" >&2; return 1; }
    _force=""
    [ "$COLD" -eq 1 ] && _force="--force"
    # shellcheck disable=SC2086  # _force is empty or one word
    if ! "$EPM" build $_force "$_dir" >/tmp/evdiag.$$ 2>&1; then
        echo "  BUILD FAILED  $_label" >&2
        sed 's/^/    /' /tmp/evdiag.$$ >&2
        rm -f /tmp/evdiag.$$
        return 1
    fi
    rm -f /tmp/evdiag.$$
    [ -x "$_bin" ] || { echo "  NO BINARY  $_label ($_bin)" >&2; return 1; }
    return 0
}

# ── the corpus lint ──────────────────────────────────────────────────────────
# THE THREE AUTHORING RULES, given a mechanism. A rule with no mechanism erodes,
# and this corpus has a second consumer years out (the self-hosted compiler), so
# the seam has to be held by something that fails rather than by memory:
#   1. no reading emitted C++  — no --emit-only, no _ev_ internals, no golden
#   2. assert only observable behaviour
#   3. never assert on diagnostic TEXT — whether a program is REJECTED is a
#      language property; the MESSAGE is implementation detail
#
# COMMENTS ARE STRIPPED FIRST, and that is not a nicety: the suite's own header
# explains these rules BY NAMING THEM ("no --emit-only, no grepping _ev_*"), so
# a naive grep flags the very documentation that teaches the rule. The lint must
# read code, not prose. (Line comments only — the corpus uses no block comments;
# a /* */ form would need a real stripper.)
corpus_lint() {
    _bad=0
    # find -> a FILE, then read from it. Piping find into `while` would put the
    # loop in a subshell and `_bad` would come back 0 from every run — a check
    # that passes by losing its own tally. Same trap install.sh hit in Stage 2.
    _list="${TMPDIR:-/tmp}/evdiaglint.$$"
    find "$ROOT/diagnostics" -name '*.ev' > "$_list" 2>/dev/null || true
    while IFS= read -r _f; do
        [ -n "$_f" ] || continue
        _code=$(sed -e 's|//.*$||' "$_f")
        _hit=$(printf '%s\n' "$_code" | grep -n -e '--emit-only' -e '_ev_' -e 'golden/' || true)
        [ -n "$_hit" ] && {
            echo "  LINT  $_f reaches into compiler internals:" >&2
            printf '%s\n' "$_hit" | sed 's/^/        /' >&2
            _bad=1
        }
        _hit=$(printf '%s\n' "$_code" | grep -nE '"[^"]*E[0-9]{4}' || true)
        [ -n "$_hit" ] && {
            echo "  LINT  $_f asserts on diagnostic TEXT:" >&2
            printf '%s\n' "$_hit" | sed 's/^/        /' >&2
            _bad=1
        }
    done < "$_list"
    rm -f "$_list"
    return "$_bad"
}

# ── the driver lint + clause check ──────────────────────────────────────────
# A case is a method named <tier>_<clause>_<name> (func_I_M_i_pipeXor), and the
# driver calls it by name: Envzn cannot list a class's methods, so a case nobody
# calls never runs while the suite reports green. For one tier module this
# checks, before anything is built (diagnostics-levels-2-3-design.md §3):
#   - every METHOD <tier>_… in the module is called exactly once from the driver,
#     and the driver calls no <tier>_… method that is not declared;
#   - no method in the module carries ANOTHER tier's prefix;
#   - the clause in each name is a real Section (I.X) or Part (I.X.y) heading of
#     ENVZN_CONSTITUTION.md. Sub-letters such as (h) are not part of a name.
# Comments are stripped first, for the same reason as in corpus_lint.
#
# driver_lint <module-src-dir> <tier-prefix> <driver-file>
driver_lint() {
    python3 - "$CONSTITUTION" "$1" "$2" "$3" <<'PY'
import os, re, sys

const, srcdir, tier, driver = sys.argv[1:5]
TIERS = ("func", "core", "surf", "exh", "rob")

known = set()
with open(const, encoding="utf-8") as fh:
    for line in fh:
        m = re.match(r"## Section (I\.[A-Z])\b", line) or re.match(r"### Part (I\.[A-Z]\.[ivx]+)\b", line)
        if m:
            known.add(m.group(1))

def code(path):
    with open(path, encoding="utf-8") as fh:
        return [re.sub(r"//.*$", "", l) for l in fh.read().splitlines()]

name_re = re.compile(r"\b((?:%s)_[A-Za-z0-9_]+)\b" % "|".join(TIERS))
decl_re = re.compile(r"\bMETHOD\s+((?:%s)_[A-Za-z0-9_]+)\s*\(" % "|".join(TIERS))
# <tier>_I_<X>[_<roman>]_<name>; a roman part is only a part when another _ follows.
clause_re = re.compile(r"^(?:%s)_I_([A-Z])(?:_([ivx]+)(?=_))?_([A-Za-z0-9]\w*)$" % "|".join(TIERS))

bad = []
declared = {}
for dirpath, dirs, files in os.walk(srcdir):
    dirs[:] = [d for d in dirs if d != "build"]
    for f in sorted(files):
        if not f.endswith(".ev"):
            continue
        p = os.path.join(dirpath, f)
        for n, line in enumerate(code(p), 1):
            for m in decl_re.finditer(line):
                declared.setdefault(m.group(1), []).append("%s:%d" % (os.path.relpath(p), n))

calls = {}
for n, line in enumerate(code(driver), 1):
    for m in name_re.finditer(line):
        if re.search(r"\bMETHOD\s+$", line[: m.start()]):
            continue  # the declaration itself
        if line[m.end():].lstrip().startswith("("):
            calls[m.group(1)] = calls.get(m.group(1), 0) + 1

for name, where in sorted(declared.items()):
    if not name.startswith(tier + "_"):
        bad.append("%s: %s carries the wrong tier prefix (this module is %s_)" % (where[0], name, tier))
        continue
    if len(where) > 1:
        bad.append("%s is declared %d times: %s" % (name, len(where), ", ".join(where)))
    c = calls.get(name, 0)
    if c != 1:
        bad.append("%s: %s is called %d times from %s (must be exactly once)"
                   % (where[0], name, c, os.path.relpath(driver)))
    m = clause_re.match(name)
    if not m:
        bad.append("%s: %s is not <tier>_<clause>_<name>" % (where[0], name))
    else:
        clause = "I." + m.group(1) + ("." + m.group(2) if m.group(2) else "")
        if clause not in known:
            bad.append("%s: %s names %s, which is not a heading of the Constitution"
                       % (where[0], name, clause))
for name in sorted(calls):
    if name not in declared:
        bad.append("%s calls %s, which no file in the module declares" % (os.path.relpath(driver), name))

for b in bad:
    print("  LINT  " + b, file=sys.stderr)
cases = sum(1 for n in declared if n.startswith(tier + "_"))
if not bad:
    print("   %d %s_ cases, each called once, each clause a real heading" % (cases, tier))
sys.exit(1 if bad else 0)
PY
}

case "$CLAUSE" in
    ''|I.[A-Z]|I.[A-Z].*) ;;
    *) echo "run_diagnostics.sh: --clause takes an Article I clause such as I.G or I.D.iv, got '$CLAUSE'" >&2; exit 2 ;;
esac

if [ "$LEVEL" -lt 1 ] || [ "$LEVEL" -gt 5 ]; then
    # Say so rather than exiting 0. A level that silently passes because it does
    # not exist is worse than no level: it reports health it never measured.
    echo "run_diagnostics.sh: there is no level $LEVEL."
    echo "  Levels 1 (functional), 2 (core), 3 (surface), 4 (exhaustive) and"
    echo "  5 (robustness) are implemented."
    echo "  The tier map is in docs/specifications-drafted/diagnostics-levels-2-3-design.md."
    exit 2
fi
# Every level runs the levels below it first, so the level asked for is the
# highest one this run reaches.
CUM=$LEVEL
if [ -n "$CLAUSE" ] && [ "$LEVEL" -lt 2 ]; then
    echo "run_diagnostics.sh: --clause filters level 2 and up; level 1 always runs whole." >&2
    exit 2
fi

L1_DIR="$ROOT/diagnostics"
L1_BIN="$L1_DIR/build/diagnostics"
EV_DIR="$ROOT/diagnostics/evtestcheck"
EV_BIN="$EV_DIR/build/evtestcheck"
CORE_DIR="$ROOT/diagnostics/core"
CORE_BIN="$CORE_DIR/build/core"
SURF_DIR="$ROOT/diagnostics/surface"
SURF_BIN="$SURF_DIR/build/surface"
FM_DIR="$ROOT/diagnostics/foreignmacro"
FM_BIN="$FM_DIR/build/foreignmacro"
FS_DIR="$ROOT/diagnostics/foreignscalar"
FS_BIN="$FS_DIR/build/foreignscalar"
EXH_DIR="$ROOT/diagnostics/exhaustive"
EXH_BIN="$EXH_DIR/build/exhaustive"
ROB_DIR="$ROOT/diagnostics/robustness"
ROB_BIN="$ROB_DIR/build/robustness"
# Level 2's budget, build included (design §4). Overrunning it is a WARNING
# until the number is re-pinned from measurement, not a failure.
L2_BUDGET=120
# Level 3's, cumulative over levels 1-3 (design §5, decision 4). Same rule.
L3_BUDGET=300
# Levels 4 and 5 have none: BUDGET=0 means no budget line is printed.
case "$LEVEL" in
    2) BUDGET=$L2_BUDGET ;;
    3) BUDGET=$L3_BUDGET ;;
    *) BUDGET=0 ;;
esac

case "$LEVEL" in
    1) echo "== Envzn language diagnostics — level 1 (functional) ==" ;;
    2) echo "== Envzn language diagnostics — level 2 (core), with level 1 first ==" ;;
    3) echo "== Envzn language diagnostics — level 3 (surface), with levels 1 and 2 first ==" ;;
    4) echo "== Envzn language diagnostics — level 4 (exhaustive), with levels 1-3 first ==" ;;
    5) echo "== Envzn language diagnostics — level 5 (robustness), with levels 1-4 first ==" ;;
esac
echo "   ascending levels go deeper; level 1 is the quickest"
[ -n "$CLAUSE" ] && echo "   levels 2 and up restricted to clause $CLAUSE"
echo

START=$(date +%s)

echo "-- corpus lint --"
if corpus_lint; then
    echo "   the three authoring rules hold"
else
    echo
    echo "RESULT: the corpus violates its own rules — nothing was run." >&2
    exit 1
fi
if [ ! -f "$CONSTITUTION" ]; then
    echo
    echo "RESULT: no Constitution at $ROOT/docs/constitution.md or $ROOT/ENVZN_CONSTITUTION.md," >&2
    echo "        so no case's clause can be checked — nothing was run." >&2
    exit 1
fi
if ! driver_lint "$L1_DIR/src" func "$L1_DIR/src/Main.ev"; then
    echo
    echo "RESULT: a level 1 case is unnamed, uncalled or mis-cited — nothing was run." >&2
    exit 1
fi
if [ "$CUM" -ge 2 ] && ! driver_lint "$CORE_DIR/src" core "$CORE_DIR/src/Main.ev"; then
    echo
    echo "RESULT: a level 2 case is unnamed, uncalled or mis-cited — nothing was run." >&2
    exit 1
fi
if [ "$CUM" -ge 3 ] && { ! driver_lint "$SURF_DIR/src" surf "$SURF_DIR/src/Main.ev" ||
                            ! driver_lint "$FM_DIR/src" surf "$FM_DIR/src/Main.ev" ||
                            ! driver_lint "$FS_DIR/src" surf "$FS_DIR/src/Main.ev"; }; then
    echo
    echo "RESULT: a level 3 case is unnamed, uncalled or mis-cited — nothing was run." >&2
    exit 1
fi
if [ "$CUM" -ge 4 ] && ! driver_lint "$EXH_DIR/src" exh "$EXH_DIR/src/Main.ev"; then
    echo
    echo "RESULT: a level 4 case is unnamed, uncalled or mis-cited — nothing was run." >&2
    exit 1
fi
if [ "$LEVEL" -eq 5 ] && ! driver_lint "$ROB_DIR/src" rob "$ROB_DIR/src/Main.ev"; then
    echo
    echo "RESULT: a level 5 case is unnamed, uncalled or mis-cited — nothing was run." >&2
    exit 1
fi
echo

echo "-- building --"
rc=0
build "$L1_DIR" "$L1_BIN" "diagnostics (standalone)"    || rc=1
build "$EV_DIR"  "$EV_BIN" "evtestcheck (needs evTest)" || rc=1
L1_BUILT=$(date +%s)
if [ "$CUM" -ge 2 ]; then
    build "$CORE_DIR" "$CORE_BIN" "core (level 2)" || rc=1
fi
L2_BUILT=$(date +%s)
if [ "$CUM" -ge 3 ]; then
    build "$SURF_DIR" "$SURF_BIN" "surface (level 3, with linkpeer)" || rc=1
    build "$FM_DIR" "$FM_BIN" "foreignmacro (level 3, its own write binding)" || rc=1
    build "$FS_DIR" "$FS_BIN" "foreignscalar (level 3, C typedefs as wide as the platform)" || rc=1
fi
L3_BUILT=$(date +%s)
if [ "$CUM" -ge 4 ]; then
    build "$EXH_DIR" "$EXH_BIN" "exhaustive (level 4)" || rc=1
fi
L4_BUILT=$(date +%s)
if [ "$LEVEL" -eq 5 ]; then
    build "$ROB_DIR" "$ROB_BIN" "robustness (level 5)" || rc=1
fi
BUILT=$(date +%s)
[ "$rc" -eq 0 ] || { echo; echo "RESULT: FAILED to build — nothing was run." >&2; exit 1; }
echo "   level 1 built in $(( L1_BUILT - START ))s"
[ "$CUM" -ge 2 ] && echo "   level 2 built in $(( L2_BUILT - L1_BUILT ))s"
[ "$CUM" -ge 3 ] && echo "   level 3 built in $(( L3_BUILT - L2_BUILT ))s"
[ "$CUM" -ge 4 ] && echo "   level 4 built in $(( L4_BUILT - L3_BUILT ))s"
[ "$LEVEL" -eq 5 ] && echo "   level 5 built in $(( BUILT - L4_BUILT ))s"
echo

if [ "$BUILD_ONLY" -eq 1 ]; then
    echo "RESULT: built, not run (--build-only)."
    exit 0
fi

l1rc=0
echo "-- diagnostics (the language) --"
"$L1_BIN" || l1rc=1
echo
evrc=0
echo "-- evtestcheck (the test substrate) --"
"$EV_BIN" || evrc=1
[ "$l1rc" -eq 0 ] && [ "$evrc" -eq 0 ] || rc=1

# Level 1 failing is the moment the C floor under the language is suspect, so
# the substrate's own oracles run then, reported under their own heading
# (design decision 6). They are hand-written C, built here by clang alone.
if [ "$l1rc" -ne 0 ]; then
    echo
    echo "-- substrate: the kernel's C floor (kernel/tests/native_tests) --"
    if sh "$ROOT/kernel/tests/native_tests/run.sh"; then
        echo "   the C floor passes its oracles: the fault is above it"
    else
        echo "   the C floor FAILS its oracles: fix that first" >&2
    fi
fi

# run_tier <binary> <tier> <heading> — run one evTest tier, print its checks,
# and list the failing ones by section. Sets _tier_rc (0 = passed) and
# _tier_empty (1 = a --clause filter matched no case in this tier).
run_tier() {
    _tier_rc=0; _tier_empty=0
    echo
    echo "-- $2 ($3) --"
    _out="${TMPDIR:-/tmp}/evdiag$2.$$"
    if [ -n "$CLAUSE" ]; then
        "$1" "$CLAUSE" > "$_out" 2>&1 || _tier_rc=1
    else
        "$1" > "$_out" 2>&1 || _tier_rc=1
    fi
    cat "$_out"
    if grep -q '^=== 0 passed, 0 failed (total 0) ===$' "$_out"; then
        _tier_empty=1
        echo "   no $2 case is inside clause '$CLAUSE'"
    elif [ "$_tier_rc" -ne 0 ]; then
        echo
        echo "   failing checks, by section:" >&2
        awk '/^--- .* ---$/ { sec = $0; shown = 0; next }
             /^  FAIL / { if (!shown) { print "     " sec; shown = 1 } print "       " substr($0, 3) }' "$_out" >&2
    fi
    rm -f "$_out"
}

l2rc=0
l3rc=0
l4rc=0
l5rc=0
if [ "$LEVEL" -ge 2 ]; then
    if [ "$evrc" -ne 0 ]; then
        # The parent's rule: every level above 1 runs through evTest, so a
        # dishonest runner makes the whole ladder above level 1 unavailable.
        echo
        echo "-- levels 2 and up: NOT RUN --" >&2
        echo "   evtestcheck failed, and every level above 1 reports through evTest." >&2
        echo "   No level above 1 can run until it passes." >&2
        [ "$CUM" -ge 2 ] && l2rc=1
        [ "$CUM" -ge 3 ] && l3rc=1
        [ "$CUM" -ge 4 ] && l4rc=1
        [ "$LEVEL" -eq 5 ] && l5rc=1
    else
        # empty stays 1 only while every tier run so far matched no case.
        empty=1
        if [ "$CUM" -ge 2 ]; then
            run_tier "$CORE_BIN" core "level 2: the semantics a program leans on daily"
            l2rc=$_tier_rc; empty=$_tier_empty
        fi
        if [ "$CUM" -ge 3 ]; then
            run_tier "$SURF_BIN" surface "level 3: every documented rule, one case each"
            l3rc=$_tier_rc; empty=$(( empty * _tier_empty ))
            run_tier "$FM_BIN" foreignmacro "level 3: the case that binds write its own way"
            [ "$_tier_rc" -eq 0 ] || l3rc=1
            empty=$(( empty * _tier_empty ))
            run_tier "$FS_BIN" foreignscalar "level 3: C typedefs as wide as the platform says"
            [ "$_tier_rc" -eq 0 ] || l3rc=1
            empty=$(( empty * _tier_empty ))
        fi
        if [ "$CUM" -ge 4 ]; then
            run_tier "$EXH_BIN" exhaustive "level 4: the rules at their boundary values"
            l4rc=$_tier_rc; empty=$(( empty * _tier_empty ))
        fi
        if [ "$LEVEL" -eq 5 ]; then
            run_tier "$ROB_BIN" robustness "level 5: growth and termination — cost, not correctness"
            l5rc=$_tier_rc; empty=$(( empty * _tier_empty ))
        fi
        # A filter that matched nothing measured nothing; never call it a pass.
        # From level 3 up the clause has to match in one of the tiers the run reached.
        if [ "$empty" -eq 1 ]; then
            echo "   no case at level $LEVEL or below is inside clause '$CLAUSE'" >&2
            l2rc=1
        fi
    fi
    [ "$l2rc" -eq 0 ] || rc=1
    [ "$l3rc" -eq 0 ] || rc=1
    [ "$l4rc" -eq 0 ] || rc=1
    [ "$l5rc" -eq 0 ] || rc=1
fi

ELAPSED=$(( $(date +%s) - START ))
echo
if [ "$rc" -eq 0 ]; then
    echo "RESULT: level $LEVEL PASSED in ${ELAPSED}s."
    if [ "$LEVEL" -eq 5 ]; then
        echo "  The measured operations grow as their documented Cost: lines say, and the"
        echo "  inputs that could run away finish${CLAUSE:+ (clause $CLAUSE only)}. This measured COST, not correctness."
    elif [ "$LEVEL" -ge 4 ]; then
        echo "  The rules this suite covers hold at their boundary values here${CLAUSE:+ (clause $CLAUSE only)}."
    elif [ "$LEVEL" -ge 3 ]; then
        echo "  Every documented rule this suite covers holds here${CLAUSE:+ (clause $CLAUSE only)}."
    elif [ "$LEVEL" -ge 2 ]; then
        echo "  The semantics a program leans on daily hold here${CLAUSE:+ (clause $CLAUSE only)}."
    else
        echo "  This says the language runs on this machine and its load-bearing"
        echo "  surface behaves as the constitution says."
    fi
    echo "  It does NOT say the compiler is correct or the standard library is complete."
else
    echo "RESULT: level $LEVEL FAILED in ${ELAPSED}s." >&2
    [ "$l1rc" -eq 0 ] || echo "  level 1 failed: an installation problem, not a style issue." >&2
    [ "$evrc" -eq 0 ] || echo "  evtestcheck failed: the test substrate is not honest." >&2
    [ "$l2rc" -eq 0 ] || echo "  level 2 failed: see the checks above." >&2
    [ "$l3rc" -eq 0 ] || echo "  level 3 failed: see the checks above." >&2
    [ "$l4rc" -eq 0 ] || echo "  level 4 failed: see the checks above." >&2
    [ "$l5rc" -eq 0 ] || echo "  level 5 failed: see the timings above." >&2
fi
# Levels 4 and 5 carry no budget (BUDGET=0), so they print no budget line.
if [ "$BUDGET" -gt 0 ]; then
    if [ "$ELAPSED" -le "$BUDGET" ]; then
        if [ "$COLD" -eq 1 ]; then
            echo "  budget: ${ELAPSED}s of ${BUDGET}s, cold build included."
        else
            echo "  budget: ${ELAPSED}s of ${BUDGET}s. A warm run: unchanged builds were"
            echo "  skipped, so this is not the budget measure. --cold measures it."
        fi
    else
        echo "  WARNING: ${ELAPSED}s is over level $LEVEL's ${BUDGET}s budget (build included)." >&2
        echo "  Not a failure until the budget is re-pinned; say so in the design (§4 for level 2, §5 for level 3)." >&2
    fi
fi
exit "$rc"
