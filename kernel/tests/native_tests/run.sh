#!/bin/sh
# run.sh — the retired C-oracle runner (DEAD-CANDIDATE; see below).
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# DEAD-CANDIDATE 2026-10-28 — replaced by native_suite.py (launched by ../run_native_suite.sh), which
# runs every oracle below as a suite.tsv row under production's llvm@22 in both profiles. This script
# called a bare `clang` (Apple's), which is why #464 stayed invisible. Deleted in a later commit once
# the runner has run green; kept readable until then.
exit 0
# # run.sh — build + run the C oracles with the kernel's own driver and flags
# # (clang -std=c11, `_BASE_CFLAGS` in module_driver.py), matching how these units
# # compile in production.
# #
# # The Data Science Group, LLC (c) 2026
# # Designed and Authored by Brian Haughton
# # SPDX-License-Identifier: MIT
# #
# # `-fwrapv` REMOVED 2026-08-26. It was here to mirror a flag production once had;
# # Bug #290 dropped it from the build (the overflow-PANIC default of I.F.ii(a.iii)
# # replaced it), so passing it here made the oracles test a configuration that no
# # longer ships — signed overflow defined for them and undefined for the code under
# # test, which is the one dimension these oracles exist to check. The hand-written
# # units now carry explicit checks (`EV_ckarith_native.h`) and rely on no flag. This is a C oracle, so it must take the C
# # reading — building it as C++ silently diverges on sizeof('a'), implicit
# # void*->T* conversion, and tentative definitions, which is exactly what commit
# # 47ab8556 split the two languages apart to stop. Exits non-zero on any failed
# # check. Lives in native_tests/ (NOT the native glob dir), so its main() never
# # links into libENVZN.
# set -e
# DIR="$(cd "$(dirname "$0")" && pwd)"
# # The kernel re-layout moved this from envznKernel/native_tests/ to
# # kernel/tests/native_tests/, so `..` is now tests/ rather than the kernel root
# # — hence the extra level. The substrate it oracles is hand-written C, so it
# # comes from native/; nothing here needs build/.
# KERNEL="$DIR/../.."
# NATIVE="$KERNEL/native"
#
# clang -std=c11 -Wall -Wextra -I"$NATIVE" \
#     "$DIR/bufOracle.c" "$NATIVE/EV_buf.c" "$NATIVE/EV_memory.c" \
#     -o "$DIR/bufOracle"
#
# "$DIR/bufOracle"
#
# # arrOracle — the LLVM ARRAY SUBSTRATE (EV_arr.c over the EV_buf floor). Same C11
# # reading, same reason: it is C, so it must be built as C. Pins the I.J.i(g)
# # capacity schedule, the two reservation contracts, the saturating bump of gh
# # #243, and that the ceiling is on BYTES — a slot ceiling is not a bound at int64
# # widths, because `capacity * esz` overflows before the slot count does.
# clang -std=c11 -Wall -Wextra -I"$NATIVE" \
#     "$DIR/arrOracle.c" "$NATIVE/EV_arr.c" "$NATIVE/EV_buf.c" "$NATIVE/EV_memory.c" \
#     -o "$DIR/arrOracle"
#
# "$DIR/arrOracle"
#
# # SANITIZED PASS — ASan + UBSan over the same oracle.
# #
# # Not belt-and-braces: it is the only thing that can see a whole CLASS of defect
# # the assertions structurally cannot. A `memcpy` where `memmove` is required is
# # UNDEFINED, not WRONG — for dst < src most implementations copy forward and
# # produce exactly the right bytes, so no assertion can distinguish it. Mutation
# # testing on 2026-08-26 confirmed it: three of four bulk-operation mutants died to
# # assertions and the memmove->memcpy mutant SURVIVED, then died here immediately
# # with `memcpy-param-overlap`.
# clang -std=c11 -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -I"$NATIVE" \
#     "$DIR/arrOracle.c" "$NATIVE/EV_arr.c" "$NATIVE/EV_buf.c" "$NATIVE/EV_memory.c" \
#     -o "$DIR/arrOracle.san"
#
# ASAN_OPTIONS=detect_leaks=0 "$DIR/arrOracle.san" >/dev/null || {
#     echo "arrOracle: FAILED under ASan+UBSan (the plain run passed — a UB-class defect)" >&2
#     exit 1
# }
# echo "arrOracle: PASS (sanitized)"
#
# # growthOracle — the growth SCHEDULE, as arithmetic (gh #243). C++, not C: the
# # helpers live in EV_value_array.hpp. Arithmetic-only on purpose — reaching the
# # non-terminating loop through a real array needs ~1.6 GB of values or ~28M
# # handles, which is why every existing gate was blind to it.
# clang++ -std=c++20 -O2 -Wall -Wextra -I"$NATIVE" \
#     "$DIR/growthOracle.cpp" \
#     -o "$DIR/growthOracle"
# "$DIR/growthOracle"
#
# # sharedHandleOracle — the INTRUSIVE `_ev_shared<T>` (shared-arc-design.md): one
# # word, the strong count at `obj − 8`, allocation and free at `obj − 8`. Only
# # sanitized: a wrong free address or a double free is invisible to an assertion.
# # Needs a built kernel (`make kernel`): it includes ENVZN.hpp, which pulls build/.
# # build/ is -isystem: those are EMITTED headers, and -Wall over the whole kernel
# # buried this oracle under 66 warnings about code it does not test. -Wall still
# # covers the oracle and the hand-written native/ headers — EV_handles.hpp included.
# clang++ -std=c++20 -fsanitize=address,undefined -fno-omit-frame-pointer -Wall \
#     -I"$NATIVE" -isystem "$KERNEL/build" "$DIR/sharedHandleOracle.cpp" -o "$DIR/sharedHandleOracle.san"
# ASAN_OPTIONS=detect_leaks=0 "$DIR/sharedHandleOracle.san"
#
# # NOTE: the instantiation gate that lived here targeted the emitted
# # `_RawBuffer<T,N>` template. That template is gone — `RawBuffer[T]` is a fiction
# # that lowers to the veneer's own synthesized fields — so there is no longer a
# # template to instantiate. The gate returns once the emitter synthesizes those
# # fields, aimed at the EMITTED VENEER (the thing that will then exist), which is
# # where the "an uninstantiated template is never type-checked" hole actually
# # reopens.
#
# # intsignOracle — the MIXED-SIGN integer floor (EV_intsign_native.c). C, so it is
# # built as C, like bufOracle and arrOracle. It pins the two rulings of 2026-09-19:
# # a comparison across the sign boundary answers correctly rather than C's way (C
# # converts the signed operand to unsigned, so a negative value becomes enormous and
# # the comparison silently INVERTS — `int32 -1 < uint32 1` is false in C), and mixed
# # sign `+ - *` computes in a type wide enough to be exact and then range-checks into
# # the destination.
# #
# # Why it is exhaustive rather than a handful of cases: the defect class here is an
# # off-by-one at a sign boundary, and the mutation testing behind this oracle found
# # one that fails only 44 times out of 764 million — reachable only from the boundary
# # sets. It also found that the comparison's first and third steps are JOINTLY, not
# # individually, load-bearing: at 128-bit width each is individually redundant, and
# # deleting either alone still passes, while deleting BOTH restores C's original
# # defect at 128 bits. That is exactly how the bug would come back, as two
# # locally-harmless-looking simplifications landing separately — so the oracle has to
# # be wide enough to catch the pair.
# #
# # 764,356,007 cases in ~1.4s at -O2, so there is no fast tier to fall out of date.
# clang -std=c11 -O2 -Wall -Wextra -I"$NATIVE" \
#     "$DIR/intsignOracle.c" "$NATIVE/EV_intsign_native.c" \
#     -o "$DIR/intsignOracle"
# "$DIR/intsignOracle"
#
# # memoryOracle — the runtime's one allocator (EV_memory.c), built TWICE because
# # out of memory is a BUILD-time choice: the abort build (the default, what every
# # C++-backend kernel links) writes one line and aborts; the raise build
# # (-DEV_OOM_RAISE, the LLVM kernel) raises ENVZN:OutOfMemoryError through
# # EV_personality.c. An uncaught raise prints the same line the abort path writes,
# # so the oracle's expectations are identical for both — which is the point.
# clang -std=c11 -Wall -Wextra -I"$NATIVE" \
#     "$DIR/memoryOracle.c" "$NATIVE/EV_memory.c" \
#     -o "$DIR/memoryOracle"
# "$DIR/memoryOracle"
#
# clang -std=c11 -Wall -Wextra -DEV_OOM_RAISE -I"$NATIVE" \
#     "$DIR/memoryOracle.c" "$NATIVE/EV_memory.c" "$NATIVE/EV_personality.c" \
#     -o "$DIR/memoryOracle.raise"
# "$DIR/memoryOracle.raise"
#
# # The abort path is ALLOCATION-FREE: the one thing it knows is that memory ran
# # out, so it reports through write(2) and never through stdio, which may
# # allocate. An assertion cannot see that; the object's undefined symbols can.
# clang -std=c11 -c -I"$NATIVE" "$NATIVE/EV_memory.c" -o "$DIR/EV_memory.abort.o"
# if nm -u "$DIR/EV_memory.abort.o" | grep -Eq 'printf|puts|fwrite|fput|stdio|__stderrp|stderr'; then
#     echo "memory: the abort path calls stdio" >&2
#     exit 1
# fi
# echo "memory: abort path is write(2)-only"
#
# # panicsOracle — the four LLVM-side math panics (EV_checks_native.c) and the
# # out-of-memory raise (EV_personality.c): each, uncaught, dies by SIGABRT with
# # exactly its error type and ruled message on stderr.
# clang -std=c11 -Wall -Wextra -I"$NATIVE" \
#     "$DIR/panicsOracle.c" "$NATIVE/EV_checks_native.c" "$NATIVE/EV_personality.c" "$NATIVE/EV_memory.c" \
#     -o "$DIR/panicsOracle"
# "$DIR/panicsOracle"
#
# # stackOracle — M5.D, the stack-exhaustion runtime (EV_stack_checker.c). The
# # overflow and memory-fault paths end the process, so they run in forked
# # children and the parent reads each child's stderr and exit. The ASan build
# # proves the handler stands aside when a sanitizer runtime is present.
# clang -std=c11 -Wall -Wextra -pthread -I"$NATIVE" "$DIR/stackOracle.c" "$NATIVE/EV_stack_checker.c" "$NATIVE/EV_memory.c" -o "$DIR/stackOracle"
# "$DIR/stackOracle"
# clang -std=c11 -Wall -Wextra -pthread -fsanitize=address -fno-omit-frame-pointer -DEV_ORACLE_ASAN -I"$NATIVE" "$DIR/stackOracle.c" "$NATIVE/EV_stack_checker.c" "$NATIVE/EV_memory.c" -o "$DIR/stackOracle.san"
# ASAN_OPTIONS=detect_leaks=0 "$DIR/stackOracle.san"
