/* personalityOracle.c — the C oracle for the Envzn EH substrate (EV_personality.c).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Built as C11 with the kernel's own flags, exactly like arrOracle.c and
 * bufOracle.c. Exits non-zero on any failed check.
 *
 * WHAT THIS LAYER CAN SEE, AND WHAT IT CANNOT. Everything here is reachable
 * WITHOUT unwinding: descriptor matching, the two variable-length decoders the
 * LSDA reader is made of, the exception object's ABI-fixed layout, and the two
 * guards that must fire before the routine touches anything. The actual
 * two-phase behaviour needs real frames with real LSDA, which C cannot write —
 * that is `ehProbe.ll` plus `ehDriver.c`, the second layer.
 *
 * WRITTEN BEFORE `EV_personality.c` EXISTS, deliberately: this file IS the
 * contract for the surface of `../../native/EV_personality.h`, and it fails to
 * compile until that header exists. Design: `docs/specifications-drafted/
 * try-panic-recover-design.md` §5.2-§5.5a.
 *
 * WHAT IT PINS, and why each one is here rather than assumed:
 *   1. identity is by CONTENT, never by address (§5.2) — the whole reason the
 *      descriptor carries a hash and a name instead of being compared as a
 *      pointer. A cross-image catch is the case that fails silently otherwise.
 *   2. a hash hit with a DIFFERENT name is not a match. Without the strcmp
 *      confirmation a collision would fire the wrong handler, which is worse
 *      than missing one.
 *   3. the parent chain is walked, and it terminates at the root
 *   4. the decoders agree with the DWARF encoding on the values that actually
 *      appear in an LSDA — multi-byte, and the negative sleb128 that a call-site
 *      table's action offsets use
 *   5. the header is FIRST in EvPanic (the ABI requires it; a member
 *      reordering is silent until the unwinder writes through the pointer)
 *   6. the two early guards — a version that is not 1, and a null pointer to
 *      ev_end_recover — return rather than dereference
 */
#include "../../native/EV_personality.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int failures = 0;

static void check(int cond, const char *what)
{
    if (!cond) {
        printf("  FAIL  %s\n", what);
        failures++;
    }
}

/* ── the descriptors, built the way an emitted module builds them ──────────
 *
 * `name_hash` is computed rather than written down: the hash function is the
 * implementation's, and a test that hardcoded digests would pin the choice of
 * function instead of the property under test.
 */
static EvType t_error;
static EvType t_math;      /* parent: Error */
static EvType t_index;     /* parent: Error */
static EvType t_overflow;  /* parent: MathError — two levels from the root  */

/* A SECOND COPY of MathError, as a different image would define it: same name,
 * same content, different address. This is check 1. */
static EvType t_math_copy;

/* Same hash as MathError, different name — check 2. Built by hand rather than
 * by hashing, because a real collision cannot be conjured on demand. */
static EvType t_collider;

static void build_types(void)
{
    t_error = (EvType){ev_type_hash("ENVZN:Error"), "ENVZN:Error", NULL};
    t_math = (EvType){ev_type_hash("ENVZN:MathError"), "ENVZN:MathError", &t_error};
    t_index = (EvType){ev_type_hash("ENVZN:IndexOutOfBoundsError"),
                       "ENVZN:IndexOutOfBoundsError", &t_error};
    t_overflow = (EvType){ev_type_hash("ENVZN:OverflowError"), "ENVZN:OverflowError", &t_math};
    t_math_copy = (EvType){ev_type_hash("ENVZN:MathError"), "ENVZN:MathError", &t_error};
    t_collider = (EvType){t_math.name_hash, "ENVZN:NotMathError", &t_error};
}

static void test_hash(void)
{
    check(ev_type_hash("ENVZN:MathError") == ev_type_hash("ENVZN:MathError"),
          "hash is deterministic");
    check(ev_type_hash("ENVZN:MathError") != ev_type_hash("ENVZN:IndexOutOfBoundsError"),
          "distinct names hash apart");
    check(ev_type_hash("") == ev_type_hash(""), "the empty name is hashable");

    /* The checks above hold for ANY consistent hash, so they cannot tell FNV-1a
     * from a near miss: the basis once lost its last digit and every one of them
     * still passed. These are the published FNV-1a 64 vectors, an INDEPENDENT
     * reference the function cannot drift together with. */
    check(ev_type_hash("") == 0xcbf29ce484222325ULL,
          "FNV-1a 64 of \"\" is the offset basis 0xcbf29ce484222325");
    check(ev_type_hash("a") == 0xaf63dc4c8601ec8cULL, "FNV-1a 64 of \"a\" is 0xaf63dc4c8601ec8c");
    check(ev_type_hash("foobar") == 0x85944171f73967e8ULL,
          "FNV-1a 64 of \"foobar\" is 0x85944171f73967e8");
}

static void test_matching(void)
{
    /* 1. content identity, across two definitions at two addresses */
    check(&t_math != &t_math_copy, "the two MathError copies are distinct objects");
    check(ev_type_matches(&t_math, &t_math_copy), "a copy of the thrown type matches");
    check(ev_type_matches(&t_math_copy, &t_math), "and matches in the other direction");

    /* 2. a hash hit with a different name is NOT a match */
    check(t_collider.name_hash == t_math.name_hash, "the collider really does collide");
    check(!ev_type_matches(&t_math, &t_collider), "a hash hit alone does not match");

    /* 3. the parent chain */
    check(ev_type_matches(&t_math, &t_error), "a subtype matches its parent's clause");
    check(ev_type_matches(&t_overflow, &t_error), "and matches two levels up");
    check(!ev_type_matches(&t_error, &t_math), "a parent does NOT match a subtype's clause");
    check(!ev_type_matches(&t_math, &t_index), "siblings do not match");
    check(t_error.parent == NULL, "the chain terminates at Error");
}

/* ── the two decoders ──────────────────────────────────────────────────────
 *
 * Vectors from the DWARF spec's own examples plus the boundaries: one byte,
 * the first two-byte value, a value with a zero continuation group, and the
 * negatives an action-chain offset uses.
 */
static void test_uleb(void)
{
    static const uint8_t v0[] = {0x00};
    static const uint8_t v2[] = {0x02};
    static const uint8_t v127[] = {0x7f};
    static const uint8_t v128[] = {0x80, 0x01};
    static const uint8_t v624485[] = {0xe5, 0x8e, 0x26};
    static const uint8_t vmax[] = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01};

    const uint8_t *p;

    p = v0;
    check(ev_uleb128(&p) == 0 && p == v0 + 1, "uleb 0, one byte consumed");
    p = v2;
    check(ev_uleb128(&p) == 2 && p == v2 + 1, "uleb 2");
    p = v127;
    check(ev_uleb128(&p) == 127 && p == v127 + 1, "uleb 127 is still one byte");
    p = v128;
    check(ev_uleb128(&p) == 128 && p == v128 + 2, "uleb 128 takes two");
    p = v624485;
    check(ev_uleb128(&p) == 624485 && p == v624485 + 3, "uleb 624485 (the DWARF example)");
    p = vmax;
    check(ev_uleb128(&p) == UINT64_MAX && p == vmax + 10, "uleb saturates the full 64 bits");
}

static void test_sleb(void)
{
    static const uint8_t v2[] = {0x02};
    static const uint8_t vm2[] = {0x7e};
    static const uint8_t v127[] = {0xff, 0x00};
    static const uint8_t vm127[] = {0x81, 0x7f};
    static const uint8_t vm128[] = {0x80, 0x7f};

    const uint8_t *p;

    p = v2;
    check(ev_sleb128(&p) == 2 && p == v2 + 1, "sleb 2");
    p = vm2;
    check(ev_sleb128(&p) == -2 && p == vm2 + 1, "sleb -2");
    p = v127;
    check(ev_sleb128(&p) == 127 && p == v127 + 2, "sleb 127 needs the sign byte");
    p = vm127;
    check(ev_sleb128(&p) == -127 && p == vm127 + 2, "sleb -127");
    p = vm128;
    check(ev_sleb128(&p) == -128 && p == vm128 + 2, "sleb -128");
}

static void test_layout(void)
{
    /* 5. The unwinder writes through `struct _Unwind_Exception *`. If the
     *    header is not first, every such write lands in the wrong member and
     *    nothing about it is diagnosable at the call site. */
    check(offsetof(EvPanic, header) == 0, "the ABI header is first in EvPanic");
    check(sizeof(EvPanic) >= sizeof(struct _Unwind_Exception) + 3 * sizeof(void *),
          "EvPanic carries type, payload and trace beyond the header");

    /* The tag is what makes ours ours — §5.3. The top four bytes spell ENVZ so
     * that a foreign unwinder's `exception_class` can never collide with it. */
    check((EV_PANIC_CLASS >> 32) == 0x454e565aULL, "the exception class spells ENVZ");
    check((EV_PANIC_CLASS & 0xffffffffULL) != 0, "the low half carries a version");
}

/* The four built-in descriptors carry WRITTEN-DOWN digests so they can be
 * `const` — a mutable global reachable from the unwind path would be a
 * liability for one saved multiplication. Written-down means they can drift
 * from the function that is supposed to have produced them, so every one is
 * recomputed here. This is the only thing standing between a typo'd digest and
 * a catch clause that silently never matches. */
static void test_builtin_descriptors(void)
{
    check(ev_type_error.name_hash == ev_type_hash(ev_type_error.name),
          "the Error digest is FNV-1a of its own name");
    check(ev_type_index_oob.name_hash == ev_type_hash(ev_type_index_oob.name),
          "the IndexOutOfBoundsError digest matches");
    check(ev_type_math.name_hash == ev_type_hash(ev_type_math.name),
          "the MathError digest matches");
    check(ev_type_null.name_hash == ev_type_hash(ev_type_null.name),
          "the NullPointerException digest matches");

    check(ev_type_error.parent == NULL, "Error is the root");
    check(ev_type_index_oob.parent == &ev_type_error, "IndexOutOfBoundsError extends Error");
    check(ev_type_math.parent == &ev_type_error, "MathError extends Error");
    check(ev_type_encoding.name_hash == ev_type_hash(ev_type_encoding.name),
          "the EncodingError digest matches");
    check(strcmp(ev_type_encoding.name, "ENVZN:EncodingError") == 0, "EncodingError is qualified ENVZN:");
    check(ev_type_encoding.parent == &ev_type_error, "EncodingError extends Error");
    check(ev_type_null.parent == &ev_type_error, "NullPointerException extends Error");

    check(ev_type_resource_exhausted.name_hash == ev_type_hash(ev_type_resource_exhausted.name),
          "the ResourceExhaustedError digest matches");
    check(strcmp(ev_type_resource_exhausted.name, "ENVZN:ResourceExhaustedError") == 0,
          "ResourceExhaustedError is qualified ENVZN:");
    check(ev_type_resource_exhausted.parent == &ev_type_error,
          "ResourceExhaustedError extends Error");
    check(ev_type_oom.name_hash == ev_type_hash(ev_type_oom.name),
          "the OutOfMemoryError digest matches");
    check(strcmp(ev_type_oom.name, "ENVZN:OutOfMemoryError") == 0,
          "OutOfMemoryError is qualified ENVZN:");
    check(ev_type_oom.parent == &ev_type_resource_exhausted,
          "OutOfMemoryError extends ResourceExhaustedError");
    check(ev_type_matches(&ev_type_oom, &ev_type_error),
          "an out-of-memory error is catchable by an Error clause");
    check(ev_type_matches(&ev_type_oom, &ev_type_resource_exhausted),
          "an out-of-memory error is catchable by a ResourceExhaustedError clause");
    check(!ev_type_matches(&ev_type_resource_exhausted, &ev_type_oom),
          "and ResourceExhaustedError is not catchable by an OutOfMemoryError clause");

    /* The names are what the kernel's .ev sources declare, qualified the way
     * I.M.ii(b) qualifies a raise and a catch. A mismatch here means emitted
     * code catching `ENVZN:MathError` would not catch what the shim raises. */
    check(strcmp(ev_type_math.name, "ENVZN:MathError") == 0, "MathError is qualified ENVZN:");
    check(ev_type_matches(&ev_type_index_oob, &ev_type_error),
          "a bounds error is catchable by an Error clause");
    check(!ev_type_matches(&ev_type_error, &ev_type_index_oob),
          "and Error is not catchable by a bounds clause");

    /* Recomputing a digest with ev_type_hash proves only that the table and the
     * function agree; they drifted TOGETHER once, and a RECOVER of an error raised
     * from C then never matched the compiler's clause. These are the values the
     * compiler stamps on IrCatchClause.name_hash (common/method_symbol.py
     * type_name_hash: FNV-1a 64 of "module:Class"), written down independently. */
    check(ev_type_error.name_hash == 0x94d155f493c171a4ULL,
          "the Error digest is the one the compiler stamps");
    check(ev_type_index_oob.name_hash == 0x27d162e723bc47b0ULL,
          "the IndexOutOfBoundsError digest is the one the compiler stamps");
    check(ev_type_math.name_hash == 0xe0eeb0a3c5d48d7eULL,
          "the MathError digest is the one the compiler stamps");
    check(ev_type_encoding.name_hash == 0xb5d1841692755b1bULL,
          "the EncodingError digest is the one the compiler stamps");
    check(ev_type_null.name_hash == 0x2ff6fd333f6e0169ULL,
          "the NullPointerException digest is the one the compiler stamps");
    check(ev_type_resource_exhausted.name_hash == 0x631fca9caeaccdd1ULL,
          "the ResourceExhaustedError digest is the one the compiler stamps");
    check(ev_type_oom.name_hash == 0xf5430445bd8f3826ULL,
          "the OutOfMemoryError digest is the one the compiler stamps");
}

static void test_guards(void)
{
    /* 6a. A version that is not 1 must be rejected BEFORE the context is
     *     touched, which is why NULL is safe to pass here. */
    _Unwind_Reason_Code rc = ev_personality(2, _UA_SEARCH_PHASE, EV_PANIC_CLASS, NULL, NULL);
    check(rc == _URC_FATAL_PHASE1_ERROR, "version != 1 is a phase-1 fatal error");

    /* 6b. A pad emitted for a frame that received nothing must be harmless. */
    ev_end_recover(NULL);
    check(1, "ev_end_recover(NULL) returns");
}

int main(void)
{
    build_types();

    test_hash();
    test_matching();
    test_uleb();
    test_sleb();
    test_layout();
    test_builtin_descriptors();
    test_guards();

    if (failures) {
        printf("personalityOracle: %d FAILED\n", failures);
        return 1;
    }
    printf("personalityOracle: all checks passed\n");
    return 0;
}
