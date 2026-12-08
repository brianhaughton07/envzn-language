/* EV_personality.h — the Envzn panic substrate: type descriptors,
 * the panic object, the personality routine, and the two ends of a PANIC.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * This is how a PANIC unwinds and a RECOVER catches it (Constitution I.M.ii),
 * for code that raises through these C symbols.
 *
 * C ONLY, ON PURPOSE. The kernel has a second raise path, the one in
 * EV_helpers.hpp, and the two are kept apart by not being reachable from each
 * other: no C++ translation unit includes this header, and none calls what it
 * declares. The `#error` below makes that structural, not a matter of
 * discipline.
 *
 * WHAT USES IT. Emitted code names these symbols directly: a landing pad's
 * clauses point at `EvType` descriptors, a raise is a call to `ev_panic`, and a
 * recover pad ends with `ev_end_recover`. Nothing in the language surface sees
 * any of it.
 *
 * EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
 * Does, When, Expects, Returns, Frees, Fails, Panics. A raise that no handler
 * catches is reported at the raise site and aborts (ev_raise in EV_personality.c).
 */
#ifndef EV_PERSONALITY_H
#define EV_PERSONALITY_H

#ifdef __cplusplus
#error "EV_personality.h is the Envzn EH path and is C-only: the C++ side keeps its own throw path until the emitter retires (try-panic-recover-design.md §5.8, rule S4)."
#endif

#include <stddef.h>
#include <stdint.h>
#include <unwind.h>

/* Long enough for the longest injected-check message with both operands at
 * their int64 extremes, and fixed so that filling it needs no allocation. */
#define EV_MESSAGE_MAX 128

/* ── the type descriptor ───────────────────────────────────────────────────
 *
 * Identity is by content, never by address. `libENVZN` is a shared library, so
 * the same type can exist as two descriptors in two images. Comparing addresses
 * would then fail by not catching, silently, at the moment a program is trying
 * to shut down gracefully.
 *
 * `name` is the fully-qualified "module:Class". `parent` is single inheritance,
 * NULL at the `Error` root.
 *
 * The descriptor itself is in EV_type.h: the same record serves a RECOVER
 * clause and an IS test.
 */
#include "EV_type.h"

/* ── the panic object ──────────────────────────────────────────────────────
 *
 * `header` must be first: the unwinder addresses the whole thing through
 * `struct _Unwind_Exception *`, so a reordering silently redirects every write
 * it makes.
 *
 * `payload` holds the Envzn `Error` instance when the raise built one. A
 * compiler-injected check (`ev_panic_oob` and its siblings) does not: this C
 * code cannot construct an Envzn object, so such a check raises with a null
 * payload and its own words in `message`, which the report prints. `message` is
 * an inline buffer and not a pointer because it is filled on a path that may be
 * failing to allocate.
 *
 * The message lives inside the panic and dies with `ev_end_recover`: a pad
 * that wants to keep it copies it first. Reading it afterwards reads freed
 * memory.
 *
 * `handler_lp` / `handler_sel` are a private stash: phase 1 finds the handler,
 * phase 2 installs it, and the two phases need somewhere to agree. They live
 * here and not in the ABI header's `private_1` / `private_2`, which belong to
 * the unwinder: libunwind keeps the handler frame's CFA in one of them, and
 * writing there corrupts its own phase-2 bookkeeping.
 */
typedef struct EvPanic {
    struct _Unwind_Exception header;
    const EvType *type;    /* the raised class                              */
    void *payload;         /* the Envzn Error instance; opaque here         */
    void *trace;           /* the captured stack trace, or NULL             */
    char message[EV_MESSAGE_MAX]; /* an injected check's own words, or ""    */
    uintptr_t handler_lp;  /* phase 1 -> phase 2: the landing pad found     */
    int handler_sel;       /* phase 1 -> phase 2: which clause matched      */
} EvPanic;

/* The 8-byte tag that makes an Envzn panic recognisable as ours, and any
 * other unwind recognisable as foreign. The high half spells ENVZ; the low half
 * is a version, so a change to the object's shape is detectable and not merely
 * wrong. */
#define EV_PANIC_CLASS 0x454e565a00000001ULL

/* ── the surface ───────────────────────────────────────────────────────────*/

/* Stamped into a descriptor when it is created, so unwind-time matching is an
   integer compare with a string compare only on a hit.

   Does:    FNV-1a 64 of a type's fully-qualified name.
   When:    stamping a descriptor's name_hash; the compiler stamps the same value.
   Expects: name: a NUL-terminated "module:Class".
   Returns: the 64-bit hash.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
uint64_t ev_type_hash(const char *name);

/* ev_is (EV_type.h) under the personality's name: the one class-chain walk, by name_hash and name.

   Does:    whether `raised` is `clause` or one of its children (the parent chain).
   When:    matching a landing pad's catch clause against a raised type.
   Expects: raised, clause: descriptors, or NULL.
   Returns: 1 matches, 0 not; NULL on either side is 0.
   Frees:   nothing.
   Fails:   never; a hash collision is caught by the name compare.
   Panics:  never. */
int ev_type_matches(const EvType *raised, const EvType *clause);

/* The two DWARF variable-length integer readers the exception table is built
 * from. Exposed because they are the easiest part of an LSDA reader to get
 * subtly wrong, and a unit test against known byte sequences is the cheapest
 * place to catch it. */

/* Does:    reads one unsigned LEB128 integer and advances `*p` past it.
   When:    reading an exception table (LSDA); unit tests.
   Expects: *p: the first byte of a well-formed value.
   Returns: the value; bits past 64 are dropped.
   Frees:   nothing.
   Fails:   never; malformed input reads past the buffer.
   Panics:  never. */
uint64_t ev_uleb128(const uint8_t **p);

/* Does:    reads one signed LEB128 integer, sign-extended, and advances `*p`.
   When:    reading an exception table (LSDA); unit tests.
   Expects: *p: the first byte of a well-formed value.
   Returns: the value; bits past 64 are dropped.
   Frees:   nothing.
   Fails:   never; malformed input reads past the buffer.
   Panics:  never. */
int64_t ev_sleb128(const uint8_t **p);

/* The personality routine named by every Envzn frame's LSDA.

   Does:    finds a frame's handler (phase 1), then installs its landing pad (phase 2).
   When:    never called by code; the unwinder calls it once per frame.
   Expects: the unwinder's arguments; version 1.
   Returns: HANDLER_FOUND, CONTINUE_UNWIND, INSTALL_CONTEXT, or a FATAL code.
   Frees:   nothing.
   Fails:   FATAL_PHASE1_ERROR on a bad version or NULL; a foreign exception only matches a
            catch-all.
   Panics:  never. */
_Unwind_Reason_Code ev_personality(int version, _Unwind_Action actions, uint64_t exceptionClass,
                                   struct _Unwind_Exception *ue, struct _Unwind_Context *ctx);

/* If no handler is found it reports at the raise site, with the stack intact
   (which is the reason the search phase exists), and aborts.

   Does:    raises `type` with `payload`, capturing the stack trace first.
   When:    a PANIC whose Error instance has been constructed.
   Expects: type: the raised class's descriptor. payload: the Error instance.
   Returns: never.
   Frees:   nothing; the recover pad's ev_end_recover frees the panic.
   Fails:   out of memory uses this thread's fallback slot; aborts if it is in use.
   Panics:  always: this is the raise. Unhandled, it reports and aborts. */
_Noreturn void ev_panic(const EvType *type, void *payload);

/* ── the compiler-injected checks ──────────────────────────────────────────
 *
 * A user `PANIC` is written once and constructs its own `Error` with developer
 * arguments, so emitting that construction is both necessary and cheap. An
 * injected check is not written anywhere: it is generated at every subscript,
 * every checked add, every shift. Inlining an allocation, a constructor call
 * and a descriptor reference at each one would be paid for on every cold edge
 * in the program. These collapse it to a single call.
 *
 * Each raises with a NULL payload and its own words in the panic's `message`
 * (at most EV_MESSAGE_MAX - 1 bytes; longer is cut).
 */

/* Does:    raises IndexOutOfBoundsError: "index <i> out of bounds for length <n>".
   When:    an injected subscript check fails.
   Expects: index: the index used. bound: the length it had to be below.
   Returns: never.
   Frees:   nothing; the recover pad's ev_end_recover frees the panic.
   Fails:   unhandled: reports at the raise site and aborts.
   Panics:  always: IndexOutOfBoundsError, NULL payload. */
_Noreturn void ev_panic_oob(int64_t index, int64_t bound);

/* Does:    raises MathError with `what` as its message.
   When:    an injected arithmetic check fails; the four below call it.
   Expects: what: the message, or NULL for "arithmetic error".
   Returns: never.
   Frees:   nothing; the recover pad's ev_end_recover frees the panic.
   Fails:   unhandled: reports at the raise site and aborts.
   Panics:  always: MathError, NULL payload. */
_Noreturn void ev_panic_math(const char *what);

/* Does:    raises EncodingError with `what` as its message.
   When:    text cannot take the form asked of it: a String holding U+0000 passed to C.
   Expects: what: the message, or NULL for "text cannot take this form".
   Returns: never.
   Frees:   nothing; the recover pad's ev_end_recover frees the panic.
   Fails:   unhandled: reports at the raise site and aborts.
   Panics:  always: EncodingError, NULL payload. */
_Noreturn void ev_panic_encoding(const char *what);

/* Does:    raises NullPointerException: "null handle dereferenced".
   When:    an injected null-handle check fails.
   Expects: nothing.
   Returns: never.
   Frees:   nothing; the recover pad's ev_end_recover frees the panic.
   Fails:   unhandled: reports at the raise site and aborts.
   Panics:  always: NullPointerException, NULL payload. */
_Noreturn void ev_panic_null(void);

/* Four math panics that take no argument, for a caller that checks inline.
 * They are thin wrappers over ev_panic_math: every math panic raises
 * ENVZN:MathError, so a landing-pad clause names one descriptor. Defined in
 * EV_checks_native.c. */

/* Does:    raises MathError: "integer arithmetic overflow".
   When:    a checked integer add, subtract, multiply or negate overflows.
   Expects: nothing.
   Returns: never.
   Frees:   nothing; the recover pad's ev_end_recover frees the panic.
   Fails:   unhandled: reports at the raise site and aborts.
   Panics:  always: MathError, NULL payload. */
_Noreturn void ev_panic_overflow(void);

/* Does:    raises MathError: "division by zero".
   When:    an integer division or remainder has a zero divisor.
   Expects: nothing.
   Returns: never.
   Frees:   nothing; the recover pad's ev_end_recover frees the panic.
   Fails:   unhandled: reports at the raise site and aborts.
   Panics:  always: MathError, NULL payload. */
_Noreturn void ev_panic_divide_by_zero(void);

/* Does:    raises MathError: "division overflow (minimum value divided by -1)".
   When:    a signed division of the type's minimum by -1.
   Expects: nothing.
   Returns: never.
   Frees:   nothing; the recover pad's ev_end_recover frees the panic.
   Fails:   unhandled: reports at the raise site and aborts.
   Panics:  always: MathError, NULL payload. */
_Noreturn void ev_panic_divide_overflow(void);

/* Does:    raises MathError: "shift count out of range for the operand's width".
   When:    a shift count is negative or not below the operand's bit width.
   Expects: nothing.
   Returns: never.
   Frees:   nothing; the recover pad's ev_end_recover frees the panic.
   Fails:   unhandled: reports at the raise site and aborts.
   Panics:  always: MathError, NULL payload. */
_Noreturn void ev_panic_shift_count(void);

/* The panic itself comes from ev_memory__try_malloc, and from the fallback slot
   when even that fails, so the raise never recurses.

   Does:    raises OutOfMemoryError: "out of memory allocating <size> bytes".
   When:    EV_memory.c built with EV_OOM_RAISE runs out of memory.
   Expects: size: the allocation that failed, in bytes.
   Returns: never.
   Frees:   nothing; the recover pad's ev_end_recover frees the panic.
   Fails:   unhandled: reports at the raise site and aborts.
   Panics:  always: OutOfMemoryError, NULL payload. */
_Noreturn void ev_panic_oom(size_t size);

/* The descriptors those raise with. Exported because a landing pad's clause is
 * a link-time reference: emitted code recovering a bounds panic names exactly
 * this symbol. A module that emits its own descriptor for the same type still
 * matches, because identity is by content. */
extern const EvType ev_type_error;
extern const EvType ev_type_index_oob;
extern const EvType ev_type_math;
extern const EvType ev_type_encoding;
extern const EvType ev_type_null;
extern const EvType ev_type_resource_exhausted;
extern const EvType ev_type_oom;

/* It aborts, with a report, on a null payload (the injected-check case described
   at `message` above). Handing a null handle to a RECOVER would fail later, far
   from the cause, as an ordinary null dereference; this fails at the site and
   says why.

   Does:    returns the Error instance a recover pad received.
   When:    a RECOVER binding the error to a name.
   Expects: e: the panic the landing pad received.
   Returns: the payload; never NULL.
   Frees:   nothing; the panic stays the pad's until ev_end_recover.
   Fails:   aborts on a NULL panic or a NULL payload (an injected check's).
   Panics:  never; it aborts instead. */
void *ev_recover_payload(struct EvPanic *e);

/* Read a panic without binding it, which is what an entry frame's uncaught
 * report does (Constitution I.M.ii(b.v)). Neither aborts and neither ends the
 * recovery:
 *
 * ev_panic_payload    the Envzn Error instance, or NULL when an injected check
 *                     raised the panic.
 * ev_panic_message    that check's own words, or "" (never NULL); it lives inside
 *                     the panic and dies with ev_end_recover. */

/* Does:    returns the panic's Error instance without binding it.
   When:    an entry frame's uncaught report (main, ev_thread_entry).
   Expects: e: a panic, or NULL.
   Returns: the payload; NULL for an injected check's panic or a NULL `e`.
   Frees:   nothing.
   Fails:   never.
   Panics:  never. */
void *ev_panic_payload(struct EvPanic *e);

/* Does:    returns the panic's own message (an injected check's words).
   When:    an entry frame's uncaught report, or a pad reading the words.
   Expects: e: a panic, or NULL.
   Returns: the message, or ""; never NULL. It dies with ev_end_recover.
   Frees:   nothing; copy the text to keep it.
   Fails:   never.
   Panics:  never. */
const char *ev_panic_message(struct EvPanic *e);

/* End a recovery. Never called by a cleanup-only pad: the panic is still
   travelling there, and freeing it is a use-after-free in the next frame up.

   Does:    frees the panic and its trace; releases a fallback slot.
   When:    exactly once, by a recover pad that ran a handler.
   Expects: e: the panic the pad received, or NULL.
   Returns: nothing.
   Frees:   the panic and its trace. Never the payload: the language drops it.
   Fails:   never; NULL does nothing.
   Panics:  never. */
void ev_end_recover(struct EvPanic *e);

/* Carry a panic to another thread: a PARALLEL body's wrapper recovers the panic
 * on the child and captures it; the CONCURRENT join raises it again on the
 * parent. One owner at a time, so no reference count.
 *
 * ev_panic_capture    called by a pad instead of ev_end_recover; the panic now
 *                     outlives that pad. Moves a fallback-slot panic to the heap,
 *                     since the slot is the dying thread's. Returns the panic.
 * ev_panic_reraise    raises a captured panic on this thread, keeping its type,
 *                     payload, message and the trace of where it first failed.
 * ev_panic_release    ends a captured panic that will not be raised again (a
 *                     sibling's, when the first failure wins). Null-safe. */

/* Does:    keeps a recovered panic alive past its pad, to raise on another thread.
   When:    a PARALLEL body's pad, INSTEAD of ev_end_recover.
   Expects: e: the panic the pad received.
   Returns: the panic; a heap copy when it was in the fallback slot.
   Frees:   nothing. The caller ends it with ev_panic_reraise or ev_panic_release.
   Fails:   aborts on NULL, or out of memory copying a fallback-slot panic.
   Panics:  never; it aborts instead. */
struct EvPanic *ev_panic_capture(struct EvPanic *e);

/* Does:    raises a captured panic again: same type, payload, message and trace.
   When:    a CONCURRENT join, on the parent thread.
   Expects: e: a panic from ev_panic_capture.
   Returns: never.
   Frees:   nothing; the next recover pad's ev_end_recover frees it.
   Fails:   aborts on NULL. Unhandled: reports and aborts.
   Panics:  always: the captured panic, again. */
_Noreturn void ev_panic_reraise(struct EvPanic *e);

/* Does:    ends a captured panic that will not be raised again.
   When:    a sibling's panic at the join, when the first failure wins.
   Expects: e: a panic from ev_panic_capture, or NULL.
   Returns: nothing.
   Frees:   the panic and its trace (as ev_end_recover). Never the payload.
   Fails:   never; NULL does nothing.
   Panics:  never. */
void ev_panic_release(struct EvPanic *e);

#endif /* EV_PERSONALITY_H */
