/* ehDriver.c — the C half of the Envzn EH oracle: descriptors, raisers, and
 * the scenarios of ehProbe.ll.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Built as C11 and linked with `ehProbe.ll` (the pads), `ehForeign.cpp` (the two
 * crossing directions) and `libehimage.dylib` (the second image). Exits non-zero
 * on any failed scenario.
 *
 * WHY THE SPLIT. The pads must be hand-written LLVM — see ehProbe.ll's header —
 * but everything else is ordinary C and belongs here, where it can be read. The
 * IR holds EH shape and nothing else.
 *
 * THE NOTEBOOK. A pad cannot return a value to the test: on the unwind path
 * there is no return. So pads append small integers to a notebook and each
 * scenario asserts the exact sequence. "The handler ran" is not enough —
 * `ev_probe_cleanup_order` passes with the cleanups in the WRONG order unless
 * the sequence itself is pinned.
 *
 * Design: `docs/specifications-drafted/try-panic-recover-design.md` §5.2-§5.5a,
 * §5.8. Written before `EV_personality.c` exists.
 */
#include "../../native/EV_personality.h"
#include "EV_memory.h"

#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

/* ── the descriptors the probe's clauses name ──────────────────────────────
 *
 * Non-static: `ehProbe.ll` declares them as externals, and a catch clause is a
 * link-time reference to exactly these symbols. `name_hash` is filled in at
 * startup rather than written down, so the test pins the PROPERTY (content
 * identity) instead of the choice of hash function.
 */
EvType ev_test_type_error;
EvType ev_test_type_math;
EvType ev_test_type_index;

static void build_types(void)
{
    ev_test_type_error = (EvType){ev_type_hash("ENVZN:Error"), "ENVZN:Error", NULL};
    ev_test_type_math =
        (EvType){ev_type_hash("ENVZN:MathError"), "ENVZN:MathError", &ev_test_type_error};
    ev_test_type_index = (EvType){ev_type_hash("ENVZN:IndexOutOfBoundsError"),
                                  "ENVZN:IndexOutOfBoundsError", &ev_test_type_error};
}

/* ── the notebook ──────────────────────────────────────────────────────────*/

#define NOTE_MAX 32
static int32_t notes[NOTE_MAX];
static int note_count = 0;
static int note_to_stderr = 0; /* child mode: the parent can only see stderr */

void ev_test_note(int32_t code)
{
    if (note_count < NOTE_MAX) {
        notes[note_count++] = code;
    }
    if (note_to_stderr) {
        fprintf(stderr, "ev_test_note %d\n", (int)code);
        fflush(stderr);
    }
}

static void notes_reset(void) { note_count = 0; }

static int notes_are(const int32_t *want, int n)
{
    if (note_count != n) {
        return 0;
    }
    return memcmp(notes, want, (size_t)n * sizeof(int32_t)) == 0;
}

/* ── the raisers and the helpers the pads call ─────────────────────────────*/

_Noreturn void ev_test_raise_math(void *payload) { ev_panic(&ev_test_type_math, payload); }

void *ev_test_payload_of(void *exc) { return ((EvPanic *)exc)->payload; }

/* COPIES. The message lives INSIDE the exception, so it dies with the call to
 * `ev_end_recover` — and a pad reads it before ending the recovery, never
 * after. The first cut of this returned the pointer and four scenarios read
 * freed memory; that is the lifetime the emitted catch pad has to respect too,
 * which is why the helper copies rather than the test tiptoeing around it. */
const char *ev_test_message_of(void *exc)
{
    static char copy[EV_MESSAGE_MAX];
    snprintf(copy, sizeof copy, "%s", ((EvPanic *)exc)->message);
    return copy;
}

/* An ordinary C frame: unwind info, but no LSDA and no personality. E6 requires
 * the unwinder to walk straight over it. */
void ev_test_call_plain(void (*fn)(void)) { fn(); }

/* ── what the probe and the other images provide ──────────────────────────*/

int ev_probe_catch_exact(void *payload);
int ev_probe_catch_parent(void);
int ev_probe_outer_catches(void);
int ev_probe_cleanup_order(void);
void ev_probe_unhandled_with_cleanup(void);
int ev_probe_through_plain_frame(void (*fn)(void));
int ev_probe_two_clauses(void);
void ev_probe_cleanup_and_catch(void (*fn)(void));
int ev_probe_catch_error_from(void (*fn)(void));
void ev_probe_cleanup_leaf(void);

/* A2 — the injected-check shims and the pads that catch them */
const char *ev_probe_catch_oob(void (*fn)(void));
const char *ev_probe_catch_by_error_root(void (*fn)(void));
const char *ev_probe_catch_null(void (*fn)(void));
const char *ev_probe_bind_payload(void (*fn)(void));
const char *ev_probe_catch_resource_exhausted(void (*fn)(void));

static void raise_oob(void) { ev_panic_oob(7, 4); }
static void raise_math(void) { ev_panic_math("divide by zero"); }
static void raise_encoding(void) { ev_panic_encoding("a String passed to C holds U+0000"); }
static void raise_null(void) { ev_panic_null(); }
static void raise_oom(void) { (void)ev_malloc(SIZE_MAX >> 1, 0); }

/* ── A3: parity between the C checks and the C++ templates (rule S5) ───────
 *
 * ONE CHECK IN TWO LANGUAGES IS ONE FACT IN TWO PLACES. Step 2b adds a C twin
 * beside every C++ template and leaves the template exactly where it is, so the
 * two can drift — and the drift is invisible: a C build that panics where the
 * C++ build returns, in code nobody touched, found by a user.
 *
 * So every case is run on BOTH sides and compared field by field: did it raise,
 * what did it say, and what did it return. "Both raised" is not agreement when
 * one says "division by zero" and the other "modulo by zero".
 *
 * The C side must be run through a landing pad, because its failure is a PANIC
 * rather than a return. `ev_probe_run_case` is that pad.
 */
#define EV_WIDTHS(X)                                                                               \
    X(i8, int8_t, 8, 1)                                                                            \
    X(i16, int16_t, 16, 1)                                                                         \
    X(i32, int32_t, 32, 1)                                                                         \
    X(i64, int64_t, 64, 1)                                                                         \
    X(u8, uint8_t, 8, 0)                                                                           \
    X(u16, uint16_t, 16, 0)                                                                        \
    X(u32, uint32_t, 32, 0)                                                                        \
    X(u64, uint64_t, 64, 0)

#define EV_OPS(X) X(add) X(sub) X(mul) X(div) X(mod) X(floordiv) X(shl) X(shr)

/* The C twins under test (kernel/native/EV_checks_native.h). */
#define EV_DECL_C(SFX, TYPE, BITS, SIGNED)                                                         \
    TYPE ev_checkadd_##SFX(TYPE a, TYPE b);                                                        \
    TYPE ev_checksub_##SFX(TYPE a, TYPE b);                                                        \
    TYPE ev_checkmul_##SFX(TYPE a, TYPE b);                                                        \
    TYPE ev_checkdiv_##SFX(TYPE a, TYPE b);                                                        \
    TYPE ev_checkmod_##SFX(TYPE a, TYPE b);                                                        \
    TYPE ev_floordiv_##SFX(TYPE a, TYPE b);                                                        \
    TYPE ev_shl_##SFX(TYPE v, int64_t n);                                                          \
    TYPE ev_shr_##SFX(TYPE v, int64_t n);
EV_WIDTHS(EV_DECL_C)
#undef EV_DECL_C

/* ehParity.cpp — the same cases, through the C++ templates. */
#define EV_DECL_CXX(SFX, TYPE, BITS, SIGNED)                                                       \
    void ev_parity_add_##SFX(long long, long long);                                                \
    void ev_parity_sub_##SFX(long long, long long);                                                \
    void ev_parity_mul_##SFX(long long, long long);                                                \
    void ev_parity_div_##SFX(long long, long long);                                                \
    void ev_parity_mod_##SFX(long long, long long);                                                \
    void ev_parity_floordiv_##SFX(long long, long long);                                           \
    void ev_parity_shl_##SFX(long long, long long);                                                \
    void ev_parity_shr_##SFX(long long, long long);
EV_WIDTHS(EV_DECL_CXX)
#undef EV_DECL_CXX

extern int ev_parity_raised;
extern char ev_parity_message[256];
extern long long ev_parity_value;

void ev_probe_run_case(void);

/* What the pad records, and what the case under test is. Globals because a pad
 * cannot return a value and a case has to survive the unwind. */
static int c_raised;
static char c_message[EV_MESSAGE_MAX];
static long long c_value;
static int case_width;   /* index into the EV_WIDTHS order */
static int case_op;      /* index into the EV_OPS order    */
static long long case_a, case_b;

void ev_test_record_raise(void *exc)
{
    c_raised = 1;
    snprintf(c_message, sizeof c_message, "%s", ((EvPanic *)exc)->message);
}

/* The C dispatch. Values travel as `long long` and are cast at the call, so an
 * unsigned maximum arrives as the bit pattern -1 and lands as its own max —
 * which is how the unsigned boundary cases are expressible at all. */
void ev_test_run_c_case(void)
{
    int w = 0;
#define EV_RUN_W(SFX, TYPE, BITS, SIGNED)                                                          \
    if (w++ == case_width) {                                                                       \
        TYPE a = (TYPE)case_a, b = (TYPE)case_b;                                                   \
        switch (case_op) {                                                                         \
        case 0: c_value = (long long)ev_checkadd_##SFX(a, b); return;                              \
        case 1: c_value = (long long)ev_checksub_##SFX(a, b); return;                              \
        case 2: c_value = (long long)ev_checkmul_##SFX(a, b); return;                              \
        case 3: c_value = (long long)ev_checkdiv_##SFX(a, b); return;                              \
        case 4: c_value = (long long)ev_checkmod_##SFX(a, b); return;                              \
        case 5: c_value = (long long)ev_floordiv_##SFX(a, b); return;                              \
        case 6: c_value = (long long)ev_shl_##SFX(a, (int64_t)case_b); return;                     \
        default: c_value = (long long)ev_shr_##SFX(a, (int64_t)case_b); return;                    \
        }                                                                                          \
    }
    EV_WIDTHS(EV_RUN_W)
#undef EV_RUN_W
}

static void run_cxx_case(void)
{
    int w = 0;
#define EV_RUN_CXX(SFX, TYPE, BITS, SIGNED)                                                        \
    if (w++ == case_width) {                                                                       \
        switch (case_op) {                                                                         \
        case 0: ev_parity_add_##SFX(case_a, case_b); return;                                       \
        case 1: ev_parity_sub_##SFX(case_a, case_b); return;                                       \
        case 2: ev_parity_mul_##SFX(case_a, case_b); return;                                       \
        case 3: ev_parity_div_##SFX(case_a, case_b); return;                                       \
        case 4: ev_parity_mod_##SFX(case_a, case_b); return;                                       \
        case 5: ev_parity_floordiv_##SFX(case_a, case_b); return;                                  \
        case 6: ev_parity_shl_##SFX(case_a, case_b); return;                                       \
        default: ev_parity_shr_##SFX(case_a, case_b); return;                                      \
        }                                                                                          \
    }
    EV_WIDTHS(EV_RUN_CXX)
#undef EV_RUN_CXX
}

/* ehForeign.cpp — the two crossing directions of §5.8 */
int ev_test_cxx_catches_all(void (*fn)(void));
int ev_test_cxx_frame_with_dtor(void (*fn)(void), int *dtor_ran);
void ev_test_cxx_throw(void);

/* libehimage.dylib — a SECOND image with its own descriptor copies */
void ev_image_raise_math(void);
const EvType *ev_image_error_type(void);

/* ── scenarios ─────────────────────────────────────────────────────────────*/

static int failures = 0;

static void check(int cond, const char *what)
{
    if (!cond) {
        printf("  FAIL  %s\n", what);
        failures++;
    } else {
        printf("  ok    %s\n", what);
    }
}

static void e1_catch_exact(void)
{
    int payload = 7;
    notes_reset();
    check(ev_probe_catch_exact(&payload) == 1, "E1  the exact type is caught, payload intact");
}

static void e2_catch_parent(void)
{
    notes_reset();
    check(ev_probe_catch_parent() == 1, "E2  a subtype is caught by its parent's clause");
}

static void e3_non_matching_clause_continues(void)
{
    static const int32_t want[] = {32};
    notes_reset();
    int r = ev_probe_outer_catches();
    check(r == 1 && notes_are(want, 1),
          "E3  a non-matching clause is walked past; only the outer handler runs");
}

static void e4_cleanup_order(void)
{
    static const int32_t want[] = {1, 2, 3};
    notes_reset();
    int r = ev_probe_cleanup_order();
    check(r == 1 && notes_are(want, 3), "E4  cleanups run innermost first, then the handler");
}

/* E5 runs in a CHILD, because a pass ends in SIGABRT.
 *
 * Two assertions, and the second is the one that matters: the report must
 * arrive AND no cleanup may have run. A single-phase personality unwinds first
 * and would print note 99 before aborting, destroying the stack the report is
 * supposed to describe (§5.4).
 */
static void e5_unhandled_aborts_with_stack_intact(const char *self)
{
    char cmd[4096];
    const char *out = "/tmp/ev_eh_unhandled.txt";
    /* `( …; exit $? )`: the child dies by SIGABRT, and the shell that waits on it
     * prints "Abort trap" on its OWN stderr. In a subshell that waits, that line
     * lands in `out` instead of the suite's output; the status still reads as an
     * abort (exit 134), which every check below already accepts. */
    snprintf(cmd, sizeof cmd, "(\"%s\" --unhandled; exit $?) >%s 2>&1", self, out);

    int status = system(cmd);
    int aborted = 0;
    if (status != -1) {
        aborted = (WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT) ||
                  (WIFEXITED(status) && WEXITSTATUS(status) == 134);
    }
    check(aborted, "E5  an unhandled PANIC aborts");

    char buf[8192] = {0};
    FILE *f = fopen(out, "r");
    if (f) {
        fread(buf, 1, sizeof buf - 1, f);
        fclose(f);
    }
    check(strstr(buf, "ENVZN:MathError") != NULL, "E5  the report names the thrown type");
    check(strstr(buf, "ev_test_note 99") == NULL,
          "E5  NO cleanup ran — phase 2 was never entered");
    remove(out);
}

static void e6_plain_frame_passthrough(void)
{
    notes_reset();
    check(ev_probe_through_plain_frame(ev_probe_cleanup_leaf) == 1,
          "E6  a frame with no landing pad is passed straight over");
}

static void e7_selector_names_the_right_clause(void)
{
    notes_reset();
    check(ev_probe_two_clauses() == 1, "E7  the selector names the SECOND clause, not the first");
}

/* E8 — a C++ exception through an Envzn frame. Our cleanup runs (note 20); our
 * catch must NOT fire (note 21 would mean it did); the C++ catch-all gets it. */
static void e8_foreign_runs_cleanups_never_catches(void)
{
    static const int32_t want[] = {20};
    notes_reset();
    int caught_by_cxx = ev_test_cxx_catches_all(ev_test_cxx_throw);
    check(notes_are(want, 1), "E8  a foreign exception runs our cleanup and is NOT caught by us");
    check(caught_by_cxx == 1, "E8  and C++ catches its own");
}

/* E9 — the reverse crossing, pinned as the known hazard of §5.8 rather than as
 * a desirable behaviour: a C++ catch-all DOES catch an Envzn exception, and a
 * C++ destructor DOES run. If either ever stops being true, the separation
 * rules were built on a false premise and this fails loudly. */
static void e9_envzn_through_cxx_frame(void)
{
    int dtor_ran = 0;
    notes_reset();
    int caught = ev_test_cxx_frame_with_dtor(ev_probe_cleanup_leaf, &dtor_ran);
    check(dtor_ran == 1, "E9  a C++ destructor runs for an Envzn exception");
    check(caught == 1, "E9  and a C++ catch-all catches it — the §5.8 hazard, pinned");
}

/* E10 — two images. The raiser is in a dylib holding its own copies of the
 * descriptors; the clause names this image's copy. Matching by address cannot
 * pass this, which is exactly §5.2's argument. */
static void e10_two_images(void)
{
    notes_reset();
    check(ev_image_error_type() != &ev_test_type_error,
          "E10 the dylib really does hold a distinct descriptor");
    check(ev_probe_catch_error_from(ev_image_raise_math) == 1,
          "E10 a type raised in another image is caught here, by content");
}

/* ── A2: the compiler-injected check shims ────────────────────────────────
 *
 * Each shim must raise something catchable by the type the language says it
 * raises, AND by `Error` above it — a bounds panic that only a bespoke clause
 * can catch would be unusable in a RECOVER.
 *
 * The payload is NULL by design in this state (option A, Brian 2026-09-22):
 * `Error` is a C++ class today and C cannot build one. Note 41 records the
 * catch; the note after it records whether a payload arrived, so the day the
 * real Errors land, THIS TEST fails and says so.
 */
static void e11_bounds_shim(void)
{
    static const int32_t want[] = {41, 0};
    notes_reset();
    const char *msg = ev_probe_catch_oob(raise_oob);
    check(notes_are(want, 2), "E11 a bounds check is caught, and carries NO payload yet");
    check(msg != NULL && strstr(msg, "7") != NULL && strstr(msg, "4") != NULL,
          "E11 the message names the index and the length");
}

static void e12_math_shim_caught_by_root(void)
{
    notes_reset();
    const char *msg = ev_probe_catch_by_error_root(raise_math);
    check(msg != NULL && strstr(msg, "divide by zero") != NULL,
          "E12 a math check is caught by the Error clause above it, message intact");
}

static void e12b_encoding_shim_caught_by_root(void)
{
    notes_reset();
    const char *msg = ev_probe_catch_by_error_root(raise_encoding);
    check(msg != NULL && strstr(msg, "U+0000") != NULL,
          "E12b an encoding refusal is caught by the Error clause above it, message intact");
}

static void e13_null_shim(void)
{
    notes_reset();
    const char *msg = ev_probe_catch_null(raise_null);
    check(msg != NULL && msg[0] != 0, "E13 a null check is caught by NullPointerException");
}

/* E16 — an out-of-memory raise (the -DEV_OOM_RAISE build of EV_memory.c) is
 * caught by a clause naming its PARENT, ResourceExhaustedError, message intact. */
static void e16_oom_caught_by_parent(void)
{
    notes_reset();
    const char *msg = ev_probe_catch_resource_exhausted(raise_oom);
    check(msg != NULL && strstr(msg, "out of memory allocating") != NULL,
          "E16 an out-of-memory raise is caught by ResourceExhaustedError, message intact");
}

/* E14 — an unhandled shim panic reports its MESSAGE, not just its type. An
 * uncaught bounds panic that says only "IndexOutOfBoundsError" tells the reader
 * nothing they did not already know. */
static void e14_unhandled_shim_reports_message(const char *self)
{
    char cmd[4096];
    const char *out = "/tmp/ev_eh_shim.txt";
    snprintf(cmd, sizeof cmd, "(\"%s\" --unhandled-shim; exit $?) >%s 2>&1", self, out);
    int status = system(cmd);
    int aborted = status != -1 && ((WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT) ||
                                   (WIFEXITED(status) && WEXITSTATUS(status) == 134));
    check(aborted, "E14 an unhandled shim panic aborts");

    char buf[8192] = {0};
    FILE *f = fopen(out, "r");
    if (f) {
        fread(buf, 1, sizeof buf - 1, f);
        fclose(f);
    }
    check(strstr(buf, "ENVZN:IndexOutOfBoundsError") != NULL, "E14 the report names the type");
    check(strstr(buf, "7") != NULL && strstr(buf, "4") != NULL,
          "E14 and the index and length that caused it");
    remove(out);
}

/* E15 — the transitional payload cannot expire unnoticed. A pad that BINDS the
 * error (what a RECOVER does) must abort loudly on a null payload rather than
 * hand one over. */
static void e15_binding_a_null_payload_is_loud(const char *self)
{
    char cmd[4096];
    const char *out = "/tmp/ev_eh_bind.txt";
    snprintf(cmd, sizeof cmd, "(\"%s\" --bind-payload; exit $?) >%s 2>&1", self, out);
    int status = system(cmd);
    int aborted = status != -1 && ((WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT) ||
                                   (WIFEXITED(status) && WEXITSTATUS(status) == 134));
    check(aborted, "E15 binding a null payload aborts instead of handing over a null");

    char buf[8192] = {0};
    FILE *f = fopen(out, "r");
    if (f) {
        fread(buf, 1, sizeof buf - 1, f);
        fclose(f);
    }
    check(strstr(buf, "before Error construction") != NULL,
          "E15 and the report says WHY, so the transitional state announces itself");
    check(strstr(buf, "divide by zero") != NULL,
          "E15 and carries the message the error would have had");
    remove(out);
}

/* ── E17-E20: a panic carried to another thread (try-panic-recover-design.md §8)
 *
 * A PARALLEL body panics on a child thread; the body's wrapper recovers it and
 * CAPTURES it; the parent joins and raises it again. The child runs the wrapper
 * pad (`ev_probe_capture_from`) on a real pthread, so the panic genuinely crosses
 * a thread, and the join's pad (`ev_probe_recover_reraised`) runs on main.
 */
EvPanic *ev_probe_capture_from(void (*fn)(void));
EvPanic *ev_probe_capture_any_from(void (*fn)(void));
EvPanic *ev_probe_recover_reraised(EvPanic *p);

struct carry {
    void (*body)(void);
    int any;          /* 1: the root-clause wrapper; 0: the MathError one */
    EvPanic *captured;
    void *trace;      /* read ON THE CHILD, before the thread ends          */
};

static void *carry_thread(void *arg)
{
    struct carry *c = (struct carry *)arg;
    c->captured = c->any ? ev_probe_capture_any_from(c->body) : ev_probe_capture_from(c->body);
    c->trace = c->captured != NULL ? c->captured->trace : NULL;
    return NULL;
}

/* Run `body` on a child thread under the capture pad, join, return the capture. */
static EvPanic *capture_on_thread(void (*body)(void), int any, void **trace)
{
    struct carry c = {body, any, NULL, NULL};
    pthread_t t;
    if (pthread_create(&t, NULL, carry_thread, &c) != 0 || pthread_join(t, NULL) != 0) {
        return NULL;
    }
    if (trace != NULL) {
        *trace = c.trace;
    }
    return c.captured;
}

static void e17_carried_across_threads(void)
{
    void *trace = NULL;
    EvPanic *p = capture_on_thread(raise_math, 0, &trace);
    check(p != NULL && trace != NULL, "E17 a MathError is captured on a child thread, with its trace");
    if (p == NULL) {
        return;
    }
    EvPanic *got = ev_probe_recover_reraised(p);
    check(got != NULL && got->type == &ev_type_math,
          "E17 re-raised on the parent, it is recovered there as the same MathError");
    check(got != NULL && strcmp(got->message, "divide by zero") == 0, "E17 the message crosses unchanged");
    check(got != NULL && got->trace == trace && trace != NULL,
          "E17 the trace is the child's own — where it first failed, not where it was re-raised");
    ev_end_recover(got);
}

static void e18_injected_check_carried(void)
{
    EvPanic *p = capture_on_thread(raise_oob, 1, NULL);
    check(p != NULL && p->payload == NULL, "E18 a bounds check (null payload) is captured on a child");
    if (p == NULL) {
        return;
    }
    EvPanic *got = ev_probe_recover_reraised(p);
    check(got != NULL && got->type == &ev_type_index_oob &&
              strcmp(got->message, "index 7 out of bounds for length 4") == 0,
          "E18 and re-raised on the parent as IndexOutOfBoundsError, message intact");
    ev_end_recover(got);
}

/* Two siblings fail; the first wins. The loser is RELEASED, never raised, and the
 * leak check at the end of ehOracle.sh is what proves it was actually freed. */
static void e19_first_sibling_wins(void)
{
    EvPanic *first = capture_on_thread(raise_math, 0, NULL);
    EvPanic *second = capture_on_thread(raise_oob, 1, NULL);
    check(first != NULL && second != NULL && first != second,
          "E19 two siblings each capture their own panic");
    ev_panic_release(second);
    if (first == NULL) {
        return;
    }
    EvPanic *got = ev_probe_recover_reraised(first);
    check(got != NULL && got->type == &ev_type_math && strcmp(got->message, "divide by zero") == 0,
          "E19 the first sibling's panic is the one the parent recovers");
    ev_end_recover(got);
}

/* Run this binary with `flag` in a child; 1 if it aborted, stderr+stdout in `buf`. */
static int run_aborting_child(const char *self, const char *flag, char *buf, size_t n)
{
    char cmd[4096];
    const char *out = "/tmp/ev_eh_carry.txt";
    snprintf(cmd, sizeof cmd, "(\"%s\" %s; exit $?) >%s 2>&1", self, flag, out);
    int status = system(cmd);
    int aborted = status != -1 && ((WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT) ||
                                   (WIFEXITED(status) && WEXITSTATUS(status) == 134));
    memset(buf, 0, n);
    FILE *f = fopen(out, "r");
    if (f) {
        fread(buf, 1, n - 1, f);
        fclose(f);
    }
    remove(out);
    return aborted;
}

static void e20_reraise_unhandled(const char *self)
{
    char buf[8192];
    check(run_aborting_child(self, "--reraise-unhandled", buf, sizeof buf),
          "E20 a re-raised panic nobody recovers aborts");
    check(strstr(buf, "no handler") != NULL && strstr(buf, "ENVZN:MathError") != NULL &&
              strstr(buf, "divide by zero") != NULL,
          "E20 and the report says no handler, with the child's type and message");
}

static void e21_carry_guards(const char *self)
{
    char buf[8192];
    ev_panic_release(NULL);
    check(1, "E21 ev_panic_release(NULL) returns");
    check(run_aborting_child(self, "--capture-null", buf, sizeof buf) &&
              strstr(buf, "captured a panic it never received") != NULL,
          "E21 ev_panic_capture(NULL) aborts and says why");
    check(run_aborting_child(self, "--reraise-null", buf, sizeof buf) &&
              strstr(buf, "never captured") != NULL,
          "E21 ev_panic_reraise(NULL) aborts and says why");
}

/* E22-E24 — the CATCH-ALL (E3, Brian 2026-11-12, option 1): `catch ptr null`
 * matches ANY exception. Each scenario releases what the pad received as what it
 * is: our panic ends its recovery; a foreign one goes back to its own runtime. */
void *ev_probe_catch_all(void (*fn)(void));

static void release_caught(void *exc)
{
    struct _Unwind_Exception *ue = (struct _Unwind_Exception *)exc;
    if (ue != NULL && ue->exception_class == EV_PANIC_CLASS) {
        ev_end_recover(exc);
    } else if (ue != NULL) {
        _Unwind_DeleteException(ue);
    }
}

static void e22_catch_all_catches_ours(void)
{
    static const int32_t want[] = {41};
    notes_reset();
    void *exc = ev_probe_catch_all(raise_math);
    check(exc != NULL && notes_are(want, 1), "E22 a catch-all catches our panic that no typed clause names");
    release_caught(exc);
}

static void e23_catch_all_catches_foreign(void)
{
    static const int32_t want[] = {41};
    notes_reset();
    void *exc = ev_probe_catch_all(ev_test_cxx_throw);
    check(exc != NULL && notes_are(want, 1), "E23 a catch-all catches a FOREIGN (C++) exception");
    check(exc != NULL && ((struct _Unwind_Exception *)exc)->exception_class != EV_PANIC_CLASS,
          "E23 and what it received is the foreign object, not ours");
    release_caught(exc);
}

static void e24_typed_clause_wins_before_catch_all(void)
{
    static const int32_t want[] = {40};
    notes_reset();
    void *exc = ev_probe_catch_all(raise_oob);
    check(exc != NULL && notes_are(want, 1), "E24 a typed clause before the catch-all still wins when it matches");
    release_caught(exc);
}

/* ── A3: the parity sweep ──────────────────────────────────────────────────*/

struct width_info {
    const char *name;
    long long min;
    long long max;
    int bits;
    int is_signed;
};

static const struct width_info widths[] = {
    {"i8", INT8_MIN, INT8_MAX, 8, 1},     {"i16", INT16_MIN, INT16_MAX, 16, 1},
    {"i32", INT32_MIN, INT32_MAX, 32, 1}, {"i64", INT64_MIN, INT64_MAX, 64, 1},
    /* An unsigned maximum travels as the bit pattern -1 and is cast back at the
     * call, which is the only way u64's max survives a `long long`. */
    {"u8", 0, 0xff, 8, 0},                {"u16", 0, 0xffff, 16, 0},
    {"u32", 0, 0xffffffffLL, 32, 0},      {"u64", 0, -1, 64, 0},
};

static const char *op_names[] = {"add", "sub", "mul", "div", "mod", "floordiv", "shl", "shr"};

static int parity_failures = 0;
static int parity_cases = 0;
static int parity_raises = 0;

/* Run ONE case on both sides and compare all three answers. */
static void parity_case(int w, int op, long long a, long long b)
{
    parity_cases++;
    case_width = w;
    case_op = op;
    case_a = a;
    case_b = b;

    c_raised = 0;
    c_message[0] = 0;
    c_value = 0;
    ev_probe_run_case();

    run_cxx_case();

    if (c_raised && ev_parity_raised) {
        parity_raises++;
    }
    if (c_raised != ev_parity_raised || (!c_raised && c_value != ev_parity_value) ||
        (c_raised && strcmp(c_message, ev_parity_message) != 0)) {
        printf("  FAIL  parity %s_%s(%lld, %lld): C {raised=%d, \"%s\", %lld} vs "
               "C++ {raised=%d, \"%s\", %lld}\n",
               op_names[op], widths[w].name, a, b, c_raised, c_message, c_value,
               ev_parity_raised, ev_parity_message, ev_parity_value);
        parity_failures++;
    }
}

/* The cases are the BOUNDARIES, because that is where two implementations of
 * one rule diverge. An interior case agrees by accident. */
static void a3_parity_sweep(void)
{
    const int n = (int)(sizeof widths / sizeof widths[0]);
    for (int w = 0; w < n; ++w) {
        const struct width_info *t = &widths[w];
        const long long bits = t->bits;

        parity_case(w, 0, t->max, 1);            /* add overflows at the top     */
        parity_case(w, 0, 1, 2);                 /* and agrees in the middle     */
        parity_case(w, 1, t->is_signed ? t->min : 0, 1); /* sub under the bottom */
        parity_case(w, 1, 5, 3);
        parity_case(w, 2, t->max, 2);            /* mul overflows                */
        parity_case(w, 2, 3, 4);
        parity_case(w, 3, 5, 0);                 /* divide by zero               */
        parity_case(w, 3, 7, 2);
        parity_case(w, 4, 5, 0);                 /* modulo by zero               */
        parity_case(w, 4, 7, 2);
        parity_case(w, 5, 7, 0);                 /* floor division by zero       */
        parity_case(w, 5, 7, 2);
        parity_case(w, 6, 1, bits);              /* shift by exactly the width   */
        parity_case(w, 6, 1, -1);                /* and by a negative count      */
        parity_case(w, 6, 1, 1);
        parity_case(w, 7, 4, bits);
        parity_case(w, 7, 4, 1);

        if (t->is_signed) {
            /* The three that only exist with a sign: the quotient of the
             * minimum by -1 is not representable, and floor division rounds
             * toward negative infinity rather than toward zero. */
            parity_case(w, 3, t->min, -1);
            parity_case(w, 4, t->min, -1);
            parity_case(w, 5, t->min, -1);
            parity_case(w, 5, -7, 2);
        }
    }
    /* The counts are printed because a sweep that compared nothing would
     * otherwise pass in silence, and a sweep where nothing RAISED would pass
     * while testing only the easy half. */
    printf("  ..    A3  %d cases compared, %d of them raising on both sides\n", parity_cases,
           parity_raises);
    check(parity_failures == 0, "A3  every C check agrees with its C++ template");
    check(parity_cases > 100 && parity_raises > 40,
          "A3  the sweep is not vacuous: it compared real cases, and real failures");
}

int main(int argc, char **argv)
{
    build_types();

    if (argc > 1 && strcmp(argv[1], "--unhandled") == 0) {
        note_to_stderr = 1;
        ev_probe_unhandled_with_cleanup();
        fprintf(stderr, "UNREACHED: an unhandled PANIC returned\n");
        return 2;
    }
    if (argc > 1 && strcmp(argv[1], "--unhandled-shim") == 0) {
        ev_panic_oob(7, 4);
    }
    if (argc > 1 && strcmp(argv[1], "--reraise-unhandled") == 0) {
        EvPanic *p = capture_on_thread(raise_math, 0, NULL);
        if (p != NULL) {
            ev_panic_reraise(p);
        }
        fprintf(stderr, "UNREACHED: an unhandled re-raise returned\n");
        return 2;
    }
    if (argc > 1 && strcmp(argv[1], "--capture-null") == 0) {
        (void)ev_panic_capture(NULL);
        fprintf(stderr, "UNREACHED: capturing NULL returned\n");
        return 2;
    }
    if (argc > 1 && strcmp(argv[1], "--reraise-null") == 0) {
        ev_panic_reraise(NULL);
    }
    if (argc > 1 && strcmp(argv[1], "--bind-payload") == 0) {
        ev_probe_bind_payload(raise_math);
        fprintf(stderr, "UNREACHED: binding a null payload returned\n");
        return 2;
    }

    e1_catch_exact();
    e2_catch_parent();
    e3_non_matching_clause_continues();
    e4_cleanup_order();
    e5_unhandled_aborts_with_stack_intact(argv[0]);
    e6_plain_frame_passthrough();
    e7_selector_names_the_right_clause();
    e8_foreign_runs_cleanups_never_catches();
    e9_envzn_through_cxx_frame();
    e10_two_images();
    e11_bounds_shim();
    e12_math_shim_caught_by_root();
    e12b_encoding_shim_caught_by_root();
    e13_null_shim();
    e14_unhandled_shim_reports_message(argv[0]);
    e15_binding_a_null_payload_is_loud(argv[0]);
    e16_oom_caught_by_parent();
    e17_carried_across_threads();
    e18_injected_check_carried();
    e19_first_sibling_wins();
    e20_reraise_unhandled(argv[0]);
    e21_carry_guards(argv[0]);
    e22_catch_all_catches_ours();
    e23_catch_all_catches_foreign();
    e24_typed_clause_wins_before_catch_all();
    a3_parity_sweep();

    if (failures) {
        printf("ehDriver: %d FAILED\n", failures);
        return 1;
    }
    printf("ehDriver: all scenarios passed\n");
    return 0;
}
