/* EV_personality.c — the Envzn personality routine and the two ends of a PANIC.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * The header is the source of truth for the surface and holds every public
 * contract; this file is the behaviour.
 *
 * WHAT THIS IS NOT. It is not a whole exception-handling system. The code
 * generator emits the exception table: the call-site table, the action chains
 * and the type table all come from each landing pad's own clauses. What lives
 * here is the meaning of the symbols in that table and the routine that reads
 * them back. Four small pieces plus a reader.
 *
 * FEW DEPENDENCIES, BY RULE. libc, libunwind and the kernel allocator only. The
 * hash is FNV-1a written out below and not the kernel's SipHash, because this
 * code runs mid-unwind, where every dependency is a way to fail while already
 * failing.
 *
 * FOREIGN EXCEPTIONS. Anything not stamped `ENVZ` is foreign: it has its
 * cleanups run and is never matched against a typed clause.
 *
 * THE CATCH-ALL. A null clause matches any exception, ours or foreign: it is
 * what an entry frame (`main`, `ev_thread_entry`) writes so nothing unwinds out
 * into C (Constitution I.M.ii(b.v)). For a foreign exception nothing is
 * stashed, because its object is not an EvPanic, so phase 2 walks the action
 * chain again for the catch-all.
 */
#include "EV_personality.h"
#include "EV_memory.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ── identity ──────────────────────────────────────────────────────────────*/

/* The contract is in EV_personality.h. */
uint64_t ev_type_hash(const char *name)
{
    /* FNV-1a, 64-bit. Twelve lines, no state, no allocation, no dependency. */
    uint64_t h = 14695981039346656037ULL; /* 0xcbf29ce484222325 */
    for (const unsigned char *p = (const unsigned char *)name; *p != 0; ++p) {
        h ^= (uint64_t)*p;
        h *= 1099511628211ULL;
    }
    return h;
}

/* The contract is in EV_personality.h. */
int ev_type_matches(const EvType *raised, const EvType *clause)
{
    /* The one class-chain walk in C: ev_is (EV_type.c), which every RECOVER clause and IS test uses. It
     * compares by name_hash and then the name, which is what stops a hash collision from firing the wrong
     * handler (worse than firing none), and what makes a descriptor from another image the same type. Its
     * lens arm never matches here: a clause names an error class. */
    return ev_is(raised, clause);
}

/* ── the two DWARF readers ─────────────────────────────────────────────────*/

/* The contract is in EV_personality.h. */
uint64_t ev_uleb128(const uint8_t **p)
{
    uint64_t result = 0;
    int shift = 0;
    uint8_t byte;
    do {
        byte = *(*p)++;
        if (shift < 64) {
            result |= ((uint64_t)(byte & 0x7f)) << shift;
        }
        shift += 7;
    } while ((byte & 0x80) != 0);
    return result;
}

/* The contract is in EV_personality.h. */
int64_t ev_sleb128(const uint8_t **p)
{
    int64_t result = 0;
    int shift = 0;
    uint8_t byte;
    do {
        byte = *(*p)++;
        if (shift < 64) {
            result |= ((int64_t)(byte & 0x7f)) << shift;
        }
        shift += 7;
    } while ((byte & 0x80) != 0);
    /* Sign-extend from the last group actually read. */
    if (shift < 64 && (byte & 0x40) != 0) {
        result |= -((int64_t)1 << shift);
    }
    return result;
}

/* ── the LSDA reader ───────────────────────────────────────────────────────
 *
 * The pointer encodings are DWARF's: the low nibble says how wide the value is,
 * the high nibble how to relocate it. Only the forms clang actually emits for a
 * landing pad are handled; anything else reads as absent, which surfaces as "no
 * handler here" rather than as a wild jump.
 */
#define DW_EH_PE_omit 0xff
#define DW_EH_PE_ptr 0x00
#define DW_EH_PE_uleb128 0x01
#define DW_EH_PE_udata2 0x02
#define DW_EH_PE_udata4 0x03
#define DW_EH_PE_udata8 0x04
#define DW_EH_PE_sleb128 0x09
#define DW_EH_PE_sdata2 0x0a
#define DW_EH_PE_sdata4 0x0b
#define DW_EH_PE_sdata8 0x0c
#define DW_EH_PE_pcrel 0x10
#define DW_EH_PE_indirect 0x80

/* Does:    reads one pointer in the DWARF encoding `enc` and advances `*p` past it.
   When:    reading an exception table's header and its call-site records.
   Expects: p: the cursor. enc: a DW_EH_PE_* encoding byte.
   Returns: the value, relocated as the encoding says; 0 for an omitted or unhandled form.
   Frees:   nothing.
   Fails:   never; an unhandled encoding reads as 0, which callers treat as absent.
   Panics:  never. */
static uintptr_t ev_read_encoded(const uint8_t **p, uint8_t enc)
{
    if (enc == DW_EH_PE_omit) {
        return 0;
    }
    const uint8_t *base = *p;
    uintptr_t value = 0;

    switch (enc & 0x0f) {
    case DW_EH_PE_ptr: {
        uintptr_t v;
        memcpy(&v, *p, sizeof v);
        *p += sizeof v;
        value = v;
        break;
    }
    case DW_EH_PE_uleb128:
        value = (uintptr_t)ev_uleb128(p);
        break;
    case DW_EH_PE_udata2: {
        uint16_t v;
        memcpy(&v, *p, sizeof v);
        *p += sizeof v;
        value = v;
        break;
    }
    case DW_EH_PE_udata4: {
        uint32_t v;
        memcpy(&v, *p, sizeof v);
        *p += sizeof v;
        value = v;
        break;
    }
    case DW_EH_PE_udata8: {
        uint64_t v;
        memcpy(&v, *p, sizeof v);
        *p += sizeof v;
        value = (uintptr_t)v;
        break;
    }
    case DW_EH_PE_sleb128:
        value = (uintptr_t)(intptr_t)ev_sleb128(p);
        break;
    case DW_EH_PE_sdata2: {
        int16_t v;
        memcpy(&v, *p, sizeof v);
        *p += sizeof v;
        value = (uintptr_t)(intptr_t)v;
        break;
    }
    case DW_EH_PE_sdata4: {
        int32_t v;
        memcpy(&v, *p, sizeof v);
        *p += sizeof v;
        value = (uintptr_t)(intptr_t)v;
        break;
    }
    case DW_EH_PE_sdata8: {
        int64_t v;
        memcpy(&v, *p, sizeof v);
        *p += sizeof v;
        value = (uintptr_t)(intptr_t)v;
        break;
    }
    default:
        return 0;
    }

    if (value != 0) {
        if ((enc & 0x70) == DW_EH_PE_pcrel) {
            value += (uintptr_t)base;
        }
        if ((enc & DW_EH_PE_indirect) != 0) {
            uintptr_t deref;
            memcpy(&deref, (const void *)value, sizeof deref);
            value = deref;
        }
    }
    return value;
}

typedef struct {
    const uint8_t *cs_ptr;      /* first call-site record                    */
    const uint8_t *cs_end;      /* one past the last                         */
    const uint8_t *action_tab;  /* the action chains, immediately after      */
    const uint8_t *ttype_base;  /* the type table's BASE; entries run back   */
    uint8_t ttype_enc;
    uint8_t cs_enc;
    uintptr_t lp_start;
} EvLsda;

/* Does:    reads an exception table's header into `out`.
   When:    once per frame, at the start of ev_personality.
   Expects: lsda: the frame's table. func_start: the function's first address. out: the result.
   Returns: nothing; `out` holds the landing-pad base, the type table and the call-site range.
   Frees:   nothing.
   Fails:   never; a missing type table is recorded as NULL.
   Panics:  never. */
static void ev_lsda_parse(const uint8_t *lsda, uintptr_t func_start, EvLsda *out)
{
    const uint8_t *p = lsda;

    uint8_t lpstart_enc = *p++;
    out->lp_start = func_start;
    if (lpstart_enc != DW_EH_PE_omit) {
        out->lp_start = ev_read_encoded(&p, lpstart_enc);
    }

    out->ttype_enc = *p++;
    out->ttype_base = NULL;
    if (out->ttype_enc != DW_EH_PE_omit) {
        uint64_t ttype_off = ev_uleb128(&p);
        out->ttype_base = p + ttype_off;
    }

    out->cs_enc = *p++;
    uint64_t cs_len = ev_uleb128(&p);
    out->cs_ptr = p;
    out->cs_end = p + cs_len;
    out->action_tab = p + cs_len;
}

/* Type-table entry `index`, 1-based, counted backwards from the base, which is
 * how the format puts the most-used entries closest to it.
 *
 * Does:    reads one entry of the type table.
 * When:    matching a clause, and testing for the catch-all.
 * Expects: l: the parsed table. index: a clause's filter.
 * Returns: the descriptor; NULL for a catch-all entry, an absent table or an index below 1.
 * Frees:   nothing.
 * Fails:   never; NULL is the answer.
 * Panics:  never. */
static const EvType *ev_ttype_at(const EvLsda *l, int64_t index)
{
    if (l->ttype_base == NULL || index <= 0) {
        return NULL;
    }
    size_t width;
    switch (l->ttype_enc & 0x0f) {
    case DW_EH_PE_udata2:
    case DW_EH_PE_sdata2:
        width = 2;
        break;
    case DW_EH_PE_udata4:
    case DW_EH_PE_sdata4:
        width = 4;
        break;
    case DW_EH_PE_udata8:
    case DW_EH_PE_sdata8:
        width = 8;
        break;
    default:
        width = sizeof(uintptr_t);
        break;
    }
    const uint8_t *entry = l->ttype_base - ((size_t)index * width);
    const uint8_t *cursor = entry;
    return (const EvType *)ev_read_encoded(&cursor, l->ttype_enc);
}

/* Does this action chain contain a cleanup? Filter 0 is the cleanup entry; a
 * chain of catch clauses alone means the frame has nothing to do on the way
 * past, and the unwinder should not stop in it.
 *
 * Does:    whether an action chain has a cleanup entry.
 * When:    phase 2, in a frame whose clauses did not match.
 * Expects: chain: the first action record.
 * Returns: 1 when a cleanup is present, 0 when not.
 * Frees:   nothing.
 * Fails:   never.
 * Panics:  never. */
static int ev_chain_has_cleanup(const uint8_t *chain)
{
    const uint8_t *action = chain;
    for (;;) {
        const uint8_t *p = action;
        int64_t filter = ev_sleb128(&p);
        const uint8_t *next_field = p;
        int64_t next = ev_sleb128(&p);
        if (filter == 0) {
            return 1;
        }
        if (next == 0) {
            return 0;
        }
        action = next_field + next;
    }
}

/* Is type-table entry `filter` the catch-all? It is a present entry that holds
 * 0. (A type table that is absent reads NULL too, so that is tested.)
 *
 * Does:    whether a clause is the catch-all.
 * When:    walking an action chain.
 * Expects: l: the parsed table. filter: the clause's filter.
 * Returns: 1 the catch-all, 0 not.
 * Frees:   nothing.
 * Fails:   never.
 * Panics:  never. */
static int ev_is_catch_all(const EvLsda *l, int64_t filter)
{
    return l->ttype_base != NULL && filter > 0 && ev_ttype_at(l, filter) == NULL;
}

/* The catch-all's filter in this action chain, or 0 when the chain has none.
 *
 * Does:    finds the catch-all clause in an action chain.
 * When:    phase 2 for a foreign exception, which has no stash.
 * Expects: l: the parsed table. chain: the first action record.
 * Returns: the filter, or 0.
 * Frees:   nothing.
 * Fails:   never; 0 is the answer.
 * Panics:  never. */
static int64_t ev_chain_catch_all(const EvLsda *l, const uint8_t *chain)
{
    const uint8_t *action = chain;
    for (;;) {
        const uint8_t *p = action;
        int64_t filter = ev_sleb128(&p);
        const uint8_t *next_field = p;
        int64_t next = ev_sleb128(&p);
        if (ev_is_catch_all(l, filter)) {
            return filter;
        }
        if (next == 0) {
            return 0;
        }
        action = next_field + next;
    }
}

/* ── the personality routine ───────────────────────────────────────────────*/

/* The contract is in EV_personality.h. */
_Unwind_Reason_Code ev_personality(int version, _Unwind_Action actions, uint64_t exceptionClass,
                                   struct _Unwind_Exception *ue, struct _Unwind_Context *ctx)
{
    /* Both guards come before anything is dereferenced, which is what lets the
     * unit test call this with nulls. */
    if (version != 1) {
        return _URC_FATAL_PHASE1_ERROR;
    }
    if (ctx == NULL || ue == NULL) {
        return _URC_FATAL_PHASE1_ERROR;
    }

    /* Ours, or foreign? A forced unwind counts as foreign however it is
     * stamped: it is a request to leave, not a panic to recover. */
    const int ours = (exceptionClass == EV_PANIC_CLASS) &&
                     ((actions & _UA_FORCE_UNWIND) == 0);

    const uint8_t *lsda = (const uint8_t *)_Unwind_GetLanguageSpecificData(ctx);
    if (lsda == NULL) {
        return _URC_CONTINUE_UNWIND; /* a frame with nothing to do */
    }

    const uintptr_t func_start = (uintptr_t)_Unwind_GetRegionStart(ctx);
    const uintptr_t ip = (uintptr_t)_Unwind_GetIP(ctx) - 1; /* the CALL, not the return */

    EvLsda l;
    ev_lsda_parse(lsda, func_start, &l);

    /* Find the call site covering the IP. */
    uintptr_t landing_pad = 0;
    uint64_t action_offset = 0;
    const uint8_t *p = l.cs_ptr;
    while (p < l.cs_end) {
        uintptr_t cs_start = ev_read_encoded(&p, l.cs_enc);
        uintptr_t cs_len = ev_read_encoded(&p, l.cs_enc);
        uintptr_t cs_lp = ev_read_encoded(&p, l.cs_enc);
        uint64_t cs_action = ev_uleb128(&p);

        if (ip >= func_start + cs_start && ip < func_start + cs_start + cs_len) {
            if (cs_lp != 0) {
                landing_pad = l.lp_start + cs_lp;
                action_offset = cs_action;
            }
            break; /* the table is ordered; the first cover is the only one */
        }
    }
    if (landing_pad == 0) {
        return _URC_CONTINUE_UNWIND;
    }

    if ((actions & _UA_SEARCH_PHASE) != 0) {
        /* Phase 1 asks one question: is there a handler here? A cleanup is not
         * a handler (action offset 0 means cleanup-only), and a foreign
         * exception is matched by a catch-all and by no typed clause. */
        if (action_offset == 0) {
            return _URC_CONTINUE_UNWIND;
        }
        if (!ours) {
            return ev_chain_catch_all(&l, l.action_tab + action_offset - 1) != 0 ? _URC_HANDLER_FOUND
                                                                                 : _URC_CONTINUE_UNWIND;
        }

        EvPanic *e = (EvPanic *)ue;
        const uint8_t *action = l.action_tab + action_offset - 1;
        for (;;) {
            const uint8_t *cursor = action;
            int64_t filter = ev_sleb128(&cursor);
            const uint8_t *next_field = cursor;
            int64_t next = ev_sleb128(&cursor);

            if (filter > 0) {
                const EvType *clause = ev_ttype_at(&l, filter);
                /* the clauses in their order: the first that matches wins, a
                 * typed one or the catch-all */
                if (ev_is_catch_all(&l, filter) || ev_type_matches(e->type, clause)) {
                    /* Stash for phase 2, which must not redo this walk: the
                     * two phases have to agree on the same pad and clause. */
                    e->handler_lp = landing_pad;
                    e->handler_sel = (int)filter;
                    return _URC_HANDLER_FOUND;
                }
            }
            if (next == 0) {
                break;
            }
            action = next_field + next;
        }
        return _URC_CONTINUE_UNWIND;
    }

    if ((actions & _UA_CLEANUP_PHASE) != 0) {
        int selector = 0;

        if ((actions & _UA_HANDLER_FRAME) != 0) {
            /* The frame phase 1 chose. Trust the stash and do not derive it
             * again: a second derivation is a second answer that can disagree.
             * A foreign exception has no stash: phase 1 matched it to the
             * catch-all only, so the catch-all is found again, and it is the
             * one answer the chain can give. */
            if (!ours) {
                selector = action_offset != 0
                               ? (int)ev_chain_catch_all(&l, l.action_tab + action_offset - 1)
                               : 0;
                if (selector == 0) {
                    return _URC_FATAL_PHASE2_ERROR;
                }
            } else {
                EvPanic *e = (EvPanic *)ue;
                landing_pad = e->handler_lp;
                selector = e->handler_sel;
            }
        } else if (action_offset != 0 &&
                   !ev_chain_has_cleanup(l.action_tab + action_offset - 1)) {
            /* Catch clauses only, none of which matched: nothing to do here. */
            return _URC_CONTINUE_UNWIND;
        }

        _Unwind_SetGR(ctx, __builtin_eh_return_data_regno(0), (uintptr_t)ue);
        _Unwind_SetGR(ctx, __builtin_eh_return_data_regno(1), (uintptr_t)selector);
        _Unwind_SetIP(ctx, landing_pad);
        return _URC_INSTALL_CONTEXT;
    }

    return _URC_CONTINUE_UNWIND;
}

/* ── the raise side ────────────────────────────────────────────────────────*/

#define EV_TRACE_FRAMES 64

typedef struct {
    int count;
    void *pc[EV_TRACE_FRAMES];
} EvTrace;

/* Does:    records one frame's program counter in the trace, while there is room.
   When:    _Unwind_Backtrace's callback, when a raise captures its trace.
   Expects: ctx: the frame. arg: the EvTrace being filled.
   Returns: _URC_NO_REASON, so the walk continues.
   Frees:   nothing.
   Fails:   never; frames past the trace's size are dropped.
   Panics:  never. */
static _Unwind_Reason_Code ev_trace_frame(struct _Unwind_Context *ctx, void *arg)
{
    EvTrace *t = (EvTrace *)arg;
    if (t->count < EV_TRACE_FRAMES) {
        t->pc[t->count++] = (void *)_Unwind_GetIP(ctx);
    }
    return _URC_NO_REASON;
}

/* THE FALLBACK SLOT.
 *
 * `ev_panic` allocates, and the allocation can fail exactly when the program is
 * out of memory, which is when a graceful shutdown matters most. One statically
 * allocated panic per thread costs no lock, and keeps the guarantee that a
 * PANIC is always a door to a soft exit. A second panic while the slot is still
 * in use has nowhere left to go and aborts. */
static _Thread_local EvPanic ev_fallback_slot;
static _Thread_local int ev_fallback_in_use;

/* `message` may be NULL or empty; `why` never is. An uncaught bounds panic that
 * says only "IndexOutOfBoundsError" tells the reader what they already knew:
 * the index and the length are the whole content of the report.
 *
 * Does:    writes the uncaught-PANIC line to standard error and aborts.
 * When:    a raise that no handler will catch, and other fatal ends of a panic.
 * Expects: type: the raised class, or NULL. message: the panic's words, or NULL. why: the reason it
 *          is fatal.
 * Returns: never.
 * Frees:   nothing.
 * Fails:   always: it aborts.
 * Panics:  never; it aborts. */
_Noreturn static void ev_report_and_abort_msg(const EvType *type, const char *message,
                                              const char *why)
{
    fputs("envzn: uncaught PANIC ", stderr);
    fputs((type != NULL && type->name != NULL) ? type->name : "<unknown type>", stderr);
    if (message != NULL && message[0] != '\0') {
        fputs(": ", stderr);
        fputs(message, stderr);
    }
    fputs(" — ", stderr);
    fputs(why, stderr);
    fputs("\n", stderr);
    fflush(stderr);
    abort();
}

/* Does:    reports an uncaught panic that has no message of its own, and aborts.
   When:    a raise no handler will catch.
   Expects: type: the raised class. why: the reason it is fatal.
   Returns: never.
   Frees:   nothing.
   Fails:   always: it aborts.
   Panics:  never; it aborts. */
_Noreturn static void ev_report_and_abort(const EvType *type, const char *why)
{
    /* At the raise site with the stack intact, which is the reason phase 1
     * exists. `fputs` and not `fprintf`: no allocation, no format parsing, on a
     * path that may be running out of memory. */
    ev_report_and_abort_msg(type, NULL, why);
}

/* The unwinder's own hook, for a foreign runtime that deletes our panic. This
 * file never calls `_Unwind_DeleteException` itself (a recover pad ends a
 * recovery through `ev_end_recover`), so this is politeness at the ABI boundary.
 *
 * Does:    ends a panic that a foreign runtime caught and deleted.
 * When:    the unwinder calls it through the panic header's cleanup pointer.
 * Expects: reason: unused. ue: the panic's header.
 * Returns: nothing.
 * Frees:   the panic and its trace (ev_end_recover).
 * Fails:   never.
 * Panics:  never. */
static void ev_panic_cleanup(_Unwind_Reason_Code reason, struct _Unwind_Exception *ue)
{
    (void)reason;
    ev_end_recover((EvPanic *)ue);
}

/* The one raise. `ev_panic` and the injected-check functions differ only in
 * what they put in `message`, so they share this and do not each carry a copy
 * of the allocate, stamp, capture and raise sequence.
 *
 * Does:    allocates a panic, fills it, captures its trace and starts the unwind.
 * When:    every raise in this file.
 * Expects: type: the raised class. payload: the Error instance, or NULL. message: the check's
 *          words, or NULL.
 * Returns: never.
 * Frees:   nothing. ev_end_recover frees the panic when a RECOVER ends.
 * Fails:   when no handler exists it reports at the raise site and aborts.
 * Panics:  always: this is the raise. */
_Noreturn static void ev_raise(const EvType *type, void *payload, const char *message)
{
    EvPanic *e = (EvPanic *)ev_memory__try_malloc(sizeof *e, 0);
    int from_fallback = 0;
    if (e == NULL) {
        if (ev_fallback_in_use) {
            ev_report_and_abort(type, "out of memory, and this thread's fallback slot is in use");
        }
        e = &ev_fallback_slot;
        ev_fallback_in_use = 1;
        from_fallback = 1;
    }
    (void)from_fallback;

    memset(e, 0, sizeof *e);
    e->header.exception_class = EV_PANIC_CLASS;
    e->header.exception_cleanup = ev_panic_cleanup;
    e->type = type;
    e->payload = payload;
    if (message != NULL) {
        size_t n = strlen(message);
        if (n >= EV_MESSAGE_MAX) {
            n = EV_MESSAGE_MAX - 1;
        }
        memcpy(e->message, message, n);
        e->message[n] = '\0';
    }

    /* The trace is captured here because by the time a RECOVER binds the error,
     * phase 2 has destroyed the frames it describes. Return addresses only:
     * turning them into names is `->stackTrace()`'s job. */
    EvTrace *trace = (EvTrace *)ev_memory__try_malloc(sizeof *trace, 0);
    if (trace != NULL) {
        trace->count = 0;
        _Unwind_Backtrace(ev_trace_frame, trace);
    }
    e->trace = trace;

    _Unwind_Reason_Code rc = _Unwind_RaiseException(&e->header);

    /* Only reached when nothing handled it. */
    ev_report_and_abort_msg(type, e->message,
                            rc == _URC_END_OF_STACK ? "no handler" : "the unwinder refused it");
}

/* The contract is in EV_personality.h. */
_Noreturn void ev_panic(const EvType *type, void *payload) { ev_raise(type, payload, NULL); }

/* ── the compiler-injected checks ──────────────────────────────────────────
 *
 * The descriptors are `const` and their hashes are written down, not computed
 * at load. A descriptor that had to be initialised at load could not be `const`,
 * and a mutable global reachable from the unwind path is a liability for one
 * saved multiplication per name. The digests are FNV-1a 64 over the names
 * beside them, the same value the compiler stamps on a catch clause. The native
 * test `personalityOracle` recomputes every one, so the table cannot drift from
 * the names.
 */
const EvType ev_type_error = {0x94d155f493c171a4ULL, "ENVZN:Error", NULL};
const EvType ev_type_index_oob = {0x27d162e723bc47b0ULL, "ENVZN:IndexOutOfBoundsError",
                                  &ev_type_error};
const EvType ev_type_math = {0xe0eeb0a3c5d48d7eULL, "ENVZN:MathError", &ev_type_error};
const EvType ev_type_encoding = {0xb5d1841692755b1bULL, "ENVZN:EncodingError", &ev_type_error};
const EvType ev_type_null = {0x2ff6fd333f6e0169ULL, "ENVZN:NullPointerException", &ev_type_error};
const EvType ev_type_resource_exhausted = {0x631fca9caeaccdd1ULL, "ENVZN:ResourceExhaustedError",
                                           &ev_type_error};
const EvType ev_type_oom = {0xf5430445bd8f3826ULL, "ENVZN:OutOfMemoryError",
                            &ev_type_resource_exhausted};

/* The message follows `IndexOutOfBoundsError.ev`'s documented pattern,
 * "index $1 out of bounds for length $2", so the text reads the same as that
 * class's own message. The contract is in EV_personality.h. */
_Noreturn void ev_panic_oob(int64_t index, int64_t bound)
{
    char msg[EV_MESSAGE_MAX];
    snprintf(msg, sizeof msg, "index %lld out of bounds for length %lld", (long long)index,
             (long long)bound);
    ev_raise(&ev_type_index_oob, NULL, msg);
}

/* The contract is in EV_personality.h. */
_Noreturn void ev_panic_math(const char *what)
{
    ev_raise(&ev_type_math, NULL, what != NULL ? what : "arithmetic error");
}

/* The contract is in EV_personality.h. */
_Noreturn void ev_panic_encoding(const char *what)
{
    ev_raise(&ev_type_encoding, NULL, what != NULL ? what : "text cannot take this form");
}

/* The contract is in EV_personality.h. */
_Noreturn void ev_panic_null(void) { ev_raise(&ev_type_null, NULL, "null handle dereferenced"); }

/* Out of memory, on the raise path (EV_memory.c built with EV_OOM_RAISE). The
 * panic itself comes from ev_memory__try_malloc, and from the fallback slot
 * when even that fails, so the raise never recurses. snprintf into a stack
 * buffer, as ev_panic_oob does. The contract is in EV_personality.h. */
_Noreturn void ev_panic_oom(size_t size)
{
    char msg[EV_MESSAGE_MAX];
    snprintf(msg, sizeof msg, "out of memory allocating %zu bytes", size);
    ev_raise(&ev_type_oom, NULL, msg);
}

/* ── binding what a recover pad received ───────────────────────────────────*/

/* The contract is in EV_personality.h. */
void *ev_recover_payload(struct EvPanic *e)
{
    if (e == NULL) {
        ev_report_and_abort(NULL, "a recover pad bound a panic it never received");
    }
    if (e->payload == NULL) {
        /* An injected check's panic has no Error instance to bind. A null
         * handed to a RECOVER would fail later and elsewhere, as an ordinary
         * null dereference with nothing to say about where it came from. */
        fputs("envzn: this PANIC was raised by a compiler-injected check before Error "
              "construction existed\n",
              stderr);
        ev_report_and_abort(e->type, e->message[0] != '\0' ? e->message : "(no message)");
    }
    return e->payload;
}

/* ── reading a panic without binding it (the entry frames' report) ─────────
 *
 * The two compiler-synthesized entry frames (Constitution I.M.ii(b.v): around
 * Main::start() and ThreadEntry::run()) report an uncaught Envzn error and end the
 * thread or the program. They must not abort on a null payload the way a
 * RECOVER's binding does (ev_recover_payload above): a panic an injected
 * check raised carries no Error instance, only its own words in `message`, and the
 * report prints those instead. Both read; neither ends the recovery. */

/* The contract is in EV_personality.h. */
void *ev_panic_payload(struct EvPanic *e)
{
    return e != NULL ? e->payload : NULL;
}

/* The contract is in EV_personality.h. */
const char *ev_panic_message(struct EvPanic *e)
{
    return e != NULL ? e->message : "";
}

/* ── the recover side ──────────────────────────────────────────────────────*/

/* The contract is in EV_personality.h. */
void ev_end_recover(struct EvPanic *e)
{
    if (e == NULL) {
        return; /* a pad that received nothing is harmless */
    }

    ev_free(e->trace);
    e->trace = NULL;

    /* The payload is not freed here: it is the Envzn `Error` instance, and its
     * lifetime belongs to the language. `RECOVER (MathError m)` binds it, and
     * the ordinary end of that binding drops it. */

    if (e == &ev_fallback_slot) {
        ev_fallback_in_use = 0;
        return;
    }
    ev_free(e);
}

/* ── carrying a panic to another thread ────────────────────────────────────
 *
 * A PANIC that escapes a PARALLEL body is recovered on the child thread by the
 * body's wrapper and raised again on the parent when the CONCURRENT block joins.
 * The pad that recovers it calls ev_panic_capture instead of ev_end_recover, so
 * the panic outlives the frame that recovered it; the scope holds it; the join
 * calls ev_panic_reraise, or ev_panic_release for a sibling's panic that loses
 * to the first.
 *
 * No reference count. A captured panic has exactly one owner at a time (the
 * child's pad, then the scope, then the joining thread's raise), so ownership
 * moves and nothing is shared. A count would only hide a second owner, which
 * would be a compiler defect.
 *
 * The panic itself is carried, not its `Error`: an injected check raises with a
 * null payload, which ev_recover_payload refuses by design, and the trace that
 * says where the child failed lives on the panic. */

struct EvPanic *ev_panic_capture(struct EvPanic *e)
{
    if (e == NULL) {
        ev_report_and_abort(NULL, "a pad captured a panic it never received");
    }
    if (e != &ev_fallback_slot) {
        return e;
    }

    /* The fallback slot is this thread's and dies with it; the captured panic
     * must not. If even this copy cannot be had, the out-of-memory panic it
     * carries is reported here, on the thread where it happened. */
    EvPanic *copy = (EvPanic *)ev_memory__try_malloc(sizeof *copy, 0);
    if (copy == NULL) {
        ev_report_and_abort_msg(e->type, e->message,
                                "out of memory carrying a panic to the joining thread");
    }
    memcpy(copy, e, sizeof *copy);
    e->trace = NULL;
    ev_fallback_in_use = 0;
    return copy;
}

/* The contract is in EV_personality.h. */
_Noreturn void ev_panic_reraise(struct EvPanic *e)
{
    if (e == NULL) {
        ev_report_and_abort(NULL, "re-raised a panic that was never captured");
    }
    /* A fresh unwind. The unwinder's private words and the phase-1 stash belong
     * to the raise that already ended; type, payload, message and the original
     * trace are kept, so the report names where the child failed. */
    e->header.private_1 = 0;
    e->header.private_2 = 0;
    e->handler_lp = 0;
    e->handler_sel = 0;

    _Unwind_Reason_Code rc = _Unwind_RaiseException(&e->header);

    /* Only reached when nothing handled it. */
    ev_report_and_abort_msg(e->type, e->message,
                            rc == _URC_END_OF_STACK ? "no handler" : "the unwinder refused it");
}

/* A captured panic that will not be raised again. The payload is not dropped,
 * for the reason ev_end_recover gives: a released panic's Error is the
 * language's to drop. The contract is in EV_personality.h. */
void ev_panic_release(struct EvPanic *e) { ev_end_recover(e); }
