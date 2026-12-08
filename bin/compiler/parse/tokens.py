# ─────────────────────────────────────────────────────────────────────────────
# compiler/parse/tokens.py — lexer + token taxonomy
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.parse.tokens
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Lexer and token definitions for the Envzn compiler. Owns the `TK`
#   enum (every token kind the parser recognises), the `KEYWORDS`
#   frozenset, the `Token` dataclass, and `tokenize()` — the lexer
#   state machine that converts source text into a Token stream.
#   Reports lex errors via the CES global `ces._ces`.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   `tokenize(source, source_file="")` walks `source` character by
#   character. The state machine handles `/"..."/` multi-line strings,
#   conventional `"..."` and `'...'` literals (with escape decoding),
#   numeric literals in decimal / hex (`0x`) / binary (`0b`) form,
#   the FOREIGN `{ … }` raw-text capture (depth-aware brace matching
#   with string / char / comment skipping so embedded C++ characters
#   don't confuse the matcher), `///`-prefixed doc comments, ordinary
#   `//` and `/* … */` comments, and the multi-char operator family
#   (`:=`, `=@`, `|+|`, `|&|`, `|-|`, `$=`, `$!`, `$#`, `$*`, `$(`,
#   `+=`, `-=`, `*=`, `/=`, `%=`, `<<`, `>>`, …).
#
#   `_check_no_numeric_literal_suffix` is the E8019 gate: it fires when
#   a numeric literal is followed by a C / Rust / C# numeric suffix
#   (`u`, `i64`, `f32`, `m`, …) — Envzn uses LHS-type-driven literal
#   polymorphism (constitution §28.3) and rejects the suffix idiom.
#
#   Doc comments emit one `DOC_COMMENT` token per `///` line during
#   tokenization. The post-tokenize collation pass at the end of
#   `tokenize` walks the token list, joins consecutive `DOC_COMMENT`
#   bodies, attaches them to the next declaration-introducing token via
#   `Token.doc_comment`, and drops the `DOC_COMMENT` tokens themselves
#   so the parser never sees them as syntax.
#
# ── Conventions ──────────────────────────────────────────────────────────────
#   Longest-match greedy lexing — every multi-char operator check
#   precedes its single-char component (`:=` before `=`, `->` before
#   `-`, `<<` before `<`, etc.). Numeric / identifier / keyword
#   tokenization classifies on the first character then consumes the
#   contiguous run; keyword classification happens after the run is
#   captured (lookup in `KEYWORDS`).
#
#   FOREIGN raw-text capture: when the lexer sees `FOREIGN {`, it
#   switches to a brace-matching mode that walks until the matching
#   `}`, skipping over string / char / comment content inside. The
#   captured content emits as a single `RAW_TEXT` token — passed
#   through to emit verbatim, never tokenised as C++.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   ─ Token taxonomy
#     class TK(str, Enum)                  — every token kind
#     KEYWORDS                             — reserved keyword frozenset
#     class Token                          — kind/value/line/col/doc_comment
#
#   ─ Lexer guards
#     _NUMERIC_LITERAL_SUFFIXES            — banned C/Rust/C# suffixes
#     _check_no_numeric_literal_suffix(...) — E8019 gate
#
#   ─ Lexer entry
#     tokenize(source, source_file="")     — public lex function
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.tokens — TK enum, KEYWORDS set, Token dataclass, tokenize().
The tokenizer reports lex errors via the CES global ces._ces.
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum

from compiler.common import ces
from compiler.common import primitives


# ── Token kinds ────────────────────────────────────────────────────────────────


class TK(str, Enum):
    # An aligned table: its columns are how it reads, so the formatter leaves it alone.
    # fmt: off
    KEYWORD        = "KEYWORD"
    IDENT          = "IDENT"
    STRING_LIT     = "STRING_LIT"
    INT_LIT        = "INT_LIT"
    # fmt: on
    # Raw C++ text captured by the lexer between `FOREIGN {` and the
    # matching `}`. The content is passed through to emit verbatim;
    # the parser consumes it as a single token rather than walking a
    # token stream of half-tokenised C++ (which can't be tokenised
    # reliably — `|`, `>>`, `<<`, etc. aren't Envzn tokens).
    RAW_TEXT = "RAW_TEXT"
    # Doc comment — a `///`-prefixed line whose body is captured as
    # documentation and attached to the next declaration. Plain `//`
    # comments stay invisible to the parser; `///` lines emit one
    # DOC_COMMENT token per line. Consecutive doc-comment lines
    # accumulate; the parser concatenates them when attaching to a
    # declaration's `doc_comment` field.
    DOC_COMMENT = "DOC_COMMENT"
    FLOAT_LIT = "FLOAT_LIT"
    # The SemVer tail of a `VERSION M.m.p` line — `-<pre-release>` and/or
    # `+<build>` written flush against the triple (`VERSION 3.0.2+2c`). Lexed
    # whole, because its identifiers are not Envzn tokens: build metadata is a
    # lowercase hex count with no padding (`+2c`, `+e`, `+264`), which read as
    # Envzn would split at its first letter, and a zero-padded one (`+000264`,
    # the shape builds wrote before 2026-11-13) is refused as octal (E1034).
    # Only ever produced right after a VERSION triple (`_version_tail_follows`).
    # An aligned table: its columns are how it reads, so the formatter leaves it alone.
    # fmt: off
    VERSION_TAIL   = "VERSION_TAIL"
    CHAR_LIT       = "CHAR_LIT"
    LBRACE         = "LBRACE"
    RBRACE         = "RBRACE"
    LPAREN         = "LPAREN"
    RPAREN         = "RPAREN"
    LBRACKET       = "LBRACKET"
    RBRACKET       = "RBRACKET"
    COMMA          = "COMMA"
    PIPE           = "PIPE"          # |   (Phase 1e — result-style RETURNS separator)
    COLON          = "COLON"
    QUESTION       = "QUESTION"
    DOT            = "DOT"
    ARROW          = "ARROW"         # ->
    ASSIGN         = "ASSIGN"        # =
    DEEP_ASSIGN    = "DEEP_ASSIGN"   # :=
    REBIND         = "REBIND"        # =@  (Bug #30 — non-owning rebind)
    SET_UNION      = "SET_UNION"     # |+| (Bug #28 — set algebra)
    SET_INTER      = "SET_INTER"     # |&| (Bug #28 — set algebra)
    SET_DIFF       = "SET_DIFF"      # |-| (Bug #28 — set algebra)
    PLUS_ASSIGN    = "PLUS_ASSIGN"   # +=
    MINUS_ASSIGN   = "MINUS_ASSIGN"  # -=
    STAR_ASSIGN    = "STAR_ASSIGN"   # *=
    SLASH_ASSIGN   = "SLASH_ASSIGN"  # /=
    PERCENT_ASSIGN = "PERCENT_ASSIGN"# %=
    PLUS           = "PLUS"          # +
    MINUS          = "MINUS"         # -
    STAR           = "STAR"          # *
    SLASH          = "SLASH"         # /
    FLOORDIV       = "FLOORDIV"      # ~/  (Part F floor division; `//` is a comment)
    WRAPADD        = "WRAPADD"       # &+  (wrapping/modular add — I.F.ii(a.iv))
    WRAPSUB        = "WRAPSUB"       # &-  (wrapping/modular subtract)
    WRAPMUL        = "WRAPMUL"       # &*  (wrapping/modular multiply)
    PERCENT        = "PERCENT"       # %
    EQ             = "EQ"            # ==
    NEQ            = "NEQ"           # !=
    APPROX         = "APPROX"        # ≈  U+2248  (number approximate-equality)
    NAPPROX        = "NAPPROX"       # ≉  U+2249  (number not-approximately-equal)
    LT             = "LT"            # <
    GT             = "GT"            # >
    LTE            = "LTE"           # <=
    GTE            = "GTE"           # >=
    QCOALESCE      = "QCOALESCE"     # ?? — NOT an operator; lexed only so the parser reports E1164
    AMP            = "AMP"           # &
    HASH           = "HASH"          # #
    CARET          = "CARET"         # ^   (power operator — right-assoc; NOT bitwise xor, which is the BXOR keyword)
    BANG           = "BANG"          # !   (postfix factorial; `!=` is lexed first as NEQ)
    ELLIPSIS       = "ELLIPSIS"      # ...
    DOUBLE_COLON   = "DOUBLE_COLON"  # ::
    PLUSPLUS       = "PLUSPLUS"      # ++  (Bug #11)
    MINUSMINUS     = "MINUSMINUS"    # --  (Bug #11)
    SEMICOLON      = "SEMICOLON"     # ;   (Bug #10 — only valid inside C-style FOR header)
    FAT_ARROW      = "FAT_ARROW"     # =>  (Bug #14 — reserved for ASSERT)
    # fmt: on
    # `$?` — multi-return discard slot. Lets a caller intentionally drop
    # a return position without inventing a throw-away local. Valid only
    # on the LHS of a multi-assign destructure. The standalone `$` or any
    # other `$X` form is rejected as E1003 (unexpected character).
    DISCARD = "DISCARD"  # $?
    # `$=` — Phase 4 pipe-return caller token. Inside the qualifying
    # THEN / ELSE / WHILE-DO body of a pipe-call condition, `$=` reads
    # the populated non-STATUS slot from the call result. RHS-only.
    PIPE_RESULT = "PIPE_RESULT"  # $=
    # `$!` — Phase 4 companion. Reads the STATUS slot's `message` field
    # (a String). Useful for logging the error in the ELSE arm. RHS-only.
    PIPE_STATUS = "PIPE_STATUS"  # $!
    # `$#` — multi-value pipe-XOR companion. Reads the STATUS slot's
    # `code` field (an int32 error code) inside a failure-branch body.
    PIPE_ERRCODE = "PIPE_ERRCODE"  # $#
    # `$*` / `$(` — Part E FOREIGN BIND owned-return markers. `$*` after a
    # `RETURNS String` marks a caller-owned return freed with `::free()`.
    # `$(` opens the named-freer form — `$(sqlite3_free())` — closed by the
    # ordinary `)`. Valid only in a FOREIGN BIND return position.
    OWNED_DEFAULT = "OWNED_DEFAULT"  # $*
    OWNED_NAMED = "OWNED_NAMED"  # $(
    EOF = "EOF"


KEYWORDS = {
    "CLASS",
    "EXTENDS",
    "METHOD",
    "RETURNS",
    "RETURN",
    "VOID",
    "IF",
    "THEN",
    "ELSE",
    "WHILE",
    "FOR",
    "TO",
    "UNTIL",
    "STEP",
    "IN",
    "AND",
    "OR",
    "XOR",
    "NOT",
    "TRUE",
    "FALSE",
    "MATCH",
    "WHEN",
    "NONE",
    "EMPTY",
    # FEATURE — reserved for `WHEN FEATURE "name"` conditional compilation
    # (Article V; held for future expansion — Brian, conformance disposition).
    "FEATURE",
    "ENUM",
    "INIT",
    "CREATE",
    # IDENTITY — compile-time reflection intrinsic. `IDENTITY(subject)` yields a
    # kernel `STRUCT Identity` populated by the compiler from static type +
    # binding facts (name/home/fullname/modifier/type-kind/generic/internal/
    # currentLens/lenses/blittable). The keyword is the ONLY producer of an
    # Identity — the developer cannot construct one. Family of CREATE/DUPLICATE
    # (uppercase value operators). See identity-reflection-design.md.
    "IDENTITY",
    # DUPLICATE — prefix value-operator producing a deep copy of its operand
    # (T -> T). Lowers to ENVZN::_ev_duplicate(operand): an owning handle
    # deep-clones its pointee, a value (value-class/struct/primitive)
    # value-copies. Replaces the per-collection `WHEN T IMPLEMENTS Cloneable`
    # copy ladder. Family of MOVE/CREATE (uppercase value operators).
    "DUPLICATE",
    "INTERFACE",
    "IMPLEMENTS",
    # V1 Part G: PRIMITIVE — top-level decl form for primitive types that
    # carry methods (and, in future, fields — e.g. complex_*). Parallels
    # CLASS / ENUM / STRUCT / INTERFACE. Methods inside a PRIMITIVE may
    # carry the type-param form `METHOD [T] name(...)` (gated to PRIMITIVE
    # blocks; CLASS continues to reject method-level generics).
    "PRIMITIVE",
    # V1 Part I template-qualifier meta-category atom: BLITTABLE = true-POD /
    # value-copyable types. Reserved (like PRIMITIVE) so it's recognized as a
    # qualifier atom, not a user type name. CLASS is already reserved.
    "BLITTABLE",
    # `PANIC` is the V1 spelling of the handleable/unwinding raise (#4 rename);
    # `THROW` is retained as a reserved word ONLY so the parser can emit a
    # targeted "renamed to PANIC" diagnostic — it no longer parses as a raise.
    "PANIC",
    "THROW",
    "BREAK",
    "CONTINUE",
    "DEFAULT",
    "STRUCT",
    "UNION",
    "im",  # imaginary-unit token (the `complex` value 0 + 1im); `i` stays a free identifier
    "PRIVATE",
    "VOLATILE",
    "SHARED",
    "PROTECTED",
    # PUBLIC — access modifier reserved for future expansion (Article V I.K(e);
    # held per Brian's conformance disposition).
    "PUBLIC",
    # `RECOVER` is the V1 spelling of the TRY-handler clause (#4 rename);
    # `CATCH` stays reserved ONLY for the "renamed to RECOVER" diagnostic.
    # `TRY` / `FINALLY` are unchanged.
    "TRY",
    "RECOVER",
    "CATCH",
    "FINALLY",
    "SUCCESS",
    "FAILURE",
    "PARTIAL_SUCCESS",
    # Bug #31: Optional presence test (`IS VALID` / `IS NOT VALID`) and
    # STATUS narrowing aliases (`IS OK` / `IS PARTIAL` paired with the
    # existing `IS SUCCESS` / `IS PARTIAL_SUCCESS`). `NONE` is the legacy
    # Optional spelling — kept as a working synonym.
    "VALID",
    "OK",
    "PARTIAL",
    "IS",
    "OF",
    "GROUP",
    # V1 Part F piece 4 — conversion operators. `CONVERSIONS Name { OPERATOR
    # AS/INTO (FROM <src>) RETURNS <tgt> { ... } }` declares conversions
    # (lowers to a C++ namespace); `x AS T` (lossy) / `x INTO T` (lossless)
    # are the use-site operators. See conversion-operators-design.md.
    "CONVERSIONS",
    "OPERATOR",
    "AS",
    "INTO",
    "FROM",
    # Namespaced free-function host. `NAMESPACE Name { METHOD ... }` declares a
    # stateless set of free functions (lowers to a C++ `namespace`; no instance),
    # called as `Name->method(args)` (like a singleton, but emits `Name::method`).
    "NAMESPACE",
    # Group 2 — control flow
    "DO",
    "REPEAT",
    # HOTLOOP — a bounds-check-HOISTING modifier on a counted FOR / WHILE (I.H):
    # the analyzer proves each affine array access in-range once up front, then
    # the body runs unchecked. Floor-safe (OOB still caught, just once per run).
    "HOTLOOP",
    # #67 (2026-08-18): LOOP has EXACTLY ONE form — `LOOP e IN c WITH INDEX i`,
    # collection iteration carrying the element's POSITION. Both clauses are
    # mandatory. The three prior forms are WITHDRAWN: the iterator-handle form
    # (I.H.iii(d)) named a kernel type whose surface is methods and carries no
    # position, and contradicted I.A.i(c.i)'s ban on phantom computed fields
    # (gh #158); the named for-in `LOOP x IN c` was `FOR ... IN` under another
    # name, an I.A.f one-obvious-way violation; the anonymous `LOOP $_ IN` never
    # tokenized (gh #159). Design: docs/specifications-implemented/loop-with-index-design.md
    "LOOP",
    # #69 (2026-08-18): LABEL — the prefix modifier that names a block or loop so
    # `BREAK <name>` / `CONTINUE <name>` can target it. Shape follows HOTLOOP: it
    # prefixes the statement rather than wrapping it, so the common case gains no
    # nesting. Spelled LABEL (not the design's NAMED, and not LABELED) — a noun
    # introducing a name, and the term Go/Java/Swift/JS all use, so a developer's
    # vocabulary transfers. Attaches to every loop form AND to a bare block; the
    # bare-block form is the structured early-exit ladder that replaces C's
    # `goto cleanup`. Design: docs/specifications-implemented/label-block-exit-design.md
    "LABEL",
    # `WITH` + `INDEX` are RESERVED SEPARATELY, not as one two-word token
    # (Brian, 2026-08-18). `WITH` stays open for future modifiers, and LOOP v3's
    # parallel form `LOOP a IN xs, b IN ys WITH INDEX i` keeps composing — which
    # is the whole reason `WITH INDEX` was chosen over the comma pair nine of
    # ten peer languages use. Neither word was a keyword before, and neither
    # appears as an identifier anywhere in the corpus (verified 2026-08-18).
    "WITH",
    "INDEX",
    # Failure-vocabulary (#4, assertion-family-design.md). The assertion
    # family — all three HALT on failure; the `!` suffix means "fires in
    # production" (always-on), NOT "halts". `ASSERT` is dev-only (stripped
    # under -prod); `ASSERT!` survives -prod; `UNREACHABLE!` is the
    # unconditional, diverging impossible-marker. The `!` fuses to the
    # keyword in the lexer (see the keyword-scan below) and is distinct from
    # postfix factorial `!` — these keywords are never integer operands.
    # Bare `UNREACHABLE` is reserved so the parser can hint "did you mean
    # `UNREACHABLE!`".
    "ASSERT",
    "ASSERT!",
    "UNREACHABLE!",
    "UNREACHABLE",
    # Reserved-only failure-vocabulary names (no V1 semantics; using any of
    # them fires a reserved-not-implemented diagnostic). `NO_RETURN` = the
    # verified-divergence method modifier deferred to V3 (no-return-design.md);
    # `FREEZE` / `POISON` / `FENCE` = faithful low-level LLVM vocabulary whose
    # names are claimed now so future features can adopt them and programs
    # can't bind them as identifiers.
    "NO_RETURN",
    "FREEZE",
    "POISON",
    "FENCE",
    # FOREACH — WITHDRAWN from V1 2026-08-18 (Brian) and reserved for V3.
    # It was specified as a bare SYNONYM of `FOR ... IN` (I.H.iii(a)), which is
    # the plainest violation of "one way to do things" in the language, and it
    # never lowered anyway (E9039, gh #160). `FOR ... IN` is the one spelling.
    # The keyword stays claimed so no program can bind it as an identifier and
    # so DESIGN_QUEUE #68 (strided `FOREACH ... STEP`) can adopt it post-LLVM.
    # NOTE: `STEP` is NOT reserved — it is a shipped feature of the counted
    # `FOR` range form (I.H.iii(b), stmt_control.py, smokes/forStepSmoke).
    "FOREACH",
    # §28.7: point-local debug aids. Bare statements (no args). Active only
    # under `-debug` (and not `-prod`); no-op otherwise. SNAPSHOT dumps the
    # in-scope variables at its location; STACKTRACE dumps the call chain.
    "SNAPSHOT",
    "STACKTRACE",
    # Group 3 — operators (nothing; # and ... are lexed as operators)
    # Bug #15: bit-pattern equality (== for ints; std::bit_cast for floats)
    "BEQUALS",
    "BNEQUALS",
    # Bug #17: bitwise + shift + rotate operators (9 total)
    "BAND",
    "BOR",
    "BXOR",
    "BNOT",
    "LSHIFT",
    "RSHIFT",
    "ASHIFT",
    "LROTATE",
    "RROTATE",
    # Group 5 — OOP
    "ABSTRACT",
    "FINAL",
    "OVERRIDE",
    "SELF",
    "SUPER",
    "CLEANUP",
    "DEPRECATED",
    "LAMBDA",
    # SINGLETON — class-prefix modifier marking a stateless single-instance
    # class (e.g. Math, Convert). Constrains the class to CONSTANT-only data
    # fields, no MODIFY methods, no INIT(), and no inheritance in either
    # direction. See ENVZN_CONSTITUTION.md §Singleton Classes
    # (rules E1099–E1103).
    "SINGLETON",
    # IMMUTABLE — class modifier (I.K.i(c), Brian 2026-11-23): no MODIFY method,
    # every field set in every INIT and never EMPTY, every field deeply immutable,
    # and every subclass IMMUTABLE too (E6114–E6118).
    "IMMUTABLE",
    # HIDDEN — class-prefix modifier (V1 #16) marking a concrete impl that
    # lives only behind an interface. A HIDDEN class name may appear solely
    # as the target of CREATE; every other type position is a compile error
    # (E1131). HIDDEN requires a non-empty IMPLEMENTS or EXTENDS (E1130).
    # See ENVZN_CONSTITUTION.md §11.10.
    "HIDDEN",
    # VALUE — class-prefix modifier marking a value-semantics class: the third
    # type-kind (`VALUE CLASS Name[T] IMPLEMENTS I {…}`). Value identity, stored
    # inline (not heap/handle), copied by value, IMPLEMENTS-but-not-EXTENDS.
    # Generalizes the number/complex value-classes + the DynamicString carve-out.
    # See ENVZN_CONSTITUTION.md §I.J (VALUE CLASS).
    "VALUE",
    # Bug #23: AUTO — method modifier that triggers compiler-generated
    # body emit. V1 restricted to `AUTO METHOD clone() RETURNS <Self> { }`.
    "AUTO",
    "DERIVED",  # I.P — a computed field: skipped on serialize,
    # computed by RESTORE on reconstruct (3C, serde)
    # MODIFY — method modifier prefix marking a method that mutates `*this`
    # (writes a self field directly, returns REFERENCE T, or transitively
    # calls a MODIFY method via a self-field chain). Methods without MODIFY
    # are read-only by default and emit C++ `const`. Required at the source;
    # the analyzer rejects writes through `*this` in non-MODIFY methods.
    "MODIFY",
    # Module system
    "VERSION",
    "MODULE",
    "ALIAS",  # #48: file-scoped dep import — `ALIAS Mod::Type` / `ALIAS Ns.func`
    "INTERNAL",
    "FOREIGN",
    # Bug #22: kernel-only inline binding to native C++ types.
    # `FOREIGN_TYPE (<cpp-type>) <field>` declares an opaque-from-Envzn
    # field whose layout matches the captured C++ type verbatim. The
    # `FOREIGN { ... }` block (statement or expression form) embeds raw
    # C++ inside an Envzn method body. Both restricted to ENVZN module.
    "FOREIGN_TYPE",
    # V1 Part E (FOREIGN BIND): `BIND` is the forward-declaration keyword —
    # `FOREIGN BIND fn(...)`, `FOREIGN BIND CONSTANT <type> <NAME>`, and
    # `FOREIGN_TYPE BIND opaque <Name>` / `FOREIGN_TYPE BIND (<cpp>) <Name>`.
    # `SETS_ERRNO(<sentinel>)` marks a binding whose failure is reported
    # through errno; the compiler emits an errno-snapshotting wrapper.
    # `LOAD` is a parameter modifier (FOREIGN BIND parameter slot only) that
    # declares a write-through out-parameter the C call fills. SHIPPED in V1
    # (constitution I.N(h.i); IV.A.ii(d)): three storage shapes — fill-buffer
    # value-array -> void*, FOREIGN_TYPE value -> X*, FOREIGN_TYPE pointer ->
    # X** — lowering per bind-spec.md §4.1.
    # `CALLED_BY_EMITTER` marks a FOREIGN BIND whose only caller is
    # compiler-synthesized C++ (e.g. `_value_array_throw_oob`, which the
    # emitter writes into every bounds check). It suppresses the
    # unused-FOREIGN warning, which can only see `FOREIGN::` call sites in
    # the .ev itself. Kernel-facing; a module has no emitter-reached binds.
    "BIND",
    "SETS_ERRNO",
    "LOAD",
    "CALLED_BY_EMITTER",
    # Bug #29: REFERENCE — non-owning class-instance reference. Legal only on
    # class instance fields (rejected on locals, params, return types, struct
    # fields, globals). Composes with PRIVATE/INTERNAL/PROTECTED/SHARED.
    #
    # 2026-05-13 (language_version 2.0): REFERENCE is redefined as a
    # reference under the reference checker. `REFERENCE T` is a non-owning,
    # immutable reference with statically-checked lifetime; works uniformly
    # across all T. Pairs with MUTABLE (below) for mutable references.
    "REFERENCE",
    # MUTABLE — paired with REFERENCE to mark a mutable reference:
    # `MUTABLE REFERENCE T` is an exclusive-write, non-owning reference,
    # SHIPPED with the v2 reference checker (constitution I.I.iv(a); the
    # =@ operator/LHS agreement of I.G; loan/borrow enforcement incl.
    # E6048). Reserved word at all language versions; using it as an
    # identifier is a tokenization error in 2.0 mode and already disallowed
    # in 1.x by general identifier-shape rules.
    "MUTABLE",
    # MOVE — RETIRED as a parameter marker (param-modes Phase 2,
    # 2026-10-01): a plain parameter owns. Still reserved, so the parser
    # can name it (E1164 `move_param`) instead of reading it as a type.
    "MOVE",
    # CONSTANT — class-level compile-time constant field modifier, SHIPPED
    # (constitution I.E(e)/(f)): literal RHS, primitive/String types only,
    # never reassigned; composes with PRIVATE/SHARED/INTERNAL in either
    # order (bare = public); does NOT compose with VOLATILE/PROTECTED/
    # REFERENCE/FOREIGN_TYPE. Kernel uses it throughout.
    "CONSTANT",
    # Bug #38: SYNCHRONIZED <mutex-expr> { ... } — scoped mutex acquire.
    # Lowers to a C++ block containing `std::lock_guard<std::mutex>` over
    # the mutex's `native` _cxxmutex field. Body executes with the lock
    # held; release is automatic on every exit path (RETURN, BREAK, THROW).
    "SYNCHRONIZED",
    # V1 Part H (2026-05-26, updated 2026-05-27): structured-concurrency
    # block keywords. CONCURRENT { ... } opens a structured scope — body
    # executes on the calling thread; each PARALLEL { ... } block within
    # the body spawns a task; the block does not exit until every spawned
    # task has joined or been cancelled; first-task failure cancels
    # siblings; the scope owns the lifetime of every Channel/Future/
    # cancellation token created inside. `currentTask` is reachable inside
    # any PARALLEL body. DETACHED CONCURRENT { ... } is deferred to V2 —
    # the keyword stays reserved (parser rejects with V2-reserved diagnostic).
    # Spec at ENVZN_CONSTITUTION.md §12 + §28.6.
    "CONCURRENT",
    "DETACHED",
    "PARALLEL",
    # V1 Part H.4.1 — concurrency-lifetime modifiers, reserved as keywords
    # (siblings of DETACHED) so the namespace is protected and the pair is
    # reusable across constructs: ATTACHED/DETACHED bind a scope or pool to
    # an enclosing CONCURRENT (cancel-on-unwind) or leave it independent;
    # LONG_LIVED/TEMPORARY pick a reused vs one-shot worker lifecycle. V1
    # WorkerPool is implicitly DETACHED + LONG_LIVED; real grammar (modifier
    # syntax on scopes/pools/other thread patterns) lands later. Reserved-
    # but-unused for now — no parser dispatch beyond DETACHED's V2 stub.
    "ATTACHED",
    "LONG_LIVED",
    "TEMPORARY",
    # V1 Part E Phase 8 — runtime-adjective family. Sticky type modifier
    # that propagates through the type system and gates certain operations
    # at compile time. UNSAFE is the first implemented adjective: prefixes
    # the primitive type names HANDLE / MUTEX / CONDVAR (e.g. UNSAFE.HANDLE)
    # which lower to a safety-wrapper C++ struct that null-checks before
    # dereference. DIRTY (Part C), SECRET, ENCRYPTED follow the same
    # family machinery — names reserved now so user code can't bind them.
    "UNSAFE",
    "DIRTY",
    "SECRET",
    "ENCRYPTED",
    # V1 Part I (template qualifier expressions — language_version 2.0):
    # mandatory `TEMPLATE: GIVEN TYPE T IS <constraint-list>:` preamble that
    # sits immediately above every templated CLASS. Spec lives in
    # ENVZN_CONSTITUTION.md (Division A). `EXCEPT` is the GROUP carve-out
    # keyword inside a constraint atom; `TYPE`/`TYPES` are the singular/
    # plural forms after `GIVEN`. AND / OR / IS already exist; AND in this
    # context is only legal inside `(X AND Y)` parens.
    "TEMPLATE",
    "GIVEN",
    "TYPE",
    "TYPES",
    "EXCEPT",
}

# #4: keywords whose trailing `!` fuses into the keyword token (`ASSERT!`,
# `UNREACHABLE!`) — see the keyword-scan in `tokenize`. The `!` means
# "fires in production" (always-on), not factorial.
_BANG_FUSED_KEYWORDS = frozenset({"ASSERT", "UNREACHABLE"})

# #5: the C-ABI boundary types — `C.size_t`, `C.ssize_t`, `C.long`,
# `C.unsignedLong`, `C.mode_t`. Each is ONE atomic reserved word that happens to contain a
# dot; **`C` is not a namespace** (Brian, 2026-08-06). The keyword-scan in
# `tokenize` fuses `C` + `.` + tail into a single KEYWORD token, but ONLY on an
# exact match against this set — every other `C.<word>` falls through and lexes
# as IDENT DOT IDENT exactly as before, so `CLASS C` and any `C.field`
# expression are untouched. Derived from primitives.py so the names live in one
# place (the `c_abi` kind), never hand-listed here.
_DOT_FUSED_KEYWORDS: frozenset[str] = frozenset(
    p.name for p in primitives.all_active() if p.kind == "c_abi"
)


@dataclass
class Token:
    kind: TK
    value: str
    line: int
    col: int
    # END POSITION — #15 Phase 1, the ratified spike-2 decision.
    #
    # RECORDED HERE, NEVER DERIVED. `col + len(value)` is wrong for 2.92% of the
    # corpus (7,136 / 244,471 tokens, re-measured at HEAD): every char literal,
    # ~99% of string literals, ~11% of integer literals. For an escaped string it
    # is not merely wrong but NON-INVERTIBLE — source `"\n"` is 4 characters, its
    # value is 1, and no rule over the value recovers the extent. A "carve-out"
    # would mean re-lexing at every span site.
    #
    # Defaulted to 0 so an unpopulated token reads as a POINT (Phase 1 keeps
    # every consumer working); the lexer fills them where `start_col` and the
    # running `col` are both in hand, which is where the true extent is free.
    end_line: int = 0
    end_col: int = 0
    # LITERAL FORMAT — the source BASE of a numeric literal, when it was not
    # decimal. "" (decimal) | "hex" | "bin". Recorded because the lexer converts
    # the payload to a decimal string the moment it scans it
    # (`str(int(hex_chars, 16))` below), which throws the base away at the very
    # first stage: by the time anything downstream sees `0x3F` it is the string
    # "63" and no consumer can tell it from a decimal 63. A developer who wrote a
    # MASK wrote it in hex for a reason — `0x3F` says "six bits", `63` says
    # nothing — and emitting the decimal form into C++ loses that intent at
    # exactly the sites where it carries the most meaning (codecs, bit layouts,
    # UTF-8 encoders). Carried Token -> IntLit -> IrIntLit -> emitter.
    # (2026-08-25, Brian: "we need to pass through the hex value directly".)
    fmt: str = ""
    # The SOURCE DIGITS of that literal, `0x`/`0b` prefix removed and `_`
    # separators stripped, exactly as written otherwise: "0A" for `0x0A`, "3F"
    # for `0x3F`. Empty when `fmt` is "".
    #
    # WHY THE DIGITS AND NOT JUST THE BASE. Rebuilding the text from the VALUE
    # (`f"0x{v:X}"`) is lossy in two ways that both matter for the literals people
    # write in hex: it drops leading zeros (`0x0A` -> `0xA`) and it forces a case.
    # Measured over kernel/src at the time this was written: 186 occurrences
    # across 35 distinct literals would have changed spelling, and they are almost
    # entirely the byte-width-padded forms (`0x0A` 20x, `0x0F` 16x, `0x00` 11x)
    # where the padding IS the meaning. Underscores go because C++'s digit
    # separator is `'`, not `_`; nothing else is touched.
    digits: str = ""
    # WIDTH IN BITS that the literal's WRITTEN FORM commits to. Recorded at the
    # only moment it is knowable — the lexer holds the source text, and every
    # stage after this sees an `int`.
    #
    #   hex      len(digits) * 4   `0x0A` -> 8,  `0x3F` -> 8,  `0xFFFF` -> 16
    #   binary   len(digits)       `0b1010` -> 4
    #   decimal  value.bit_length()  — a decimal spelling commits to NO positional
    #            width, so the value is the only honest measure. `255` -> 8.
    #
    # This is deliberately the WRITTEN width, not the value's: `0x00000000` is 32
    # bits because the developer wrote 32 bits' worth of zeros, and `0x0A` is 8
    # because the padding says "one byte". Value-fit and written-width disagree on
    # 7 of the 954 hex literals in kernel/src, all of them padded forms where the
    # padding is the intent. (2026-08-25, Brian: "carry written-width".)
    bits: int = 0
    # Doc-comment(s) immediately preceding this token, joined by newlines.
    # Populated by the post-tokenize doc-comment collation pass below;
    # empty string when no `///`-prefixed lines preceded this token.
    # The parser reads `tok.doc_comment` at declaration-construction sites
    # and attaches it to the resulting AST node's `doc_comment` field.
    doc_comment: str = ""


# C / C++ / Rust / C# numeric-literal suffixes. Envzn does not use any of
# them — the LHS type provides the shape via literal polymorphism (§28.3) —
# so when the lexer sees a digit run immediately followed by one of these
# patterns it fires E8019 at the suffix's start rather than letting the
# parser misdiagnose downstream (which it will: the suffix lexes as a
# stray IDENT and the parser then trips on the next real statement).
_NUMERIC_LITERAL_SUFFIXES: frozenset[str] = frozenset(
    {
        # C-style integer suffixes (case variants).
        "u",
        "U",
        "l",
        "L",
        "ll",
        "LL",
        "Ll",
        "lL",
        "ul",
        "Ul",
        "uL",
        "UL",
        "lu",
        "lU",
        "Lu",
        "LU",
        "ull",
        "uLL",
        "Ull",
        "ULL",
        "uLl",
        "ulL",
        "llu",
        "LLu",
        "llU",
        "LLU",
        "lLu",
        "Llu",
        # C-style float suffixes.
        "f",
        "F",
        # Rust-style integer width suffixes.
        "u8",
        "u16",
        "u32",
        "u64",
        "u128",
        "usize",
        "i8",
        "i16",
        "i32",
        "i64",
        "i128",
        "isize",
        # Rust-style float width suffixes.
        "f32",
        "f64",
        # C# decimal / byte / short and D long-double.
        "m",
        "M",
    }
)


@dataclass
class _LexSpan:
    """A bare span for a LEXER diagnostic, so it can pass `at=` like every other
    reporter (#15).

    `ces.span_of` is duck-typed — it reads `.line/.col/.end_line/.end_col` off
    whatever it is handed and never raises — so a diagnostic does NOT need an AST
    node to carry a range. It needs the four numbers, and the scanner has them:
    it knows where a literal started and where it stopped.

    That matters because gh #211 records 23 lexer sites rendering zero-width
    spans, blocked on `Token` having no end position. True of `Token`; not true
    of the lexer. Any of those sites can pass one of these instead, computed from
    the coordinates already in hand at the point of failure.
    """

    line: int
    col: int
    end_line: int
    end_col: int


def _check_no_numeric_literal_suffix(
    source: str, i: int, line: int, col: int, source_file: str
) -> None:
    """Does:    rejects a C / C++ / Rust / C# suffix written right after a numeric literal.
    When:    tokenize, just after it lexes an INT_LIT or FLOAT_LIT.
    Expects: source: the whole source text. i: the index just past the literal. line, col: the
             position of that index. source_file: the file, for the diagnostic.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when the next character is not a letter or `_`, or when the run of
             letters, digits and `_` there is not a known suffix: that run lexes normally on the
             next iteration as an IDENT or KEYWORD, and any real error is the parser's to
             surface.
    Errors:  E8019, fatal, so the build fails, when the run is a known suffix (`u`, `L`, `f`,
             ...); with no CES engine, a SyntaxError.

    Envzn relies on literal polymorphism, the left-hand type driving the literal's shape
    (§28.3), and rejects the suffix idiom.
    """
    if i >= len(source):
        return
    ch = source[i]
    if not (ch.isalpha() or ch == "_"):
        return
    # Capture the contiguous alphanumeric / underscore run.
    j = i
    while j < len(source) and (source[j].isalnum() or source[j] == "_"):
        j += 1
    suffix = source[i:j]
    if suffix in _NUMERIC_LITERAL_SUFFIXES:
        if ces._ces:
            ces._ces.report_fatal(
                8019, source_file, line, col, at=_LexSpan(line, col, line, col + (j - i))
            )
        raise SyntaxError(
            f"Line {line}, col {col}: numeric literal followed by C/Rust-style "
            f"suffix `{suffix}` — Envzn uses LHS-type-driven literal "
            f"polymorphism (§28.3); drop the suffix."
        )


def _scan_exponent(
    source: str, i: int, line: int, col: int, start_col: int, source_file: str = ""
) -> "tuple[str, int, int]":
    """Does:    scans an optional scientific-notation exponent `(e|E)[+|-]?dec_digits` at
             `source[i]` (constitution I.C.e).
    When:    tokenize, at both places it finishes a float literal (after a fraction, and the
             no-dot `1e5` form).
    Expects: source: the whole source text. i: the index just past the mantissa. line, col: the
             position of that index. start_col: the column where the literal began, for the
             diagnostic span. source_file: the file, for the diagnostic.
    Returns: `(exp_lexeme, new_i, new_col)`. `exp_lexeme` is "" and i, col come back unchanged
             when `source[i]` is not `e` / `E`; otherwise it is `e` / `E`, the optional sign and
             the digits, underscores stripped as the int and fraction scans do.
    Mutates: nothing.
    Fails:   never quietly: a malformed exponent is a lex error.
    Errors:  E1174 (situation dangling_exponent) through report_error when the `e` has no digit
             after its optional sign (`1e`, `1e+`, `1eX`), then a SyntaxError. E1028, fatal, so
             the build fails, for two underscores in a row or a trailing `_`. With no CES
             engine, a SyntaxError for each.

    A dangling exponent is a malformed-literal lex error, matching the sibling underscore and
    trailing-dot errors (Python and Rust do the same). The `e` is only ever an exponent marker
    on a numeric literal: Envzn has no `<number><identifier>` juxtaposition (verified: 0 sites
    in the tree).
    """
    if i >= len(source) or source[i] not in ("e", "E"):
        return "", i, col
    out = [source[i]]  # the 'e' / 'E'
    j = i + 1
    cj = col + 1
    if j < len(source) and source[j] in ("+", "-"):
        out.append(source[j])
        j += 1
        cj += 1
    if j >= len(source) or not source[j].isdigit():
        if ces._ces:
            ces._ces.report_error(
                1174,
                source_file,
                line,
                start_col,
                at=_LexSpan(line, start_col, line, cj),
                situation="dangling_exponent",
            )
        raise SyntaxError(
            f"Line {line}, col {start_col}: malformed float literal — exponent "
            f"has no digits (write e.g. `1e5` / `1.5e-3`, not `{''.join(out)}`)."
        )
    last_was_underscore = False
    while j < len(source) and (source[j].isdigit() or source[j] == "_"):
        ch = source[j]
        if ch == "_":
            if last_was_underscore:
                # E1028 (parse:numeric-underscore) already carried the exact
                # rule — "numeric-literal underscore must appear between
                # digits" — with an example, a remedy and I.D, but had NO fire
                # site anywhere in the compiler. The lexer hand-wrote the same
                # rule as prose instead, so the developer got neither the code
                # nor the remedy and the entry sat dormant.
                if ces._ces:
                    ces._ces.report_fatal(
                        1028, source_file, line, cj, at=_LexSpan(line, cj, line, cj + 1)
                    )
                raise SyntaxError(
                    f"Line {line}, col {cj}: malformed float literal — "
                    f"underscores must appear between digits."
                )
            last_was_underscore = True
        else:
            out.append(ch)
            last_was_underscore = False
        j += 1
        cj += 1
    if last_was_underscore:
        if ces._ces:
            ces._ces.report_fatal(
                1028, source_file, line, start_col, at=_LexSpan(line, start_col, line, cj)
            )
        raise SyntaxError(
            f"Line {line}, col {start_col}: float literal exponent ends with "
            f"`_` — underscores must appear between digits."
        )
    return "".join(out), j, cj


# ── Lexer ──────────────────────────────────────────────────────────────────────

# Kinds whose `Token.value` is DECODED and therefore shorter/different from the
# source lexeme — the exact set spike 2 measured as underivable (2.92% of the
# corpus). `_push` never derives an end for these.
_VALUE_NOT_SOURCE = frozenset(
    {
        TK.STRING_LIT,
        TK.CHAR_LIT,
        TK.INT_LIT,
        TK.FLOAT_LIT,
        TK.DOC_COMMENT,
    }
)


def _version_tail_follows(tokens: list, source: str, i: int) -> bool:
    """Does:    tests whether the `+` or `-` at `source[i]` starts a SemVer tail.
    When:    tokenize, on every `+` / `-`, before treating it as an operator.
    Expects: tokens: the tokens pushed so far. source: the whole source text. i: the index of
             the sign.
    Returns: True when the tokens so far end in `VERSION <int> . <int> . <int>`, the sign
             touches the last digit (no space: `VERSION 1.2.3 - x` is not a version), and a
             letter or digit follows it; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if len(tokens) < 6 or i == 0 or not source[i - 1].isdigit():
        return False
    if i + 1 >= len(source) or not source[i + 1].isalnum():
        return False
    keyword, major, dot1, minor, dot2, patch = tokens[-6:]
    return (
        keyword.kind == TK.KEYWORD
        and keyword.value == "VERSION"
        and major.kind == TK.INT_LIT
        and dot1.kind == TK.DOT
        and minor.kind == TK.INT_LIT
        and dot2.kind == TK.DOT
        and patch.kind == TK.INT_LIT
    )


# ── Escape sequences: ONE set for "…" and '…' (I.C, unified 2026-11-30) ──────
# A string literal and a char literal decode the same escapes, so a code point
# can be written by number in either: the controls, the two quotes and the
# backslash, and \xHH / \uHHHH / \UHHHHHHHH over the full scalar range. Before
# the unification a string took six of these and a char took all of them, while
# a char literal silently read an unknown escape `\q` as `q`.
_SIMPLE_ESCAPES = {
    "n": "\n",
    "t": "\t",
    "r": "\r",
    "0": "\0",
    "v": "\v",
    "f": "\f",
    "\\": "\\",
    '"': '"',
    "'": "'",
}
_CODE_POINT_ESCAPES = {"x": 2, "u": 4, "U": 8}


def _decode_escape(source: str, i: int) -> "tuple[str | None, int]":
    """Does:    decodes the escape whose letter is at `source[i]`, just past the backslash, for
             string and char literals alike (I.C, one set since 2026-11-30).
    When:    tokenize, for each backslash inside a `"..."` string or a `'...'` char literal.
    Expects: source: the whole source text. i: the index just past the backslash.
    Returns: `(the character, the index past the escape)`; or `(None, i + 1)` when the escape is
             not one of the set: an unknown letter, end of input, a short or non-hex code point,
             one past U+10FFFF, or one inside the surrogates.
    Mutates: nothing.
    Fails:   returns None for the character on a bad escape; the caller reports it.
    Errors:  never.
    """
    esc = source[i] if i < len(source) else ""
    if esc in _SIMPLE_ESCAPES:
        return _SIMPLE_ESCAPES[esc], i + 1
    if esc in _CODE_POINT_ESCAPES:
        n = _CODE_POINT_ESCAPES[esc]
        digits = source[i + 1 : i + 1 + n]
        if len(digits) == n and all(ch in "0123456789abcdefABCDEF" for ch in digits):
            cp = int(digits, 16)
            if cp <= 0x10FFFF and not 0xD800 <= cp <= 0xDFFF:
                return chr(cp), i + 1 + n
        return None, i + 1
    return None, i + 1


def tokenize(source: str, source_file: str = "") -> list[Token]:
    """Does:    lexes `source` into a Token list, each token stamped with its end, with runs of
             `///` doc comments folded onto the token that follows them.
    When:    parse/driver.parse_source_files and driver/single_file.compile_file, before
             parse; driver/kernel_paths and driver/mono_oracle; parse/kernel_scan.scan.
    Expects: source: the text of one `.ev` file (or of `ENVZN.headers`). source_file: its path,
             for diagnostics, or "".
    Returns: the tokens, ending in EOF. DOC_COMMENT tokens are not in it: each run of them
             becomes the next token's `doc_comment`, and a run at end of file is dropped.
    Mutates: nothing outside the returned list.
    Fails:   never quietly: every lex error is reported.
    Errors:  E1002, E1003, E1014, E1015, E1028, E1033, E1034, E8002, E8003, E8009 and E8019
             (through _check_no_numeric_literal_suffix), each fatal, so the build fails; E1174
             through report_error (via _scan_exponent too). Each is followed by a SyntaxError
             located in its message, which is all that is raised when no CES engine is active.
    """
    tokens: list[Token] = []
    i, line, col = 0, 1, 1

    def _push(t: Token) -> None:
        """Does:    appends a token, stamping its end from the scanner's live position
                 (#15 Phase 1).
        When:    tokenize, for every token it makes.
        Expects: t: a Token whose start `line` / `col` are set.
        Returns: nothing.
        Mutates: t: sets `end_line` / `end_col`. tokenize's `tokens` list: appends t.
        Fails:   when the scanner has not yet moved past the token, an end that cannot be
                 derived collapses to a point (a decoded literal: STRING_LIT, CHAR_LIT, INT_LIT,
                 FLOAT_LIT, DOC_COMMENT) rather than a negative-width or invented range.
        Errors:  never.

        Every `Token(...)` in tokenize is built AFTER the scanner has consumed the lexeme, so
        `line`/`col` at push time ARE the end: the true extent, free, as spike 2 argued. Reading
        them through a closure means a new token form cannot silently ship without an end: it
        goes through here or it is not a token. For a token pushed before advancing whose value
        is its source text verbatim (operators, punctuation, `$?`, `...`, fused keywords),
        `col + len(value)` is exact. A decoded literal has no rule over its value that recovers its
        extent (an escaped newline in quotes is 4 source chars and 1 value char, `0x1F` is 4
        and 2), so it gets a point.
        """
        if (line, col) > (t.line, t.col):
            t.end_line, t.end_col = line, col  # scanner already past it
        elif t.kind not in _VALUE_NOT_SOURCE:
            # This branch pushes before advancing. For these kinds the VALUE IS
            # THE SOURCE TEXT verbatim — operators, punctuation, `$?`, `...`,
            # fused keywords — so `col + len(value)` is exact, not a guess.
            t.end_line, t.end_col = t.line, t.col + len(t.value)
        else:
            # A literal whose value is DECODED (spike 2): `"\n"` is 4 source
            # chars and 1 value char, `0x1F` is 4 and 2. There is no rule over
            # the value that recovers the extent, so refuse to invent one and
            # leave a point. Every such site already advances first, so this is
            # a guard against a future one that does not — it degrades to a
            # point instead of recording a wrong range.
            t.end_line, t.end_col = t.line, t.col
        tokens.append(t)

    while i < len(source):
        c = source[i]

        # A SemVer tail flush against a `VERSION M.m.p` triple (SemVer §9, §10):
        # `-` starts a pre-release, `+` the build metadata. Both are runs of
        # `[0-9A-Za-z-]` identifiers joined by `.`, and only here are they one token.
        if c in "+-" and _version_tail_follows(tokens, source, i):
            start_col = col
            j = i + 1
            while j < len(source) and (source[j].isalnum() or source[j] in ".-+"):
                j += 1
            col += j - i
            version_tail = source[i:j]
            i = j
            _push(Token(TK.VERSION_TAIL, version_tail, line, start_col))
            continue

        if c in " \t\r":
            i += 1
            col += 1
            continue

        if c == "\n":
            i += 1
            line += 1
            col = 1
            continue

        # /"..."/" multi-line string (check before // comment and / single-char)
        if c == "/" and i + 1 < len(source) and source[i + 1] == '"':
            start_col = col
            start_line = line
            i += 2
            col += 2  # consume /"
            chars: list[str] = []
            while i < len(source):
                if source[i] == '"' and i + 1 < len(source) and source[i + 1] == "/":
                    i += 2
                    col += 2  # consume "/
                    break
                if source[i] == "\n":
                    chars.append("\n")
                    i += 1
                    line += 1
                    col = 1
                else:
                    chars.append(source[i])
                    i += 1
                    col += 1
            _push(Token(TK.STRING_LIT, "".join(chars), start_line, start_col))
            continue

        if c == "/" and i + 1 < len(source) and source[i + 1] == "/":
            # Distinguish `///` (doc comment — captured as DOC_COMMENT
            # token and attached to next declaration) from `//` (regular
            # line comment — discarded). Doc-comment body is the line
            # contents after the `///` prefix, stripped of leading space.
            if i + 2 < len(source) and source[i + 2] == "/":
                start_col = col
                start_line = line
                i += 3
                col += 3
                # Optional single space after `///` (idiomatic style).
                if i < len(source) and source[i] == " ":
                    i += 1
                    col += 1
                body_chars: list[str] = []
                while i < len(source) and source[i] != "\n":
                    body_chars.append(source[i])
                    i += 1
                    col += 1
                _push(Token(TK.DOC_COMMENT, "".join(body_chars), start_line, start_col))
                continue
            while i < len(source) and source[i] != "\n":
                i += 1
            continue

        # /* */ block comment
        if c == "/" and i + 1 < len(source) and source[i + 1] == "*":
            i += 2
            col += 2
            while i < len(source):
                if source[i] == "\n":
                    i += 1
                    line += 1
                    col = 1
                elif source[i] == "*" and i + 1 < len(source) and source[i + 1] == "/":
                    i += 2
                    col += 2
                    break
                else:
                    i += 1
                    col += 1
            continue

        if c == '"':
            start_col = col
            start_line = line
            i += 1
            col += 1
            chars = []
            # Subgroup 8 (8009): regular "..." string literals do not span
            # lines — the catalog says use /"…"/ for multi-line. Track whether
            # we encountered a literal newline so we report once.
            multiline_fired = False
            while i < len(source) and source[i] != '"':
                if source[i] == "\\":
                    esc_col = col
                    decoded, after = _decode_escape(source, i + 1)
                    if decoded is None:
                        # Subgroup 8 (8003): invalid escape sequence.
                        if ces._ces:
                            ces._ces.report_fatal(
                                8003,
                                source_file,
                                line,
                                esc_col,
                                at=_LexSpan(line, esc_col, line, esc_col + (after - i)),
                            )
                        decoded = source[i + 1 : after]
                    chars.append(decoded)
                    col += after - i
                    i = after
                # DEAD-CANDIDATE 2026-11-30 — the string literal's own six-escape table,
                # replaced by _decode_escape; remove after a clean full-suite run.
                # legal_esc = {'n': '\n', 't': '\t', '\\': '\\', '"': '"',
                #              'r': '\r', '0': '\0'}
                elif source[i] == "\n":
                    # Subgroup 8 (8009): regular "..." string with literal
                    # newline — must use /"…"/ delimiter for multi-line.
                    if ces._ces and not multiline_fired:
                        ces._ces.report_fatal(
                            8009,
                            source_file,
                            start_line,
                            start_col,
                            at=_LexSpan(start_line, start_col, line, col),
                        )
                    multiline_fired = True
                    chars.append(source[i])
                    i += 1
                    line += 1
                    col = 1
                else:
                    chars.append(source[i])
                    i += 1
                    col += 1
            if i >= len(source):
                # Subgroup 8 (8002): hit EOF before closing quote.
                if ces._ces:
                    ces._ces.report_fatal(
                        8002,
                        source_file,
                        start_line,
                        start_col,
                        at=_LexSpan(start_line, start_col, line, col),
                    )
            i += 1
            col += 1
            _push(Token(TK.STRING_LIT, "".join(chars), start_line, start_col))
            continue

        if c == "'":
            start_col = col
            i += 1
            col += 1
            if i < len(source) and source[i] == "\\":
                esc_col = col
                decoded, after = _decode_escape(source, i + 1)
                if decoded is None:
                    # The same set and the same refusal as a string literal (8003).
                    if ces._ces:
                        ces._ces.report_fatal(
                            8003,
                            source_file,
                            line,
                            esc_col,
                            at=_LexSpan(line, esc_col, line, esc_col + (after - i)),
                            situation="char_literal",
                        )
                    raise SyntaxError(
                        f"Invalid escape sequence in char literal at line {line}, col {esc_col}"
                    )
                char_val = decoded
                col += after - i
                i = after
            # DEAD-CANDIDATE 2026-11-30 — the char literal's own escape table, replaced by
            # _decode_escape (one set for strings and chars). It read an unknown escape
            # `\q` as `q`; remove after a clean full-suite run.
            # i += 1; col += 1
            # esc = source[i] if i < len(source) else ''
            # i += 1; col += 1
            # if esc in ('x', 'u', 'U'):
            #     # \xHH / \uHHHH / \UHHHHHHHH — decode to a Unicode
            #     # code point. `char` is a 32-bit code point, so the
            #     # full scalar range is admissible.
            #     _ndig = {'x': 2, 'u': 4, 'U': 8}[esc]
            #     _hex = source[i:i + _ndig]
            #     _ok = (len(_hex) == _ndig
            #            and all(ch in '0123456789abcdefABCDEF' for ch in _hex))
            #     _cp = int(_hex, 16) if _ok else -1
            #     if not _ok or _cp > 0x10FFFF:
            #         if ces._ces:
            #             ces._ces.report_fatal(1002, source_file, line, start_col,
            #                 at=_LexSpan(line, start_col, line, col))
            #         raise SyntaxError(
            #             f"Malformed \\{esc} escape in char literal at "
            #             f"line {line}, col {start_col}")
            #     char_val = chr(_cp)
            #     i += _ndig; col += _ndig
            # else:
            #     char_val = {'n': '\n', 't': '\t', '\\': '\\', "'": "'",
            #                 'r': '\r', '0': '\0', 'v': '\v',
            #                 'f': '\f'}.get(esc, esc)
            else:
                char_val = source[i] if i < len(source) else ""
                i += 1
                col += 1
            if i < len(source) and source[i] == "'":
                i += 1
                col += 1
            else:
                if ces._ces:
                    ces._ces.report_fatal(
                        1002, source_file, line, start_col, at=_LexSpan(line, start_col, line, col)
                    )
                raise SyntaxError(f"Unterminated char literal at line {line}, col {start_col}")
            _push(Token(TK.CHAR_LIT, char_val, line, start_col))
            continue

        if c.isdigit():
            start_col = col
            # Bug #16: hex / binary / underscore-decimal literals.
            # Hex: 0x[0-9a-fA-F_]+   Binary: 0b[01_]+   Decimal: [0-9](_[0-9])*
            # Underscores are separators, stripped before parsing. Reject
            # leading/trailing/consecutive underscores in decimal; reject
            # empty payload or invalid digits in hex/binary.
            if c == "0" and i + 1 < len(source) and source[i + 1] in ("x", "X"):
                i += 2
                col += 2  # consume 0x
                hex_chars: list[str] = []
                last_was_underscore = False
                while i < len(source):
                    ch = source[i]
                    if ch == "_":
                        if not hex_chars or last_was_underscore:
                            # E1028 (parse:numeric-underscore) is exactly this rule, across every
                            # literal base. It had no fire site at all until 2026-08-04; the lexer
                            # hand-wrote the rule as prose at eight separate sites instead.
                            if ces._ces:
                                ces._ces.report_fatal(
                                    1028,
                                    source_file,
                                    line,
                                    col,
                                    at=_LexSpan(line, col, line, col + 1),
                                )
                            raise SyntaxError(
                                f"Line {line}, col {col}: malformed hex literal — "
                                f"underscores must appear between hex digits."
                            )
                        last_was_underscore = True
                        i += 1
                        col += 1
                        continue
                    if ch in "0123456789abcdefABCDEF":
                        hex_chars.append(ch)
                        last_was_underscore = False
                        i += 1
                        col += 1
                        continue
                    break
                if not hex_chars:
                    if ces._ces:
                        ces._ces.report_error(
                            1174,
                            source_file,
                            line,
                            start_col,
                            situation="empty_hex",
                            at=_LexSpan(line, start_col, line, col),
                        )
                    raise SyntaxError(
                        f"Line {line}, col {start_col}: empty hex literal — `0x` must be followed by hex digits."
                    )
                if last_was_underscore:
                    # E1028 (parse:numeric-underscore) is exactly this rule, across every
                    # literal base. It had no fire site at all until 2026-08-04; the lexer
                    # hand-wrote the rule as prose at eight separate sites instead.
                    if ces._ces:
                        ces._ces.report_fatal(
                            1028,
                            source_file,
                            line,
                            start_col,
                            at=_LexSpan(line, start_col, line, col),
                        )
                    raise SyntaxError(
                        f"Line {line}, col {start_col}: hex literal ends with `_` — underscores must appear between digits."
                    )
                _hx = "".join(hex_chars)
                _push(
                    Token(
                        TK.INT_LIT,
                        str(int(_hx, 16)),
                        line,
                        start_col,
                        fmt="hex",
                        digits=_hx,
                        bits=len(_hx) * 4,
                    )
                )
                _check_no_numeric_literal_suffix(source, i, line, col, source_file)
                continue
            if c == "0" and i + 1 < len(source) and source[i + 1] in ("b", "B"):
                i += 2
                col += 2  # consume 0b
                bin_chars: list[str] = []
                last_was_underscore = False
                while i < len(source):
                    ch = source[i]
                    if ch == "_":
                        if not bin_chars or last_was_underscore:
                            # E1028 (parse:numeric-underscore) is exactly this rule, across every
                            # literal base. It had no fire site at all until 2026-08-04; the lexer
                            # hand-wrote the rule as prose at eight separate sites instead.
                            if ces._ces:
                                ces._ces.report_fatal(
                                    1028,
                                    source_file,
                                    line,
                                    col,
                                    at=_LexSpan(line, col, line, col + 1),
                                )
                            raise SyntaxError(
                                f"Line {line}, col {col}: malformed binary literal — "
                                f"underscores must appear between binary digits."
                            )
                        last_was_underscore = True
                        i += 1
                        col += 1
                        continue
                    if ch in "01":
                        bin_chars.append(ch)
                        last_was_underscore = False
                        i += 1
                        col += 1
                        continue
                    if ch.isdigit():
                        if ces._ces:
                            ces._ces.report_error(
                                1174,
                                source_file,
                                line,
                                col,
                                situation="binary_digit",
                                detail=f"got {ch!r}",
                                at=_LexSpan(line, col, line, col + 1),
                            )
                        raise SyntaxError(
                            f"Line {line}, col {col}: invalid binary digit `{ch}` — binary literals only accept 0 and 1."
                        )
                    break
                if not bin_chars:
                    if ces._ces:
                        ces._ces.report_error(
                            1174,
                            source_file,
                            line,
                            start_col,
                            situation="empty_binary",
                            at=_LexSpan(line, start_col, line, col),
                        )
                    raise SyntaxError(
                        f"Line {line}, col {start_col}: empty binary literal — `0b` must be followed by binary digits."
                    )
                if last_was_underscore:
                    # E1028 (parse:numeric-underscore) is exactly this rule, across every
                    # literal base. It had no fire site at all until 2026-08-04; the lexer
                    # hand-wrote the rule as prose at eight separate sites instead.
                    if ces._ces:
                        ces._ces.report_fatal(
                            1028,
                            source_file,
                            line,
                            start_col,
                            at=_LexSpan(line, start_col, line, col),
                        )
                    raise SyntaxError(
                        f"Line {line}, col {start_col}: binary literal ends with `_` — underscores must appear between digits."
                    )
                # Recorded but NOT yet re-emitted — Brian scoped this change to hex
                # (2026-08-25). Capturing it here costs one argument and means the
                # base is not thrown away a second time; the emitter ignores "bin"
                # until asked, so `0b1010` still emits as decimal 10 today.
                _bn = "".join(bin_chars)
                _push(
                    Token(
                        TK.INT_LIT,
                        str(int(_bn, 2)),
                        line,
                        start_col,
                        fmt="bin",
                        digits=_bn,
                        bits=len(_bn),
                    )
                )
                _check_no_numeric_literal_suffix(source, i, line, col, source_file)
                continue
            # Decimal — accept underscores between digits, reject leading
            # (handled by the dispatch — `_` doesn't enter this branch),
            # trailing, and consecutive.
            chars = []
            last_was_underscore = False
            while i < len(source) and (source[i].isdigit() or source[i] == "_"):
                ch = source[i]
                if ch == "_":
                    if not chars or last_was_underscore:
                        # E1028 (parse:numeric-underscore) is exactly this rule, across every
                        # literal base. It had no fire site at all until 2026-08-04; the lexer
                        # hand-wrote the rule as prose at eight separate sites instead.
                        if ces._ces:
                            ces._ces.report_fatal(
                                1028, source_file, line, col, at=_LexSpan(line, col, line, col + 1)
                            )
                        raise SyntaxError(
                            f"Line {line}, col {col}: malformed numeric literal — "
                            f"underscores must appear between digits."
                        )
                    last_was_underscore = True
                else:
                    chars.append(ch)
                    last_was_underscore = False
                i += 1
                col += 1
            if last_was_underscore:
                # E1028 (parse:numeric-underscore) is exactly this rule, across every
                # literal base. It had no fire site at all until 2026-08-04; the lexer
                # hand-wrote the rule as prose at eight separate sites instead.
                if ces._ces:
                    ces._ces.report_fatal(
                        1028, source_file, line, start_col, at=_LexSpan(line, start_col, line, col)
                    )
                raise SyntaxError(
                    f"Line {line}, col {start_col}: numeric literal ends with `_` — underscores must appear between digits."
                )
            # Float-literal extension (CONSTANT plan Phase 3): if the
            # integer chunk is followed by `.<digit>`, it's a FLOAT_LIT
            # of the form `<int>.<frac>`. The disambiguation requires a
            # digit immediately after the dot — otherwise `obj.method`
            # / `arr.length` style member access on a numeric receiver
            # would mistokenise. Trailing-dot form (`1.`) is rejected;
            # users must write `1.0`. Scientific notation (`1.0e5`, and the
            # no-dot `1e5`) is scanned by `_scan_exponent` at both emit sites
            # below (float-literal-and-reading Phase 3).
            #
            # Version-triple disambiguation: `1.0.0` (semver style in
            # `VERSION 1.0.0`) must NOT lex as FLOAT_LIT(1.0) + DOT +
            # INT_LIT(0). Lookahead past the fractional digits — if the
            # next char is another `.<digit>`, treat the construct as
            # int + dot + int (+ dot + int) and emit only INT_LIT here.
            if (
                i < len(source)
                and source[i] == "."
                and i + 1 < len(source)
                and source[i + 1].isdigit()
            ):
                # Tentatively scan the fractional digits without
                # mutating i/col yet.
                scan_i = i + 1
                scan_frac_end = scan_i
                while scan_frac_end < len(source) and (
                    source[scan_frac_end].isdigit() or source[scan_frac_end] == "_"
                ):
                    scan_frac_end += 1
                # If after the fractional digits we see another `.<digit>`,
                # it's a version triple — don't treat as float.
                is_version_triple = (
                    scan_frac_end < len(source)
                    and source[scan_frac_end] == "."
                    and scan_frac_end + 1 < len(source)
                    and source[scan_frac_end + 1].isdigit()
                )
                # Mid-version-chain: if the two preceding tokens are
                # INT_LIT then DOT (i.e. we just lexed `<int>.`), this
                # number is the second/third component of a version
                # triple and must stay an INT_LIT.
                mid_version_chain = (
                    len(tokens) >= 2 and tokens[-1].kind == TK.DOT and tokens[-2].kind == TK.INT_LIT
                )
                if not is_version_triple and not mid_version_chain:
                    int_part = "".join(chars)
                    i += 1
                    col += 1  # consume `.`
                    frac_chars: list[str] = []
                    last_was_underscore = False
                    while i < len(source) and (source[i].isdigit() or source[i] == "_"):
                        ch = source[i]
                        if ch == "_":
                            if not frac_chars or last_was_underscore:
                                # E1028 (parse:numeric-underscore) is exactly this rule, across every
                                # literal base. It had no fire site at all until 2026-08-04; the lexer
                                # hand-wrote the rule as prose at eight separate sites instead.
                                if ces._ces:
                                    ces._ces.report_fatal(
                                        1028,
                                        source_file,
                                        line,
                                        col,
                                        at=_LexSpan(line, col, line, col + 1),
                                    )
                                raise SyntaxError(
                                    f"Line {line}, col {col}: malformed float literal — "
                                    f"underscores must appear between digits."
                                )
                            last_was_underscore = True
                        else:
                            frac_chars.append(ch)
                            last_was_underscore = False
                        i += 1
                        col += 1
                    if last_was_underscore:
                        # E1028 (parse:numeric-underscore) is exactly this rule, across every
                        # literal base. It had no fire site at all until 2026-08-04; the lexer
                        # hand-wrote the rule as prose at eight separate sites instead.
                        if ces._ces:
                            ces._ces.report_fatal(
                                1028,
                                source_file,
                                line,
                                start_col,
                                at=_LexSpan(line, start_col, line, col),
                            )
                        raise SyntaxError(
                            f"Line {line}, col {start_col}: float literal ends with `_` "
                            f"— underscores must appear between digits."
                        )
                    # Scientific notation: fold an optional `(e|E)[+|-]digits`
                    # exponent into the FLOAT_LIT lexeme (`1.5e-3`).
                    exp_lex, i, col = _scan_exponent(source, i, line, col, start_col, source_file)
                    _push(
                        Token(
                            TK.FLOAT_LIT,
                            f"{int_part}.{''.join(frac_chars)}{exp_lex}",
                            line,
                            start_col,
                        )
                    )
                    _check_no_numeric_literal_suffix(source, i, line, col, source_file)
                    continue
            # No-dot scientific notation: `1e5` lexes as a FLOAT_LIT (not
            # INT_LIT + IDENT). An exponent here forces the float shape.
            exp_lex, i, col = _scan_exponent(source, i, line, col, start_col, source_file)
            if exp_lex:
                _push(Token(TK.FLOAT_LIT, f"{''.join(chars)}{exp_lex}", line, start_col))
            else:
                # ── octal is not supported (I.C(e), E1034) ────────────────────
                # A bare leading zero on a MULTI-DIGIT integer is the octal form
                # every other systems language accepts, and reading it base-10
                # silently changes the value: `0755` is 493 to the developer who
                # wrote it and 755 to us. That is the one failure the rationale
                # in I.C(e) names as the reason octal was refused in the first
                # place, so accepting the spelling and reinterpreting it is the
                # worst of the three options.
                #
                # Checked HERE, after the float and version-triple
                # disambiguation, so it sees only tokens that really are
                # integers: `0.5` keeps its lone zero, `0e5` is a float, and
                # `1.0.0` reaches this push one component at a time. `0`, `0x…`
                # and `0b…` are all untouched — `0x`/`0b` never enter this
                # branch, and a single `0` has nothing after it to reinterpret.
                _digits = "".join(chars)
                if len(_digits) > 1 and _digits[0] == "0":
                    if ces._ces:
                        # #15 spans: the lexer has no AST node to hand to
                        # `span_of`, which is why the 23 sites of gh #211 render
                        # as bare points. It does not need one — `span_of` is
                        # duck-typed over `.line/.col/.end_line/.end_col`, and
                        # the scanner knows the literal's exact extent here
                        # (`start_col` to the current `col`, same line). So this
                        # diagnostic gets a real caret over `0755` rather than
                        # joining the span-less cohort.
                        ces._ces.report_fatal(
                            1034,
                            source_file,
                            line,
                            start_col,
                            at=_LexSpan(line, start_col, line, col),
                        )
                    raise SyntaxError(
                        f"Line {line}, col {start_col}: `{_digits}` — octal is "
                        f"not supported; a leading zero does not change the "
                        f"base. Write the decimal value, or `0x` for hex. "
                        f"See E1034."
                    )
                # Decimal commits to no positional width — the value is the
                # only honest measure of what was written.
                _push(
                    Token(
                        TK.INT_LIT, _digits, line, start_col, bits=max(int(_digits).bit_length(), 1)
                    )
                )
            _check_no_numeric_literal_suffix(source, i, line, col, source_file)
            continue

        if c.isalpha() or c == "_":
            start_col = col
            chars = []
            while i < len(source) and (source[i].isalnum() or source[i] == "_"):
                chars.append(source[i])
                i += 1
                col += 1
            word = "".join(chars)
            # ── identifiers are ASCII-only (I.C, 2026-08-13) ──────────────────
            # `str.isalpha()`/`isalnum()` above are UNICODE-aware, so this scan
            # accepted `café`, `π`, and `Ａ` (U+FF21) — the last being a
            # homoglyph of `A` that is a DIFFERENT identifier, i.e. two names
            # indistinguishable in review. The whole word is consumed first so
            # the diagnostic points at the identifier's start rather than
            # leaving a stray char for the parser to trip on.
            #
            # No kernel carve-out: the `_`-leading names the kernel owns
            # (`_ValueArray` et al, E1020's carve-out) are themselves ASCII, so
            # this rule is universal. Unicode remains fully legal in STRING
            # literals and comments — only the symbol space is constrained,
            # which is also what makes `$`/`[]` safe mangling delimiters.
            if ces._ces and not word.isascii():
                ces._ces.report_fatal(
                    1033,
                    source_file,
                    line,
                    start_col,
                    at=_LexSpan(line, start_col, line, start_col + len(word)),
                )
            # #4: `ASSERT!` / `UNREACHABLE!` — the trailing `!` fuses to the
            # keyword (an always-on assertion that "fires in production"),
            # lexically distinct from postfix factorial `!`. Safe because
            # these are statement-leading keywords, never integer operands.
            # Guard against `ASSERT !=` (the `!=` operator) by refusing to
            # fuse when the char after `!` is `=`.
            if (
                word in _BANG_FUSED_KEYWORDS
                and i < len(source)
                and source[i] == "!"
                and not (i + 1 < len(source) and source[i + 1] == "=")
            ):
                _push(Token(TK.KEYWORD, word + "!", line, start_col))
                i += 1
                col += 1
                continue
            # #5: `C.size_t` &c. — a C-ABI boundary type is ONE atomic keyword
            # that contains a dot; `C` is not a namespace. Fuse only on an
            # EXACT match, so every other `C.<word>` falls through below and
            # lexes as IDENT DOT IDENT exactly as before (`CLASS C` is safe).
            if word == "C" and i < len(source) and source[i] == ".":
                j = i + 1
                tail: list[str] = []
                while j < len(source) and (source[j].isalnum() or source[j] == "_"):
                    tail.append(source[j])
                    j += 1
                fused = "C." + "".join(tail)
                if fused in _DOT_FUSED_KEYWORDS:
                    _push(Token(TK.KEYWORD, fused, line, start_col))
                    col += j - i
                    i = j
                    continue
            _push(Token(TK.KEYWORD if word in KEYWORDS else TK.IDENT, word, line, start_col))
            continue

        # Multi-char operators (must precede single-char checks)
        # Check three-char first, then two-char
        if i + 2 < len(source) and source[i : i + 3] == "...":
            _push(Token(TK.ELLIPSIS, "...", line, col))
            i += 3
            col += 3
            continue

        # Bug #28: 3-char set algebra operators `|+|` / `|&|` / `|-|`.
        # Greedy match before any other punctuation; if the bare `|` isn't
        # followed by `+|` / `&|` / `-|`, fall through to the existing
        # "unrecognized character" path.
        if c == "|" and i + 2 < len(source) and source[i + 2] == "|":
            mid = source[i + 1]
            three_kind = {"+": TK.SET_UNION, "&": TK.SET_INTER, "-": TK.SET_DIFF}.get(mid)
            if three_kind is not None:
                _push(Token(three_kind, "|" + mid + "|", line, col))
                i += 3
                col += 3
                continue

        if i + 1 < len(source):
            nc = source[i + 1]
            # An aligned table: its columns are how it reads, so the formatter leaves it alone.
            # fmt: off
            two = {
                ('+', '='): (TK.PLUS_ASSIGN,    "+="),
                ('-', '='): (TK.MINUS_ASSIGN,   "-="),
                ('*', '='): (TK.STAR_ASSIGN,    "*="),
                ('/', '='): (TK.SLASH_ASSIGN,   "/="),
                ('%', '='): (TK.PERCENT_ASSIGN, "%="),
                # Part F: `~/` floor division (Dart-style). `//` is the line
                # comment, so the floor-div operator uses `~/`. `~` is not a
                # single-char token, so a bare `~` stays an error.
                ('~', '/'): (TK.FLOORDIV,       "~/"),
                # Wrapping/modular arithmetic operators (Swift-style `&`-leader,
                # I.F.ii(a.iv)): the explicit escape from the overflow-PANIC
                # default. `&` is not a single-char token, so a bare `&` stays an
                # error. Lower to the ev_wrap*_<t> intrinsics.
                ('&', '+'): (TK.WRAPADD,        "&+"),
                ('&', '-'): (TK.WRAPSUB,        "&-"),
                ('&', '*'): (TK.WRAPMUL,        "&*"),
                ('-', '>'): (TK.ARROW,          "->"),
                ('=', '='): (TK.EQ,             "=="),
                ('!', '='): (TK.NEQ,            "!="),
                ('<', '='): (TK.LTE,            "<="),
                ('>', '='): (TK.GTE,            ">="),
                (':', '='): (TK.DEEP_ASSIGN,    ":="),
                (':', ':'): (TK.DOUBLE_COLON,   "::"),
                ('?', '?'): (TK.QCOALESCE,      "??"),
                # Bug #11: increment / decrement (longest-match: prefer over PLUS PLUS).
                ('+', '+'): (TK.PLUSPLUS,       "++"),
                ('-', '-'): (TK.MINUSMINUS,     "--"),
                # Bug #14: fat arrow — reserved for ASSERT(cond) => "msg".
                ('=', '>'): (TK.FAT_ARROW,      "=>"),
                # Bug #30: =@ — non-owning rebind (REFERENCE-field write +
                # local handle binding). No whitespace between = and @ — the
                # tokenizer handles that automatically (longest-match here).
                ('=', '@'): (TK.REBIND,         "=@"),
            }
            # fmt: on
            if (c, nc) in two:
                kind, val = two[(c, nc)]
                _push(Token(kind, val, line, col))
                i += 2
                col += 2
                continue

        # An aligned table: its columns are how it reads, so the formatter leaves it alone.
        # fmt: off
        singles = {
            "{": TK.LBRACE, "}": TK.RBRACE,
            "(": TK.LPAREN, ")": TK.RPAREN,
            "[": TK.LBRACKET, "]": TK.RBRACKET,
            ",": TK.COMMA,   ":": TK.COLON,   "|": TK.PIPE,
            "?": TK.QUESTION, ".": TK.DOT,
            "=": TK.ASSIGN, "+": TK.PLUS, "-": TK.MINUS,
            "*": TK.STAR,   "/": TK.SLASH, "%": TK.PERCENT,
            "<": TK.LT,     ">": TK.GT,
            "&": TK.AMP,    "#": TK.HASH,
            "^": TK.CARET,  "!": TK.BANG,
            "≈": TK.APPROX,   # ≈  number approximate-equality
            "≉": TK.NAPPROX,  # ≉  number not-approximately-equal
        }
        # fmt: on
        if c in singles:
            # Advance BEFORE pushing so `_push` sees the true end (#15 Phase 1).
            # The push must still precede the `FOREIGN {` lookback below, which
            # reads `tokens[-2]` and needs this token already present.
            _sc = col
            i += 1
            col += 1
            _push(Token(singles[c], c, line, _sc))
            # Bug #22 follow-on (E1003 cluster fix, 2026-05-02):
            # `FOREIGN { ... }` block content is verbatim C++ that
            # may use chars Envzn doesn't tokenise (e.g. `|` for
            # bitwise OR, `>>` for right-shift). When we just emitted
            # an LBRACE following a FOREIGN keyword, switch to raw-
            # capture mode: collect chars until the matching `}`,
            # respecting `"..."` strings, `'..'` chars, and
            # `//` / `/* */` comments so a `}` in those positions
            # doesn't end the block. Emit the captured content as a
            # single RAW_TEXT token, then emit the closing `}`.
            if (
                singles[c] == TK.LBRACE
                and len(tokens) >= 2
                and tokens[-2].kind == TK.KEYWORD
                and tokens[-2].value == "FOREIGN"
            ):
                raw_start_line = line
                raw_start_col = col
                raw_chars: list[str] = []
                depth = 1
                while i < len(source) and depth > 0:
                    c2 = source[i]
                    # String literal — skip to matching `"`, honouring `\"`.
                    if c2 == '"':
                        raw_chars.append(c2)
                        i += 1
                        col += 1
                        while i < len(source) and source[i] != '"':
                            if source[i] == "\\" and i + 1 < len(source):
                                raw_chars.append(source[i])
                                raw_chars.append(source[i + 1])
                                i += 2
                                col += 2
                                continue
                            if source[i] == "\n":
                                line += 1
                                col = 1
                            else:
                                col += 1
                            raw_chars.append(source[i])
                            i += 1
                        if i < len(source):
                            raw_chars.append(source[i])  # closing `"`
                            i += 1
                            col += 1
                        continue
                    # Char literal — skip to matching `'`, honouring `\'`.
                    if c2 == "'":
                        raw_chars.append(c2)
                        i += 1
                        col += 1
                        while i < len(source) and source[i] != "'":
                            if source[i] == "\\" and i + 1 < len(source):
                                raw_chars.append(source[i])
                                raw_chars.append(source[i + 1])
                                i += 2
                                col += 2
                                continue
                            if source[i] == "\n":
                                line += 1
                                col = 1
                            else:
                                col += 1
                            raw_chars.append(source[i])
                            i += 1
                        if i < len(source):
                            raw_chars.append(source[i])  # closing `'`
                            i += 1
                            col += 1
                        continue
                    # Line comment — skip to end of line.
                    if c2 == "/" and i + 1 < len(source) and source[i + 1] == "/":
                        while i < len(source) and source[i] != "\n":
                            raw_chars.append(source[i])
                            i += 1
                            col += 1
                        continue
                    # Block comment — skip to `*/`.
                    if c2 == "/" and i + 1 < len(source) and source[i + 1] == "*":
                        raw_chars.append(source[i])
                        raw_chars.append(source[i + 1])
                        i += 2
                        col += 2
                        while i + 1 < len(source) and not (
                            source[i] == "*" and source[i + 1] == "/"
                        ):
                            if source[i] == "\n":
                                line += 1
                                col = 1
                            else:
                                col += 1
                            raw_chars.append(source[i])
                            i += 1
                        if i + 1 < len(source):
                            raw_chars.append(source[i])
                            raw_chars.append(source[i + 1])
                            i += 2
                            col += 2
                        continue
                    # Brace depth tracking.
                    if c2 == "{":
                        depth += 1
                    elif c2 == "}":
                        depth -= 1
                        if depth == 0:
                            break  # closing brace handled below
                    if c2 == "\n":
                        line += 1
                        col = 1
                    else:
                        col += 1
                    raw_chars.append(c2)
                    i += 1
                raw_text = "".join(raw_chars)
                _push(Token(TK.RAW_TEXT, raw_text, raw_start_line, raw_start_col))
                # Emit the matching closing `}`.
                if i < len(source) and source[i] == "}":
                    _push(Token(TK.RBRACE, "}", line, col))
                    i += 1
                    col += 1
                else:
                    if ces._ces:
                        ces._ces.report_fatal(
                            1003,
                            source_file,
                            raw_start_line,
                            raw_start_col,
                            at=_LexSpan(raw_start_line, raw_start_col, line, col),
                        )
                    raise SyntaxError(
                        f"unterminated FOREIGN block starting at line {raw_start_line}"
                    )
            continue

        # Bug #10: emit SEMICOLON tokens; parse_stmt fires 1026 when one
        # appears at statement position (the only valid use is inside the
        # C-style FOR header, which consumes them directly).
        if c == ";":
            _push(Token(TK.SEMICOLON, ";", line, col))
            i += 1
            col += 1
            continue

        # `$?` — multi-return discard token. Lex as a single 2-char token.
        # `$=` — Phase 4 pipe-result populated-slot read.
        # `$!` — Phase 4 pipe-result status.message read.
        # `$#` — Phase 4 pipe-result status.code read.
        # `$RETURNED` / `$ERR_MESSAGE` / `$ERR_CODE` — verbose aliases for
        # `$=` / `$!` / `$#` respectively (§13.1). Same token kind, same
        # downstream handling; only the source spelling differs.
        # Standalone `$` and other `$X` forms continue to error as E1003.
        if c == "$" and i + 1 < len(source):
            nc = source[i + 1]
            if nc == "?":
                _push(Token(TK.DISCARD, "$?", line, col))
                i += 2
                col += 2
                continue
            if nc == "=":
                _push(Token(TK.PIPE_RESULT, "$=", line, col))
                i += 2
                col += 2
                continue
            if nc == "!":
                _push(Token(TK.PIPE_STATUS, "$!", line, col))
                i += 2
                col += 2
                continue
            if nc == "#":
                _push(Token(TK.PIPE_ERRCODE, "$#", line, col))
                i += 2
                col += 2
                continue
            # `$*` / `$(` — Part E FOREIGN BIND owned-return markers.
            if nc == "*":
                _push(Token(TK.OWNED_DEFAULT, "$*", line, col))
                i += 2
                col += 2
                continue
            if nc == "(":
                _push(Token(TK.OWNED_NAMED, "$(", line, col))
                i += 2
                col += 2
                continue
            # Verbose aliases for the pipe-XOR caller tokens. `$RETURNED`
            # ≡ `$=`, `$ERR_MESSAGE` ≡ `$!`, `$ERR_CODE` ≡ `$#` per §13.1.
            # Emit the canonical token kind so analyzer/emitter passes are
            # alias-agnostic; the source spelling is preserved in `value`
            # for diagnostic messages.
            if nc.isalpha() or nc == "_":
                j = i + 1
                while j < len(source) and (source[j].isalnum() or source[j] == "_"):
                    j += 1
                name = source[i + 1 : j]
                width = j - i
                if name == "RETURNED":
                    _push(Token(TK.PIPE_RESULT, "$RETURNED", line, col))
                    i = j
                    col += width
                    continue
                if name == "ERR_MESSAGE":
                    _push(Token(TK.PIPE_STATUS, "$ERR_MESSAGE", line, col))
                    i = j
                    col += width
                    continue
                if name == "ERR_CODE":
                    _push(Token(TK.PIPE_ERRCODE, "$ERR_CODE", line, col))
                    i = j
                    col += width
                    continue
                # Unknown `$<identifier>` — fall through to E1003 on the `$`.

        # 1003: any other unexpected character (`@`, `~`, etc.) — generic fall-through.
        if ces._ces:
            ces._ces.report_fatal(
                1003, source_file, line, col, at=_LexSpan(line, col, line, col + 1)
            )
        raise SyntaxError(f"Unexpected character {c!r} at line {line}, col {col}")

    _push(Token(TK.EOF, "", line, col))

    # Doc-comment collation pass. Walk the token list; consecutive
    # DOC_COMMENT tokens accumulate, and the run is attached to the
    # immediately following non-DOC_COMMENT token via its `doc_comment`
    # field. The DOC_COMMENT tokens themselves are dropped from the
    # output stream so the parser never has to handle them inline.
    # Trailing DOC_COMMENTs at end-of-file (no following declaration)
    # are silently discarded.
    collated: list[Token] = []
    pending: list[str] = []
    for tok in tokens:
        if tok.kind == TK.DOC_COMMENT:
            pending.append(tok.value)
            continue
        if pending:
            tok.doc_comment = "\n".join(pending)
            pending.clear()
        collated.append(tok)
    return collated
