# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/ast_nodes.py — AST node dataclasses + module-system dataclasses
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.common.ast_nodes
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Pure dataclass definitions for every AST node produced by the parser
#   and consumed by the analyzer / emitter — expressions, statements,
#   declarations — plus the module-system metadata dataclasses
#   (`ModuleManifest`, `EntryPoint`, `Dependency`, etc.). No behavior;
#   this file is data shapes only.
#
# ── Overview ─────────────────────────────────────────────────────────────────
#   The parser (`compiler.parser`) is the sole producer. Every analyzer
#   pass and the emitter pattern-match on these dataclass shapes. Forward
#   references between nodes resolve under `from __future__ import
#   annotations`, which is why each `Expr` / `Stmt` union is declared at
#   the bottom of its section (after every member has been defined).
#
#   Most fields carry plain Python types; class-instance references between
#   nodes use `object` rather than precise unions to avoid forward-ref
#   gymnastics. Many fields carry phase / version markers
#   (`return_is_pipe`, `is_mutable_reference`, `is_brace`, `is_storage`)
#   so analyzer passes that arrived after the parser shape stabilised can
#   still introspect on what the source actually said vs. what it lowered
#   to.
#
#   Multi-INIT support: `ClassDecl.extra_inits` holds additional
#   constructor overloads beyond the primary `init`; iterators in
#   analyzer_support's `_all_inits()` walk `[init] + extra_inits` in
#   source order.
#
# ── Conventions ──────────────────────────────────────────────────────────────
#   Dataclasses are unfrozen — analyzer passes occasionally rewrite a
#   field in place (e.g. fixed-array dimension reclassification, parser
#   sentinel substitution). Use `dataclasses.replace` rather than mutating
#   when a true copy is needed.
#
#   Field defaults follow the parser's "absent in source ⇒ default value"
#   convention; an analyzer pass that wants to distinguish "default" from
#   "explicitly set to the default" must look at an adjacent marker or
#   source token.
#
# ── Table of contents ────────────────────────────────────────────────────────
#   Type-machinery nodes
#     IntDim                          — fixed-array dim from INT_LIT
#     ConstDim                        — fixed-array dim from CONSTANT name
#     TypeRef                         — qualified type reference (with
#                                       optional / array / namespace /
#                                       parametric / reference / adjective
#                                       markers)
#     Param                           — method parameter (type,
#                                       variadic, is_reference,
#                                       is_mutable_reference, owns)
#
#   Expression nodes
#     StringLit, IntLit, FloatLit, BoolLit, CharLit
#     VarRef, SelfRef
#     BinaryExpr, UnaryExpr
#     FieldAccess, MethodCallExpr
#     OpaqueReceiver                  — V1 Part G `opaque[T]` receiver
#     PipeResultExpr                  — `$=`, `$!`, `$#` pipe slots
#     CreateExpr, IndexExpr, ArrayLit
#     EmptyLit, NoneLit, StatusLit
#     IsStatusExpr, IsValidExpr
#     LambdaExpr
#     Expr                            — union of every expression node
#
#   Statement nodes
#     ReturnStmt
#     VarDecl, AssignStmt, SelfAssignStmt, IndexedAssignStmt
#     WhenImplementsStmt              — compile-time type-param branch
#     IfClause, IfStmt
#     WhileStmt, SynchronizedStmt, ConcurrentStmt
#     ForStmt, ForInStmt, ForEachStmt, LoopIterStmt, CStyleForStmt
#     WhenClause, MatchStmt
#     ForeignBlockExpr, ForeignBlockStmt
#     AssertStmt
#     SuperInitStmt, ExprStmt, PanicStmt, BreakStmt, ContStmt
#     WhenValueClause, ValueMatchStmt
#     RecoverClause, TryStmt
#     MultiReturnStmt, MultiAssignStmt
#     BlockStmt, UntilStmt, DoWhileStmt, RepeatStmt
#     Stmt                            — union of every statement node
#
#   Declaration nodes
#     FieldDecl                       — class field (incl. CONSTANT, FOREIGN,
#                                       REFERENCE, MUTABLE REFERENCE markers)
#     InitDecl                        — INIT() constructor
#     MethodDecl                      — METHOD (incl. AUTO / MODIFY / FINAL /
#                                       ABSTRACT / OVERRIDE / pipe-return)
#     ClassDecl                       — CLASS (incl. SINGLETON, type_params,
#                                       extra_inits, cleanup, is_forward_decl)
#     EnumDecl                        — ENUM
#     MethodSig                       — INTERFACE method declaration
#     ForeignDecl                     — FOREIGN BIND function (V1 Part E)
#     ForeignConstantDecl             — FOREIGN BIND CONSTANT (V1 Part E)
#     ForeignTypeBindDecl             — FOREIGN_TYPE BIND (V1 Part E)
#     InterfaceDecl                   — INTERFACE
#     StructDecl                      — STRUCT (incl. nested_decls,
#                                       type_params)
#     GroupDecl                       — GROUP
#     PrimitiveDecl                   — PRIMITIVE block (V1 Part G; doc-only)
#     Program                         — top-level container; carries
#                                       symbols, expr_types, language_version
#                                       side tables for analyzer passes
#
#   Module-system metadata
#     ModuleManifest                  — parsed `<ModuleName>.json`
#     EntryPoint                      — parsed `entrypoint.json`
#     Dependency                      — one dep entry from the manifest
#     BuildFlags                      — compiler/linker escape hatch
#     ForeignLibrary                  — one native library to link
#     ForeignMetadata                 — manifest's `foreign` block
#     ModuleHeaders                   — `.headers` file payload
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.common.ast_nodes — AST node dataclasses + module-system dataclasses.
Pure data; no behavior. Forward references between nodes resolve under
`from __future__ import annotations`.
"""

from __future__ import annotations
from dataclasses import dataclass, field

# Alias for use inside dataclasses that declare an attribute NAMED `field`
# (FieldAccess, SelfAssignStmt) — there the bare name resolves to the `str`
# attribute, not to dataclasses.field.
from dataclasses import field as _dc_field
from enum import Enum
import itertools as _itertools


# ── ClassKind: the mutually-exclusive kind of a CLASS-family declaration ────────
# REGULAR    — an ordinary instantiable CLASS (the common case).
# SINGLETON  — a single-instance *actor* (rare; `System`). v1: no data fields;
#              methods reached with `->` (a method call on the instance).
# NAMESPACE  — a stateless free-function host (common; `Math`). Holds methods +
#              CONSTANT fields/arrays only (the mirror of a STRUCT); no instance,
#              reached with `.` (a scope member). Lowers to C++ `namespace N {…}`.
# Replaces the former overlapping is_singleton/is_namespace boolean pair, where a
# NAMESPACE deliberately set BOTH — the source of a long-standing design smell.
#   The third type-kind (2026-06-24):
# VALUE_CLASS — a value-semantics class: methods + generics + IMPLEMENTS like a
#              CLASS, but value identity + inline storage (no heap/handle), copied
#              by value, reached with `.`. Inheritance leaf (no EXTENDS). Strict
#              (all-value fields → trivially copyable) vs managed (owns heap →
#              synthesized copy-ctor) is derived from the field types, not declared.
class ClassKind(Enum):
    REGULAR = "regular"
    SINGLETON = "singleton"
    NAMESPACE = "namespace"
    VALUE_CLASS = "value_class"


# ── nid: stable per-node identity (IR transition, Step 1A) ──────────────────────
# A process-global monotonic counter stamps every freshly-constructed expression
# node with a unique `nid` (via the `default_factory` on each expression
# dataclass's `nid` field). "Global, not per-Parser" so nids stay unique across
# the local program AND every dep program compiled in the same process — the
# side-table can then key on nid instead of id() (steps 12-16). Construction
# order is deterministic for a given source, so nids are reproducible.
#
# Caveat (step 11): copy.deepcopy() bypasses __init__, so a deep-copied node
# INHERITS its source's nid (a collision). The emit-time rewrite/deepcopy sites
# (inline splice, was_shortcut CreateExpr) must re-stamp via `_next_nid()` and
# record provenance — never inherit. Fresh fabricated nodes already get a unique
# nid here automatically.
_nid_counter = _itertools.count(0)


def _next_nid() -> int:
    """Does:    draws the next process-global node id.
    When:    the `default_factory` of every expression node's `nid` field, the wrapped
             __init__ of every other node (_stamp_every_node_with_a_nid), and restamp_nids.
    Expects: nothing.
    Returns: the next integer from the counter, starting at 0; an id is never reused.
    Mutates: advances the module's `_nid_counter`.
    Fails:   never.
    Errors:  never.
    """
    return next(_nid_counter)


def restamp_nids(node):
    """Does:    re-stamps a freshly deep-copied AST subtree with fresh, unique nids (step 11).
    When:    immediately after copy.deepcopy of an AST subtree: analyze/templates
             (substitute, shadow), loop_elision, hotloop_diagnostics, format_calls,
             foreign_marshal, and driver/kernel_paths.parse_headers_file.
    Expects: node: the copied subtree's root: an AST node, or a list / tuple of them.
    Returns: the same `node`.
    Mutates: every dataclass in the subtree that has a `nid`: its inherited nid moves to
             `_nid_provenance` and it gets a fresh one. Advances the nid counter.
    Fails:   never; a value that is not a dataclass instance is skipped.
    Errors:  never.

    copy.deepcopy bypasses __init__, so the copy INHERITS its source's nids — a
    collision that breaks the id/nid lookup parity the side-table re-key (step 13)
    depends on. Moving each inherited nid to `_nid_provenance` lets the step-17 ledger
    map a fabricated node back to its original. "Re-stamp, never inherit."
    """
    from compiler.common.dataclass_fields import fields_of as _dcf, is_dataclass

    stack = [node]
    while stack:
        obj = stack.pop()
        if isinstance(obj, (list, tuple)):
            stack.extend(obj)
            continue
        if not is_dataclass(obj) or isinstance(obj, type):
            continue
        if hasattr(obj, "nid"):
            obj._nid_provenance = obj.nid
            obj.nid = _next_nid()
        for f in _dcf(obj):
            stack.append(getattr(obj, f.name))
    return node


def origin_nid(node) -> int:
    """Does:    names the nid of the node `node` was copied from, or its own nid if it is no
             copy.
    When:    analyze/acceptance/verdict_ledger.open_entry, which groups its entries by it
             (Phase 7 of 11, step 20).
    Expects: node: an AST node carrying a `nid`.
    Returns: its `_nid_provenance` when set, else `node.nid`.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    `restamp_nids` moves a copy's inherited nid to `_nid_provenance`, so every copy
    of one parsed node — a template's generic declaration as analyzed, and each of
    its instances — names the same origin. The provenance is an attribute, not a
    field, so it is read from the instance's own attributes.
    """
    return vars(node).get("_nid_provenance", node.nid)


# IR transition step 16 (▣ nid live): the type side-table is keyed by node.nid.
# Every read goes through type_by_nid(); the old id()-keyed path is gone. The
# whole-corpus parity sweep (step 14) established that nid and id agreed
# everywhere, which licensed this flip — id() reuse can no longer cause a stale
# hit, because nids are never reused.
def type_by_nid(expr_types, node, default=None):
    """Does:    looks up `node`'s type in the expression-type side-table, keyed by node.nid.
    When:    every analyzer read of that side-table: expr_typing, opaque_calls,
             receiver_diagnostics, expr_diagnostics, ndarray_call_arg_diagnostics,
             resolve_names and templates/shadow.
    Expects: expr_types: the side-table, a dict keyed by nid. node: any value; an AST node
             carries a `nid`. default: the answer when nothing is found.
    Returns: the stored type.
    Mutates: nothing.
    Fails:   returns `default` when `node` has no nid or the table holds nothing for it.
    Errors:  never.
    """
    nid = getattr(node, "nid", None)
    if nid is None:
        return default
    return expr_types.get(nid, default)


# ── shared node metadata ─────────────────────────────────────────────────────
# Every expression / statement node carries two pieces of metadata the parser
# stamps on it: the originating `source_file` and whether the surface syntax
# parenthesized it (`was_parenthesized`). They were historically set as dynamic
# attributes (not declared), so the node types lied about their shape and a
# first mypy pass flagged ~57 union-attr reads. Declared here as kw_only,
# compare=False defaults (metadata must not affect node equality), inherited by
# every Expr/Stmt member. kw_only keeps subclass positional construction intact;
# nodes are always built with `source_file=`/`was_parenthesized=` by keyword.
@dataclass
class _NodeMeta:
    source_file: str = field(default="", compare=False, kw_only=True)
    was_parenthesized: bool = field(default=False, compare=False, kw_only=True)
    # SPAN COORDINATES — #15 Phase 2, split by FIELD not by node (spike 8).
    #
    # `col` / `end_line` / `end_col` live here because NO node declares those
    # names, so they compose with all 103 dataclasses at zero cost.
    #
    # `line` DELIBERATELY DOES NOT. 38 subclasses already declare their own
    # `line` as a POSITIONAL, `compare=True` field; a `kw_only` base `line` that
    # they redeclare loses kw_only, which puts a defaulted field ahead of their
    # non-defaulted ones and raises at class-creation time:
    #     TypeError: non-default argument 'name' follows default argument 'line'
    # That is measured, not predicted — it is what `MethodDecl` raised the moment
    # it was made to inherit. Nodes lacking `line` gain it individually.
    #
    # `compare=False` matches the metadata above: a span must never affect AST
    # equality, or every test comparing nodes starts depending on positions.
    col: int = field(default=0, compare=False, kw_only=True)
    end_line: int = field(default=0, compare=False, kw_only=True)
    end_col: int = field(default=0, compare=False, kw_only=True)


def _joined(namespace: "str | None", name: str) -> str:
    """Does:    renders a qualifier stored apart (Phase 8 step 4) back into the joined
             `namespace::name` spelling.
    When:    every `qualified_*` property in this file, so the spelling has one definition.
    Expects: namespace: the qualifier, or None / "". name: the bare name.
    Returns: `namespace::name`, or the bare `name` when no qualifier is set.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return f"{namespace}::{name}" if namespace else name


# ── AST nodes ──────────────────────────────────────────────────────────────────


# Fixed-size in-class array dim. Either an int literal (`int32[4]`) or a
# class-scope CONSTANT name (`Token[listMax]`). Plural — TypeRef carries
# a list to support multi-dim (`int32[3][3]`). Per-dim, exactly one of
# the two shapes; consumers pattern-match on the dataclass type.
@dataclass
class IntDim:
    value: int  # parsed INT_LIT, always >= 1 by the time
    # diagnostics run (Phase 3 enforces >= 1)


@dataclass
class ConstDim:
    name: str  # bare CONSTANT name; resolved in Phase 2
    # against the enclosing class's
    # `tables.class_constants` entry


@dataclass
class TypeRef(_NodeMeta):
    name: str
    is_array: bool = False
    is_optional: bool = False
    params: list = field(default_factory=list)  # [elem] or [key, val] for parameterized types
    namespace: str | None = None  # module qualifier: animals::Dog → namespace="animals"
    # Fixed-size in-class array dims (2026-04-30 plan). Empty list = not
    # a fixed-array. Mutually exclusive with `is_array`: fixed-array and
    # opaque-vector forms can't compose in V1. Set by parser when the
    # bracket form is unambiguously fixed (`[INT_LIT]` or 2+ chained
    # bracket pairs); set by Phase-2 reclassification when a single
    # `[IDENT]` resolves to a class-scope CONSTANT.
    fixed_dims: list = field(default_factory=list)
    # `T[N+]` — a GROWABLE array whose STARTING size is N. The name is
    # historical: this began as starting-size optimization (N inline on the
    # stack, spilling to the heap), the performance never materialised, and
    # what remains is an ordinary growable array with an initial capacity
    # (Brian, 2026-08-31). The flag is vestigial and slated for excision.
    #
    # The SIZE lives in `start_dims`, NOT in `fixed_dims`, and `is_array` is
    # True — because that is what `T[N+]` IS. Storing it in `fixed_dims` made a
    # growable array indistinguishable from `T[N]` to every rule that keys on
    # that field, and there are ~29 of them: `.data := CREATE(origin)` on a
    # `binary[512+]` field was rejected as a "whole-array assign on a fixed-size
    # array" by three separate arms of fixed_array_diagnostics, each of which
    # was reading the misrepresentation rather than making an error of its own.
    is_sso: bool = False
    # The starting size of a `T[N+]` (one IntDim or ConstDim). Separate from
    # `fixed_dims` so a fixed-array rule cannot mistake a growable array for a
    # fixed one; `_resolve_dim` consumes it in the same shape.
    start_dims: list = field(default_factory=list)
    # Bug #46 Phase 1: storage shorthand marker. Set by `parse_field_decl`
    # when the field's type is `T[]` (i.e., `is_array=True` with no fixed
    # dims) or `{T}` (brace-set) or `{K: V}` (brace-map) at field-decl
    # position. Distinguishes raw container storage from the wrapper
    # classes (Array[T], Set[T], Dictionary[K: V]). Storage receivers
    # dispatch the storage method API; wrapper receivers dispatch the
    # existing wrapper API.
    is_storage: bool = False
    # Bug #46 Phase 2: brace-syntax origin marker. Set by `parse_typeref`
    # when `{T}` or `{K: V}` is used in a type position. parse_field_decl
    # reads this to decide whether to tag the outer TypeRef with
    # `is_storage` (only at field-decl position). Inner recursion's marker
    # is harmless — only the outer TypeRef's marker is consulted.
    # DEAD-CANDIDATE 2026-10-13: nothing sets this — `{` has not been a type since #16 and
    # Envzn has no set literal — and every reader is commented out. The field itself is
    # left in place for now: removing it changes the dataclass's fields (repr/eq, and the
    # substituter's _BINDING_SITE_FIELDS), which wants its own green run before deletion.
    is_brace: bool = False
    # Reference-checker (2026-05-13, language_version 2.0): reference shape markers.
    # `is_reference` marks an immutable reference (`REFERENCE T`); `is_mutable_reference`
    # marks an exclusive-write reference (`MUTABLE REFERENCE T`). The two are
    # mutually exclusive — `MUTABLE REFERENCE` implies `is_reference=False`,
    # `is_mutable_reference=True`. Both default False (owned). Phase 1c
    # adds the flag; Phase 1d wires the parser to set it; semantics land
    # in subsequent phases (Phase 3 reference checker enforces lifetime +
    # aliasing rules per these flags). Both flags are False for owned T
    # under 1.x — they're only set when the source uses the new keywords.
    is_reference: bool = False
    is_mutable_reference: bool = False
    # V1 Part E Phase 8 — runtime-adjective family. UNSAFE / DIRTY /
    # SECRET / ENCRYPTED can prefix a type name to mark the value as
    # carrying that property through the type system. Sticky modifier:
    # propagates through assignments, returns, field reads. UNSAFE is
    # the first implemented adjective; the syntax is `UNSAFE.<NAME>`
    # (e.g. UNSAFE.HANDLE) — the parser captures the adjective into
    # this list and the bare type name into `name`. Default empty list
    # means no adjective.
    runtime_adjectives: list = field(default_factory=list)
    # Cross-module lambda signatures (I.F.v): for a `LAMBDA`-typed parameter, the
    # inferred (param types, return type). Populated for a public method during
    # `type_program` (from the body) and serialized into `.headers` as
    # `LAMBDA(t…) -> r`, so a consumer module can type a lambda literal passed to
    # it across the boundary. Empty list / None = no exported signature.
    lambda_param_types: list = field(default_factory=list)
    lambda_return_type: "TypeRef | None" = None
    # #31 ND-array primitive. `is_ndarray` marks a dense N-dimensional array
    # type (column-major, blittable element T → C++ `_NdArray<T,RANK>`).
    # `nd_rank` is the axis count (the RANK the companion carries). `nd_dims`
    # carries the per-axis IntDim list ONLY for the compile-time fixed form
    # `T[3,4]` (len == nd_rank); it is empty for the rank-carrying type spine
    # `T[,]` (and the runtime `T[m,n]` form, whose extents are construction-
    # time expressions, handled at the construction site). Distinct from
    # `fixed_dims` (the 1-D chained-bracket path): a comma inside the brackets
    # is the ND tell, and ND lowers to `_NdArray`, not `EvArray`.
    is_ndarray: bool = False
    nd_rank: int = 0
    nd_dims: list = field(default_factory=list)
    # Runtime ND construction extents: the expressions in `float64[m,n]` (or
    # `float64[m+1,n]`). Populated only for the runtime form; empty for the type
    # spine `[,]` and the compile-time fixed form `[3,4]` (whose extents live in
    # nd_dims as IntDims). len == nd_rank when present. build_ir turns these into
    # the IrNdAlloc construction of the declared local.
    nd_dim_exprs: list = field(default_factory=list)
    # #15 Phase 2 — source line (see `_NodeMeta` for col/end_*).
    line: int = 0
    # RETARGET (template-monomorphization design §6.0.5 rule 1): when a ground use
    # of a template is pointed at its instance, `name` becomes the instance's §9
    # symbol, `params` clear, and the ORIGIN is kept here — (template bare name,
    # the argument TypeRefs as written) — so no later phase re-derives it from the
    # name. None on every authored TypeRef. Not part of equality.
    origin: tuple | None = field(default=None, compare=False)
    # An ARRAY whose element is itself an array (#435). Envzn has no `T[][]`
    # spelling, so only substitution builds one: `T[]` with `T := int32[]` is an
    # array of `int32[]` — `is_array` set and `element` the whole element type
    # (`int32[]`); `name`/`namespace`/`params` mirror the element's head. None on
    # every array the parser reads, whose element is the bare `name`.
    element: "TypeRef | None" = None


@dataclass
class Param(_NodeMeta):
    name: str
    type: TypeRef
    variadic: bool = False
    # Bug #33 extension: REFERENCE prefix on a multi-return position. Only
    # set from `_parse_returns`'s parenthesized branch; never set on actual
    # method parameters (parser rejects REFERENCE on params per Bug #29).
    is_reference: bool = False
    # Reference-checker 2.0: MUTABLE REFERENCE prefix on a multi-return position
    # (or on a parameter, once params accept reference shapes). Mutually
    # exclusive with `is_reference` on the same Param.
    is_mutable_reference: bool = False
    # owning marker on a parameter — the caller's value is consumed by
    # the call and poisoned at the call site afterward. The formal
    # mechanism behind §10.2's append/appendCopy convention. Mutually
    # exclusive with both `is_reference` and `is_mutable_reference`.
    owns: bool = False
    # LOAD marker — V1 Part E (FOREIGN BIND parameter slot only). Declares
    # a write-through DynamicByteBuffer parameter. Parser-rejected outside
    # a FOREIGN BIND parameter list (E2100); analyzer validates the param
    # type is `DynamicByteBuffer` (E2101). Mutually exclusive with the
    # other markers. Lowering is under design.
    is_load: bool = False
    # A COMPILER-FILLED parameter of a generic FOREIGN BIND (native-array-
    # primitive-design §16, §19.2): `LAYOUT OF T` ("layout" — crosses as two C
    # parameters, the size and alignment of T's lowering) or `ELEMENT OF T`
    # ("element" — crosses as `const EvElem *`, the per-instance element facts).
    # `type` is `T`. The call site never passes it; each monomorphized call does.
    fact: str | None = None
    fact_pos: int = -1
    # #15 Phase 2 — source line (see `_NodeMeta` for col/end_*).
    line: int = 0


# Expressions


@dataclass
class StringLit(_NodeMeta):
    value: str
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class IntLit(_NodeMeta):
    value: int
    text: str = ""  # DECIMAL source lexeme (e.g. "19"); used for the exact-decimal
    # parse when this literal targets `decimal128`. "" for synthetic nodes.
    # NOTE it is decimal even for a hex/binary literal: the lexer
    # normalizes the payload before the token is built, so `0x3F`
    # arrives here as "63". The BASE lives in `fmt`, next.
    fmt: str = ""  # source base when not decimal: "" | "hex" | "bin". See
    # `Token.fmt` for why the base is worth carrying at all.
    digits: str = ""  # the source digits behind that base, verbatim ("0A", "3F").
    # Reproduced rather than rebuilt from `value` — see `Token.digits`.
    bits: int = 0  # WRITTEN width in bits (hex: 4/digit, bin: 1/digit,
    # decimal: value.bit_length()). See `Token.bits`.
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class BinaryLit(_NodeMeta):
    """A literal WRITTEN as a bit pattern — `0xC3`, `0b11000011`.

    The SPELLING decides the node; the VALUE decides the type (`binary` when
    it fits an octet, the unsigned width ladder when wider — `literal_types`).
    Constitution I.D(b) keeps `binary` and `uint8` apart "because an octet and
    a small number are different things and the compiler is expected to say
    so"; until 2026-09-08 (Phase 4b of the literal-typing design) the AST could
    not say so — a bit pattern was an IntLit whose `fmt` field, a presentation
    detail, did the semantic work, and every consumer re-inspected it.

    A SIBLING of IntLit, not a subclass (the design's §5.3.1 shape): the
    distinction is structural, an `isinstance` no consumer can forget. A site
    that means "an integer literal by value" tests `INTEGER_LITERALS`; a site
    that tests bare `IntLit` means "written in decimal" (W2136's premise).
    Same fields as IntLit; `fmt` is "hex" | "bin" here, for RENDERING only."""

    value: int
    text: str = ""  # the DECIMAL payload the lexer normalised to ("195" for 0xC3)
    fmt: str = ""  # "hex" | "bin" — the source base, kept for rendering
    digits: str = ""  # the source digits behind that base, verbatim ("C3")
    bits: int = 0  # WRITTEN width in bits (hex: 4/digit, bin: 1/digit)
    nid: int = field(default_factory=_next_nid, compare=False)
    line: int = 0


# "An integer literal, by value" — the pair a consumer tests when it reads a
# literal's value (constant folding, an index bound, a CONSTANT initializer).
# Bare `IntLit` in an isinstance means "written in decimal".
INTEGER_LITERALS = (BinaryLit, IntLit)  # the bit pattern first, by convention


@dataclass
class FloatLit(_NodeMeta):
    """CONSTANT plan Phase 3 (2026-04-30): floating-point literal token.
    Lexer recognises the `<int>.<frac>` form (e.g. `3.14`, `0.5`); the
    parser builds FloatLit(value=<float>) from it. Used at CONSTANT
    initializer sites today; expressions later if/when general-purpose
    float-literal support lands."""

    value: float
    text: str = ""  # raw source lexeme (e.g. "19.99"); used for the exact-decimal
    # parse when this literal targets `decimal128` (float() is lossy). "" for synthetic.
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class BoolLit(_NodeMeta):
    value: bool
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class CharLit(_NodeMeta):
    value: str  # single character
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class ComplexLit(_NodeMeta):
    """A `complex` literal in the `real + coeff im` form (V1 Part D). `real` is
    the real-part Expr (a numeric literal) or None for a pure-imaginary literal
    (`4im` / `im`); `imag` is the imaginary coefficient Expr; `imag_negated`
    records a `-` before the imaginary term (`3 - 4im`). Lowers to
    `Complex(number(real or 0), number(±imag))`. The real-first rule is enforced
    at parse time (a leading imaginary, `4im + 3`, is a compile error)."""

    real: object  # Expr | None  (None = pure-imaginary → real 0)
    imag: object  # Expr — the imaginary coefficient
    imag_negated: bool = False
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class VarRef(_NodeMeta):
    name: str
    # Bug #133: source line of the bare identifier, when the parser knows it
    # (the parse_primary IDENT path sets it). Default 0 for synthetic VarRefs
    # the compiler builds internally (VarRef("FOREIGN"), VarRef("Stdio"), …) —
    # those never resolve to "undefined" so a missing line is harmless.
    line: int = 0
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # Phase 8 of 11, step 6b: what precedes `::` in a qualified reference
    # (`Networking::HttpMethod`, `Json::Codec`, `Agg::COUNT`), stored apart from the
    # bare `name`. It may name a module, an enum or a class; a reader decides which
    # by lookup, never by splitting a string. None for an unqualified reference.
    qualifier: "str | None" = None

    @property
    def qualified_name(self) -> str:
        """Does:    renders the reference as written, `qualifier::name` (`_joined`).
        When:    MESSAGES and emitting the reference as written — never a table key:
                 build_ir (lower_expr, type_inference), cross_module_diagnostics,
                 module_structure_diagnostics, receiver_diagnostics.
        Expects: nothing.
        Returns: the joined spelling, or the bare `name` when unqualified.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return _joined(self.qualifier, self.name)


@dataclass
class IdentityExpr(_NodeMeta):
    """`IDENTITY(subject)` — the compile-time reflection intrinsic. Yields a
    value of the kernel `STRUCT Identity` whose fields the compiler fills from
    static type + binding knowledge. See
    docs/specifications-drafted/identity-reflection-design.md.

    Exactly one of `subject_name` / `subject_expr` is set:
      - `subject_name` (+ optional `type_args`) — a bare name: a value variable,
        a type, or a type-parameter (the analyzer classifies which, WHEN-style),
        with optional type-args for a generic type subject (`Array[int32]`).
      - `subject_expr` — a value data-field path (`person.spouse`), a VarRef /
        FieldAccess chain typed by expr_typing.
    """

    subject_name: "str | None" = None
    subject_expr: object = None
    type_args: list = field(default_factory=list)  # list[TypeRef] for a generic type subject
    line: int = 0
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # Phase 8 of 11, step 6b: the module qualifier of a qualified `subject_name`
    # (`IDENTITY(linkpeer::Badge)`), stored apart; None when unqualified.
    subject_namespace: "str | None" = None

    @property
    def qualified_subject_name(self) -> "str | None":
        """Does:    renders the subject's joined `namespace::name` spelling (`_joined`), for
                 messages.
        When:    expr_typing, typing an IDENTITY(...) expression.
        Expects: nothing.
        Returns: the joined spelling, or the bare name when unqualified.
        Mutates: nothing.
        Fails:   returns None when the subject is an expression (no `subject_name`).
        Errors:  never.
        """
        if self.subject_name is None:
            return None
        return _joined(self.subject_namespace, self.subject_name)


@dataclass
class SelfRef(_NodeMeta):
    pass
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class BinaryExpr(_NodeMeta):
    op: str
    left: object
    right: object
    unchecked: bool = False  # analyze/loop_elision proved this `+ - *` cannot overflow
    # in its result width → build_ir lowers it to an IrBinary
    # with overflow_proven, and the emitter drops the
    # `_ev_check*` helper. Analyzer-set only; default CHECKED,
    # so a missing proof keeps the I.F.ii(a.iii) PANIC.
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class UnaryExpr(_NodeMeta):
    op: str
    expr: object
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class DuplicateExpr(_NodeMeta):
    """`DUPLICATE <expr>` — a prefix value-operator that produces a deep,
    independent copy of the operand, typed the same as the operand (T -> T).
    Lowers to the kernel helper `ENVZN::_ev_duplicate(<operand>)`, which
    deep-clones an owning handle and value-copies a value-class/struct/primitive.
    Replaces the per-collection `WHEN T IMPLEMENTS Cloneable { x->clone() } ELSE
    { x }` element-copy ladder."""

    value: object  # the operand expression
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class LayoutOfExpr(_NodeMeta):
    """`SIZE OF T` / `ALIGNMENT OF T` — the size or alignment of one stored value of
    `T`, a compile-time `C.size_t` (native-array-primitive-design §5). Each backend
    asks its own layout authority: C++ `sizeof` / `alignof` of the slot type, LLVM
    its data layout. Passed to the C array floor, which counts bytes with it."""

    kind: str  # "size" | "alignment"
    of_type: object  # TypeRef
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    line: int = 0


@dataclass
class ArrayCellExpr(_NodeMeta):
    """`_ev_getArrAt(store, i)` / `_ev_setArrAt(store, i, v)` / `_ev_takeArrAt(store, i)`:
    slot `i` of an `EvArr` / `EvNdArr` store as a value of the array's element type,
    inside the kernel's native-array classes (native-array-primitive-design §2).
    `get` borrows the slot, `set` moves `v` into it (dropping what was there), `take`
    moves it out and leaves it empty. Each backend lowers them in place."""

    op: str  # "get" | "set" | "take"
    store: object
    index: object
    value: object = None  # `set` only
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    line: int = 0


def array_cell_element(cls) -> TypeRef | None:
    """Does:    names the element type a native array's cell accessors read and write.
    When:    lower_expr._lower_ArrayCellExpr and expr_typing._compute_type, for an
             ArrayCellExpr.
    Expects: cls: the array class declaration (generic or instance), or None.
    Returns: an instance's first type argument, else a new TypeRef naming the generic's
             first type parameter.
    Mutates: nothing.
    Fails:   returns None for None, or for a class with neither.
    Errors:  never.
    """
    if cls is None:
        return None
    args = getattr(cls, "template_args", None) or ()
    if args:
        return args[0]
    params = getattr(cls, "type_params", None) or ()
    if params:
        p = params[0]
        return TypeRef(p if isinstance(p, str) else getattr(p, "name", str(p)))
    return None


@dataclass
class ConvertExpr(_NodeMeta):
    """V1 Part F piece 4 — the use-site conversion operator `value AS Type`
    (lossy) / `value INTO Type` (lossless). `kind` is "AS" | "INTO"; `value`
    is the source expression; `target` is the destination TypeRef. The
    analyzer resolves it against the conversion registry (by source+target);
    a fallible conversion is consumed as a pipe-XOR (`IF (x INTO T) …`)."""

    kind: str  # "AS" | "INTO"
    value: object  # source expression
    # DECLARED, not just commented. This read `target: object   # TypeRef`, so
    # every consumer that used it AS a TypeRef had to be written around the
    # declaration — `expr_typing` returns it from a function annotated
    # `-> TypeRef` and mypy rightly objected. One construction site
    # (`parse/parser/expr.py:478`) and it passes a TypeRef. (2026-09-03.)
    target: TypeRef
    line: int = 0
    # THE RESOLVED FALLIBILITY, recorded by the analyzer. I.D.viii(d) puts the
    # LOSS axis on the keyword (`kind`) and the FALLIBILITY axis on the declared
    # RETURN SHAPE, which a use site cannot see — it lives on the operator
    # declaration. `analyze/expr_diagnostics._check_convert_expr` resolves the
    # (source, target) pair against the conversion registry and stamps this
    # flag; the value-position rule of (e) (E6064, in
    # `analyze/pipe_caller_diagnostics`) reads it rather than re-resolving.
    is_fallible: bool = field(default=False, compare=False)
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id


@dataclass
class FieldAccess(_NodeMeta):
    obj: object
    field: str
    nid: int = _dc_field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class MethodCallExpr(_NodeMeta):
    obj: object
    method: str
    args: list
    used_arrow: bool = False  # True when the source used `obj->method(args)`,
    # False when it used `obj.method(args)` or an
    # implicit-self call. Needed by the analyzer to
    # enforce §19's singleton-access rule (-> for
    # methods, . for fields).
    # Call-site type arguments: `recv->method[int32](args)`. Empty for a
    # non-parametric call; populated by the parser from the explicit `[...]`
    # form and carried to IrCall.type_args. Mirrors CreateExpr.type_args.
    type_args: list = field(default_factory=list)  # list[TypeRef]
    # `opaque[T]->wrap / unwrap / peek` routed to opaque's backing generic: the T
    # as written (E3050 still reads it), and the mark that a `peek` is the
    # compiler's own (analyze/opaque_calls). None on every other call.
    opaque_type_arg: object = field(default=None, compare=False)
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class OpaqueReceiver(_NodeMeta):
    """`opaque[T]` in expression position — receiver of `->wrap(value)` /
    `->unwrap(d)`. Carries the static type-arg T. Only ever appears as
    `MethodCallExpr.obj`; expr_typing rejects any method other than
    `wrap` / `unwrap` here."""

    type_arg: object  # TypeRef
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class PipeResultExpr(_NodeMeta):
    """Phase 4 pipe-return caller token. Three surface spellings, one
    AST node — `kind` distinguishes them.

      kind="slot"    — `$=` — reads a populated success slot from the
                        hidden temp bound by the enclosing pipe-call
                        IF/WHILE condition. `$=` is the first slot;
                        `$=[i]` (an IndexExpr over this node) reads the
                        i-th slot of a multi-value success tuple.
      kind="status"  — `$!` — reads `<temp>.status.message` (a String).
      kind="errcode" — `$#` — reads `<temp>.status.code` (an int32
                        error code; multi-value pipe-XOR).

    All forms are RHS-only and analyzer-validated for scope (must
    appear inside the THEN / ELSE / WHILE-DO body of a qualifying
    pipe-call condition). Resolved type comes from the call's pipe-
    return signature: `$=[i]` is the i-th success slot's type;
    `$!` is `String`; `$#` is `int32`."""

    kind: str  # "slot" | "status" | "errcode"
    line: int = 0
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id


@dataclass
class CreateExpr(_NodeMeta):
    class_name: str
    # The module qualifier of a `CREATE mod::X(...)` target, stored apart from
    # the bare `class_name` (TypeRef.namespace's convention, Phase 8 step 4).
    # None when the target is written bare.
    class_namespace: str | None = field(default=None, kw_only=True)
    args: list
    was_shortcut: bool = False  # True when the dev wrote `CREATE(args)` with no
    # class name. The parser may later auto-fill
    # `class_name` from the LHS type; this field
    # preserves the original intent for the analyzer.
    # DEMAGIC C1: type arguments for a parametric instantiation
    # `CREATE Foo[int32](args)`. Empty for non-parametric classes; populated
    # by the parser from the explicit `[...]` form, or by the emitter's
    # LHS-inference when filling in a `was_shortcut` CREATE.
    type_args: list = field(default_factory=list)  # list[TypeRef]
    # `CREATE T[](args)` — an array allocation that names its element, the long
    # form of the `CREATE(args)` shortcut (2026-11-06). The parser makes it that
    # shortcut (`class_name` empty, `was_shortcut` set) and keeps the element it
    # wrote here, so the analyzer can check it against the declared array. Before,
    # the empty `[]` was read as an empty type-argument list: `CREATE Widget[]()`
    # became `CREATE Widget()`, a single Widget emitted into a `Widget[]`, and
    # `CREATE complex[](2)` was judged against Complex's INITs (a false E2057).
    array_element: TypeRef | None = field(default=None, kw_only=True, compare=False)
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0
    # RETARGET (§6.0.5 rule 1) — the same origin TypeRef carries: (template bare
    # name, argument TypeRefs as written), set when `class_name` is pointed at an
    # instance. None on every authored CREATE.
    origin: tuple | None = field(default=None, compare=False)
    # The declared parameter TYPES of the INIT this CREATE binds to, as the
    # universal call-site checker resolved it (`support.resolve_callee`, stamped by
    # `expr_diagnostics._check_create_args`). The ONE overload decision: build_ir
    # lowers it onto `IrCreate.init_params`, so no later phase ranks constructors
    # again. None when unresolved (no INIT, a struct, an undecidable owner).
    #
    # TYPES, never the InitDecl: analyzer walkers descend every dataclass field,
    # and a decl here led them out of the CREATE into ANOTHER class's constructor
    # body — `ArrayIterator`'s INIT walked as part of `Array.iterator()`, a false
    # E1122 at the wrong file and line.
    resolved_init_params: tuple | None = field(default=None, compare=False, repr=False)
    # FormatArgument (format-argument-design §4): this CREATE was written by the
    # compiler for one argument of a `FormatArgument...` call
    # (analyze/format_calls.py). It is built inside the call's own expression, so
    # a temporary it borrows outlives the call (E3021 does not apply).
    format_arg: bool = field(default=False, compare=False)
    # Set by the call-site checker when that argument is a HANDLE — a class or
    # interface object, a FOREIGN_TYPE pointer, or EMPTY — which no INIT takes:
    # build_ir lowers the CREATE to an `IrFormatObject` (ABSENT when the handle is
    # null; FORMATTABLE when the object implements Formattable; else UNKNOWN).
    format_object: bool = field(default=False, compare=False)
    # A VALUE CLASS argument that does not implement Formattable is built as
    # `CREATE FormatArgument(FormatKind.UNKNOWN)`; the argument it replaced is
    # kept here, read by analysis (a local passed to a format call is used) and
    # never lowered — it is not evaluated.
    format_replaced: object = field(default=None, compare=False)

    @property
    def qualified_class_name(self) -> str:
        """Does:    renders the CREATE target's joined `mod::X` spelling (`_joined`).
        When:    a reader that only needs it as an opaque table KEY or in a MESSAGE:
                 analyze/support.py, oop_diagnostics (E6029), expr_diagnostics,
                 cross_module_diagnostics, temporary_borrow_diagnostics,
                 template_qualifier_diagnostics, callsite_conformance, templates/retarget.
        Expects: nothing.
        Returns: the joined spelling, or the bare `class_name` when unqualified.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Phase 8 step 3's (module, name) keys retire it; a reader that wants the parts
        reads `class_namespace` and `class_name` directly.
        """
        return _joined(self.class_namespace, self.class_name)


@dataclass
class IndexExpr(_NodeMeta):
    obj: object
    index: object
    unchecked: bool = False  # HOTLOOP (I.H): analyze/hotloop_diagnostics proved this
    # subscript in-range up front → build_ir lowers it to an
    # unchecked IrIndex. Analyzer-set only; default checked.
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class MultiIndexExpr(_NodeMeta):
    """#31 dense N-D subscript `a[i, j, …]` — the comma-separated multi-coordinate
    form, distinct from the 1-D `IndexExpr` (and from chained `a[i][j]`). `indices`
    is the ordered tuple of coordinate expressions; rank == len(indices)."""

    obj: object
    indices: list
    unchecked: bool = False  # every coordinate PROVEN in range (analyze/loop_elision
    # A2-nd-coord / A2-nd-range, or a HOTLOOP) → build_ir lowers
    # it to an unchecked IrMultiIndex. Analyzer-set only.
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class ArrayLit(_NodeMeta):
    elements: list
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class EmptyLit(_NodeMeta):
    pass
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class NoneLit(_NodeMeta):
    pass
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class StatusLit(_NodeMeta):
    kind: str  # "SUCCESS" / "FAILURE" / "PARTIAL_SUCCESS"
    msg: object  # Expr or None
    code: object = None  # Expr or None — optional int32 error code on
    # FAILURE(msg, code) / PARTIAL_SUCCESS(msg, code)
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class IsStatusExpr(_NodeMeta):
    expr: object  # Expr — the STATUS variable being tested
    kind: str  # "SUCCESS" / "FAILURE" / "PARTIAL_SUCCESS"
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class IsValidExpr(_NodeMeta):
    """Bug #31 — Optional presence test. Surfaces both the spec spellings
    `IS VALID` / `IS NOT VALID` and the legacy `IS NONE` / `IS NOT NONE`
    (which lower to the same AST shape — IS NONE is `negated=True`)."""

    expr: object  # Expr — the Optional value being tested
    negated: bool  # True for IS NOT VALID / IS NONE; False for IS VALID / IS NOT NONE
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # R24 (#76 §6.4.2): set by SUBSTITUTE when the subject was declared with a type
    # parameter — (parameter, the name it binds). The only record, after
    # substitution, that the question came from the template.
    template_param: tuple | None = field(default=None, compare=False)
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


@dataclass
class LambdaExpr(_NodeMeta):
    params: list  # list[str] — param names (auto-typed)
    body: object  # Expr (expression form) or list[Stmt] (block form)
    is_block: bool = False
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id
    # #15 Phase 2 — source line. `col`/`end_*` come from `_NodeMeta`; `line`
    # cannot (38 subclasses declare their own, and a kw_only base `line`
    # they redeclare raises at class creation — spike 8).
    line: int = 0


# The `Expr` union alias is defined further down, right after its last member
# ForeignBlockExpr (a few expression nodes — ConvertExpr, ForeignBlockExpr — are
# declared below this point, so the alias must follow them to name every member
# in a single definition that both the runtime and mypy honor).


# Statements


@dataclass
class ReturnStmt(_NodeMeta):
    expr: Expr | None = None
    line: int = 0


@dataclass
class VarDecl(_NodeMeta):
    type: TypeRef
    name: str
    # SPAN-CARRYING NAME REF — parallel to `name`, which stays a plain `str` so
    # no consumer changes. The VarDecl's own span covers the WHOLE declaration
    # including the initializer, so a diagnostic about the VARIABLE could only
    # underline all of it: W10002 on
    # `MyClass mc := CREATE MyClass(a,b,c)` drew a 47-column caret across a
    # CREATE call when the only thing unused was `mc`. Sixth instance of the
    # bare-`str` identifier pattern (AssignStmt.name, MultiAssignStmt names,
    # ClassDecl.implements/extends, CreateExpr.class_name).
    #
    # It holds the NAME TOKEN, not a synthesised node, for two reasons. A Token
    # already carries `line`/`col`/`end_line`/`end_col` — which the lexer
    # RECORDS rather than derives, and `col + len(value)` is wrong for 2.92% of
    # tokens — so the extent is exact and free. And a synthetic `VarRef` would
    # be a VarRef sitting inside a declaration, which a read-collecting walk
    # could count as a USE of the variable and silently suppress the very
    # warning this exists to place (`_collect_reads` in
    # usage_scan_diagnostics.py is exactly such a walk).
    #
    # Set by `parse_var_decl`; EMPTY on a VarDecl built anywhere else, so every
    # reader must fall back rather than assume it is present. (2026-09-03.)
    name_ref: object | None = field(default=None, compare=False, kw_only=True)
    init: Expr
    # Bug #30: assignment operator used in the init. "=" (default), ":="
    # (deep copy / move), or "=@" (non-owning handle bind). For local-mode
    # tracking the analyzer keys off this field.
    op: str = "="
    line: int = 0
    # Bug #97: CONSTANT inside a method body. When True, the VarDecl is
    # parsed as `CONSTANT <type> <name> = <literal>` and lowers to
    # `static constexpr <cpp-type> <name> = <rhs>;` inside the method's
    # C++ body (or block-scope `static const String ...` for String, or
    # `static constexpr _ValueArrayConst<T, N> ...` for array literals).
    # `init` is a literal AST node (IntLit / FloatLit / StringLit /
    # CharLit / BoolLit / ArrayLit / CreateExpr) — the same payload the
    # class-field CONSTANT path produces. Validation reuses
    # `_is_constant_legal_type` / `_parse_constant_literal` /
    # `_validate_constant_type_compat` from the field path.
    is_constant: bool = False
    # D1 (whole-program memory safety): move_analysis marks a `:=` whose RHS is a
    # bare owning-local (consumed here) as a MOVE, distinct from a clone/construct.
    # Threaded into the IR node's is_move at lowering so the ownership walk is
    # IR-self-contained. Set only by move_analysis at its move sites.
    is_move: bool = False
    # A local the compiler declared (analyze/opaque_calls' `_ev_load_<n>`, the typed
    # handle a LOAD into an opaque field goes through): its `_` name is the
    # compiler's own, so E1020 — which keeps a developer out of that space — skips it.
    compiler_named: bool = field(default=False, compare=False)
    # Phase 9 of 11, step 4 — set by the parser where it checked the binding form:
    # a REFERENCE declaration took `=@` (E1111) and an owned one did not (E6038).
    # Read by DECLARED_BINDING_FORM's proof; False on a declaration the parser
    # never checked (one the compiler built).
    binding_form_checked: bool = field(default=False, compare=False)


@dataclass
class AssignStmt(_NodeMeta):
    name: str
    expr: Expr
    op: str = "="  # Bug #30: "=", ":=", or "=@"
    # Chained-LHS form: `name.chain[0].chain[1]... <op> rhs`. Empty for
    # the bare-name form. Mirrors SelfAssignStmt.chain.
    chain: list = field(default_factory=list)  # list[str]
    line: int = 0
    is_move: bool = False  # D1: move_analysis marks a MOVE `:=` (see VarDecl.is_move)


@dataclass
class SelfAssignStmt(_NodeMeta):
    field: str
    expr: Expr
    op: str = "="  # Bug #30: "=", ":=", or "=@"
    # Chained-LHS form: `.field.chain[0].chain[1]... <op> rhs`. Empty for
    # the bare-`.field <op> rhs` form. Each entry is the next field name
    # in the LHS path; the emitter walks the chain picking `.` vs `->`
    # per link's storage shape.
    chain: list = _dc_field(default_factory=list)  # list[str]
    line: int = 0
    is_move: bool = False  # D1: move_analysis marks a MOVE `.field := local` (see VarDecl.is_move)


# Indexed (cell) assignment: `name[expr] op rhs` or chained
# `name[i][j] op rhs`. `target` is a chained IndexExpr — its outermost
# `obj` walks down through nested IndexExpr nodes to a VarRef at the
# root. `op` is one of "=", ":=", "=@" with the same operator-specific
# semantics as bare-name assignment. Introduced 2026-04-30 alongside
# fixed-size in-class arrays; the diagnostics layer (E2048) catches an
# owning-class `=@` at this site (a cell `:=` is a move: E2049 retired 2026-11-19).
@dataclass
class IndexedAssignStmt(_NodeMeta):
    target: object  # IndexExpr (chain root is a VarRef)
    expr: Expr  # RHS
    op: str = "="  # "=", ":=", or "=@"
    line: int = 0
    # C3-fill (analyze/loop_elision): a fresh copy of the loop variable when this
    # `dst[dst.length] = e` was proven to write slot `i` of reserved storage.
    # build_ir lowers it as the subscript and marks the IrIndexAssign proven_write.
    fill_index: object = None


@dataclass
class WhenImplementsStmt(_NodeMeta):
    """Bug #49: compile-time type-parameter conditional. Lowers to
    C++17 `if constexpr (std::is_base_of_v<interface, T>) { … }
    else { … }`. Per concrete instantiation, exactly one arm is
    emitted; the other is a discarded statement (parsed but not
    type-checked against the concrete T).
    line: int = 0

    `interface_type_args` carries optional type-arguments parsed from
    a bracketed form `WHEN T IMPLEMENTS Comparable[T]` — empty for
    non-parametric ifaces (`Cloneable`) or bare-name uses. The
    emitter expands them as `Comparable<T, ...>` inside the
    `std::is_base_of_v<...>` test.

    `predicate` discriminates the keyword: `"IMPLEMENTS"` (interface test,
    the original Bug #49 form) or `"IS"` (the 2026-05-29 compile-time
    type-check — names a class / abstract class / group / `PRIMITIVE`;
    abstract parents match via `is_base_of_v`). `negated` is the
    `WHEN x IS NOT <Type>` form (the predicate is wrapped in `!(...)`).
    The subject (`type_param_name`) may be a type parameter OR a value;
    `IS VALID` never reaches here (the parser lowers it to an IfStmt)."""

    type_param_name: str  # subject: the `T`/`x` in `WHEN T IS X { ... }`
    interface_name: str  # the named type `X`
    # The module qualifier of `WHEN T IS mod::X`, stored apart from the bare
    # `interface_name` (Phase 8 step 4). None when the type is written bare.
    interface_name_namespace: str | None = field(default=None, kw_only=True)
    if_body: list  # list[Stmt]
    else_body: list  # list[Stmt] — mandatory in V1
    interface_type_args: list = field(default_factory=list)  # list[TypeRef]
    predicate: str = "IMPLEMENTS"  # "IMPLEMENTS" | "IS"
    negated: bool = False  # `IS NOT <Type>`
    # Set by template substitution when the target was a TYPE PARAMETER
    # (`WHEN held IS T`) and is now the type the instance bound it to. The
    # developer could not state that type's kind, so either keyword accepts a
    # class or an interface here (I.K.iii(b)); the test is the same.
    target_from_type_param: bool = False
    # #15 Phase 2 — source line; col/end_* come from `_NodeMeta`. Filled by
    # `parse_stmt`'s back-fill like every other statement.
    line: int = 0

    @property
    def qualified_interface_name(self) -> str:
        """Does:    renders the tested type's joined `mod::X` spelling (`_joined`).
        When:    a reader that keys a table or renders a message by it: build_ir's
                 lower_stmt, build_conditionals, cross_module_diagnostics,
                 qualifier_licence, templates/substitute. Retires with step 3's keys.
        Expects: nothing.
        Returns: the joined spelling, or the bare `interface_name` when unqualified.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return _joined(self.interface_name_namespace, self.interface_name)


@dataclass
class IfClause(_NodeMeta):
    cond: Expr
    body: list
    # #15 Phase 2 — source line (see `_NodeMeta` for col/end_*).
    line: int = 0


@dataclass
class IfStmt(_NodeMeta):
    if_clause: IfClause
    elif_clauses: list[IfClause]
    else_body: list | None
    line: int = 0


@dataclass
class WhileStmt(_NodeMeta):
    cond: Expr
    body: list
    line: int = 0
    hot: bool = False  # HOTLOOP prefix — bounds-check-hoisting (I.H); a suggestion
    # Set by analyze/hotloop_diagnostics when the HOTLOOP proof fails: the loop keeps
    # every check and loop_elision treats it as unannotated (2026-10-09; was E5027).
    hotloop_unproven: bool = False
    # Bounds-hoist obligations, set by analyze/loop_elision's A2-read rule (never
    # by HOTLOOP — I.H is FOR-only in V1). Same shape as ForStmt.hoist_plan: a
    # list of (array_ast, offset_ast). `hoist_start` is the loop variable, whose
    # value AT LOOP ENTRY is the low end of the index range — a WHILE counts from
    # wherever `i` already is, not from 0, so the check cannot assume a 0 start
    # the way the FOR form can.
    # `hoist_bound` is an INDEPENDENT copy of the guard's right operand, not the
    # guard's own node: build_ir lowers the condition separately, and lowering one
    # AST node twice mints two IrExprs from a single nid.
    hoist_plan: object = None
    hoist_start: object = None
    hoist_bound: object = None
    # Per-axis N-D obligations (A2-nd-range): a list of (array_ast, axis, coord_ast,
    # kind) with kind "range" (coord_ast is the OFFSET of an axis affine in the loop
    # variable) or "point" (coord_ast is the whole coordinate, which does not mention
    # it). Lowered to IrLoop.nd_hoist_checks. Uses hoist_start/hoist_bound like the
    # 1-D plan.
    nd_hoist_plan: object = None
    # #69: `LABEL <name>` prefix — None when unlabelled.
    label: str | None = None


# Bug #38: SYNCHRONIZED <mutex-expr> { ... } — scoped lock around `body`.
# Lowers to a C++ block with `std::lock_guard<std::mutex>` over the
# Mutex's `native` _cxxmutex field; lock-release is automatic on every
# exit path including RETURN, BREAK, THROW.
@dataclass
class SynchronizedStmt(_NodeMeta):
    mutex_expr: Expr
    body: list
    line: int = 0


# V1 Part H (2026-05-26, updated 2026-05-27): CONCURRENT { ... }
# structured-concurrency block. The body executes on the calling thread;
# each PARALLEL { ... } statement within the body spawns a task on a
# new OS thread; the block does not exit until every spawned task has
# joined or been cancelled; first-task failure cancels siblings and
# propagates to the enclosing scope; the scope owns the lifetime of
# every Channel/Future/cancellation token created inside.
# DETACHED CONCURRENT is deferred to V2.
# Spec at ENVZN_CONSTITUTION.md §12 + §28.6.
@dataclass
class ConcurrentStmt(_NodeMeta):
    body: list
    line: int = 0


# V1 Part E — `UNSAFE { ... }` statement block. Emits a plain C++ scope;
# it is purely a compile-time gate. The UNSAFE-access analyzer requires
# every read of an `UNSAFE.HANDLE` value or a FOREIGN_TYPE-struct field to
# sit lexically inside one of these blocks (E3036).
@dataclass
class UnsafeStmt(_NodeMeta):
    body: list
    line: int = 0


# V1 Part H (2026-05-27): PARALLEL { ... } task-launch statement. Only
# legal inside a (transitively) enclosing CONCURRENT block — the analyzer
# rejects PARALLEL-outside-CONCURRENT with E4105. The body runs as a
# task on a new OS thread; the spawned task registers with the
# innermost enclosing CONCURRENT scope (flat join model — every nested
# PARALLEL joins at the outermost CONCURRENT's close brace).
# `currentTask` is reachable inside the body via the analyzer's
# synthesized REFERENCE Task currentTask declaration.
@dataclass
class ParallelStmt(_NodeMeta):
    body: list
    line: int = 0


@dataclass
class ForStmt(_NodeMeta):
    var: str
    from_expr: Expr
    to_expr: Expr
    body: list
    exclusive: bool = False  # UNTIL → i < n;  TO → i <= n
    step: object = None  # Expr or None — STEP k
    line: int = 0
    hot: bool = False  # HOTLOOP prefix — bounds-check-hoisting (I.H); a suggestion
    # Set by analyze/hotloop_diagnostics when the HOTLOOP proof fails: the loop keeps
    # every check and loop_elision treats it as unannotated (2026-10-09; was E5027).
    hotloop_unproven: bool = False
    # HOTLOOP hoist obligations, set by analyze/hotloop_diagnostics after the
    # proof succeeds: a list of (array_ast, offset_ast) pairs. build_ir lowers
    # each into an IrLoop.hoist_checks entry (offset+bound <= array.length). None
    # until proven; an unprovable HOTLOOP is rejected before this is read.
    hoist_plan: object = None
    # Per-axis N-D obligations — see WhileStmt.nd_hoist_plan. Start is from_expr (0),
    # bound is to_expr.
    nd_hoist_plan: object = None
    # C3-fill obligations (analyze/loop_elision): [(dst VarRef copy, count copy)]
    # — after the loop, each `dst` takes length `count` (IrLoop.fill_after).
    fill_plan: object = None
    # #69: `LABEL <name>` prefix — None when unlabelled.
    label: str | None = None


@dataclass
class WhenClause(_NodeMeta):
    type_name: str
    # The module qualifier of a `WHEN mod::X x:` arm type, stored apart from the
    # bare `type_name` (Phase 8 step 4) — the same value `type_ref.namespace`
    # carries. None when the type is written bare.
    type_name_namespace: str | None = field(default=None, kw_only=True)
    bind_name: str
    body: list
    # Structured TypeRef captured by the parser via `parse_typeref`.
    # `type_name` is a pre-stringified form retained for legacy callers
    # (analyzer / emitter sites that consume it as a Python str). When
    # the emit needs C++ lowering — primitive aliases (`boolean` → `bool`),
    # parametric template args (`Atomic[boolean]` → `Atomic<bool>`) — it
    # routes through `type_ref` via `emit_type` instead of trusting
    # the stringified form.
    type_ref: object = None
    # #15 Phase 2 — source line (see `_NodeMeta` for col/end_*).
    line: int = 0

    @property
    def qualified_type_name(self) -> str:
        """Does:    renders the WHEN arm type's joined `mod::X` spelling (`_joined`).
        When:    a reader that keys a table or renders a message by it: analyze/support.py
                 and expr_diagnostics. Retires with step 3's keys.
        Expects: nothing.
        Returns: the joined spelling, or the bare `type_name` when unqualified.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return _joined(self.type_name_namespace, self.type_name)


@dataclass
class MatchStmt(_NodeMeta):
    expr: Expr
    when_clauses: list[WhenClause]
    none_body: list | None
    line: int = 0


@dataclass
class ForInStmt(_NodeMeta):
    var: str
    iterable: object  # Expr
    body: list
    line: int = 0
    # #67: set ONLY by `LOOP e IN c WITH INDEX i` — the element binding is
    # identical to FOR/IN, so LOOP rides this node rather than its own. None for
    # every `FOR ... IN`, which is what keeps the emit byte-identical (the whole
    # change is additive). Declared AFTER `line` on purpose: the parser builds
    # this node positionally as ForInStmt(var, iterable, body).
    index_var: str | None = None
    # #69: `LABEL <name>` prefix — None when unlabelled.
    label: str | None = None


@dataclass
class ForEachStmt(_NodeMeta):
    var: str
    iterable: object  # Expr
    body: list
    line: int = 0


@dataclass
class NdForEachStmt(_NodeMeta):
    """#31 dense N-D coordinate iterator `FOR (i, j) IN grid` — walks every
    coordinate of an N-D array in column-major (cache-optimal) order. `coords`
    is the ordered list of loop-variable names (one per axis; arity must equal
    the array's rank); `iterable` is the N-D receiver."""

    coords: list  # list[str], one loop var per axis
    iterable: object  # Expr — the N-D array
    body: list
    line: int = 0
    hot: bool = False  # HOTLOOP prefix (I.H) — a suggestion; an unprovable one keeps its checks


# Bug #10: LOOP <ident> = <expr>->iterator() { body } — explicit-iterator form.
# Reuses the standard for-in emit shape but preserves the source's iterator
# binding for downstream tooling and clearer diagnostics.
@dataclass
# DEAD-CANDIDATE 2026-08-18 (#67) — the LOOP iterator-handle form is WITHDRAWN.
# `parse_loop_stmt` no longer constructs this node (it reports E1151 with the
# `iterator_handle` situation instead), so nothing downstream can receive one.
# NOT removed in this change: ~20 harmless `isinstance` tuples across cfg.py,
# facts.py, loop_elision.py, reference_init/fixed_array diagnostics still name
# it, and ripping them out is its own comment-out -> full-suite -> delete pass
# per the never-delete-in-one-step rule. Left constructible-by-nobody for now.
class LoopIterStmt(_NodeMeta):
    var: str
    iter_expr: object  # Expr — typically a `<expr>->iterator()` MethodCallExpr
    body: list
    line: int = 0


# Bug #10: C-style FOR — `FOR <typeref> <ident> = <init>; <cond>; <step> { ... }`.
# Init clause is a typed declaration; cond is a boolean expression; step is a
# statement (assignment or `++`/`--`). Header tokens must all be on the same
# source line as the FOR keyword (enforced at parse time).
@dataclass
class CStyleForStmt(_NodeMeta):
    init: object  # VarDecl
    cond: object  # Expr
    step: object  # Stmt
    body: list
    line: int = 0
    hot: bool = False  # HOTLOOP prefix — bounds-check-hoisting (I.H); a suggestion
    # Set by analyze/hotloop_diagnostics when the HOTLOOP proof fails: the loop keeps
    # every check and loop_elision treats it as unannotated (2026-10-09; was E5027).
    hotloop_unproven: bool = False
    # C3-fill obligations — see ForStmt.fill_plan.
    fill_plan: object = None
    # #69: `LABEL <name>` prefix — None when unlabelled.
    label: str | None = None


# Bug #22: inline FOREIGN { ... } block — embeds raw C++ inside an Envzn
# method body. Two surface forms: expression (yields a value, no trailing `;`)
# and statement (zero or more C++ statements). Both restricted to ENVZN.
@dataclass
class ForeignBlockExpr(_NodeMeta):
    cpp_text: str  # captured C++ expression text (no surrounding braces)
    line: int = 0
    nid: int = field(default_factory=_next_nid, compare=False)  # IR step 9 — monotonic node id


# The Expr union — defined HERE, after its last member (ForeignBlockExpr), so a
# single definition can name every expression node and both the runtime and mypy
# see the full set. (ConvertExpr and ForeignBlockExpr are declared below the spot
# this alias historically lived; placing it here resolves both.)
Expr = (
    StringLit
    | IntLit
    | FloatLit
    | BoolLit
    | CharLit
    | ComplexLit
    | VarRef
    | SelfRef
    | BinaryExpr
    | UnaryExpr
    | FieldAccess
    | MethodCallExpr
    | OpaqueReceiver
    | CreateExpr
    | IndexExpr
    | ArrayLit
    | EmptyLit
    | NoneLit
    | StatusLit
    | IsStatusExpr
    | IsValidExpr
    | LambdaExpr
    | PipeResultExpr
    | ConvertExpr
    | ForeignBlockExpr
    | DuplicateExpr
    | IdentityExpr
    | LayoutOfExpr
    | ArrayCellExpr
)


@dataclass
class ForeignBlockStmt(_NodeMeta):
    cpp_text: str  # captured C++ statement text (no surrounding braces)
    line: int = 0


# Bug #14 / #4: ASSERT(cond) => "msg" — programmer-error contract check.
# All assertion failures HALT (abort without unwind). `always_on` is the
# `!` tier (`ASSERT!`): when False (plain `ASSERT`) the check is dev-only and
# stripped under `-prod`; when True (`ASSERT!`) it survives `-prod`.
# Emit (dev): if (!(cond)) { <message+file:line>; <gated SNAPSHOT/STACKTRACE>;
#             _ev_assert_fail(...); }
@dataclass
class AssertStmt(_NodeMeta):
    cond: object  # Expr
    message: object  # Expr (must yield String)
    source_line: int
    always_on: bool = False  # `ASSERT!` — survives -prod (#4)
    # #15 Phase 2 — source line; col/end_* come from `_NodeMeta`. Filled by
    # `parse_stmt`'s back-fill like every other statement.
    line: int = 0


# #4: UNREACHABLE! => "msg" — the always-on, unconditional, DIVERGING
# impossible-marker (the exhaustive-MATCH default, the NYI stub, a dead
# branch). Halts unconditionally; message optional. The analyzer treats it
# as a CFG terminator so it satisfies definite-return / exhaustiveness.
@dataclass
class UnreachableStmt(_NodeMeta):
    message: object  # Expr (must yield String) | None
    source_line: int
    line: int = 0  # #line-injection slot (set by the parse-dispatch wrapper)


# §28.7: SNAPSHOT — point-local in-scope variable dump. Bare statement (no
# args). Emit only under `-debug` (and not `-prod`); no-op otherwise. The
# emitter walks its scope stack at this location to render every live binding.
@dataclass
class SnapshotStmt(_NodeMeta):
    source_line: int
    # #15 Phase 2 — source line; col/end_* come from `_NodeMeta`. Filled by
    # `parse_stmt`'s back-fill like every other statement.
    line: int = 0


# §28.7: STACKTRACE — point-local call-stack dump, read from the `-debug`-only
# shadow stack. Bare statement (no args). Emit only under `-debug`.
@dataclass
class StacktraceStmt(_NodeMeta):
    source_line: int
    # #15 Phase 2 — source line; col/end_* come from `_NodeMeta`. Filled by
    # `parse_stmt`'s back-fill like every other statement.
    line: int = 0


@dataclass
class SuperInitStmt(_NodeMeta):
    args: list  # list[Expr]
    line: int = 0
    # The immediate parent's INIT this call resolved to (its declared parameter
    # TypeRefs), recorded by `expr_diagnostics._resolve_super_init` as a CREATE
    # records its own. A declared field, so a template instance's copied AST
    # keeps it (an ad-hoc attribute was dropped by the copy).
    resolved_init_params: tuple | None = field(default=None, compare=False, repr=False)


@dataclass
class ExprStmt(_NodeMeta):
    expr: object  # Expr — used for method call statements on variables
    line: int = 0


@dataclass
class PanicStmt(_NodeMeta):
    class_name: str
    # The module qualifier of a `PANIC mod::Error(...)` class, stored apart from
    # the bare `class_name` (Phase 8 step 4). Named like CreateExpr's field on
    # purpose: readers duck-type `class_name` across both nodes. None when bare.
    class_namespace: str | None = field(default=None, kw_only=True)
    args: list  # list[Expr]
    line: int = 0
    # The INIT the error is built with, recorded by the same resolver a CREATE asks:
    # its declared parameter TypeRefs, never the InitDecl (see CreateExpr's field).
    # None = not decided (translate request panic_init_symbol).
    resolved_init_params: tuple | None = field(
        default=None, compare=False, repr=False, kw_only=True
    )

    @property
    def qualified_class_name(self) -> str:
        """Does:    renders the raised class's joined `mod::X` spelling (`_joined`).
        When:    a reader that keys a table or renders a message by it; it mirrors
                 CreateExpr's property so `class_name` readers can treat both nodes alike.
                 No reader in the compiler is known to ask it of a PANIC. Retires with
                 step 3's keys.
        Expects: nothing.
        Returns: the joined spelling, or the bare `class_name` when unqualified.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return _joined(self.class_namespace, self.class_name)


@dataclass
class BreakStmt(_NodeMeta):
    pass
    line: int = 0
    # #69: set by the `LABEL <name>` prefix. None on every unlabelled
    # statement — which is what keeps the emit byte-identical. Declared
    # LAST because these nodes are built positionally.
    label: str | None = None


@dataclass
class ContStmt(_NodeMeta):
    pass
    line: int = 0
    # #69: set by the `LABEL <name>` prefix. None on every unlabelled
    # statement — which is what keeps the emit byte-identical. Declared
    # LAST because these nodes are built positionally.
    label: str | None = None


@dataclass
class WhenValueClause(_NodeMeta):
    pattern: object  # Expr — enum case, literal, or condition expression
    body: list
    # Bug #18: implicit-subject WHEN (operator-prefix `WHEN == 0:`,
    # leading-dot `WHEN .equals(x):`, or NOT-leading-dot `WHEN NOT .foo():`).
    # When True, the parser has already rewritten `pattern` to a full
    # boolean condition referencing the MATCH subject; the emitter must
    # treat the pattern as a condition (like Form 2), not as a value to
    # compare with `==`. Default False for legacy value patterns.
    is_condition: bool = False
    # #15 Phase 2 — source line (see `_NodeMeta` for col/end_*).
    line: int = 0


@dataclass
class ValueMatchStmt(_NodeMeta):
    expr: object  # Expr or None — None means condition form (MATCH { WHEN cond: })
    when_clauses: list  # list[WhenValueClause]
    default_body: list | None
    line: int = 0


@dataclass
class RecoverClause(_NodeMeta):
    error_type: str
    # The module qualifier of a `RECOVER (mod::Error e)` catch type, stored apart
    # from the bare `error_type` (Phase 8 step 4). None when written bare.
    error_type_namespace: str | None = field(default=None, kw_only=True)
    bind_name: str
    body: list
    # #15 Phase 2 — source line (see `_NodeMeta` for col/end_*).
    line: int = 0

    @property
    def qualified_error_type(self) -> str:
        """Does:    renders the RECOVER clause's error type in its joined `mod::X` spelling
                 (`_joined`).
        When:    a reader that keys a table or renders a message by it: recovery_diagnostics.
                 Retires with step 3's keys.
        Expects: nothing.
        Returns: the joined spelling, or the bare `error_type` when unqualified.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return _joined(self.error_type_namespace, self.error_type)


@dataclass
class TryStmt(_NodeMeta):
    body: list
    catch_clauses: list  # list[RecoverClause]
    finally_body: list | None
    line: int = 0


@dataclass
class MultiReturnStmt(_NodeMeta):
    exprs: list  # list[Expr] — values in declaration order
    line: int = 0


@dataclass
class MultiAssignStmt(_NodeMeta):
    first_type: TypeRef  # type of the newly-declared first variable
    first_name: str  # newly declared name
    extra_names: list  # list[str] — extras
    rhs: object  # Expr — must be a method call returning tuple
    # Bug #33 multi-return extension: ":=" or "=@". The operator must
    # match the source method's REFERENCE-ness — `=@` for a method
    # with any REFERENCE class position; `:=` for a method with none.
    # Default ":=" preserves prior parsing of `int32 v, s := ...`.
    op: str = ":="
    # Per-slot-type form (post-2026-05-02): when non-empty, each
    # `extra_names[i]` gets `extra_types[i]` as a NEW declaration
    # (parallels first_type/first_name). When empty, the extras are
    # pre-declared variables in scope and the multi-assign just
    # writes std::get<i>(tmp) to each. Mixed forms are not supported
    # in V1 — parser parses one shape per statement based on the
    # token after the first comma.
    extra_types: list = field(default_factory=list)  # list[TypeRef]
    # E2067 followon: when True, `first_name` is a pre-declared local
    # (return slot or prior local) — first_type is a placeholder and
    # the emitter must NOT emit a declaration for it; just assign
    # std::get<0>(tmp) to it. Source form: `name1, name2 := expr`
    # with no leading typeref. Lets bodies multi-capture a tuple
    # return into pre-declared return slots without shadowing them.
    first_is_existing: bool = False
    line: int = 0


@dataclass
class BlockStmt(_NodeMeta):
    body: list  # list[Stmt]
    line: int = 0
    # #69: set by the `LABEL <name>` prefix. None on every unlabelled
    # statement — which is what keeps the emit byte-identical. Declared
    # LAST because these nodes are built positionally.
    label: str | None = None


@dataclass
class UntilStmt(_NodeMeta):
    cond: object  # Expr
    body: list  # list[Stmt]
    line: int = 0
    # #69: set by the `LABEL <name>` prefix. None on every unlabelled
    # statement — which is what keeps the emit byte-identical. Declared
    # LAST because these nodes are built positionally.
    label: str | None = None


@dataclass
class DoWhileStmt(_NodeMeta):
    body: list  # list[Stmt]
    cond: object  # Expr
    negate: bool = False  # True → do-until (negate condition)
    line: int = 0
    # #69: set by the `LABEL <name>` prefix. None on every unlabelled
    # statement — which is what keeps the emit byte-identical. Declared
    # LAST because these nodes are built positionally.
    label: str | None = None


@dataclass
class RepeatStmt(_NodeMeta):
    # #69: `count is None` is the BARE infinite form `REPEAT { }` — REPEAT with
    # no count reads as "repeat indefinitely", reusing the keyword that already
    # means "do this n times" rather than spending a new one on FOREVER. Lowers
    # to `for (;;)`. The counted form is unchanged.
    count: object | None  # Expr, or None for the bare infinite form
    body: list  # list[Stmt]
    line: int = 0
    # #69: `LABEL <name>` prefix — None when unlabelled.
    label: str | None = None


Stmt = (
    ReturnStmt
    | VarDecl
    | AssignStmt
    | SelfAssignStmt
    | IfStmt
    | WhileStmt
    | ForStmt
    | ForInStmt
    | ForEachStmt
    | NdForEachStmt
    | MatchStmt
    | ExprStmt
    | PanicStmt
    | BreakStmt
    | ContStmt
    | ValueMatchStmt
    | TryStmt
    | MultiReturnStmt
    | MultiAssignStmt
    | BlockStmt
    | SuperInitStmt
    | UntilStmt
    | DoWhileStmt
    | RepeatStmt
    | LoopIterStmt
    | CStyleForStmt
    | AssertStmt
    | UnreachableStmt
    | ForeignBlockStmt
    | WhenImplementsStmt
    | ConcurrentStmt
    | ParallelStmt
    | SynchronizedStmt
    | UnsafeStmt
    | IndexedAssignStmt
    | SnapshotStmt
    | StacktraceStmt
)


# Declarations


@dataclass
class FieldDecl:
    type: TypeRef
    name: str
    modifiers: list = field(default_factory=list)  # ["PRIVATE"], ["VOLATILE"], ["SHARED"], etc.
    # Bug #22: when set, this field is a `FOREIGN_TYPE (<cpp-text>) <name>`
    # binding — the field has no Envzn type, just an opaque C++ payload
    # that's only legal to touch from inside a FOREIGN { ... } block. The
    # `type` field above is set to a sentinel TypeRef("__foreign__") so the
    # rest of the analyzer can recognize and skip it.
    foreign_cpp_type: str | None = None
    # Bug #24: §17 module-private field — accessible to any class in the same
    # module, omitted from .headers, rejected at cross-module access sites.
    is_internal: bool = False
    # Bug #29: REFERENCE — non-owning class-instance reference. Field emits
    # as a raw C++ pointer; assignment uses `=@` (Bug #30); structural
    # condition (SELF-rooted ownership chain or INIT-mutation-locked param)
    # validated by the analyzer at every assignment site.
    is_reference: bool = False
    # Reference-checker 2.0: MUTABLE REFERENCE — exclusive-write reference field.
    # Mutually exclusive with `is_reference`. Semantic enforcement
    # (uniqueness, lifetime) lands in Phase 2/3; the parser only carries
    # the flag through.
    is_mutable_reference: bool = False
    # CONSTANT (2026-04-30 plan) — class-level compile-time constant.
    # When set, the field emits as `static constexpr T NAME = <value>` (or
    # `inline static const std::string` for String) rather than as an
    # instance member. `constant_value` carries the parsed literal RHS
    # (an Expr-shaped node). Mutually exclusive with every other modifier;
    # restricted to primitive and String types; requires a literal RHS.
    is_constant: bool = False
    constant_value: object | None = None  # Expr (literal); None when not CONSTANT
    # A `FOREIGN BIND CONSTANT <type> <NAME>` declared INSIDE a NAMESPACE body
    # (2026-09-08). The value comes from C — the constant is read once into the
    # generated `_ev_fbc_<NAME>` symbol — so `constant_value` stays None, the
    # namespace emits no definition for it, and a `Namespace.NAME` read lowers
    # to that symbol rather than to `Namespace::NAME`. Always `is_constant`.
    is_foreign_bind: bool = False
    line: int = 0
    source_file: str = ""
    doc_comment: str = ""
    # #15 Phase 2 — span coordinates. This class declares its own
    # `source_file`, so it CANNOT inherit `_NodeMeta` (a redeclared
    # kw_only base field loses kw_only and reorders __init__ —
    # spike 8). The fields are therefore declared here instead.
    col: int = 0
    end_line: int = 0
    end_col: int = 0


@dataclass
class InitDecl:
    params: list[Param]
    body: list[Stmt]
    line: int = 0
    source_file: str = ""
    doc_comment: str = ""
    # #15 Phase 2 — span coordinates. This class declares its own
    # `source_file`, so it CANNOT inherit `_NodeMeta` (a redeclared
    # kw_only base field loses kw_only and reorders __init__ —
    # spike 8). The fields are therefore declared here instead.
    col: int = 0
    end_line: int = 0
    end_col: int = 0


@dataclass
class MethodDecl:
    name: str
    params: list[Param]
    return_type: TypeRef
    return_name: str
    body: list[Stmt]
    extra_returns: list = field(default_factory=list)  # list[Param] for multi-return
    is_override: bool = False
    is_final: bool = False
    is_abstract: bool = False
    is_deprecated: str | None = None  # None = not deprecated; str = deprecation message
    # Bug #24: §17 module-private method — same audience/visibility rules as
    # is_internal on FieldDecl.
    is_internal: bool = False
    # §17 Visibility: class-private method (PRIVATE modifier). Mutually
    # exclusive with is_internal. Emitter routes it into the C++ `private:`
    # section — the same enforcement path PRIVATE fields use.
    is_private: bool = False
    # PROTECTED method (I.K.i(b)): callable from the declaring class and its
    # subclasses only — enforced by receiver_diagnostics E6096.
    is_protected: bool = False
    # Bug #33: REFERENCE return — `RETURNS REFERENCE T` / `RETURNS REFERENCE T?`.
    # Method yields a non-owning handle; emitter lowers the return type to a
    # raw pointer; analyzer validates every RETURN site against the structural
    # conditions and the lifetime-bound rule.
    returns_is_reference: bool = False
    # Reference-checker 2.0: MUTABLE REFERENCE return shape. Mutually exclusive
    # with `returns_is_reference`. Single-bare-form and first-position only.
    returns_is_mutable_reference: bool = False
    # Bug #23: AUTO METHOD — body is compiler-generated. V1 only legal on
    # clone(); emitter synthesizes the deep-copy body from the enclosing
    # class's fields. The user-supplied body must be empty.
    is_auto: bool = False
    # MODIFY METHOD — author asserts this method mutates `*this`. Default
    # (False) means read-only; emitter lowers to C++ `const`. Analyzer
    # rejects self-field writes and MODIFY-method calls on self-field chains
    # in non-MODIFY methods.
    is_modify: bool = False
    # The method's descriptor keywords in SOURCE ORDER (`MODIFY`, `OVERRIDE`,
    # `AUTO`, `FINAL`, `PRIVATE`, …) — the flags above lose the order the author
    # wrote them in, and IDENTITY(subject).methods[i].descriptors reports it.
    # Empty for a method the parser did not build (a synthesized one).
    descriptors: list = field(default_factory=list)
    # V1 Part G: method-level type parameters. Populated only when the
    # method is declared inside a PRIMITIVE block using the
    # `METHOD [T] name(...)` form, OR — since 3C.0 (serde #84) — on any CLASS /
    # NAMESPACE method using the canonical post-name form
    #     TEMPLATE: GIVEN TYPE T IS <qualifier>:
    #     METHOD parse[T](String text) RETURNS (T value | STATUS status)
    # The brackets sit AFTER the name, matching grammar V.6 and the call site
    # (`recv->method[T](args)` / `Ns.method[T](args)`, I.K.vi.f).
    type_params: list[str] = field(default_factory=list)
    # A generic method's INSTANCE only: its type arguments as symbols (`appb:Thing`),
    # set by `templates/methods.py` when it renders the instance. A dependency's
    # instance is checked from its home module's view, where the caller's types
    # resolve only as the arguments it supplied (cross_module_diagnostics, #468).
    # Empty on every method the template round did not instantiate.
    instance_args: list[str] = field(default_factory=list)
    # Phase 9 of 11, step 4 — set by SUBSTITUTE when the template's qualifier admitted
    # this instance's type arguments (`substitute._qualifier_admits`, or the generic-method
    # paths in `templates/methods.py`). The judgment record `generic_proofs` reads for
    # QUALIFIER_ADMITS_INSTANCE; False on every authored declaration.
    qualifier_admitted: bool = False
    # A generic method's INSTANCE only: every name read in a compile-time `WHEN T IS`
    # arm the instance dropped (`templates/substitute.py:_select_when_arm`). The
    # name is still read in the source, which W10091 judges. Empty elsewhere.
    dropped_arm_reads: frozenset = frozenset()
    # A template class's generic member lifted to a consumer's host function
    # (`templates/methods.py`, native-array-primitive-design §19) only: the class
    # instance it is a member of (`ENVZN:NativeArray[int32]`), whose visibility its
    # body has, and that instance's element, which types the body's array cells —
    # the host has no `T`. None on every other method.
    member_of: str | None = None
    member_elem: object | None = None
    # The mandatory `TEMPLATE: GIVEN ...:` qualifier bound to a generic method's
    # type params (bounded genericity, I.K.ix.b — there is no unconstrained
    # generic). None for a non-generic method; a generic method without one is
    # E2110, exactly as for a templated CLASS.
    qualifier: object | None = None
    # Reference-checker (2026-05-13, language_version 2.0): pipe-return marker.
    # When True, the return shape is mutually-exclusive — exactly one of
    # `return_type` / `extra_returns[0]` (typically a STATUS) is populated
    # per call. Set by the parser when the source uses `|` between return
    # slots (`RETURNS (REFERENCE T t | STATUS s)`). When False, the
    # existing comma-separated multi-return semantics apply (both slots
    # always populated). Mutually exclusive with the comma form; the
    # parser sets exactly one shape per method. Reference checker uses this
    # flag to gate reference-validity of the first slot on the STATUS branch.
    return_is_pipe: bool = False
    line: int = 0
    source_file: str = ""
    doc_comment: str = ""
    # #15 Phase 2 — span coordinates. This class declares its own
    # `source_file`, so it CANNOT inherit `_NodeMeta` (a redeclared
    # kw_only base field loses kw_only and reorders __init__ —
    # spike 8). The fields are therefore declared here instead.
    col: int = 0
    end_line: int = 0
    end_col: int = 0


@dataclass
class ConstraintAtom:
    """Leaf node of a template qualifier constraint expression — a single
    named atom (class, abstract class, interface, GROUP name, or the
    built-in `PRIMITIVE` meta-category). `except_members` is non-empty
    only when the atom is a GROUP name or `PRIMITIVE`; it lists the
    carve-out names that satisfaction must reject (e.g. `PRIMITIVE
    (EXCEPT opaque, boolean)`)."""

    name: str
    except_members: list[str] = field(default_factory=list)
    # TYPE ARGUMENTS on the atom — `Equatable[K]`, `Comparable[T]`, and the
    # `OF` spelling of the same. Added 2026-09-15: a parametric interface is
    # written in its parametric form EVERYWHERE it appears (Brian), and a
    # qualifier atom was the one position that could not express it — the
    # grammar took a bare IDENT, so `K IS (Cloneable AND Equatable[K])` was a
    # parse error while the identical constraint was spelled parametrically at
    # every other site. Empty for a non-parametric atom (`Cloneable`) and for
    # the reserved meta-categories (`PRIMITIVE` / `CLASS` / `BLITTABLE`).
    type_args: list[str] = field(default_factory=list)
    line: int = 0
    col: int = 0
    # The atom's own extent (spans protocol): a diagnostic about ONE atom in a
    # qualifier that may carry a dozen underlines that atom, not one column.
    end_line: int = 0
    end_col: int = 0
    # The module that declares the atom's type, stored apart from the bare
    # `name` (Phase 8 step 4). The parser never sets it — an atom is written
    # bare — but a DEPENDENCY's template asked from a consumer names its home
    # module here (`substitute._qualified_from`). None for an unqualified atom.
    name_namespace: str | None = field(default=None, kw_only=True)

    @property
    def qualified_name(self) -> str:
        """Does:    renders the atom's joined `mod::X` spelling (`_joined`), the key the
                 consumer's symbol tables hold a dependency's interface or group by.
        When:    qualifier_licence, call_resolutions and template_qualifier_diagnostics.
                 Retires with step 3's keys.
        Expects: nothing.
        Returns: the joined spelling, or the bare `name` when unqualified.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return _joined(self.name_namespace, self.name)


@dataclass
class ConstraintConjunction:
    """An AND-group inside a constraint OR list. A bare atom in the source
    parses as a one-element conjunction; the parenthesized form
    `(X AND Y AND Z)` parses as a multi-element one. A candidate type T
    satisfies a conjunction when it satisfies every atom in `atoms`."""

    atoms: list[ConstraintAtom]
    line: int = 0
    col: int = 0


@dataclass
class TypeConstraint:
    """RHS of a single `T IS <alternatives>` clause inside a template
    qualifier. `alternatives` is an OR list of conjunctions: T satisfies
    the constraint when any one alternative's conjunction is fully
    satisfied."""

    type_param: str
    alternatives: list[ConstraintConjunction]
    line: int = 0
    col: int = 0


@dataclass
class Qualifier:
    """V1 Part I (language_version 2.0) — the `TEMPLATE: GIVEN ... :`
    preamble that sits immediately above every templated CLASS. Carries
    one TypeConstraint per declared type parameter in source order."""

    type_params: list[str]
    constraints: list[TypeConstraint]
    line: int = 0
    source_file: str = ""


def qualifier_forces_all_blittable(qualifier, type_params) -> bool:
    """Does:    tests whether a TEMPLATE qualifier constrains EVERY declared type param so
             that every valid instantiation makes it blittable.
    When:    build_ir's builder (lower_class, lower_struct), setting
             `all_type_params_blittable`; move_rhs_diagnostics._is_owning_element.
    Expects: qualifier: the declaration's Qualifier, or None. type_params: its declared
             type parameter names.
    Returns: True when each param's constraint has every OR-alternative containing a
             `BLITTABLE` or `PRIMITIVE` atom (primitives are blittable; `BLITTABLE EXCEPT …`
             narrows within blittable). A concrete primitive name (`int32`) does not count.
    Mutates: nothing.
    Fails:   returns False for empty `type_params`, a missing qualifier, or a param with no
             constraint.
    Errors:  never.

    The analyzer (E2110-E2114) enforces the constraint at instantiation, so such
    a generic STRUCT / VALUE CLASS is blittable at every instantiation and its
    `ev_is_blittable<G<T…>>` partial specialization can be unconditional
    `true_type`. Shared by build_ir and the analyzer so the rule has a single home.
    """
    if not type_params or qualifier is None:
        return False
    by_param = {c.type_param: c for c in (getattr(qualifier, "constraints", None) or [])}
    for tp in type_params:
        con = by_param.get(tp)
        alts = getattr(con, "alternatives", None) or [] if con is not None else []
        if not alts:
            return False
        for alt in alts:
            atoms = getattr(alt, "atoms", None) or []
            if not any(getattr(a, "name", None) in ("BLITTABLE", "PRIMITIVE") for a in atoms):
                return False
    return True


def qualifier_param_admits_owning(qualifier, type_param_name) -> bool:
    """Does:    tests whether a template type-param's constraint admits an OWNING-object
             instantiation.
    When:    param_modes.param_kind, move_analysis._field_is_owning and
             expr_diagnostics._check_assignment_op_form.
    Expects: qualifier: the declaration's Qualifier, or None. type_param_name: the param.
    Returns: True when some OR-alternative has no `PRIMITIVE` / `BLITTABLE` atom and no
             value-semantic concrete primitive name, so the param can bind a heap class /
             String / interface implementer whose value is a move-only handle; False when
             every alternative pins it to value semantics.
    Mutates: nothing.
    Fails:   returns True for a missing qualifier or an unconstrained param: the memory-safe
             default — memory errors are verboten, so an unknown type is treated as
             possibly-owning.
    Errors:  never.

    Such a param must be value-copied with `:= DUPLICATE` (never `=`, which
    copy-constructs the deleted owning handle for the object instantiations —
    Bug #144). The per-param inverse of `qualifier_forces_all_blittable`.
    """
    if qualifier is None:
        return True
    by_param = {c.type_param: c for c in (getattr(qualifier, "constraints", None) or [])}
    con = by_param.get(type_param_name)
    alts = getattr(con, "alternatives", None) or [] if con is not None else []
    if not alts:
        return True
    for alt in alts:
        atoms = getattr(alt, "atoms", None) or []
        # An alternative is NON-owning when some atom pins it to value
        # semantics. Three spellings do that, and the third was missing until
        # 2026-09-15: the meta-categories `PRIMITIVE` / `BLITTABLE`, and a
        # CONCRETE PRIMITIVE NAME — `H IS int32, int64, uint32, uint64`.
        #
        # Naming the primitives you want is now a legal atom form, and it says
        # exactly what `PRIMITIVE (EXCEPT …)` says the long way round. Without
        # this branch the positive list parsed and satisfied correctly but was
        # still read as possibly-owning, so `.cachedHash = h` on such a param
        # was rejected as E3023 and the author was told to `:= DUPLICATE` a
        # `uint64` (found on CollisionNode.ev).
        if not any(
            getattr(a, "name", None) in ("BLITTABLE", "PRIMITIVE")
            or _value_semantic_primitive(getattr(a, "name", "") or "")
            for a in atoms
        ):
            return True
    return False


def qualifier_pins_param_to_primitive(qualifier, type_param_name) -> "str | None":
    """Does:    names the single CONCRETE PRIMITIVE a type parameter is pinned to.
    When:    expr_diagnostics (_resolve_param, _resolve_pinned), replacing a pinned
             parameter name by its primitive before a conversion-registry lookup.
    Expects: qualifier: the declaration's Qualifier, or None. type_param_name: the param.
    Returns: the primitive's name when the pinning is UNAMBIGUOUS (below).
    Mutates: nothing.
    Fails:   returns None for a missing qualifier or constraint, an AND-group, an EXCEPT, an
             atom that is not a value-semantic primitive, or two different primitives.
    Errors:  never.

    `TEMPLATE: GIVEN TYPE K IS binary:` admits exactly one type, so inside that
    template `K` and `binary` denote the same thing — but only the qualifier
    knows it. Anything that resolves on a CONCRETE type name (the conversion
    registry is the first consumer) sees the parameter name and finds nothing.

    Returns the primitive's name only when the pinning is UNAMBIGUOUS: one
    alternative per constraint, one atom per alternative, that atom a primitive,
    and every alternative naming the SAME primitive. `H IS int32, int64` is
    deliberately NOT pinned — two instantiations could resolve differently, and
    a lookup that silently picked one would be wrong for the other. `EXCEPT`
    likewise disqualifies: it carves a set, and a set is not one type.

    Added 2026-09-15 for `StringKeyedDictionary`, where `K IS binary` made the
    whole byte substrate unconvertible: `buf[i] INTO uint64` resolved on `K`,
    found no registry entry, and reported E2086 — while the identical
    expression on a concrete `binary` compiled clean.
    """
    if qualifier is None:
        return None
    by_param = {c.type_param: c for c in (getattr(qualifier, "constraints", None) or [])}
    con = by_param.get(type_param_name)
    alts = getattr(con, "alternatives", None) or [] if con is not None else []
    if not alts:
        return None
    names: set = set()
    for alt in alts:
        atoms = getattr(alt, "atoms", None) or []
        if len(atoms) != 1:
            return None  # an AND-group names a conjunction, not a type
        a = atoms[0]
        nm = getattr(a, "name", "") or ""
        if getattr(a, "except_members", None) or not _value_semantic_primitive(nm):
            return None
        names.add(nm)
    return names.pop() if len(names) == 1 else None


def _value_semantic_primitive(name: str) -> bool:
    """Does:    tests whether a concrete primitive name is VALUE-COPYABLE.
    When:    qualifier_param_admits_owning and qualifier_pins_param_to_primitive, reading
             one constraint atom.
    Expects: name: an atom's name, or "".
    Returns: True for a primitive that is not move-only; False for "", a non-primitive
             name, or a move-only primitive.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    `opaque` is the exclusion and the reason this is not a bare
    `is_primitive` test: it is a MOVE-ONLY primitive (deleted C++ copy and
    assign), so `H IS opaque` admits a type whose `=` copy-constructs a
    deleted handle — the exact Bug #144 shape the caller exists to prevent.
    A positive list is only value-semantic if every name on it is.
    """
    from compiler.common import primitives as _p

    return bool(name) and _p.is_primitive(name) and not _p.is_move_only(name)


@dataclass
class ClassDecl:
    name: str
    # DEAD-CANDIDATE 2026-10-26 (Phase 8 step 6a): no reader outside parse/ — read extends_ref /
    # implements_refs through compiler/common/supertype_edges.py
    extends: str | None
    fields: list[FieldDecl]
    init: InitDecl | None
    methods: list[MethodDecl]
    # Multi-INIT support: additional constructor overloads beyond the
    # primary one in `init`. Empty list = single-INIT class (the typical
    # case). Order is source order. The validators / emitter walk
    # all_inits() = [init] + extra_inits when iterating.
    extra_inits: list[InitDecl] = field(default_factory=list)
    # DEAD-CANDIDATE 2026-10-26 (Phase 8 step 6a): no reader outside parse/ — read extends_ref /
    # implements_refs through compiler/common/supertype_edges.py
    implements: list[str] = field(default_factory=list)
    # The same edges' type ARGUMENTS, index-aligned with `implements` — `[[]]` for a
    # non-generic edge. `implements` fuses them into a C++ spelling (`Pair<A, B>`)
    # chosen for `.headers` round-trip fidelity; this is the structural form that
    # `IrClass.implements_resolved` carries into the sidecar.
    # DEAD-CANDIDATE 2026-10-26 (Phase 8 step 6a): no reader outside parse/ — read extends_ref /
    # implements_refs through compiler/common/supertype_edges.py
    implements_args: list[list[str]] = field(default_factory=list)
    # EXTENDS' type ARGUMENTS, the counterpart of `implements_args` for the single
    # parent (gh #220): `[]` when there is no parent or it is not generic. The
    # structured form, with nesting, is `extends_ref.params`.
    # DEAD-CANDIDATE 2026-10-26 (Phase 8 step 6a): no reader outside parse/ — read extends_ref /
    # implements_refs through compiler/common/supertype_edges.py
    extends_args: list[str] = field(default_factory=list)
    is_abstract: bool = False
    is_final: bool = False
    cleanup: list = field(default_factory=list)  # list[Stmt] — CLEANUP block body
    is_deprecated: str | None = None
    is_internal: bool = False  # §17: module-private, omitted from .headers
    # The mutually-exclusive kind of this CLASS-family decl (REGULAR / SINGLETON
    # / NAMESPACE). Set by the parser: `SINGLETON CLASS Foo` → SINGLETON,
    # `NAMESPACE Foo` → NAMESPACE, plain `CLASS Foo` → REGULAR. Replaces the
    # former is_singleton/is_namespace boolean pair (a NAMESPACE used to set
    # both). The `is_singleton`/`is_namespace` properties below derive from it
    # for back-compat with existing consumers. SINGLETON drives the analyzer's
    # rule (b) field ban [E1100], (c) MODIFY method [E1101], (d) inheritance ban
    # [E1102], and (e) INIT() ban [E1103].
    class_kind: ClassKind = ClassKind.REGULAR
    # CONVERSIONS operators (`OPERATOR AS|INTO ...`). Non-empty ONLY on a
    # conversions host, which is a NAMESPACE ClassDecl like any other — the
    # operators are what specializes it, not a separate node type. It used to be
    # its own `ConversionsDecl`, which the ANALYZER never walked (grep: the name
    # appeared only in the parser), so a conversions body had no enclosing host to
    # resolve an implicit-self sibling call against, and build_ir compensated with
    # a `_conv_host` branch. One construct, one node.
    operators: list = field(default_factory=list)  # list[ConversionOp]
    # SHARED class-prefix modifier (V1 Part H, 2026-05-28) — an interior-
    # mutable, internally-synchronized monitor. Set by the parser when
    # `SHARED CLASS Foo` is declared. Required for a type held via
    # `SHARED MUTABLE REFERENCE`. The analyzer enforces: the class must
    # `IMPLEMENTS Shareable` and have all data fields PRIVATE; the
    # internal synchronization itself is the author's responsibility
    # (auto-gating is the deferred `AUTO SYNCHRONIZED CLASS` form).
    is_shared: bool = False
    # IMMUTABLE class modifier (I.K.i(c), Brian 2026-11-23) — an instance cannot
    # change once INIT returns. Set by the parser on `IMMUTABLE CLASS Foo`;
    # immutable_class_diagnostics enforces the five rules (E6114–E6118). An
    # analyzer fact only: it changes no lowering.
    is_immutable: bool = False
    # HIDDEN class-prefix modifier (V1 #16) — a concrete impl that may only
    # appear as the target of CREATE. Set by the parser when `HIDDEN CLASS
    # Foo` is declared. hidden_class_diagnostics enforces: non-empty
    # implements/extends [E1130] and no use as a type [E1131].
    is_hidden: bool = False
    # DEMAGIC C1: parametric class declaration. Type parameter names from
    # `CLASS Foo[T]` / `CLASS Foo[K, V]`. Empty list = non-parametric.
    type_params: list[str] = field(default_factory=list)
    # V1 Part I (language_version 2.0): mandatory template qualifier
    # expression on every templated CLASS. None on non-templated classes
    # by construction. None on a templated class is the error condition
    # template_qualifier_diagnostics fires at the definition site
    # (gated behind language_version >= "2.0"). Populated by the parser
    # when a `TEMPLATE: GIVEN ... :` block precedes the CLASS header.
    qualifier: Qualifier | None = None
    # Forward-declaration marker: True when this ClassDecl came from a
    # `.headers` file (parsed by `parse_headers_file` with the parser's
    # `headers_mode=True`). The class's method declarations carry
    # signatures only — bodies are `[]` because there's no body in the
    # source. Passes that need to distinguish "no body because the
    # source is unavailable" from "no body because the author wrote
    # nothing" should check this flag. Bug #27's FINAL-class inliner
    # uses it to decline inlining of dep classes — the actual method
    # implementation is in the linked dylib and must be reached via
    # regular dispatch, not a no-op stmt-expr splice.
    is_forward_decl: bool = False
    # Approach (a2): this ClassDecl was authored as a `PRIMITIVE { … }` block
    # (a kernel-only, non-developer-instantiable value-class). A body-bearing
    # PRIMITIVE lowers through the full class pipeline as a value-class; set by
    # parse_primitive_decl. (Signature-only PRIMITIVEs like `opaque` stay a
    # PrimitiveDecl — hand-written C++ shim, doc-only.) Backs number/complex
    # and the V2 decimal128.
    is_primitive: bool = False
    # PRIVATE nested type declarations (EnumDecl / StructDecl) declared
    # inside the CLASS body. Class-scoped, never hoisted into the module
    # symbol tables — except, behind the native-array switch gate, a nested
    # ENUM (analyze/hoist_nested_enums.py), which moves to `hoisted_enums`.
    # Mirrors StructDecl.nested_decls.
    nested_decls: list = field(default_factory=list)
    # The nested ENUMs the switch gate hoisted to module scope, under their
    # compiler-made names: still this class's, so the class-scoped checks
    # (W10050, an unused nested type) read them here.
    hoisted_enums: list = field(default_factory=list)
    line: int = 0
    source_file: str = ""
    doc_comment: str = ""
    # #15 Phase 2 — span coordinates. This class declares its own
    # `source_file`, so it CANNOT inherit `_NodeMeta` (a redeclared
    # kw_only base field loses kw_only and reorders __init__ —
    # spike 8). The fields are therefore declared here instead.
    col: int = 0
    end_line: int = 0
    end_col: int = 0
    # SPAN-CARRYING SUPERTYPE REFS — parallel to `extends` / `implements`, which
    # stay plain strings so no consumer changes.
    #
    # `implements` is a `list[str]` and `extends` a `str`: the name of a
    # supertype has no position anywhere in the AST. A diagnostic about an
    # undeclared one could therefore only point at the ClassDecl, whose span is
    # the WHOLE CLASS BODY — so E2103 rendered a caret under the `C` of `CLASS`
    # and a "… through line 43" tail, blaming the class name for a bad interface
    # name (gh #260, 2026-09-03). These carry the token span of each supertype
    # name so the caret lands on the name the developer got wrong.
    #
    # Populated by `parse_class`; EMPTY on a ClassDecl built anywhere else
    # (headers parsing, synthesis, tests), which is why every reader must treat
    # absence as "no span available" and fall back rather than assume alignment
    # with `implements` by index.
    extends_ref: object | None = None  # TypeRef | None
    implements_refs: list = field(default_factory=list)  # list[TypeRef]

    # ── PROVENANCE (template-monomorphization design §6.3.1 item 2) — set by
    # SUBSTITUTE on an instance, empty on every authored class. The origin travels
    # as DATA so no later phase re-derives it from a name string:
    #   template_id        the template's §9 head, `ENVZN:Array` (home module, not the consumer)
    #   template_args      the type-argument TypeRefs it was instantiated over
    #   instantiated_from  (file, line, col) of the use that caused it, or None
    #   is_archetype       an analysis-only instance over a synthesized argument (§6.7):
    #                      analyzed by run 2, never emitted or written to .headers/.evir
    template_id: str | None = None
    # Phase 9 of 11, step 4 — set by SUBSTITUTE when the template's qualifier admitted
    # this instance's type arguments (`substitute._qualifier_admits`, or the generic-method
    # paths in `templates/methods.py`). The judgment record `generic_proofs` reads for
    # QUALIFIER_ADMITS_INSTANCE; False on every authored declaration.
    qualifier_admitted: bool = False
    template_args: list = field(default_factory=list)  # list[TypeRef]
    instantiated_from: tuple | None = None
    is_archetype: bool = False
    #   dropped_arm_reads  every name read in a compile-time `WHEN T IS` arm the
    #                      instance dropped: still read in the source (W10091)
    dropped_arm_reads: frozenset = frozenset()

    # Derived flags over `class_kind`. Mutually exclusive (Phase B): a NAMESPACE
    # is NOT a singleton. Sites that want "static receiver: singleton OR namespace"
    # (method resolution, static-call binding) must test BOTH or the enum directly;
    # sites that want a true singleton (the `_Name` instance rename, `.`-render) get
    # exactly that. `is_singleton` no longer silently includes namespaces.
    @property
    def is_namespace(self) -> bool:
        """Does:    tests whether the class is a NAMESPACE.
        When:    readers that ask a declaration its kind, e.g. _build_type_universe and
                 driver/headers_writer.
        Expects: nothing.
        Returns: True when `class_kind` is NAMESPACE.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.class_kind is ClassKind.NAMESPACE

    @property
    def is_singleton(self) -> bool:
        """Does:    tests whether the class is a true SINGLETON; a NAMESPACE is not one.
        When:    readers that ask a declaration its kind, e.g. _build_type_universe.
        Expects: nothing.
        Returns: True when `class_kind` is SINGLETON.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.class_kind is ClassKind.SINGLETON

    @property
    def is_value_class(self) -> bool:
        """Does:    tests whether the class was declared `VALUE CLASS`.
        When:    readers that ask a declaration its kind, e.g. _build_type_universe and
                 driver/headers_writer.
        Expects: nothing.
        Returns: True when `class_kind` is VALUE_CLASS.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.class_kind is ClassKind.VALUE_CLASS


@dataclass
class EnumDecl(_NodeMeta):
    name: str
    cases: list[str]
    is_internal: bool = False  # §17: module-private, omitted from .headers
    doc_comment: str = ""
    # #15 Phase 2 — source line (see `_NodeMeta` for col/end_*).
    line: int = 0


@dataclass
class MethodSig(_NodeMeta):
    name: str
    params: list[Param]
    return_type: TypeRef
    return_name: str
    extra_returns: list = field(default_factory=list)  # list[Param] for multi-return
    # Bug #33: interface declarations of REFERENCE-returning methods.
    returns_is_reference: bool = False
    # Reference-checker 2.0: interface declaration of MUTABLE REFERENCE return.
    returns_is_mutable_reference: bool = False
    # Phase 1e: interface declaration uses pipe `|` separator in multi-
    # return — mutually-exclusive result-style return.
    return_is_pipe: bool = False
    # MODIFY — interface declaration of a mutating method. Concrete
    # implementations must also be MODIFY (compiler enforces the match).
    is_modify: bool = False
    doc_comment: str = ""
    # #15 Phase 2 — source line (see `_NodeMeta` for col/end_*).
    line: int = 0


@dataclass
class ForeignDecl(_NodeMeta):
    """§17 FOREIGN declaration — a free C/C++ function signature, declared at
    the top of a .ev file and implemented in a sibling .hpp/.cpp in the
    module. Carries no body; the Envzn compiler only type-checks calls
    against this signature. Shape parallels MethodSig (param list, return
    type, optional multi-return) but has no receiver."""

    name: str
    params: list[Param]
    return_type: TypeRef
    return_name: str
    extra_returns: list = field(default_factory=list)  # list[Param] for multi-return
    # V1 Part E: True when declared as `FOREIGN BIND ...` (the modern form);
    # False for the legacy bodyless `FOREIGN funcname(...)` declaration.
    is_bind: bool = False
    # A generic FOREIGN BIND, `FOREIGN BIND ev_arr_reserve[T](…, LAYOUT OF T)`,
    # qualified by the TEMPLATE line above it. The C function is ONE symbol; only a
    # call's compiler-filled `LAYOUT OF T` / `ELEMENT OF T` arguments depend on T
    # (native-array-primitive-design §16).
    type_params: list = field(default_factory=list)
    qualifier: object | None = None
    # Its compiler-filled parameters, kept OUT of `params` so every arity and
    # typing check sees only what a caller writes: each a `Param` with `fact` set,
    # and `fact_pos` its index in the C argument list (explicit params fill the rest).
    facts: list = field(default_factory=list)
    # A generic bind's `RETURNS REFERENCE T` / `RETURNS MUTABLE REFERENCE T`: C returns
    # the address of a T it owns (a cell), typed in Envzn as a borrow of it. Only the
    # bind's own `T` may be returned so (E1143); every other FOREIGN return is a value
    # (native-array-primitive-design §2.1).
    returns_is_reference: bool = False
    returns_is_mutable_reference: bool = False
    # V1 Part E: SETS_ERRNO(<sentinel>). When not None, holds the sentinel
    # literal Expr (the return value that signals failure); the binding is a
    # pipe-XOR producer and the emitter wraps it with an errno snapshot.
    # Does the RETURNS list SPELL the pipe? `RETURNS (int32 fd | STATUS status)`
    # is a pipe; `RETURNS int32` is not, whatever the call site does with it.
    # The parser has always computed this — `_parse_returns` returns it sixth —
    # and the FOREIGN path alone threw it away, which is how a `SETS_ERRNO`
    # binding came to be pipe-XOR at its call site while its declaration said
    # `RETURNS int32`. (Brian, 2026-09-22: "if there's no pipe char | present in
    # the RETURNS list, then it is NOT a pipe.")
    return_is_pipe: bool = False
    sets_errno_sentinel: object | None = None
    # V1 Part E: owned-return marker. None = callee-owned (no free);
    # "free" = `$*` (compiler frees with `::free()`); any other string = the
    # named freer C symbol from `$(<freer>)`. String-return bindings only.
    owned_return: str | None = None
    # `CALLED_BY_EMITTER` — the binding is reached by compiler-SYNTHESIZED C++,
    # never by a `FOREIGN::name(...)` call in this file. The unused-FOREIGN
    # warning counts `.ev` call sites only, so without this marker a declaration
    # that only emitted code calls looks dead and the remedy it suggests
    # ("Remove it") would break the build. Declares intent at the site rather
    # than teaching the analyzer a list of kernel symbol names.
    called_by_emitter: bool = False
    # The concrete class a `Dictionary[String, String, H]` return is MARSHALLED
    # into (`ChainedHashDictionary[String, String, H]`), stamped by the analyzer
    # (`analyze/foreign_marshal.py`) so the class is a use COLLECT sees and
    # RETARGET points at its instance — the emitter used to rebuild it by name,
    # a use no source line names (gh #438). None for every other return.
    marshal_impl: object | None = None
    # The C prototype the module's catalog gives this binding (one C type per
    # parameter, and the return), stamped by `check_against_c_catalog` and carried
    # onto `IrForeignBind`. Empty / None with no catalog (single-file mode).
    c_params: tuple = ()
    c_return: str | None = None
    # True when `check_against_c_catalog` compared this binding with its C declaration
    # and found nothing (Phase 9 of 11, step 4); the census proof reads it.
    c_catalog_agrees: bool = False
    # True when `validate_foreign_bind_decls` found every slot able to cross the C
    # boundary (Phase 9 of 11, step 4); the census proof reads it.
    boundary_checked: bool = False
    line: int = 0
    doc_comment: str = ""
    # Where a DEPENDENCY's declaration came from when `.headers` did not carry it:
    # `"evir:<module>"` (plan Phase 5, `driver/foreign_resolution.py`). Empty for
    # every declaration the parser read.
    resolved_from: str = ""


@dataclass
class AliasDecl:
    """DESIGN_QUEUE #48 — `ALIAS <fully-qualified-name>`, a FILE-SCOPED import.
    Declared at the top of a .ev file (after MODULE, before any CLASS/INTERFACE/
    NAMESPACE), it binds the SHORT name to the qualified target for the rest of
    THIS file only. Two forms, distinguished by the qualifier:
      • `ALIAS Mod::Type`  (`::`) — a dep TYPE; bare `Type` resolves to `Mod::Type`.
      • `ALIAS Ns.func`    (`.`)  — a NAMESPACE free function; bare `func(...)`
        resolves to `Ns.func(...)` (the `.` qualifier is no longer required).
    `short_name` is the final segment; `is_namespace_func` records which form.
    Any ambiguity (the short name collides with a local/other-import) is an error."""

    qualified_name: str  # as written: "Json::JsonWriter" / "HexCodec.toHex" / "Math"
    short_name: str  # the bound short name: "JsonWriter" / "toHex" / "Math"
    # The module qualifier of the `ALIAS Mod::Type` form ("Json"), stored apart
    # so a reader needing (module, type) reads it with `short_name` instead of
    # re-splitting `qualified_name` (Phase 8 step 4). None for the `.` and the
    # whole-namespace forms, whose qualifier is not a module.
    qualified_name_namespace: str | None = field(default=None, kw_only=True)
    is_namespace_func: bool = False  # True for the `.` (namespace-function) form
    is_whole_namespace: bool = False  # True for the bare `ALIAS Math` (import-all) form
    source_file: str = ""
    line: int = 0
    # #15 Phase 2 — span coordinates. This class declares its own
    # `source_file`, so it CANNOT inherit `_NodeMeta` (a redeclared
    # kw_only base field loses kw_only and reorders __init__ —
    # spike 8). The fields are therefore declared here instead.
    col: int = 0
    end_line: int = 0
    end_col: int = 0


@dataclass
class ForeignConstantDecl(_NodeMeta):
    """V1 Part E — `FOREIGN BIND CONSTANT <int-type> <NAME>`. Binds a single
    C integer constant (typically a preprocessor macro: O_RDONLY, …),
    resolved at link time through a generated C macro shim. Declared at the
    top of a .ev file alongside FOREIGN BIND functions."""

    type: TypeRef
    name: str
    line: int = 0
    doc_comment: str = ""


@dataclass
class ForeignTypeBindDecl(_NodeMeta):
    """V1 Part E — `FOREIGN_TYPE BIND opaque <Name>` (a named opaque handle
    type — a newtype over `opaque`, lowered to `void*`) or
    `FOREIGN_TYPE BIND (<cpp type>) <Name>` (a TYPED POINTER handle to the
    bound C type — lowered to `<cpp type> *` — so it passes directly to a C
    function expecting that pointer, with no `void*`→`T*` shim). The concrete
    form may carry an optional `{ field-list }` body declaring readable
    members of the bound C struct (e.g. `struct addrinfo`'s
    `ai_family`/`ai_next`); a field read on such a handle lowers to
    `(recv)->field`. `kind` is "opaque" or "concrete"; `cpp_type` is the
    verbatim C++ pointee text for the concrete form, None for opaque;
    `fields` is the (possibly empty) list of declared `FieldDecl`s — the
    Envzn field name is the C member name."""

    name: str
    kind: str  # "opaque" | "concrete"
    cpp_type: str | None = None
    fields: list = field(default_factory=list)  # list[FieldDecl]
    line: int = 0
    doc_comment: str = ""
    # "scalar" | "aggregate" | "pointer" | "unknown": what the platform's C catalog says the
    # bound C type is (c_catalog.classify_foreign), stamped by
    # analyze/foreign_bind_diagnostics.check_against_c_catalog before typing. None for the
    # opaque form, and when there is no catalog (`--single`). foreign-scalar-type-design §3.
    category: str | None = None


@dataclass
class InterfaceDecl:
    name: str
    methods: list[MethodSig]
    # PARENT INTERFACES — a LIST since 2026-09-14 (Constitution I.K.ii(a): "an
    # interface may extend one or more other interfaces"). It was `str | None`
    # for as long as the parser accepted only one, which is why
    # `INTERFACE Dictionary EXTENDS Cloneable, Equatable OF Dictionary,
    # Comparable OF Dictionary` was a parse error against a spec that had
    # always allowed it.
    #
    # A CLASS is NOT affected: `ClassDecl.extends` stays a single `str`, and one
    # parent class remains the rule (E6018). Only the INTERFACE side is a list —
    # an interface is a contract, and composing contracts carries none of the
    # layout ambiguity that multiple base CLASSES would.
    #
    # Entries are qualified/templated exactly as before ("mod::Parent",
    # "Parent<T>"); only the arity changed.
    # DEAD-CANDIDATE 2026-10-26 (Phase 8 step 6a): no reader outside parse/ — read extends_refs
    # through compiler/common/supertype_edges.py
    extends: list[str] = field(default_factory=list)
    # Span-carrying refs parallel to `extends` BY INDEX — the same relationship
    # `ClassDecl.implements_refs` has to `implements`, and for the same reason:
    # `extends` holds the normalised templated string, which is not a type this
    # compiler can resolve, while a diagnostic needs the NAME's own range so the
    # caret lands on the one parent at fault rather than the whole clause.
    extends_refs: list = field(default_factory=list)  # list[TypeRef]
    # The same parents' type ARGUMENTS, index-aligned with `extends` — `[[]]` for a
    # non-generic parent (gh #220). Mirrors `ClassDecl.implements_args`; the
    # structured form, with nesting, is each `extends_refs[i].params`.
    # DEAD-CANDIDATE 2026-10-26 (Phase 8 step 6a): no reader outside parse/ — read extends_refs
    # through compiler/common/supertype_edges.py
    extends_args: list[list[str]] = field(default_factory=list)
    # DEMAGIC C1: parametric interface declaration. Type parameter names
    # from `INTERFACE Iterator[T]` / `INTERFACE Pair[K, V]`. Empty list =
    # non-parametric. Drives `template<typename ...>` wrapping in emit.
    type_params: list[str] = field(default_factory=list)
    # V1 #16 (language_version 2.0): optional template qualifier on a
    # parametric INTERFACE (e.g. Hasher[T], Dictionary[K, V, H]). Mirrors
    # ClassDecl.qualifier. None on a parametric interface is the error
    # condition template_qualifier_diagnostics fires (E2110). Populated by
    # the parser when a `TEMPLATE: GIVEN ... :` block precedes INTERFACE.
    qualifier: Qualifier | None = None
    doc_comment: str = ""
    # Source location of the `INTERFACE` keyword — populated by the parser so
    # diagnostics (e.g. E2110 missing-qualifier) point at the declaration
    # instead of `:0:0`.
    line: int = 0
    source_file: str = ""
    # #15 Phase 2 — span coordinates. This class declares its own
    # `source_file`, so it CANNOT inherit `_NodeMeta` (a redeclared
    # kw_only base field loses kw_only and reorders __init__ —
    # spike 8). The fields are therefore declared here instead.
    col: int = 0
    end_line: int = 0
    end_col: int = 0
    # PROVENANCE — the same four fields as ClassDecl's (§6.3.1 item 2; §6.6 R9:
    # a parametric interface is instantiated by the same pipeline).
    template_id: str | None = None
    # Phase 9 of 11, step 4 — set by SUBSTITUTE when the template's qualifier admitted
    # this instance's type arguments (`substitute._qualifier_admits`, or the generic-method
    # paths in `templates/methods.py`). The judgment record `generic_proofs` reads for
    # QUALIFIER_ADMITS_INSTANCE; False on every authored declaration.
    qualifier_admitted: bool = False
    template_args: list = field(default_factory=list)  # list[TypeRef]
    instantiated_from: tuple | None = None
    is_archetype: bool = False


@dataclass
class StructDecl(_NodeMeta):
    name: str
    fields: list  # list[FieldDecl]
    is_internal: bool = False  # §17: module-private, omitted from .headers
    nested_decls: list = field(
        default_factory=list
    )  # list[GroupDecl|EnumDecl] declared inside the STRUCT body
    # Bug #47: parametric STRUCT declaration. `STRUCT Foo[T]` /
    # `STRUCT Foo[K, V]`. Type parameter names from the bracket tail.
    # Empty list = non-parametric (the typical case). Drives
    # `template<typename ...>` wrapping in emit_struct.
    type_params: list[str] = field(default_factory=list)
    doc_comment: str = ""
    # #15 Phase 2 — source line (see `_NodeMeta` for col/end_*).
    line: int = 0


@dataclass
class UnionDecl(_NodeMeta):
    # Stage 0 (number/complex substrate): a kernel-internal storage construct
    # holding exactly one of its typed alternatives at a time, with NO
    # discriminant of its own — the enclosing value-class owns the tag. Legal
    # only in the ENVZN kernel (union_diagnostics E6061); lowers to a C++
    # `union`. Mirrors StructDecl but value-arm fields, no methods/INIT.
    name: str
    fields: list  # list[FieldDecl] — the union arms
    is_internal: bool = False
    doc_comment: str = ""
    # #15 Phase 2 — source line (see `_NodeMeta` for col/end_*).
    line: int = 0


@dataclass
class GroupDecl(_NodeMeta):
    name: str
    members: list[str]  # type names belonging to this group (bare)
    # The module qualifier of each member, PARALLEL to `members` (same length):
    # `mod::Type` is stored as `members[i] = "Type"`, `member_namespaces[i] =
    # "mod"` (Phase 8 step 4); None for a member written bare. Empty only for a
    # group built without one (synthesized), which reads as all-bare.
    member_namespaces: list[str | None] = field(default_factory=list, kw_only=True)
    doc_comment: str = ""
    # #15 Phase 2 — source line (see `_NodeMeta` for col/end_*).
    line: int = 0
    # #14 — per-member (line, col), parallel to `members`. A PARALLEL LIST
    # rather than a member dataclass because `.members` is read as a plain
    # `list[str]` in ~10 places (symbols, type_resolution, the `.headers`
    # writer, the qualifier EXCEPT check) and must not change shape.
    #
    # Empty when the group came from a `.headers` re-parse — which is correct,
    # not a gap: a dep module's group was already diagnosed where it was
    # authored, and re-diagnosing it would report another module's source.
    # Consumers therefore fall back to the group's own line.
    member_spans: list[tuple[int, int]] = field(default_factory=list, compare=False, kw_only=True)

    def member_namespace(self, index: int) -> "str | None":
        """Does:    names the module qualifier of one GROUP member.
        When:    qualified_members, build_ir's builder.lower_group and
                 template_qualifier_diagnostics.
        Expects: index: the member's position in `members`.
        Returns: the qualifier, or None when the member is bare.
        Mutates: nothing.
        Fails:   returns None for an index past `member_namespaces`, so a group whose list
                 was never filled (synthesized) reads as all bare.
        Errors:  never.
        """
        return self.member_namespaces[index] if index < len(self.member_namespaces) else None

    @property
    def qualified_members(self) -> list[str]:
        """Does:    renders the members in their joined `mod::X` spelling (`_joined`).
        When:    a reader that keys a table or renders a message by them:
                 _build_type_universe, driver/headers_writer, kernel_inventory,
                 serde_diagnostics, group_diagnostics, analyze/support.py. Retires with
                 step 3's keys.
        Expects: nothing.
        Returns: one string per member, in order; bare where the member is unqualified.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return [
            _joined(self.member_namespace(index), member)
            for index, member in enumerate(self.members)
        ]


@dataclass
class PrimitiveDecl:
    """V1 Part G — top-level declaration for a primitive type that carries
    methods (and optionally fields, reserved for future complex_*/decimal128
    populating). The runtime implementation lives in a hand-written
    `EV_<name>.hpp`; this declaration is doc-only — the compiler does
    not emit a `.hpp` from it. Parses parallel to CLASS / ENUM / STRUCT /
    INTERFACE; the body admits FieldDecl + MethodDecl, with the new
    `METHOD [T] name(...)` form (method-level type parameters) restricted
    to this context."""

    name: str
    fields: list  # list[FieldDecl]
    methods: list  # list[MethodDecl]
    line: int = 0
    source_file: str = ""
    doc_comment: str = ""
    # #15 Phase 2 — span coordinates. This class declares its own
    # `source_file`, so it CANNOT inherit `_NodeMeta` (a redeclared
    # kw_only base field loses kw_only and reorders __init__ —
    # spike 8). The fields are therefore declared here instead.
    col: int = 0
    end_line: int = 0
    end_col: int = 0


@dataclass
class ConversionOp:
    """One `OPERATOR AS|INTO (FROM <src>) RETURNS <tgt> { ... }` inside a
    CONVERSIONS block (or hosted on a CLASS). `kind` is "AS" (lossy) or "INTO"
    (lossless); fallibility is read from the return shape — `return_is_pipe`
    True for a `(T | STATUS)` pipe-XOR. Lowers to a free function in the host
    namespace. The return fields mirror MethodDecl so analyzer/emitter can
    reuse method-return logic."""

    kind: str  # "AS" | "INTO"
    from_param: "Param"  # the single FROM <type> <name> source parameter
    return_type: "TypeRef"
    return_name: str
    body: list  # list[Stmt]
    extra_returns: list = field(default_factory=list)  # list[Param] (pipe/multi)
    returns_is_reference: bool = False
    returns_is_mutable_reference: bool = False
    return_is_pipe: bool = False
    line: int = 0
    source_file: str = ""
    doc_comment: str = ""
    # The operator's EXTENT, as `MethodDecl` has carried since #15 Phase 1. Without
    # these `spanned()` had nothing to write, so an operator's span was the POINT of
    # its `AS`/`INTO` keyword and its `IrConversionOp` frame covered one line of a
    # multi-line body (translate REQUEST_evir_completeness, the piece left over).
    col: int = 0
    end_line: int = 0
    end_col: int = 0


@dataclass
class ConversionsDecl:
    """V1 Part F piece 4 — `CONVERSIONS Name { OPERATOR AS/INTO ... }` top-level
    construct. A typeless registry of conversion operators; lowers to a C++
    `namespace Name`. Never instantiated, never named at a use site."""

    name: str
    operators: list  # list[ConversionOp]
    helpers: list = field(
        default_factory=list
    )  # list[MethodDecl] — PRIVATE shared helpers, lowered to namespace-internal free functions
    line: int = 0
    source_file: str = ""
    doc_comment: str = ""
    # #15 Phase 2 — span coordinates. This class declares its own
    # `source_file`, so it CANNOT inherit `_NodeMeta` (a redeclared
    # kw_only base field loses kw_only and reorders __init__ —
    # spike 8). The fields are therefore declared here instead.
    col: int = 0
    end_line: int = 0
    end_col: int = 0


@dataclass
class Program:
    classes: list[ClassDecl]
    enums: list[EnumDecl]
    interfaces: list[InterfaceDecl] = field(default_factory=list)
    structs: list[StructDecl] = field(default_factory=list)
    groups: list[GroupDecl] = field(default_factory=list)
    # Stage 0 (number/complex substrate): kernel-internal UNION storage decls,
    # top-level parallel to structs. Empty outside the ENVZN kernel.
    unions: list = field(default_factory=list)  # list[UnionDecl]
    module_name: str | None = (
        None  # value of the `MODULE <name>` declaration at top of file, if present
    )
    # #48 ALIAS — file-scoped dep imports (`ALIAS Mod::Type` / `ALIAS Ns.func`),
    # declared at file top. Each `AliasDecl` carries source_file, so resolution is
    # per-file even after per-module symbol merge.
    aliases: list = field(default_factory=list)  # list[AliasDecl]
    foreigns: list = field(
        default_factory=list
    )  # list[ForeignDecl] — §17 FOREIGN declarations at file top
    # V1 Part E: FOREIGN BIND CONSTANT and FOREIGN_TYPE BIND declarations,
    # also at file top alongside `foreigns`.
    foreign_constants: list = field(default_factory=list)  # list[ForeignConstantDecl]
    foreign_type_binds: list = field(default_factory=list)  # list[ForeignTypeBindDecl]
    # D-b (#76 §7.4): a dependency's templates as PUBLISHED — whole, bodies included —
    # read from its `.headers`. Cross-module instantiation (§7) re-lowers from these;
    # `classes`/`interfaces` keep the signature-only form every other consumer reads.
    published_templates: list = field(default_factory=list)
    # V1 Part G: PRIMITIVE-block declarations (top-level, parallel to
    # classes/structs/etc.). Currently only `opaque.ev` populates this.
    # PrimitiveDecls are doc-only — module driver skips emission since
    # the runtime is hand-written (e.g. `EV_opaque.hpp`).
    primitives: list = field(default_factory=list)  # list[PrimitiveDecl]
    # V1 Part F piece 4: CONVERSIONS-block declarations (top-level, parallel
    # to classes/groups/etc.). Each lowers to a C++ namespace of conversion
    # operator free functions; reached via the `AS`/`INTO` use-site operators.
    conversions: list = field(default_factory=list)  # list[ConversionsDecl]
    # Phase 0 (analyzer-pass plan): SymbolTables snapshot attached by
    # `compile_module` once dep programs are resolved. None for programs
    # that haven't been through the symbol-build step (e.g. parsed-but-
    # not-compiled headers, parser unit tests).
    symbols: object | None = None
    # ── ANALYZER SIDE-CHANNELS ───────────────────────────────────────────────
    # A pass computes a whole-program fact and attaches it here for a LATER
    # consumer; `analyze/pass_registry.py` declares the handoff explicitly
    # (`produces=frozenset({"handle_guarantors"})`), so this is the designed
    # mechanism, not an accident.
    #
    # DECLARED, because they were not. Both were assigned dynamically and mypy
    # reported `"Program" has no attribute …` — two of the 29 banked `analyze`
    # errors. Worse, the alternative of writing them through `setattr` makes
    # them INVISIBLE to mypy, so the pattern could grow without ever moving the
    # ratchet. Loosely typed on purpose: naming the real types would make the
    # parse-phase AST import from `analyze`, the layering violation
    # `symbols: object | None` above already avoids. (2026-09-03.)
    #
    # `shared_eligible_types` — frozenset of SHARED-eligible base class names,
    #   from `populate_shared_eligible_types`, read by the emitter.
    shared_eligible_types: object | None = None
    # `handle_guarantors` — {(class, method): guarantors}, from
    #   `lifetime_analysis`, keyed for the reference/lifetime walk.
    handle_guarantors: object | None = None
    # `dep_sidecars` — {module_name: SidecarIndex} for every dependency whose
    #   `.evir` verified (Phase 3B). Published by `analyze/driver.analyze_program` and read by
    #   `build_ir`, which is reached through four emit entry points — threading a
    #   parameter through all of them to deliver one optional map would be a wider
    #   change than the feature. `object | None` for the same layering reason
    #   `symbols` and `handle_guarantors` above use it: `ast_nodes` must not import
    #   from `evir/`.
    dep_sidecars: object | None = None
    # `_e2103_reported` — {(file, line, name)} already reported by
    #   `undefined_type_diagnostics`, so `cross_module_diagnostics` does not
    #   emit a SECOND E2103 for the same undeclared type (one error, one
    #   message). Published at the end of that pass.
    _e2103_reported: object | None = None
    # Phase 1 (analyzer-pass plan): expression-type side table populated
    # after symbol resolution. `id(expr_node) → TypeRef`. None for
    # programs that skipped the typing pass.
    expr_types: object | None = None
    # Phase 8 of 11, step 7 — the `resolve_names` prepare's answers, both keyed by
    # a TypeRef's nid: the strict ResolvedType of every declaration-position and
    # supertype TypeRef, and the TypeResolutionRefused of each name that resolves
    # to nothing. E2103 decides from the refusals. None until the prepare runs
    # (`ensure_names_resolved` runs it for a caller that drives a check directly).
    # Side tables holding no AST node, so no tree walk re-enters the tree through
    # them; excluded from the node index.
    resolved_declared_types: dict | None = None
    declared_type_refusals: dict | None = None
    # Phase 8 of 11, step 8 — every expression type in `expr_types`, resolved
    # (same node ids, ResolvedType values); read through
    # `analyze/resolve_names.resolved_type_of`. Excluded from the node index.
    expr_resolved_types: dict | None = None
    # The expression types that resolved to nothing (node id -> (location,
    # TypeResolutionRefused)), each recorded above as UNKNOWN; a defect unless the
    # build reported an error (`check_expression_type_refusals`). Excluded from the
    # node index.
    expression_type_refusals: dict | None = None
    # Phase 8 of 11, step 17 — each method call's resolution (call nid ->
    # `common.call_resolution.CallResolution`), recorded by the `call_resolutions`
    # prepare and read by build_ir. Excluded from the node index.
    call_resolutions: dict | None = None
    # Phase 9 of 11, step 1 (1A) — each operator's lowering (BinaryExpr / UnaryExpr
    # nid -> `common.operator_plan.OperatorPlan`), recorded by the `operator_plans`
    # prepare and followed by build_ir. Excluded from the node index.
    operator_plans: dict | None = None
    # Phase 9 of 11, step 4 — the verdict ledger (`analyze/acceptance/verdict_ledger.
    # VerdictLedger`), opened by the `verdict_ledger` prepare, so a rule vouches for a
    # node through the program it already reads (`acceptance/proof.vouch`). Excluded
    # from the node index.
    verdict_ledger: object = None
    # Phase 9 of 11, step 4 — the nids of arguments the null-safety rule found fit for
    # the REFERENCE parameter they land in (`field_validity_diagnostics`
    # `_check_reference_args`): a tracked place POPULATED there, or a value that is no
    # place at all. Read by the CALL_ARGUMENT_MODES proof. Excluded from the node index.
    reference_arguments_admitted: set | None = None
    # The nids of template uses written as the arguments of a retargeted use whose
    # own instance exists — admitted by the qualifier (`templates/retarget.py`).
    # Read by `generic_proofs`; None before RETARGET runs. Excluded from the index.
    template_arguments_admitted: set | None = None
    # The module-level claims a rule judged and found held BEFORE the verdict ledger
    # opened (the parser, the driver's structure checks, entry options, the GROUP
    # closure): each rule adds its claim's name as it completes. Read by
    # `module_proofs`; None until one does. Excluded from the node index.
    module_rules_held: set | None = None


# ── Module system dataclasses ──────────────────────────────────────────────────


@dataclass
class ModuleManifest:
    name: str
    version: str
    target: str  # "executable" or "shared_library"
    allows_foreign: bool = (
        False  # V1 Part E manifest merge (2026-05-17): `dependencies.json` is folded
    )
    # into `<ModuleName>.json`. These three fields carry what used to be a
    # separate file / sections:
    #   dependencies — list[Dependency] (was the whole `dependencies.json`)
    #   foreign      — ForeignMetadata: native headers / libraries / includePaths
    #   build_flags  — BuildFlags: the raw compiler/linker escape hatch
    dependencies: list = field(default_factory=list)
    foreign: object | None = None  # ForeignMetadata
    build_flags: object | None = None  # BuildFlags
    # Versioning subgroups (2026-06-22): name -> list of fnmatch patterns over
    # source files, for the per-subgroup build provenance written to
    # <outdir>/buildinfo.json (compiler/driver/buildinfo.py). Advisory metadata, never
    # read for compilation; absent for test-fixture modules (smokes/negatives).
    groups: dict = field(default_factory=dict)
    # Linter config (linter-design.md §4). Optional `lint` block in the
    # manifest mapping a diagnostic code → user-facing severity
    # (`off`/`info`/`warn`/`error`). Consumed ONLY by `envzn lint`
    # (`--lint`); inert for a normal build. Raw `{code-string: severity}`
    # as written; the driver normalizes keys to int codes for the sink.
    lint: dict = field(default_factory=dict)
    # epm-upgrade-design Part E (2026-10-08): the manifest's "entrypoint" key,
    # verbatim as written — None when the key is absent. Validated by
    # `load_entrypoint_manifest`, which falls back to entrypoint.json only when this is None.
    entrypoint: object | None = None
    # M5.D (kernel-runtime-natives-design.md §9.9 ruling 3): the manifest's
    # "thread-stack-size" key verbatim (None when absent), and the byte count
    # `load_thread_stack_size` validated it to (None = the 8 MB default).
    thread_stack_size: object | None = None
    thread_stack_bytes: int | None = None
    # The module's C signature catalog (`build/c-catalog.json`), loaded by the driver
    # before parsing (E9064 when absent). `c_catalog_report` is EV_C_CATALOG=report:
    # the analyzer then records its findings in `c_catalog_findings` instead of failing.
    c_catalog: dict | None = None
    c_catalog_report: bool = False
    c_catalog_findings: list = field(default_factory=list)


@dataclass
class EntryPoint:
    """The entry point of an executable module. Names the class whose
    `start() RETURNS STATUS` (the `TaskStarter` contract) the
    generated `int main()` should construct + invoke.

    The entry class comes from the manifest's `entrypoint` key
    (`<module>::<Class>::start`, epm-upgrade-design Part E), or from a
    sibling `entrypoint.json` (`{"class": "<Class>"}`) when the key is absent.

    Loaded by `load_entrypoint_manifest`. Per CONSTITUTION §21:
      - executable modules MUST declare an entry point (key or file)
      - shared_library modules MUST NOT declare one

    A program that takes arguments writes the key as an object (program-entry
    design §2): `options` describes each field of its options class, and
    `after_double_dash` names the program the words after `--` are handed to."""

    class_name: str
    options: tuple = ()  # tuple[OptionSpec, ...], manifest order
    after_double_dash: "str | None" = None
    commands: tuple = ()  # tuple[CommandSpec, ...], manifest order (§3b)


@dataclass
class CommandSpec:
    """One entry of the manifest's `entrypoint.commands` block (program-entry design
    §3b): a command word, its help, and the options-class fields it takes."""

    word: str
    help: str = ""
    options: tuple = ()  # field names (or `field.member`), as listed


@dataclass
class OptionSpec:
    """One entry of the manifest's `entrypoint.options` block: how the field of
    the same name is offered on the command line (program-entry design §2)."""

    name: str  # the field, or `field.member` for a struct member
    type: str  # the field's declared type, as the source spells it
    help: str = ""
    alias: str = ""  # one letter, or "" for none
    required: bool = False
    positional: bool = False
    forward: str = ""  # the program this option is also handed to
    command: bool = False  # the enum field that receives the chosen command (§3b)


@dataclass
class Dependency:
    name: str
    version: str
    path: str | None = None


@dataclass
class BuildFlags:
    compiler: list[str] = field(default_factory=list)
    linker: list[str] = field(default_factory=list)
    # Bug #7: explicit list of native source files (relative to the module folder)
    # to compile and link in addition to the top-level `*.cpp`/`*.c` glob.
    # Used by modules that vendor a native dependency tree (e.g. SQLite/SQLiteCpp).
    # Paths are resolved against the module folder, matching Bug #6's cwd convention.
    nativeSources: list[str] = field(default_factory=list)


@dataclass
class ForeignLibrary:
    """V1 Part E — a native library a module links. Contributes `-lname`,
    plus `-Lpath` when `path` is given (omitted for system-default search)."""

    name: str
    path: str | None = None


@dataclass
class ForeignMetadata:
    """V1 Part E — the manifest `foreign` block. Native-dependency metadata
    the compiler needs: C `headers` to `#include` in the emitted
    `{module}.cpp`, `libraries` to link, and `include_paths` (`-I`)."""

    headers: list[str] = field(default_factory=list)
    libraries: list = field(default_factory=list)  # list[ForeignLibrary]
    include_paths: list[str] = field(default_factory=list)


@dataclass
class ModuleHeaders:
    version: str
    program: Program


# ── Every node carries a nid (Phase 7 of 11, step 17) ────────────────────────────
# Until here only the 29 expression classes carried a `nid` (a declared field,
# stamped at construction by `_next_nid`). The verdict ledger of step 18 needs a
# stable key for EVERY node — statement, clause, declaration, TypeRef, Param — so
# each node class without a `nid` field is stamped here, from the same global
# counter, as the last act of its constructor.
#
# WHY AN ATTRIBUTE AND NOT A FIELD. A field would have to be declared on each of
# the 75 classes: `_NodeMeta` cannot carry it, because the expression classes
# redeclare `nid` as a non-kw_only field and a redeclared kw_only base field
# raises at class creation (the `line` finding of spike 8). It would also put a
# `nid` into `dataclasses.fields()`, which every field-derived walker,
# `__eq__` and `__repr__` read. As an attribute it is invisible to all three —
# which is what experiment E16 measured: emitted C++ byte-identical, `.evir`
# payloads identical; only expression nid VALUES shift, because statements now
# draw from the same counter (construction order is still deterministic).
#
# Copies: `copy.deepcopy` bypasses `__init__`, so a copied node inherits its
# source's nid, exactly as an expression always did — `restamp_nids` already
# re-stamps anything with a `nid` and records `_nid_provenance`, and
# `assert_nid_unique` now checks every node, not only expressions.
# `dataclasses.replace` runs `__init__`, so its result is stamped fresh.
def _stamp_every_node_with_a_nid() -> int:
    """Does:    wraps `__init__` on each dataclass in this module that has no `nid` field,
             so every instance is stamped.
    When:    once, when this module is imported (`_NID_STAMPED_CLASSES`).
    Expects: nothing; it reads the module's globals.
    Returns: how many classes were wrapped.
    Mutates: replaces `__init__` on each such class; the wrapper keeps the original's
             `__wrapped__`, `__qualname__` and `__doc__`.
    Fails:   never.
    Errors:  never.
    """
    import dataclasses as _dc

    wrapped = 0
    for cls in list(globals().values()):
        if not (isinstance(cls, type) and _dc.is_dataclass(cls) and cls.__module__ == __name__):
            continue
        if any(f.name == "nid" for f in _dc.fields(cls)):
            continue
        original = cls.__init__

        def __init__(self, *args, __original=original, **kwargs):
            """Does:    runs the class's original __init__, then stamps a fresh nid if none
                     was set.
            When:    every construction of a wrapped node class, dataclasses.replace
                     included; copy.deepcopy bypasses it.
            Expects: self: the new node. args, kwargs: forwarded unchanged. __original:
                     the original __init__, bound when the class was wrapped.
            Returns: nothing.
            Mutates: self.nid, and advances the nid counter.
            Fails:   never.
            Errors:  none of its own; an error from the original __init__ propagates.

            At runtime this docstring is replaced by the original's (`__doc__` is copied).
            """
            __original(self, *args, **kwargs)
            # A subclass's generated __init__ does not call its base's, but a
            # hand-written one might: stamp once.
            if "nid" not in self.__dict__:
                self.nid = _next_nid()

        __init__.__wrapped__ = original  # type: ignore[attr-defined]
        __init__.__qualname__ = original.__qualname__
        __init__.__doc__ = original.__doc__
        cls.__init__ = __init__  # type: ignore[method-assign]
        wrapped += 1
    return wrapped


_NID_STAMPED_CLASSES = _stamp_every_node_with_a_nid()
