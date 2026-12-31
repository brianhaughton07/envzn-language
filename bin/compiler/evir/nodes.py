# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/nodes.py — the EvIR node set: every Ir* expression, statement, and
# declaration.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Design rules:
#   1. OWN node types, distinct from ast_nodes.py. Child slots are PRECISE unions
#      (IrExpr / IrStmt), not `object` — so the emitter's match dispatch is
#      EXHAUSTIVE and a missing case is a definition-time error, not an emit-time
#      `?`-fallthrough (the AST's Expr/Stmt unions are even incomplete today:
#      ConvertExpr/ForeignBlockExpr ∉ Expr; Unsafe/Parallel/Synchronized ∉ Stmt).
#   2. Every IrExpr carries an authoritative `type: ResolvedType` (no id()-keyed
#      side table, no `?`). This is THE fix — the emitter has no recompute
#      resolver, and that whole class of resolver bugs is gone by
#      construction.
#   3. Frozen. Immutability makes node-attached typing safe and lets a second
#      consumer (LLVM) run without fearing the C++ emitter mutated shared
#      state. (The AST dataclasses in common/ast_nodes.py are unfrozen.)
#   4. LOWERED altitude: the 8-loop zoo collapses to one IrLoop (form-tagged so
#      byte-identical re-emit is still possible); the two match nodes to one
#      IrMatch; `=`/`:=`/`=@` to resolved IrAssign kinds; pipe slots desugar to
#      explicit reads of a named temp; overloads are resolved once.
#
#   Most "facts" a side table could hold are PER-DECL and live
#   here as node fields (IrClass / IrMethod / IrField) — see facts.py header.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum, auto

# FixIt lives in the neutral `compiler.common.fixits` so `parse/` can produce one
# without importing the IR package. Re-exported here because importing it beside Span
# is load-bearing.
from compiler.common.fixits import FixIt, FixSpan  # noqa: F401

from compiler.common.resolved_type import ResolvedType, RefShape, ValueShape, TypeId
from .facts import MethodId, NarrowFact

# `IrCoerce.kind` names WHICH clause of the default-deny conversion
# check admitted a scalar crossing — `compiler.common.coercion` is the ROOT module both
# `analyze/` and `evir/` consult (see its header), so this is a root→evir import,
# not an evir→analyze one.
from compiler.common.coercion import CoerceKind  # noqa: F401 (re-exported for callers)


# ── source span (uniform — backfilled on every node) ──────────────────────────
@dataclass(frozen=True)
class Span:
    """A source RANGE.

    THE LOCKED SURFACE is
    `{file, start_line, start_col, end_line, end_col}`, with a point expressed
    as a ZERO-WIDTH range (`end == start`) so the migration breaks nothing.

    `line` / `col` are READ-ONLY ALIASES for `start_line` / `start_col`, added
    on top of that surface rather than in place of it. Twelve sites read
    `span.line` today, and three of them are the `#line` directive path — the
    one thing golden can see. Aliasing keeps every reader working untouched, so
    widening the record is inert BY CONSTRUCTION rather than by inspection;
    Readers migrate to the range at their own pace.
    """

    file: str = ""
    start_line: int = 0
    start_col: int = 0
    end_line: int = 0
    end_col: int = 0

    # ── compatibility accessors (point view of the range) ──
    @property
    def line(self) -> int:
        """Does:    reads the span's start line: a read-only alias for `start_line`.
        When:    every reader of `span.line` across the compiler (diagnostics, the `#line` directive
                 path in the C++ emitter, ...).
        Expects: nothing.
        Returns: `self.start_line`; 0 for an empty span.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.start_line

    @property
    def col(self) -> int:
        """Does:    reads the span's start column: a read-only alias for `start_col`.
        When:    every reader of `span.col` across the compiler.
        Expects: nothing.
        Returns: `self.start_col`; 0 for an empty span.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.start_col

    @property
    def is_point(self) -> bool:
        """Does:    tests whether the span is still a zero-width point.
        When:    tests (tests/test_span_range_model.py); no caller in the compiler.
        Expects: nothing.
        Returns: True when the end equals the start: nothing has widened this span yet. Every span
                 is born a point, and widening is what gives it extent.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return (self.end_line, self.end_col) == (self.start_line, self.start_col)


# ── the labeled-diagnostic record ────────────────────────────────────────────
#
# A rustc-class terminal diagnostic and an LSP `Diagnostic` are the SAME richer
# shape: a primary labeled span, zero or more secondary labeled spans (LSP
# `relatedInformation`), free-form note/help lines, and a structured fix. The
# data model carries all of it, so a producer fills slots rather than widening
# the record again.
#
# NOTHING CONSTRUCTS THESE YET: threading them through `ces.report_*`, rendering
# and serializing them, and filling `fix` are not built yet. They are declared
# now because the shape is the locked part of the design, and because a reserved
# slot is what lets `fixable` be a catalog fact before any fix exists.
@dataclass(frozen=True)
class LabeledSpan:
    """A range plus the phrase that goes beside it — `^^^ not in scope`."""

    span: Span = field(default_factory=Span)
    message: str = ""


@dataclass(frozen=True)
class Diagnostic:
    """One reportable finding, independent of how it is rendered."""

    code: int = 0
    severity: str = "error"  # error | warn | info | hint
    primary: LabeledSpan = field(default_factory=LabeledSpan)
    secondaries: tuple = ()  # tuple[LabeledSpan, ...]
    notes: tuple = ()  # tuple[str, ...]  — note:/help:
    fix: "FixIt | None" = None  # P5 fills this
    constitution: str = ""
    fixable: bool = False


# ═════════════════════════════════════════════════════════════════════════════
# EXPRESSIONS  — every IrExpr carries `.type` and `.span`.
# ═════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class IrExpr:
    """Base for all expressions. Subclasses add payload; every concrete node has
    `type` and `span`. (Declared as fields on each leaf — dataclass inheritance
    with defaults is avoided to keep field order explicit and frozen-safe.)
    NOTE: the base cannot even carry a bare `type` ANNOTATION — mypy's dataclass
    plugin reads base annotations into every leaf's field order and reports
    "attributes without a default cannot follow attributes with one" 50 times.
    A reader typed against the base narrows or ignores at the site."""

    # A STATEMENT TEMPORARY. An
    # OWNING value built inside an expression and only LENT there — the receiver of
    # a call, an argument to a borrowing parameter, a message, a discarded result —
    # belongs to nobody: no local names it, so no `IrDrop` does either. C++ never
    # had to say so, because it destroys a temporary at the end of the full
    # expression by itself.
    #
    #   temp        on the value: the name it is dropped under (`$t0`, `$t1`, … per
    #               body). `$t` cannot be an identifier and is none of the four pipe
    #               sigils, so it cannot meet a local.
    #   temp_drops  on the ROOT of the full expression the value was built in: what
    #               to drop once that root has been evaluated, in REVERSE creation
    #               order — the rule a scope's drops follow. On the root and not on
    #               the statement, because a statement can evaluate several
    #               (an IF's condition and each ELIF's; a loop's condition, every
    #               iteration), and each is over when IT finishes.
    #
    # The same temporaries are rows of the statement's `IrCleanupPad`, ahead of the
    # locals, so the normal path and the unwind path come from one computation as
    # they do for a named local. ONE PAD PER STATEMENT stands: a
    # temporary is built part-way through it, so a pad row for a `$t` is dropped
    # ONLY IF IT WAS BUILT — the backend starts its slot empty (clang's cleanup
    # flag).
    #
    # A HELD element carries
    # a `temp` too: every owning element of an array literal but the last is owned
    # by nobody until the array is built, so it is a pad row of the statement, but
    # it is in no `temp_drops`, because on the normal path the array owns it.
    #
    # Both are `kw_only` for the reason `IrStmt.pad_id` is, set by
    # `drop_insertion`, and INERT to the C++ emitter.
    temp: str | None = field(default=None, kw_only=True)
    temp_drops: tuple["IrDrop", ...] = field(default=(), kw_only=True)


# ── literals ─────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class IrStringLit(IrExpr):
    value: str  # decoded code-points; emitter re-escapes to U"…"
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir
    # The INIT a String literal is built with — the literal constructor
    # `String._init(char32[], int64)` — so a backend calls it by symbol rather than
    # by overload resolution. None on a
    # literal that is not a String.
    init_symbol: str | None = None


@dataclass(frozen=True)
class IrIntLit(IrExpr):
    value: int
    type: ResolvedType | None = None  # int32 by default; int64 context sets the type
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir
    # SOURCE BASE — "" (decimal) | "hex" | "bin". The emitter reproduces the form
    # the developer wrote rather than a normalized decimal, so a mask emitted into
    # C++ still reads as a mask (`0x3F`, not `63`). Carried from `Token.fmt`
    # through `IntLit.fmt`; "" for every compiler-SYNTHESIZED literal, which is
    # correct — a literal nobody wrote has no source form to preserve.
    # Adding it moves `serialize.schema_hash()`, which invalidates
    # translate/'s mined cache seals — coordinate, do not silently re-bank.
    fmt: str = ""
    # The source digits behind that base ("0A", "3F"), verbatim. The emitter
    # reproduces them rather than rebuilding from `value`, because rebuilding
    # drops leading zeros and forces a letter case — 186 kernel occurrences would
    # have changed spelling, nearly all of them byte-padded masks where the
    # padding is the meaning.
    digits: str = ""
    # WRITTEN width in bits — the measure behind smallest-fit literal typing.
    # 0 for a compiler-synthesized literal, which has no written form.
    bits: int = 0


@dataclass(frozen=True)
class IrBinaryLit(IrExpr):
    """A literal WRITTEN as a bit pattern — the IR form of `ast.BinaryLit`.
    Same fields as
    IrIntLit; `fmt` is "hex" | "bin" and is for rendering only — the NODE is
    what says "this is a bit pattern", which Constitution I.D(b) requires the
    compiler to be able to say. Its `type` is whatever the analyzer decided:
    `binary` for an octet, the unsigned width ladder when wider, a neighbour's
    type when it adopted one.

    A SIBLING of IrIntLit, not a subclass: a consumer that reads a literal's
    value (constant folding, an index bound, a constant field) tests
    `IR_INTEGER_LITERALS`, and the exact-name tables (`_EXPR_EMIT`,
    `node_lowering.LOWERINGS`) carry their own row. Adding the node moved
    `serialize.schema_hash()`."""

    value: int
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE
    fmt: str = ""
    digits: str = ""
    bits: int = 0


# "An integer literal, by value" — see ast_nodes.INTEGER_LITERALS.
IR_INTEGER_LITERALS = (IrBinaryLit, IrIntLit)  # the bit pattern first, by convention


@dataclass(frozen=True)
class IrFloatLit(IrExpr):
    value: float
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


@dataclass(frozen=True)
class IrBoolLit(IrExpr):
    value: bool
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


@dataclass(frozen=True)
class IrCharLit(IrExpr):
    value: str
    type: ResolvedType | None = None  # char8/char16/char32 — concrete on the node
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


@dataclass(frozen=True)
class IrEmpty(IrExpr):
    """EMPTY — zero-init the slot. Type is the contextual slot type."""

    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


@dataclass(frozen=True)
class IrNone(IrExpr):
    """NONE — nullptr (optional class) / std::nullopt (std::optional)."""

    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


# ── references / access ──────────────────────────────────────────────────────
class Binding(Enum):
    """How a bare name resolves — decided ONCE in build_ir (was the emitter's
    per-method _var_types walk + Tier-1/3 of _lookup_expr_type_raw)."""

    LOCAL = auto()
    PARAM = auto()
    SELF_FIELD = auto()  # implicit-self field read
    CONSTANT = auto()  # class CONSTANT → `Class::NAME`
    SINGLETON = auto()  # singleton/namespace class reference
    ENUM_CASE = auto()


@dataclass(frozen=True)
class IrVarRef(IrExpr):
    name: str
    binding: Binding = Binding.LOCAL
    owner: TypeId | None = None  # the class for SELF_FIELD / CONSTANT / SINGLETON
    # The declaring MODULE of a CONSTANT with no owner class: a file-scope FOREIGN
    # BIND CONSTANT (`O_RDONLY`). `owner` names the class for every other
    # constant; this is the one kind that has none.
    module: str | None = None
    # A read of an L-8 OWNING→HANDLE flipped local: the borrowed handle the `=@`
    # re-declared, a different binding from the owning local of the same name.
    flipped_handle: bool = False
    # The cross-backend symbol a FOREIGN BIND constant is reached by
    # (`_ev_fbc_<NAME>`, ENVZN_IR_SPEC C.vi): its binding shim re-exports the C
    # macro under it, and a backend declares and loads it by this name.
    symbol: str | None = None
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir
    # A read of a PARAMETER whose declaration is stamped `IrParam.reassigned`. The
    # same fact, repeated at the read: a backend with no assignable parameters reads
    # an untouched parameter as the incoming value and a reassigned one out of its
    # slot, and the read cannot see the declaration. False for every other binding.
    # Stamped by `build_ir/param_slots`; INERT to the C++ emitter.
    reassigned: bool = False


@dataclass(frozen=True)
class IrSelf(IrExpr):
    type: ResolvedType | None = None  # the enclosing class instantiation
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


@dataclass(frozen=True)
class IrFieldRead(IrExpr):
    obj: IrExpr
    field: str
    # dot-vs-arrow is NOT stored — the emitter derives it from obj.type's storage
    # shape (value-class/struct/REFERENCE → `.`; owning handle → `->`). The IR
    # carries the type; the access operator is a pure lowering of it.
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


# ── calls (overload resolved; callee + return type fixed in build_ir) ────────
class CallKind(Enum):
    """WHAT KIND of call this is — decided ONCE at lowering, where the AST context
    and lexical scope that answer the question actually exist.

    Before this existed, kind was IMPLICIT: a pattern over two nullable fields
    (`recv`, `callee.owner`) that ~20 sites across cxx_emit/evir/verify decoded
    independently. The pattern is genuinely ambiguous — `(recv=None, owner=None)`
    meant implicit-self OR a free function OR a lambda-local invoke, and nothing
    could tell them apart after lowering. So `_lower_CallStmt` left owner None to
    keep the emitter's implicit-self branch, `resolve_params` could not resolve
    the callee, and EVERY build_ir pass keyed on callee resolution silently
    skipped those calls. That stayed inert while the emitter's residual adapter
    re-derived the bridging — until ONE decision moved upstream (a
    non-blittable VALUE CLASS argument needs `&`) and `benchmarks/text_perf/find`
    stopped compiling while the whole test corpus stayed green.

    Read the stamp. Do not re-derive kind from (recv, owner) nullability."""

    UNSET = auto()  # never valid past build_ir — the invariant rejects it
    SELF = auto()  # implicit-self sibling call → bare `m(args)`
    SUPER = auto()  # SUPER->m(args) → `this->Parent::m(args)`
    INSTANCE = auto()  # explicit receiver → `recv->m(args)`
    SINGLETON = auto()  # global instance dispatch → `Stdio.m(args)`
    NAMESPACE = auto()  # NAMESPACE host free function → `Host::m(args)`
    QUALIFIED = auto()  # receiverless dispatch on a named owner → `Owner::m(args)`.
    # NOT "static": Envzn has no static methods (STATIC is a
    # reserved word only). This is the fallback for a
    # receiverless call whose owner is neither a SINGLETON nor
    # a NAMESPACE host — synthesized codec calls land here.
    LAMBDA = auto()  # bare invoke of a LAMBDA-typed local/param `f(x)`
    FOREIGN = auto()  # FOREIGN::name(...) bind → `::name(args)`


# Which kinds MUST carry `callee.owner`, and which must not. The invariant
# (evir/verify_ir.py) enforces both directions — a kind that names an owner
# without one is exactly the hole that produced the text_perf break, and an
# owner on a kind that cannot have one means someone guessed.
_KINDS_NEED_OWNER = frozenset(
    {
        CallKind.SELF,
        CallKind.SUPER,
        CallKind.INSTANCE,
        CallKind.SINGLETON,
        CallKind.NAMESPACE,
        CallKind.QUALIFIED,
    }
)
_KINDS_NO_OWNER = frozenset({CallKind.LAMBDA, CallKind.FOREIGN})


class ForeignArg(Enum):
    """How one argument of a FOREIGN BIND call crosses to C. One closed vocabulary,
    decided once (`build_ir/normalize_foreign_ops.py`) and read by every backend —
    the C++ emitter used to decide each of these inline."""

    DIRECT = auto()  # the Envzn value is the C value (same scalar, same pointer)
    C_ABI_CHECKED = auto()  # a `C.*` width: converted with a range check, never truncated (I.D.x)
    C_CONSTANT = auto()  # a `FOREIGN BIND CONSTANT` passed as the bare C symbol
    CSTRING = auto()  # a `String`: a NUL-terminated UTF-8 copy, freed at `scope`
    HANDLE = auto()  # an `UNSAFE.HANDLE`: the C `void *` itself
    ARRAY_PTR = auto()  # a native array: a pointer to its elements (`writes` under LOAD)
    LOAD_SCALAR = auto()  # a LOAD `C.*` scalar: a seeded C temp, its address passed, the
    # result written back (checked) on EVERY exit, the errno arm too
    LOAD_STRUCT = auto()  # a LOAD concrete FOREIGN TYPE: the value's address
    OPAQUE_ARRAY = auto()  # a char-family array into an `opaque` / opaque-pointer param
    LOAD_ELEMENT = auto()  # a generic bind's `LOAD T out`: the address of the T local, as
    # `void *`; C moves one element into it (`ev_arr_remove[T]`)
    ELEMENT_REF = auto()  # a generic bind's `REFERENCE T v`: the T value's address, as
    # `const void *` (`ev_ndarr_fill[T]`)
    ELEMENT_MOVE = auto()  # a generic bind's plain `T v`: the value is moved into storage
    # no destructor will run on and its address passed, `const void *`;
    # C now owns those bytes (`ev_arr_put[T]`)
    STRUCT_PTR = auto()  # a STRUCT passed `REFERENCE` / `MUTABLE REFERENCE`: its address,
    # as `const S *` / `S *` (`writes`), cast to the catalog's C type
    # when it names one (`EvArr *`)
    ENUM_VALUE = auto()  # an ENUM: its int32 value — the raw value the developer or the
    # compiler assigned


class ForeignReturn(Enum):
    """How a FOREIGN BIND call's result crosses back into Envzn."""

    DIRECT = auto()  # the C value is the Envzn value
    C_ABI_CHECKED = auto()  # a `C.*` width, converted with a range check (I.D.x, inbound)
    OCTET = auto()  # a C byte into `binary`
    ERRNO_PIPE = auto()  # SETS_ERRNO: `sentinel` -> FAILURE with errno; `checked` when
    # the value is a `C.*` width
    CSTRING = auto()  # a `const char *` into a `String`; NULL -> ""; `freer` owns it
    CSTRING_ARRAY = auto()  # a NULL-terminated `const char **` into `String[]`; `freer` per item
    # DEAD-CANDIDATE 2026-12-12 — never produced: a Dictionary return crosses as
    # CSTRING_ARRAY and is built in ordinary EvIR (analyze/foreign_marshal.py,
    # I.N(h.xi)). Kept declared until the deletion commit so the enum is unchanged.
    CSTRING_DICT = auto()  # a NULL-terminated key/value `const char **` into the Dictionary
    # class `IrForeignBind.marshal_impl` names; `freer` per item
    ELEMENT_REF = auto()  # a generic bind's `RETURNS [MUTABLE] REFERENCE T`: C's `void *`
    # is the T's address, a borrow (`writes` when MUTABLE)
    ELEMENT_MOVE = auto()  # a generic bind's `RETURNS T`: C writes the T's bytes through a
    # trailing `void *out`; the caller owns them (`ev_arr_take[T]`)


class ForeignBound(Enum):
    """The bounds verdict for a 1-D native array argument, from the binding alone
    (`common/foreign_bounds.classify`, I.N(h.vi)). Only the checked kinds reach here."""

    BOUNDED = auto()  # 0 <= length <= count (elements or bytes)
    INT_BUFFER = auto()  # holds at least one element
    C_STRING = auto()  # a 0 element occurs within its length


class ForeignUnit(Enum):
    BYTES = auto()
    ELEMENTS = auto()


@dataclass(frozen=True)
class ForeignLength:
    """`params[index]` bounds the array, counted in `unit`."""

    index: int
    unit: ForeignUnit


@dataclass(frozen=True)
class ForeignArrayBound:
    """The checked bound of the 1-D array at `params[index]`."""

    index: int
    kind: ForeignBound
    lengths: tuple[ForeignLength, ...] = ()


@dataclass(frozen=True)
class ForeignArgOp:
    kind: ForeignArg
    # the C parameter type the catalog checked the binding against (`c-catalog.json`
    # `functions[name].params[i]`), or None when there is no catalog (single-file)
    c_type: str | None = None
    writes: bool = False  # LOAD: C writes through this argument
    c_element: str | None = None  # ARRAY_PTR / OPAQUE_ARRAY: the C element type
    # when the Envzn element's own lowering has no C
    # spelling (`char8` -> char, `binary` -> uint8_t)
    scope: str | None = None  # CSTRING: what frees the copy ("call": the end
    # of the full call expression)


@dataclass(frozen=True)
class ForeignFact:
    """A compiler-filled argument of a generic FOREIGN BIND: at C
    argument position `pos`, `kind` "layout" (two C arguments, the size and the
    alignment of `type`'s lowering) or "element" (one `const EvElem *`, the facts
    of `type` as an array element). On an `IrForeignBind`, `type` is the binding's
    own type parameter; on an `IrCall` it is the concrete type of that call."""

    pos: int
    kind: str
    type: "ResolvedType"


@dataclass(frozen=True)
class ForeignReturnOp:
    kind: ForeignReturn
    c_type: str | None = None  # the catalog's C return type, when there is one
    checked: bool = False  # ERRNO_PIPE: the value is a `C.*` width
    freer: str | None = None  # CSTRING*: the C function that frees the result
    # (`free` for `$*`), None when C keeps it
    writes: bool = False  # ELEMENT_REF: the borrow is MUTABLE


@dataclass(frozen=True)
class IrCall(IrExpr):
    """A method call with its callee resolved by arg-type overload resolution.

    `kind` is the authority for WHO is being called; `recv` is only how the
    receiver is spelled. Note SELF has two spellings for historical reasons
    (`recv=None` from a statement-position call, `recv=IrSelf` from an
    expression-position one) — `kind` is what makes them the same thing."""

    recv: IrExpr | None
    callee: MethodId
    args: tuple[IrExpr, ...]
    kind: CallKind = CallKind.UNSET
    is_inline_candidate: bool = False  # FINAL-class small body (inline_method.py)
    is_foreign: bool = False  # FOREIGN::name(...) bind call → `(::name)`,
    # distinct from a sibling method sharing a
    # name with a FOREIGN bind (e.g. `round`)
    is_super: bool = False  # SUPER->m(args) → `this->Parent::m(args)`:
    # a qualified static call to the direct
    # parent's version (recv is IrSelf; the
    # callee owner is the parent class)
    is_lambda_call: bool = False  # bare invoke of a LAMBDA-typed param `f(x)`
    # the C++ lambda returns its value
    # BY VALUE — a value-class return must NOT be
    # re-wrapped into an owning `_ev_unique<T>`
    # handle (there is no raw `T*` to adopt).
    returns_reference: bool = False  # callee RETURNS REFERENCE T → result is a
    # raw T* (deref in a value context)
    type_args: tuple[ResolvedType, ...] = ()  # explicit call-site method type args
    # `recv->m[T](args)` (resolved). Empty for
    # ordinary calls; the emit-side consumer
    # (serde codec select) reads this.
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir
    # the per-arg OWNERSHIP OP stamped by normalize_arg_ops (the
    # portable move/clone/duplicate decision — "" = unstamped, emitter decides).
    # Parallel to `args`; a short arg_ops means the tail is unstamped.
    arg_ops: tuple[str, ...] = ()
    # A FOREIGN BIND call (`is_foreign`): how each argument and the result cross to C,
    # one op per argument, stamped by `build_ir/normalize_foreign_ops.py`. Empty /
    # None on every other call.
    foreign_ops: tuple[ForeignArgOp, ...] = ()
    foreign_return: ForeignReturnOp | None = None
    foreign_facts: tuple[ForeignFact, ...] = ()  # a generic bind's filled arguments, T concrete


@dataclass(frozen=True)
class IrOpaqueOp(IrExpr):
    """`opaque[T]->wrap(v)` / `->unwrap(d)` — the OpaqueReceiver static dispatch,
    resolved to a concrete op + type-arg."""

    op: str  # "wrap" | "unwrap"
    type_arg: ResolvedType
    arg: IrExpr
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


@dataclass(frozen=True)
class IrCreate(IrExpr):
    """CREATE — owner handle (_ev_unique vs _ev_shared) decided by
    universe.is_shared_eligible(cls). `type_args` resolved (LHS-inference desugar
    already applied for was_shortcut)."""

    cls: TypeId
    type_args: tuple[ResolvedType, ...]
    args: tuple[IrExpr, ...]
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir
    arg_ops: tuple[str, ...] = ()  # per-arg ownership op (see IrCall)
    # The CHOSEN INIT's declared parameter types — the constructor twin of
    # `IrCall.callee.params`, and matched against a class's INITs the same way
    # (`shape_queries.chosen_init`). Set by build_ir from the analyzer's overload
    # resolution (`CreateExpr.resolved_init_params`), or by the build_ir phase that wrote
    # the CREATE (`_widen_into_number`). None = not decided upstream.
    init_params: tuple[ResolvedType, ...] | None = None
    # The symbol of the INIT this CREATE calls (constitution II.D(c)), equal to
    # that IrInit's `symbol`.
    init_symbol: str | None = None


@dataclass(frozen=True)
class IrFormatObject(IrExpr):
    """The FormatArgument of a HANDLE argument to a format call — a class or
    interface object, a FOREIGN_TYPE pointer, an array, or EMPTY
    Three outcomes, decided at run time:
      ABSENT       the handle is null (`value` is EMPTY, or holds none);
      FORMATTABLE  the OBJECT implements `formattable` — tested on the object,
                   so an interface-typed handle whose object implements it
                   renders — and the argument borrows it as that interface;
      UNKNOWN      anything else.
    `tests_object` is False when no object can implement Formattable — a
    FOREIGN_TYPE pointer, an array, a literal EMPTY — so a non-null handle is
    UNKNOWN without a test, and a foreign pointer is never borrowed as anything.
    `value` is read as a BORROW; nothing is moved or copied. `type` is the
    FormatArgument class, `kind_enum` its FormatKind, `formattable` the
    interface. C++: a null test, then `dynamic_cast`; LLVM: a null test, then
    the lens scan for the interface's content hash."""

    value: IrExpr
    tests_object: bool
    kind_enum: ResolvedType | None
    formattable: ResolvedType | None
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


@dataclass(frozen=True)
class IrIdentityThroughLens(IrExpr):
    """`IDENTITY(x)` where `x` is held through an object-class lens: the lens's
    static record with `name`, `fullname`, `type`, `home` and `currentLens` taken
    from the object's own class, read from its tag at run time. `currentLens` stays
    blank when the object is exactly the lens class. A NEW value, a statement
    temporary like a CREATE."""

    static: IrExpr
    subject: IrExpr
    lens: ResolvedType
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE


@dataclass(frozen=True)
class IrStaticValue(IrExpr):
    """A compile-time-constant value built once and read by reference.
    `key` names the instance: equal values have equal keys, so every use of the same value
    shares one instance. `value` is the construction, evaluated once on first use. The
    expression is a READ-ONLY BORROW of that instance — never an owner, never moved from."""

    key: str
    value: IrExpr
    type: ResolvedType | None = None
    span: Span = Span()
    # every expression carries its representation shape. A static is read in
    # place as a value (`const T&` in C++) — VALUE, the default; build_ir never
    # stamps another, because ownership at an owning edge is an IrDuplicate.
    value_shape: ValueShape = ValueShape.VALUE


# ── indexing (container kind resolved; subscript element type complete) ──────
class ContainerKind(Enum):
    VALUE_ARRAY = auto()  # T[] blittable    → recv[index]
    OBJECT_ARRAY = auto()  # Foo[] handle     → recv[index]
    STRING = auto()  # String           → recv[index] (char)
    DICTIONARY = auto()  # Dictionary[K,V]  → V
    OP_INDEX = auto()  # class __op_index__ → method dispatch
    FIXED_ARRAY = auto()  # T[N]
    PIPE_SLOT = auto()  # $=[i]  → std::get<i>(__pipe_N)
    NDARRAY = auto()  # T[,] dense N-D  → recv(i, j, …)


@dataclass(frozen=True)
class IrIndex(IrExpr):
    obj: IrExpr
    index: IrExpr
    container: ContainerKind = ContainerKind.VALUE_ARRAY
    type: ResolvedType | None = None  # element type — COMPLETE (no `?`-gap)
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir
    # The `__op_index__` method a CLASS or String subscript calls, in the II.D(c)
    # grammar; None on an array subscript.
    symbol: str | None = None
    #                              # index in-range once up front → emit `.data()[i]`
    #                              # (no per-element bounds branch). Default checked.
    # An `Array[T]` subscript a PIPE construct consumes (`IF arr[i] THEN`,
    # `WHILE arr[i]`, `v, s = arr[i]`) — its out-of-range FAILURE is an outcome the
    # program reads, so it lowers to `subscript()`. Every other one is a VALUE read
    # and lowers to the panicking `operator []` (I.J.i(f)). Stamped by
    # build_ir/stamp_pipe_subscripts; meaningless on any other receiver. TRANSIENT:
    # it is a function of POSITION (the producer of an IrPipeIf / IrPipeWhile /
    # IrMultiAssign), so a reader of a `.evir` recomputes it rather than trusting
    # the wire, and adding it invalidated no sidecar.
    pipe: bool = field(default=False, metadata={"transient": True})


@dataclass(frozen=True)
class IrLayoutOf(IrExpr):
    """`SIZE OF T` / `ALIGNMENT OF T` — a compile-time `C.size_t`. Each backend asks
    its own layout authority for one stored value of `of_type`: C++ `sizeof` /
    `alignof` of the slot type, LLVM its data layout."""

    kind: str  # "size" | "alignment"
    of_type: ResolvedType
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


@dataclass(frozen=True)
class IrArrayCell(IrExpr):
    """Slot `index` of a native array's store (`EvArr` / `EvNdArr`) as an `elem`:
    `get` borrows it, `set` moves `value` in (dropping what was there), `take` moves
    it out and leaves the slot empty (all-zero). The store's `data` holds the cells,
    `elem`-sized and contiguous; the index is already in range — the kernel body that
    writes one checks it."""

    op: str  # "get" | "set" | "take"
    store: IrExpr
    index: IrExpr
    elem: ResolvedType
    value: IrExpr | None = None
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


def unguarded(ix):
    """Does:    strips an IrIndexGuard from a subscript coordinate.
    When:    as_index here, and the C++ emitter's expr_index_create.py and expr_ref.py.
    Expects: ix: a subscript coordinate expression.
    Returns: the index the guard checks, for an IrIndexGuard; `ix` itself otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return ix.index if isinstance(ix, IrIndexGuard) else ix


def as_index(e):
    """Does:    puts `e` in the subscript shape a place walk reads.
    When:    shape_peel.peel, verify's loan_flow, and the C++ emitter's stmt_assign.py.
    Expects: e: an IR expression, or None.
    Returns: a guarded IrIndex / IrMultiIndex with its guards peeled; an IrProvenWriteAt as the
             IrIndex it proves; an IrProvenReadAt as an IrIndex (one coordinate) or an IrMultiIndex
             (several); anything else as is.
    Mutates: nothing; a new node is built where the shape changes.
    Fails:   never.
    Errors:  never.

    A guard changes no place, so a walk keying a literal subscript still sees the literal.
    """
    if isinstance(e, IrIndex) and isinstance(e.index, IrIndexGuard):
        return replace(e, index=e.index.index)
    if isinstance(e, IrMultiIndex) and any(isinstance(i, IrIndexGuard) for i in e.indices):
        return replace(e, indices=tuple(unguarded(i) for i in e.indices))
    if isinstance(e, IrProvenWriteAt):
        return IrIndex(obj=e.obj, index=e.index, type=e.type, span=e.span)
    if isinstance(e, IrProvenReadAt):
        if len(e.indices) == 1:
            return IrIndex(obj=e.obj, index=e.indices[0], type=e.type, span=e.span)
        return IrMultiIndex(obj=e.obj, indices=e.indices, type=e.type, span=e.span)
    return e


def cell_store(e) -> "IrExpr | None":
    """Does:    finds the store `e` is a cell of, when `e` borrows one element of a C block.
    When:    verify's loan_flow and refwalk/origin.py: the verify walk's one question about such a
             borrow.
    Expects: e: an IR expression.
    Returns: the `store` of a native array's `get` cell (IrArrayCell); for a foreign call whose bind
             `RETURNS [MUTABLE] REFERENCE T` (`ev_arr_at[T](store, i, ...)`,
             a native array cell), the first argument passed as a STRUCT pointer,
             whose borrow lives in that STRUCT as `arr[i]` lives in `arr`. None otherwise.
    Mutates: nothing.
    Fails:   None for a `set` or `take` cell, an element-ref foreign call with no STRUCT-pointer
             argument, and every other expression.
    Errors:  never.
    """
    if isinstance(e, IrArrayCell):
        return e.store if e.op == "get" else None
    if (
        isinstance(e, IrCall)
        and e.is_foreign
        and e.foreign_return is not None
        and e.foreign_return.kind is ForeignReturn.ELEMENT_REF
    ):
        for a, op in zip(e.args, e.foreign_ops):
            if op.kind is ForeignArg.STRUCT_PTR:
                return a
    return None


@dataclass(frozen=True)
class IrMultiIndex(IrExpr):
    """`a[i, j, …]` — fused column-major dense N-D subscript. Own node (not an
    overloaded IrIndex): emits `recv(i, j, …)` on the `EvNdArray` companion. rank ==
    len(indices); `type` is the element type — which may be an OBJECT (String / CLASS /
    …), in which case the cell is an owning handle and a slot-to-slot `:=` must MOVE
    (a plain `=` would select the deleted copy-assign; E5025 rejects it upstream)."""

    obj: IrExpr
    indices: tuple[IrExpr, ...]
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


@dataclass(frozen=True)
class IrNdAlloc(IrExpr):
    """Implicit dense N-D construction — `float64[m,n]` (runtime) / `float64[3,4]`
    (fixed). Emits `ENVZN::EvNdArray<elem, RANK>(dim0, dim1, …)` — a SELECTOR alias
    (like the 1-D `EvArray`): clang resolves it to `_NdArray` for a blittable element
    and `_NdObjectArray` (clone-per-cell, EMPTY cells) for an object one. Construction
    is element-agnostic, so this node needs no element branch. `dims` are the extent
    expressions (lowered runtime exprs, or literal IrInt for the fixed form); `type`
    is the NDARRAY / FIXED_NDARRAY result type."""

    dims: tuple[IrExpr, ...]
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


# DEAD-CANDIDATE 2026-12-04 — IrNdWiden has no producer: build_ir lowers a widen to the
# view's clone(). Remove after a clean full run. (The `type:` field carries a second `#`,
# or mypy would read the commented line as a type comment.)
# @dataclass(frozen=True)
# class IrNdWiden(IrExpr):
#     """Fixed→spine widening — a compile-time fixed-shape array (`float64[3,4]`,
#     lowered `EvNdArrayFixed<elem, d0, d1, …>`) materialized as a runtime spine
#     `EvNdArray<elem, RANK>` when it flows into a `float64[,]` context — a BINDING
#     (`float64[,] s := aFixed`) or a RETURN. NOT a call argument: an implicit widen
#     there would be an invisible per-call allocation, so it is rejected outright
#     (E2128, analyze/ndarray_call_arg_diagnostics.py) and the developer binds first.
#     Total (same element type + same rank) and one-directional — the reverse is never
#     produced. `value` is the fixed source; `type` is the resulting NDARRAY (spine)
#     type. Covered by smokes/ndWidenSmoke/."""
#
#     value: IrExpr
##     type: ResolvedType | None = None
#     span: Span = Span()
#     value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


@dataclass(frozen=True)
class IrArrayLit(IrExpr):
    elements: tuple[IrExpr, ...]
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


# ── operators ────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class IrBinary(IrExpr):
    op: str
    left: IrExpr
    right: IrExpr
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir
    # The analyzer PROVED this `+ - *` cannot overflow its result width, so the
    # emitter may drop the `_ev_check*` helper (I.F.ii(a.iii) prove-or-check —
    # the same model `_checked_arith` already applies to constant divisors and
    # HOTLOOP applies to bounds checks). A REAL hashed field, deliberately not
    # `transient`: the verdict is NOT recomputable from the IR by a reader, so a
    # transient stamp would be silently lost on sidecar load — exactly the
    # "a stamp stopped arriving" failure the census gates exist to catch.
    overflow_proven: bool = False
    # MIXED-SIGN treatment, stamped by build_ir. "" = none; the operands are same-signed,
    # or C++'s own usual arithmetic conversions already give the exact answer. Otherwise the
    # emitter owes a shim call, and this names WHICH — "wide" (both operands fit
    # `__int128`, so promoting is exact and needs no guards), "su"/"us" (the
    # guarded sequence, for a `uint128` against a signed type; the suffix is the
    # OPERAND ORDER, which `-` needs to pick `sub` vs `rsub`).
    #
    # A REAL hashed field for the same reason `overflow_proven` above is one: the
    # verdict is not recomputable from the IR by a reader — it depends on the
    # C++ promotion rules the IR deliberately does not model — so a transient
    # stamp would be silently lost on sidecar load, which is exactly the "a stamp
    # stopped arriving" failure the census gates exist to catch.
    sign_mode: str = ""


@dataclass(frozen=True)
class IrUnary(IrExpr):
    op: str
    operand: IrExpr
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir
    # The analyzer PROVED this integer `++` / `--` cannot leave its type's range, so a
    # backend may step without the overflow check (I.F.ii(a.iii) prove-or-check, the same
    # verdict IrBinary.overflow_proven carries for `+ - *`). PRODUCER: analyze/loop_elision,
    # for the step of a counted loop under `i < n` (`UnaryExpr.unchecked`), transcribed by
    # build_ir. A real hashed field, not `transient`, for the reason IrBinary's is (#705).
    overflow_proven: bool = False


@dataclass(frozen=True)
class IrDuplicate(IrExpr):
    """`DUPLICATE value` — a deep copy of the operand (T -> T). Lowers to
    `ENVZN::_ev_duplicate(value)`: an owning handle deep-clones its pointee, a
    value (value-class/struct/primitive) value-copies."""

    value: IrExpr
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir
    # The `clone` an owning operand deep-copies through, as the C++ backend's
    # `_ev_duplicate` reaches it for the operand's static type; None for a value,
    # which is a bit copy.
    clone_symbol: str | None = None


# ── transition nodes — explicit representation-shape bridges ───────────────────
# build_ir's normalization passes insert them. Each is the
# analog of a clang implicit conversion (MaterializeTemporaryExpr / the
# LValueToRValue / array-to-pointer casts): it wraps an operand whose producer
# `value_shape` differs from the shape its consumer requires, and lowers
# UNCONDITIONALLY to ONE C++ form — so the emitter stops deciding shape (the
# decision moves to build_ir, which picks WHICH transition to insert from the
# stamped shapes). `value_shape` on each is the node's fixed RESULT shape.
@dataclass(frozen=True)
class IrGetPointee(IrExpr):
    """OWNING handle → BORROW `const T*`. Lowers to `<inner>.get()` — the adapter's
    owning→pointer bridge (was `_emit_borrow_arg`'s `.get()` fallthrough)."""

    inner: IrExpr
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.BORROW


@dataclass(frozen=True)
class IrAddressOf(IrExpr):
    """VALUE_REF → BORROW pointer. Lowers to `&<inner>` — the adapter's value-
    reference→pointer bridge (was `_emit_borrow_arg`'s `&name`)."""

    inner: IrExpr
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.BORROW


@dataclass(frozen=True)
class IrArrayView(IrExpr):
    """A fixed array's cells seen as a native array: a `T[N]` as a
    `REFERENCE NativeArray[T]`, a `T[M,N]` as a `REFERENCE NativeNdArray[T]`, so one
    body serves the fixed and the runtime forms. build_ir decides where one is needed —
    a method or operator on a fixed array, a fixed argument to a `REFERENCE T[]` /
    `REFERENCE T[,]` slot, a whole-array copy into or out of one — and a backend only
    builds it: a descriptor over `cells` with the extents of `cells`' type, which owns
    nothing, runs no CLEANUP and never grows (E2172 refuses every growth method on a
    fixed array).

    `type` is the reference the view is: `REFERENCE` (or `MUTABLE REFERENCE`, for a
    method that writes the cells) of the runtime array type `T[]` / `T[,]`."""

    cells: IrExpr
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.BORROW


# ── a native array's bounds, stated by build_ir ──────────────────────────────
class GuardCheck(Enum):
    IN_RANGE = auto()  # 0 <= index < extent
    NON_NEGATIVE = auto()  # 0 <= index — the growing write's coordinate, which may pass the length


@dataclass(frozen=True)
class IrIndexGuard(IrExpr):
    """A subscript coordinate, checked: it yields `index` when the
    `check` holds, and otherwise raises IndexOutOfBoundsError through each backend's
    own raiser — `_value_array_throw_oob` in C++, `ev_panic_oob` in LLVM
    (LOCKED).

    With no `extent` it is the coordinate of the access that holds it (`IrIndex.index`,
    one of `IrMultiIndex.indices`, `IrElementRef.index`), checked against that access's
    own extent on `axis` — the store's length, `dims[axis]`, a fixed array's constant —
    so the array is evaluated once, and the check runs exactly when the access does
    (inside a short-circuit `AND`, after `f()` in `a[f()]`). With an `extent` it stands
    alone: an `IrExprStmt` of a hoisted bounds check, ahead of the loop it covers."""

    index: IrExpr
    axis: int = 0
    extent: IrExpr | None = None
    check: GuardCheck = GuardCheck.IN_RANGE
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE


@dataclass(frozen=True)
class IrProvenReadAt(IrExpr):
    """A native or fixed array's cell that loop elision proved in range: each
    coordinate in `[0, extent)` of its axis (`analyze/loop_elision`, HOTLOOP). It is
    read, or overwritten in place, with no bounds branch. A backend lowers it to the
    proven access, which re-checks and counts under `-DEV_VERIFY_ELISION`
    (`_ev_arr_proven_at`, `_ev_ndarr_proven_at`, `_ev_proven_at` for C's cells).
    Replaces the `unchecked` flag the subscript nodes carried."""

    obj: IrExpr
    indices: tuple[IrExpr, ...]
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE


@dataclass(frozen=True)
class IrProvenWriteAt(IrExpr):
    """The C3-fill cell (`dst[dst.length] = e` in a counted fill of storage `CREATE(n)`
    reserved): slot `index`, proven in `[length, capacity)`, written with no grow. The
    enclosing loop's `fill_after` sets the length once. A backend lowers it to
    `_ev_arr_write_proven_at`, which under `-DEV_VERIFY_ELISION` checks the capacity and
    redirects a violating write to a scratch cell. Replaces
    `IrIndexAssign.proven_write`; only ever an `IrIndexAssign.target`."""

    obj: IrExpr
    index: IrExpr
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE


@dataclass(frozen=True)
class IrDeref(IrExpr):
    """BORROW pointer → VALUE. Lowers to `(*<inner>)` — the reference-to-value
    bridge (was the `(*name)` in `_emit_ref_value`/`_emit_value_operand`)."""

    inner: IrExpr
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE


@dataclass(frozen=True)
class IrShared(IrExpr):
    """BORROW `T*` of a SHARED CLASS object → a NEW strong (co-owning) handle.
    Inserted at `.f =@ p` when `.f` is a SHARED MUTABLE REFERENCE field
    (normalize_reference_sources); `inner` is always a borrow — an owning
    source is bridged by `IrGetPointee` first. Referent-preserving: the handle
    points at the SAME object, so the memory-safety walks peel through it.
    Lowers to `ENVZN::_ev_share(inner)` (C++) / an atomic add on the count at
    `obj − 8` (LLVM)."""

    inner: IrExpr
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.OWNING


@dataclass(frozen=True)
class IrElementRef(IrExpr):
    """Storage-array cell → BORROW referent pointer. Lowers to
    `_ev_ref_of(recv.data()[index])` — the reference-source of a `T[]` subscript
    (was `_emit_reference_source`'s storage-cell branch). The mutable subscript
    yields a non-copyable `_Ref` write proxy, so reaching the element through
    `.data()[index]` gives a raw element ref that `_ev_ref_of` resolves to `T*`
    (`&elem` for a value element, `.get()` referent for an owning handle)."""

    recv: IrExpr
    index: IrExpr
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.BORROW


@dataclass(frozen=True)
class IrRefOf(IrExpr):
    """Runtime-dispatched reference-source: a value → BORROW referent pointer via
    `_ev_ref_of({inner})`. The `=@` bind of a generic `TYPE_PARAM` source (resolves
    per-instantiation: `.get()` for a class T, `&` for a primitive T) and the general
    reference-source fallback (was `_emit_reference_source`'s `_ev_ref_of(base)` arms)."""

    inner: IrExpr
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.BORROW


@dataclass(frozen=True)
class IrPipeSlotRef(IrExpr):
    """`Array[T]` wrapper subscript success-slot → BORROW pointer via `_EvGet<0>({inner})`.
    The wrapper `arr[i]` yields the pipe-XOR `(REFERENCE T | STATUS)` tuple; `=@` binds
    the success-slot reference pointer directly (was `_emit_reference_source`'s
    `_EvGet<0>(...)` Array-wrapper branch)."""

    inner: IrExpr
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.BORROW


@dataclass(frozen=True)
class IrMutRefCast(IrExpr):
    """VALUE_REF (`const T&` value-reference) → BORROW pointer, const-stripped so a
    MUTABLE REFERENCE field's `T*` slot also accepts it. Lowers to
    `const_cast<std::remove_const_t<std::remove_reference_t<decltype({inner})>>*>(&{inner})`
    (was `_emit_reference_source`'s ref-var `const_cast(&...)` branch)."""

    inner: IrExpr
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.BORROW


@dataclass(frozen=True)
class IrWeakLock(IrExpr):
    """`WEAK REFERENCE` handle → `(REFERENCE T | EMPTY)`. The FALLIBLE deref, which
    `IrDeref` cannot express: `IrDeref` is the infallible BORROW→VALUE bridge lowering
    to `(*inner)`, while a weak handle must be TESTED before it can yield a referent.
    Lowers to `_ev_weak<T>::lock()` plus a validity test on the C++ side, and to an
    `is_alive` load + branch on the referent's 8-byte preamble under LLVM.

    RESERVED, PENDING IMPLEMENTATION. Not yet constructed — build_ir has
    no arm for it, there is no `WEAK` token in `parse/tokens.py`, and `RefShape.WEAK` is
    1.x residue — but `WEAK REFERENCE` now has a committed consumer: ORMapping's nullable
    foreign key, where it is the only
    spelling for an optional association and has no fallback. The node is added AHEAD of
    the EvIR freeze because without an IR anchor the emitter would have to re-derive
    "emit a lock here" from `MatchSubject.WEAK` — the re-derivation pattern that
    `run_fallback_census.sh` and `run_lowering_lint.sh` exist to prevent, and the bug
    family `ValueShape` was introduced to kill.

    `value_shape` below is the SUCCESS-ARM shape. The pre-narrowing two-armed result
    has no `ValueShape` member today: a weak handle is neither `OWNING` (it does not
    keep the referent alive) nor `BORROW` (it is a stateful handle, not a bare
    `const T*`). Confirming whether that needs a fifth member is the implementing
    project's first decision."""

    inner: IrExpr
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.BORROW


@dataclass(frozen=True)
class IrConvert(IrExpr):
    """`value AS T` / `value INTO T` with the conversion-op resolved against the
    registry (ns + fn). Fallible (pipe) conversions are consumed inside an
    IrPipeIf/IrPipeWhile like any other pipe call."""

    kind: str  # "AS" | "INTO"
    value: IrExpr
    conv_ns: str  # resolved conversion namespace
    conv_fn: str  # resolved free-function name
    # The MODULE declaring the conversion HOST. It is NOT inferable from the
    # target type, because the host's module and the target type's module are
    # different facts that merely coincide across the kernel — both ENVZN. They
    # diverge the first time a user module declares `CONVERSIONS MyConverter`
    # producing an `ENVZN::String` — the host is `myapp`, the target `ENVZN`. Both
    # backends need it: LLVM's symbol grammar is three-part
    # (`@"<module>:<Host>.<function>"`), and the C++ side needs it to emit a
    # FULLY-QUALIFIED call instead of relying on the emitted code happening to
    # sit inside `namespace ENVZN` alongside every host.
    conv_module: str = ""  # module declaring the conversion host
    fallible: bool = False
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir
    # A compiler-assembled conversion INTO decimal128 (conv_fn DECIMAL_PARSE_FN) states
    # what it is built from, so no backend derives it (translate/REQUEST_derived_e7_decimal_parse.md):
    # the parts helper's symbol (it returns `(DecimalParts | STATUS)`), the symbol of the
    # Decimal128 INIT the success value is built with, and the DecimalParts fields passed
    # to it, in order. stamp_symbols sets the symbols, build_ir the fields; each stays
    # None / () on every other conversion.
    parts_symbol: str | None = None
    init_symbol: str | None = None
    parts_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class IrPrimCast(IrExpr):
    """A primitive cast of `value` to `type` — distinct from the registry-based
    IrConvert (AS/INTO). build_ir synthesizes this to pin an expression to an
    exact scalar type so downstream overload resolution is unambiguous; e.g.
    widening into `number` lowers to `Number(static_cast<int64_t>(src))`, where
    the cast selects the int64 constructor over the double one. `type` IS the
    cast's target (`int64`, `float64`, `uint64`, `int128`, an enum); each backend
    spells it from there, the C++ one through `type_lowering.lower_storage`."""

    value: IrExpr
    type: ResolvedType  # the cast's target; always set by build_ir
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


@dataclass(frozen=True)
class IrCoerce(IrExpr):
    """An IMPLICIT scalar conversion the analyzer admitted, STATED on the IR —
    the scalar twin of the shape transitions.

    Before this node, `build_ir` materialised only four destinations
    (`number`/`complex`/`decimal128`/fixed→runtime N-D) and passed every other
    primitive crossing through RAW for the emitter to re-derive in seven
    helpers (`_maybe_cast_octet`, `_octet_offset_shim`,
    `_maybe_wrap_enum_to_int`, `_pin_create_arg`, `_init_needs_pin`,
    `_subst_octet_params`, `_octet_operand`) — the analyzer's decision, made a
    second time, in the phase forbidden to make it. `kind` is WHICH clause of
    `compiler.common.coercion.coercion_kind` admitted the crossing; `type` is the
    destination slot type; `value.type` is the source, so a backend reads
    sext-vs-zext off the SOURCE's signedness rather than inferring it from
    context. Inserted by `build_ir/coerce_pass.coerce_stamp`, which runs AFTER
    `normalize_arg_ops` and BEFORE `insert_module_drops` — never by
    `lower_expr` (the risk-3 audit found four deref edges in
    `normalize_value_derefs.py` that go blind if a wrapper sits under them at
    the earlier stamp point)."""

    value: IrExpr
    kind: CoerceKind
    type: ResolvedType  # the destination slot type; always set
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # falls to VALUE for a primitive
    # (classify_value_shape) — stamped
    # explicitly by coerce_pass anyway


# ── status / presence ────────────────────────────────────────────────────────
class StatusKind(Enum):
    SUCCESS = auto()
    FAILURE = auto()
    PARTIAL_SUCCESS = auto()


@dataclass(frozen=True)
class IrStatusLit(IrExpr):
    kind: StatusKind
    msg: IrExpr | None = None
    code: IrExpr | None = None
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


@dataclass(frozen=True)
class IrIsStatus(IrExpr):
    subject: IrExpr
    kind: StatusKind = StatusKind.SUCCESS
    type: ResolvedType | None = None  # boolean
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


@dataclass(frozen=True)
class IrMainArgv(IrExpr):
    """The process arguments as an owned `String[]`: one String per C argument, in
    order, each UTF-8 decoded. The C-level `argc` / `argv` have no Envzn spelling,
    and this expression is the one place they enter — built only by `IrMain`."""

    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.OWNING


@dataclass(frozen=True)
class IrIsValid(IrExpr):
    subject: IrExpr
    negated: bool = False
    type: ResolvedType | None = None  # boolean
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


# ── pipe-result reads (desugared: explicit reads of a named pipe temp) ───────
class PipeSlotKind(Enum):
    SLOT = auto()  # $=  / $=[i]  → std::get<i>(temp)
    STATUS_MSG = auto()  # $!          → _string_from_utf8(get<status_idx>(temp).message)
    ERRCODE = auto()  # $#          → get<status_idx>(temp).code


@dataclass(frozen=True)
class IrPipeRead(IrExpr):
    """A read of a slot of the named pipe temp bound by the enclosing IrPipeIf/
    IrPipeWhile (pipe slots → explicit reads of a named result temp, so the
    emitter keeps no pipe-temp stack)."""

    temp_name: str
    slot_kind: PipeSlotKind
    slot_index: int = 0
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


# ── lambda / raw C++ ─────────────────────────────────────────────────────────
@dataclass(frozen=True)
class IrLambda(IrExpr):
    params: tuple[str, ...]
    body_expr: IrExpr | None = None
    body_stmts: tuple["IrStmt", ...] = ()
    is_block: bool = False
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir
    # THE OUTLINED FUNCTION, STATED (translate/REQUEST_derived_e4_lambda_creation.md).
    # A backend with no closures of its own writes a lambda as a function plus an
    # environment, and needs all four facts; the C++ emitter reads none of them
    # (`[&]` and `auto&&` let clang infer them), so its output does not move.
    #
    # `param_types`: one IrParam per name in `params`, in order, each typed as the
    # LAMBDA parameter it is passed to invokes it (the receiving method's body, or the
    # signature a dependency exported), after monomorphization, and each REFERENCE:
    # the algorithm lends the lambda each value (I.F.v(c)). PRODUCER: build_ir
    # (`_lower_LambdaExpr`), from the analyzer's `lambda_signatures`.
    param_types: tuple["IrParam", ...] = ()
    # The type the callee owes back, from the same signature. The analyzer admits a
    # body only when its result is exactly this type (I.F.v(b.ii), E7032; a literal
    # takes it), so nothing is converted: the outlined function returns what its
    # caller invokes it with. An owed type the analyzer cannot read is E7030, so None
    # only on a lambda no signature reached (a template's own, unlowered body).
    return_type: ResolvedType | None = None
    # Each binding the body reads from the enclosing frame, by reference, in the order
    # the environment is laid out: first read first (pre-order over the body, `self`
    # in its place), a nested lambda's captures from this frame included where it
    # stands. PRODUCER: build_ir (`_lower_LambdaExpr`).
    captures: tuple["IrCapture", ...] = ()
    # The outlined function's symbol (II.D(c)): `<type>._lambda<n>(<params>)->(<returns>)`,
    # `<type>` the enclosing type's symbol and `n` counted per concrete type in
    # declaration order, pre-order, an outer lambda before the lambdas inside it.
    # PRODUCER: build_ir/stamp_symbols.
    symbol: str | None = None


@dataclass(frozen=True)
class IrCapture:
    """One binding a lambda reads from its enclosing frame (IrLambda.captures), held by
    reference: a V1 lambda cannot outlive the call it is passed to (I.F.v(c)), so the
    enclosing frame outlives every read. `is_self` marks the enclosing object, reached
    by a field read or a method call on it; its `name` is `self` and `binding` LOCAL is
    unused."""

    name: str
    type: ResolvedType | None = None
    binding: Binding = Binding.LOCAL
    is_self: bool = False


@dataclass(frozen=True)
class IrForeignExpr(IrExpr):
    cpp_text: str
    type: ResolvedType | None = None
    span: Span = Span()
    value_shape: ValueShape = ValueShape.VALUE  # stamped by build_ir


IrExprNode = (
    IrStringLit
    | IrIntLit
    | IrBinaryLit
    | IrFloatLit
    | IrBoolLit
    | IrCharLit
    | IrEmpty
    | IrNone
    | IrVarRef
    | IrSelf
    | IrFieldRead
    | IrCall
    | IrOpaqueOp
    | IrCreate
    | IrFormatObject
    | IrIndex
    | IrMultiIndex
    | IrNdAlloc
    # DEAD-CANDIDATE 2026-12-04 — IrNdWiden has no producer: build_ir lowers a widen to the
    # view's clone(). Remove after a clean full run:
    # | IrNdWiden  # dense N-D array (a[i,j] / T[m,n]
    # # alloc / fixed→spine widen)
    | IrArrayLit
    | IrBinary
    | IrUnary
    | IrDuplicate
    | IrGetPointee
    | IrAddressOf
    | IrDeref  # transition nodes
    | IrArrayView  # a fixed array's cells as a native array
    | IrIndexGuard
    | IrProvenReadAt
    | IrProvenWriteAt  # a subscript's bounds
    | IrShared  # BORROW → strong handle (SMR `=@`)
    | IrElementRef
    | IrRefOf
    | IrPipeSlotRef
    | IrMutRefCast  # transition nodes
    | IrWeakLock  # the FALLIBLE deref (reserved, inert)
    | IrConvert
    | IrPrimCast
    | IrCoerce
    | IrStatusLit
    | IrIsStatus
    | IrIsValid
    | IrPipeRead
    | IrLambda
    | IrForeignExpr
    | IrMainArgv  # the process arguments (IrMain only)
    | IrStaticValue  # a value built once, read by reference
    | IrIdentityThroughLens  # IDENTITY of a lens-held object, from its tag
    | IrLayoutOf
    | IrArrayCell  # `SIZE OF T`; a native array's store cell
)


# ═════════════════════════════════════════════════════════════════════════════
# STATEMENTS — every IrStmt carries `.span`.
# ═════════════════════════════════════════════════════════════════════════════
class SiteMark(Enum):
    """What a statement IS, for a hazard walk — read the stamp, do not re-derive.

    Every hazard walk today finds its sites with a chain of `isinstance` tests, and
    across three hazards **eight shapes were missed and added after the fact**, each
    recorded in the code's own comments and NONE caught by a gate. Two are worth
    naming because this enum exists to make them impossible:

      • a borrow created by an ARGUMENT rather than a `=@` statement. All
        three passes correctly deferred it, so the hand-off "existed as a comment and
        not as code" until `retention.py` closed it.
      • `IrIndexAssign` is NOT an `IrAssign` subclass (both derive from `IrStmt`) yet
        carries the same `kind: AssignKind` including REFBIND — so `.items[i] =@ src`
        is structurally invisible to `escape_flow._is_field_store`. Zero corpus
        instances today: latent, not live, and exactly what a predicate cannot see.

    ONE field, not one per hazard: a new hazard, shape or role extends THIS ENUM,
    never the schema. That is the difference between one bump and a bump per hazard,
    each of which re-invalidates every `.evir` in the tree.

    The vocabulary grows with the hazard walks; each new hazard adds its own members
    here."""

    UNSET = auto()  # never valid past build_ir — the stamper must be TOTAL
    NONE = auto()  # CLASSIFIED: this statement is not a hazard site
    ESCAPE_FIELD_STORE = auto()  # `.field =@ src` — the shape escape_flow finds today
    ESCAPE_REF_RETURN = auto()  # RETURN of a reference from a RETURNS REFERENCE method
    ESCAPE_INDEX_REFBIND = auto()  # `.items[i] =@ src` — the latent IrIndexAssign hole


@dataclass(frozen=True)
class SiteEntry:
    """One marked site, gathered at `build_ir` and carried on `IrModule`.

    It serves the hazard walk and the retention partial-decode as ONE design — so
    this carries both consumers' facts rather than two structures carrying one each:

      • THE HAZARD WALK wants "where are the escape sites in this dependency"
        without decoding and walking its tree. `mark` + `host` + `member` +
        `field_path` + `span` answer that.
      • THE RETENTION WALK wants a RETAINING SUMMARY — "a retaining summary needs no bodies
        beyond INIT/MODIFY" — as one of the two mitigations for the 2.40 s kernel
        decode that mandatory loading imposes. `param_index` answers that: it is
        the parameter position whose borrow this site stores into a field.

    They are the same fact read from two sides. A `.field =@ p` site IS an escape
    to the hazard walk and IS a retained parameter to the retention walk, so
    splitting them would mean deriving one fact twice and letting the two answers
    drift.

    `param_index` is None when the source is not a parameter (a local, a
    self-field, a temporary) — absent, not zero, since 0 is a real position.

    THE RULE IS NOT HERE. Which parameters count as retained is owned by
    `compiler/common/retention.py` ("a parameter that is the source of a self-field
    REFBIND is retained"), which both `analyze/` and `verify/` already call so the
    phases cannot drift on the meaning. The index BUILDER calls it too; this
    dataclass only carries the answer.
    """

    mark: "SiteMark"
    host: "TypeId | None"  # declaring class/namespace; None for a bare member
    member: str  # the method/INIT name the site sits in
    field_path: str = ""  # "self.x.y" for a field store; "" otherwise
    param_index: int | None = None  # the retained parameter position
    span: "Span | None" = None


@dataclass(frozen=True)
class IrStmt:
    """Base for all statements."""

    # THE UNWIND STAMP, `kw_only` for the same
    # reason `marks` below is. `None` means NOTHING IS LIVE HERE — a plain `call`
    # needing no pad — which is a real answer, not an absent one; a statement that
    # cannot unwind at all simply never carries a pad. Set by `drop_insertion`;
    # the C++ emitter does not read it, so golden does not move.
    pad_id: int | None = field(default=None, kw_only=True)

    # THE SITE STAMP. `kw_only` is load-bearing, not style: a dataclass places base
    # fields FIRST, so a defaulted positional field here would precede every
    # subclass's own non-defaulted fields (`IrLet.name`, …) and raise
    # "non-default argument follows default argument" at import. `kw_only` exempts
    # it from that ordering rule, and `_dec_node` constructs with `cls(**{...})`,
    # so keyword-only costs the codec nothing.
    #
    # It defaults to UNSET rather than NONE deliberately — UNSET means NOBODY HAS
    # LOOKED, which the invariant rejects past build_ir (mirroring CallKind.UNSET
    # and `verify_call_kind.py`). A new IR node type therefore arrives UNSET and
    # FAILS THE BUILD until someone classifies it. NONE is a real verdict: looked,
    # and it is not a site.
    marks: tuple["SiteMark", ...] = field(default=(SiteMark.UNSET,), kw_only=True)


# ── bindings / assignment (=, :=, =@ resolved into distinct kinds) ───────────
class AssignKind(Enum):
    VALUE = auto()  # `=`   plain assignment
    DEEP = auto()  # `:=`  deep-copy / move-init
    REFBIND = auto()  # `=@`  non-owning handle bind (address-of)


@dataclass(frozen=True)
class IrLet(IrStmt):
    """VarDecl — a new local. `kind` resolves the `=`/`:=`/`=@` operator. The
    storage type is on `type`; the emitter lowers it (no _var_types rebuild)."""

    name: str
    type: ResolvedType
    init: IrExpr
    kind: AssignKind = AssignKind.VALUE
    is_constant: bool = False  # method-body CONSTANT → static constexpr
    # L-8 OWNING→HANDLE flip: this `=@` re-declares an owning class local as a
    # borrowed handle. Reads after it carry the same flag (`IrVarRef.flipped_handle`).
    flipped_handle: bool = False
    # This `:=` MOVES its RHS (a bare owning-local consumed
    # here), distinct from a `:=` clone/construct. Threaded from move_analysis at
    # lowering; consumed by the ownership walk (OFA). INERT to emit — the emitter
    # already picks move-vs-clone from the RHS shape, so this changes no C++.
    is_move: bool = False
    # This `:=` is a concrete-type RECOVERY — a
    # downcast from an interface/superclass-typed init to the concrete class
    # `type`, which the analyzer already PROVED legal (recovery_diagnostics). The
    # emitter realizes it as a `static_cast` on the released owning handle rather
    # than a plain move. False for every ordinary binding (→ golden byte-identical).
    recover: bool = False
    # A recovery whose concrete type flow did NOT prove: realised as a run-time
    # check before the move — `PANIC LensMismatchError` on the wrong object, EMPTY
    # stays EMPTY. PRODUCER: verify/recovery_flow
    # (the only stage that sees every path); a proven recovery stays False and free.
    checked: bool = False
    span: Span = Span()


@dataclass(frozen=True)
class IrAssign(IrStmt):
    """Bare-name or chained assignment. `target_chain` is the resolved LHS path
    (each link's dot/arrow derived from its type). Covers AssignStmt,
    SelfAssignStmt (self_root=True), and the chained forms."""

    name: str
    self_root: bool
    chain: tuple[str, ...]
    value: IrExpr
    kind: AssignKind = AssignKind.VALUE
    op: str = "="  # augmented ops (+=, -=, …) preserved verbatim
    lhs_chain: IrExpr | None = None  # CHAINED LHS crystallized to a typed
    # IrFieldRead chain (per-link `.`/`->` by type)
    is_move: bool = False  # MOVE `:=` (see IrLet.is_move) — INERT to emit
    # The DESTINATION's type. `IrLet` has carried its declared type since the
    # start; an assignment carried only a NAME, so every consumer that needs the
    # target's width had to re-derive it — or could not. The C++ backend never
    # noticed because it emits `lhs = rhs;` and lets C++ convert implicitly, which
    # is exactly how a narrowing assignment reaches clang unremarked. LLVM cannot
    # do that (an i32 store into an i64 slot is invalid IR), and the conversion
    # check cannot either. build_ir already computes this value at every lowering
    # site — it is passed to `lower_expr` as the slot context and then dropped —
    # so this stamps what was already in hand. OPTIONAL, unlike `IrLet.type`:
    # `_scope.get()` returns None for a name it cannot resolve.
    # The C++ emitter reads it only for a checked recovery field store.
    target_type: "ResolvedType | None" = None
    # The DESTINATION's binding — what the name at the root of the LHS is. Every
    # READ of a name has carried this since build_ir took name resolution over
    # (`IrVarRef.binding`); the write carried a bare name. C++ never asked, because
    # a C++ parameter is an assignable lvalue. A backend where a parameter is a
    # value with no storage has to know it is storing to one. Resolved by the same
    # `_resolve_varref` every read goes through, for the bare-name and the chained
    # form alike (the chain's own base `IrVarRef` agrees with it). SELF_FIELD
    # whenever `self_root` is set: `__post_init__` makes that structural, so no
    # construction site — the serde synthesis has dozens — can state it wrongly.
    # INERT to emit; the emitter does not read it.
    binding: Binding = Binding.LOCAL
    # A write to an OWNING arm of a UNION (`p.store.obj := o`): the slot holds no
    # live handle (the analyzer's E6111 proved it fresh or vacated), so the value
    # is CONSTRUCTED there — a plain store with no drop of the old bytes, which
    # may be another arm's (an int64 read as a pointer and freed). A release
    # (`= EMPTY`) is not one: it drops the live arm. build_ir decides; the C++
    # backend lowers it to placement new, LLVM to a store.
    init_in_place: bool = False
    # A field store `.f := v` that NARROWS (the field is a proper subtype of `v`'s
    # type), and whether flow left it unproven — as `IrLet.recover` / `.checked`.
    # PRODUCERS: build_ir (`recover`), verify/recovery_flow (`checked`).
    recover: bool = False
    checked: bool = False
    span: Span = Span()

    def __post_init__(self):
        """Does:    forces `binding` to SELF_FIELD whenever `self_root` is set.
        When:    the dataclass constructor, on every IrAssign built (and on dataclasses.replace).
        Expects: nothing beyond the constructed fields.
        Returns: nothing.
        Mutates: self.binding, written through the frozen wall when `self_root` is set and the
                 binding is not already SELF_FIELD.
        Fails:   never.
        Errors:  never.

        Structural, so no construction site — the serde synthesis has dozens — can state
        the binding of a self-rooted store wrongly.
        """
        if self.self_root and self.binding is not Binding.SELF_FIELD:
            object.__setattr__(self, "binding", Binding.SELF_FIELD)


@dataclass(frozen=True)
class IrIndexAssign(IrStmt):
    # ND `a[i,j] := v` carries an IrMultiIndex
    target: "IrIndex | IrMultiIndex | IrProvenReadAt | IrProvenWriteAt"
    value: IrExpr
    kind: AssignKind = AssignKind.VALUE
    is_move: bool = False  # MOVE `:=` (see IrLet.is_move) — INERT to emit
    target_type: "ResolvedType | None" = None  # the CELL's type — see IrAssign.target_type
    # A proven cell is the target itself: IrProvenReadAt (an in-range overwrite) or
    # IrProvenWriteAt (the C3-fill write; the enclosing IrLoop's `fill_after` sets
    # the length once the loop ends).
    span: Span = Span()


@dataclass(frozen=True)
class IrMultiAssign(IrStmt):
    """`a, b := f()` — tuple destructure. `slots` carry per-position (name, type,
    is_existing, is_ref). Emits `auto _ret_N = …; T a = std::get<0>(_ret_N); …`."""

    rhs: IrExpr
    slots: tuple["IrMultiSlot", ...]
    span: Span = Span()


@dataclass(frozen=True)
class IrMultiSlot:
    """One position of a multi-return destructure. THREE kinds, not two:

      fresh    `T a, …`  — a new local: is_existing=False, type set
      existing `a, …`    — a local already in scope: is_existing=True, type set
      DISCARD  `$?, …`   — `uint64 hiHi, $? = umul128(m, hi)`: the value is thrown
                           away. It still occupies a POSITION (the emitter indexes
                           `_EvGet<i>`), so the slot must exist — but it declares
                           nothing and has no type.

    The discard used to be smuggled through the `existing` kind with `type=None`
    (`_scope.get("$?")` quietly missing), and the emitter recognised it by the magic
    string `"$?"`. Both were lies, and the `.evir` structural validator caught them on
    the kernel. `$?` stays the AST spelling — at the IR layer it is a FLAG."""

    name: str
    type: ResolvedType | None  # None IFF is_discard — a discard declares nothing
    is_existing: bool = False
    is_reference: bool = False
    is_discard: bool = False


# ── control flow ─────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class IrClause:
    cond: IrExpr
    body: tuple[IrStmt, ...]
    # The names this clause's condition unwraps inside its own body. Carried ON
    # the node, not in a side map: a NarrowFact is a property of one IF/ELIF
    # condition, exactly as analyze/facts.NarrowFact defines it. (Was
    # `IrIf.narrowing_nid` — a single Nid key into `AnalysisFacts.narrowing` for
    # the whole IF, which could not express a per-ELIF narrowing at all, and whose
    # Nid was a PROCESS-LOCAL counter that collides across modules. Both defects
    # died with the side map.) Inert until the narrowing pass records into it.
    narrow: NarrowFact | None = None


@dataclass(frozen=True)
class IrIf(IrStmt):
    clauses: tuple[IrClause, ...]  # [if, elif, elif, …]
    else_body: tuple[IrStmt, ...] | None = None
    span: Span = Span()


@dataclass(frozen=True)
class IrPipeIf(IrStmt):
    """Desugared pipe-call IF. build_ir lowered `IF (call) THEN … ELSE …` to:
    bind `temp_name = call`, test the STATUS slot, run the branch (whose $=/$!/$#
    became IrPipeRead over temp_name). The emitter reproduces the `__pipe_N`
    temp + counter for byte-identity."""

    temp_name: str
    call: IrExpr  # the pipe-returning call
    status_slot: int
    then_body: tuple[IrStmt, ...]
    else_body: tuple[IrStmt, ...] | None
    # `IF NOT call()` — the THEN runs on FAILURE. The source's THEN/ELSE stay in
    # `then_body`/`else_body` (so the IR reads like the source); the emitter
    # inverts the STATUS test. Defaults False, which is what every non-negated
    # construction produces, so banked emit is untouched. Before this existed
    # the negation was dropped between `pipe_cond_leaf` (which unwraps it) and
    # here, and both branches ran inverted.
    negated: bool = False
    # The call's return slots, index-aligned (the STATUS at `status_slot` included),
    # and which of them OWN their value: a heap class or array returned by value,
    # never a REFERENCE slot, a value, or the STATUS. An owned slot is an implicit
    # local of the SUCCESS branch: build_ir drops it on every exit the branch does
    # not move it on, and the FAILURE branch owes nothing, because its value slot is
    # EMPTY. Empty
    # on a pipe statement build_ir synthesized without a signature to read.
    slot_types: tuple[ResolvedType | None, ...] = ()
    slot_owns: tuple[bool, ...] = ()
    span: Span = Span()


@dataclass(frozen=True)
class IrPipeWhile(IrStmt):
    """Desugared pipe-call WHILE. build_ir lowered `WHILE (call) DO …` to
    `while(true){ bind temp_name = call; if(!SUCCESS) break; body }` (whose
    $=/$!/$# became IrPipeRead over temp_name). The loop-form sibling of IrPipeIf."""

    temp_name: str
    call: IrExpr  # the pipe-returning call
    status_slot: int
    body: tuple[IrStmt, ...]
    # `WHILE NOT call()` — loop while the call FAILS; the emitter inverts the
    # break test. Same default-False contract as IrPipeIf.negated.
    negated: bool = False
    # As on IrPipeIf. The body is the success branch, so an owned slot it does not
    # move is dropped per iteration; under `negated` the loop EXITS on success, and
    # the drop follows the loop.
    slot_types: tuple[ResolvedType | None, ...] = ()
    slot_owns: tuple[bool, ...] = ()
    span: Span = Span()


@dataclass(frozen=True)
class IrWhenImplements(IrStmt):
    """`if constexpr (std::is_base_of_v<Iface, T>) {…} else {…}`. Per instantiation
    one arm is dead. On a class type parameter the monomorphizer decides it and
    splices the live arm into each instance, so no instance body carries this node
    for one; a body that still does is either a template (emitted by no backend) or
    a WHEN on a VALUE subject, whose decided arm is `live_arm`."""

    type_param: str
    # The type tested against: a declared type's TypeId — or, in a body still
    # generic over the TARGET (`WHEN held IS T`, a template not yet instantiated),
    # the type parameter itself as a TYPE_PARAM ResolvedType. An instance always
    # carries the substituted TypeId; only the generic body, which no backend
    # emits, carries the parameter.
    test_type: TypeId | ResolvedType
    predicate: str  # "IMPLEMENTS" | "IS"
    negated: bool
    then_body: tuple[IrStmt, ...]
    else_body: tuple[IrStmt, ...]
    type_args: tuple[ResolvedType, ...] = ()
    span: Span = Span()
    # The static-vs-runtime resolution recorded by
    # build_ir — "runtime" (needs a runtime `dynamic_cast`) vs "static" (compile-
    # time `if constexpr`). Advisory only in V1/V2; emit still recomputes its own
    # decision (`_when_runtime_narrow`) so C++ is byte-identical. It becomes load-
    # bearing at the C emitter (L2), which will read it decision-free (dead-arm
    # drop / RTTI-table swap). `EV_WHEN_VERDICT_ASSERT` proves it matches emit's
    # recomputed decision corpus-wide. None when not computed.
    resolution: str | None = None
    # The representation shape of the narrow SUBJECT, decided once by
    # build_ir (`_when_subject_shape`). The runtime `IS`-downcast lowering reads
    # it (when.py) instead of assuming an owning handle: OWNING → wrap the subject
    # in `_ev_ref_of(subj)`; BORROW → the subject is already a raw `T*`, use it
    # directly (a borrowed interface param / `=@` ref-local narrow that `_ev_ref_of`
    # would make clang reject). Default OWNING keeps every owned-subject
    # narrow byte-identical.
    subject_shape: ValueShape = ValueShape.OWNING
    # True iff the BORROW subject lowers to a `const T*` (a read-only
    # REFERENCE / const borrowed param), so the runtime `dynamic_cast` target
    # must be `const Concrete*` — a non-const target casts away qualifiers and
    # clang rejects it. Only meaningful when subject_shape is BORROW.
    subject_const: bool = False
    # True iff the subject's static type is an
    # object CLASS and the test type is an object CLASS, so the runtime narrow is
    # the class-lens check `ev_is(p->_classname, &T::_ev_type)`. False when either
    # side is an INTERFACE (that narrow stays `dynamic_cast`).
    # PRODUCER: `build_ir/lower_stmt._when_class_lens`.
    class_lens: bool = False
    # The narrow SUBJECT as a read, when it is a VALUE (`WHEN a IS LnD`, a local or a
    # parameter), carrying its binding and type as every other read does: the object
    # a runtime test inspects is reached through it (a class parameter, an interface
    # pair's object word, a reference local's slot). None when the subject is a class
    # type parameter, which names a type, not a value.
    # PRODUCER: `build_ir/lower_stmt._lower_WhenImplementsStmt`.
    subject: IrExpr | None = None
    # A `static` WHEN on a VALUE subject whose test the compiler decides from the
    # subject's static type (`WHEN x IS int32` with `int32 x`): "then" or "else", the
    # arm that runs, `negated` already applied. None when the test is runtime, when
    # the subject is a type parameter (the monomorphizer splices those), and when the
    # test is not one of the type facts decided here (see `_when_live_arm`). Every
    # static WHEN in a body a backend emits carries it: the analyzer refuses the other
    # static tests on a value (E1104, E1105), and a non-primitive subject tested
    # against a primitive or a built-in GROUP is decided too ("else" unless the group
    # names its type). C++ still emits `if constexpr` and ignores it. PRODUCER:
    # `build_ir/lower_stmt._when_live_arm`.
    live_arm: str | None = None


# ── loops (the 8-loop zoo + WHILE collapsed; form retains exact shape) ───────
class LoopForm(Enum):
    """The original surface loop. The emitter switches on it to reproduce the
    exact per-form C++ (byte-identical). One IrLoop node, nine reproductions."""

    WHILE = auto()  # while (cond) {body}
    FOR_RANGE = auto()  # ForStmt: for(int32 v=from; v</<=to; v+=step){body}
    FOR_IN = auto()  # ForInStmt: iterator protocol or value-array range-for
    FOR_EACH = auto()  # ForEachStmt: for(auto& v : iterable){body}
    LOOP_ITER = auto()  # LoopIterStmt: explicit ->iterator() bind
    C_STYLE = auto()  # CStyleForStmt: for(init;cond;step){body}
    UNTIL = auto()  # while(!(cond)){body}
    DO_WHILE = auto()  # do{body}while(cond);  (negate → do-until)
    REPEAT = auto()  # for(int32 _rep_N=0; _rep_N<count; ++_rep_N){body}


@dataclass(frozen=True)
class IrLoop(IrStmt):
    form: LoopForm
    body: tuple[IrStmt, ...]
    # form-specific slots (only the relevant ones are set):
    var: str | None = None  # FOR_RANGE/FOR_IN/FOR_EACH/LOOP_ITER bind
    elem_type: ResolvedType | None = None  # FOR_IN/FOR_EACH element type (COMPLETE)
    cond: IrExpr | None = None  # WHILE/UNTIL/DO_WHILE/C_STYLE
    negate: bool = False  # DO_WHILE → do-until
    from_expr: IrExpr | None = None  # FOR_RANGE
    to_expr: IrExpr | None = None  # FOR_RANGE
    exclusive: bool = False  # FOR_RANGE: UNTIL(<) vs TO(<=)
    step: IrExpr | None = None  # FOR_RANGE
    # FOR_RANGE: the counter's type (`int64`). A bound of another width is
    # wrapped in the IrCoerce that states the widening (coerce_pass), so no
    # reader takes the counter's type off whichever bound happens to carry it.
    counter_type: ResolvedType | None = None
    iterable: IrExpr | None = None  # FOR_IN/FOR_EACH/LOOP_ITER
    iter_kind: ContainerKind | None = None  # FOR_IN: which iteration protocol
    # FOR_IN over a class collection: the OWNED iterator `iterator()` builds, a temporary
    # of the loop — its name (unique in the module) and type. drop_insertion drops it
    # after the loop, ahead of every jump out of it, and in every pad inside it
    # (translate/REQUEST_for_in_protocol.md). None for every other loop, and for a FOR_IN
    # whose `iterator()` cannot be found (a generic body over a type parameter).
    iter_temp: str | None = None
    iter_type: ResolvedType | None = None
    label: str | None = None  # `LABEL <name>` on this loop
    index_var: str | None = None  # FOR_IN + `WITH INDEX i` (LOOP)
    # None for every plain FOR/IN — that is what
    # keeps the emit byte-identical. No new
    # LoopForm: LOOP *is* FOR_IN carrying a position.
    count: IrExpr | None = None  # REPEAT
    init: IrLet | None = None  # C_STYLE
    c_step: IrStmt | None = None  # C_STYLE
    hot: bool = False  # HOTLOOP (I.H): bounds-check-hoisting loop
    # A hoisted bounds check is EvIR ahead of the loop: build_ir writes
    # `IF start < bound THEN { IrIndexGuard … }` before it, so no backend reads an
    # obligation list.
    # C3-fill: (array, count) per array this loop filled through proven writes.
    # After the loop the emitter sets each array's length to `count` — one length
    # update for the whole fill instead of one per element.
    fill_after: tuple[tuple[IrExpr, IrExpr], ...] = ()
    span: Span = Span()


# ── match (MatchStmt + ValueMatchStmt collapsed) ─────────────────────────────
class MatchSubject(Enum):
    GROUP = auto()  # std::variant → get_if<Ti> chain
    OPTIONAL_CLASS = auto()  # `!= nullptr` then `*subj`
    OPTIONAL_VALUE = auto()  # `.has_value()` then `.value()`
    WEAK = auto()  # `_ev_weak<T>.lock()`
    STATUS = auto()  # `.kind == _EvStatus::StatusKind::…`
    VALUE = auto()  # ValueMatch: `subj == pattern` chain
    CONDITION = auto()  # ValueMatch condition form (no subject)


@dataclass(frozen=True)
class IrMatchArm:
    # one of: a bound type (GROUP/OPTIONAL/WEAK), a value pattern, or a condition.
    # A STATUS arm with a bind carries both a pattern (its IrStatusLit) and a bind_type
    # (`String`, the message the arm builds from the STATUS's bytes).
    bind_type: ResolvedType | None = None
    bind_name: str | None = None
    pattern: IrExpr | None = None  # VALUE form
    cond: IrExpr | None = None  # CONDITION form
    body: tuple[IrStmt, ...] = ()
    # STATUS arm only: whether `body` READS `bind_name` (named anywhere in the body, a lambda's
    # included), computed as IrRecover.bind_read is. A read binding is an owned String local of the
    # arm: drop_insertion stands it in the arm's frame, so its drops are stated on every exit.
    bind_read: bool = False


@dataclass(frozen=True)
class IrMatch(IrStmt):
    subject: IrExpr | None  # None for the condition form
    subject_kind: MatchSubject
    arms: tuple[IrMatchArm, ...]
    default_body: tuple[IrStmt, ...] | None = None  # none_body / default_body
    span: Span = Span()


# ── exceptions (live C++ EH in V2; landing pads for LLVM) ─────────────────────
@dataclass(frozen=True)
class IrRecover:
    error_type: TypeId
    bind_name: str
    body: tuple[IrStmt, ...]
    # Whether the body READS `bind_name`.
    # A compiler-injected check raises with no Error payload, so a
    # lowering that binds an unread name would fetch a payload that is not there.
    bind_read: bool = False
    span: Span = Span()  # the RECOVER clause — a catch pad's lines
    # The binding's static type (`MathError` for `RECOVER (MathError e)`), set only when
    # `bind_read`: the handler then owns the Error as a local, and drop_insertion drops it
    # on every way out (translate/REQUEST_recover_binding_drop.md). None otherwise.
    bind_type: ResolvedType | None = None


@dataclass(frozen=True)
class IrTry(IrStmt):
    body: tuple[IrStmt, ...]
    catches: tuple[IrRecover, ...]
    finally_body: tuple[IrStmt, ...] | None = None  # emitter duplicates it textually
    span: Span = Span()
    # The TRY's identity within its body, assigned by `drop_insertion` beside the
    # pads that name it (`IrCatchClause.try_id`). None until then, and cleared again
    # with the pads for the C++ backend.
    try_id: int | None = None
    # A handler for anything that unwinds and is not an Envzn Error. The language
    # has no spelling for it: only the program entry (`IrMain`) builds one, so an
    # uncaught failure ends the process the same way on every backend.
    catch_all: tuple[IrStmt, ...] | None = None


@dataclass(frozen=True)
class IrCatchClause:
    """One RECOVER a catch pad tests.

    `index` is the clause's position in its TRY's `catches`, so translate can name
    the handler region. `name_hash` is FNV-1a 64 over the clause type's `module:Class`
    symbol (item 3): the runtime's type test compares it, and a wrong value fails
    silently as an uncaught PANIC, so it is computed once, here, from the same
    symbol the method names use."""

    error_type: TypeId
    try_id: int
    index: int
    name_hash: int


@dataclass(frozen=True)
class IrReportUncaught(IrStmt):
    """The program entry's report of a failure nothing caught, on stderr. With
    `error` set: `text`, the Error's message, then a newline. Without: `text` alone
    (it carries its own newline). Built only inside the handlers of `IrMain` and
    `IrThreadEntry`, so the wording is the compiler's, once, for every backend.

    `message` is the read of the Error's message field (`Error.msg`, a `char[]`) off `error`,
    so no backend spells the field (translate/REQUEST_derived_e3_report_field.md). It is None
    exactly when `error` is None."""

    text: str
    error: IrExpr | None = None
    span: Span = Span()
    message: IrExpr | None = None


@dataclass(frozen=True)
class IrPanic(IrStmt):
    cls: TypeId
    args: tuple[IrExpr, ...]
    span: Span = Span()
    # The INIT that builds the raised error, as on IrCreate: its declared parameter
    # types (from `PanicStmt.resolved_init_params`) and its symbol. None = not
    # decided upstream.
    init_params: tuple[ResolvedType, ...] | None = None
    init_symbol: str | None = None


# ── concurrency / scopes ─────────────────────────────────────────────────────
@dataclass(frozen=True)
class IrConcurrent(IrStmt):
    """`_ev_task_scope __ev_scope_N; body; __ev_scope_N.join_and_propagate();`
    (RAII join-before-unwind; join_and_propagate rethrows a task's escaped
    exception on this thread so it propagates out of the scope)."""

    body: tuple[IrStmt, ...]
    span: Span = Span()


@dataclass(frozen=True)
class IrParallel(IrStmt):
    """`__ev_scope_N.spawn([&]{ try{body}catch(...){scope.capture_failure(std::current_exception());} });`"""

    body: tuple[IrStmt, ...]
    span: Span = Span()


@dataclass(frozen=True)
class IrSynchronized(IrStmt):
    mutex: IrExpr
    body: tuple[IrStmt, ...]
    span: Span = Span()
    # The target's own `acquire()` / `release()` (a `Lock` or a `Mutex[T]`), by
    # symbol, so no backend spells a lock itself. None on a target that declares neither.
    acquire_symbol: str | None = None
    release_symbol: str | None = None
    # The block's identity within its body, assigned by `drop_insertion` and named
    # by every `IrSynchRelease` of it, as `try_id` is by a pad. The mutex is
    # evaluated ONCE, at entry: a release names the block, never the expression,
    # so it unlocks the mutex that was locked. Cleared again for the C++ backend.
    sync_id: int | None = None


@dataclass(frozen=True)
class IrUnsafe(IrStmt):
    body: tuple[IrStmt, ...]
    span: Span = Span()


@dataclass(frozen=True)
class IrBlock(IrStmt):
    body: tuple[IrStmt, ...]
    span: Span = Span()
    # a LABELLED bare block — the early-exit ladder. Only BREAK can target
    # it (a block has no next iteration), so the emitter needs only the trailing
    # label, never a loop-top one.
    label: str | None = None


# ── returns ──────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class IrReturn(IrStmt):
    value: IrExpr | None = None
    span: Span = Span()


@dataclass(frozen=True)
class IrMultiReturn(IrStmt):
    values: tuple[IrExpr, ...]  # → std::make_tuple(...)
    span: Span = Span()


# ── debug / contracts / misc ─────────────────────────────────────────────────
@dataclass(frozen=True)
class IrAssert(IrStmt):
    cond: IrExpr
    message: IrExpr
    # `always_on` is the `ASSERT!` tier — survives `-prod` (plain `ASSERT`
    # is stripped). Both HALT (abort without unwind) on failure.
    always_on: bool = False
    # in-scope bindings captured at the assert site (build_ir._capture_scope),
    # rendered as the auto-SNAPSHOT before abort when instrumentation is on.
    bindings: tuple[IrBinding, ...] = ()
    # the debug output as ordinary EvIR — calls into the kernel's DebugDump namespace —
    # built unconditionally by build_ir (EvIR is target-independent); a backend emits
    # it only under `-debug`
    dump: tuple[IrStmt, ...] = ()
    span: Span = Span()


@dataclass(frozen=True)
class IrUnreachable(IrStmt):
    # UNREACHABLE! — always-on, unconditional, diverging abort. `message`
    # is optional (None ⇒ a default site label). Lowers to the `_ev_assert_abort`
    # kernel helper; the analyzer already proved it terminates its path.
    message: IrExpr | None = None
    bindings: tuple[IrBinding, ...] = ()
    # the debug output as ordinary EvIR — calls into the kernel's DebugDump namespace —
    # built unconditionally by build_ir (EvIR is target-independent); a backend emits
    # it only under `-debug`
    dump: tuple[IrStmt, ...] = ()
    span: Span = Span()


@dataclass(frozen=True)
class IrBinding:
    """One name in lexical scope at a program point — the unit of the reusable
    scope-capture facility (`build_ir._capture_scope`). build_ir computes it
    (it owns the live scope as it walks a body); consumers in the EvIR carry it
    so they can render or reason about what is in scope WITHOUT recomputing the
    program fact. First consumer: `IrSnapshot` (the SNAPSHOT debug dump).
    Designed to grow more consumers (reward-oracle / verification diagnostics,
    "did you mean <in-scope name>" suggestions, debugger / LSP info). `kind` ∈
    {"local", "param", "self"}; `type` is the fully-resolved binding type."""

    name: str
    kind: str
    type: ResolvedType
    is_const: bool = False
    ref_shape: RefShape = RefShape.NONE
    span: Span = Span()


@dataclass(frozen=True)
class IrSnapshot(IrStmt):
    # `bindings` = every variable in lexical scope at the SNAPSHOT point, ordered
    # method-body locals → params → SELF.* fields, captured by build_ir.
    bindings: tuple[IrBinding, ...] = ()
    # the debug output as ordinary EvIR — calls into the kernel's DebugDump namespace —
    # built unconditionally by build_ir (EvIR is target-independent); a backend emits
    # it only under `-debug`
    dump: tuple[IrStmt, ...] = ()
    span: Span = Span()


@dataclass(frozen=True)
class IrStacktrace(IrStmt):
    # the debug output as ordinary EvIR — calls into the kernel's DebugDump namespace —
    # built unconditionally by build_ir (EvIR is target-independent); a backend emits
    # it only under `-debug`
    dump: tuple[IrStmt, ...] = ()
    span: Span = Span()


@dataclass(frozen=True)
class IrSuperInit(IrStmt):
    args: tuple[IrExpr, ...]  # emitted in the INIT initializer-list, not the body
    span: Span = Span()
    # The parent INIT this calls, as the analyzer resolved it: owner = the parent
    # (minted as `IrClass.extends` is), the full parameter list, so an overload is
    # decided once. None only when the
    # analyzer could not decide; a reader then refuses rather than re-ranks.
    target: MethodId | None = None
    # True for the call an INIT without SUPER makes to the parent's no-argument
    # INIT (I.K.v(b)), stated by lowering so every backend sees it. C++ makes that
    # call itself, so the C++ backend leaves an implicit one out.
    implicit: bool = False


@dataclass(frozen=True)
class IrExprStmt(IrStmt):
    expr: IrExpr
    span: Span = Span()


@dataclass(frozen=True)
class IrBreak(IrStmt):
    span: Span = Span()
    # `BREAK <label>` — names a LEXICALLY ENCLOSING labelled block, proven
    # by analyze/label_diagnostics before it reaches here. None = plain BREAK.
    label: str | None = None


@dataclass(frozen=True)
class IrContinue(IrStmt):
    span: Span = Span()
    # `CONTINUE <label>` — names a lexically enclosing labelled LOOP.
    label: str | None = None


@dataclass(frozen=True)
class IrForeignStmt(IrStmt):
    cpp_text: str
    span: Span = Span()


# ── drop markers (comments in V2; load-bearing for LLVM) ─────────────────────
@dataclass(frozen=True)
class IrDrop(IrStmt):
    """Explicit scope-exit destruction marker. The V2 C++ emitter renders each as a
    `// IrDrop <name>` comment and lets clang's destructors do the work. Load-bearing for
    LLVM, which has no destructors. build_ir inserts them on the CFG; an instrumented
    consumer can later assert 'every owned value dropped once, in stack-pop
    order, including on THROW paths'."""

    var: str
    type: ResolvedType
    span: Span = Span()
    # Set when this drop is of a PIPE SLOT, not a local: `var` is then the pipe
    # temp (`IrPipeIf.temp_name`) and this the slot. None for every other drop.
    slot_index: int | None = None
    # The teardown this drop calls: the class's
    # `_drop` for an owned heap object. None when it calls nothing — a borrow's
    # release, a native array (the substrate frees it), a value, a struct's storage
    # marker — and None with `drop_dispatch` for an INTERFACE value, whose teardown
    # is its concrete class's, reached through its descriptor. `drop_dispatch` is also
    # set for a RECOVER's binding: a `RECOVER (Error e)` may hold a `MathError`, so its
    # teardown goes through the object's tag, never the static type's `_drop`.
    drop_symbol: str | None = None
    drop_dispatch: bool = False


@dataclass(frozen=True)
class IrSynchRelease(IrStmt):
    """The release of a SYNCHRONIZED block's lock. Placed exactly
    where leaving the block is stated: as the block's last statement, before a
    RETURN / BREAK / CONTINUE that leaves it, and as a row of every
    `IrCleanupPad` raised inside it, ordered with the drops by scope — the lock
    is taken before anything the block declares, so it is released after all of
    it and before anything outside. INERT to the C++ backend, which keeps its
    `_ev_lock_guard` and renders these as `// IrSynchRelease <sync_id>` comments."""

    sync_id: int  # the `IrSynchronized` it releases
    release_symbol: str | None = None  # that block's `release_symbol`
    span: Span = Span()


@dataclass(frozen=True)
class IrCleanupPad:
    """The set of drops an EXCEPTION passing through a point would have to run.

    PRODUCED by `drop_insertion`. The C++ emitter never reads a pad, so GOLDEN STAYS
    BYTE-IDENTICAL.

    THE SHAPE IS A METHOD-LEVEL TABLE PLUS A STAMP, and both halves are forced. A bare
    list on a node does not work: the live set changes at every DECLARATION rather than
    per lexical scope, and `IF` arms are bare statement tuples with no node to hang a
    field on. Deduplicating on the SET is what makes the row count equal clang's pad
    count rather than the call count — two `invoke`s with identical live sets name one
    pad, which is why `Main::start` needs 29 rows and not 128.

    NOT NEW ANALYSIS. `drop_insertion._frames_to_unwind` already answers this for four
    other exit kinds; the pad asks the same computation a different question — not
    "which scopes does this jump leave" but "which scopes would an exception passing
    here leave" — over the same stack, same reverse-declaration order, same MOVE-OUT
    exclusion. Its `IrPanic` row today reads "none — the LANDING PAD owns the
    exceptional edge", which is the promissory note this node redeems.

    GATED ON THE NORMAL-PATH DROP SET BEING RIGHT: the pad's contents are a projection
    of the set `drop_audit` still reports defect records against. Built on a wrong drop
    set this produces a leak or a double free on the UNWIND path instead of the normal
    one — the same bug, harder to reproduce.
    """

    pad_id: int
    drops: tuple[
        IrDrop | IrSynchRelease, ...
    ]  # innermost-first, reverse-declaration within each scope
    # THE CATCH HALF. Set only on a row
    # whose unwind stops at a TRY BODY — a RECOVER or FINALLY body is a TRY region
    # too, but its own TRY does not catch what it raises, so its rows stay plain
    # cleanup pads. A row lists ONE TRY's clauses in source order; an enclosing
    # TRY's are reached through `on_no_match`, whose row lists them in turn, so the
    # chain reads innermost TRY first without a clause appearing twice.
    catches: tuple[IrCatchClause, ...] = ()
    # Run before entering a handler. Explicit though TRY IS A
    # BOUNDARY makes it equal to `drops`: the row only ever holds the TRY's own
    # locals, and they die whether or not a clause matches.
    handler_drops: tuple[IrDrop | IrSynchRelease, ...] = ()
    # Where an exception no clause matched goes after `drops`: the enclosing IrTry
    # statement's own pad, or None to resume out of the function.
    on_no_match: int | None = None
    span: Span | None = None  # the first RECOVER's, on a catching row
    # The TRY also has a catch-all handler (`IrTry.catch_all`): no exception leaves
    # this row unhandled, so `on_no_match` is only reached by nothing.
    catch_all: bool = False
    # THE FINALLY HALF. Set only on a row whose unwind stops at the BODY or a RECOVER
    # body of a TRY that has a FINALLY: the `try_id` of that TRY, whose FINALLY body
    # the unwind runs after `drops` — on a catching row, only when no clause matches
    # (drops, test the clauses, no match: the FINALLY, then `then_pad`). A row inside
    # the FINALLY body itself states neither: its own TRY does not re-run it. Under
    # C++ the FINALLY is a scope guard and unwinding runs it; under LLVM only this
    # row can say so.
    finally_try_id: int | None = None
    # Where the unwind goes after that FINALLY: the enclosing IrTry statement's own
    # pad, or None to resume out of the function — the role `on_no_match` plays for a
    # catch that does not match, and the same value on a catching row.
    then_pad: int | None = None


@dataclass(frozen=True)
class IrMain:
    """The program entry — on
    `IrModule.main` when and only when the build is an executable.

    `stack_bytes` is run first, before any Envzn code: the thread stack size (the
    manifest's `thread-stack-size`, else 8 MiB) and the overflow handler. `body` is
    ordinary sentences returning the int32 exit code, all inside one IrTry. The entry
    class declares no INIT, and the body takes one of two shapes:

      a TaskStarter entry (takes_options False)
        <entry> entry := CREATE <entry>()
        STATUS status = entry->start()
        IF status IS SUCCESS THEN { RETURN (0) }
        RETURN (1)
      a TaskStarterWithOptions entry (takes_options True)
        String[] argv := <IrMainArgv>
        <entry> entry := CREATE <entry>()
        int32 code = entry->entryRun(argv)    # fills the options, calls start(options)
        RETURN (code)
      RECOVER (Error e)  { <IrReportUncaught "uncaught Envzn error: " e>  RETURN (1) }
      catch_all          { <IrReportUncaught "uncaught non-Envzn exception\n">  RETURN (1) }

    Drops and `cleanup_pads` are stamped like any body's. `takes_options` repeats
    which shape the body has, so a reader of the entry need not look inside it.

    A backend lowers the two reports as the program stop's recorded reason rather than
    writing them, and a caught ProgramStop only begins stopping. After the IrTry, and so
    after the entry object is dropped, main finishes the stop (graceful-exit design, P8):
    when stopping, it waits for the kernel threads to the stop deadline, writes the first
    reason once, with "(and <n> more)" when later failures were counted, and returns
    its exit code; otherwise it returns the body's code."""

    entry: TypeId
    stack_bytes: int
    takes_options: bool  # a TaskStarterWithOptions entry: main runs entryRun(argv)
    body: tuple[IrStmt, ...]
    cleanup_pads: tuple[IrCleanupPad, ...] = ()
    span: Span = Span()


@dataclass(frozen=True)
class IrThreadEntry:
    """The C entry of a raw thread — on `IrModule.thread_entry` when and only when the module is the
    kernel and declares `ThreadEntry.run`.

    C's thread trampoline (EV_stack_checker.c) calls `symbol` (`ev_thread_entry`), a
    C-linkage function taking the work's id as one int64 named `param`; it is the
    only Envzn function C names. Built here, like `IrMain`, so each backend lowers one
    definition and no backend hand-writes it. `body` is one IrTry, IrMain's shape:

        ThreadEntry.run(id)                       # takes the work from ThreadHandoff, starts it
        RECOVER (Error e)  { <IrReportUncaught "uncaught Envzn error: " e> }
        catch_all          { <IrReportUncaught "uncaught non-Envzn exception\n"> }

    a panic that escapes a thread's root must not unwind into C, and no thread but main
    ends the process (graceful-exit design, P2). So the report is RECORDED, not written:
    the failure becomes the program stop's reason, with `exit_code` (`main`'s 1) as the
    code main returns when it is the first, and the thread ends. A ProgramStop (a
    consequence of a stop already begun) ends the thread with nothing recorded."""

    symbol: str
    param: str
    body: tuple[IrStmt, ...]
    exit_code: int = 1
    cleanup_pads: tuple[IrCleanupPad, ...] = ()
    span: Span = Span()


IrStmtNode = (
    IrLet
    | IrAssign
    | IrIndexAssign
    | IrMultiAssign
    | IrIf
    | IrPipeIf
    | IrPipeWhile
    | IrWhenImplements
    | IrLoop
    | IrMatch
    | IrTry
    | IrPanic
    | IrConcurrent
    | IrParallel
    | IrSynchronized
    | IrUnsafe
    | IrBlock
    | IrReturn
    | IrMultiReturn
    | IrAssert
    | IrUnreachable
    | IrSnapshot
    | IrStacktrace
    | IrSuperInit
    | IrExprStmt
    | IrBreak
    | IrContinue
    | IrForeignStmt
    | IrDrop
    | IrSynchRelease
    | IrReportUncaught
)


# ═════════════════════════════════════════════════════════════════════════════
# DECLARATIONS — facts a side table could hold live HERE,
# on the decl nodes (the point of the IR — see facts.py header).
# ═════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class IrField:
    name: str
    type: ResolvedType
    ref_shape: RefShape = RefShape.NONE  # REFERENCE/MUTABLE REFERENCE field
    is_constant: bool = False
    constant_value: IrExpr | None = None
    is_internal: bool = False
    is_private: bool = False
    is_protected: bool = False  # PROTECTED (I.K.iii(b)): the
    # declaring class and its subclasses.
    # IDENTITY reports it, so it travels.
    is_strong_smr: bool = False  # SHARED MUTABLE REFERENCE, ARC-owning
    # (was _strong_smr_fields)
    is_derived: bool = False  # I.P.d — a computed field: skipped on
    # serialize, computed by RESTORE on
    # reconstruct. Never travels.
    is_foreign_bind: bool = False  # a `FOREIGN BIND CONSTANT` member of a
    # NAMESPACE (I.K.ii.d): its
    # value is the C macro of the same name,
    # so `constant_value` is None and
    # `symbol` is `_ev_fbc_<name>` — the
    # spelling the preprocessor leaves alone.
    symbol: str | None = None  # a FOREIGN BIND constant's `_ev_fbc_<name>`
    span: Span = Span()
    # An ALWAYS-PRESENT field (its type a member of the kernel's GROUP Text, I.E(e.i)):
    # the symbol of the no-argument INIT that builds the empty value an unassigned read
    # sees. Set exactly when the field is always present
    # (translate/REQUEST_derived_e6_always_present.md). PRODUCER: build_ir/stamp_symbols.
    empty_init: str | None = None


@dataclass(frozen=True)
class IrParam:
    name: str
    type: ResolvedType
    variadic: bool = False
    ref_shape: RefShape = RefShape.NONE
    owns: bool = False
    is_load: bool = False
    # THE BODY WRITES THIS PARAMETER, OR TAKES ITS ADDRESS — i.e. it needs storage
    # of its own. Two methods with one signature differ on exactly this
    # (`RETURN value &* 3` against `value = value &* 3  RETURN value`), and the
    # difference is in the body, where the declaration cannot see it. True when the
    # parameter is the destination of an `IrAssign` (bare name or the root of a
    # chain, any operator), an existing-name slot of an `IrMultiAssign`, or the
    # root of an `IrAddressOf` operand. An element store THROUGH the parameter
    # (`IrIndexAssign`) is not one: it writes what the parameter refers to and
    # leaves the parameter's own value alone. Always False on a bodiless signature
    # (`IrMethodSig`, a FOREIGN BIND) and on `extra_returns`, which are result
    # slots. Stamped by `build_ir/param_slots`, with `IrVarRef.reassigned` on each
    # read; INERT to the C++ emitter — the same kind of stamp as `owns`.
    reassigned: bool = False
    # THE PARAMETER RECEIVES A BORROW: a caller hands it a pointer to an object
    # that stays where it is, never the object itself or a copy. True for a
    # REFERENCE / MUTABLE REFERENCE over a class or interface (unless its value
    # shape is the owning handle), a value class, an array or a type parameter,
    # and for a plain non-owning class, interface or type-parameter parameter.
    # Stamped by `build_ir/normalize_arg_ops` from `evir/arg_ops.param_is_borrow_slot`,
    # which is also what it uses to decide each argument's ownership op; a backend
    # reads the fact rather than deducing it from its own lowering (the C++ side
    # used to string-match the lowered declaration for `*`).
    borrow_slot: bool = False


@dataclass(frozen=True)
class PipeInfo:
    """Pipe-return signature (was _pipe_returning_methods value). Needed to emit
    the tuple shape + the $=/$!/$# slot reads."""

    slot_types: tuple[ResolvedType, ...]
    ref_flags: tuple[bool, ...]
    status_idx: int


@dataclass(frozen=True)
class IrInit:
    params: tuple[IrParam, ...]
    body: tuple[IrStmt, ...]
    span: Span = Span()
    # THE PAD TABLE. One row per DISTINCT live
    # set, not per call — dedup on the set is what makes the count match clang's.
    # Produced by `drop_insertion`; the C++ backend never reads it, so golden
    # does not move.
    cleanup_pads: tuple[IrCleanupPad, ...] = ()
    # The method SYMBOL (constitution II.D(c)): owner, member, every parameter's
    # mode and type, every return slot — stamped by build_ir/stamp_symbols.
    symbol: str | None = None


@dataclass(frozen=True)
class IrMethod:
    name: str
    params: tuple[IrParam, ...]
    return_type: ResolvedType
    return_name: str
    body: tuple[IrStmt, ...]
    # multi/pipe return:
    extra_returns: tuple[IrParam, ...] = ()
    is_pipe_return: bool = False
    pipe_info: PipeInfo | None = None  # was _pipe_returning_methods
    ref_return_positions: tuple[bool, ...] = ()  # was _reference_returning_methods_positions
    # modifiers (were scattered emitter sets):
    is_final: bool = False
    is_abstract: bool = False
    is_auto: bool = False  # AUTO clone() — body compiler-synthesized
    is_override: bool = False
    is_base_virtual: bool = False  # a descendant overrides this concrete method →
    # emit `virtual` so the child's `override` is
    # legal C++ (base side of is_override). Mutually
    # exclusive with is_override at emit (an override
    # is already implicitly virtual).
    is_modify: bool = False  # mutates *this → non-const (was _mutating_methods)
    # Borrow-propagating ("mirror") accessor: a non-MODIFY method whose return is a
    # MUTABLE reference (the declared *ceiling*). The receiver's mutability is the
    # *floor*; result kind = min(ceiling, receiver). Emitted as TWO C++ forms
    # (`const T* f() const` + `T* f()`); selection is by receiver const-ness.
    is_mirror_accessor: bool = False
    is_internal: bool = False
    is_private: bool = False
    is_protected: bool = False  # PROTECTED (I.K.iii(b)) — travels in the
    # sidecar so IDENTITY(dep::T) reports it
    # The descriptor keywords as the author wrote them, in source order
    # (`MODIFY`, `OVERRIDE`, `AUTO`, …) — what IDENTITY(T).methods[i].descriptors
    # reports. The flags above carry the semantics; this carries the order.
    descriptors: tuple[str, ...] = ()
    type_params: tuple[str, ...] = ()  # PRIMITIVE-block method-level generics
    # The method SYMBOL (constitution II.D(c)): owner, member, every parameter's
    # mode and type, every return slot — stamped by build_ir/stamp_symbols.
    symbol: str | None = None
    # A template instance's method no reachable code in this image
    # calls (`evir/instance_reach.py`). The DECLARATION stays — an instance's
    # header is shared across images under one guard — only the weak body goes.
    body_pruned: bool = False
    span: Span = Span()
    # THE PAD TABLE. One row per DISTINCT live
    # set, not per call — dedup on the set is what makes the count match clang's.
    # Produced by `drop_insertion`; the C++ backend never reads it, so golden
    # does not move.
    cleanup_pads: tuple[IrCleanupPad, ...] = ()


@dataclass(frozen=True)
class IrClass:
    id: TypeId
    fields: tuple[IrField, ...]
    init: IrInit | None
    extra_inits: tuple[IrInit, ...]
    methods: tuple[IrMethod, ...]
    cleanup: tuple[IrStmt, ...] = ()  # → ~Class() body
    # The CLEANUP body's pad table. The design names "IrMethod / IrInit / IrCleanup";
    # there is no `IrCleanup` node — the cleanup body is the tuple above — so its pads
    # hang here. Produced and stripped exactly as IrMethod's.
    cleanup_pads: tuple[IrCleanupPad, ...] = ()
    nested_types: tuple[IrEnum | IrStruct, ...] = ()  # PRIVATE nested decls
    # (rendered in a leading private: section)
    extends: TypeId | None = None
    implements: tuple[TypeId, ...] = ()
    # THE SAME EDGES, STRUCTURED — `ResolvedType` carries `decl` (a TypeId, module
    # attached) AND `args`, which `TypeId` has nowhere to put. Measured on the staged
    # corpus: of 141 IMPLEMENTS edges, 36 are PARAMETERIZED and arrive as C++-SPELLED
    # STRINGS with `module=None` — `'ObjectIterator<Row>'` — because the writer had no
    # field for the arguments and rendered them into the name.
    #
    # WHY IT MATTERS, measured rather than assumed: six base names have instantiations
    # whose implementer sets DIFFER, and two of them are disjoint —
    # `ValueIterator<binary>` is ByteBufferIterator, `ValueIterator<char32>` is
    # StringIterator. A catalog keyed on the base name answers both with both. And the
    # spellings cannot substitute: they conflate `Hasher<String>` (an instantiation)
    # with `Hasher<K>` (an unsubstituted declaration), so dense ids over them would
    # number a declaration as though it were an instantiation.
    #
    # `None` MEANS NOT COMPUTED, `()` means computed and empty — the AnalysisFacts
    # rule from 2d, and it applies for the same reason: a consumer must be able to
    # tell "this class implements nothing" from "nobody filled this in", or it reads
    # silence as an answer. PRODUCER: `build_ir/builder._resolve_edges`. `implements`
    # above stays the live field — it is what `.headers` and emit read — and this
    # is the addressable form beside it.
    implements_resolved: tuple[ResolvedType, ...] | None = None
    # The EXTENDS edge, STRUCTURED the same way: `extends` above is minted
    # from the fused spelling, so `OrderedArray[T] EXTENDS Array[T]` reaches it as
    # `TypeId("Array<T>", module=None)`. A TUPLE of zero or one entries rather than
    # `ResolvedType | None`, because `None` is already taken — it means NOT
    # COMPUTED, and "no parent" is `()` — and so a consumer reads a class's parents
    # exactly as it reads an interface's. PRODUCER: `builder._resolve_edges`.
    extends_resolved: tuple[ResolvedType, ...] | None = None
    type_params: tuple[str, ...] = ()
    # nominal-property flags (were the emitter __init__ sets, now on the node):
    is_abstract: bool = False
    is_final: bool = False
    is_singleton: bool = False
    is_shared: bool = False
    is_hidden: bool = False
    is_value_class: bool = False
    # A PRIMITIVE's backing class (`PRIMITIVE NativeArray[T]`, `Opaque`, `Number`):
    # with a CLEANUP it owns what it holds, so it is moved, never byte-copied, and
    # copied only through its own `clone()`.
    is_primitive: bool = False
    is_internal: bool = False
    # ── PROVENANCE — set by the monomorphizer, None on an authored class.
    # `template_id` makes an instantiation SELF-IDENTIFYING, which is undecidable
    # today, and is the mangler's module segment: the provenance gates force
    # `TypeId.module` to the CONSUMING module while symbol coalescing forces the
    # symbol's module segment to the template's HOME. This field keeps them apart.
    # `instantiated_from` is the `at=` for a diagnostic and the dedup key, and it
    # records WHY the instantiation exists — which a consumer would otherwise have
    # to recompute.
    template_id: TypeId | None = None
    instantiated_from: Span | None = None
    # A generic (type_params) STRUCT/VALUE CLASS whose TEMPLATE qualifier forces
    # every type param blittable (every instantiation is blittable) → the emitter
    # gives it an unconditional `ev_is_blittable<G<T…>>` partial specialization
    # so `G<blittable…>[]` selects _ValueArray. False for non-generic (they use
    # the plain per-name trait) and for non-BLITTABLE-qualified generics.
    all_type_params_blittable: bool = False
    span: Span = Span()
    # ── the facts a backend reads instead of composing ──
    # `symbol`: the class's type symbol (`ENVZN:String`, `ENVZN:Array[ENVZN:String]`),
    # the `type-symbol` every member symbol begins with. `drop_symbol`: its teardown,
    # `<symbol>._drop(void)->(void)` (II.D(c)), on a heap CLASS and on a VALUE_CLASS
    # holding an owning field; None on a value class of scalars.
    # `type_hash`: FNV-1a 64 of `module:Class`, the EvType descriptor's `name_hash`,
    # on every class — the value every catch clause tests.
    # `backs`: the primitive this kernel value class backs (`Number` → "number").
    symbol: str | None = None
    drop_symbol: str | None = None
    type_hash: int | None = None
    backs: str | None = None
    # `cleanup_symbol`: this class's own CLEANUP body as a function on `self`,
    # `<symbol>._cleanup(void)->(void)`, set exactly when `cleanup` is non-empty.
    # `cleanup_chain`: the `cleanup_symbol` of every class of the EXTENDS chain that
    # declares one, most-derived first: the order teardown runs them on the one flat
    # object; () when none does (translate/REQUEST_derived_e1_cleanup_symbol.md).
    # PRODUCER: `build_ir/stamp_symbols._type_facts`.
    cleanup_symbol: str | None = None
    cleanup_chain: tuple[str, ...] = ()
    # `lens_closure`: every interface this class has TRANSITIVELY — its own
    # IMPLEMENTS, every EXTENDS ancestor's, and every such interface's parent
    # interfaces — once each (keyed by type symbol), declaration order, depth-first.
    # The EvType descriptor's lens list. `None` = NOT
    # COMPUTED, `()` = none. PRODUCER: `build_ir/stamp_symbols._lens_closure`.
    lens_closure: tuple[ResolvedType, ...] | None = None
    # The class as IDENTITY names it, short and qualified (`Array[String]`,
    # `ENVZN::Array[ENVZN::String]`) — the EvType descriptor's display names, read
    # by the runtime tier of IDENTITY. PRODUCER: `stamp_symbols`.
    display_name: str | None = None
    display_fullname: str | None = None
    # The class's own `IDENTITY(<Class>)` static, which its descriptor points at.
    # None on a value class and on a template's declaration.
    identity: "IrStaticValue | None" = None


@dataclass(frozen=True)
class IrNamespace:
    """A NAMESPACE — its own EvIR construct, NOT an IrClass with a flag. A
    namespace has different characteristics from a class: no instance, no
    inheritance, no INIT/CLEANUP, no mutable state — only free `inline`
    functions and CONSTANT data. Lowers to a C++ `namespace Name { … }`; a
    `Name.method(...)` call lowers to `Name::method(...)`."""

    id: TypeId
    methods: tuple[IrMethod, ...]
    constants: tuple[IrField, ...] = ()  # CONSTANT fields/arrays (scalars, String, tables)
    nested_types: tuple[IrEnum | IrStruct, ...] = ()  # PRIVATE nested decls (e.g. UTFCodec)
    span: Span = Span()


@dataclass(frozen=True)
class IrMethodSig:
    name: str
    params: tuple[IrParam, ...]
    return_type: ResolvedType
    return_name: str
    extra_returns: tuple[IrParam, ...] = ()
    is_pipe_return: bool = False
    # The method SYMBOL (constitution II.D(c)): owner, member, every parameter's
    # mode and type, every return slot — stamped by build_ir/stamp_symbols.
    symbol: str | None = None
    is_modify: bool = False
    # A non-MODIFY method returning a MUTABLE REFERENCE is a borrow-propagating
    # ("mirror") accessor — emitted as two pure-virtual forms so each concrete
    # override (const + mutable) has a matching vtable slot. Parallels IrMethod.
    is_mirror_accessor: bool = False


@dataclass(frozen=True)
class IrInterface:
    id: TypeId
    methods: tuple[IrMethodSig, ...]
    # PARENT INTERFACES — a tuple (I.K.ii(a) admits one or
    # more). A tuple rather than a list because IrInterface is frozen: the
    # sidecar codec hashes these nodes, and a mutable field would make the
    # hash a lie. Empty tuple = no parent, replacing the old `None`.
    extends: tuple[TypeId, ...] = ()
    # THE SAME PARENTS, STRUCTURED — `ResolvedType` carries the module and
    # the arguments that `extends` fuses into a name (`Iterator<T>`, module=None).
    # `None` = NOT COMPUTED, `()` = no parents; the `IrClass.implements_resolved`
    # rule. PRODUCER: `builder._resolve_edges`.
    extends_resolved: tuple[ResolvedType, ...] | None = None
    type_params: tuple[str, ...] = ()
    span: Span = Span()
    # PROVENANCE: an interface instance (`Equatable[Box[int32]]`) is
    # self-identifying exactly as a class instance is — see `IrClass.template_id`.
    # None on an authored interface.
    template_id: TypeId | None = None
    instantiated_from: Span | None = None
    # As on IrClass: the type symbol, the EvType descriptor's FNV-1a 64
    # `name_hash`, and every parent interface transitively (the descriptor's lens
    # list; an interface's `parent` is NULL). PRODUCER: `build_ir/stamp_symbols`.
    symbol: str | None = None
    type_hash: int | None = None
    lens_closure: tuple[ResolvedType, ...] | None = None
    display_name: str | None = None
    display_fullname: str | None = None


@dataclass(frozen=True)
class IrStruct:
    id: TypeId
    fields: tuple[IrField, ...]
    type_params: tuple[str, ...] = ()
    is_boundary_pod: bool = False
    nested_types: tuple[IrEnum | IrGroup, ...] = ()  # nested IrGroup/IrEnum
    # See IrClass.all_type_params_blittable — a generic STRUCT whose TEMPLATE
    # qualifier forces every type param blittable gets the unconditional
    # ev_is_blittable partial specialization.
    all_type_params_blittable: bool = False
    span: Span = Span()
    # As on IrClass: the type symbol, and the teardown of a STRUCT holding an owning
    # field (None when its fields are all values).
    symbol: str | None = None
    drop_symbol: str | None = None


@dataclass(frozen=True)
class IrUnion:
    # The number/complex substrate: a kernel-internal storage construct that
    # lowers to a C++ `union` — exactly one typed arm live at a time, no own
    # discriminant (the enclosing value-class owns the tag). POD arms only.
    id: TypeId
    fields: tuple[IrField, ...]
    type_params: tuple[str, ...] = ()
    span: Span = Span()


@dataclass(frozen=True)
class IrEnum:
    id: TypeId
    cases: tuple[str, ...]
    values: tuple[int, ...] = ()  # per-case int value (raw_values; always
    # populated — explicit or auto-incremented)
    span: Span = Span()
    # The signed integer the enum is backed by — the narrowest of int8/int16/
    # int32/int64 holding every value (`primitives.enum_backing`, I.K.viii(b)).
    # `.value` has this type; the C++ is `enum class E : <backing>_t`.
    backing: str = ""


@dataclass(frozen=True)
class IrGroup:
    id: TypeId
    members: tuple[TypeId, ...]
    member_types: tuple[ResolvedType, ...] = ()  # resolved ResolvedType per member (emit)
    span: Span = Span()


@dataclass(frozen=True)
class IrConversionOp:
    kind: str  # "AS" | "INTO"
    from_param: IrParam
    return_type: ResolvedType
    return_name: str
    body: tuple[IrStmt, ...]
    is_pipe_return: bool = False
    extra_returns: tuple[IrParam, ...] = ()  # pipe/multi slots (e.g. `| STATUS status`)
    span: Span = Span()
    # THE PAD TABLE for this operator's body. A
    # conversion body can hold an owning local and can panic (every checked op can),
    # so it owes pads like any method body.
    cleanup_pads: tuple[IrCleanupPad, ...] = ()
    # The name its callers call it by — the triple every IrConvert carries
    # (`conv_fn` / `conv_ns` / `conv_module`), from the same producer
    # (`facts_build._conv_fn_name`), so a definition and its calls cannot
    # disagree.
    fn: str = ""  # `_cv_into__float64__String`
    ns: str = ""  # the CONVERSIONS host, `FloatConverter`
    module: str = ""  # the declaring module, `ENVZN`


@dataclass(frozen=True)
class IrConversions:
    """A CONVERSIONS host — the vehicle that wires up `a INTO int32` / `b AS binary`.

    DISTINCT from IrNamespace on purpose: a NAMESPACE is any collection of
    related functions; CONVERSIONS is the specific one the compiler resolves type
    changes through. They must not merge. But INSIDE the compiler a conversions host
    is treated exactly like a namespace — which the AST already does
    (`decl_toplevel.py`: "A CONVERSIONS host IS a NAMESPACE… the SAME ClassDecl
    shape", `class_kind=NAMESPACE`; `ast_nodes.py`: "One construct, one node").

    The EvIR missed that fix and left this host with a bare `name: str` while every
    other carries `id: TypeId`. The cost was measurable: `build_module_ir_cfgs` keys
    its cache `{(class_id, method_name)}` on a TypeId, which is exactly why it walks
    `module.classes` and nothing else — 199 conversion bodies were structurally
    UNKEYABLE, against 260 namespace bodies that were merely unwired.

    `name` stays: it is the AST-faithful spelling three emit sites read, and it is
    redundant with `id.name` by design rather than by accident."""

    id: TypeId
    name: str
    operators: tuple[IrConversionOp, ...]
    helpers: tuple[IrMethod, ...] = ()
    # CONSTANT fields (I.D.viii.d): a host may name its limits once instead of
    # spelling a literal in every operator body. Same shape as
    # `IrNamespace.constants`, emitted through the same constant-field path.
    constants: tuple[IrField, ...] = ()
    span: Span = Span()


@dataclass(frozen=True)
class IrForeignBind:
    name: str
    params: tuple[IrParam, ...]
    return_type: ResolvedType
    return_name: str
    extra_returns: tuple[IrParam, ...] = ()
    sets_errno_sentinel: IrExpr | None = None
    owned_return: str | None = None
    # DEAD-CANDIDATE 2026-12-12 — always None: a Dictionary return is built in ordinary
    # EvIR (I.N(h.xi)). Kept declared until the deletion commit so the schema is unchanged.
    marshal_impl: ResolvedType | None = None
    # The C prototype the analyzer checked the binding against (the module's
    # `c-catalog.json`): one C type per parameter, and the C return type. Empty /
    # None in single-file mode, which has no catalog.
    c_params: tuple[str, ...] = ()
    c_return: str | None = None
    # Decided once from the binding (`common/foreign_bounds.classify`): the
    # checked 1-D array arguments, and whether the binding's `count` return sets the
    # length of its one LOAD array after the call (translate load_fill_count, option C).
    bounds: tuple[ForeignArrayBound, ...] = ()
    fill_from_count: bool = False
    type_params: tuple[str, ...] = ()  # a generic bind, `ev_arr_reserve[T]`
    facts: tuple[ForeignFact, ...] = ()  # its compiler-filled parameters
    returns_ref: RefShape = RefShape.NONE  # `RETURNS [MUTABLE] REFERENCE T`
    span: Span = Span()


@dataclass(frozen=True)
class IrForeignConstant:
    name: str
    type: ResolvedType
    span: Span = Span()


@dataclass(frozen=True)
class IrForeignTypeBind:
    id: TypeId
    concrete: bool
    cpp_pointee: str | None = None
    fields: tuple[IrField, ...] = ()
    span: Span = Span()
