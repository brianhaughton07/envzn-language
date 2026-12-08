# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/shape_queries.py — the ONE home for the node-shape predicates.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# These six queries answer "what REPRESENTATION SHAPE does this IR node have?" —
# the questions build_ir's normalization passes, the verify walk, and the emitter
# all had to ask, and each had answered with its own copy. Five copies of five
# predicates drifted apart exactly where a shape bug hides (`index_methods` had
# already diverged: build_ir indexed interfaces + deps, verify did not), so they
# live here once and are imported, never replicated.
#
# NOT legality decisions — every one is a pure structural QUERY over already-built,
# already-validated EvIR. The phase separation is intact: the emitter may consult
# these to pick a lowering; it still cannot reject a program.
#
# HOME: `evir/` because all three consumers may import it — `cxx_emit → evir` and
# `verify → evir` are established edges, `build_ir → evir` is intra-package, and
# the forbidden `evir ↛ cxx_emit` / `build_ir ↛ verify` edges are sidestepped
# entirely. Imports only `evir.nodes` + `evir.resolved_type` (both leaves);
# `TypeUniverse` / `IrModule` are TYPE_CHECKING-only, so no cycle in any direction.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.evir import nodes as ir
from compiler.common.arg_op_effects import ArgOpEffect, arg_op_effect
from compiler.common.instance_names import instance_template, looks_like_instance
from compiler.common import primitives
from compiler.common.resolved_type import TypeKind

if TYPE_CHECKING:
    from compiler.common.type_universe import TypeUniverse

# A class-shaped type kind. Both spellings of the tuple that existed before this
# leaf held the same three kinds; one set now.
_CLASS_KINDS = (TypeKind.CLASS, TypeKind.VALUE_CLASS, TypeKind.INTERFACE)

# The kinds that lower to an OWNING HANDLE (`_ev_unique<T>` / `_ev_shared<T>`),
# and so have a scope-exit teardown. Deliberately NOT `_CLASS_KINDS`: a
# VALUE_CLASS is stored inline and owns no handle, so a drop for one would be a
# second owner. `cxx_emit/type_lowering.py:196-197` routes exactly this pair
# through `_owning_handle` — INTERFACE is not a separate case, it IS a heap class.
_HEAP_CLASS_KINDS = (TypeKind.CLASS, TypeKind.INTERFACE)

# An ARRAY owns a heap block too, and owes the same scope-exit teardown.
#
# It did not, until 2026-08-26, and the reason it did not is the reason it had to
# change. Under C++ a `T[]` local is a `_ValueArray` VALUE whose destructor frees
# the buffer, so no marker was needed and none was missed. Under LLVM there are no
# destructors: the backend owes an `ev_arr_free` at every scope exit, and with no
# `IrDrop` there is no site to attach it to — the frame simply leaks.
#
# The earlier reasoning against this ("the EvArray value owns its buffer and tears
# it down itself, so a marker here would be a SECOND owner") was about C++, where
# the marker is stripped before emit and can never reach a destructor. Moot rather
# than wrong, and it stopped being either the moment a second backend existed.
#
# Exactly the argument that pulled INTERFACE in, one kind further along: the
# question is "does this lower to something owning a heap block", and a 32-byte
# descriptor with a `data` pointer does.
#
# SSO_ARRAY is deliberately absent — the kind is dead (SSO left the language
# 2026-08-22) and admitting it would imply a shape that can no longer be built.
# Every built-in array storage shape — the receivers whose methods are the
# hand-written substrate surface of I.J.i(e).
_BUILTIN_ARRAY_KINDS = tuple(
    k
    for k in (
        TypeKind.ARRAY,
        TypeKind.FIXED_ARRAY,
        getattr(TypeKind, "SSO_ARRAY", None),
        TypeKind.NDARRAY,
        TypeKind.FIXED_NDARRAY,
    )
    if k is not None
)

_OWNING_ARRAY_KINDS = (
    TypeKind.ARRAY,
    TypeKind.FIXED_ARRAY,
    TypeKind.NDARRAY,
    TypeKind.FIXED_NDARRAY,
)


def _peel_reference(e):
    """Does:    gives the receiver type of an IrIndex, with a REFERENCE receiver peeled to its
             referent — the shared prologue of the two subscript predicates below.
    When:    is_array_subscript and is_mirror_ref_index.
    Expects: e: an IrIndex.
    Returns: the receiver's ResolvedType, or its `inner` when it is a REFERENCE; None when the
             receiver has no type.
    Mutates: nothing.
    Fails:   answers None for an untyped receiver.
    Errors:  none of its own; AttributeError when `e` has no `obj`.
    """
    ot = getattr(e.obj, "type", None)
    if ot is not None and ot.kind is TypeKind.REFERENCE:
        ot = ot.inner
    return ot


def is_array_subscript(e) -> bool:
    """Does:    tests whether `e` is an Array-wrapper subscript `arr[i]` — the form `_e_IrIndex`
             lowers to the pipe-XOR `arr->subscript(i)` (_EvTuple), NOT a value-array `[i]` or a
             String/ByteBuffer `__op_index__` (which return the element directly).
    When:    is_value_subscript; build_ir's normalize_receivers, normalize_reference_sources and
             normalize_arg_ops; evir/arg_ops; the emitter's call_args, expr_ref and stmt_assign.
    Expects: e: any IR expression.
    Returns: True for an IrIndex whose receiver (a REFERENCE-to-array peeled, matching
             `_e_IrIndex`'s routing) is a bare CLASS or INTERFACE that is `Array` or EXTENDS it;
             False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if not isinstance(e, ir.IrIndex):
        return False
    ot = _peel_reference(e)
    return (
        ot is not None
        and not ot.is_wrapper
        and ot.decl is not None
        and ot.kind in (TypeKind.CLASS, TypeKind.INTERFACE)
        and _is_array_wrapper_class(ot.decl.name)
    )


def is_value_subscript(e) -> bool:
    """Does:    tests whether `e` is an Array-wrapper subscript in VALUE position (gh #487).
    When:    cxx_emit/emitter/expr_index_create, choosing the subscript's lowering.
    Expects: e: any IR expression.
    Returns: True when is_array_subscript holds and the node is not marked `pipe`; False
             otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    It lowers to the panicking `operator []`, which yields the element pointer
    directly — there is no `subscript()` tuple to take a slot of.
    `is_array_subscript` stays true for it, because every consumer that asks
    wants the element by reference either way.
    """
    return is_array_subscript(e) and not getattr(e, "pipe", False)


# A template instance's NAME is not its template's: build_ir sees the symbol
# (`ENVZN:Array[epm:JsonValue]`), the emitter the §9.1 identifier
# (`_EV_IM5ENVZN5Array…`). Class-shape tests asked of the kernel hierarchy by name
# resolve an instance to its template here first. Filled where instances become
# known — build_ir (from `template_id`) and the emitter's rename (#76 Phase 6).
_INSTANCE_TEMPLATES: dict[str, str] = {}


def record_instance_templates(mapping: dict) -> None:
    """Does:    records which template each template instance instantiates, for the class-shape
             tests asked by name.
    When:    build_ir/driver (from `template_id`) and cxx_emit/instances (the emitter's rename),
             as instances become known (#76 Phase 6).
    Expects: mapping: `{instance name: bare template name}`.
    Returns: nothing.
    Mutates: _INSTANCE_TEMPLATES, the process-wide table: each entry added or replaced.
    Fails:   never.
    Errors:  never.
    """
    _INSTANCE_TEMPLATES.update(mapping)


# …and its template ARGUMENTS (the declaration's `template_args`, AST TypeRefs):
# an instance's ResolvedType carries no `args` — they are in its name — so a
# shape asked "Array of WHAT" reads them here (codec synthesis, #76 Phase 6).
_INSTANCE_ARGS: dict[str, tuple] = {}


def record_instance_args(mapping: dict) -> None:
    """Does:    records the template arguments each template instance was built with.
    When:    build_ir/driver, as instances become known (codec synthesis, #76 Phase 6).
    Expects: mapping: `{instance name: template_args}`, the declaration's AST TypeRefs.
    Returns: nothing.
    Mutates: _INSTANCE_ARGS, the process-wide table: each entry added or replaced.
    Fails:   never.
    Errors:  never.
    """
    _INSTANCE_ARGS.update(mapping)


def template_args_of(name: str) -> tuple:
    """Does:    gives the template arguments an instance was instantiated with.
    When:    build_ir/codec_synthesis, asking "Array of WHAT" of an instance whose ResolvedType
             carries no `args`.
    Expects: name: a type name.
    Returns: the recorded template arguments; () when `name` is no recorded instance.
    Mutates: nothing.
    Fails:   answers () for an unknown name.
    Errors:  never.
    """
    return _INSTANCE_ARGS.get(name, ())


def template_name_of(name: str) -> str:
    """Does:    gives the template an instance name instantiates.
    When:    _is_array_wrapper_class and is_mirror_ref_index; build_ir/codec_synthesis; the
             emitter's instances, expr_index_create and expr_operator.
    Expects: name: a type name.
    Returns: the recorded bare template name; `name` itself when it is no recorded instance.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _INSTANCE_TEMPLATES.get(name, name)


def _is_array_wrapper_class(name: str) -> bool:
    """Does:    tests whether a class is `Array` OR anything that EXTENDS it (2026-09-16), an
             instance read as its template.
    When:    is_array_subscript; cxx_emit/emitter/expr_index_create.
    Expects: name: a class name, or an instance name.
    Returns: True for `Array` and for every active descendant of it in the kernel's hierarchy;
             False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The test was `name == "Array"`, which is a statement about one class rather
    than about the SHAPE the predicate exists to detect. `Array`'s subscript is a
    bounds-checked pipe-XOR `(REFERENCE T | STATUS)`, and every subclass inherits
    exactly that — so `OrderedArray[int32]` needed the identical lowering and got
    the value-array one instead, emitting `scores[2]` against an
    `_ev_unique<OrderedArray<int32_t>>` that has no `operator[]`.
    Invisible until a subclass of Array was actually subscripted.

    Asked of the kernel's own hierarchy rather than hard-coded, so a future
    subclass needs no edit here; `descendants_of` is transitive.
    """
    name = template_name_of(name)
    if name == "Array":
        return True
    from compiler.common.kernel_inventory import active_descendants_of

    return name in active_descendants_of("Array")


def is_mirror_ref_index(e, u: "TypeUniverse") -> bool:
    """Does:    tests whether `e` is a USER mirror-accessor subscript (Bug #299/#300) — `vec[i]`
             where the class's `operator [](i) RETURNS MUTABLE REFERENCE T` lowers to a raw `T*`,
             which a VALUE use (comparison, formatting, …) must dereference.
    When:    build_ir's normalize_reference_sources and normalize_value_derefs;
             cxx_emit/emitter/call_args.
    Expects: e: any IR expression. u: the TypeUniverse, to look up the receiver's class.
    Returns: True when `e` is an IrIndex whose receiver class (a REFERENCE peeled) has an index
             operator flagged `op_index_ref`; False otherwise, and always False for the kernel
             `Array` or an instance of it.
    Mutates: nothing.
    Fails:   answers False for a receiver with no type, no declaration, or no class in the
             universe.
    Errors:  never.

    Keyed off the CLASS's `op_index_ref` flag, not the subscript's resolved type:
    a generic instantiation (`Vec[int64]`) strips the REFERENCE wrapper off the
    IrIndex type (it comes through as the bare element PRIMITIVE), so the type
    alone can't tell a mirror accessor from a plain value subscript (Bug #300).
    Kernel `Array[i]` is EXCLUDED — its bounds-checked `subscript()` is a pipe-XOR
    `(REFERENCE T | STATUS)` whose extraction/deref happens at the pipe site.
    """
    if not isinstance(e, ir.IrIndex):
        return False
    ot = _peel_reference(e)
    # An `Array` INSTANCE is the kernel Array too (#76: `cl[0]` on `Array[binary]`
    # was taken for a mirror accessor and dereferenced as a pointer).
    if ot is None or ot.decl is None or template_name_of(ot.decl.name) == "Array":
        return False
    ci = u.class_of(ot.decl.name)
    return bool(ci is not None and ci.has_op_index and getattr(ci, "op_index_ref", False))


def is_class_shaped(rt) -> bool:
    """Does:    tests for a bare (non-wrapper) class / interface / value-class type — the 'universal
             class-shaped-return' rule.
    When:    build_ir's coerce_pass and normalize_value_derefs; the emitter's call_core,
             decl_method and dispatch.
    Expects: rt: a ResolvedType, or None.
    Returns: True for a non-wrapper CLASS, VALUE_CLASS or INTERFACE that is not an array backing
             (is_array_backing); False otherwise, including None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    These lower the method return type to `T*` (raw pointer, covariant) and the
    RETURN statement to `.release()`; call sites re-wrap into the owning handle.
    """
    return (
        rt is not None
        and not rt.is_wrapper
        and rt.kind in _CLASS_KINDS
        and not is_array_backing(rt)
    )


def is_array_backing(rt) -> bool:
    """Does:    tests for an instance of `NativeArray[T]` / `NativeNdArray[T]`: a by-value move-only
             value class, returned and passed BY VALUE like the primitive it backs (§19).
    When:    is_class_shaped; cxx_emit/emitter/call_core.
    Expects: rt: a ResolvedType, or None.
    Returns: True for a VALUE_CLASS whose symbol (`ENVZN:NativeArray[...]`), or else its
             declaration's name, names an ENVZN template in `primitives.ARRAY_BACKING_CLASSES`;
             False otherwise.
    Mutates: nothing.
    Fails:   answers False for None, another kind, or a name that is no template instance.
    Errors:  never.
    """
    if rt is None or rt.kind is not TypeKind.VALUE_CLASS:
        return False
    decl = getattr(rt, "decl", None)
    for name in (getattr(rt, "symbol", None), decl.name if decl is not None else None):
        found = instance_template(name or "")
        if found is not None:
            return found[0] == "ENVZN" and found[1] in primitives.ARRAY_BACKING_CLASSES
    return False


def has_class_operand(n) -> bool:
    """Does:    tests whether either operand of an IrBinary has a class shape — the case with no
             bare-infix C++ lowering (`* == !=` on a class raise; class `+`/`-` are desugared to
             operator-method IrCalls upstream and never reach the emitter).
    When:    build_ir's lower_expr and normalize_value_derefs; cxx_emit's node_lowering and
             emitter/expr_operator.
    Expects: n: an IrBinary.
    Returns: True when the left or right operand's type is a CLASS, VALUE_CLASS or INTERFACE;
             False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; AttributeError when `n` has no `left` / `right`.
    """
    for side in (n.left, n.right):
        t = getattr(side, "type", None)
        if t is not None and t.kind in _CLASS_KINDS:
            return True
    return False


def index_methods(modules) -> dict:
    """Does:    indexes the declared members of `modules` by `(owner_name, method_name)`, for
             resolving a call's callee back to its declared IrParams.
    When:    build_ir's coerce_pass, drop_insertion, normalize_arg_ops, normalize_constant_reads,
             normalize_shapes and normalize_value_derefs; verify's ref_lifecycle and shape_flow.
    Expects: modules: IrModules, root FIRST then deps, so a same-name/same-signature collision
             (rare) prefers root's method. A single-module caller passes `(root,)`; the extra
             interface + dep keys are inert for it, since lookup is by (owner, method) and an
             unresolvable callee already returns None.
    Returns: a dict: `(owner, method) -> [IrMethod, …]` for every class, interface and namespace
             method and every CONVERSIONS helper; `(class, "<init>") -> [INIT, extra INITs…]`
             (for CREATE edges); `("<struct>", name) -> [IrStruct]`; and `("<parents>", owner) ->
             [parent names]` for EXTENDS / IMPLEMENTS edges.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; AttributeError for a module without `classes`.
    """
    idx: dict = {}
    for mod in modules:
        for st in getattr(mod, "structs", ()) or ():
            sid = getattr(st, "id", None)
            if sid is not None:
                idx.setdefault(("<struct>", sid.name), [st])
        for c in mod.classes:
            nm = c.id.name
            for m in c.methods:
                idx.setdefault((nm, m.name), []).append(m)
            for ini in ((c.init,) if c.init is not None else ()) + tuple(c.extra_inits or ()):
                idx.setdefault((nm, "<init>"), []).append(ini)
            ext = getattr(c, "extends", None)
            _note_parents(idx, nm, (ext,) if ext is not None else ())
            _note_parents(idx, nm, getattr(c, "implements", ()) or ())
        # Interface methods too (mirrors the emitter's shell.py index, Bug #205): a
        # call on an interface-typed receiver resolves the abstract method's params.
        for i in getattr(mod, "interfaces", ()) or ():
            for m in i.methods:
                idx.setdefault((i.id.name, m.name), []).append(m)
            _note_parents(idx, i.id.name, getattr(i, "extends", ()) or ())
        for ns in getattr(mod, "namespaces", ()) or ():
            for m in ns.methods:
                idx.setdefault((ns.id.name, m.name), []).append(m)
        # CONVERSIONS-host HELPERS too (2026-08-24). A `CONVERSIONS` block may
        # declare private helpers beside its operators, and this index is what
        # `normalize_arg_ops` resolves a callee against — an unresolved callee
        # gets NO stamped `arg_ops`, so the emitter re-derives the ownership op
        # per arg and `EV_FALLBACK argop` climbs. The emitter's own index
        # (cxx_emit/emitter/shell.py) had the identical omission and produced a
        # hard clang error; this half is quieter, which is exactly why the
        # fallback census exists to see it.
        for cv in getattr(mod, "conversions", ()) or ():
            for m in getattr(cv, "helpers", ()) or ():
                idx.setdefault((cv.name, m.name), []).append(m)
    return idx


def _move_votes(cands, nargs):
    """Does:    finds the argument positions on which every ARITY-MATCHING candidate agrees about
             `owns`.
    When:    _init_votes, for a CREATE's INIT overloads.
    Expects: cands: candidate methods or INITs with `params`. nargs: the call's argument count.
    Returns: `{index: owns}` for each position with a consensus; positions with none are absent;
             {} when no candidate matches the arity. A variadic last parameter answers for every
             position past it.
    Mutates: nothing.
    Fails:   answers {} when no candidate can be this call.
    Errors:  never.

    The fallback for an overload set that exact-type resolution could not
    pick from. `resolve_params` matches by param TYPES and returns None on any miss —
    `DynamicString.append` has many overloads — and None then reads as "possibly
    moved", which silently eats the caller's drop. But the ownership question is
    coarser than the overload question: if every candidate that COULD be this call
    agrees the argument is borrowed, the answer is borrowed regardless of which
    one it is.

    Arity-filtered first, because an overload that cannot be this call must not
    vote: `String` declares `INIT()` beside `INIT(char32[] origin)`, and letting
    the empty one vote drags every verdict to no-consensus.
    """
    plists = [tuple(getattr(c, "params", ()) or ()) for c in cands]
    plists = [
        pl for pl in plists if len(pl) == nargs or (pl and getattr(pl[-1], "variadic", False))
    ]
    if not plists:
        return {}
    out: dict = {}
    for i in range(nargs):
        votes = set()
        for pl in plists:
            p = pl[i] if i < len(pl) else pl[-1]
            votes.add(bool(getattr(p, "owns", False)))
        if len(votes) == 1:
            out[i] = votes.pop()
    return out


def _init_votes(cands, args) -> dict:
    """Does:    decides `owns` for each of a CREATE's arguments over its class's INITs.
    When:    arg_moved_names ("was this local moved out?") and arg_borrowed ("is this temporary
             still ours?") — one function because both ask it.
    Expects: cands: the class's INITs. args: the CREATE's arguments.
    Returns: `{index: owns}`: the positions every arity-matching INIT agrees on, or — when there
             are several candidates and exactly one same-arity overload matches every ARGUMENT
             TYPE (the same match `resolve_init_params` gives `normalize_arg_ops`) — that
             overload's `owns` at every position. A position with no verdict is absent.
    Mutates: nothing.
    Fails:   answers {} when no INIT matches the arity.
    Errors:  never.
    """
    votes = _move_votes(cands, len(args))
    if len(cands) > 1:
        exact = [m for m in cands if len(m.params) == len(args)]
        argt = [getattr(_peel_coerce_ir(a), "type", None) for a in args]
        match = [
            m
            for m in exact
            if all(_same_type(getattr(pp, "type", None), at) for pp, at in zip(m.params, argt))
        ]
        if len(match) == 1:
            votes = {i: bool(getattr(pp, "owns", False)) for i, pp in enumerate(match[0].params)}
    return votes


def _peel_coerce_ir(e):
    """Does:    strips IrCoerce wrappers off an argument — the overload question is about the
             argument's SOURCE type, which is what the emitter's `_peel_coerce` also reads.
    When:    _init_votes and resolve_init_params.
    Expects: e: an IR expression.
    Returns: the innermost non-IrCoerce expression; `e` itself when it is no IrCoerce.
    Mutates: nothing.
    Fails:   stops at an IrCoerce with no `value`.
    Errors:  never.
    """
    while type(e).__name__ == "IrCoerce" and getattr(e, "value", None) is not None:
        e = e.value
    return e


def _unref(t):
    """Does:    peels REFERENCE wrappers off a type.
    When:    _same_type, before it compares two types.
    Expects: t: a ResolvedType, or None.
    Returns: the first type that is not a REFERENCE with an `inner`; None for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    A bare class PARAM is REFERENCE-wrapped in the IR (the borrow ABI), and a
    REFERENCE wrapper carries no `decl` of its own — the referent does. Comparing
    the wrapper against an unwrapped ARGUMENT therefore matched nothing, and
    `DynamicString(cell)` fell through to the first same-arity INIT, which is
    `DynamicString(int64)`.
    """
    while t is not None and t.kind is TypeKind.REFERENCE and getattr(t, "inner", None) is not None:
        t = t.inner
    return t


_ARRAY_1D = frozenset({TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY})


def _same_type(a, b) -> bool:
    """Does:    tests conservative type identity for overload matching: same kind, and same declared
             name when either names one.
    When:    _init_votes, chosen_init and resolve_init_params; build_ir/coerce_pass.
    Expects: a, b: ResolvedTypes, or None.
    Returns: True when both, REFERENCE-peeled, have one kind and one declared name (or neither
             has a name), or are both 1-D arrays of the same element type; False otherwise, and
             always False when either is None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Deliberately not structural — a false NEGATIVE only falls through to the
    first-same-arity fallback, which is what the emitter does anyway; a false
    POSITIVE would pick the wrong INIT.

    The 1-D array spellings are one parameter family (2026-09-23): a
    `REFERENCE char32[]` INIT takes a `char32[128+]` field as readily as a
    `char32[]` one, because the analyzer admits all three storage shapes into a
    runtime-length slot.
    """
    a, b = _unref(a), _unref(b)
    if a is None or b is None:
        return False
    # THE 1-D ARRAY SPELLINGS ARE ONE PARAMETER FAMILY (2026-09-23). A
    # `REFERENCE char32[]` INIT takes a `char32[128+]` field as readily as a
    # `char32[]` one — the analyzer admits all three storage shapes into a
    # runtime-length slot. Comparing KINDS rejected that match, and
    # `DynamicString(.data)` fell through to the first same-arity INIT, which is
    # `INIT(int64 reserve)`. Same element type is still required.
    if a.kind in _ARRAY_1D and b.kind in _ARRAY_1D:
        return _same_type(a.inner, b.inner)
    if a.kind is not b.kind:
        return False
    an = getattr(getattr(a, "decl", None), "name", None)
    bn = getattr(getattr(b, "decl", None), "name", None)
    if an is not None or bn is not None:
        return an == bn
    return True


def chosen_init(node, inits):
    """Does:    finds the INIT an `IrCreate` was DECIDED to bind (`node.init_params`, the analyzer's
             overload resolution or the build_ir phase that wrote the CREATE) among `inits`, by
             its declared parameter types — the way `resolve_params` finds a method overload by
             `callee.params`.
    When:    resolve_init_params; build_ir/coerce_pass; cxx_emit/emitter/decl_init.
    Expects: node: an IrCreate. inits: any sequence of INIT-shaped nodes with `.params` (IrInit,
             or the emitter's per-class list), or None.
    Returns: the one INIT whose parameter types match; None when nothing was decided, or when the
             decision does not single out one of `inits`.
    Mutates: nothing.
    Fails:   answers None, so the caller keeps its own fallback and never guesses.
    Errors:  never.
    """
    want = getattr(node, "init_params", None)
    if want is None:
        return None
    hits = [
        m
        for m in (inits or ())
        if len(m.params) == len(want)
        and all(_same_type(getattr(p, "type", None), w) for p, w in zip(m.params, want))
    ]
    return hits[0] if len(hits) == 1 else None


def resolve_init_params(node, idx):
    """Does:    finds the declared IrParams of an `IrCreate`'s INIT — the CREATE sibling of
             `resolve_params`.
    When:    build_ir's normalize_arg_ops (stamping `IrCreate.arg_ops`), normalize_constant_reads
             and normalize_shapes.
    Expects: node: an IrCreate. idx: the index from index_methods.
    Returns: the INIT chosen upstream (chosen_init) when there is one; else the one same-arity
             INIT, or the first same-arity INIT that matches every argument type, or the first
             same-arity INIT; None when the class has no INITs or none matches the arity.
    Mutates: nothing.
    Fails:   answers None for a class with no indexed INIT or no INIT of the call's arity.
    Errors:  never.

    It exists so `normalize_arg_ops` can stamp `IrCreate.arg_ops` — the field has
    always been on the node, but nothing filled it, so every CREATE argument was
    shaped by the C++ backend instead. That is a portable OWNERSHIP decision living
    in one backend: a second backend would have to re-derive the identical rule,
    which is exactly the duplication the phase contract exists to prevent.

    OVERLOADS ARE THE CATCH, as they are for the move-vote index above: a class
    may declare several INITs and they are all keyed under one `<init>`. Same-arity
    overloads resolve BY ARGUMENT TYPE, mirroring the emitter's `_init_params`, and
    fall back to the emitter's own choice, the first same-arity INIT, so a stamped
    decision exists wherever the emitter has one.
    """
    cands = idx.get((getattr(node.cls, "name", None), "<init>")) or ()
    if not cands:
        return None
    decided = chosen_init(node, cands)  # the overload decision, when made upstream
    if decided is not None:
        return decided.params
    args = getattr(node, "args", ()) or ()
    exact = [m for m in cands if len(m.params) == len(args)]
    if not exact:
        return None
    if len(exact) > 1:
        # SAME-ARITY OVERLOADS resolve BY ARGUMENT TYPE, mirroring the emitter's
        # `_init_params`. Bailing here instead left DataValue — four INITs, two
        # of arity 1 — unstamped, and the argument silently lost its transfer.
        argt = [getattr(_peel_coerce_ir(a), "type", None) for a in args]
        for m in exact:
            if all(_same_type(getattr(pp, "type", None), at) for pp, at in zip(m.params, argt)):
                return m.params
    # The emitter's fallback too: the FIRST same-arity INIT. Never None once an
    # arity matches, so a stamped decision exists wherever the emitter has one.
    return exact[0].params


def _base(name: str) -> str:
    """Does:    cuts an EXTENDS / IMPLEMENTS edge's name to the declared name the index is keyed on:
             `Array<T>` / `Array[T]` → `Array`.
    When:    _note_parents.
    Expects: name: the parent's name as the edge carries it.
    Returns: the name before its first `<` or `[`, stripped; an instance name whole.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    An INSTANCE's edge is kept whole (#76): `ENVZN:Equatable[ENVZN:Dictionary[…]]`
    IS the declared name — the instance's own key in the index. Cutting it to
    `ENVZN:Equatable` named nothing, so every method an instance inherits through
    its own EXTENDS/IMPLEMENTS was unresolvable (`Dictionary.equals` from
    Equatable, `ReferenceIterator.hasNext` from Iterator): no arg op stamped, no
    borrow transition inserted — the fallback census's rise.
    """
    if looks_like_instance(name):
        return name.strip()
    for sep in ("<", "["):
        name = name.split(sep, 1)[0]
    return name.strip()


def _note_parents(idx, owner: str, parents) -> None:
    """Does:    records `owner`'s EXTENDS / IMPLEMENTS edges in the method index under the
             `("<parents>", owner)` key, so a call to an INHERITED method can resolve.
    When:    index_methods, for each class's EXTENDS and IMPLEMENTS and each interface's EXTENDS.
    Expects: idx: the index being built. owner: the declaring type's name. parents: its parent
             references, each with a `name`.
    Returns: nothing.
    Mutates: idx: appends each parent name not already listed.
    Fails:   skips a parent with no name and a parent that names `owner` itself.
    Errors:  never.
    """
    for p in parents:
        n = _base(getattr(p, "name", "") or "")
        if n and n != owner:
            lst = idx.setdefault(("<parents>", owner), [])
            if n not in lst:
                lst.append(n)


def _candidates(owner: str, method: str, idx):
    """Does:    finds the candidates for `owner.method`, walking up EXTENDS then IMPLEMENTS
             breadth-first when the receiver's own class does not declare it — the same walk the
             emitter's `_callee_params` makes (a method `OrderedArray` inherits from `Array`). A
             diamond collapses to one visit.
    When:    resolve_params.
    Expects: owner: the receiver type's name. method: the method's name. idx: the index from
             index_methods.
    Returns: the nearest declaring type's list of methods with that name; None when no type on
             the walk declares it.
    Mutates: nothing.
    Fails:   answers None for a method the hierarchy does not declare.
    Errors:  never.
    """
    seen = {owner}
    queue = [owner]
    while queue:
        cur = queue.pop(0)
        cands = idx.get((cur, method))
        if cands:
            return cands
        for p in idx.get(("<parents>", cur), ()):
            if p not in seen:
                seen.add(p)
                queue.append(p)
    return None


def resolve_params(callee, idx):
    """Does:    finds the declared IrParams of a resolved IrCall callee, matching the overload by
             the callee's resolved param TYPES (MethodId.params).
    When:    arg_moved_names and arg_borrowed; build_ir's coerce_pass, drop_insertion,
             normalize_arg_ops, normalize_constant_reads, normalize_shapes and
             normalize_value_derefs; verify/ref_lifecycle.
    Expects: callee: the call's MethodId. idx: the index from index_methods.
    Returns: the single candidate's params, or the params of the candidate whose types equal the
             callee's; None when unresolvable (dep method / free function / no overload match).
    Mutates: nothing.
    Fails:   answers None for a callee with no owner, no candidate, or no exact overload match.
    Errors:  never.
    """
    owner = callee.owner
    if owner is None:
        return None
    cands = _candidates(owner.name, callee.name, idx)
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0].params
    want = tuple(callee.params)
    for m in cands:
        if tuple(p.type for p in m.params) == want:
            return m.params
    return None


# ── ownership-transfer queries (drop insertion + the verify walk) ────────────
# These four answer "does this statement CONSUME an owning local?" — the question
# `drop_insertion` must ask before emitting a teardown, because dropping a local
# whose ownership has already left is a use-after-free, not a leak.
#
# `moved_source_name` was `verify/ownership_flow._moved_source_name` until
# 2026-08-24. It moved here rather than being copied because `evir/build_ir` may
# not import `verify/` — and a second copy of an ownership predicate is precisely
# the drift this module exists to prevent (see the header).


def is_owning_handle(rt) -> bool:
    """Does:    tests whether `rt` lowers to an owning handle, and so owes a scope-exit teardown.
    When:    build_ir's drop_insertion, lower_stmt and stamp_symbols; verify/drop_audit.
    Expects: rt: a ResolvedType, or None.
    Returns: True for an ARRAY, FIXED_ARRAY, NDARRAY or FIXED_NDARRAY, and for a non-wrapper
             CLASS or INTERFACE; False otherwise — a REFERENCE or OPTIONAL wrapped around either
             owns nothing, and a VALUE_CLASS is stored inline.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    NOT `is_heap_class`, which already exists TWICE and asks a different question:
    `type_universe.is_heap_class(tid)` is module-sensitive (root vs dep decides
    bare-nominal vs owning handle) and `blittability_diagnostics.is_heap_class(name)`
    keys on a decl name. Both need context this pass does not have — drop insertion
    is a post-pass holding only the frozen tree, where the `ResolvedType.kind` on
    the `IrLet` is the whole answer. Named apart deliberately: three functions
    called `is_heap_class` answering three questions is the drift, not the fix.
    """
    if rt is None:
        return False
    # An array qualifies ON ITS KIND. The `is_wrapper` guard below cannot decide
    # it: `_WRAPPER_KINDS` contains every array kind, so the guard and the question
    # disagree here. That guard's real job is to reject a REFERENCE or OPTIONAL
    # WRAPPED AROUND a heap class — a borrow owns nothing — and it still does it.
    # A `REFERENCE int32[]` has kind REFERENCE and stays excluded, correctly: it is
    # a borrow OF an array, not an array.
    if rt.kind in _OWNING_ARRAY_KINDS:
        return True
    return not getattr(rt, "is_wrapper", False) and rt.kind in _HEAP_CLASS_KINDS


def moved_source_name(stmt) -> str | None:
    """Does:    names the local a `:=` MOVE consumes.
    When:    build_ir/drop_insertion, before it drops a local; verify/drop_audit.
    Expects: stmt: any IR statement.
    Returns: the source local's name when `stmt` has `is_move` set (D1) and is an IrLet, IrAssign
             or IrIndexAssign whose value is a bare IrVarRef; None otherwise.
    Mutates: nothing.
    Fails:   answers None for anything else; move_analysis only flags moves of bare locals, so
             the source is a leading `IrVarRef`.
    Errors:  never.
    """
    if not getattr(stmt, "is_move", False):
        return None
    src = None
    if isinstance(stmt, ir.IrLet):
        src = stmt.init
    elif isinstance(stmt, (ir.IrAssign, ir.IrIndexAssign)):
        src = stmt.value
    if isinstance(src, ir.IrVarRef):
        return src.name
    return None


def returned_names(stmt) -> set[str]:
    """Does:    names the bare locals flowing OUT of the frame in a RETURN — ownership passes to the
             caller, so a drop for one at that exit is a use-after-free.
    When:    build_ir/drop_insertion, at each return.
    Expects: stmt: any IR statement.
    Returns: the names of every IrVarRef returned by an IrReturn or IrMultiReturn; an empty set
             for any other statement.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    out: set[str] = set()
    vals: tuple = ()
    if isinstance(stmt, ir.IrReturn):
        vals = (stmt.value,) if stmt.value is not None else ()
    elif isinstance(stmt, ir.IrMultiReturn):
        vals = tuple(stmt.values or ())
    for v in vals:
        if isinstance(v, ir.IrVarRef):
            out.add(v.name)
    return out


def arg_moved_names(node, idx) -> tuple[set[str], set[str]]:
    """Does:    sorts a call's bare-local arguments into those definitely moved and those whose fate
             is unknown.
    When:    build_ir/drop_insertion, deciding which locals a call consumed.
    Expects: node: an IrCall or IrCreate. idx: the method index from `index_methods`.
    Returns: `(moved, unknown)`. `moved` — names bound to an owning param (passing an owning
             local into an owning param IS a move-out; neither translate nor `ownership_flow`
             covered this), and every bare-local argument of a STRUCT construction. `unknown` —
             names with no verdict, which the caller must treat as POSSIBLY moved. Both empty for
             a lambda invoke or a built-in array receiver, which borrow every argument.
    Mutates: nothing.
    Fails:   puts every bare-local argument in `unknown` when the callee will not resolve (an
             IrCall, or a CREATE of a class with no indexed INIT that is no struct), and an
             IrCall argument past the last non-variadic parameter; puts a CREATE argument there
             when its INITs disagree at that position.
    Errors:  never.

    `unknown` covers a call whose callee will not RESOLVE (a free function, a
    foreign bind, an unindexed namespace) and a CREATE position its INIT overloads
    disagree about. The two errors are not symmetric — a missed move drops a
    moved-out local (use-after-free), a spurious move skips a drop (leak), and only
    the first can corrupt memory.

    Deliberately resolves params rather than reading `IrCall.arg_ops`. `arg_ops` is
    EMPTY in two indistinguishable situations — an unresolvable callee, and a call
    where no argument needed an ownership op (`normalize_arg_ops.stamp_call`
    returns the node unchanged when nothing `changed`). Borrow args are in the
    second set by design, so keying on `arg_ops` would mark every ordinary
    all-borrows call "unknown" and suppress its drops. Resolving is exact.
    """
    moved: set[str] = set()
    unknown: set[str] = set()
    args = tuple(getattr(node, "args", ()) or ())
    if not args:
        return moved, unknown
    locals_ = [(i, a.name) for i, a in enumerate(args) if isinstance(a, ir.IrVarRef)]
    if not locals_:
        return moved, unknown
    # A LAMBDA INVOKE (`pred(cell)`) BORROWS every argument: a lambda
    # expression's own parameters bind as REFERENCE by rule (param-modes-design
    # §4.5), so it can never take ownership. The callee is unresolvable by
    # construction, and reading that as "possibly moved" suppressed the drop of
    # every local handed to a lambda — a leak under LLVM, and an owner with no
    # end for the reference walk to compare against.
    if getattr(node, "is_lambda_call", False):
        return moved, unknown
    # A BUILT-IN ARRAY RECEIVER never takes an argument. Its whole surface is
    # `clear` / `remove(i)` / `swap(i, j)` / `equals(other)` / `iterator` (I.J.i(e):
    # "no append, no insert") plus `copyTo` / `convertFrom` / `reserve*`: every
    # argument is an index, a count, or an array read from or written into — a
    # borrow. These are hand-written substrate methods with no Envzn declaration to
    # resolve, and reading "unresolved" as "possibly moved" cost `a->equals(b)` and
    # `a->copyTo(dest, n)` their drops.
    if isinstance(node, ir.IrCall):
        rt = getattr(getattr(node, "recv", None), "type", None)
        if rt is not None and rt.kind is TypeKind.REFERENCE and rt.inner is not None:
            rt = rt.inner
        if rt is not None and rt.kind in _BUILTIN_ARRAY_KINDS:
            return moved, unknown
    params = None
    if isinstance(node, ir.IrCall):
        params = resolve_params(node.callee, idx)
    elif isinstance(node, ir.IrCreate):
        # A CREATE resolves through the INIT index, which `index_methods` already
        # builds "for CREATE edges" — it was simply never asked. Leaving it
        # unresolved is not neutral now that arrays are droppable: `CREATE
        # String(out)` COPIES its argument (`String.ev:49` reserves and copies;
        # the owning overload is commented out), so `out` is still owned by the
        # frame and owes a teardown. Read as "possibly moved", it silently loses
        # one — a leak in every String transformation (`concat`, `substring`,
        # `toUpper`, `toLower`).
        #
        # OVERLOADS ARE THE CATCH. A class may declare several INITs — DataValue
        # has four — and this index keys them all under one `<init>`. So a verdict
        # is only taken when EVERY candidate agrees at that position; a
        # disagreement falls through to `unknown` and stays conservative. That
        # keeps the guarantee asymmetric in the right direction: a missed move is
        # a use-after-free, a spurious one is a leak.
        cname = getattr(node.cls, "name", None)
        cands = idx.get((cname, "<init>")) or ()
        # A STRUCT has no INIT: it stores each argument as a field, BY VALUE, so an
        # owning local handed to it is MOVED — which is why the emitter `std::move`s
        # it. That is a definite answer, not an unknown one (45 epm constructions
        # were counted "possibly moved" for want of it).
        if not cands and (("<struct>", cname) in idx):
            moved.update(n for _, n in locals_)
            return moved, unknown
        votes = _init_votes(cands, args)
        if votes or cands:
            for i, name in locals_:
                if i not in votes:
                    unknown.add(name)
                elif votes[i]:
                    moved.add(name)
                # False -> borrowed, so the drop survives
            return moved, unknown
    if params is None:
        # An unresolvable CALL callee stays conservative. An agreement fallback was
        # tried here on 2026-08-26 — take a verdict when every arity-matching
        # overload agrees about `owns` — and WITHDRAWN: it changed nothing over
        # the kernel and 311 smokes, byte for byte. The motivating example was a
        # misdiagnosis on my part (`FloatFormat.appendDigits`'s `tmp` looked like a
        # leak; `DynamicString.ev:664` is `append(DynamicString d)`, so it is
        # a real move). `_move_votes` stays because the CREATE path above needs it,
        # where it IS load-bearing.
        unknown.update(n for _, n in locals_)
        return moved, unknown
    for i, name in locals_:
        if i < len(params):
            p = params[i]
        elif params and params[-1].variadic:
            p = params[-1]
        else:
            unknown.add(name)
            continue
        if getattr(p, "owns", False):
            moved.add(name)
    return moved, unknown


def arg_borrowed(node, i: int, idx) -> bool:
    """Does:    tests whether argument `i` of `node` (an `IrCall` or an `IrCreate`) is DEFINITELY
             borrowed — the callee reads it and ownership stays with the caller.
    When:    build_ir/drop_insertion, deciding whether to drop a TEMPORARY built in an argument
             list.
    Expects: node: an IrCall or IrCreate. i: the argument position. idx: the method index from
             `index_methods`.
    Returns: True when a stamped op LENDs or COPYs it, or (with no such op) when the call is a
             lambda invoke, a FOREIGN call or on a built-in array receiver, or the resolved
             parameter (or every arity-matching INIT) does not own it; False otherwise.
    Mutates: nothing.
    Fails:   answers False — "no such verdict", not "moved" — for an out-of-range position, an
             unresolvable callee, a variadic position, an INIT overload set that disagrees, and
             an op that TRANSFERS ownership.
    Errors:  never.

    The positional twin of `arg_moved_names`, for a value that has no name to put
    in a set. The verdict comes from the same place — the callee's declared
    parameter and its `owns` stamp — and the same shortcuts apply. A stamped op
    answers first, by its effect.

    The caller drops a temporary only on True, so every doubt resolves to a
    possible LEAK and never to a double free — the direction this module takes
    everywhere.
    """
    args = tuple(getattr(node, "args", ()) or ())
    if not 0 <= i < len(args):
        return False
    # A STAMPED OP STATES THE ANSWER (`nodes.ARG_OP_EFFECT`): ownership leaves on a
    # TRANSFER, and stays with the caller on a LEND or a COPY (the callee reads the
    # source to copy it). AS_IS, and an unstamped argument, leave it to the
    # parameter below.
    ops = tuple(getattr(node, "arg_ops", ()) or ())
    effect = arg_op_effect(ops[i]) if i < len(ops) else None
    if effect is ArgOpEffect.TRANSFER:
        return False
    if effect in (ArgOpEffect.LEND, ArgOpEffect.COPY):
        return True
    if isinstance(node, ir.IrCall):
        if getattr(node, "is_lambda_call", False) or getattr(node, "is_foreign", False):
            return True
        rt = getattr(getattr(node, "recv", None), "type", None)
        if rt is not None and rt.kind is TypeKind.REFERENCE and rt.inner is not None:
            rt = rt.inner
        if rt is not None and rt.kind in _BUILTIN_ARRAY_KINDS:
            return True
        params = resolve_params(node.callee, idx)
        if params is None or i >= len(params) or getattr(params[i], "variadic", False):
            return False
        return not getattr(params[i], "owns", False)
    if isinstance(node, ir.IrCreate):
        cands = idx.get((getattr(node.cls, "name", None), "<init>")) or ()
        return bool(cands) and _init_votes(cands, args).get(i) is False
    return False


def lowers_to_template(m) -> bool:
    """Does:    tests whether a method lowers to a C++ template — a method type parameter, or a
             LAMBDA parameter (an abbreviated `auto`).
    When:    cxx_emit/emitter/decl_class, which puts such a body in the instance's header;
             evir/instance_reach._always_kept, which never prunes one. One predicate for both.
    Expects: m: a method node.
    Returns: True when the method has type parameters or any parameter of kind LAMBDA; False
             otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Such a body is instantiated where it is CALLED, so it lives in the instance's
    header and is never pruned.
    """
    from compiler.common.resolved_type import TypeKind

    if getattr(m, "type_params", None):
        return True
    return any(
        getattr(getattr(p, "type", None), "kind", None) is TypeKind.LAMBDA
        for p in (getattr(m, "params", None) or ())
    )
