# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/builder.py — the _Builder lowering core: shell (__init__/_etype),
# declaration lowering, the stmt/expr dispatchers, and the dispatch tables. Composes
# the lowering mixins.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import dataclasses as _dc

from compiler.common import primitives
from compiler.common.conversions import decompose_decimal_lexeme as _decompose_decimal_lexeme
from compiler.common.ast_nodes import TypeRef as _AstTypeRef, qualifier_forces_all_blittable
from compiler.common.type_reading import head_name

from compiler.common.resolved_type import (
    ResolvedType,
    TypeId,
    TypeKind,
    RefShape,
    ValueShape,
    LANGUAGE_MODULE,
    TEMPLATE_MODULE,
)
from compiler.common.type_universe import (
    TypeUniverse,
)
from ..facts import AnalysisFacts
from .. import nodes as ir
from ..module import IrModule, BuildTarget

from .errors import IrBuildError
from .facts_build import _conv_fn_name, _ev_method_sig, _method_is_modify, _ref_shape
from .debug_dump import DebugDumpMixin
from .lower_expr import ExprLoweringMixin
from .lower_stmt import StmtLoweringMixin
from .support import _span
from .type_inference import TypeInferenceMixin
from compiler.common.type_resolution import resolve_typeref, supertype_edge_id
from compiler.common.supertype_edges import (
    class_parent_ref,
    class_interface_refs,
    interface_parent_refs,
)
from compiler.evir.value_shape import classify_value_shape


# ─────────────────────────────────────────────────────────────────────────────
# The lowering walk. One _lower_<Node> per AST node — EXHAUSTIVE over the AST so
# a new parser node forces a new IR builder (the AST's incomplete Expr/Stmt
# unions can't hide a node here).
# ─────────────────────────────────────────────────────────────────────────────
def _module_source_base(program) -> str:
    """Does:    finds the directory a SNAPSHOT header names its file relative to: the common
             ancestor of the module's source files, the base `serialize.normalize_spans`
             derives for the `.evir`'s spans, so a header carries `src/Foo.ev`, never the
             machine's absolute path.
    When:    _Builder.lower_module, storing self._dump_src_base for DebugDumpMixin._dump_file.
    Expects: program: a Program; the `source_file` of each declaration in its classes, enums,
             structs, unions, interfaces, conversions and groups is read. Its `foreign_binds`
             bucket is read too, but a Program names that field `foreigns`, so it adds nothing.
    Returns: the common directory of those files; "" when the module's files cannot be told.
    Mutates: nothing.
    Fails:   returns "" when no declaration names a file, or when commonpath raises
             ValueError (the paths mix absolute and relative).
    Errors:  never.
    """
    import os

    files = set()
    for bucket in (
        "classes",
        "enums",
        "structs",
        "unions",
        "interfaces",
        "conversions",
        "groups",
        "foreign_binds",
    ):
        for d in getattr(program, bucket, None) or []:
            f = getattr(d, "source_file", "") or ""
            if f:
                files.add(f)
    if not files:
        return ""
    try:
        return os.path.commonpath([os.path.dirname(f) or "." for f in files])
    except ValueError:
        return ""


class _Builder(StmtLoweringMixin, ExprLoweringMixin, TypeInferenceMixin, DebugDumpMixin):
    def __init__(
        self,
        universe: TypeUniverse,
        facts: AnalysisFacts,
        target: BuildTarget,
        resolved_types: dict | None = None,
        call_resolutions: dict | None = None,
        operator_plans: dict | None = None,
    ):
        """Does:    creates a builder for one build: the type universe, the analyzer's facts and
                 tables, and empty per-module and per-method construction state.
        When:    build_ir's driver (driver.py), which then fills the index tables and calls
                 lower_module; tests build a bare one (test_build_ir_stmt, test_build_ir_expr).
        Expects: universe: the build's TypeUniverse. facts: the AnalysisFacts. target: the
                 BuildTarget. resolved_types: the analyzer's per-node resolved types (nid to
                 ResolvedType, `program.expr_resolved_types`), or None. call_resolutions: the
                 analyzer's per-call resolution (call nid to CallResolution,
                 `program.call_resolutions`), or None. operator_plans: the analyzer's per-operator
                 plan (BinaryExpr / UnaryExpr nid to OperatorPlan, `program.operator_plans`), or
                 None.
        Returns: nothing.
        Mutates: self: sets u, facts, target and the three analyzer tables (None becomes {}),
                 and every construction table and per-method field to its empty value.
        Fails:   never.
        Errors:  never.
        """
        self.u = universe
        self.facts = facts
        self.target = target
        # The analyzer's per-node RESOLVED types (nid → ResolvedType,
        # `program.expr_resolved_types`), read as they are: build_ir no longer
        # re-folds the analyzer's TypeRefs.
        self.resolved_types: dict = resolved_types or {}
        # The analyzer's per-call resolution (call nid → CallResolution,
        # `program.call_resolutions`): the chosen overload and a static
        # call's owner, read instead of decided a second time.
        self.call_resolutions: dict = call_resolutions or {}
        # The analyzer's per-operator plan (BinaryExpr / UnaryExpr nid →
        # OperatorPlan, `program.operator_plans`): which
        # method an operator calls, swapped, negated or widened — followed here.
        self.operator_plans: dict = operator_plans or {}
        # The analyzer's signature for each lambda it typed (LambdaExpr nid →
        # (param TypeRefs, return TypeRef), `program.symbols.lambda_signatures`),
        # already in the receiver's terms. The driver fills it; IrLambda states it.
        self._lambda_signatures: dict = {}
        # The bindings an enclosing lambda adds to the frame a nested lambda reads:
        # its parameters, name → REFERENCE type. Empty outside a lambda body.
        self._lambda_outer: dict = {}
        # per-method state used only DURING construction (not stored on the IR):
        self._scope: dict[str, ResolvedType] = {}  # name → type (locals)
        self._scope_frames: list[
            list[str]
        ] = []  # lexical-block frame stack (innermost last) — _capture_scope render order
        self._params: set[str] = set()  # names bound as method params (MEMBERSHIP only)
        # DECLARATION order of those params. `_params` is a set, so ITERATING it is
        # non-deterministic (Python randomizes str hashing per process) — and
        # `_capture_scope` did exactly that, silently contradicting its own docstring
        # ("locals (declaration order) → params → SELF.* fields"). The result: SNAPSHOT
        # / ASSERT dumps emitted their bindings in a DIFFERENT ORDER EVERY PROCESS, so
        # a `-debug` build was not reproducible. Golden never caught it because SNAPSHOT
        # is a no-op without `-debug`. Iterate this, never `_params`.
        self._param_order: tuple[str, ...] = ()
        self._param_by_name: dict[str, ir.IrParam] = {}  # name → IrParam (for value_shape)
        self._ref_locals: set[str] = set()  # `=@` REFBIND local names (BORROW subjects)
        # L-8 mode flip: Envzn local name -> emitted C++ name, for a local whose
        # OWNING handle was rebound to a borrow (`x =@ src` declares a fresh
        # `x__h` raw pointer; later reads of `x` emit `x__h`).
        # Initialized HERE, not only in the per-method setup below, so the
        # attribute always exists: `_lower_block` scopes it, and the build_ir unit
        # tests lower statements against a bare _Builder without that setup. That
        # is why `lower_expr` had to read it as `getattr(self, ..., {})`.
        self._flipped_locals: set[str] = set()
        self._fields: dict[str, ResolvedType] = {}  # enclosing class field types
        self._union_owning_arms: dict[str, set] = {}  # {union: {owning arm}} (lower_module)
        self._self_type: ResolvedType | None = None  # enclosing class instantiation
        self._conv_host: TypeId | None = None  # active CONVERSIONS host (free-fn ns)
        self._cur_class = None  # enclosing ClassDecl (for lower_method)
        # The LEXICALLY enclosing LABEL names, outermost first — pushed around a labelled
        # loop / block (lower_stmt), read by the SNAPSHOT / STACKTRACE dump (debug_dump.py).
        self._label_chain: list[str] = []
        self._return_type: ResolvedType | None = None  # enclosing method return type (RETURN ctx)
        self._type_params: tuple[str, ...] = ()  # enclosing class type params
        self._pipe_temp_name: str | None = None  # active __pipe_N (set by the pipe-IF desugar)
        self._pipe_slot_types = None  # active pipe call's resolved slot types
        self._pipe_status_idx = 0  # active pipe call's STATUS slot index ($!/$#)
        self._pipe_temp_counter = 0  # deterministic __pipe_N (byte-identical)
        self._class_methods: dict = {}  # {class_name: {method_name: MethodDecl}} (pipe lookup)
        self._class_decls: dict = {}  # {class_name: ClassDecl} (FOR-IN element derivation)
        self._method_overloads: dict = {}  # {class_name: {method_name: [MethodDecl,…]}} (resolve_overload)
        self._override_sets: dict = {}  # {class_name: set_of_sig_keys} (is_override)
        self._virtual_sets: dict = {}  # {class_name: set_of_sig_keys} (base is_base_virtual)
        self._conv_registry: dict = {}  # {(src,tgt): {ns,fn,fallible}} (AS/INTO)
        self._class_constants: dict = {}  # {class: {const: ResolvedType}}
        self._class_foreign_constants: dict = {}  # {class_name: {NAME}} binds declared inside a NAMESPACE
        self._literal_fallbacks: int = (
            0  # literals typed by default_type because the analyzer never stamped them
        )
        self._class_fields: dict = {}  # {class: {field: ResolvedType}}
        self._tp_implements: dict[
            str, str
        ] = {}  # type-param → interface narrowed by an enclosing WHEN T IMPLEMENTS I arm
        self._tp_is_class: dict[
            str, str
        ] = {}  # type-param → concrete class narrowed by an enclosing WHEN T IS <Class> arm (conversion-source resolution)
        self._foreign_binds: dict = {}  # {name: ForeignDecl} FOREIGN BIND registry (FOREIGN::name return type)
        self._foreign_constants: dict = {}  # {name: ResolvedType} FOREIGN BIND CONSTANT registry (bare VarRef type)
        self._foreign_constant_modules: dict = {}  # {name: module} file-scope FOREIGN BIND CONSTANTs
        # {handle_name: {field: ResolvedType}} FOREIGN_TYPE BIND field types (inlined-node fallback)
        self._foreign_type_fields: dict = {}
        # The declaring module of every declaration and the names each module declares
        # (`_declaring_modules`, set by build_ir) — what a supertype edge resolves in.
        # Empty for a bare _Builder: every edge then takes the local-first answer.
        self._module_of_declaration: dict[int, str] = {}
        self._names_declared_by_module: dict[str, set[str]] = {}

    # ── type read-back (the crystallize helper) ──────────────────────────────
    def _etype(self, node, ctx_type: ResolvedType | None = None) -> ResolvedType | None:
        """Does:    reads a node's ResolvedType: the analyzer's answer, as it resolved it.
        When:    the expression lowerers in lower_expr.py, each reading its own node's type.
        Expects: node: an AST expression node. ctx_type: the type of the slot the node fills, or
                 None.
        Returns: the analyzer's type; `ctx_type` when the analyzer recorded none, or recorded
                 the unknown `?` at the head (`?`, `?[]`: EMPTY, NONE, pipe `$=`, foreign, whose
                 type the context decides); None when neither is available.
        Mutates: nothing.
        Fails:   returns None when neither a type nor a context exists; lower_expr's
                 total-construction guard then fires.
        Errors:  never.
        """
        resolved = self.resolved_type_of(node)
        # Unknown at the HEAD — `?`, or a container of it (`?[]`, an array literal
        # the analyzer typed without its slot) — is the context's to decide, as the
        # TypeRef's `?` name was.
        if resolved is None or head_name(resolved) == "?":
            return ctx_type
        return resolved

    def resolved_type_of(self, node) -> ResolvedType | None:
        """Does:    reads the analyzer's resolved type for an expression: THE accessor for an
                 expression's type in build_ir.
        When:    _etype, lower_expr's _literal_type and _lower_ConvertExpr, lower_stmt's
                 _pipe_cond_info and _pipe_info_for_call; tests.
        Expects: node: an AST expression node, or None.
        Returns: the ResolvedType keyed by the node's nid; None for None, a node with no nid, or a
                 node the analyzer typed no entry for.
        Mutates: nothing.
        Fails:   returns None when there is no entry.
        Errors:  never.
        """
        return self.resolved_types.get(getattr(node, "nid", None)) if node is not None else None

    def recorded_static_owner(self, call):
        """Does:    names a static call's owner as the analyzer recorded it.
        When:    lower_expr's _lower_MethodCallExpr and lower_stmt's _pipe_info_for_call.
        Expects: call: a method-call AST node.
        Returns: the recorded CallResolution's `static_owner`; for a node the analyzer never saw
                 (one build_ir wrote), the owner _static_call_owner derives from the receiver:
                 a singleton or namespace class's TypeId, or None.
        Mutates: nothing.
        Fails:   returns None when an unrecorded call's receiver is not a static class.
        Errors:  never.
        """
        recorded = self.recorded_call(call)
        if recorded is not None:
            return recorded.static_owner
        return self._static_call_owner(getattr(call, "obj", None))

    def recorded_call(self, call):
        """Does:    reads the analyzer's resolution of a call.
        When:    recorded_static_owner, and type_inference's method_id, to take the analyzer's
                 chosen overload rather than resolve it again.
        Expects: call: a call AST node, or None.
        Returns: the CallResolution; None for None, a call the analyzer could not settle, or a
                 node build_ir wrote itself.
        Mutates: nothing.
        Fails:   returns None when there is no record.
        Errors:  never.
        """
        return self.call_resolutions.get(getattr(call, "nid", None)) if call is not None else None

    @property
    def _const_owner(self):
        """Does:    names the class whose scope a type is written in: it declares any constant that
                 names a fixed-array size there (`int32[CAP]`), so the `Dim` names it as its
                 owner.
        When:    every resolve_typeref call in this file and type_inference, as `const_owner`.
        Expects: nothing; it reads self._cur_class.
        Returns: the universe's TypeId for the enclosing class; None outside a class.
        Mutates: nothing.
        Fails:   returns None outside a class.
        Errors:  never.
        """
        c = self._cur_class
        return self.u.type_id(c.name) if c is not None else None

    def _edge_id(self, declaration, reference) -> TypeId:
        """Does:    names the TypeId a supertype edge's ref names, by the universe's own rule
                 (`supertype_edge_id`), so an IrClass / IrInterface parent is the id its
                 ClassInfo / InterfaceInfo carries.
        When:    lower_class (EXTENDS and IMPLEMENTS) and lower_interface (EXTENDS).
        Expects: declaration: the ClassDecl or InterfaceDecl that writes the edge; its nid keys
                 self._module_of_declaration. reference: the edge's TypeRef, read through
                 supertype_edges.
        Returns: the edge's TypeId.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return supertype_edge_id(
            reference,
            self._module_of_declaration.get(declaration.nid),
            self.u.declared_in,
            self._names_declared_by_module,
        )

    # ── module / decls ───────────────────────────────────────────────────────
    def lower_module(self, program, *, is_dep: bool) -> IrModule:
        """Does:    lowers a Program to an IrModule.
        When:    build_ir's driver: once for the root module (is_dep False), then once per
                 dependency (is_dep True); tests.
        Expects: program: an analyzed Program. is_dep: True for a dependency, lowered from its
                 `.headers` (signatures only).
        Returns: the IrModule _lower_module_body builds.
        Mutates: self._lowering_dep; self._root_class_decls (the classes this module declares,
                 whose EXTENDS chain an AUTO clone() copies through, auto_clone.py);
                 self._dump_src_base; self._union_owning_arms (every union this module can write,
                 its own and its dependencies', to the names of its class or interface arms). For
                 a dependency, self.u is swapped for a copy whose `declared_in` points each name
                 the dependency declares and something else shadows back at the dependency,
                 and restored afterwards even when lowering raises. All the state the
                 declaration lowerers set.
        Fails:   never.
        Errors:  none of its own; an error in a declaration lowerer (IrBuildError) propagates.
        """
        # Lower classes + namespaces in a SINGLE pass over program.classes so the
        # per-module `__pipe_N` counter increments in source order exactly as
        # before the namespace split (a two-comprehension split would renumber
        # every pipe-temp after the first namespace).
        # The classes THIS module declares — the EXTENDS chain an AUTO clone()
        # copies through (auto_clone.py) stops at the first ancestor not here.
        self._lowering_dep = is_dep
        self._root_class_decls = {c.name: c for c in (program.classes or [])}
        self._dump_src_base = _module_source_base(program)
        # A DEPENDENCY'S OWN NAMES ARE ITS OWN while it is lowered. The
        # universe's `declared_in` puts the LOCAL declaration first, which is
        # right for the consumer's source and wrong here: building Data, mda's
        # `TextColumn` would be minted `TypeId("TextColumn", module="Data")` — the SAME
        # identity as Data's own class — so a dependency-body lookup would route to a
        # `Data` sidecar that does not exist, and the two classes could not be told
        # apart. Only a name this dependency declares AND something else shadows is
        # re-pointed, so every other id is exactly what it was.
        saved_u = self.u
        # Each union declared here -> the names of its OWNING arms (a class or
        # interface handle): a write to one of those constructs in place
        # (`IrAssign.init_in_place`, lower_stmt).
        self._union_owning_arms = {}
        # Every union this module can write — its own and its dependencies'
        # (`opaque.wrap[T]`, instantiated here, writes the kernel's `OpaqueType`).
        _unions = list(getattr(program, "unions", None) or [])
        _seen = {u.name for u in _unions}
        _unions += [
            u
            for n, u in (getattr(getattr(program, "symbols", None), "unions", None) or {}).items()
            if n not in _seen
        ]
        for u in _unions:
            owning = set()
            for f in u.fields or []:
                t = resolve_typeref(f.type, self.u)
                if t is not None and t.kind in (TypeKind.CLASS, TypeKind.INTERFACE):
                    owning.add(f.name)
            self._union_owning_arms[u.name] = owning
        if is_dep:
            mod = getattr(program, "module_name", None)
            own = {
                d.name
                for grp in ("classes", "interfaces", "structs", "enums", "groups", "unions")
                for d in (getattr(program, grp, None) or [])
                if getattr(d, "name", None)
            }
            shadowed = {
                n: mod for n in own if mod and saved_u.declared_in.get(n) not in (None, "", mod)
            }
            if shadowed:
                self.u = _dc.replace(saved_u, declared_in={**saved_u.declared_in, **shadowed})
        try:
            return self._lower_module_body(program, is_dep=is_dep)
        finally:
            self.u = saved_u

    def _lower_module_body(self, program, *, is_dep: bool) -> IrModule:
        """Does:    lowers each declaration list of the Program into the IrModule's tuples.
        When:    lower_module, inside its universe swap.
        Expects: program: an analyzed Program. is_dep: True for a dependency.
        Returns: an IrModule named by the per-file `MODULE` line, else the manifest's
                 target.module_name, else "". Classes and namespaces come from ONE pass over
                 program.classes in source order, so the per-module `__pipe_N` counter numbers as
                 it did before the namespace split; a CONVERSIONS host (a class with `operators`)
                 is skipped there, since lower_conversions lowers it.
        Mutates: the per-class and per-method state the declaration lowerers set.
        Fails:   never.
        Errors:  none of its own; an error in a declaration lowerer propagates.
        """
        _classes, _namespaces = [], []
        for c in program.classes or []:
            # A CONVERSIONS host is a NAMESPACE class, but it is lowered by
            # `lower_conversions` (which carries the operators an IrNamespace
            # cannot). Lowering it HERE as well produced a second, empty
            # `namespace Name { }` in every consumer — visible in conversionSmoke
            # as a stray `namespace WrappedBoxing { }`. Skipped at the IR level so
            # every downstream emitter is consistent, rather than guarding each.
            if getattr(c, "operators", None):
                continue
            if c.is_namespace:
                _namespaces.append(self.lower_namespace(c))
            else:
                _classes.append(self.lower_class(c))
        return IrModule(
            # `program.module_name` is the per-FILE `MODULE <name>` line, and it is empty
            # for a multi-file module (the kernel merges ~108 .ev files into one Program),
            # which left IrModule.name = "" — so a `.evir` body was not self-describing
            # and its identity lived only in the seal envelope. The MANIFEST name
            # (target.module_name) is authoritative and is what the seal already uses.
            name=getattr(program, "module_name", None) or self.target.module_name or "",
            classes=tuple(_classes),
            namespaces=tuple(_namespaces),
            interfaces=tuple(self.lower_interface(i) for i in (program.interfaces or [])),
            structs=tuple(self.lower_struct(s) for s in (program.structs or [])),
            unions=tuple(self.lower_union(u) for u in (getattr(program, "unions", None) or [])),
            enums=tuple(self.lower_enum(e) for e in (program.enums or [])),
            groups=tuple(self.lower_group(g) for g in (program.groups or [])),
            conversions=tuple(
                self.lower_conversions(cv) for cv in (getattr(program, "conversions", None) or [])
            ),
            foreign_binds=tuple(
                self.lower_foreign_bind(fb) for fb in (getattr(program, "foreigns", None) or [])
            ),
            foreign_constants=tuple(
                self.lower_foreign_constant(fc)
                for fc in (getattr(program, "foreign_constants", None) or [])
            ),
            foreign_type_binds=tuple(
                self.lower_foreign_type_bind(ft)
                for ft in (getattr(program, "foreign_type_binds", None) or [])
            ),
            is_dep=is_dep,
        )

    def _resolve_edges(self, decl, refs):
        """Does:    resolves one supertype clause (IMPLEMENTS, or EXTENDS on a class or interface)
                 STRUCTURALLY, as `tuple[ResolvedType, ...]`.
        When:    lower_class (implements_resolved, extends_resolved) and lower_interface
                 (extends_resolved); tests (test_evir_bump_20260914).
        Expects: decl: the declaring ClassDecl or InterfaceDecl; its type parameters scope the
                 refs. refs: the clause's edge TypeRefs, read through supertype_edges.
        Returns: one ResolvedType per ref, in order; `()` (computed, no edges), never `None`,
                 which means NOT COMPUTED.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error in resolve_typeref propagates.

        `refs` are read through compiler/common/supertype_edges.py,
        never the fused C++ spelling (`ValueIterator<binary>`): a `TypeId` has no `args` field,
        and minting one from `Array<T>` misses `declared_in` and lands `module=None`.

        `ResolvedType` has both `decl` and `args`, so the edge becomes addressable:
        `ValueIterator<binary>` and `ValueIterator<char32>` are different keys, which they must
        be: their implementer sets are DISJOINT (ByteBufferIterator vs StringIterator), and a
        catalog keyed on the base name answers both with both.

        The edge TypeRefs the parser builds (`name` = the bare base, `params` = the arguments,
        nested) go through `resolve_typeref`, the same resolver every field and parameter type
        goes through: a bare type PARAMETER is TYPE_PARAM, not a type (`Hasher<K>` is a
        declaration, not an instantiation), and the module comes from the universe, `namespace`
        or `declared_in`, so no resolved edge carries `module=None` by construction.
        """
        params = tuple(getattr(decl, "type_params", ()) or ())
        return tuple(resolve_typeref(r, self.u, type_params=params) for r in refs)

    def lower_class(self, c) -> ir.IrClass:
        """Does:    lowers a ClassDecl to an IrClass: fields, INIT and extra INITs, CLEANUP,
                 methods, PRIVATE nested ENUM / STRUCT declarations and supertype edges, with the
                 nominal-property flags resolved from the declaration ONCE (they were the
                 emitter's __init__ sets).
        When:    _lower_module_body, for each class that is not a NAMESPACE or CONVERSIONS host.
        Expects: c: the ClassDecl.
        Returns: the IrClass. It is a value class when the declaration says so, IMPLEMENTS
                 ValueClass, or is a primitive. An object class with an identity record in
                 identity_facts carries `identity`, its Identity static.
        Mutates: self._type_params (the class's, reset to () at the end), self._cur_class (left
                 at `c`), and the per-method state _enter and lower_method set.
        Fails:   never.
        Errors:  none of its own; an error lowering a member propagates.

        Methods are lowered in EMIT order: INITs, then the CLEANUP, then PUBLIC methods, then
        PRIVATE ones, so the per-module `__pipe_N` counter (assigned here) increments in the
        order the emitter lays the members out. Numbering in raw declaration order mis-numbered
        a private method's pipe temp that emits late (proHashDictionarySmoke).
        """
        self._type_params = tuple(c.type_params or ())
        self._cur_class = c
        tid = self.u.type_id(c.name)
        fields = tuple(self.lower_field(f) for f in (c.fields or []))
        init = self.lower_init(c.init, c) if c.init is not None else None
        extra_inits = tuple(self.lower_init(ii, c) for ii in (c.extra_inits or []))
        # Lower in EMIT order — inits, then dtor(cleanup), then PUBLIC methods,
        # then PRIVATE methods — so the per-module `__pipe_N` counter (assigned
        # here in build_ir) increments in the same order the emitter lays the
        # members out (public-before-private, dtor-before-methods). Numbering in
        # raw declaration order mis-numbers a private method's pipe-temp that
        # emits late (proHashDictionarySmoke). The methods tuple stays in this
        # order; emit_class re-splits it, preserving intra-group order.
        self._enter(c, [])  # cleanup sees fields only
        cleanup = self._lower_block(c.cleanup) if getattr(c, "cleanup", None) else ()
        _ms = list(c.methods or [])
        _ordered = [m for m in _ms if not getattr(m, "is_private", False)] + [
            m for m in _ms if getattr(m, "is_private", False)
        ]
        methods = tuple(self.lower_method(m, tid) for m in _ordered)
        # PRIVATE nested ENUM/STRUCT decls — rendered in a leading private:
        # section of the emitted class.
        nested: list = []
        for nd in getattr(c, "nested_decls", []) or []:
            kind = type(nd).__name__
            if kind == "EnumDecl":
                nested.append(self.lower_enum(nd))
            elif kind == "StructDecl":
                nested.append(self.lower_struct(nd))
        parent = class_parent_ref(c)
        interfaces = class_interface_refs(c)
        node = ir.IrClass(
            id=tid,
            fields=fields,
            init=init,
            extra_inits=extra_inits,
            methods=methods,
            cleanup=cleanup,
            nested_types=tuple(nested),
            extends=self._edge_id(c, parent) if parent is not None else None,
            implements=tuple(self._edge_id(c, interface) for interface in interfaces),
            implements_resolved=self._resolve_edges(c, interfaces),
            extends_resolved=self._resolve_edges(c, [parent] if parent is not None else []),
            type_params=self._type_params,
            is_abstract=c.is_abstract,
            is_final=c.is_final,
            is_singleton=c.is_singleton,
            is_shared=c.is_shared,
            is_hidden=c.is_hidden,
            is_value_class=(
                getattr(c, "is_value_class", False)
                or any(interface.name == "ValueClass" for interface in interfaces)
                or getattr(c, "is_primitive", False)
            ),
            is_primitive=bool(getattr(c, "is_primitive", False)),
            is_internal=c.is_internal,
            all_type_params_blittable=qualifier_forces_all_blittable(
                getattr(c, "qualifier", None), self._type_params
            ),
            template_id=_template_identity(c),
            instantiated_from=_instantiation_site(c),
            span=_span(c),
        )
        from compiler.common import identity_facts as _idf

        own = _idf.get_class(_idf.class_key(tid.module, c.name))
        # An OBJECT class only — decided from the node's own flags, so every build that
        # emits this class (its home module, a module instancing it) agrees whether it
        # declares `_ev_identity_of`. A value class or a primitive has no tag.
        if own is not None and not node.is_value_class and not node.is_primitive:
            node = _dc.replace(node, identity=self._identity_static(own, _span(c)))
        self._type_params = ()
        return node

    def lower_namespace(self, c) -> ir.IrNamespace:
        """Does:    lowers a NAMESPACE ClassDecl to an IrNamespace: its free-function methods, its
                 CONSTANT fields and its PRIVATE nested enums / structs; there is no INIT,
                 CLEANUP, EXTENDS or instance state (it has none).
        When:    _lower_module_body, for each NAMESPACE class that is not a CONVERSIONS host.
        Expects: c: a ClassDecl with is_namespace set.
        Returns: the IrNamespace, its methods PUBLIC before PRIVATE. Every field the parser
                 admitted is lowered as a constant (the analyzer rejects regular fields), a
                 `FOREIGN BIND CONSTANT` member among them.
        Mutates: self._type_params (set to ()), self._cur_class (left at `c`), and the
                 per-method state _enter and lower_method set.
        Fails:   never.
        Errors:  none of its own; an error lowering a member propagates.
        """
        self._type_params = ()
        self._cur_class = c
        tid = self.u.type_id(c.name)
        # Constants are the namespace's only data; regular fields are rejected by
        # the analyzer (namespace_diagnostics). Lower whatever CONSTANT fields the
        # parser admitted into the constants tuple. A `FOREIGN BIND CONSTANT`
        # member is one of them: `lower_field` marks it and gives it its
        # `_ev_fbc_` C++ name, and the emitter initialises it from the C macro.
        constants = tuple(self.lower_field(f) for f in (c.fields or []))
        self._enter(c, [])
        _ms = list(c.methods or [])
        _ordered = [m for m in _ms if not getattr(m, "is_private", False)] + [
            m for m in _ms if getattr(m, "is_private", False)
        ]
        methods = tuple(self.lower_method(m, tid) for m in _ordered)
        nested: list = []  # holds IrEnum and IrStruct nested decls
        for nd in getattr(c, "nested_decls", []) or []:
            kind = type(nd).__name__
            if kind == "EnumDecl":
                nested.append(self.lower_enum(nd))
            elif kind == "StructDecl":
                nested.append(self.lower_struct(nd))
        node = ir.IrNamespace(
            id=tid, methods=methods, constants=constants, nested_types=tuple(nested), span=_span(c)
        )
        self._type_params = ()
        return node

    def _is_override(self, m) -> bool:
        """Does:    decides whether a method overrides: the AST flag, OR a signature match against
                 the enclosing class's interface / parent override set (bin's caller-supplied
                 `is_override`).
        When:    _lower_method_inner, for IrMethod.is_override.
        Expects: m: a MethodDecl; self._cur_class is the enclosing class.
        Returns: True when the AST marks it an override or its `_ev_method_sig` is in the
                 class's override set; False otherwise.
        Mutates: nothing.
        Fails:   returns False outside a class.
        Errors:  never.
        """
        if getattr(m, "is_override", False):
            return True
        cls = getattr(self._cur_class, "name", None)
        if cls is None:
            return False
        return _ev_method_sig(m) in self._override_sets.get(cls, ())

    def _needs_base_virtual(self, m) -> bool:
        """Does:    decides whether a concrete method must emit `virtual` because a descendant
                 overrides it: the base side of _is_override.
        When:    _lower_method_inner, for IrMethod.is_base_virtual.
        Expects: m: a MethodDecl; self._cur_class is the enclosing class.
        Returns: True when the method's `_ev_method_sig` is in the class's virtual set; False
                 otherwise. The emitter suppresses the `virtual` on a method that is ITSELF an
                 override, which already carries `override` (implicitly virtual).
        Mutates: nothing.
        Fails:   returns False outside a class.
        Errors:  never.
        """
        cls = getattr(self._cur_class, "name", None)
        if cls is None:
            return False
        return _ev_method_sig(m) in self._virtual_sets.get(cls, ())

    def lower_method(self, m, owner: TypeId) -> ir.IrMethod:
        """Does:    lowers a MethodDecl to an IrMethod, with the method's OWN type parameters
                 added to the enclosing class's for its duration, so `T` in its
                 signature or body resolves to a TYPE_PARAM rather than an unknown class name.
        When:    lower_class, lower_namespace and lower_conversions (the host's helpers).
        Expects: m: a MethodDecl. owner: the enclosing type's TypeId; not read.
        Returns: the IrMethod _lower_method_inner builds.
        Mutates: self._type_params, widened and restored afterwards even when lowering raises;
                 the per-method state _lower_method_inner sets.
        Fails:   never.
        Errors:  none of its own; an error lowering the method propagates.

        Seeds scope from params + self fields + named return slots (was expr_typing Scope);
        records the per-method flags on the NODE (was the emitter side maps). pipe_info /
        ref_return_positions are deferred to where their analyzer detection is wired.
        """
        # 3C.0: a METHOD may carry its OWN type params, on top of the
        # enclosing class's. Widen the resolution scope for the duration of this
        # method so `T` in its signature/body resolves to a TYPE_PARAM rather
        # than an unknown class name. Restored in the finally below.
        _saved_tp = self._type_params
        _m_tp = tuple(getattr(m, "type_params", None) or ())
        if _m_tp:
            self._type_params = _saved_tp + _m_tp
        try:
            return self._lower_method_inner(m, _m_tp)
        finally:
            self._type_params = _saved_tp

    def _lower_method_inner(self, m, _m_tp: tuple):
        """Does:    builds the IrMethod: seeds the scope, lowers the parameters and the body, and
                 records the per-method flags on the node.
        When:    lower_method, inside its type-parameter widening.
        Expects: m: a MethodDecl. _m_tp: the method's own type parameters, stored on the node.
        Returns: the IrMethod. With no RETURNS its return type is void, except an AUTO clone(),
                 typed as the enclosing class (its C++ is `Self* clone() override`, the covariant
                 override of `Cloneable* clone() = 0`). An empty AUTO clone() outside a
                 dependency gets the body synthesize_auto_clone_body builds (auto_clone.py). It is
                 a mirror accessor when it is not MODIFY and its first success slot is a MUTABLE
                 REFERENCE.
        Mutates: the per-method state _enter resets; self._cur_member_elem (the element of a
                 template member lifted to a host); self._scope and self._snap_return_names for
                 each named return slot; self._param_by_name, set to the lowered IrParams before
                 the body is walked.
        Fails:   never.
        Errors:  none of its own; an error lowering a parameter or the body propagates.
        """
        # A template class's member lifted to a host reads its class's array cells
        # (methods._lift_to_host): their element is the one it was lifted with.
        self._enter(self._cur_class, m.params, m.return_type)
        self._cur_member_elem = getattr(m, "member_elem", None)
        if m.return_name and self._return_type is not None:
            self._scope[m.return_name] = self._return_type
            self._snap_return_names.add(m.return_name)
        for ex in m.extra_returns or []:
            if ex.name and ex.type:
                self._scope[ex.name] = resolve_typeref(
                    ex.type, self.u, type_params=self._type_params, const_owner=self._const_owner
                )
                self._snap_return_names.add(ex.name)
        rt = self._return_type or ResolvedType(TypeKind.VOID, TypeId("void", None, LANGUAGE_MODULE))
        # AUTO METHOD clone() is written without a RETURNS clause; its synthesised
        # C++ signature is `Self* clone() override` (covariant override of
        # `Cloneable* clone() = 0`). Type the return as the concrete enclosing
        # class so the emitter lowers it to `Cls*`.
        is_auto = getattr(m, "is_auto", False)
        if (
            is_auto
            and m.name == "clone"
            and self._self_type is not None
            and rt.kind is TypeKind.VOID
        ):
            rt = self._self_type
        params = tuple(self.lower_param(p) for p in (m.params or []))
        # register the LOWERED IrParams so the
        # body walk (below) can read a param's value_shape — e.g. a WHEN-IS narrow
        # subject that is a borrowed param.
        self._param_by_name = {p.name: p for p in params}
        _is_modify = _method_is_modify(m)
        # Mirror (borrow-propagating) accessor: a non-MODIFY method whose success
        # return slot is a MUTABLE reference. `rt` is the first success slot for
        # both a bare `RETURNS MUTABLE REFERENCE T` and a pipe-XOR
        # `RETURNS (MUTABLE REFERENCE V value | STATUS s)`, so the test is uniform.
        _is_mirror = (
            rt.kind is TypeKind.REFERENCE and rt.ref_shape is RefShape.MUTABLE and not _is_modify
        )
        body = self._lower_block(m.body)
        # AUTO METHOD clone() { } — the deep copy is synthesized HERE, as EvIR, so
        # it reaches the verifier, the sidecar and every backend like a written
        # body. A dependency's lowering carries signatures
        # only, so it gets none.
        if (
            is_auto
            and m.name == "clone"
            and not body
            and not getattr(self, "_lowering_dep", False)
            and self._self_type is not None
        ):
            from .auto_clone import synthesize_auto_clone_body

            body = synthesize_auto_clone_body(self, _span(m))
        return ir.IrMethod(
            name=m.name,
            params=params,
            return_type=rt,
            return_name=m.return_name or "",
            body=body,
            extra_returns=tuple(self.lower_param(p) for p in (m.extra_returns or [])),
            is_final=getattr(m, "is_final", False),
            is_abstract=getattr(m, "is_abstract", False),
            is_override=self._is_override(m),
            is_base_virtual=self._needs_base_virtual(m),
            is_modify=_is_modify,
            is_mirror_accessor=_is_mirror,
            is_internal=getattr(m, "is_internal", False),
            is_auto=is_auto,
            type_params=_m_tp,  # 3C.0 — method-level generics
            is_private=getattr(m, "is_private", False),
            is_protected=getattr(m, "is_protected", False),
            descriptors=tuple(getattr(m, "descriptors", None) or ()),
            span=_span(m),
        )

    # ── decl-piece builders ──────────────────────────────────────────────────
    def _enter(self, cls, params, return_type=None):
        """Does:    resets the per-method construction state and seeds the scope from the method's
                 parameters, the enclosing class's fields and the self type (mirrors
                 expr_typing.type_program's per-method Scope).
        When:    lower_class (for the CLEANUP, fields only), lower_namespace, _lower_method_inner,
                 lower_init and lower_conversion_op.
        Expects: cls: the enclosing ClassDecl, or None in a free-function context (a conversion
                 operator). params: the AST Params, or None. return_type: the return TypeRef, or
                 None.
        Returns: nothing.
        Mutates: self: _scope (each parameter's type; a VARIADIC parameter is typed as the array
                 it is received as), _scope_frames, _flipped_locals, _snap_return_names,
                 _ref_locals and _cur_member_elem emptied; _params and _param_order from
                 `params`; _param_by_name emptied (the caller fills it with the lowered
                 IrParams); _lambda_param_types (a LAMBDA parameter's inferred
                 signature); _fields; _const_field_names (CONSTANT fields, read as `Class::NAME`);
                 _self_type (None with no class); _return_type.
        Fails:   never.
        Errors:  none of its own; an error in resolve_typeref propagates.
        """
        self._scope = {}
        self._cur_member_elem = None  # set by _lower_method_inner for a lifted member
        self._scope_frames = []  # reset per method/init — _lower_block pushes a frame per block
        self._flipped_locals = set()  # L-8 OWNING→HANDLE flip: locals now read as a handle
        self._snap_return_names = set()  # named-return slot(s) — excluded from _capture_scope
        self._params = {p.name for p in (params or [])}
        self._param_order = tuple(p.name for p in (params or []))
        # `_param_by_name` holds LOWERED IrParams (ref_shape/owns) —
        # NOT the AST `Param`s passed here — so it is populated by the caller AFTER
        # `lower_param`, before the body is walked. Reset to empty here.
        self._param_by_name = {}
        self._ref_locals = set()  # per-method reset
        # A `LAMBDA`-typed param's INFERRED signature
        # (`p.type.lambda_param_types`, ast_nodes.py) is AST-only — resolving
        # it into `p.type`'s ResolvedType (type_resolution.py `LAMBDA` arm)
        # drops it, so a bare invoke of the param later (`f(5)`) had no
        # declared param types to check a call argument against. Kept
        # alongside `_scope` rather than folded into it: most params carry no
        # such signature, and `_scope`'s value is a plain ResolvedType.
        self._lambda_param_types: dict = {}
        for p in params or []:
            # A VARIADIC `opaque... args` is declared by its element but received
            # as an array (`EvArray<_Opaque> args`), so INSIDE the body its name is
            # the array. `IrParam.type` keeps the element — the emitter spells the
            # array from `variadic` — but a body VarRef typed as the element could
            # not be handed to a `REFERENCE opaque[]` slot: normalize_shapes' array
            # bridge never sees an array (DynamicString.format).
            _bt = p.type
            if (
                getattr(p, "variadic", False)
                and _bt is not None
                and not getattr(_bt, "is_array", False)
            ):
                import dataclasses

                _bt = dataclasses.replace(_bt, is_array=True)
            self._scope[p.name] = resolve_typeref(
                _bt, self.u, type_params=self._type_params, const_owner=self._const_owner
            )
            _lpts = getattr(p.type, "lambda_param_types", None)
            if _lpts:
                self._lambda_param_types[p.name] = tuple(
                    resolve_typeref(
                        _lt, self.u, type_params=self._type_params, const_owner=self._const_owner
                    )
                    for _lt in _lpts
                )
        self._fields = {
            f.name: resolve_typeref(
                f.type, self.u, type_params=self._type_params, const_owner=self._const_owner
            )
            for f in (getattr(cls, "fields", []) or [])
        }
        # CONSTANT fields are static — a bare in-body reference resolves to
        # `Class::NAME`, not `this->NAME`.
        self._const_field_names = {
            f.name for f in (getattr(cls, "fields", []) or []) if getattr(f, "is_constant", False)
        }
        if cls is not None:
            self_tref = _AstTypeRef(cls.name, params=[_AstTypeRef(tp) for tp in self._type_params])
            self._self_type = resolve_typeref(
                self_tref, self.u, type_params=self._type_params, const_owner=self._const_owner
            )
        else:
            self._self_type = None  # free-function context (conversion op) — no self
        self._return_type = (
            resolve_typeref(
                return_type, self.u, type_params=self._type_params, const_owner=self._const_owner
            )
            if return_type is not None
            else None
        )

    def lower_param(self, p) -> ir.IrParam:
        """Does:    lowers an AST Param to an IrParam.
        When:    _lower_method_inner, lower_init, lower_foreign_bind, lower_conversion_op and
                 lower_method_sig, for parameters and extra return slots; tests.
        Expects: p: a Param; its type is read in the current type parameters and constant
                 owner.
        Returns: an IrParam: the resolved type, `variadic`, the ref shape from its REFERENCE /
                 MUTABLE REFERENCE flags, `owns` and `is_load`.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error in resolve_typeref propagates.
        """
        return ir.IrParam(
            name=p.name,
            type=resolve_typeref(
                p.type, self.u, type_params=self._type_params, const_owner=self._const_owner
            ),
            variadic=getattr(p, "variadic", False),
            ref_shape=_ref_shape(
                getattr(p, "is_reference", False), getattr(p, "is_mutable_reference", False)
            ),
            owns=getattr(p, "owns", False),
            is_load=getattr(p, "is_load", False),
        )

    def lower_field(self, f) -> ir.IrField:
        """Does:    lowers a field declaration to an IrField.
        When:    lower_class, lower_namespace and lower_conversions (constants), lower_struct,
                 lower_union and lower_foreign_type_bind; auto_clone._clone_fields.
        Expects: f: a field declaration; its type is read in the current type parameters and
                 constant owner.
        Returns: an IrField. A CONSTANT carries its value, lowered against the field's type. A
                 SHARED reference field is re-shaped to RefShape.SHARED: SHARED is a field
                 modifier, not on the TypeRef, and a shared reference is a STRONG `_ev_shared<T>`
                 handle that retains its referent (arcOutlivesSmoke Subscription.channelRef).
                 PRIVATE, PROTECTED and DERIVED (I.P.d, never travels) come from the modifiers. A
                 `FOREIGN BIND CONSTANT` member is named `_ev_fbc_<name>`.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error lowering the type or the constant's value propagates.

        A `FOREIGN BIND CONSTANT` member's value is the C macro of its own name, which makes the
        Envzn name unusable as a C++ member name (`Limits::INT8_MIN` is rewritten before clang
        sees a declaration), so it is emitted as `_ev_fbc_<name>` INSIDE the namespace: owned by
        its declarer, never hoisted to module scope where two declarers of one C name collide.
        """
        t = resolve_typeref(
            f.type, self.u, type_params=self._type_params, const_owner=self._const_owner
        )
        cval = None
        if getattr(f, "is_constant", False) and getattr(f, "constant_value", None) is not None:
            cval = self.lower_expr(f.constant_value, t)
        mods = getattr(f, "modifiers", []) or []
        rshape = _ref_shape(
            getattr(f, "is_reference", False), getattr(f, "is_mutable_reference", False)
        )
        # `SHARED MUTABLE REFERENCE T` field (ARC co-ownership): SHARED is a field
        # modifier, not on the TypeRef, so resolve_typeref lowered it as plain
        # MUTABLE (raw `T*`). A shared reference is a STRONG `_ev_shared<T>` handle
        # that RETAINS the referent — the channel outlives its broker
        # (arcOutlivesSmoke Subscription.channelRef). Re-shape to SHARED so
        # cxx_emit/type_lowering.lower_reference emits `_ev_shared<T>`, driven here
        # by the explicit SHARED field marker.
        if "SHARED" in mods and t.kind is TypeKind.REFERENCE:
            import dataclasses as _dc

            t = _dc.replace(t, ref_shape=RefShape.SHARED)
            rshape = RefShape.SHARED
        # A `FOREIGN BIND CONSTANT` member of a NAMESPACE is a constant whose
        # value is the C macro of its own name. The macro makes the Envzn name
        # unusable as a C++ member name (`Limits::INT8_MIN` is rewritten before
        # clang sees a declaration), so the member is emitted as `_ev_fbc_<name>`
        # INSIDE the namespace — owned by its declarer, never hoisted to module
        # scope where two declarers of the same C name would collide.
        is_foreign_bind = getattr(f, "is_foreign_bind", False)
        return ir.IrField(
            name=f.name,
            type=t,
            ref_shape=rshape,
            is_constant=getattr(f, "is_constant", False),
            constant_value=cval,
            is_internal=getattr(f, "is_internal", False),
            is_private=("PRIVATE" in mods),
            is_protected=("PROTECTED" in mods),
            is_derived=("DERIVED" in mods),  # I.P.d — never travels
            is_foreign_bind=is_foreign_bind,
            symbol=(f"_ev_fbc_{f.name}" if is_foreign_bind else None),
            span=_span(f),
        )

    def lower_init(self, ii, cls) -> ir.IrInit:
        """Does:    lowers an INIT to an IrInit, stating the parent's no-argument INIT call that an
                 INIT with no SUPER makes (I.K.v(b)), so a backend without C++'s implicit base
                 construction sees it.
        When:    lower_class, for the INIT and each extra INIT.
        Expects: ii: the INIT declaration. cls: the enclosing ClassDecl.
        Returns: the IrInit. Its body starts with an implicit IrSuperInit when the class EXTENDS
                 a parent, the body has no SUPER, and it is not a dependency's signature-only
                 INIT.
        Mutates: the per-method state _enter resets; self._param_by_name, set to the lowered
                 IrParams before the body is walked.
        Fails:   never.
        Errors:  none of its own; an error lowering a parameter or the body propagates.

        A dependency's INIT lowered from its `.headers` has no body, so whether it wrote a SUPER
        is unknown there, not "no". Stating an implicit SUPER() made the body non-empty, so the
        flat INIT chain never read the real body from the sidecar (`_FlatWorld._hydrate`), and a
        module class EXTENDS MathError lost MathError's `SUPER(message)`.
        """
        self._enter(cls, ii.params)
        params = tuple(self.lower_param(p) for p in (ii.params or []))
        self._param_by_name = {p.name: p for p in params}  # before the body walk
        body = self._lower_block(ii.body)
        # An INIT with no SUPER still calls the parent's no-argument INIT
        # (I.K.v(b)); state that call so a backend without C++'s implicit base
        # construction sees it.
        # NOT for a dependency's INIT lowered from its `.headers` (signature only,
        # no body): whether it wrote a SUPER is unknown there, not "no". Stating an
        # implicit SUPER() made the body non-empty, so the flat INIT chain never
        # read the real body from the sidecar (`_FlatWorld._hydrate`) and a module
        # class EXTENDS MathError lost MathError's `SUPER(message)`.
        signature_only = getattr(self, "_lowering_dep", False) and not ii.body
        if (
            class_parent_ref(cls) is not None
            and not signature_only
            and not any(isinstance(s, ir.IrSuperInit) for s in body)
        ):
            body = (
                ir.IrSuperInit(
                    args=(), target=self._super_target(()), implicit=True, span=_span(ii)
                ),
            ) + body
        return ir.IrInit(params=params, body=body, span=_span(ii))

    def lower_foreign_bind(self, fb) -> ir.IrForeignBind:
        """Does:    lowers a ForeignDecl (FOREIGN BIND) to an IrForeignBind: a bodyless C-function
                 binding, shaped like lower_method_sig plus the SETS_ERRNO and owned-return
                 markers. It lowers to a direct call of the bare C symbol with no wrapper.
        When:    _lower_module_body, for each of program.foreigns.
        Expects: fb: the ForeignDecl.
        Returns: the IrForeignBind; void with no return type. The SETS_ERRNO sentinel is None
                 when absent, an IrEmpty (a pointer return's NULL) for EMPTY, an int32 IrIntLit
                 for the raw int the parser stores, and otherwise the lowered expression.
        Mutates: self._type_params, _scope, _params, _param_order, _fields, _param_by_name and
                 _ref_locals, reset to empty.
        Fails:   never.
        Errors:  none of its own; an error lowering a type or the sentinel propagates.
        """
        self._type_params = ()
        self._scope = {}
        self._params = set()
        self._param_order = ()
        self._fields = {}
        self._param_by_name = {}
        self._ref_locals = set()
        rt = (
            resolve_typeref(fb.return_type, self.u)
            if getattr(fb, "return_type", None) is not None
            else ResolvedType(TypeKind.VOID, TypeId("void", None, LANGUAGE_MODULE))
        )
        # SETS_ERRNO sentinel: the parser stores the raw comparison literal (an
        # int, rendered as `if (_r == {sentinel})`), NOT an AST expr. Wrap an int
        # as an IrIntLit so the node's IrExpr field holds a typed literal the
        # emitter can render.
        _sent = getattr(fb, "sets_errno_sentinel", None)
        sentinel: ir.IrExpr | None
        if _sent is None:
            sentinel = None
        elif _sent == "EMPTY":
            sentinel = ir.IrEmpty(type=rt, span=_span(fb))  # a pointer return's NULL
        elif isinstance(_sent, int) and not isinstance(_sent, bool):
            sentinel = ir.IrIntLit(value=_sent, type=self._lit("int32"), span=_span(fb))
        else:
            sentinel = self.lower_expr(_sent)
        return ir.IrForeignBind(
            name=fb.name,
            params=tuple(self.lower_param(p) for p in (fb.params or [])),
            return_type=rt,
            return_name=getattr(fb, "return_name", "") or "",
            extra_returns=tuple(self.lower_param(p) for p in (fb.extra_returns or [])),
            sets_errno_sentinel=sentinel,
            owned_return=getattr(fb, "owned_return", None),
            # DEAD-CANDIDATE 2026-12-12 — a FOREIGN Dictionary return is expanded into ordinary
            # statements by analyze/foreign_marshal.py (I.N(h.xi)), so `marshal_impl` is never
            # stamped; remove after a clean full-suite run.
            # marshal_impl=(
            #     resolve_typeref(fb.marshal_impl, self.u)
            #     if getattr(fb, "marshal_impl", None) is not None
            #     else None
            # ),
            # the C prototype `check_against_c_catalog` checked the binding against
            c_params=tuple(getattr(fb, "c_params", None) or ()),
            c_return=getattr(fb, "c_return", None),
            # a generic bind's `LAYOUT OF T` / `ELEMENT OF T`: each call fills them
            type_params=tuple(getattr(fb, "type_params", None) or ()),
            facts=tuple(
                ir.ForeignFact(
                    pos=f.fact_pos,
                    kind=f.fact,
                    type=ResolvedType(
                        TypeKind.TYPE_PARAM, TypeId(f.type.name, None, TEMPLATE_MODULE)
                    ),
                )
                for f in (getattr(fb, "facts", None) or ())
            ),
            returns_ref=_ref_shape(
                getattr(fb, "returns_is_reference", False),
                getattr(fb, "returns_is_mutable_reference", False),
            ),
            span=_span(fb),
        )

    def lower_conversions(self, cv) -> ir.IrConversions:
        """Does:    lowers a ConversionsDecl to an IrConversions: a CONVERSIONS host lowers to a
                 C++ namespace of free-function operators.
        When:    _lower_module_body, for each of program.conversions.
        Expects: cv: the ConversionsDecl.
        Returns: the IrConversions: the host's TypeId (minted once and stored), its operators,
                 its helper methods, and its CONSTANT fields (I.D.viii.d),
                 lowered as a NAMESPACE lowers its constants.
        Mutates: self._conv_host, set to the host while lowering (so an implicit-self sibling
                 call routes as an unqualified free call) and restored afterwards even when
                 lowering raises; self._cur_class and self._type_params, cleared for each helper;
                 the per-method state the operators and helpers set.
        Fails:   never.
        Errors:  none of its own; an error lowering an operator or helper propagates.
        """
        # A CONVERSIONS host is a free-function namespace, not a class — implicit-
        # self sibling-helper calls inside the operator/helper bodies must route as
        # unqualified free calls (no self to type against). _conv_host flags that
        # context for _lower_MethodCallExpr.
        prev_host = self._conv_host
        host_id = self.u.type_id(cv.name)  # computed ONCE, now also STORED
        self._conv_host = host_id
        try:
            ops = tuple(
                self.lower_conversion_op(op, cv.name, host_id.module or "")
                for op in (cv.operators or [])
            )
            helpers = []
            for h in cv.methods or []:  # helpers are the host's methods
                self._cur_class = None
                self._type_params = ()
                helpers.append(self.lower_method(h, host_id))
            # CONSTANT fields (I.D.viii.d): the host's only
            # data, lowered exactly as a NAMESPACE lowers its constants.
            constants = tuple(self.lower_field(f) for f in (cv.fields or []))
        finally:
            self._conv_host = prev_host
        # `id` is not new information — this TypeId was already built twice here and
        # discarded both times, while `decl_conversions.py` re-derived a third from
        # the bare name. One mint, one store.
        return ir.IrConversions(
            id=host_id,
            name=cv.name,
            operators=ops,
            helpers=tuple(helpers),
            constants=constants,
            span=_span(cv),
        )

    def lower_conversion_op(self, op, ns: str = "", module: str = "") -> ir.IrConversionOp:
        """Does:    lowers a ConversionOp to an IrConversionOp: a free function with the single
                 FROM source parameter in scope and no self or fields.
        When:    lower_conversions, for each operator.
        Expects: op: the ConversionOp. ns / module: the name and module of its CONVERSIONS host,
                 which every call through it is stamped with ("" by default).
        Returns: the IrConversionOp, its return type void when it declares none, its C++
                 function name from _conv_fn_name.
        Mutates: self._cur_class (None), self._type_params (()), the per-method state _enter
                 resets, self._scope for each named return slot, and self._param_by_name, set
                 to the lowered FROM parameter before the body is walked.
        Fails:   never.
        Errors:  none of its own; an error lowering the parameter or body propagates.
        """
        self._cur_class = None
        self._type_params = ()
        self._enter(None, [op.from_param], op.return_type)
        if op.return_name and self._return_type is not None:
            self._scope[op.return_name] = self._return_type
        for ex in op.extra_returns or []:
            if ex.name and ex.type:
                self._scope[ex.name] = resolve_typeref(ex.type, self.u)
        rt = self._return_type or ResolvedType(TypeKind.VOID, TypeId("void", None, LANGUAGE_MODULE))
        from_param = self.lower_param(op.from_param)
        self._param_by_name = {from_param.name: from_param}  # before the body walk
        return ir.IrConversionOp(
            kind=op.kind,
            from_param=from_param,
            return_type=rt,
            return_name=op.return_name or "",
            body=self._lower_block(op.body),
            is_pipe_return=getattr(op, "return_is_pipe", False),
            extra_returns=tuple(self.lower_param(p) for p in (op.extra_returns or [])),
            span=_span(op),
            fn=_conv_fn_name(op),
            ns=ns,
            module=module,
        )

    def lower_foreign_constant(self, fc) -> ir.IrForeignConstant:
        """Does:    lowers a ForeignConstantDecl (FOREIGN BIND CONSTANT) to an IrForeignConstant:
                 a single C integer constant, lowered to a link-time macro-shim symbol of the
                 bound primitive type.
        When:    _lower_module_body, for each of program.foreign_constants.
        Expects: fc: the ForeignConstantDecl.
        Returns: the IrForeignConstant: its name and resolved type.
        Mutates: self._type_params, set to ().
        Fails:   never.
        Errors:  none of its own; an error in resolve_typeref propagates.
        """
        self._type_params = ()
        return ir.IrForeignConstant(
            name=fc.name, type=resolve_typeref(fc.type, self.u), span=_span(fc)
        )

    def lower_foreign_type_bind(self, ft) -> ir.IrForeignTypeBind:
        """Does:    lowers a ForeignTypeBindDecl (FOREIGN_TYPE BIND) to an IrForeignTypeBind: an
                 opaque handle (a newtype over `opaque`, `void*`) or a concrete C type bound by
                 pointer (`<cpp_type> *`), with any declared C-member fields.
        When:    _lower_module_body, for each of program.foreign_type_binds.
        Expects: ft: the ForeignTypeBindDecl.
        Returns: the IrForeignTypeBind: `concrete` when its kind is "concrete", its C++ pointee
                 type, and its lowered fields.
        Mutates: self._type_params, _scope, _params, _param_order, _fields, _param_by_name and
                 _ref_locals, reset to empty.
        Fails:   never.
        Errors:  none of its own; an error lowering a field propagates.
        """
        self._type_params = ()
        self._scope = {}
        self._params = set()
        self._param_order = ()
        self._fields = {}
        self._param_by_name = {}
        self._ref_locals = set()
        flds = tuple(self.lower_field(f) for f in (getattr(ft, "fields", []) or []))
        return ir.IrForeignTypeBind(
            id=self.u.type_id(ft.name),
            concrete=(getattr(ft, "kind", None) == "concrete"),
            cpp_pointee=getattr(ft, "cpp_type", None),
            fields=flds,
            span=_span(ft),
        )

    def lower_interface(self, i) -> ir.IrInterface:
        """Does:    lowers an InterfaceDecl to an IrInterface: its method signatures, parent
                 interfaces (as ids and resolved), type parameters, template identity and
                 instantiation site.
        When:    _lower_module_body, for each of program.interfaces.
        Expects: i: the InterfaceDecl.
        Returns: the IrInterface.
        Mutates: self._type_params, set to the interface's while its signatures are lowered and
                 reset to () at the end.
        Fails:   never.
        Errors:  none of its own; an error lowering a signature propagates.
        """
        self._type_params = tuple(i.type_params or ())
        sigs = tuple(self.lower_method_sig(s) for s in (i.methods or []))
        node = ir.IrInterface(
            id=self.u.type_id(i.name),
            methods=sigs,
            extends=tuple(self._edge_id(i, parent) for parent in interface_parent_refs(i)),
            extends_resolved=self._resolve_edges(i, interface_parent_refs(i)),
            type_params=tuple(i.type_params or ()),
            template_id=_template_identity(i),
            instantiated_from=_instantiation_site(i),
            span=_span(i),
        )
        self._type_params = ()
        return node

    def lower_method_sig(self, s) -> ir.IrMethodSig:
        """Does:    lowers an interface's method signature to an IrMethodSig.
        When:    lower_interface, for each method.
        Expects: s: the method signature declaration; its types are read in the current type
                 parameters.
        Returns: the IrMethodSig, its return type void when it declares none. It is a mirror
                 accessor (same rule as lower_method) when it is not MODIFY and its primary return
                 is a MUTABLE REFERENCE: the interface emit needs this to generate the two
                 pure-virtual forms matching each concrete override.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error lowering a type propagates.
        """
        rt = (
            resolve_typeref(
                s.return_type, self.u, type_params=self._type_params, const_owner=self._const_owner
            )
            if getattr(s, "return_type", None) is not None
            else ResolvedType(TypeKind.VOID, TypeId("void", None, LANGUAGE_MODULE))
        )
        _is_modify = getattr(s, "is_modify", False)
        # Mirror accessor (same rule as lower_method): a non-MODIFY method whose
        # primary return is a MUTABLE REFERENCE. The interface emit needs this so
        # it generates two pure-virtual forms matching each concrete override.
        _is_mirror = (
            rt.kind is TypeKind.REFERENCE and rt.ref_shape is RefShape.MUTABLE and not _is_modify
        )
        return ir.IrMethodSig(
            name=s.name,
            params=tuple(self.lower_param(p) for p in (s.params or [])),
            return_type=rt,
            return_name=getattr(s, "return_name", "") or "",
            extra_returns=tuple(self.lower_param(p) for p in (s.extra_returns or [])),
            is_pipe_return=getattr(s, "return_is_pipe", False),
            is_modify=_is_modify,
            is_mirror_accessor=_is_mirror,
        )

    def lower_struct(self, st) -> ir.IrStruct:
        """Does:    lowers a StructDecl to an IrStruct.
        When:    _lower_module_body, and lower_class / lower_namespace for a PRIVATE nested STRUCT.
        Expects: st: the StructDecl.
        Returns: the IrStruct: its fields, type parameters, boundary-POD flag, all-blittable flag,
                 and its nested GROUP / ENUM declarations, which render inside the struct body
                 before the fields so a field can name them bare.
        Mutates: self._type_params, set to the struct's while it is lowered and reset to () at
                 the end.
        Fails:   never.
        Errors:  none of its own; an error lowering a member propagates.
        """
        self._type_params = tuple(st.type_params or ())
        fields = tuple(self.lower_field(f) for f in (st.fields or []))
        # Nested GROUP / ENUM decls render inside the struct body
        # (before the fields) so a field can reference them by bare name.
        nested: list = []
        for nd in getattr(st, "nested_decls", []) or []:
            kind = type(nd).__name__
            if kind == "GroupDecl":
                nested.append(self.lower_group(nd))
            elif kind == "EnumDecl":
                nested.append(self.lower_enum(nd))
        node = ir.IrStruct(
            id=self.u.type_id(st.name),
            fields=fields,
            type_params=tuple(st.type_params or ()),
            is_boundary_pod=getattr(st, "is_boundary_pod", False),
            nested_types=tuple(nested),
            all_type_params_blittable=qualifier_forces_all_blittable(
                getattr(st, "qualifier", None), tuple(st.type_params or ())
            ),
            span=_span(st),
        )
        self._type_params = ()
        return node

    def lower_union(self, un) -> ir.IrUnion:
        """Does:    lowers a UnionDecl to an IrUnion: like a fieldset, but with no nested
                 declarations, type parameters or boundary-POD flag; POD arms only.
        When:    _lower_module_body, for each of program.unions.
        Expects: un: the UnionDecl.
        Returns: the IrUnion: its id and lowered arms. The enclosing value class owns
                 the discriminant.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error lowering an arm propagates.
        """
        # a UNION lowers like a fieldset, but no nested decls / type
        # params / boundary-POD — POD arms only. The enclosing value-class
        # owns the discriminant.
        fields = tuple(self.lower_field(f) for f in (un.fields or []))
        return ir.IrUnion(id=self.u.type_id(un.name), fields=fields, span=_span(un))

    def lower_enum(self, en) -> ir.IrEnum:
        """Does:    lowers an EnumDecl to an IrEnum.
        When:    _lower_module_body, lower_class / lower_namespace (a PRIVATE nested ENUM) and
                 lower_struct (a nested ENUM).
        Expects: en: the EnumDecl; its `raw_values` is always populated (explicit, or 1-indexed
                 auto-increment).
        Returns: the IrEnum: its cases, each case's value (so the emitter renders `CASE = N`; ()
                 when some case has none), and the backing integer primitives.enum_backing picks
                 over those values, or over 1..n without them.
        Mutates: nothing.
        Fails:   never.
        Errors:  IrBuildError when a case value lies outside int64. The parser refuses that
                 first (E1021 out_of_range), so it is a compiler bug; driver/stage_guard turns
                 the exception into E9039, fatal, so the build fails.
        """
        raw = getattr(en, "raw_values", {}) or {}
        cases = tuple(en.cases or [])
        # raw_values is always populated (explicit or 1-indexed auto-increment);
        # carry each case's value so the emitter renders `CASE = N`.
        values = tuple(raw[c] for c in cases) if all(c in raw for c in cases) else ()
        backing = primitives.enum_backing(values or range(1, len(cases) + 1))
        if backing is None:
            # The parser refuses a case outside int64 (E1021 out_of_range).
            raise IrBuildError(f"ENUM {en.name} has a case value outside int64", node=en)
        return ir.IrEnum(
            id=self.u.type_id(en.name), cases=cases, values=values, span=_span(en), backing=backing
        )

    def lower_group(self, g) -> ir.IrGroup:
        """Does:    lowers a GroupDecl to an IrGroup, resolving each member name to a ResolvedType
                 so the emitter lowers a primitive member (`int32` to `int32_t`) like bin's
                 `emit_type`.
        When:    _lower_module_body, and lower_struct for a nested GROUP.
        Expects: g: the GroupDecl; a member's `mod::` qualifier is stored apart and read through
                 `member_namespace`.
        Returns: the IrGroup: its id, each member's TypeId and each member's ResolvedType.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error in resolve_typeref propagates.
        """
        # Resolve each member name to a ResolvedType so the emitter lowers
        # primitive members (`int32` → `int32_t`) like any other primitive.
        # A member's `mod::` qualifier is stored apart.
        member_types = tuple(
            resolve_typeref(
                _AstTypeRef(m, namespace=g.member_namespace(index)),
                self.u,
                type_params=self._type_params,
                const_owner=self._const_owner,
            )
            for index, m in enumerate(g.members or [])
        )
        return ir.IrGroup(
            id=self.u.type_id(g.name),
            members=tuple(
                self.u.type_id(m, g.member_namespace(index))
                for index, m in enumerate(g.members or [])
            ),
            member_types=member_types,
            span=_span(g),
        )

    # ── statements (exhaustive dispatch) ─────────────────────────────────────
    # The surface statement forms lower to their IR shapes, the pipe-`$=` and
    # LHS-`CreateExpr` forms through their desugars. Block-local VarDecls are scoped
    # (save/restore) so they don't leak past their block — mirroring expr_typing's
    # per-block Scope.
    def lower_stmt(self, s) -> ir.IrStmt:
        """Does:    lowers one statement through the exhaustive _STMT_DISPATCH table.
        When:    lower_stmt's _lower_block and its C-style FOR (init and step); lower_expr's
                 _lower_LambdaExpr, for a block lambda's body.
        Expects: s: an AST statement node.
        Returns: what the statement's `_lower_<Node>` returns: an IrStmt, or a tuple of them for
                 a statement that lowers to several (_flat splices those).
        Mutates: self._label_chain: a labelled loop or block pushes its LABEL for whatever it
                 encloses (SNAPSHOT / STACKTRACE print it) and pops it afterwards, even when
                 lowering raises. BREAK / CONTINUE carry a label only to NAME a target, so they
                 push nothing. The state the statement's lowerer sets.
        Fails:   never.
        Errors:  KeyError for a statement type with no row in _STMT_DISPATCH: a compiler bug,
                 never a user error. An error in the statement's lowerer propagates.
        """
        # A labelled loop or block puts its LABEL on the lexical chain for whatever
        # it encloses (SNAPSHOT / STACKTRACE print it). BREAK / CONTINUE carry a
        # label too, but only to NAME a target — they enclose nothing.
        label = getattr(s, "label", None) if type(s).__name__ not in _LABEL_REFERENCES else None
        if not label:
            return _STMT_DISPATCH[type(s).__name__](self, s)
        self._label_chain.append(label)
        try:
            return _STMT_DISPATCH[type(s).__name__](self, s)
        finally:
            self._label_chain.pop()

    # ── expressions (exhaustive dispatch; returns a typed IrExpr) ────────────
    # 46b: each builder lowers its children and reads its OWN type from the
    # analyzer (self._etype). `ctx_type` threads the contextual slot type down to
    # the `?`-sentinel literals (EMPTY/NONE) and to was_shortcut CREATE — the only
    # nodes whose type comes from their position, not themselves.
    # DEAD-CANDIDATE 2026-12-03 — _is_number_t, _is_complex_t and _is_decimal_t have no caller in
    # compiler/, evc or tests (grep finds only their definitions). Remove after a clean full run:
    # def _is_number_t(self, t) -> bool:
    #     """Does:    tests whether a type is the `number` primitive (value-class-backed).
    #     When:    no live caller in compiler/ or evc.
    #     Expects: t: a ResolvedType, or None.
    #     Returns: True for the PRIMITIVE `number`; False otherwise, None included.
    #     Mutates: nothing.
    #     Fails:   never.
    #     Errors:  never.
    #     """
    #     return (
    #         t is not None
    #         and t.kind is TypeKind.PRIMITIVE
    #         and t.decl is not None
    #         and t.decl.name == "number"
    #     )
    #
    # def _is_complex_t(self, t) -> bool:
    #     """Does:    tests whether a type is `complex`: the PRIMITIVE surface (a `complex` variable
    #              or parameter) or its backing VALUE_CLASS `Complex` (the type a ComplexLit or
    #              IrCreate carries).
    #     When:    no live caller in compiler/ or evc.
    #     Expects: t: a ResolvedType, or None.
    #     Returns: True for either form, so `(3+4im) * (1+2im)` (two VALUE_CLASS operands) and
    #              `complex c; c * (1+2im)` both count; False otherwise, None included.
    #     Mutates: nothing.
    #     Fails:   never.
    #     Errors:  never.
    #     """
    #     if t is None or t.decl is None:
    #         return False
    #     if t.kind is TypeKind.PRIMITIVE and t.decl.name == "complex":
    #         return True
    #     return t.kind is TypeKind.VALUE_CLASS and t.decl.name == "Complex"
    #
    # def _is_decimal_t(self, t) -> bool:
    #     """Does:    tests whether a type is `decimal128`: the PRIMITIVE surface (a `decimal128`
    #              variable, parameter or literal) or its backing VALUE_CLASS `Decimal128` (the type
    #              an arithmetic result or IrCreate carries).
    #     When:    no live caller in compiler/ or evc.
    #     Expects: t: a ResolvedType, or None.
    #     Returns: True for either form, so a chained `(a + b) * c` counts; False otherwise, None
    #              included.
    #     Mutates: nothing.
    #     Fails:   never.
    #     Errors:  never.
    #     """
    #     if t is None or t.decl is None:
    #         return False
    #     if t.kind is TypeKind.PRIMITIVE and t.decl.name == "decimal128":
    #         return True
    #     return t.kind is TypeKind.VALUE_CLASS and t.decl.name == "Decimal128"

    def _widen_into_number(self, inner: ir.IrExpr, src) -> ir.IrExpr | None:
        """Does:    wraps an int* / float* scalar as the exact-typed
                 `Number(static_cast<int64_t|uint64_t|double>(inner))` construction, so the
                 Number constructor is selected unambiguously (the bare int-to-Number conversion
                 is otherwise ambiguous).
        When:    lower_expr, in a `number` context; _widen_into_complex, for the real part; and
                 lower_expr's _widen_operand, for an operator's planned widen; tests.
        Expects: inner: the lowered source expression. src: its AST node, for the span.
        Returns: an IrCreate of Number over an IrPrimCast, naming the INIT it chose
                 (`init_params`), since Number's int64 / uint64 / float64 INITs are all arity 1.
                 uint64 takes the uint64 arm (the one integer source that can exceed int64; the
                 classifying ctor value-classifies it, the unsigned overflow arm); every other
                 integer takes int64; a float takes float64.
        Mutates: nothing.
        Fails:   returns None when `inner` is not a widen-in source: not a primitive, already a
                 `number` (no double-wrap), or not numeric. The analyzer is the legality gate;
                 this only chooses the lowering.
        Errors:  never.
        """
        it = getattr(inner, "type", None)
        if it is None or it.kind is not TypeKind.PRIMITIVE or it.decl is None:
            return None
        if it.decl.name == "number":
            return None  # already a number — no double-wrap
        p = primitives.get(it.decl.name)
        if p is None:
            return None
        if it.decl.name == "uint64":
            # uint64 is the one integer source that can exceed the int64 arm, so it
            # routes to Number(uint64_t) — the classifying ctor value-classifies it
            # INTEGER (≤int64_max) or UNSIGNED. Every other int (incl. uint8..uint32,
            # which fit int64) stays the int64_t arm.
            scalar = "uint64"
        elif p.kind in ("signed_int", "unsigned_int"):
            scalar = "int64"
        elif p.kind == "float":
            scalar = "float64"
        else:
            return None
        ncls = self._lit("Number")  # the Number value-class type
        cast = ir.IrPrimCast(value=inner, type=self._lit(scalar), span=_span(src))
        # This phase CHOSE the constructor — the arm the cast names — so it says so
        # (IrCreate.init_params): Number's int64 / uint64 / float64 INITs are all
        # arity 1, and no later pass should have to rank them to find it again.
        return ir.IrCreate(
            cls=ncls.decl,
            type_args=(),
            args=(cast,),
            type=ncls,
            span=_span(src),
            init_params=(self._lit(scalar),),
        )

    def _widen_into_complex(self, inner: ir.IrExpr, src) -> ir.IrExpr | None:
        """Does:    widens a real source (int*, float* or `number`) into `complex` as
                 `Complex(number(real), number(0))`: the lossless real-to-complex edge
                 (`complex c = 5` is `(5 + 0im)`).
        When:    lower_expr, in a `complex` context; lower_expr's _widen_operand, for an
                 operator's planned widen.
        Expects: inner: the lowered source expression. src: its AST node, for the span and the
                 authored zero.
        Returns: an IrCreate of Complex whose real part is `inner` (a `number`) or its Number
                 widen, and whose imaginary part is a zero lowered in a `number` context.
        Mutates: nothing.
        Fails:   returns None when `inner` is already `complex` (no double-wrap), is not a
                 primitive, or is not numeric.
        Errors:  none of its own; an error lowering the zero propagates.
        """
        it = getattr(inner, "type", None)
        if it is None or it.kind is not TypeKind.PRIMITIVE or it.decl is None:
            return None
        name = it.decl.name
        if name == "complex":
            return None  # already complex
        p = primitives.get(name)
        is_real_scalar = bool(p and p.kind in ("signed_int", "unsigned_int", "float"))
        if name != "number" and not is_real_scalar:
            return None
        from compiler.evir.build_ir.lower_expr import _authored_zero

        num_ctx = self._lit("number")
        re = inner if name == "number" else self._widen_into_number(inner, src)
        if re is None:
            return None
        im = self.lower_expr(_authored_zero(src), num_ctx)  # imaginary 0, build_ir's own
        ccls = self._lit("Complex")
        return ir.IrCreate(
            cls=ccls.decl,
            type_args=(),
            args=(re, im),
            type=ccls,
            span=_span(src),
            init_params=self._complex_init_params(),
        )

    def _decimal_literal_node(self, e) -> "ir.IrExpr | None":
        """Does:    lowers an int / float LITERAL in a `decimal128` context to an EXACT
                 `Decimal128(coeff, exp)` parsed from the literal's raw lexeme, never via float64,
                 so `decimal128 p = 0.1` is exactly 1/10 (value = coeff x 10^exp).
        When:    lower_expr, in a `decimal128` context, before any widen.
        Expects: e: the AST expression; a negative literal arrives as `-(literal)`, a UnaryExpr
                 over the bare literal, which is unwrapped.
        Returns: an IrCreate of Decimal128 over an int128 coefficient and an int32 exponent,
                 naming its INIT (`Decimal128._init(int128, int32)`, so the stamp pass can name
                 it). A literal with no lexeme uses its
                 value's repr.
        Mutates: nothing.
        Fails:   returns None when `e` is not a literal (a variable widen-in is separate) or its
                 lexeme does not decompose.
        Errors:  never.
        """
        from compiler.common.ast_nodes import (
            INTEGER_LITERALS as _INTEGER_LITERALS,
            FloatLit as _FloatLit,
            UnaryExpr as _UnaryExpr,
        )

        # In expression position a negative literal parses as `-(literal)`
        # (UnaryExpr over the bare literal), so unwrap a leading unary minus.
        sign = 1
        node = e
        if isinstance(node, _UnaryExpr) and getattr(node, "op", None) == "-":
            sign = -1
            node = node.expr
        if not isinstance(node, (*_INTEGER_LITERALS, _FloatLit)):
            return None
        # `text` is the DECIMAL lexeme for every integer node (the lexer
        # normalizes a bit pattern's payload before the token is built).
        text = (getattr(node, "text", "") or "").strip()
        if not text:  # synthetic literal — no lexeme
            text = repr(node.value)
        if text[:1] == "-":
            sign = -sign
            text = text[1:]
        neg = sign < 0
        if text[:1] in ("+", "-"):
            text = text[1:]
        # Exact (coeff, exp) from the raw lexeme — folds any fractional part AND a
        # scientific-notation exponent into the scale, never through float64.
        decomposed = _decompose_decimal_lexeme(text)
        if decomposed is None:
            return None
        coeff, exp = decomposed
        if neg:
            coeff = -coeff
        dcls = self._lit("Decimal128")
        coeff_node = ir.IrIntLit(value=coeff, type=self._lit("int128"), span=_span(e))
        exp_node = ir.IrIntLit(value=exp, type=self._lit("int32"), span=_span(e))
        # The INIT is fixed: `Decimal128._init(int128, int32)` is the one taking a
        # coefficient and a scale, and stating it here is what lets the stamp pass
        # name it.
        return ir.IrCreate(
            cls=dcls.decl,
            type_args=(),
            args=(coeff_node, exp_node),
            type=dcls,
            span=_span(e),
            init_params=self._decimal_init_params(),
        )

    def _widen_into_decimal(self, inner: ir.IrExpr, src) -> "ir.IrExpr | None":
        """Does:    widens an integer scalar (variable or expression) EXACTLY into `decimal128` as
                 `Decimal128((__int128)inner, 0)`.
        When:    lower_expr, in a `decimal128` context; lower_expr's _widen_operand,
                 _widen_decimal_operand and _lower_ConvertExpr (an int `INTO decimal128`).
        Expects: inner: the lowered source expression. src: its AST node, for the span.
        Returns: an IrCreate of Decimal128 over an int128 cast and a zero exponent, naming its
                 INIT.
        Mutates: nothing.
        Fails:   returns None when `inner` is already a decimal128 (no double-wrap), is not an
                 integer primitive, or is wider than 64 bits. A float does NOT widen in
                 (binary-to-decimal is lossy: an explicit `AS` is required). int128 /
                 uint128 can exceed decimal128's 34 digits, so they are INTO-fallible
                 (NumberToDecimal::int128Parts / uint128Parts) and must be explicit, never
                 silently widened in.
        Errors:  never.
        """
        it = getattr(inner, "type", None)
        if it is None or it.kind is not TypeKind.PRIMITIVE or it.decl is None:
            return None
        if it.decl.name == "decimal128":
            return None
        p = primitives.get(it.decl.name)
        if p is None or p.kind not in ("signed_int", "unsigned_int"):
            return None
        # Only ≤64-bit ints widen EXACTLY + implicitly into decimal128 (max ~20
        # digits < 10^34). int128/uint128 can exceed decimal128's 34 digits, so
        # they are INTO-fallible (NumberToDecimal::int128Parts/uint128Parts) and
        # must be explicit — never silently widened in.
        if p.bit_width is not None and p.bit_width > 64:
            return None
        dcls = self._lit("Decimal128")
        cast = ir.IrPrimCast(value=inner, type=self._lit("int128"), span=_span(src))
        exp_node = ir.IrIntLit(value=0, type=self._lit("int32"), span=_span(src))
        return ir.IrCreate(
            cls=dcls.decl,
            type_args=(),
            args=(cast, exp_node),
            type=dcls,
            span=_span(src),
            init_params=self._decimal_init_params(),
        )

    def _complex_init_params(self) -> tuple:
        """Does:    names the parameters of `Complex._init(number re, number imag)`, the INIT every
                 synthesized `complex` CREATE calls.
        When:    _widen_into_complex, and lower_expr's _lower_ComplexLit.
        Expects: nothing.
        Returns: a 2-tuple of the `number` type.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return (self._lit("number"), self._lit("number"))

    def _decimal_init_params(self) -> tuple:
        """Does:    names the parameters of the INIT both synthesized `decimal128` CREATEs call.
        When:    _decimal_literal_node and _widen_into_decimal.
        Expects: nothing.
        Returns: the tuple (int128, int32).
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return (self._lit("int128"), self._lit("int32"))

    def lower_expr(self, e, ctx_type: ResolvedType | None = None) -> ir.IrExpr:
        """Does:    lowers one expression to a typed IrExpr through the exhaustive _EXPR_DISPATCH
                 table, applying the implicit widen INTO `number`, `complex` or `decimal128` its
                 context asks for, and stamps its value shape.
        When:    every lowering of an expression: lower_stmt, lower_expr.py, debug_dump, and the
                 declaration lowerers here (a constant's value, a SETS_ERRNO sentinel).
        Expects: e: an AST expression. ctx_type: the type of the slot it fills, or None; it
                 types the `?`-sentinel literals (EMPTY / NONE) and a was_shortcut CREATE.
        Returns: the IrExpr. EMPTY takes its type from the slot and is never widened. In a `number`
                 / `complex` context the source is lowered with its NATURAL type and widened; in a
                 `decimal128` context a literal is parsed exactly and an integer widened (a float
                 needs an explicit AS). A fixed-shape array flowing into a runtime N-D array slot of
                 the same element and rank becomes its view's `clone()`. The node carries
                 `value_shape` when it is not VALUE.
        Mutates: nothing of its own; the state the expression's lowerer sets.
        Fails:   lowers the source unwidened when a widen does not apply.
        Errors:  IrBuildError ("unresolved type") when the node has no type: THE contract is that
                 build_ir never produces a type-less expression; driver/stage_guard turns it into
                 E9039, fatal, so the build fails. KeyError for an expression type with no row in
                 _EXPR_DISPATCH: a compiler bug, never a user error. An error in the expression's
                 lowerer propagates.
        """
        # `EMPTY` is not a value to widen: it takes its type from the slot, and the
        # widen-INTO paths below re-lower without one. A template's `.value = EMPTY`
        # with `T := decimal128` would lose its only type there.
        if type(e).__name__ == "NoneLit":
            return _EXPR_DISPATCH["NoneLit"](self, e, ctx_type)
        # Widen INTO `number`: lower the source with its NATURAL numeric type
        # (no `number` context — else an int/float literal would absorb the
        # `number` slot type and lose its subtype), then construct a Number
        # from it via an exact-typed cast. All widen-in sites (var init,
        # assignment, args, return) funnel through here, so this is uniform.
        if (
            ctx_type is not None
            and ctx_type.kind is TypeKind.PRIMITIVE
            and ctx_type.decl is not None
            and ctx_type.decl.name == "number"
        ):
            inner = self.lower_expr(e, None)
            wrapped = self._widen_into_number(inner, e)
            return wrapped if wrapped is not None else inner
        # Widen INTO `complex`: a real (int*/float*/number) becomes (real + 0im).
        if (
            ctx_type is not None
            and ctx_type.kind is TypeKind.PRIMITIVE
            and ctx_type.decl is not None
            and ctx_type.decl.name == "complex"
        ):
            inner = self.lower_expr(e, None)
            wrapped = self._widen_into_complex(inner, e)
            return wrapped if wrapped is not None else inner
        # Widen INTO `decimal128`: an int/float LITERAL parses EXACTLY from its
        # lexeme into Decimal128(coeff, exp); an integer scalar widens in as
        # Decimal128((__int128)v, 0). (Float variables require an explicit AS.)
        if (
            ctx_type is not None
            and ctx_type.kind is TypeKind.PRIMITIVE
            and ctx_type.decl is not None
            and ctx_type.decl.name == "decimal128"
        ):
            lit = self._decimal_literal_node(e)
            if lit is not None:
                return lit
            inner = self.lower_expr(e, None)
            wrapped = self._widen_into_decimal(inner, e)
            return wrapped if wrapped is not None else inner
        node = _EXPR_DISPATCH[type(e).__name__](self, e, ctx_type)
        # Fixed→spine widening: a compile-time fixed-shape array (`float64[3,4]`)
        # flowing into a runtime spine `float64[,]` context materializes a runtime
        # _NdArray. Total (same element type + same rank), one-directional — the same
        # widen funnel as the number/complex/decimal cases above.
        if (
            ctx_type is not None
            and ctx_type.kind is TypeKind.NDARRAY
            and node.type is not None
            and node.type.kind is TypeKind.FIXED_NDARRAY
            and node.type.inner == ctx_type.inner
            and len(node.type.dims) == len(ctx_type.dims)
        ):
            # The widen is the fixed array's view's `clone()`: a runtime
            # array with the same extents and an owning copy of every cell.
            _c = self._view_call(node, "clone", (), ctx_type, node.span)
            if _c is not None:
                return _c
        if node.type is None:
            # THE contract: build_ir never produces a type-less expression node.
            # This fires exactly where the analyzer left `?` and no context
            # supplied a type (overload/subscript completeness, EMPTY/NONE without
            # a slot).
            raise IrBuildError(
                f"unresolved type for {type(e).__name__} @ nid={getattr(e, 'nid', '?')}", node=e
            )
        # Stamp the representation shape ONCE, here — the single
        # post-dispatch choke point where node.type is guaranteed non-None. The
        # emitter READS node.value_shape instead of re-deriving it. Only replace
        # off the VALUE default (keeps the common value-node identity/roundtrip
        # churn-free).
        shape = classify_value_shape(node, self.u, ctx=self)
        if shape is not ValueShape.VALUE:
            import dataclasses as _dc

            node = _dc.replace(node, value_shape=shape)
        return node


# Statements whose `label` names a jump TARGET rather than declaring a labelled scope.
_LABEL_REFERENCES = frozenset({"BreakStmt", "ContStmt"})

# dispatch tables (string-keyed to dodge import cycles; real impl uses the class)
_EXPR_DISPATCH = {
    "StringLit": _Builder._lower_StringLit,
    "IntLit": _Builder._lower_IntLit,
    "BinaryLit": _Builder._lower_BinaryLit,  # exact-name table: the subclass needs its own row
    "FloatLit": _Builder._lower_FloatLit,
    "BoolLit": _Builder._lower_BoolLit,
    "CharLit": _Builder._lower_CharLit,
    "ComplexLit": _Builder._lower_ComplexLit,
    "EmptyLit": _Builder._lower_EmptyLit,
    "NoneLit": _Builder._lower_NoneLit,
    "VarRef": _Builder._lower_VarRef,
    "SelfRef": _Builder._lower_SelfRef,
    "FieldAccess": _Builder._lower_FieldAccess,
    "MethodCallExpr": _Builder._lower_MethodCallExpr,
    "OpaqueReceiver": _Builder._lower_OpaqueReceiver,
    "CreateExpr": _Builder._lower_CreateExpr,
    "IndexExpr": _Builder._lower_IndexExpr,
    "MultiIndexExpr": _Builder._lower_MultiIndexExpr,
    "ArrayLit": _Builder._lower_ArrayLit,
    "BinaryExpr": _Builder._lower_BinaryExpr,
    "UnaryExpr": _Builder._lower_UnaryExpr,
    "ConvertExpr": _Builder._lower_ConvertExpr,
    "DuplicateExpr": _Builder._lower_DuplicateExpr,
    "LayoutOfExpr": _Builder._lower_LayoutOfExpr,
    "ArrayCellExpr": _Builder._lower_ArrayCellExpr,
    "IdentityExpr": _Builder._lower_IdentityExpr,
    "StatusLit": _Builder._lower_StatusLit,
    "IsStatusExpr": _Builder._lower_IsStatusExpr,
    "IsValidExpr": _Builder._lower_IsValidExpr,
    "LambdaExpr": _Builder._lower_LambdaExpr,
    "PipeResultExpr": _Builder._lower_PipeResultExpr,
    "ForeignBlockExpr": _Builder._lower_ForeignBlockExpr,
}

_STMT_DISPATCH = {
    "VarDecl": _Builder._lower_VarDecl,
    "AssignStmt": _Builder._lower_AssignStmt,
    "SelfAssignStmt": _Builder._lower_SelfAssignStmt,
    "IndexedAssignStmt": _Builder._lower_IndexedAssignStmt,
    "MultiAssignStmt": _Builder._lower_MultiAssignStmt,
    "MultiReturnStmt": _Builder._lower_MultiReturnStmt,
    "ReturnStmt": _Builder._lower_ReturnStmt,
    "IfStmt": _Builder._lower_IfStmt,
    "WhileStmt": _Builder._lower_WhileStmt,
    "ForStmt": _Builder._lower_ForStmt,
    "ForInStmt": _Builder._lower_ForInStmt,
    "ForEachStmt": _Builder._lower_ForEachStmt,
    "NdForEachStmt": _Builder._lower_NdForEach,
    "LoopIterStmt": _Builder._lower_LoopIterStmt,
    "CStyleForStmt": _Builder._lower_CStyleForStmt,
    "UntilStmt": _Builder._lower_UntilStmt,
    "DoWhileStmt": _Builder._lower_DoWhileStmt,
    "RepeatStmt": _Builder._lower_RepeatStmt,
    "MatchStmt": _Builder._lower_MatchStmt,
    "ValueMatchStmt": _Builder._lower_ValueMatchStmt,
    "WhenImplementsStmt": _Builder._lower_WhenImplementsStmt,
    "TryStmt": _Builder._lower_TryStmt,
    "PanicStmt": _Builder._lower_PanicStmt,
    "ConcurrentStmt": _Builder._lower_ConcurrentStmt,
    "ParallelStmt": _Builder._lower_ParallelStmt,
    "SynchronizedStmt": _Builder._lower_SynchronizedStmt,
    "UnsafeStmt": _Builder._lower_UnsafeStmt,
    "BlockStmt": _Builder._lower_BlockStmt,
    "AssertStmt": _Builder._lower_AssertStmt,
    "SnapshotStmt": _Builder._lower_SnapshotStmt,
    "UnreachableStmt": _Builder._lower_UnreachableStmt,
    "StacktraceStmt": _Builder._lower_StacktraceStmt,
    "SuperInitStmt": _Builder._lower_SuperInitStmt,
    "ExprStmt": _Builder._lower_ExprStmt,
    "BreakStmt": _Builder._lower_BreakStmt,
    "ContStmt": _Builder._lower_ContStmt,
    "ForeignBlockStmt": _Builder._lower_ForeignBlockStmt,
}


def _template_identity(c) -> TypeId | None:
    """Does:    names a template instance's TEMPLATE at its HOME module, kept apart from
             the instance's own TypeId.
    When:    _Builder.lower_class and _Builder.lower_interface, for `template_id`.
    Expects: c: a ClassDecl or InterfaceDecl; its `template_id` is `home:Name` for an
             instance.
    Returns: the template's TypeId; None for an authored declaration.
    Mutates: nothing.
    Fails:   returns None when the declaration is not an instance.
    Errors:  never.
    """
    if not c.template_id:
        return None
    home, _sep, name = c.template_id.partition(":")
    return TypeId(name=name, module=home)


def _instantiation_site(c) -> ir.Span | None:
    """Does:    names the use that required a template instance: the `at=` of a
             diagnostic about it, and its dedup key.
    When:    _Builder.lower_class and _Builder.lower_interface, for `instantiated_from`.
    Expects: c: a ClassDecl or InterfaceDecl; its `instantiated_from` is `(file, line, col)`
             for an instance.
    Returns: a zero-width Span at that point; None for an authored declaration.
    Mutates: nothing.
    Fails:   returns None when the declaration is not an instance.
    Errors:  never.
    """
    site = c.instantiated_from
    if not site:
        return None
    file, line, col = site
    return ir.Span(file=file, start_line=line, start_col=col, end_line=line, end_col=col)
