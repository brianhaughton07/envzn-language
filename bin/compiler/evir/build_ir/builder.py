# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/builder.py — The _Builder lowering core: shell (__init__/_etype), declaration lowering, the stmt/expr dispatchers, and the dispatch tables. Composes the lowering mixins.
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
    """The directory a SNAPSHOT header names its file relative to: the common ancestor of
    the module's source files — the base `serialize.normalize_spans` derives for the
    `.evir`'s spans — so a header carries `src/Foo.ev`, never the machine's absolute path
    (Brian, 2026-11-12). "" when the module's files cannot be told."""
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
        self.u = universe
        self.facts = facts
        self.target = target
        # The analyzer's per-node RESOLVED types (nid → ResolvedType,
        # `program.expr_resolved_types`), read as they are: build_ir no longer
        # re-folds the analyzer's TypeRefs (Phase 8 of 11, step 18).
        self.resolved_types: dict = resolved_types or {}
        # The analyzer's per-call resolution (call nid → CallResolution,
        # `program.call_resolutions`, step 17): the chosen overload and a static
        # call's owner, read instead of decided a second time.
        self.call_resolutions: dict = call_resolutions or {}
        # The analyzer's per-operator plan (BinaryExpr / UnaryExpr nid →
        # OperatorPlan, `program.operator_plans`, Phase 9 of 11 step 1): which
        # method an operator calls, swapped, negated or widened — followed here.
        self.operator_plans: dict = operator_plans or {}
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
        # is a no-op without `-debug`. Iterate this, never `_params`. (2026-07-13)
        self._param_order: tuple[str, ...] = ()
        self._param_by_name: dict[str, ir.IrParam] = {}  # #48: name → IrParam (for value_shape)
        self._ref_locals: set[str] = set()  # #48: `=@` REFBIND local names (BORROW subjects)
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
        self._class_decls: dict = {}  # {class_name: ClassDecl} (FOR-IN element derivation, Bug #331)
        self._method_overloads: dict = {}  # {class_name: {method_name: [MethodDecl,…]}} (resolve_overload)
        self._override_sets: dict = {}  # {class_name: set_of_sig_keys} (is_override)
        self._virtual_sets: dict = {}  # {class_name: set_of_sig_keys} (base is_base_virtual)
        self._conv_registry: dict = {}  # {(src,tgt): {ns,fn,fallible}} (AS/INTO)
        self._class_constants: dict = {}  # {class: {const: ResolvedType}}
        self._class_foreign_constants: dict = {}  # {class_name: {NAME}} binds declared inside a NAMESPACE
        self._literal_fallbacks: int = (
            0  # literals typed by default_type because the analyzer never stamped them (Phase 4)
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
        self._foreign_type_fields: dict = {}  # {handle_name: {field: ResolvedType}} FOREIGN_TYPE BIND field types (Bug #204; inlined-node fallback)
        # The declaring module of every declaration and the names each module declares
        # (`_declaring_modules`, set by build_ir) — what a supertype edge resolves in.
        # Empty for a bare _Builder: every edge then takes the local-first answer.
        self._module_of_declaration: dict[int, str] = {}
        self._names_declared_by_module: dict[str, set[str]] = {}

    # ── type read-back (the crystallize helper) ──────────────────────────────
    def _etype(self, node, ctx_type: ResolvedType | None = None) -> ResolvedType | None:
        """The node's ResolvedType: the analyzer's answer, as it resolved it
        (Phase 8 of 11, step 18). Returns `ctx_type` when the analyzer left the
        unknown type (EMPTY/NONE/pipe-`$=`/foreign — context-dependent), or None
        when neither is available (the total-construction guard then fires)."""
        resolved = self.resolved_type_of(node)
        # Unknown at the HEAD — `?`, or a container of it (`?[]`, an array literal
        # the analyzer typed without its slot) — is the context's to decide, as the
        # TypeRef's `?` name was.
        if resolved is None or head_name(resolved) == "?":
            return ctx_type
        return resolved
        # DEAD-CANDIDATE 2026-11-02 Phase 8 of 11, step 18: the re-fold of the
        # analyzer's TypeRef — the analyzer now publishes the resolved type itself;
        # remove after a clean full run.
        # tref = type_by_nid(self.expr_types, node)
        # if tref is None or getattr(tref, "name", None) == "?":
        #     return ctx_type
        # return resolve_typeref(tref, self.u, type_params=self._type_params, const_owner=self._const_owner)

    def resolved_type_of(self, node) -> ResolvedType | None:
        """THE accessor for an expression's type in build_ir: the analyzer's
        resolved type for `node`, or None when the analyzer typed no such node."""
        return self.resolved_types.get(getattr(node, "nid", None)) if node is not None else None

    def recorded_static_owner(self, call):
        """A static call's owner as the analyzer recorded it; for a node the
        analyzer never saw (one build_ir wrote), the owner build_ir derives."""
        recorded = self.recorded_call(call)
        if recorded is not None:
            return recorded.static_owner
        return self._static_call_owner(getattr(call, "obj", None))

    def recorded_call(self, call):
        """The analyzer's resolution of `call` (`CallResolution`), or None — a call
        the analyzer could not settle, or a node build_ir wrote itself."""
        return self.call_resolutions.get(getattr(call, "nid", None)) if call is not None else None

    @property
    def _const_owner(self):
        """The class whose scope a type is written in: it declares any constant
        that names a fixed-array size there (`int32[CAP]`), so the `Dim` names
        it as its owner. None outside a class."""
        c = self._cur_class
        return self.u.type_id(c.name) if c is not None else None

    def _edge_id(self, declaration, reference) -> TypeId:
        """The id a supertype edge's ref names — the universe's own rule
        (`supertype_edge_id`), so an IrClass / IrInterface parent is the id its
        ClassInfo / InterfaceInfo carries (Phase 8 of 11, step 5)."""
        return supertype_edge_id(
            reference,
            self._module_of_declaration.get(declaration.nid),
            self.u.declared_in,
            self._names_declared_by_module,
        )

    # ── module / decls ───────────────────────────────────────────────────────
    def lower_module(self, program, *, is_dep: bool) -> IrModule:
        """Program → IrModule."""
        # Lower classes + namespaces in a SINGLE pass over program.classes so the
        # per-module `__pipe_N` counter increments in source order exactly as
        # before the namespace split (a two-comprehension split would renumber
        # every pipe-temp after the first namespace).
        # The classes THIS module declares — the EXTENDS chain an AUTO clone()
        # copies through (auto_clone.py) stops at the first ancestor not here.
        self._lowering_dep = is_dep
        self._root_class_decls = {c.name: c for c in (program.classes or [])}
        self._dump_src_base = _module_source_base(program)
        # gh #488: A DEPENDENCY'S OWN NAMES ARE ITS OWN while it is lowered. The
        # universe's `declared_in` puts the LOCAL declaration first (#301), which is
        # right for the consumer's source and wrong here: building Data, mda's
        # `TextColumn` was minted `TypeId("TextColumn", module="Data")` — the SAME
        # identity as Data's own class — so a dependency-body lookup routed to a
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
        """One supertype clause — IMPLEMENTS, or EXTENDS on a class or interface —
        STRUCTURALLY, as `tuple[ResolvedType, ...]` (gh #220).

        `refs` are the clause's edge refs, read through compiler/common/
        supertype_edges.py (Phase 8 of 11, step 6a), never the fused C++ spelling
        (`ValueIterator<binary>`): a `TypeId` has no `args` field, and minting one
        from `Array<T>` misses `declared_in` and lands `module=None`.

        `ResolvedType` has both `decl` and `args`, so the edge becomes addressable:
        `ValueIterator<binary>` and `ValueIterator<char32>` are different keys, which
        they must be — their implementer sets are DISJOINT (ByteBufferIterator vs
        StringIterator), and a catalog keyed on the base name answers both with both.

        The edge TypeRefs the parser builds (`name` = the bare base, `params` = the
        arguments, nested) go through `resolve_typeref`, the same resolver every
        field and parameter type goes through: a bare type PARAMETER is TYPE_PARAM,
        not a type — `Hasher<K>` is a declaration, not an instantiation — and the
        module comes from the universe, `namespace` or `declared_in`, so no resolved
        edge carries `module=None` by construction.

        Returns `()` — computed, no edges — never `None`, which means NOT COMPUTED.
        """
        params = tuple(getattr(decl, "type_params", ()) or ())
        return tuple(resolve_typeref(r, self.u, type_params=params) for r in refs)

    # DEAD-CANDIDATE 2026-10-26 (Phase 8 step 6a) — a declaration's edge refs are
    # read through compiler/common/supertype_edges.py, which raises on a declaration
    # whose refs are missing rather than falling back to the fused strings, so this
    # fallback is unreachable. Remove after a clean full-suite run.
    #     def _resolve_edges_from_strings(self, decl, fused, args_by_edge):
    #         """FALLBACK for a decl built outside `parse_class` / `parse_interface`
    #         (synthesis, tests), which carries the fused strings but no edge TypeRefs:
    #         the pre-#220 resolution, re-splitting `full.split("<")`. A nested argument
    #         stays a fused name here, exactly as before — this path gains nothing, it only
    #         keeps such a decl COMPUTED rather than `None`. `.headers` are parsed by the
    #         same `parse_class`, so dependency classes do not take it."""
    #         from compiler.common.resolved_type import ResolvedType, TypeKind
    #         from compiler.common import primitives
    #
    #         params = set(getattr(decl, "type_params", ()) or ())
    #
    #         def _one(name: str) -> ResolvedType:
    #             if name in params:
    #                 return ResolvedType(TypeKind.TYPE_PARAM, TypeId(name, None, TEMPLATE_MODULE))
    #             if primitives.is_primitive(name):
    #                 return ResolvedType(TypeKind.PRIMITIVE, TypeId(name, None, LANGUAGE_MODULE))
    #             tid = self.u.type_id(name)
    #             kind = (TypeKind.INTERFACE if self.u.is_interface(tid)
    #                     else TypeKind.ENUM if self.u.is_enum(tid)
    #                     else TypeKind.STRUCT if self.u.is_struct(tid)
    #                     else TypeKind.CLASS)
    #             return ResolvedType(kind, tid)
    #
    #         out = []
    #         for i, full in enumerate(fused):
    #             base = full.split("<", 1)[0]
    #             tid = self.u.type_id(base)
    #             kind = TypeKind.INTERFACE if self.u.is_interface(tid) else TypeKind.CLASS
    #             raw = args_by_edge[i] if i < len(args_by_edge) else []
    #             out.append(ResolvedType(kind, tid, tuple(_one(a) for a in raw)))
    #         return tuple(out)

    def lower_class(self, c) -> ir.IrClass:
        """ClassDecl → IrClass. Resolves the nominal-property flags from the decl
        ONCE (was the emitter's __init__ sets); lowers fields, [init]+extra_inits,
        methods, cleanup."""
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
        # section of the emitted class (emit/emitter.py:8390 nested_decls_top).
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
        """ClassDecl(class_kind=NAMESPACE) → IrNamespace. A namespace lowers only
        its free-function methods + CONSTANT fields/arrays + PRIVATE nested
        enums/structs — no init/cleanup/extends/instance state (it has none)."""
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
        """The AST flag OR a signature match against the enclosing class's
        interface/parent override-set (bin's caller-supplied `is_override`)."""
        if getattr(m, "is_override", False):
            return True
        cls = getattr(self._cur_class, "name", None)
        if cls is None:
            return False
        return _ev_method_sig(m) in self._override_sets.get(cls, ())

    def _needs_base_virtual(self, m) -> bool:
        """True when this concrete method must emit `virtual` because a descendant
        overrides it (the base side of _is_override). The emitter suppresses the
        `virtual` on a method that is ITSELF an override — that already carries
        `override` (implicitly virtual)."""
        cls = getattr(self._cur_class, "name", None)
        if cls is None:
            return False
        return _ev_method_sig(m) in self._virtual_sets.get(cls, ())

    def lower_method(self, m, owner: TypeId) -> ir.IrMethod:
        """MethodDecl → IrMethod. Seeds scope from params + self fields + named
        return slots (was expr_typing Scope); records the per-method flags on the
        NODE (was the emitter side maps). pipe_info / ref_return_positions are
        deferred to where their analyzer detection is wired."""
        # 3C.0 (#84): a METHOD may carry its OWN type params, on top of the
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
        # class so the emitter lowers it to `Cls*`. emit/emitter.py:7284.
        is_auto = getattr(m, "is_auto", False)
        if (
            is_auto
            and m.name == "clone"
            and self._self_type is not None
            and rt.kind is TypeKind.VOID
        ):
            rt = self._self_type
        params = tuple(self.lower_param(p) for p in (m.params or []))
        # #48: register the LOWERED IrParams so the
        # body walk (below) can read a param's value_shape — e.g. a WHEN-IS narrow
        # subject that is a borrowed param (Bug #305).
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
        # body (serde plan Phase 4). A dependency's lowering carries signatures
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
            type_params=_m_tp,  # 3C.0 (#84) — method-level generics
            is_private=getattr(m, "is_private", False),
            is_protected=getattr(m, "is_protected", False),
            descriptors=tuple(getattr(m, "descriptors", None) or ()),
            span=_span(m),
        )

    # ── decl-piece builders ──────────────────────────────────────────────────
    def _enter(self, cls, params, return_type=None):
        """Reset per-method construction state and seed the scope from the
        method's params + the enclosing class fields + self-type (mirrors
        expr_typing.type_program's per-method Scope)."""
        self._scope = {}
        self._cur_member_elem = None  # set by _lower_method_inner for a lifted member
        self._scope_frames = []  # reset per method/init — _lower_block pushes a frame per block
        self._flipped_locals = set()  # L-8 OWNING→HANDLE flip: locals now read as a handle
        self._snap_return_names = set()  # named-return slot(s) — excluded from _capture_scope
        self._params = {p.name for p in (params or [])}
        self._param_order = tuple(p.name for p in (params or []))
        # #48: `_param_by_name` holds LOWERED IrParams (ref_shape/owns) —
        # NOT the AST `Param`s passed here — so it is populated by the caller AFTER
        # `lower_param`, before the body is walked. Reset to empty here.
        self._param_by_name = {}
        self._ref_locals = set()  # #48: per-method reset
        # Phase 4d.1: a `LAMBDA`-typed param's INFERRED signature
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
            # bridge never saw an array (param-modes Phase 1, DynamicString.format).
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
        # `Class::NAME`, not `this->NAME` (emit/emitter.py field-constant-qualified).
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
        # lower_reference emits `_ev_shared<T>`. emit/type_lowering: _ev_shared via
        # is_shared_eligible; here driven by the explicit SHARED field marker.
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
        self._enter(cls, ii.params)
        params = tuple(self.lower_param(p) for p in (ii.params or []))
        self._param_by_name = {p.name: p for p in params}  # #48: before the body walk
        body = self._lower_block(ii.body)
        # An INIT with no SUPER still calls the parent's no-argument INIT
        # (I.K.v(b)); state that call so a backend without C++'s implicit base
        # construction sees it (translate request super_init_target).
        # NOT for a dependency's INIT lowered from its `.headers` (signature only,
        # no body): whether it wrote a SUPER is unknown there, not "no". Stating an
        # implicit SUPER() made the body non-empty, so the flat INIT chain never
        # read the real body from the sidecar (`_FlatWorld._hydrate`) and a module
        # class EXTENDS MathError lost MathError's `SUPER(message)` (2026-11-11).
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
        """ForeignDecl (FOREIGN BIND) → IrForeignBind. A bodyless C-function
        binding: its shape parallels lower_method_sig, plus the SETS_ERRNO and
        owned-return markers. A FOREIGN BIND lowers to a direct call of the bare
        C symbol with no wrapper (see ENVZN_IR_SPEC.md C.vi)."""
        self._type_params = ()
        self._scope = {}
        self._params = set()
        self._param_order = ()
        self._fields = {}
        self._param_by_name = {}
        self._ref_locals = set()  # #48
        rt = (
            resolve_typeref(fb.return_type, self.u)
            if getattr(fb, "return_type", None) is not None
            else ResolvedType(TypeKind.VOID, TypeId("void", None, LANGUAGE_MODULE))
        )
        # SETS_ERRNO sentinel: the parser stores the raw comparison literal (an
        # int the first-gen interpolates directly as `if (_r == {sentinel})`),
        # NOT an AST expr. Wrap an int as an IrIntLit so the node's IrExpr field
        # holds a typed literal the second-gen emitter can render identically.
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
            marshal_impl=(
                resolve_typeref(fb.marshal_impl, self.u)
                if getattr(fb, "marshal_impl", None) is not None
                else None
            ),
            # the C prototype `check_against_c_catalog` checked the binding against
            c_params=tuple(getattr(fb, "c_params", None) or ()),
            c_return=getattr(fb, "c_return", None),
            # a generic bind's `LAYOUT OF T` / `ELEMENT OF T` (§16): each call fills them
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
        """ConversionsDecl → IrConversions. A CONVERSIONS host lowers to a C++
        namespace of free-function operators (see ENVZN_IR_SPEC.md C.vi)."""
        # A CONVERSIONS host is a free-function namespace, not a class — implicit-
        # self sibling-helper calls inside the operator/helper bodies must route as
        # unqualified free calls (no self to type against). _conv_host flags that
        # context for _lower_MethodCallExpr (mirrors first-gen _in_conversion_ns).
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
            # CONSTANT fields (I.D.viii.d, admitted 2026-09-08): the host's only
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
        """ConversionOp → IrConversionOp. A free function with the single FROM
        source parameter in scope and no self/fields. `ns`/`module` name its
        CONVERSIONS host, as every call through it is stamped."""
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
        self._param_by_name = {from_param.name: from_param}  # #48: before the body walk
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
        """ForeignConstantDecl (FOREIGN BIND CONSTANT) → IrForeignConstant. A
        single C integer constant; lowers to a link-time macro-shim symbol of
        the bound primitive type (see ENVZN_IR_SPEC.md C.vi)."""
        self._type_params = ()
        return ir.IrForeignConstant(
            name=fc.name, type=resolve_typeref(fc.type, self.u), span=_span(fc)
        )

    def lower_foreign_type_bind(self, ft) -> ir.IrForeignTypeBind:
        """ForeignTypeBindDecl (FOREIGN_TYPE BIND) → IrForeignTypeBind. An opaque
        handle (newtype over `opaque` → `void*`) or a concrete C type bound by
        pointer (`<cpp_type> *`), with any declared C-member fields."""
        self._type_params = ()
        self._scope = {}
        self._params = set()
        self._param_order = ()
        self._fields = {}
        self._param_by_name = {}
        self._ref_locals = set()  # #48
        flds = tuple(self.lower_field(f) for f in (getattr(ft, "fields", []) or []))
        return ir.IrForeignTypeBind(
            id=self.u.type_id(ft.name),
            concrete=(getattr(ft, "kind", None) == "concrete"),
            cpp_pointee=getattr(ft, "cpp_type", None),
            fields=flds,
            span=_span(ft),
        )

    def lower_interface(self, i) -> ir.IrInterface:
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
        self._type_params = tuple(st.type_params or ())
        fields = tuple(self.lower_field(f) for f in (st.fields or []))
        # Bug #61: nested GROUP / ENUM decls render inside the struct body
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
        # Stage 0: a UNION lowers like a fieldset, but no nested decls / type
        # params / boundary-POD — POD arms only. The enclosing value-class
        # (Stage 1) owns the discriminant.
        fields = tuple(self.lower_field(f) for f in (un.fields or []))
        return ir.IrUnion(id=self.u.type_id(un.name), fields=fields, span=_span(un))

    def lower_enum(self, en) -> ir.IrEnum:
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
        # Resolve each member name to a ResolvedType so the emitter lowers
        # primitive members (`int32` → `int32_t`) like bin's `emit_type`.
        # A member's `mod::` qualifier is stored apart (Phase 8 step 4).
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
    # 46c lowers the surface statement forms to their IR shapes; the pipe-`$=`
    # and LHS-`CreateExpr` DESUGARS are STEP 48 (so IfStmt → IrIf here, never
    # IrPipeIf yet). Block-local VarDecls are scoped (save/restore) so they don't
    # leak past their block — mirroring expr_typing's per-block Scope.
    def lower_stmt(self, s) -> ir.IrStmt:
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
    def _is_number_t(self, t) -> bool:
        """True if `t` is the `number` primitive type (value-class-backed)."""
        return (
            t is not None
            and t.kind is TypeKind.PRIMITIVE
            and t.decl is not None
            and t.decl.name == "number"
        )

    def _is_complex_t(self, t) -> bool:
        """True if `t` is the `complex` type — either the PRIMITIVE surface
        (`complex` var/param) or its backing VALUE_CLASS `Complex` (the type a
        ComplexLit/IrCreate carries). Both must count so `(3+4im) * (1+2im)`
        (two VALUE_CLASS operands) and `complex c; c * (1+2im)` both route."""
        if t is None or t.decl is None:
            return False
        if t.kind is TypeKind.PRIMITIVE and t.decl.name == "complex":
            return True
        return t.kind is TypeKind.VALUE_CLASS and t.decl.name == "Complex"

    def _is_decimal_t(self, t) -> bool:
        """True if `t` is the `decimal128` type — either the PRIMITIVE surface
        (a `decimal128` var/param/literal) or its backing VALUE_CLASS `Decimal128`
        (the type an arithmetic result / IrCreate carries). Both must count so a
        chained `(a + b) * c` routes."""
        if t is None or t.decl is None:
            return False
        if t.kind is TypeKind.PRIMITIVE and t.decl.name == "decimal128":
            return True
        return t.kind is TypeKind.VALUE_CLASS and t.decl.name == "Decimal128"

    def _widen_into_number(self, inner: ir.IrExpr, src) -> ir.IrExpr | None:
        """If `inner` is an int*/float* scalar, wrap it as the exact-typed
        `Number(static_cast<int64_t|double>(inner))` construction so the int64
        vs double constructor is selected unambiguously (the bare int->Number
        conversion is otherwise ambiguous). Returns None if `inner` is not a
        widen-in source (already a `number`, or non-numeric — the analyzer is
        the legality gate; this only chooses the lowering)."""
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
            # which fit int64) stays the int64_t arm. (#38 unsigned overflow arm.)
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
        """A real source (int*/float*/`number`) widens implicitly into `complex`
        as `Complex(number(real), number(0))` — the lossless real→complex edge
        (`complex c = 5` → `(5 + 0im)`). Returns None when `inner` is already a
        `complex` (no double-wrap) or is non-numeric."""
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
        """An int/float LITERAL in a `decimal128` context lowers to an EXACT
        `Decimal128(coeff, exp)` parsed from the literal's raw lexeme — never via
        float64, so `decimal128 p = 0.1` is exactly 1/10. value = coeff × 10^exp.
        Returns None when `e` is not a literal (a variable widen-in is separate)."""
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
        # name it (translate request create_init_symbol).
        return ir.IrCreate(
            cls=dcls.decl,
            type_args=(),
            args=(coeff_node, exp_node),
            type=dcls,
            span=_span(e),
            init_params=self._decimal_init_params(),
        )

    def _widen_into_decimal(self, inner: ir.IrExpr, src) -> "ir.IrExpr | None":
        """An integer scalar (variable/expr) widens EXACTLY into `decimal128` as
        `Decimal128((__int128)inner, 0)`. Float scalars do NOT widen in (binary→
        decimal is lossy — an explicit `AS` is required, Phase 5); returns None
        there and when `inner` is already a decimal128 (no double-wrap)."""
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
        # must be explicit — never silently widened in (Bug #269).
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
        """The parameters of `Complex._init(number re, number imag)`, the INIT every
        synthesized `complex` CREATE calls (translate request create_init_symbol)."""
        return (self._lit("number"), self._lit("number"))

    def _decimal_init_params(self) -> tuple:
        """The parameters of the INIT both synthesized `decimal128` CREATEs call."""
        return (self._lit("int128"), self._lit("int32"))

    def lower_expr(self, e, ctx_type: ResolvedType | None = None) -> ir.IrExpr:
        # `EMPTY` is not a value to widen: it takes its type from the slot, and the
        # widen-INTO paths below re-lower without one. A template's `.value = EMPTY`
        # with `T := decimal128` lost its only type there (#76 Phase 6, B2).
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
        # #31 fixed→spine widening: a compile-time fixed-shape array (`float64[3,4]`)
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
            # The widen is the fixed array's view's `clone()` (§19.2): a runtime
            # array with the same extents and an owning copy of every cell.
            _c = self._view_call(node, "clone", (), ctx_type, node.span)
            if _c is not None:
                return _c
            # DEAD-CANDIDATE 2026-11-05 — the view switch: the widen was a node of its
            # own, lowered by each backend. Remove after a clean full run:
            # return ir.IrNdWiden(value=node, type=ctx_type, span=node.span)
        if node.type is None:
            # THE contract: build_ir never produces a type-less expression node.
            # In 46b this fires exactly where the analyzer left `?` and no context
            # supplied a type — the cases the design UPGRADES at the step-50 flip
            # (overload/subscript completeness, EMPTY/NONE without a slot).
            raise IrBuildError(
                f"unresolved type for {type(e).__name__} @ nid={getattr(e, 'nid', '?')}", node=e
            )
        # #48 #1a: stamp the representation shape ONCE, here — the single
        # post-dispatch choke point where node.type is guaranteed non-None. The
        # emitter READS node.value_shape instead of re-deriving it. Only replace
        # off the VALUE default (keeps the common value-node identity/roundtrip
        # churn-free). INERT until sub-step B wires the readers.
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
    """#76 §4: an instance's TEMPLATE at its HOME module (`ClassDecl.template_id` is
    `home:Name`), kept apart from the instance's own `TypeId`; None when authored."""
    if not c.template_id:
        return None
    home, _sep, name = c.template_id.partition(":")
    return TypeId(name=name, module=home)


def _instantiation_site(c) -> ir.Span | None:
    """#76 §4: the use that required the instance — the `at=` of a diagnostic about
    it and its dedup key. `ClassDecl.instantiated_from` is `(file, line, col)`."""
    site = c.instantiated_from
    if not site:
        return None
    file, line, col = site
    return ir.Span(file=file, start_line=line, start_col=col, end_line=line, end_col=col)
