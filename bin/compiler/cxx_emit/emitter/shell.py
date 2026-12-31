# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/shell.py — the IrEmitter class: orchestration (emit_cpp/hpp,
# topo-sort, decls), the stmt/expr dispatchers + dispatch tables. Composes
# the 26 emit mixins.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import Callable

from compiler.common import spec_trace as _spec_trace
from compiler.evir.module import EvIR, IrModule
from compiler.common.resolved_type import ResolvedType
from compiler.evir import nodes as ir
from compiler.cxx_emit import names as nm
from compiler.cxx_emit import type_lowering as tl
from compiler.cxx_emit.lowering_env import LoweringEnv
from compiler.cxx_emit.node_lowering import lower_node, lower_stmt  # the canonical table

from .call_args import CallArgsMixin
from .decl_interface_enum import enum_backing_cpp
from .call_core import CallCoreMixin
from .call_free import CallFreeMixin
from .call_format import CallFormatMixin
from .decl_class import DeclClassMixin
from .decl_namespace import DeclNamespaceMixin
from .decl_conversions import DeclConversionsMixin
from .decl_init import DeclInitMixin
from .decl_interface_enum import DeclInterfaceEnumMixin
from .decl_method import DeclMethodMixin
from .decl_struct import DeclStructMixin
from .expr_index_create import ExprIndexCreateMixin
from .expr_literal import ExprLiteralMixin
from .expr_operator import ExprOperatorMixin
from .expr_ref import ExprRefMixin
from .inline import InlineMixin
from .pipe import PipeMixin
from .reference import ReferenceMixin
from .snapshot import SnapshotMixin
from .stmt_assign import StmtAssignMixin
from .stmt_concurrent import StmtConcurrentMixin
from .stmt_control import StmtControlMixin
from .stmt_return import StmtReturnMixin
from .when import WhenMixin
from .dispatch import DispatchMixin
from .self_door import SelfDoorMixin


def _locate(ex: BaseException, node) -> None:
    """Does:    names the innermost IR node with a source span on an exception escaping a
             lowering, so the E9039 catch-all (driver/stage_guard) reports its file:line:col
             rather than `:0:0`.
    When:    emit_stmt and emit_expr, as an exception passes through them.
    Expects: ex: the exception. node: the IR node being lowered.
    Returns: nothing.
    Mutates: ex: sets its `node` to `node` when it carries none and `node` has a span with a
             start line.
    Fails:   does nothing when the exception already carries a node (an IrBuildError's AST
             node, a ShapeMismatchError's IR node, or one set deeper on the way out), when
             `node` has no located span, or when the exception refuses the attribute.
    Errors:  never.

    Annotation only: the exception, and what catches it, are unchanged.
    """
    if getattr(ex, "node", None) is not None:
        return
    sp = getattr(node, "span", None)
    if getattr(sp, "start_line", 0):
        try:
            ex.node = node  # type: ignore[attr-defined]
        except (AttributeError, TypeError):
            pass


class IrEmitter(
    DeclClassMixin,
    DeclNamespaceMixin,
    DeclStructMixin,
    DeclInterfaceEnumMixin,
    DeclInitMixin,
    DeclMethodMixin,
    DeclConversionsMixin,
    ExprLiteralMixin,
    ExprRefMixin,
    ExprOperatorMixin,
    ExprIndexCreateMixin,
    CallCoreMixin,
    CallFreeMixin,
    CallArgsMixin,
    CallFormatMixin,
    InlineMixin,
    StmtAssignMixin,
    StmtControlMixin,
    StmtReturnMixin,
    StmtConcurrentMixin,
    ReferenceMixin,
    WhenMixin,
    PipeMixin,
    SnapshotMixin,
    DispatchMixin,
    SelfDoorMixin,
):
    """Consumes a frozen EvIR, produces one C++ `.cpp`. Holds ONLY codegen state
    (the deterministic temp counters) — NO typing/resolution state."""

    # Set by `cxx_emit/instances.py` on a module that emits template instances;
    # empty lists leave every other emit unchanged.
    _instance_prelude: list = []
    _instance_includes: list = []
    _instance_iface_includes: list = []
    # An executable's DispatchPlan (verify/
    # dispatch_plan.py), the dispatchers it DEFINES over its closed world. Set by
    # cxx_emit/driver.emit_module; None for a library and for the header.
    _dispatch_plan = None

    def __init__(self, evir: EvIR, *, keywords_mangled: bool = False):
        """Does:    builds an emitter over one EvIR: renames C++-keyword locals and parameters,
                 then indexes every class, interface, namespace, CONVERSIONS host and INIT of the
                 root and its dependencies, and starts the codegen state.
        When:    cxx_emit/driver.py, per module emission; kernel_emit, for the kernel;
                 instances.py, per template instance; tests.
        Expects: evir: the frozen EvIR. keywords_mangled: True when the caller already applied
                 `nm.mangle_keywords` to it.
        Returns: nothing.
        Mutates: self: sets the IR, the type universe, the deterministic temp counters, the
                 per-method state, the field-rename registry, the symbol-keyed class and
                 interface maps, the callee-parameter index `_method_params`, the INIT index
                 `_class_inits` and the FINAL-inline splice state.
        Fails:   never.
        Errors:  none of its own; an exception from the keyword rename propagates.

        C++-keyword locals and parameters get a trailing `_`, in the dependencies too,
        since an inlined dependency callee's parameters spell into this module. Template-instance
        emission renames once per view it caches and passes `keywords_mangled`: renaming here
        walked the whole view, every dependency's IR included, once per instance (798 walks, 478 s
        of a 630 s smoke build). QUALIFIED LOOKUPS: every class, interface,
        namespace and CONVERSIONS host is found by its symbol, never its bare name, because two
        modules may each declare a `TextColumn`. `--no-inline` (the inlining opt-out) is read from
        the build target so every call stays a real call.
        """
        # V2 KEEPS the IrDrop scope-exit markers and renders
        # each as a `// IrDrop <name>` comment: clang's destructors still do the
        # work, but the drop set LLVM will owe is now visible, reviewable and
        # countable in the emitted C++ (golden pins it). The unwind-pad stamps
        # stay: they are LLVM's alone and change no C++.
        # C++-keyword locals/params get a trailing `_` (names.py).
        # The deps too: an inlined dep callee's parameters spell into this module.
        # `keywords_mangled`: the caller already applied the rename to this IR
        # (`nm.mangle_keywords`). Template-instance emission does, once per view it
        # caches: it builds an emitter per INSTANCE over a handful of views, and
        # renaming here walked the whole view — every dependency's IR included —
        # once per instance (798 walks, 478 s of a 630 s smoke build).
        if not keywords_mangled:
            evir = nm.mangle_keywords(evir)
        self.ir = evir
        self._pending_dispatch_decls = []
        self.env = LoweringEnv.of(evir)
        self.u = evir.types
        # A13: each IrStaticValue key this emission has used -> (C++ type, value
        # expression), in first-use order; `static_value_block` renders the accessors.
        self._static_values: dict[str, tuple[str, str]] = {}
        # deterministic temp counters — reproduced in walk order for byte-identity
        self._pipe_n = 0  # __pipe_N
        self._scope_n = 0  # __ev_scope_N (CONCURRENT)
        self._sync_n = 0  # __ev_sync_N (SYNCHRONIZED)
        self._ret_n = 0  # _ret_N (multi-assign)
        self._rep_n = 0  # _rep_N (REPEAT)
        self._inl_n = 0  # _inl_N_ (inline splice)
        self._task_n = 0  # task-N (PARALLEL)
        self._join_guard_n = 0  # __ev_jg_N (a CONCURRENT body's join guard, gh #753)
        self._recover_guard_n = 0  # __ev_rt_N / __ev_rg_N (a TRY's recover-type table)
        # [exit label, used] of the innermost PARALLEL body being emitted, or None
        # (outside a task, or in a lambda inside one): where a task's RETURN goes.
        self._task_exit: list | None = None
        self._scope_stack = []  # innermost enclosing CONCURRENT scope var (PARALLEL → spawn)
        self._class_names = None  # lazily-built set of declared class names
        self._module_class_names_cache = None  # lazily-built set of root-module class names
        self._to_string_classes = (
            None  # lazily-built set of root-module classes declaring toString()
        )
        self._last_line_directive = None  # (file, line) of last emitted #line — dedup
        self._cur_ret_class_shaped = False  # current method returns T* (→ .release())
        self._cur_ret_narrowed_type = None  # current method's covariant-narrowed return type
        self._cur_ret_reference = False  # current method RETURNS REFERENCE (→ _ev_ref_of wrap)
        self._cur_class_tparams = ()  # enclosing class type-params (WhenImplements subject test)
        self._cur_class = None  # enclosing IrClass (implicit-self call owner resolution)
        # Field/method same-name collision registry, keyed by class name. A class with both a
        # data field `X` and a method `X()` renames the field's C++ name to `_X`.
        # Built over every root class so cross-class access (`other.data` on another
        # ByteBuffer) renames against the RECEIVER's class, not the current one.
        # A class whose methods are free functions has no member function
        # for a field to collide with, so only a C++ template or a SINGLETON (which
        # keep their members, worklist C16 / S1) still needs the rename (C15).
        self._all_field_renames = {
            c.id.name: (
                {f.name: f"_{f.name}" for f in c.fields if f.name in {m.name for m in c.methods}}
                if c.type_params
                else {}
            )
            for c in evir.root.classes
        }
        self._cur_field_renames = {}  # current class's slice (set per emit_class)
        self._when_bounds = {}  # type-param → narrowed interface (active WHEN T IMPLEMENTS arm)
        self._when_bound_ids = {}  # the same bound by TypeId — what every lookup reads
        self._lens_narrowed = {}  # runtime-WHEN subject → its arm's `class_lens` (stmt_assign._narrowed_move)
        self._iface_methods = None  # lazy {iface: {method: IrMethodSig}} (EXTENDS-folded)
        self._cur_move_params = (
            frozenset()
        )  # current method's owning param names (→ std::move at consume sites)
        self._cur_ref_var_names = set()
        self._cur_const_tables: set[str] = set()  # CONSTANT T[] locals: C arrays of their cells
        self._cur_ref_locals = set()  # `=@`-bound reference locals (raw T*): `(*m)` on write
        self._in_unsafe = False  # set while emitting an `UNSAFE { }` body — gates the
        # opaque↔typed-handle auto-(un)wrap at FOREIGN-call boundaries
        self._cur_const_ref_params = set()  # current INIT's owning heap-class params lowered const-ref (→ const_cast move at consume)
        self._cur_borrowed_class_params = (
            set()
        )  # method const-ref heap-class params (borrowed → clone, never move)
        self._cur_slots = None  # current multi/pipe-return slots [(name,type,is_ref)] or None
        self._struct_by_name = None  # lazy {name: IrStruct} for POD recursion
        # FOREIGN BIND registry (bare C symbols): a recv-None/owner-None call whose
        # name is here emits with a global-scope `::` prefix + per-param handle casts.
        self._foreign_binds = {fb.name: fb for fb in evir.root.foreign_binds}
        # DEAD-CANDIDATE 2026-12-03 — nothing fills or reads _vo_methods: no method takes a
        # variadic `opaque` tail, and build_ir packs a variadic tail. Remove after a clean
        # full run:
        # # variadic-opaque methods (last param `variadic opaque`) → fixed-param
        # # count.
        # self._vo_methods = {}
        # Class-by-name map + EXTENDS parent name, for the inherited-method fallback
        # in `_callee_params`: a call to an INHERITED method (`dog->setSpecies(…)`
        # where setSpecies is declared on the base Animal) must still resolve the
        # callee's params so a handle-ABI-class arg routes through the borrow adapter
        # (`.get()`). Without it the param was invisible and the arg emitted bare — a
        # handle where the `const T*` borrow wants a pointer (surfaced by the flip).
        # QUALIFIED LOOKUPS: every class, interface, namespace
        # and CONVERSIONS host is found by its symbol (`Data:TextColumn`), never
        # its bare name. Two modules may each declare a `TextColumn` (Data, mda); the
        # bare-name maps this replaces were filled root-then-deps, so the dep's
        # overwrote the local's and a Data call reached mda's function.
        # `call_free._type_node` is the one door into these maps.
        from compiler.common.method_symbol import type_owner_symbol as _tos

        self._module_names = {m.name for m in [evir.root, *evir.deps] if m.name}
        self._class_by_symbol: dict = {}
        self._iface_by_symbol: dict = {}
        for _mod in [evir.root, *evir.deps]:
            for _c in _mod.classes:
                self._class_by_symbol.setdefault(_c.symbol or _tos(_c.id), _c)
                # A renamed instance view (cxx_emit/instances.py) spells a parent
                # edge `<module>:<identifier>`: the same class, by its other name.
                if _c.id.module:
                    self._class_by_symbol.setdefault(f"{_c.id.module}:{_c.id.name}", _c)
            for _i in getattr(_mod, "interfaces", ()) or ():
                self._iface_by_symbol.setdefault(getattr(_i, "symbol", None) or _tos(_i.id), _i)
                if _i.id.module:
                    self._iface_by_symbol.setdefault(f"{_i.id.module}:{_i.id.name}", _i)
        # Per-class INIT list (init + extra_inits) for CREATE arg shaping, keyed by
        # the class's TypeId (root first, so a local wins its slot).
        self._class_inits = {}
        # {(owner symbol, method name): [IrMethod | IrMethodSig]} — the callee's
        # parameters, for the call-arg emitter (`call_args._callee_method`). An
        # owner is a class, an interface, a NAMESPACE (borrow-ABI)
        # or a CONVERSIONS host's helpers, each under its own symbol.
        self._method_params: dict[tuple[str, str], list[ir.IrMethod | ir.IrMethodSig]] = {}
        for _mod in [evir.root, *evir.deps]:
            for _c in _mod.classes:
                _key = _c.symbol or _tos(_c.id)
                for _m in _c.methods:
                    self._method_params.setdefault((_key, _m.name), []).append(_m)
                inits = ([_c.init] if _c.init is not None else []) + list(_c.extra_inits)
                if inits:
                    self._class_inits.setdefault(_c.id, inits)
            for _i in _mod.interfaces:
                _key = getattr(_i, "symbol", None) or _tos(_i.id)
                for _sig in _i.methods:  # IrMethodSig, not IrMethod — own name
                    self._method_params.setdefault((_key, _sig.name), []).append(_sig)
            for _ns in _mod.namespaces:
                for _m in _ns.methods:
                    self._method_params.setdefault((_tos(_ns.id), _m.name), []).append(_m)
            for _cv in getattr(_mod, "conversions", ()):
                for _m in getattr(_cv, "helpers", ()):
                    self._method_params.setdefault((_tos(_cv.id), _m.name), []).append(_m)
        self._param_owners = {_o for _o, _ in self._method_params}

        # FINAL-class method inlining. Splice counter + per-splice emit
        # context (recv var, param/local renames, #line suppression). Root-module
        # classes only (dep classes are forward-decls).
        self._inline_counter = 0
        self._inline_recv = None  # `_inl_N_recv` while splicing a body
        self._inline_recv_sep = "->"  # member-access sep for the spliced recv
        # (`.` when the inlined receiver is a value
        # — const T&/value-class; `->` for a handle).
        # Defaults `->` so plain `this->` is unaffected.
        # Base state of the FINAL-inline gate. Honour the build target's
        # `--no-inline` (the inlining opt-out): when set, every call stays a real
        # call so run_inline_tests.sh can prove inline/no-inline behavioural
        # parity. call_args saves/restores this around the
        # foreign ref-arg re-emit (a REFERENCE-returning call must stay a real
        # pointer, not collapse to a value via the splice).
        self._suppress_inline = bool(evir.target.no_inline)
        self._inline_renames = {}  # body param/local name → prefixed name
        # SINGLE ACTIVE EXPRESSION OVERRIDE. None in every ordinary
        # path; the FINAL-inline splice sets it for the length of ONE argument
        # adaptation so the borrow adapter bridges from the hoisted owner local
        # instead of re-emitting the argument expression (see inline.py's
        # owner-hoist note).
        #
        # A (node, text) PAIR compared by `is`, not a dict keyed on `id()`: at
        # most one override is ever live, so a map overstates it — and an
        # id()-keyed lookup is the shape `test_nid_grep_zero` exists to keep out
        # of emit, since object identity is exactly what `nid` replaced.
        self._expr_override: tuple[object, str] | None = None
        # A FOREIGN call whose arrays are bounds-checked binds each
        # checked argument to a local ONCE, inside the call's lambda; while that
        # call's arguments are lowered, each such IR node (matched by
        # identity, `is` — the same test as `_expr_override`, never `id()`)
        # emits as its local, so no argument is evaluated twice. Set and
        # restored (in a `finally`) by `_emit_call_raw` alone.
        self._foreign_arg_override: tuple[tuple[object, str], ...] = ()
        self._inline_self_class = None  # the IrClass whose body is being spliced
        self._suppress_line = False  # no #line directives inside a splice
        self._cur_owner = None  # IrClass of the method being emitted
        # Out-of-line-bodies cutover: the kernel emit path sets this True to force
        # inline bodies (its per-class-header structure has no defs aggregate yet).
        self._force_inline_bodies: bool = False
        self._pending_fn_protos: list = []  # decl_class: free-function prototypes
        self._cur_flat_fields = False  # decl_class: the class being emitted has no constructor
        self._cur_body_owner = None  # decl_method: the class whose body a re-emitted copy is
        self._root_class_index = {c.id.name: c for c in evir.root.classes}

    # ── small helpers ─────────────────────────────────────────────────────────
    def _ty(self, t: ResolvedType) -> str:
        """Does:    lowers a resolved type to its C++ storage type.
        When:    nearly every emit mixin, wherever a type is spelled.
        Expects: t: a ResolvedType.
        Returns: the C++ type text.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an exception from type_lowering.lower_storage propagates.
        """
        return tl.lower_storage(t, self.u)

    @property
    def _src(self) -> str:
        """Does:    gives the build target's source file.
        When:    no caller in the compiler; per-statement spans carry their own file.
        Expects: nothing.
        Returns: the target's `source_file`.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return self.ir.target.source_file

    def _line_directive(self, span) -> str | None:
        """Does:    gives the `#line` directive for a statement, deduplicated against the last one
                 emitted anywhere in the module.
        When:    emit_stmt, before descending into the statement.
        Expects: span: the statement's span, or None.
        Returns: `#line <n> "<file>"`; None when the target emits no directives, the span has no
                 line or no file of its own, or the same file and line were emitted last.
        Mutates: self: records the directive's (file, line) in `_last_line_directive`.
        Fails:   None, as above.
        Errors:  never.

        The span's OWN file is required: a block statement (CONCURRENT, PARALLEL and the like)
        parses with an empty file, and falling back to the module's source file would emit a
        spurious directive. The per-statement file is load-bearing for multi-file modules.
        """
        # Dedup redundant consecutive directives (same file+line) — tracked by
        # `_last_line_directive` GLOBALLY across the module emit (set once, only
        # updated, never reset).
        # A `#line` is emitted only when the statement carries BOTH a line AND its
        # OWN source_file. A block statement
        # (CONCURRENT/PARALLEL/…) parses with an empty source_file → no directive;
        # so do NOT fall back to the module's self._src here (that would emit a
        # spurious `#line`). Per-statement source file is load-bearing
        # for MULTI-FILE modules (Main.ev + sibling .ev files).
        if not self.ir.target.emit_line_directives or not span or not span.line or not span.file:
            return None
        sf = span.file
        key = (sf, span.line)
        if self._last_line_directive == key:
            return None
        self._last_line_directive = key
        return f'#line {span.line} "{sf}"'

    # ═════════════════════════════════════════════════════════════════════════
    # Top-level walk: emit_cpp / emit_hpp and the declarations they order.
    # ═════════════════════════════════════════════════════════════════════════
    def _emit_foreign_prelude(self) -> list:
        """Does:    emits the native and manifest-foreign `#include`s, at global scope.
        When:    emit_cpp and emit_hpp, before the module namespace opens: a system header cannot
                 be included inside a namespace.
        Expects: nothing.
        Returns: the lines: native headers as `"..."`, then foreign headers, `./`-prefixed as
                 local `"..."` and bare as system `<...>`; empty when there are none.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        The bound constants used to be emitted here too; they are members of the module namespace
        now (_emit_foreign_constant_members).
        """
        out = []
        for nh in self.ir.target.native_headers:
            out.append(f'#include "{nh}"')
        for fh in self.ir.target.foreign_headers:
            if fh.startswith("./"):
                out.append(f'#include "{fh[2:]}"')
            else:
                out.append(f"#include <{fh}>")
        return out

    def _emit_foreign_constant_members(self) -> list:
        """Does:    emits the module's file-level FOREIGN BIND CONSTANTs as members of the module
                 namespace: `const T _ev_fbc_<NAME> = NAME;`.
        When:    emit_cpp and emit_hpp, just after `namespace <mod> {` opens.
        Expects: nothing.
        Returns: one line per distinct name, then a blank line; empty when there are none.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an exception from type lowering propagates.

        They were a global anonymous namespace before, in a header every consumer includes, so a
        module binding a C name the kernel or a sibling module also bound redefined the symbol in
        the consumer's translation unit. Owned by the module namespace, `A::_ev_fbc_X` and
        `B::_ev_fbc_X` are two members, and a module's own member wins unqualified lookup inside
        its namespace over anything a using-directive brings in. `const` at namespace scope has
        internal linkage, so the `.hpp` and `.cpp` each get their own copy. ONE definition per
        name: FOREIGN scope is per file, so two files of the module may bind the same
        symbol; whether those declarations agree is E2097's decision, made in the analyzer.
        """
        out = []
        emitted: set[str] = set()
        for fc in self.ir.root.foreign_constants:
            if fc.name in emitted:
                continue
            emitted.add(fc.name)
            out.append(f"const {tl.lower_storage(fc.type, self.u)} _ev_fbc_{fc.name} = {fc.name};")
        if out:
            out.append("")
        return out

    _STRING_FAMILY_TRAIT = {"String", "DynamicString", "ByteBuffer", "DynamicByteBuffer"}

    def _module_blittable_trait_block(self, root, mod, *, reopen_using: bool):
        """Does:    emits the `ev_is_blittable<T> : true_type` specializations for the module's
                 blittable STRUCTs and VALUE CLASSes, the non-kernel counterpart of
                 kernel_emit's trait emission.
        When:    emit_cpp (`reopen_using=False`) and emit_hpp (`reopen_using=True`), after the
                 class forward declarations.
        Expects: root: the root IrModule. mod: the module namespace's name. reopen_using: repeat
                 `using namespace ENVZN;` after reopening the namespace.
        Returns: lines that forward-declare the blittable structs, close `{mod}`, specialize
                 inside `namespace ENVZN`, and reopen `{mod}`; empty when the module has no
                 blittable value type, so the caller keeps its spacing.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Without it a blittable module value type's `T[]` selects `_ObjectArray` (handle-bearing,
        clone-on-copy) instead of `_ValueArray` (flat). The specialization must live in `namespace
        ENVZN` and be visible before any `EvArray<T>` instantiation; it names the incomplete
        forward-declared types, which is legal because `EvArray<T>` instantiates later.
        Eligibility and the spec shape come from cxx_emit/blittable_traits, the rule the kernel
        path uses, so the two cannot drift. A generic type is eligible only when its TEMPLATE
        qualifier forces every type parameter blittable. The String family stays `_ObjectArray`.
        """
        # Eligibility + spec shape live in the SHARED cxx_emit/blittable_traits
        # helper — the SAME rule the kernel path (kernel_emit.py) uses, so the two
        # can never drift again. A GENERIC type is eligible only when its TEMPLATE
        # qualifier forces every type param blittable (all_type_params_blittable);
        # non-generic types use the plain per-name specialization. Module specs are
        # ENVZN-qualified with the `{mod}::` prefix (the kernel omits it — its
        # headers already sit inside namespace ENVZN).
        from compiler.cxx_emit.blittable_traits import is_trait_eligible, trait_spec, forward_decl

        b_structs = [s for s in root.structs if is_trait_eligible(s, self.u.is_blittable)]
        b_vcs = [
            c
            for c in root.classes
            if c.is_value_class and is_trait_eligible(c, self.u.is_blittable)
        ]
        if not b_structs and not b_vcs:
            return []

        out = []
        for s in b_structs:  # value classes already fwd-declared
            out.append(forward_decl(s, "struct"))
        out.append("")
        out.append(f"}} // namespace {mod}")
        out.append("")
        out.append("namespace ENVZN {")
        for x in list(b_structs) + list(b_vcs):
            out.append(trait_spec(x, f"{mod}::"))
        out.append("} // namespace ENVZN")
        out.append("")
        out.append(f"namespace {mod} {{")
        if reopen_using:
            out.append("using namespace ENVZN;")
        out.append("")
        return out

    def static_value_block(self, *, namespaced: bool = True, keys=None) -> list:
        """Does:    renders the accessor of every IrStaticValue this emission used (A13), as lines
                 for global scope, in first-use order.
        When:    emit_cpp and emit_hpp; kernel_emit (`namespaced=False`); instances.py, per
                 instance. Call it after every body is rendered: rendering records them.
        Expects: namespaced: False for the kernel, whose headers are included inside `namespace
                 ENVZN`. keys: limits the block to those keys (a kernel instance unit's own), or
                 None for all.
        Returns: render_static_values' lines; empty when none was used, so a file without one is
                 unchanged.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        statics = self._static_values
        if keys is not None:
            statics = {k: v for k, v in statics.items() if k in keys}
        return render_static_values(statics, namespaced=namespaced)

    def emit_cpp(self) -> str:
        """Does:    emits the module's `.cpp`: the includes, the foreign prelude, the forward
                 declarations, every declaration and out-of-line body inside the module
                 namespace, and for an executable the lens dispatchers and `main`.
        When:    cxx_emit/driver.py, for the source file; tests.
        Expects: nothing; for an executable, `_dispatch_plan` must be set.
        Returns: the file's text, with the static accessors (A13) spliced in ahead of the module
                 namespace once every body is rendered.
        Mutates: self: clears `_emitting_header`; the emission advances the temp counters and
                 records static values and pending prototypes.
        Fails:   never.
        Errors:  AssertionError for an executable with no dispatch plan: a compiler bug, never a
                 user error. An exception from a lowering propagates.

        The executable DEFINES every lens dispatcher over its closed world
        after its module is complete. `main` is lowered from the EvIR's entry, which build_ir
        built for the executable; with no entry class an empty line takes its place.
        """
        self._emitting_header = False
        parts = [
            '#include "ENVZN.hpp"',
            "#include <bit>",
            "#include <iostream>",
            "#include <array>",
            "#include <thread>",
            "#include <atomic>",
            "#include <cerrno>",
            "#include <cstring>",
        ]
        # dep includes — sibling-module headers.
        for dep in self.ir.target.dep_names:
            parts.append(f'#include "{dep}.hpp"')
        # V1 Part E: native + manifest-foreign headers at global scope; the
        # FOREIGN BIND CONSTANT members follow inside the module namespace.
        parts.extend(self._emit_foreign_prelude())
        mod = self.ir.target.module_name
        # Each template instance's class, forward-declared in its home
        # namespace before any module class can name it (`cxx_emit/instances.py`).
        parts.extend(self._instance_prelude)
        parts.append("")
        parts.append("using namespace ENVZN;")
        parts.append("")
        statics_at = len(parts)  # A13: the static accessors go here, once rendered
        parts.append(f"namespace {mod} {{")
        parts.append("")
        parts.extend(self._emit_foreign_constant_members())
        root = self.ir.root
        # forward declarations
        #
        for c in root.classes:
            if c.type_params:
                tp = ", ".join(f"typename {p}" for p in c.type_params)
                # if _has_sg:
                #     tp = (tp + ", " if tp else "") + "int32_t INLINE = 0, ENVZN::EvArrayMode MODE = ENVZN::EvArrayMode::_GROWABLE"
                parts.append(f"template<{tp}> class {c.id.name};")
            else:
                cn = f"_{c.id.name}" if c.is_singleton else c.id.name
                parts.append(f"class {cn};")
        if self._instance_iface_includes:
            # An interface instance names this module's interfaces
            # (`ReferenceIterator[Transform]`), and they are defined after it.
            parts.extend(
                f"class {i.id.name};"
                for i in root.interfaces
                if not getattr(i, "type_params", None)
            )
            # …and its STRUCTs, which it names through pointers too
            # (`ReferenceIterator[Pair]`'s `const Pair*`, structSmoke flag-on).
            parts.extend(f"struct {st.id.name};" for st in root.structs)
        # A native array's instance precedes the module's layouts when a module
        # class holds it (instances._early_instances), and names its element in
        # its signatures: the module's ENUMs (opaque, as they are defined) and
        # STRUCTs are declared ahead of it.
        parts.extend(
            f"enum class {en.id.name} : {enum_backing_cpp(en)};"
            for en in getattr(root, "enums", ()) or ()
        )
        parts.extend(f"struct {st.id.name};" for st in root.structs)
        parts.extend(self._instance_iface_includes)  # base interfaces first
        _tb = self._module_blittable_trait_block(root, mod, reopen_using=False)
        if _tb:
            parts.extend(_tb)
        elif root.classes:
            parts.append("")
        parts.extend(self._emit_decls(root))
        parts.append(f"}} // namespace {mod}")
        parts.append("")
        if self.ir.target.is_executable:
            # The executable DEFINES every lens dispatcher over its closed world,
            # after its own module is complete.
            assert self._dispatch_plan is not None, (
                "an executable needs its dispatch plan to define its lens dispatchers"
            )
            parts.extend(self.emit_dispatch_definitions(self._dispatch_plan))
            parts.append("")
            # Lowered FROM the EvIR's entry (translate request entry_main), which
            # build_ir built for this executable — "" when it found no entry class,
            # then a blank, as before.
            main = getattr(self.ir.root, "main", None)
            parts.append(self._emit_main(main, mod) if main is not None else "")
            parts.append("")
        parts[statics_at:statics_at] = self.static_value_block()
        return "\n".join(parts)

    def emit_hpp(self) -> str:
        """Does:    emits the module's `.hpp`: the same declarations and bodies as emit_cpp, with
                 `#pragma once`, the reduced include set (ENVZN.hpp, <array> and the
                 dependencies), no dispatchers and no `main`.
        When:    cxx_emit/driver.py, for the header; tests.
        Expects: nothing.
        Returns: the header's text, with the static accessors spliced in ahead of the namespace.
        Mutates: self: sets `_emitting_header` (C18), so library definitions stay in the `.cpp`
                 and the header keeps only their prototypes; the emission advances the temp
                 counters and records static values.
        Fails:   never.
        Errors:  none of its own; an exception from a lowering propagates.

        The foreign prelude IS emitted here, at global scope before the module namespace, and the
        FOREIGN BIND CONSTANT members inside it, as in emit_cpp. A consuming module inlines this
        header's foreign-using bodies (Networking's `::getaddrinfo` / `_ev_fbc_SOCK_STREAM`), so
        the staged `<Module>.hpp` must be self-contained. The `.cpp` and `.hpp` are separate full
        emissions, neither including the other, so emitting in both never double-defines within
        one translation unit; and because the constants are namespace members, a consumer that
        binds the same C name owns a different member.
        """
        self._emitting_header = True  # C18: library definitions stay in the .cpp
        parts = ["#pragma once", '#include "ENVZN.hpp"', "#include <array>"]
        for dep in self.ir.target.dep_names:
            parts.append(f'#include "{dep}.hpp"')
        # V1 Part E foreign prelude — global scope, before `namespace {mod}`
        # opens (system headers can't nest in a namespace). The bound
        # constants follow as members of the namespace. Same calls
        # `emit_cpp` makes.
        parts.extend(self._emit_foreign_prelude())
        mod = self.ir.target.module_name
        parts.extend(self._instance_prelude)  # as in emit_cpp
        parts.append("")
        statics_at = len(parts)  # A13: the static accessors go here, once rendered
        parts.append(f"namespace {mod} {{")
        parts.append("using namespace ENVZN;")
        parts.append("")
        parts.extend(self._emit_foreign_constant_members())
        root = self.ir.root
        # forward declarations (identical to emit_cpp:201-207)
        for c in root.classes:
            if c.type_params:
                tp = ", ".join(f"typename {p}" for p in c.type_params)
                parts.append(f"template<{tp}> class {c.id.name};")
            else:
                cn = f"_{c.id.name}" if c.is_singleton else c.id.name
                parts.append(f"class {cn};")
        if self._instance_iface_includes:
            # An interface instance names this module's interfaces
            # (`ReferenceIterator[Transform]`), and they are defined after it.
            parts.extend(
                f"class {i.id.name};"
                for i in root.interfaces
                if not getattr(i, "type_params", None)
            )
            # …and its STRUCTs, which it names through pointers too
            # (`ReferenceIterator[Pair]`'s `const Pair*`, structSmoke flag-on).
            parts.extend(f"struct {st.id.name};" for st in root.structs)
        # A native array's instance precedes the module's layouts when a module
        # class holds it (instances._early_instances), and names its element in
        # its signatures: the module's ENUMs (opaque, as they are defined) and
        # STRUCTs are declared ahead of it.
        parts.extend(
            f"enum class {en.id.name} : {enum_backing_cpp(en)};"
            for en in getattr(root, "enums", ()) or ()
        )
        parts.extend(f"struct {st.id.name};" for st in root.structs)
        parts.extend(self._instance_iface_includes)  # as in emit_cpp
        _tb = self._module_blittable_trait_block(root, mod, reopen_using=True)
        if _tb:
            parts.extend(_tb)
        elif root.classes:
            parts.append("")
        parts.extend(self._emit_decls(root))
        parts.append(f"}} // namespace {mod}")
        parts.append("")
        parts[statics_at:statics_at] = self.static_value_block()
        return "\n".join(parts)

    def _emit_main(self, main: "ir.IrMain", module_ns: str) -> str:
        """Does:    emits `int main(int argc, char* argv[])` from the EvIR's IrMain: enter the
                 stack checker, build every SINGLETON, build and stamp the entry object, run its
                 INIT chain, run it, and report an uncaught failure.
        When:    emit_cpp, for an executable whose EvIR has an entry.
        Expects: main: the IrMain, whose body is one IrTry with an Error catch and a catch-all,
                 each reporting through an IrReportUncaught. module_ns: the module namespace, or
                 "".
        Returns: the function's C++ text. A TaskStarterWithOptions entry (`takes_options`) builds
                 the `String[]` argument array at argc and keeps `entryRun(&args)` as its code;
                 a plain entry keeps 0 when `start()` succeeds, else 1. Either failure handler
                 records the failure as the stop's reason (a ProgramStop only begins stopping)
                 and keeps 1. After the try, main returns `ev_stop_main_finish(code)`: the code
                 itself when the program is not stopping; otherwise, once the kernel threads
                 have ended (or the stop deadline passed), the first reason is written once and
                 its exit code returned (graceful-exit design, P8).
        Mutates: nothing of its own.
        Fails:   never.
        Errors:  AssertionError when the body is not that shape: a compiler bug, never a user
                 error. A ValueError when it does not hold exactly one statement.

        Everything is read off the node, so this backend and the LLVM one cannot disagree.
        `ev_stack_main_enter` comes first: it records the thread stack size and installs the
        stack-overflow handler before any Envzn code runs (M5.D). Program-entry design:
        the entry class declares no INIT, so it is default-constructed on the stack,
        stamped (a lens call reads its tag) and its chain run by `_ev_init`. C has no
        static constructors, so each SINGLETON is built by an explicit INIT
        first, a dependency's before its consumer's.
        """
        entry_class = main.entry  # a TypeId: lookups are qualified
        cls_ref = f"{module_ns}::{entry_class.name}" if module_ns else entry_class.name
        [guarded] = main.body
        assert isinstance(guarded, ir.IrTry) and guarded.catch_all is not None
        error_report, other_report = guarded.catches[0].body[0], guarded.catch_all[0]
        assert isinstance(error_report, ir.IrReportUncaught)
        assert isinstance(other_report, ir.IrReportUncaught)
        # Program-entry design: the entry class declares no INIT, so it
        # is default-constructed. A TaskStarterWithOptions entry hands the argument
        # array to the compiler-written entryRun (REFERENCE String[]: borrowed), which
        # answers with the exit code; a plain TaskStarter entry never sees argv.
        if main.takes_options:
            from compiler.cxx_emit.names import instance_identifier

            # `String[]` is its NativeArray instance: the array is built at argc and
            # each slot written (the shape an array literal takes).
            _args_t = "ENVZN::" + instance_identifier("ENVZN:NativeArray[ENVZN:String]")
            _fill = (
                "        for (int i = 0; i < argc; i++) static_cast<_ev_unique<String>*>"
                "(args.store.data)[i] = ENVZN::_string_from_utf8(argv[i]);"
            )
            run = [
                f"        {_args_t} args(static_cast<int64_t>(argc)); args.store.length = argc;",
                _fill,
                f"        {cls_ref} m;",
                "        ENVZN::_ev_stamp_classname(&m);",
                "        _ev_init(&m);",
                f"        __ev_rc = {self._call_by_name(entry_class, 'entryRun', 'm', '.', '&args', 1)};",
            ]
        else:
            run = [
                f"        {cls_ref} m;",
                # The entry object is built on the stack, not by make_ev_unique, so
                # it is stamped here: a lens call on it reads its tag.
                "        ENVZN::_ev_stamp_classname(&m);",
                # The entry class declares no INIT (E9069) but may EXTENDS
                # one that does (program-entry design), so its chain runs here, after
                # the stamp, in make_ev_unique's order — else a parent's CLEANUP runs
                # on a level its INIT never built.
                "        _ev_init(&m);",
                f"        _EvStatus s = {self._call_by_name(entry_class, 'start', 'm', '.', '', 0)};",
                "        __ev_rc = s.kind == _EvStatus::StatusKind::SUCCESS ? 0 : 1;",
            ]
        # C has no static constructors. Every SINGLETON of the
        # world is built by an explicit INIT before the entry runs, a dependency's
        # before its consumer's.
        from compiler.cxx_emit.emitter import dispatch as _dispatch

        singleton_inits = []
        for _mod in [*self.ir.deps, self.ir.root]:
            for _c in _mod.classes:
                if _c.is_singleton and not _c.type_params:
                    _ns = _dispatch.cxx_namespace(_dispatch.owner_symbol(_c))
                    singleton_inits.append(f"        _ev_init(&::{_ns}::{_c.id.name});")
        return "\n".join(
            [
                "int main(int argc, char* argv[]) {",
                f"    ev_stack_main_enter({main.stack_bytes});",
                "    int __ev_rc = 1;",
                "    try {",
                *singleton_inits,
                *run,
                "    } catch (ENVZN::EvRaised& __ev_raised) {",
                "        // A ProgramStop is a consequence of a stop, never a reason; any other",
                "        // failure is recorded as the stop's reason, and main reports it once, at its end.",
                "        if (::ev_is(::ev_tag_of(__ev_raised.obj), &ENVZN::ProgramStop::_ev_type)) {",
                "            ::ev_stop_begin();",
                "        } else {",
                "            const Error& e = *static_cast<const Error*>(__ev_raised.obj);   // the Error lens (X26)",
                self._s_record_uncaught(error_report, 1, 12),
                "        }",
                "        __ev_rc = 1;",
                "    } catch (...) {",
                self._s_record_uncaught(other_report, 1, 8),
                "        __ev_rc = 1;",
                "    }",
                "    // After the entry object is gone: when stopping, wait for the kernel threads (to",
                "    // the stop deadline), write the first reason once, and return its exit code.",
                "    return ::ev_stop_main_finish(__ev_rc);",
                "}",
            ]
        )

    def _s_record_uncaught(self, s: "ir.IrReportUncaught", exit_code: int, indent: int) -> str:
        """Does:    emits an entry frame's uncaught-failure report as the stop's recorded reason:
                 the text, then, for an Error, its message, stored by `ev_stop_supply` /
                 `ev_stop_supply_msg` (EV_stop.h) rather than written.
        When:    _emit_main and emit_thread_entry, in their handlers.
        Expects: s: the IrReportUncaught. exit_code: the code main returns when this is the
                 first reason. indent: the column.
        Returns: the statement's C++ text. The bound error is a `const Error&` in the handler,
                 so its message is a member read.
        Mutates: nothing.
        Fails:   AssertionError when `message` is not a field read of the bound local.
        Errors:  never.

        It only supplies the text: the raise already began the stop and counted the failure
        (`_ev_raise`), so the entry frame's copy is stored only when no reason is stored yet,
        and never counts as one more. main writes the reason once, in `ev_stop_main_finish`.
        """
        pad = " " * indent
        if s.message is None:
            return f"{pad}::ev_stop_supply({_c_str(s.text)}, {exit_code});"
        m = s.message
        # The handler binds `const Error& e`, so the field read is a member read; the field's
        # name is the node's, never spelled here.
        assert isinstance(m, ir.IrFieldRead) and isinstance(m.obj, ir.IrVarRef)
        msg = f"{nm.cxx_spelling(m.obj)}.{m.field}"
        return f"{pad}::ev_stop_supply_msg({_c_str(s.text)}, &({msg}).store, {exit_code});"

    def emit_thread_entry(self, te: ir.IrThreadEntry) -> str:
        """Does:    emits the kernel's `EV_thread_entry.cpp`: `extern "C" void ev_thread_entry
                 (int64_t)` from the EvIR's IrThreadEntry.
        When:    kernel_emit, writing the kernel's thread entry.
        Expects: te: the IrThreadEntry, whose body is one IrTry around one expression statement,
                 with an Error catch and a catch-all each reporting through an
                 IrReportUncaught.
        Returns: the file's text. The function calls the kernel's `ThreadEntry.run(id)` inside
                 the two handlers, so a panic never unwinds into pthread's C frame. A thread
                 frame never ends the process: a ProgramStop ends the thread quietly, and any
                 other failure is recorded as the stop's reason with the node's exit code
                 (main returns it), and the thread ends (graceful-exit design, P2).
        Mutates: nothing of its own.
        Fails:   never.
        Errors:  AssertionError when the body is not that shape: a compiler bug, never a user
                 error. A ValueError when the body or the try does not hold exactly one
                 statement.

        Defined inside `namespace ENVZN` so the call reads as every kernel body's does; C linkage
        makes it the global symbol the C header declares.
        """
        [guarded] = te.body
        assert isinstance(guarded, ir.IrTry) and guarded.catch_all is not None
        [run_stmt] = guarded.body
        assert isinstance(run_stmt, ir.IrExprStmt)
        error_report, other_report = guarded.catches[0].body[0], guarded.catch_all[0]
        assert isinstance(error_report, ir.IrReportUncaught)
        assert isinstance(other_report, ir.IrReportUncaught)
        return "\n".join(
            [
                "// AUTO-GENERATED from the kernel's EvIR (IrThreadEntry) — do not edit.",
                "// The C entry of every thread RawThread starts (EV_stack_checker.h).",
                "",
                '#include "ENVZN.hpp"',
                "",
                "namespace ENVZN {",
                "",
                f'extern "C" void {te.symbol}(int64_t {te.param}) {{',
                "    try {",
                f"        {self.emit_expr(run_stmt.expr)};",
                "    } catch (ENVZN::EvRaised& __ev_raised) {",
                "        // A thread frame never ends the process. A ProgramStop ends the thread quietly;",
                "        // any other failure is recorded as the stop's reason (main writes it once),",
                "        // and the thread ends.",
                "        if (::ev_is(::ev_tag_of(__ev_raised.obj), &ProgramStop::_ev_type)) return;",
                "        const Error& e = *static_cast<const Error*>(__ev_raised.obj);   // the Error lens (X26)",
                self._s_record_uncaught(error_report, te.exit_code, 8),
                "    } catch (...) {",
                self._s_record_uncaught(other_report, te.exit_code, 8),
                "    }",
                "}",
                "",
                "} // namespace ENVZN",
                "",
            ]
        )

    def _s_IrReportUncaught(self, s: "ir.IrReportUncaught", indent: int) -> str:
        """Does:    emits an entry's uncaught-failure report on stderr: the text, then, for an
                 Error, its message and a newline.
        When:    statement emit, through node_lowering's IrReportUncaught entry. The entry
                 frames (_emit_main, emit_thread_entry) record the report instead, through
                 _s_record_uncaught.
        Expects: s: the IrReportUncaught. indent: the column.
        Returns: the statements' C++ text. The bound error is a `const Error&` in the handler, so
                 its message is a member read, written by the C floor's writer (EV_cstr.h).
        Mutates: nothing.
        Fails:   AssertionError when `message` is not a field read of the bound local.
        Errors:  none of its own; an exception from lowering the error expression propagates.
        """
        pad = " " * indent
        lines = [f"{pad}ENVZN::_ev_eputs({_c_str(s.text)});"]
        if s.message is not None:
            m = s.message
            # The handler binds `const Error& e`, so the field read is a member read; the
            # field's name is the node's, never spelled here.
            assert isinstance(m, ir.IrFieldRead) and isinstance(m.obj, ir.IrVarRef)
            msg = f"{nm.cxx_spelling(m.obj)}.{m.field}"
            # The C floor's writer (EV_cstr.h), byte-for-byte `_ev_eputs_u32`'s output.
            lines.append(f"{pad}::ev_write_utf32_as_utf8(2, &({msg}).store);")
            lines.append(f"{pad}ENVZN::_ev_eputs({_c_str(chr(10))});")
        return "\n".join(lines)

    def _group_is_slot_legal(self, g) -> bool:
        """Does:    tests whether a GROUP has a C++ storage form.
        When:    _emit_decls, choosing the groups that get a `using` alias.
        Expects: g: an IrGroup.
        Returns: False when a member is itself a group or a bare parametric head (`Array`, which
                 names no one instantiation); True otherwise: primitive, class, struct and
                 interface members all lower to a concrete alternative.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        Answered from the type universe rather than re-derived from names.
        """
        return not any(self.u.is_group(m) or self.u.is_parametric(m) for m in g.members)

    def _emit_decls(self, root: IrModule) -> list:
        """Does:    emits a module's declarations in dependency order: CONVERSIONS hosts, the
                 forward declarations of local GROUP member classes, the slot-legal groups,
                 enums, interfaces, unions, structs, namespace declarations, the classes
                 topo-sorted, the template-instance includes, the out-of-line definitions and
                 the namespace definitions, each followed by a blank line.
        When:    emit_cpp and emit_hpp.
        Expects: root: the root IrModule.
        Returns: the lines.
        Mutates: nothing of its own; the declaration emitters record prototypes and pending
                 definitions on the emitter.
        Fails:   never.
        Errors:  none of its own; an exception from a declaration's emit propagates.

        Only SLOT-LEGAL groups get storage: `variant<EvNumeric, EvGroup_Text>` names an
        alias the kernel never emits, and `variant<_ev_unique<Array>>` a template with no
        arguments, both invalid C++ from a declaration alone; naming such a group where storage is
        required is E6083, and general group storage is not built yet.
        Only THIS module's classes are forward-declared for the groups: declaring a kernel class
        such as `String` in the module namespace would shadow `ENVZN::String`, not declare it.
        Namespaces are split: declarations before the classes, so a class may call a
        namespace function; definitions after, so a namespace body may use a complete class. A
        SINGLETON class is renamed `_Name` and followed by its global instance. In the
        header a library definition (LIB_MARK, C18) is left out; the `.cpp` keeps it.
        """
        parts = []
        for cv in root.conversions:
            parts.append(self.emit_conversions(cv))
            parts.append("")
        # GROUP member classes forward-declared before the variant `using` aliases.
        #
        # Only SLOT-LEGAL groups get storage. A group whose members
        # include another group, or a bare parametric head, has no C++ storage
        # form: `variant<EvNumeric, EvGroup_Text>` names an alias the kernel
        # never emits, and `variant<_ev_unique<Array>>` names a template with no
        # arguments. Both are invalid C++ produced from a DECLARATION ALONE,
        # with no use site.
        #
        # Skipping is the classification/storage split, not a silent drop: such
        # a group still classifies (template qualifiers read the closure), and
        # naming it where storage is required is E6083. Storage for the general
        # case is not built yet.
        slot_legal = [g for g in root.groups if self._group_is_slot_legal(g)]
        # …and only THIS MODULE'S classes get forward-declared. The declaration
        # exists because the `using` aliases are emitted ahead of the classes, so
        # a module-local member would otherwise be an incomplete type. A member
        # that is a KERNEL class is already complete (its header is included),
        # and a primitive member is not a class at all — declaring either emits
        # `class String;` INTO THE MODULE'S OWN NAMESPACE, which does not
        # forward-declare `ENVZN::String`, it SHADOWS it:
        #
        #     cannot initialize a parameter of type 'const String *' with an
        #     rvalue of type 'groupOfGroupsSmoke::String *'
        #     note: 'groupOfGroupsSmoke::String' is not defined, but forward
        #           declared here
        #
        # `GROUP Text { String, … }` in a module would emit exactly this.
        # Restricting to `root.classes` avoids it.
        local_classes = {c.id.name for c in root.classes}
        group_members = {m.name for g in slot_legal for m in g.members}
        for name in sorted(group_members & local_classes):
            parts.append(f"class {name};")
        for g in slot_legal:
            parts.append(self.emit_group(g))
            parts.append("")
        for e in root.enums:
            parts.append(self.emit_enum(e))
            parts.append("")
        ool_defs: list = []  # out-of-line DEFINITIONS (cutover; interfaces' forwarders too)
        for i in root.interfaces:
            parts.append(self.emit_interface(i))
            parts.append("")
            ool_defs.extend(getattr(self, "_pending_class_defs", None) or [])
        for u in getattr(root, "unions", ()):
            parts.append(self.emit_union(u))
            parts.append("")
        for s in root.structs:
            parts.append(self.emit_struct(s))
            parts.append("")
        # NAMESPACEs (IrNamespace) are split decl-before / defs-after the classes:
        # a class may call a namespace free function (declarations
        # must precede it) AND a namespace body may call a sibling class method
        # (the class must be complete first). DECLARATIONS — nested types,
        # CONSTANT data, free-fn signatures — emit here, before the classes.
        for ns in root.namespaces:
            parts.append(self.emit_namespace_decl(ns))
            parts.append("")
        for c in self._topo_sort(root.classes):
            body = self.emit_class(c)
            # SINGLETON CLASS → `_Name` rename + global `inline _Name Name;`
            # instance.
            if c.is_singleton:
                parts.append(self._singleton_class_rename(body, c.id.name))
                parts.append(self._singleton_instance_decl(c.id.name))
            else:
                parts.append(body)
            parts.append("")
            # Out-of-line-bodies cutover: emit_class stashed this class's method
            # definitions (empty in the inline path + for template/singleton
            # classes, which stay inline). Collect them for the tail below.
            ool_defs.extend(getattr(self, "_pending_class_defs", None) or [])
        # The include rule: the template instances' headers go
        # HERE — after every module class layout, so an instance storing one
        # inline sees it complete; before every out-of-line body, so a body may
        # use an instance's members. Closes and reopens the module namespace
        # (a header cannot be included inside it). Empty without instances.
        parts.extend(self._instance_includes)
        # Out-of-line method DEFINITIONS — after every class LAYOUT is complete,
        # so any body may use any class freely (the whole point of the cutover).
        if ool_defs:
            for d in ool_defs:
                # C18: a library definition is the `.cpp`'s alone; a header carries
                # its prototype (decl_class.LIB_MARK).
                if d.startswith(self.LIB_MARK):
                    if getattr(self, "_emitting_header", False):
                        continue
                    d = d[len(self.LIB_MARK) :]
                parts.append(d)
                parts.append("")
        # NAMESPACE free-function DEFINITIONS: now that every class is
        # fully defined, emit the bodies. emit_namespace_defs returns "" for a
        # constants-only namespace, so no empty block is appended.
        for ns in root.namespaces:
            defs = self.emit_namespace_defs(ns)
            if defs:
                parts.append(defs)
                parts.append("")
        return parts

    # ── singleton string helpers (pure string rewrites) ───────────────────────
    def _singleton_class_rename(self, body: str, name: str) -> str:
        """Does:    renames a singleton class's emitted body from `Name` to `_Name`: the class
                 header, the zero-argument constructor forms and every `Name::` qualifier, so
                 the bare `Name` is free to name the global instance.
        When:    _emit_decls, and kernel_emit for a kernel singleton.
        Expects: body: the class's emitted text. name: the class name.
        Returns: the renamed text; a `Name::` already preceded by `_` is left alone.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        import re as _re

        body = (
            body.replace(f"class {name} ", f"class _{name} ")
            .replace(f"{name}() {{", f"_{name}() {{")
            .replace(f"{name}() :", f"_{name}() :")
        )
        return _re.sub(rf"(?<!_){_re.escape(name)}::", f"_{name}::", body)

    def _singleton_instance_decl(self, name: str) -> str:
        """Does:    gives a singleton's global-instance lines: the instance held in never-
                 destroyed storage, `inline ENVZN::_ev_forever<_Name> Name_storage{};`, and the
                 name every use reads, `inline _Name& Name = Name_storage.v;`.
        When:    _emit_decls, and kernel_emit for a kernel singleton.
        Expects: name: the class name.
        Returns: the two lines, joined by a newline.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        `_ev_forever` (EV_forever.hpp) keeps the instance from registering a destructor at
        exit, where a thread still running could read it (gh #752). The reference is bound
        to a static's member, a constant expression, so it needs no dynamic initialization,
        and `Name.member` and `&Name` read exactly as they did on the object itself.
        """
        # DEAD-CANDIDATE 2026-12-30 a plain inline instance registers its destructor at exit (gh #752):
        #     return f"inline _{name} {name};"
        return f"inline ENVZN::_ev_forever<_{name}> {name}_storage{{}};\ninline _{name}& {name} = {name}_storage.v;"

    def _topo_sort(self, classes):
        """Does:    orders classes so a base or used class precedes its user: Kahn's algorithm with
                 a sorted queue, so the order is deterministic.
        When:    _emit_decls.
        Expects: classes: the root module's IrClasses.
        Returns: the classes in order; those left in a cycle follow in declaration order.
        Mutates: nothing.
        Fails:   never; a cycle falls back to declaration order.
        Errors:  never.

        Edges: EXTENDS, IMPLEMENTS (when the interface is also a class here) and field types,
        collection element type arguments included. With bodies out of line, a method's
        return, parameter or body use of another class no longer constrains layout order, so
        those edges are added only when bodies are inline. Dropping them removes the method/body
        false-cycle source (such as the String<->Error tangle).
        A residual cycle is then over soft edges only (handle or wrapper type arguments), where
        declaration order is a valid layout; a genuine by-value cycle is rejected upstream by
        E4028 before emit runs.
        """
        # Out-of-line-bodies cutover: with bodies emitted after every class, a
        # method's return/param/BODY use of another class no longer constrains
        # class LAYOUT order (the body is compiled where all types are complete).
        # So the sort drops those edges and keeps only the STRUCTURAL ones —
        # EXTENDS, IMPLEMENTS (base subobjects), and field types. This removes the
        # method/body false-cycle source (notably the String<->Error tangle). Any residual cycle
        # is then over SOFT edges only (handle/wrapper field type-args), where the decl-order
        # fallback is always a valid layout order — a genuine by-value cycle is rejected
        # upstream by E4028 (recursive_value_type) before emit ever runs.
        ool = self._bodies_outofline()
        names = {c.id.name for c in classes}
        deps = {c.id.name: set() for c in classes}
        for c in classes:
            d = deps[c.id.name]
            if c.extends and c.extends.name in names:
                d.add(c.extends.name)
            for i in c.implements:
                if i.name in names:
                    d.add(i.name)
            for f in c.fields:
                self._collect_type_classes(f.type, d, names, c.id.name)
            if not ool:
                for m in c.methods:
                    self._collect_type_classes(m.return_type, d, names, c.id.name)
                    for p in m.params:
                        self._collect_type_classes(p.type, d, names, c.id.name)
                    self._collect_body_class_refs(m.body, d, names, c.id.name)
        in_degree = {n: 0 for n in names}
        rev = {n: set() for n in names}
        for n, ds in deps.items():
            for dep in ds:
                rev[dep].add(n)
                in_degree[n] += 1
        queue = [c.id.name for c in classes if in_degree[c.id.name] == 0]
        order = []
        while queue:
            queue.sort()
            nm = queue.pop(0)
            order.append(nm)
            for dependent in rev[nm]:
                in_degree[dependent] -= 1
                if in_degree[dependent] == 0:
                    queue.append(dependent)
        placed = set(order)
        order.extend(c.id.name for c in classes if c.id.name not in placed)
        by_name = {c.id.name: c for c in classes}
        return [by_name[n] for n in order]

    def _collect_type_classes(self, t, into, names, owner):
        """Does:    adds the in-module class names a type references: its nominal head and, at any
                 depth, every type argument and wrapper element.
        When:    _topo_sort, for field, return and parameter types, and _collect_body_class_refs,
                 for call receivers.
        Expects: t: a ResolvedType, or None. into: the set to add to. names: the module's class
                 names. owner: the class being sorted, never added.
        Returns: nothing.
        Mutates: into: adds the names found.
        Fails:   does nothing for None.
        Errors:  never.
        """
        if t is None:
            return
        d = getattr(t, "decl", None)
        if d is not None and d.name in names and d.name != owner:
            into.add(d.name)
        for a in getattr(t, "args", ()):  # type-args AND wrapper inner
            self._collect_type_classes(a, into, names, owner)

    def _collect_body_class_refs(self, body, into, names, owner):
        """Does:    walks a method body collecting the classes it depends on: CREATE targets and
                 the types of call receivers.
        When:    _topo_sort, only when bodies are inline.
        Expects: body: the method's statements. into: the set to add to. names: the module's
                 class names. owner: the class being sorted, never added.
        Returns: nothing.
        Mutates: into: adds the names found.
        Fails:   never.
        Errors:  never.
        """
        import dataclasses

        def visit(n):
            """Does:    visits one node and, recursively, every dataclass field it holds.
            When:    _collect_body_class_refs, from each statement down.
            Expects: n: an IR node, a field value, or None.
            Returns: nothing.
            Mutates: the enclosing `into` set: adds a CREATE's class and a call receiver's classes.
            Fails:   does nothing for None or a non-dataclass value.
            Errors:  never.
            """
            if n is None:
                return
            if isinstance(n, ir.IrCreate):
                if n.cls.name in names and n.cls.name != owner:
                    into.add(n.cls.name)
            if isinstance(n, ir.IrCall) and n.recv is not None:
                self._collect_type_classes(getattr(n.recv, "type", None), into, names, owner)
            if dataclasses.is_dataclass(n) and not isinstance(n, type):
                for f in dataclasses.fields(n):
                    v = getattr(n, f.name)
                    if isinstance(v, (list, tuple)):
                        for it in v:
                            visit(it)
                    else:
                        visit(v)

        for s in body:
            visit(s)

    def _class_name_set(self) -> set:
        """Does:    gives the names of every class in the type universe, built once.
        When:    no caller in the compiler.
        Expects: nothing.
        Returns: the set of class names.
        Mutates: self: caches the set in `_class_names` on the first call.
        Fails:   never.
        Errors:  never.
        """
        if self._class_names is None:
            self._class_names = {tid.name for tid in self.u.classes}
        return self._class_names

    def _module_class_names(self) -> set:
        """Does:    gives the names of the classes DECLARED in this module, built once.
        When:    decl_init._init_explicit_kw, and stmt_assign, deciding whether an indexed cell
                 is a module class cell (clone-wrapped on `:=`) or a dependency, kernel or
                 parametric type (moved).
        Expects: nothing.
        Returns: the set of root-module class names; kernel and dependency classes such as
                 String are not in it, so a `String[]` cell is not a class cell.
        Mutates: self: caches the set on the first call.
        Fails:   never.
        Errors:  never.
        """
        # Classes DECLARED in this module (root) only. Used to
        # decide whether an indexed cell is a "class cell" (clone-wrapped on `:=`)
        # vs a dep/kernel class or parametric T (move). Excludes kernel/dep classes
        # like String, so a `String[]` cell is NOT a class cell.
        if self._module_class_names_cache is None:
            self._module_class_names_cache = {c.id.name for c in self.ir.root.classes}
        return self._module_class_names_cache

    # ── body / statement walk ─────────────────────────────────────────────────
    def _emit_body(self, stmts, indent: int) -> str:
        """Does:    emits a statement list, one statement after another.
        When:    every emitter that writes a body: methods, INITs, CLEANUPs, control-flow
                 statements, WHEN arms.
        Expects: stmts: the statements. indent: their column.
        Returns: the statements' C++ text joined by newlines; "" for an empty list.
        Mutates: nothing of its own; each statement's emit updates the per-statement state.
        Fails:   never.
        Errors:  none of its own; an exception from a statement's lowering propagates.
        """
        out = []
        for s in stmts:
            out.append(self.emit_stmt(s, indent))
        return "\n".join(out)

    def emit_foreign_bind(self, f) -> str:
        """Does:    nothing: a FOREIGN BIND has no declaration of its own to emit.
        When:    no caller in the compiler.
        Expects: f: a FOREIGN BIND.
        Returns: never returns.
        Mutates: nothing.
        Fails:   never returns.
        Errors:  NotImplementedError, always.
        """
        raise NotImplementedError

    def emit_stmt(self, s: ir.IrStmt, indent: int = 8) -> str:
        """Does:    emits one statement through the `_STMT_EMIT` table, prefixed by its `#line`
                 directive.
        When:    _emit_body and every statement emitter that writes a nested statement.
        Expects: s: an IrStmt. indent: its column.
        Returns: the statement's C++ text, preceded by its directive on its own line when one is
                 due, recorded by the spec trace under `ir-<IrStmtType>`.
        Mutates: self: updates the `#line` dedup state, unless a FINAL-inline splice suppresses
                 directives.
        Fails:   never.
        Errors:  KeyError for a statement type with no table entry: a compiler bug, never a user
                 error. An exception from the lowering propagates, annotated with the statement
                 by _locate.

        The directive is computed, and the dedup state updated, BEFORE descending into the body;
        otherwise an inner same-line statement (the `{ ok = FALSE }` on an IF's own line) would
        claim it first.
        """
        # The directive is a PREFIX computed (and the dedup state updated) BEFORE
        # descending into the statement body.
        # Computing it after would let an inner same-line statement (e.g. the
        # `{ ok = FALSE }` on an IF's own line) claim the directive first.
        ld = None if self._suppress_line else self._line_directive(getattr(s, "span", None))
        try:
            text = _STMT_EMIT[type(s)](self, s, indent)
        except Exception as ex:
            _locate(ex, s)
            raise
        # envzn-spec: second-gen trace point — every statement lowering that
        # returns C++ is recorded under `ir-<IrStmtType>` (col 14). Identity when
        # tracing off; stubs that raise simply don't reach here.
        text = _spec_trace.trace_ir(s, text)
        return (ld + "\n" + text) if ld else text

    # ── expression dispatch ───────────────────────────────────────────────────
    def _lbl(self, name: str) -> str:
        """Does:    gives a LABEL's emitted symbol, honouring a FINAL-inline splice rename.
        When:    stmt_control, defining a loop's break and continue labels; stmt_return, for the
                 `goto` a labelled BREAK or CONTINUE emits.
        Expects: name: the label's name, or "".
        Returns: the splice's renamed label, or `name` unchanged.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        C++ labels are FUNCTION-scoped, so splicing the same method twice into one function
        emitted `_ev_brk_<name>:` twice and clang refused the redefinition. The splice already
        prefixed the body's params and locals for that reason; labels were never added to that
        map, which stayed invisible until a labelled method was inlined more than once into one
        caller (`String.substring` into `Formatter`, three times). Envzn label scope is per-CLASS
        and unchanged: `String` and `DynamicString` may both declare `LABEL copyBlock`.
        """
        return self._inline_renames.get(name, name) if name else name

    def emit_expr(self, e: ir.IrExpr) -> str:
        """Does:    emits one expression through the `_EXPR_EMIT` table.
        When:    every emitter that writes an expression.
        Expects: e: an IrExpr.
        Returns: the expression's C++ text, recorded by the spec trace under `ir-<IrExprType>`;
                 the override text when `e` is the active expression override (a FINAL-inline
                 splice's owner hoist) or one of the FOREIGN call's bound arguments.
        Mutates: nothing of its own.
        Fails:   never.
        Errors:  KeyError for an expression type with no table entry: a compiler bug, never a
                 user error. An exception from the lowering propagates, annotated with the
                 expression by _locate.
        """
        # envzn-spec: second-gen trace point (col 14), `ir-<IrExprType>`.
        if self._expr_override is not None and self._expr_override[0] is e:
            return self._expr_override[1]
        for node, local in self._foreign_arg_override:
            if node is e:
                return local
        try:
            return _spec_trace.trace_ir(e, _EXPR_EMIT[type(e)](self, e))
        except Exception as ex:
            _locate(ex, e)
            raise

    @staticmethod
    def _peel_coerce(e):
        """Does:    strips IrCoerce wrappers down to the node they wrap.
        When:    sites that ask a STRUCTURAL or TYPE question about a value: call_args,
                 call_core, call_format, decl_class, decl_init (_init_params, _init_needs_pin),
                 inline and stmt_return.
        Expects: e: an EvIR expression.
        Returns: the first node that is not an IrCoerce; `e` itself when it is not one.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.

        A `coerce_pass`-wrapped value is a scalar-primitive crossing, and each of those checks was
        written against the unwrapped shape. coerce_pass wraps a value at most once, but this
        loops, so a future double wrap fails safe. Never use it to change what is EMITTED: that
        is emit_expr's, which lowers an IrCoerce correctly.
        """
        while isinstance(e, ir.IrCoerce):
            e = e.value
        return e


# ── dispatch tables (typed by IR node class — exhaustive; the test asserts every
#    IrExprNode / IrStmtNode member has an entry) ─────────────────────────────
# EVERY IrExprNode lowers through the canonical node_lowering table:
# each entry dispatches STRAIGHT to `lower_node` (its `(emitter, node)` signature is
# the dispatch shape), and node_lowering carries the definition for each — a pure-data
# template or a computed slot that keeps the (genuinely-computed) logic in an emitter
# method. emit_expr dispatches through this dict; a `lower_node` entry then finds
# its row in node_lowering's `_BY_NODE`. The pass-test asserts every IrExprNode
# member has an entry.
def _reserved_node(_self, e) -> str:
    """Does:    refuses a node that EXISTS but cannot be emitted yet.
    When:    emit_expr, through the `_EXPR_EMIT` entry for IrWeakLock.
    Expects: _self: the emitter. e: the node.
    Returns: never returns.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  NotImplementedError naming the node and the intended `_ev_weak<T>::lock()` form.

    The exhaustiveness tests require every `IrExprNode` member in the table, and the honest
    entry for a reserved node is not `lower_node`, which would fail as an obscure missing arm
    deep in node lowering. It is unreachable today: nothing constructs an IrWeakLock (there is
    no `WEAK` token in `parse/tokens.py`), which is why the node is INERT and golden does not
    move. If it ever raises, a producer was added without its lowering.
    """
    raise NotImplementedError(
        f"{type(e).__name__} is RESERVED and has no C++ lowering yet — a producer "
        f"was added without one. Its intended form is `_ev_weak<T>::lock()`."
    )


def _main_argv_node(_self, e) -> str:
    """Does:    refuses an IrMainArgv reaching expression emit.
    When:    emit_expr, through the `_EXPR_EMIT` entry for IrMainArgv.
    Expects: _self: the emitter. e: the node.
    Returns: never returns.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  NotImplementedError: a producer outside IrMain was added.

    IrMainArgv has no C++ expression form: building the argument array is a loop, which
    _emit_main writes as a statement, reading IrMain. Only IrMain builds the node, and
    _emit_main never routes it through here.
    """
    raise NotImplementedError(
        "IrMainArgv reached expression emit; the C++ entry renders the argument "
        "array in `_emit_main`, so a producer outside IrMain was added"
    )


def render_static_values(statics: dict, *, namespaced: bool = True) -> list:
    """Does:    renders the definition of each A13 static accessor, for global scope.
    When:    IrEmitter.static_value_block; tests/test_identity_static.py.
    Expects: statics: each key mapped to (C++ type, value text). namespaced: False omits the
             `namespace ENVZN` wrapper, for text already inside it (the kernel's headers).
    Returns: a comment line, then per key an `#ifndef EV_STATIC_<key>`-guarded `inline`
             function returning, by reference, the value held in a function-local
             `static const ENVZN::_ev_forever<T>`, then a blank line; empty for no statics.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    The guard lets a header and a source, or a dependency's header and this file, both carry
    one definition and compile it once per translation unit; `inline` lets the linker keep
    one per image. `namespace ENVZN`, because both sides of a module boundary must name the
    same function, and its type is a kernel type. The function-local static is built on first
    call, thread-safe by the language, and clear of static-initialization order across the
    kernel dylib. It is held in `_ev_forever` (EV_forever.hpp), so it is never destroyed and
    registers no destructor at exit, where a thread still running could read it (gh #752).
    """
    if not statics:
        return []
    out = ["// IDENTITY statics: each value built once, read by reference."]
    if namespaced:
        out.append("namespace ENVZN {")
    for key, (cxx_type, value) in statics.items():
        out += [
            f"#ifndef EV_STATIC_{key}",
            f"#define EV_STATIC_{key}",
            f"inline const {cxx_type}& _ev_static_{key}() {{",
            # DEAD-CANDIDATE 2026-12-30 a plain static registers its destructor at exit (gh #752):
            #     f"    static const {cxx_type} v = {value};",
            #     "    return v;",
            f"    static const ENVZN::_ev_forever<{cxx_type}> v{{{value}}};",
            "    return v.v;",
            "}",
            "#endif",
        ]
    out += ["} // namespace ENVZN", ""] if namespaced else [""]
    return out


def _address_of(emitter, node) -> str:
    """Does:    emits an IrAddressOf: `&x`, except a CONSTANT table borrowed whole behind the
             switch gate, which has no store to address and is passed as its view
             (`_constant_table_view`).
    When:    emit_expr, through the `_EXPR_EMIT` entry for IrAddressOf.
    Expects: emitter: the IrEmitter. node: the IrAddressOf.
    Returns: the view text, or lower_node's text.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an exception from lowering propagates.
    """
    view = emitter._constant_table_view(node)
    return view if view is not None else lower_node(emitter, node)


_EXPR_EMIT: dict[type, Callable[..., str]] = {
    ir.IrStringLit: lower_node,
    ir.IrIntLit: lower_node,
    ir.IrBinaryLit: lower_node,
    ir.IrFloatLit: lower_node,
    ir.IrBoolLit: lower_node,
    ir.IrCharLit: lower_node,
    ir.IrNone: lower_node,
    ir.IrArrayLit: lower_node,
    ir.IrEmpty: lower_node,
    ir.IrForeignExpr: lower_node,
    ir.IrStatusLit: lower_node,
    ir.IrIsStatus: lower_node,
    ir.IrIsValid: lower_node,
    ir.IrPrimCast: lower_node,
    ir.IrCoerce: lower_node,
    ir.IrBinary: lower_node,
    ir.IrUnary: lower_node,
    ir.IrGetPointee: lower_node,
    ir.IrAddressOf: _address_of,
    ir.IrDeref: lower_node,
    ir.IrShared: lower_node,
    ir.IrElementRef: lower_node,
    ir.IrRefOf: lower_node,
    ir.IrPipeSlotRef: lower_node,
    ir.IrMutRefCast: lower_node,
    ir.IrVarRef: lower_node,
    ir.IrSelf: lower_node,
    ir.IrFieldRead: lower_node,
    ir.IrCall: lower_node,
    ir.IrOpaqueOp: lower_node,
    ir.IrCreate: lower_node,
    ir.IrFormatObject: lower_node,
    ir.IrStaticValue: lower_node,
    ir.IrIdentityThroughLens: lower_node,
    ir.IrIndex: lower_node,
    ir.IrMultiIndex: lower_node,
    ir.IrNdAlloc: lower_node,
    ir.IrLayoutOf: lower_node,
    ir.IrArrayCell: lower_node,
    # DEAD-CANDIDATE 2026-12-04 — IrNdWiden has no producer: build_ir lowers a widen to the
    # view's clone(). Remove after a clean full run:
    # ir.IrNdWiden: lower_node,
    ir.IrArrayView: lower_node,
    ir.IrIndexGuard: lower_node,
    ir.IrProvenReadAt: lower_node,
    ir.IrProvenWriteAt: lower_node,
    ir.IrConvert: lower_node,
    ir.IrDuplicate: lower_node,
    ir.IrPipeRead: lower_node,
    ir.IrLambda: lower_node,
    ir.IrWeakLock: _reserved_node,  # inert; see _reserved_node
    ir.IrMainArgv: _main_argv_node,  # IrMain only; see _main_argv_node
}


# Every IrStmtNode routes through node_lowering's indent-aware `lower_stmt`
# interpreter (all stmt lowerings are computed delegates to their `_s_Ir*` method).
# emit_stmt dispatches through this dict; `lower_stmt` then finds the node's row in
# node_lowering._STMT_TABLE. The pass-test asserts every IrStmtNode member has an entry.
def _c_str(text: str) -> str:
    """Does:    spells `text` as a C++ string literal.
    When:    _s_IrReportUncaught; decl_class, for a type descriptor's strings.
    Expects: text: any string.
    Returns: the literal in double quotes, with backslash, double quote and newline escaped.
    Mutates: nothing.
    Fails:   never; other control characters pass through unescaped.
    Errors:  never.
    """
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


_STMT_EMIT: dict[type, Callable[..., str]] = {
    ir.IrLet: lower_stmt,
    ir.IrAssign: lower_stmt,
    ir.IrIndexAssign: lower_stmt,
    ir.IrMultiAssign: lower_stmt,
    ir.IrIf: lower_stmt,
    ir.IrPipeIf: lower_stmt,
    ir.IrPipeWhile: lower_stmt,
    ir.IrWhenImplements: lower_stmt,
    ir.IrLoop: lower_stmt,
    ir.IrMatch: lower_stmt,
    ir.IrTry: lower_stmt,
    ir.IrPanic: lower_stmt,
    ir.IrConcurrent: lower_stmt,
    ir.IrParallel: lower_stmt,
    ir.IrSynchronized: lower_stmt,
    ir.IrUnsafe: lower_stmt,
    ir.IrBlock: lower_stmt,
    ir.IrReturn: lower_stmt,
    ir.IrMultiReturn: lower_stmt,
    ir.IrAssert: lower_stmt,
    ir.IrUnreachable: lower_stmt,
    ir.IrSnapshot: lower_stmt,
    ir.IrStacktrace: lower_stmt,
    ir.IrSuperInit: lower_stmt,
    ir.IrExprStmt: lower_stmt,
    ir.IrBreak: lower_stmt,
    ir.IrContinue: lower_stmt,
    ir.IrForeignStmt: lower_stmt,
    ir.IrDrop: lower_stmt,
    ir.IrSynchRelease: lower_stmt,
    ir.IrReportUncaught: lower_stmt,
}
