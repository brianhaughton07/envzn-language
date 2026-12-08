# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/shell.py — the IrEmitter class: orchestration (emit_cpp/hpp,
# topo-sort, decls), the stmt/expr dispatchers + dispatch tables. Composes
# the 22 emit mixins.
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
from compiler.cxx_emit.node_lowering import lower_node, lower_stmt  # #48 #3 canonical table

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
    """Name the innermost IR node with a source span on an exception escaping a
    lowering, so the E9039 catch-all (driver/stage_guard) reports its file:line:col
    rather than `:0:0` (#15 spans). The first located node on the way out wins; an
    exception that already carries one (an IrBuildError's AST node, a
    ShapeMismatchError's IR node) is left as it is. Annotation only: the
    exception, and what catches it, are unchanged."""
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

    # #76 Phase 6: set by `cxx_emit/instances.py` on a module that emits template
    # instances; empty lists leave every other emit byte-identical.
    _instance_prelude: list = []
    _instance_includes: list = []
    _instance_iface_includes: list = []
    # LENS_LOWERING_DESIGN.md Phase 2: an executable's DispatchPlan (verify/
    # dispatch_plan.py), the dispatchers it DEFINES over its closed world. Set by
    # cxx_emit/driver.emit_module; None for a library and for the header.
    _dispatch_plan = None

    def __init__(self, evir: EvIR, *, keywords_mangled: bool = False):
        # V2 KEEPS the IrDrop scope-exit markers (Brian, 2026-09-28) and renders
        # each as a `// IrDrop <name>` comment: clang's destructors still do the
        # work, but the drop set LLVM will owe is now visible, reviewable and
        # countable in the emitted C++ (golden pins it). Only the unwind-pad
        # stamps are cleared — they are LLVM's alone.
        # DEAD-CANDIDATE 2026-10-03 — unstamping the unwind pads is dead for C++:
        # experiment E13 (compiler stage restructure, Phase 1 of 11) found the kernel
        # (135 files) and 86 module files byte-identical with it removed, and it is
        # the emitter's one import of build_ir logic. Delete after a clean full-suite
        # run, on Brian's call.
        #     import dataclasses as _dc
        #     from compiler.evir.build_ir.drop_insertion import unstamp_module_pads
        #     evir = _dc.replace(evir, root=unstamp_module_pads(evir.root))
        # gh #485 — C++-keyword locals/params get a trailing `_` (names.py).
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
        self._scope_n = 0  # __ev_scope_N (CONCURRENT)
        self._task_n = 0  # task-N (PARALLEL)
        self._scope_stack = []  # innermost enclosing CONCURRENT scope var (PARALLEL → spawn)
        self._class_names = None  # lazily-built set of declared class names
        self._module_class_names_cache = None  # lazily-built set of root-module class names
        self._to_string_classes = (
            None  # lazily-built set of root-module classes declaring toString()
        )
        self._last_line_directive = None  # (file, line) of last emitted #line — dedup
        self._cur_ret_class_shaped = False  # current method returns T* (→ .release())
        self._cur_ret_narrowed_type = (
            None  # current method's covariant-narrowed return type (Bug #317)
        )
        self._cur_ret_reference = False  # current method RETURNS REFERENCE (→ _ev_ref_of wrap)
        self._cur_class_tparams = ()  # enclosing class type-params (WhenImplements subject test)
        self._cur_class = None  # enclosing IrClass (implicit-self call owner resolution)
        # Field/method same-name collision registry, keyed by class name (mirrors
        # first-gen's _field_cpp_renames, emit/emitter.py:716). A class with both a
        # data field `X` and a method `X()` renames the field's C++ name to `_X`.
        # Built over every root class so cross-class access (`other.data` on another
        # ByteBuffer) renames against the RECEIVER's class, not the current one.
        # Phase 3: a class whose methods are free functions has no member function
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
        self._cur_ref_locals = set()  # `=@`-bound reference LOCALS (raw T*) — deref `(*m)` on a value write      # current method's `const T&` ref-var params (members via `.`)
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
        # variadic-opaque methods (last param `variadic opaque`) → fixed-param
        # count, for the _opq_pack call-site packing (stdio-spec §8).
        self._vo_methods = {}
        # Callee-method param index `(class_name, method_name) → [IrMethod, …]`:
        # the call-arg emitter resolves the target's params from here to gate
        # std::move (owning param) vs clone/borrow (mirrors bin's
        # _lookup_method_params_full, emit/emitter.py). Same root+deps walk as
        # _vo_methods; overloads share a (class, name) bucket, disambiguated by
        # arity (and arg-type) at the call site.
        self._method_params: dict[tuple[str, str], list[ir.IrMethod | ir.IrMethodSig]] = {}
        # Class-by-name map + EXTENDS parent name, for the inherited-method fallback
        # in `_callee_params`: a call to an INHERITED method (`dog->setSpecies(…)`
        # where setSpecies is declared on the base Animal) must still resolve the
        # callee's params so a handle-ABI-class arg routes through the borrow adapter
        # (`.get()`). Without it the param was invisible and the arg emitted bare — a
        # handle where the `const T*` borrow wants a pointer (surfaced by the flip).
        # QUALIFIED LOOKUPS (Brian, 2026-11-11): every class, interface, namespace
        # and CONVERSIONS host is found by its §9 symbol (`Data:TextColumn`), never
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
        # the class's TypeId (#48 #4b; root first, so a local wins its slot).
        self._class_inits = {}
        # {(owner symbol, method name): [IrMethod | IrMethodSig]} — the callee's
        # parameters, for the call-arg emitter (`call_args._callee_method`). An
        # owner is a class, an interface (Bug #205), a NAMESPACE (borrow-ABI, gh
        # #147) or a CONVERSIONS host's helpers, each under its own symbol.
        self._method_params = {}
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
        # DEAD-CANDIDATE 2026-11-11 — the bare-name maps (`_class_by_name`,
        # `_class_parent`, `_iface_by_name`, `_iface_parents`, and `_method_params`
        # keyed on a bare owner name), replaced by the symbol-keyed maps above.
        # Remove after a clean full-suite run.
        # self._class_by_name = {}
        # self._class_parent = {}
        # # Every class of the root and deps by §9 symbol: the world `flat_plan` walks
        # # (Phase 3; a parent may be another module's, from its sidecar, X22).
        # from compiler.common.method_symbol import type_owner_symbol as _tos
        # self._class_by_symbol: dict = {}
        # for _mod in [evir.root, *evir.deps]:
        #     for _c in _mod.classes:
        #         self._class_by_symbol.setdefault(_c.symbol or _tos(_c.id), _c)
        #         # A renamed instance view (cxx_emit/instances.py) spells a parent
        #         # edge `<module>:<identifier>`: the same class, by its other name.
        #         if _c.id.module:
        #             self._class_by_symbol.setdefault(f"{_c.id.module}:{_c.id.name}", _c)
        # # {interface: [parent interfaces]} — the interface analogue of
        # # `_class_parent`, added 2026-09-16. `_callee_params` walks the EXTENDS
        # # chain when a method is not declared on the receiver's own type; that
        # # walk only knew CLASS parents, so an INTERFACE method inherited from a
        # # parent interface resolved to nothing and its call's arguments were
        # # emitted unshaped. A LIST, not a single parent: I.K.ii(a) admits many.
        # self._iface_parents: dict[str, list[str]] = {}
        # # Per-class INIT list (init + extra_inits) for CREATE arg shaping — the
        # # ctor analog of _method_params (mirrors bin's _lookup_init_params).
        # # #48 #4b: keyed by the class's `TypeId`, not its bare name. With #4a's
        # # (name, module) identity, a root class and a dependency's same-named class
        # # get DISTINCT keys, so a qualified `CREATE dep::Foo` finds dep's inits and
        # # a bare `CREATE Foo` finds root's — no name collision, and the old #303
        # # root-wins `setdefault` masking is gone (verified 0 EV_CLINITS_MISMATCH
        # # corpus-wide: kernel + Data + mda + every smoke).
        # self._class_inits = {}
        # # Every interface of the root and deps, by name (root first): an interface
        # # struct forwards its ANCESTORS' methods too, since interfaces no longer
        # # inherit each other in C++ (LENS_LOWERING_DESIGN.md Phase 2, flat lenses).
        # self._iface_by_name: dict = {}
        # for _mod in [evir.root, *evir.deps]:
        #     for _i in getattr(_mod, "interfaces", ()) or ():
        #         self._iface_by_name.setdefault(_i.id.name, _i)
        # for _mod in [evir.root, *evir.deps]:
        #     for _c in _mod.classes:
        #         self._class_by_name[_c.id.name] = _c
        #         if _c.extends is not None:
        #             # BARE NAME — ninth site. `_c.extends.name` on a generic
        #             # parent is `Array<T>`, while this map's KEYS and every
        #             # `_method_params` lookup that walks it are the declared
        #             # name. So `Stack[T] EXTENDS Array[T]` had no walkable
        #             # parent: `append`/`remove` never resolved, their owning
        #             # params were invisible, and the emitter copied an owning
        #             # handle ("call to deleted constructor of _ev_unique").
        #             self._class_parent[_c.id.name] = (
        #                 _c.extends.name.split("<", 1)[0].split("[", 1)[0].strip())
        #         for _m in _c.methods:
        #             # DEAD-CANDIDATE 2026-10-29 — no method has a variadic `opaque`
        #             # tail any more (call_core._emit_args). Remove after a clean
        #             # full-suite run.
        #             # ps = _m.params
        #             # if (ps and ps[-1].variadic and ps[-1].type.decl is not None
        #             #         and ps[-1].type.decl.name == "opaque"):
        #             #     self._vo_methods[(_c.id.name, _m.name)] = len(ps) - 1
        #             self._method_params.setdefault(
        #                 (_c.id.name, _m.name), []).append(_m)
        #         inits = ([_c.init] if _c.init is not None else []) + list(_c.extra_inits)
        #         if inits:
        #             # Bug #309 (issue #116): a dep class name-shadowed by a local
        #             # (mda::TextColumn vs Data::TextColumn) mints its TypeId via the
        #             # local-wins declared_in map, so both collide on _c.id. root is
        #             # iterated FIRST, so setdefault makes the LOCAL win the slot
        #             # (consistent with #301) — the dep no longer overwrites the
        #             # local's inits with its own (wrong-arity) set.
        #             self._class_inits.setdefault(_c.id, inits)
        #     # Index interface methods too (Bug #205): a call on an interface-typed
        #     # receiver (`dict->insert(k, v)`) must read the abstract method's owning
        #     # flag to `std::move` an owning lvalue into a by-value owning param — a
        #     # missing entry left the arg copied (deleted ctor for a move-only V).
        #     for _i in _mod.interfaces:
        #         if _i.extends:
        #             # BARE NAMES. A TypeId for a generic parent carries its
        #             # argument list (`Equatable<Dictionary<K, V, H>>`) while
        #             # `_method_params` is keyed on the declared name — the same
        #             # mismatch that has now surfaced at eight separate sites, and
        #             # which this map reproduced on its first draft.
        #             self._iface_parents.setdefault(_i.id.name, []).extend(
        #                 _p.name.split("<", 1)[0].split("[", 1)[0].strip()
        #                 for _p in _i.extends)
        #         for _sig in _i.methods:          # IrMethodSig, not IrMethod — own name
        #             self._method_params.setdefault(
        #                 (_i.id.name, _sig.name), []).append(_sig)
        #     # Index NAMESPACE free functions too (borrow-ABI): a `HexCodec.toHex(bb)`
        #     # call resolves its param types here so a handle-ABI-class argument routes
        #     # through the borrow adapter (`.get()`), same as a method call. Without
        #     # this, `_callee_params` returned None for a namespace call and the arg was
        #     # emitted bare — a handle where the `T*` borrow param wants a pointer.
        #     for _ns in _mod.namespaces:
        #         for _m in _ns.methods:
        #             self._method_params.setdefault(
        #                 (_ns.id.name, _m.name), []).append(_m)
        #             # ALSO index under the MODULE-QUALIFIED name (gh #147). A call
        #             # into a dependency module's namespace carries its owner as
        #             # `Json::Codec`, while the namespace declares itself as `Codec`
        #             # — so the bare key missed, `_callee_params` returned None, and
        #             # the arg was emitted with no borrow adapter: an owning
        #             # `_ev_unique<T>` handed to a `T*` param, which clang rejects
        #             # ("no viable conversion"). A same-module call spells the
        #             # namespace unqualified, which is why this only ever failed
        #             # ACROSS modules and looked like a namespace bug rather than a
        #             # naming one. Aliasing at the INDEX keeps every lookup site
        #             # unchanged and adds no decision to the emitter.
        #             if _mod.name and _mod.name != _ns.id.name:
        #                 self._method_params.setdefault(
        #                     (f"{_mod.name}::{_ns.id.name}", _m.name), []).append(_m)
        #     # Index CONVERSIONS-host HELPERS too, for the same reason and with the
        #     # same failure. A `CONVERSIONS` block may declare private helper methods
        #     # beside its operators (`TextConverter.encodeOneUTF8`), and a call to one
        #     # resolves its owner to the host name — but the host was indexed nowhere,
        #     # so `_callee_params` returned None and every argument emitted bare. An
        #     # owning `_ev_unique<T>` then reached a `T*` borrow param and clang
        #     # rejected it ("no viable conversion"), exactly as the namespace and
        #     # module-qualified cases above did before they were indexed.
        #     #
        #     # Latent until 2026-08-24: while `DynamicString`/`DynamicByteBuffer` were
        #     # VALUE CLASSes their params lowered to `T&`, which needs no borrow
        #     # adapter, so the one kernel call of this shape happened to be well-formed.
        #     # Making them heap classes turned the same call into a hard error — the
        #     # gap was always there, it just had nothing to bite.
        #     for _cv in getattr(_mod, "conversions", ()):
        #         for _m in getattr(_cv, "helpers", ()):
        #             self._method_params.setdefault(
        #                 (_cv.name, _m.name), []).append(_m)
        #             if _mod.name and _mod.name != _cv.name:
        #                 self._method_params.setdefault(
        #                     (f"{_mod.name}::{_cv.name}", _m.name), []).append(_m)

        # FINAL-class method inlining (Bug #27). Splice counter + per-splice emit
        # context (recv var, param/local renames, #line suppression). Root-module
        # classes only (dep classes are forward-decls → bin defers; emit:3635).
        self._inline_counter = 0
        self._inline_recv = None  # `_inl_N_recv` while splicing a body
        self._inline_recv_sep = "->"  # member-access sep for the spliced recv
        # (`.` when the inlined receiver is a value
        # — const T&/value-class; `->` for a handle).
        # Defaults `->` so plain `this->` is unaffected.
        # Base state of the FINAL-inline gate. Honour the build target's
        # `--no-inline` (Bug #27's opt-out): when set, every call stays a real
        # call so run_inline_tests.sh can prove inline/no-inline behavioural
        # parity. Without this the flag reached the BuildTarget but the evir
        # emitter never read it, so --no-inline was a silent no-op after the
        # 2026-06-17 cutover. call_args.py still saves/restores this around the
        # foreign ref-arg re-emit (a REFERENCE-returning call must stay a real
        # pointer, not collapse to a value via the splice — emit:2498).
        self._suppress_inline = bool(evir.target.no_inline)
        self._inline_renames = {}  # body param/local name → prefixed name
        # SINGLE ACTIVE EXPRESSION OVERRIDE (2026-09-16). None in every ordinary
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
        # gh #412: a FOREIGN call whose arrays are bounds-checked binds each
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
        self._pending_fn_protos: list = []  # decl_class: free-function prototypes (Phase 3)
        self._cur_flat_fields = False  # decl_class: the class being emitted has no constructor
        self._cur_body_owner = None  # decl_method: the class whose body a re-emitted copy is
        self._root_class_index = {c.id.name: c for c in evir.root.classes}

    # ── small helpers ─────────────────────────────────────────────────────────
    def _ty(self, t: ResolvedType) -> str:
        return tl.lower_storage(t, self.u)

    @property
    def _src(self) -> str:
        return self.ir.target.source_file

    def _line_directive(self, span) -> str | None:
        # Dedup redundant consecutive directives (same file+line) — bin tracks
        # `_last_line_directive` GLOBALLY across the module emit (set once, only
        # updated, never reset). emit/emitter.py:4440.
        # bin emits a `#line` only when the statement carries BOTH a line AND its
        # OWN source_file (emit/emitter.py:4631 `ln > 0 and sf`). A block statement
        # (CONCURRENT/PARALLEL/…) parses with an empty source_file → no directive;
        # so do NOT fall back to the module's self._src here (that would emit a
        # spurious `#line` bin omits). Per-statement source file is load-bearing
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
    # Top-level walk (emitter.py:8733 `emit` / module_driver.emit_module_cpp).
    # ═════════════════════════════════════════════════════════════════════════
    def _emit_foreign_prelude(self) -> list:
        """Native + manifest-foreign `#include`s, at global scope: native
        headers, then foreign headers (`./`-prefixed = local `"..."`, bare =
        system `<...>`). A system header cannot be included inside a namespace,
        which is why this block sits before the module namespace opens. The
        bound constants used to be emitted here too; they are members of the
        module namespace now (`_emit_foreign_constant_members`)."""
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
        """The module's file-level FOREIGN BIND CONSTANTs as members of the
        module namespace: `const T _ev_fbc_<NAME> = NAME;`, emitted just after
        `namespace <mod> {` opens (Phase 3.5(d), 2026-09-08).

        They were a global anonymous namespace before, in a header every
        consumer includes — so a module binding a C name the kernel or a
        sibling module also bound redefined the symbol in the consumer's
        translation unit. Owned by the module namespace, `A::_ev_fbc_X` and
        `B::_ev_fbc_X` are two members, and a module's own member always wins
        unqualified lookup inside its own namespace over anything a
        using-directive brings in. `const` at namespace scope has internal
        linkage, so the `.hpp` and `.cpp` emissions each get their own copy.

        ONE definition per name: FOREIGN scope is per file (§17), so two files
        of the module may bind the same symbol and the module owns one member.
        Whether those two declarations agree is E2097's decision, made in the
        analyzer; this loop only lowers the agreed shape."""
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
        """Lines spliced in AFTER the class forward-declarations to give module
        blittable STRUCTs and VALUE CLASSes their `ev_is_blittable<T> : true_type`
        specialization — the non-kernel counterpart of the kernel-header trait
        emission (cxx_emit/kernel_emit.py). Without it a blittable module value
        type's `T[]` wrongly selects `_ObjectArray` (handle-bearing, clone-on-copy)
        instead of `_ValueArray` (flat, blittable).

        ODR / placement: an explicit specialization of `ENVZN::ev_is_blittable`
        must live in `namespace ENVZN`, NOT `namespace {mod}`, and must be visible
        BEFORE any `EvArray<T>` instantiation (which happens inside the definitions
        below when a class carries a `T[]` field/local). So the block forward-
        declares the blittable structs, closes `{mod}`, emits the ENVZN
        specializations (on the incomplete forward-declared names — legal;
        `EvArray<T>` needs T complete and always instantiates later), and reopens
        `{mod}`. Returns [] when the module has no blittable value type, so the
        caller keeps its original byte-identical spacing. The String family stays
        `_ObjectArray` (excluded)."""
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
        """The accessor of every IrStaticValue this emission used (A13), as lines for
        GLOBAL scope: one guarded `inline` function per key, in first-use order, inside
        `namespace ENVZN`. [] when none was used, so a file without one is unchanged.
        Call it after every body has been rendered — rendering is what records them.

        `namespaced=False` is the kernel's form: its headers are included INSIDE
        `namespace ENVZN`, so the same guarded definitions go in unwrapped. `keys`
        limits the block to those keys (a kernel instance unit's own)."""
        statics = self._static_values
        if keys is not None:
            statics = {k: v for k, v in statics.items() if k in keys}
        return render_static_values(statics, namespaced=namespaced)

    def emit_cpp(self) -> str:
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
        # dep includes — sibling-module headers (module_driver.py:968).
        for dep in self.ir.target.dep_names:
            parts.append(f'#include "{dep}.hpp"')
        # V1 Part E: native + manifest-foreign headers at global scope; the
        # FOREIGN BIND CONSTANT members follow inside the module namespace.
        parts.extend(self._emit_foreign_prelude())
        mod = self.ir.target.module_name
        # #76 Phase 6: each template instance's class, forward-declared in its home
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
            # #76 Phase 6: an interface instance names this module's interfaces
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
        parts.extend(self._instance_iface_includes)  # #76 Phase 6: base interfaces first
        _tb = self._module_blittable_trait_block(root, mod, reopen_using=False)
        if _tb:
            parts.extend(_tb)
        elif root.classes:
            parts.append("")
        parts.extend(self._emit_decls(root))
        parts.append(f"}} // namespace {mod}")
        parts.append("")
        if self.ir.target.is_executable:
            # The executable DEFINES every lens dispatcher over its closed world
            # (LENS_LOWERING_DESIGN.md §6.2), after its own module is complete.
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
        """Emit the module `.hpp` — the same class/decl bodies as `emit_cpp`
        (methods are inline-in-class, so a header is just the bodies wrapped
        differently), with the `.hpp`-only deltas vs `emit_cpp`
        (module_driver.emit_module_hpp:1090): `#pragma once`; the reduced include
        set (ENVZN.hpp + <array> + deps, none of the executable-only
        <bit>/<iostream>/<thread>/<atomic>/<cerrno>/<cstring>); no `main()`.

        The foreign prelude (manifest/native headers) IS emitted here, at
        global scope before the module namespace, and the FOREIGN BIND
        CONSTANT members inside it — mirroring `emit_cpp`. A consuming module
        inlines this header's foreign-using method bodies (e.g. Networking's
        `::getaddrinfo` / `_ev_fbc_SOCK_STREAM`), so the staged `<Module>.hpp`
        must be self-contained: without the system headers + constants here,
        the consumer can't compile. The `.cpp` and `.hpp` are separate full
        emissions (neither includes the other), so emitting in both never
        double-defines within one TU; and because the constants are members
        of the module namespace, a consumer that binds the same C name owns
        a different member."""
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
        parts.extend(self._instance_prelude)  # #76 Phase 6, as in emit_cpp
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
            # #76 Phase 6: an interface instance names this module's interfaces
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
        parts.extend(self._instance_iface_includes)  # #76 Phase 6, as in emit_cpp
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
        """`int main(int argc, char* argv[])`, lowered from the EvIR's `IrMain`: the
        entry class, whether its INIT borrows the argument array, the stack size
        and the two uncaught-failure reports are all read off the node, so this
        backend and the LLVM one cannot disagree about them. The sentences in
        `main.body` have one fixed shape (see `IrMain`), rendered here directly:
        building the argument array is a loop with no C++ expression form.
        `ev_stack_main_enter` comes first: it records the thread stack size and
        installs the stack-overflow handler before any Envzn code runs (M5.D)."""
        entry_class = main.entry  # a TypeId: lookups are qualified
        cls_ref = f"{module_ns}::{entry_class.name}" if module_ns else entry_class.name
        [guarded] = main.body
        assert isinstance(guarded, ir.IrTry) and guarded.catch_all is not None
        error_report, other_report = guarded.catches[0].body[0], guarded.catch_all[0]
        assert isinstance(error_report, ir.IrReportUncaught)
        assert isinstance(other_report, ir.IrReportUncaught)
        # Program-entry design (2026-10-30): the entry class declares no INIT, so it
        # is default-constructed. A TaskStarterWithOptions entry hands the argument
        # array to the compiler-written entryRun (REFERENCE String[]: borrowed), which
        # answers with the exit code; a plain TaskStarter entry never sees argv.
        if main.takes_options:
            from compiler.cxx_emit.names import instance_identifier

            # `String[]` is its NativeArray instance: the array is built at argc and
            # each slot written (§19.2's literal shape). DEAD-CANDIDATE 2026-11-04 — the
            # gate's off arm spelled `ENVZN::EvArray<_ev_unique<String>> args;` and
            # filled it through `args[args.length()] = …` (retired with EvArray).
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
                f"        return {self._call_by_name(entry_class, 'entryRun', 'm', '.', '&args', 1)};",
            ]
        else:
            run = [
                f"        {cls_ref} m;",
                # The entry object is built on the stack, not by make_ev_unique, so
                # it is stamped here: a lens call on it reads its tag (Phase 2).
                "        ENVZN::_ev_stamp_classname(&m);",
                # Phase 3: the entry class declares no INIT (E9069) but may EXTENDS
                # one that does (program-entry design), so its chain runs here, after
                # the stamp, in make_ev_unique's order — else a parent's CLEANUP runs
                # on a level its INIT never built.
                "        _ev_init(&m);",
                f"        _EvStatus s = {self._call_by_name(entry_class, 'start', 'm', '.', '', 0)};",
                "        return s.kind == _EvStatus::StatusKind::SUCCESS ? 0 : 1;",
            ]
        # Phase 3 (X27, S1): C has no static constructors. Every SINGLETON of the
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
                "    try {",
                *singleton_inits,
                *run,
                "    } catch (ENVZN::EvRaised& __ev_raised) {",
                "        const Error& e = *static_cast<const Error*>(__ev_raised.obj);   // the Error lens (X26)",
                self._s_IrReportUncaught(error_report, 8),
                "        return 1;",
                "    } catch (...) {",
                self._s_IrReportUncaught(other_report, 8),
                "        return 1;",
                "    }",
                "}",
            ]
        )
        # DEAD-CANDIDATE 2026-10-30 program-entry-design: the argv INIT shape.
        # entry_class = main.entry.name
        # cls_ref = f"{module_ns}::{entry_class}" if module_ns else entry_class
        # # `INIT(REFERENCE String[] argv)` borrows the array (`const EvArray*`,
        # # param-modes Phase 1); the plain (owning) form takes it by value.
        # arg = "&args" if main.argv_borrowed else "std::move(args)"
        # [guarded] = main.body
        # assert isinstance(guarded, ir.IrTry) and guarded.catch_all is not None
        # error_report, other_report = guarded.catches[0].body[0], guarded.catch_all[0]
        # assert isinstance(error_report, ir.IrReportUncaught)
        # assert isinstance(other_report, ir.IrReportUncaught)
        # return "\n".join([
        #     "int main(int argc, char* argv[]) {",
        #     f"    ev_stack_main_enter({main.stack_bytes});",
        #     "    try {",
        #     "        ENVZN::EvArray<_ev_unique<String>> args;",
        #     "        for (int i = 0; i < argc; i++) args[args.length()] = ENVZN::_string_from_utf8(argv[i]);",
        #     f"        {cls_ref} m({arg});",
        #     "        _EvStatus s = m.start();",
        #     "        return s.kind == _EvStatus::StatusKind::SUCCESS ? 0 : 1;",
        #     "    } catch (const Error& e) {",
        #     self._s_IrReportUncaught(error_report, 8),
        #     "        return 1;",
        #     "    } catch (...) {",
        #     self._s_IrReportUncaught(other_report, 8),
        #     "        return 1;",
        #     "    }",
        #     "}",
        # ])

    def emit_thread_entry(self, te: ir.IrThreadEntry) -> str:
        """The kernel's `EV_thread_entry.cpp`: `extern "C" void ev_thread_entry(int64_t)`,
        lowered from the EvIR's `IrThreadEntry` (native-array-primitive-design §12.3,
        as built 2026-11-06). C's thread trampoline calls it; it calls the kernel's
        `ThreadEntry.run(id)` inside `main`'s two handlers, whose reports are read off
        the node, and exits with the node's code after either, so a panic never
        unwinds into pthread's C frame. Defined inside `namespace ENVZN` so the call
        reads as every kernel body's does; C linkage makes it the global symbol the C
        header declares."""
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
                "        const Error& e = *static_cast<const Error*>(__ev_raised.obj);   // the Error lens (X26)",
                self._s_IrReportUncaught(error_report, 8),
                f"        std::exit({te.exit_code});",
                "    } catch (...) {",
                self._s_IrReportUncaught(other_report, 8),
                f"        std::exit({te.exit_code});",
                "    }",
                "}",
                "",
                "} // namespace ENVZN",
                "",
            ]
        )

    def _s_IrReportUncaught(self, s: "ir.IrReportUncaught", indent: int) -> str:
        """The entry's uncaught-failure report on stderr: the text, then — for an
        Error — its message and a newline. The bound error is a `const Error&` in
        the handler `_emit_main` writes, so its message is a member read."""
        pad = " " * indent
        lines = [f"{pad}ENVZN::_ev_eputs({_c_str(s.text)});"]
        if s.error is not None:
            err = (
                nm.cxx_spelling(s.error)
                if isinstance(s.error, ir.IrVarRef)
                else self.emit_expr(s.error)
            )
            # The C floor's writer (EV_cstr.h), byte-for-byte `_ev_eputs_u32`'s output.
            lines.append(f"{pad}::ev_write_utf32_as_utf8(2, &({err}.msg).store);")
            # DEAD-CANDIDATE 2026-11-04 — the gate's off arm:
            #     lines.append(f"{pad}ENVZN::_ev_eputs_u32({err}.msg);")
            lines.append(f"{pad}ENVZN::_ev_eputs({_c_str(chr(10))});")
        return "\n".join(lines)

    def _group_is_slot_legal(self, g) -> bool:
        """True when this GROUP has a C++ storage form (#14).

        Answered from the type universe rather than re-derived from names: a
        member that IS a group has no standalone C++ type here, and a
        parametric member is a bare template head (`Array`), which cannot name
        one instantiation. Everything else — primitive, class, struct,
        interface — lowers to a concrete alternative, which is exactly the set
        that works today (`GROUP Shape { Circle, Square }`).
        """
        return not any(self.u.is_group(m) or self.u.is_parametric(m) for m in g.members)

    def _emit_decls(self, root: IrModule) -> list:
        """Mirrors emit/emitter.py:_emit_decls — conversions → group-fwd-decls →
        groups → enums → interfaces → structs → classes (topo-sorted), each
        followed by a blank line."""
        parts = []
        for cv in root.conversions:
            parts.append(self.emit_conversions(cv))
            parts.append("")
        # GROUP member classes forward-declared before the variant `using` aliases.
        # emit/emitter.py:_emit_decls (decls-group-forward).
        #
        # #14 — only SLOT-LEGAL groups get storage. A group whose members
        # include another group, or a bare parametric head, has no C++ storage
        # form: `variant<EvNumeric, EvGroup_Text>` names an alias the kernel
        # never emits, and `variant<_ev_unique<Array>>` names a template with no
        # arguments. Both are invalid C++ produced from a DECLARATION ALONE,
        # with no use site — measured 2026-08-11.
        #
        # Skipping is the classification/storage split, not a silent drop: such
        # a group still classifies (template qualifiers read the closure), and
        # naming it where storage is required is E6083. Storage for the general
        # case is queue #72, post-LLVM.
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
        # Pre-existing and independent of #14 — `GROUP Text { String, … }` in a
        # module has always emitted this — but nothing in the corpus declared a
        # group over kernel types until `groupOfGroupsSmoke`, so nothing ever
        # reached it. Restricting to `root.classes` is strictly narrower.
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
        # NAMESPACEs (IrNamespace) are split decl-before / defs-after the classes
        # (Bug #235): a class may call a namespace free function (declarations
        # must precede it) AND a namespace body may call a sibling class method
        # (the class must be complete first). DECLARATIONS — nested types,
        # CONSTANT data, free-fn signatures — emit here, before the classes.
        for ns in root.namespaces:
            parts.append(self.emit_namespace_decl(ns))
            parts.append("")
        for c in self._topo_sort(root.classes):
            body = self.emit_class(c)
            # SINGLETON CLASS → `_Name` rename + global `inline _Name Name;`
            # instance (mirrors emit/emitter.py _emit_decls:9145-9157, Bug #144).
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
        # #76 Phase 6 (§10.3's include rule): the template instances' headers go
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
        # NAMESPACE free-function DEFINITIONS (Bug #235): now that every class is
        # fully defined, emit the bodies. emit_namespace_defs returns "" for a
        # constants-only namespace, so no empty block is appended.
        for ns in root.namespaces:
            defs = self.emit_namespace_defs(ns)
            if defs:
                parts.append(defs)
                parts.append("")
        return parts

    # ── singleton string helpers (pure; copied verbatim from
    # emit/emitter.py:8291/8309 so evir needs no first-gen Emitter instance) ──
    def _singleton_class_rename(self, body: str, name: str) -> str:
        """Rename a singleton class's emitted body from `Name` to `_Name`
        (class header, zero-arg ctor forms, static-member qualifier) so the bare
        `Name` identifier is free to name the global instance (Bug #144)."""
        import re as _re

        body = (
            body.replace(f"class {name} ", f"class _{name} ")
            .replace(f"{name}() {{", f"_{name}() {{")
            .replace(f"{name}() :", f"_{name}() :")
        )
        return _re.sub(rf"(?<!_){_re.escape(name)}::", f"_{name}::", body)

    def _singleton_instance_decl(self, name: str) -> str:
        """The global-instance line for a singleton: `inline _Name Name;`."""
        return f"inline _{name} {name};"

    def _topo_sort(self, classes):
        """Order classes so a base/used class precedes its user — Kahn's
        algorithm with a deterministic sorted queue, ported from
        emit/emitter.py:_topological_sort_classes. Dependency edges: EXTENDS,
        IMPLEMENTS (when the iface is also a class), field types (incl. collection
        element type-args, Bug #145), and method return/param/body class refs
        (CREATE targets + call-receiver types). Cycle leftovers append in
        declaration order."""
        # Out-of-line-bodies cutover: with bodies emitted after every class, a
        # method's return/param/BODY use of another class no longer constrains
        # class LAYOUT order (the body is compiled where all types are complete).
        # So the sort drops those edges and keeps only the STRUCTURAL ones —
        # EXTENDS, IMPLEMENTS (base subobjects), and field types. This removes the
        # method/body false-cycle source (notably the missing-IrPanic edge behind
        # #297 and the String<->Error tangle). Any residual cycle is then over
        # SOFT edges only (handle/wrapper field type-args), where the decl-order
        # fallback is always a valid layout order — a genuine by-value cycle is
        # rejected upstream by E4028 (recursive_value_type) before emit ever runs.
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
        """Add the in-module class names a ResolvedType references (nominal head +
        every type-arg / wrapper element), skipping self. emit/emitter.py:8373."""
        if t is None:
            return
        d = getattr(t, "decl", None)
        if d is not None and d.name in names and d.name != owner:
            into.add(d.name)
        for a in getattr(t, "args", ()):  # type-args AND wrapper inner
            self._collect_type_classes(a, into, names, owner)

    def _collect_body_class_refs(self, body, into, names, owner):
        """Walk a method body collecting class deps: CREATE targets + call-receiver
        types (mirrors bin's CreateExpr/MethodCallExpr collection, :8307)."""
        import dataclasses

        def visit(n):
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
        if self._class_names is None:
            self._class_names = {tid.name for tid in self.u.classes}
        return self._class_names

    def _module_class_names(self) -> set:
        # Classes DECLARED in this module (root) only — the evir analog of bin's
        # `_implementing_classes = {c.name for c in program.classes}`. Used to
        # decide whether an indexed cell is a "class cell" (clone-wrapped on `:=`)
        # vs a dep/kernel class or parametric T (move). Excludes kernel/dep classes
        # like String, so a `String[]` cell is NOT a class cell. emit/names.py:110.
        if self._module_class_names_cache is None:
            self._module_class_names_cache = {c.id.name for c in self.ir.root.classes}
        return self._module_class_names_cache

    # ── body / statement walk ─────────────────────────────────────────────────
    def _emit_body(self, stmts, indent: int) -> str:
        out = []
        for s in stmts:
            out.append(self.emit_stmt(s, indent))
        return "\n".join(out)

    def emit_foreign_bind(self, f) -> str:
        raise NotImplementedError

    def emit_stmt(self, s: ir.IrStmt, indent: int = 8) -> str:
        # The directive is a PREFIX computed (and the dedup state updated) BEFORE
        # descending into the statement body — bin's order (emit/emitter.py:4439).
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
        """A LABEL's emitted symbol, honouring a FINAL-inline splice rename.

        C++ labels are FUNCTION-scoped, so splicing the same method twice into
        one enclosing function emits `_ev_brk_<name>:` twice and clang refuses
        the redefinition. The splice already prefixes the body's params and
        locals for exactly this reason; labels were simply never added to that
        map — invisible until a labelled method got inlined more than once into
        the same caller (`String.substring` into `Formatter`, three times).

        Envzn label scope is per-CLASS and unchanged: `String` and
        `DynamicString` may both declare `LABEL copyBlock`, and do. This renames
        only the emitted C++ symbol, and only inside a splice.
        """
        return self._inline_renames.get(name, name) if name else name

    def emit_expr(self, e: ir.IrExpr) -> str:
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
        """Strip an `IrCoerce` wrapper (Phase 4d.1) down to the node it wraps,
        for a site that pattern-matches on a value's NODE KIND (`isinstance`)
        or reads its SOURCE type rather than its coerced destination type — a
        `coerce_pass`-wrapped value is a scalar-primitive crossing, and every
        one of those checks was written against the un-wrapped shape. NOT
        recursive by need (coerce_pass wraps a value at most once — it wraps
        the OUTER node at a slot, never re-wraps its own output), but written
        as a `while` so a future double-wrap fails safe rather than leaving
        one layer behind. Never use this to change what gets EMITTED — that
        is `emit_expr(e)`, which already lowers an `IrCoerce` correctly; this
        is for STRUCTURAL/TYPE questions asked about the value underneath."""
        while isinstance(e, ir.IrCoerce):
            e = e.value
        return e


# ── dispatch tables (typed by IR node class — exhaustive; the test asserts every
#    IrExprNode / IrStmtNode member has an entry) ─────────────────────────────
# #48 #3 — EVERY IrExprNode now lowers through the canonical node_lowering table:
# each entry dispatches STRAIGHT to `lower_node` (its `(emitter, node)` signature is
# the dispatch shape), and node_lowering carries the definition for each — a pure-data
# template or a computed slot that keeps the (genuinely-computed) logic in an emitter
# method. This dict is now purely the exhaustiveness registry (the pass-test asserts
# every IrExprNode member has an entry); the real per-node dispatch is `_BY_NODE`.
def _reserved_node(_self, e) -> str:
    """A node that EXISTS but cannot be emitted yet.

    The exhaustiveness tests require every `IrExprNode` member to appear in this
    table, and the honest entry for a reserved node is not `lower_node` — that
    would surface as an obscure missing-arm failure deep in node lowering. This
    says what is actually true, at the one place a caller could reach it.

    It is unreachable today: nothing constructs an `IrWeakLock` (there is no `WEAK`
    token in `parse/tokens.py`), which is exactly why the node is INERT and golden
    does not move. If this ever raises, a producer was added without its lowering.
    """
    raise NotImplementedError(
        f"{type(e).__name__} is RESERVED and has no C++ lowering yet — a producer "
        f"was added without one. See specifications-drafted/weak-reference-design.md "
        f"§6.1 for the intended `_ev_weak<T>::lock()` form."
    )


def _main_argv_node(_self, e) -> str:
    """`IrMainArgv` has no C++ EXPRESSION form: building the argument array is a
    loop, which `_emit_main` writes as the statement it is, reading `IrMain`. Only
    `IrMain` builds the node, and `_emit_main` never routes it through here."""
    raise NotImplementedError(
        "IrMainArgv reached expression emit; the C++ entry renders the argument "
        "array in `_emit_main`, so a producer outside IrMain was added"
    )


def render_static_values(statics: dict, *, namespaced: bool = True) -> list:
    """Lines defining each A13 static accessor (`key -> (C++ type, value text)`), for
    GLOBAL scope. The guard lets a header and a source, or a dependency's header and
    this file, both carry one definition and compile it once per translation unit;
    `inline` lets the linker keep one per image. `namespace ENVZN`, because both
    sides of a module boundary must name the same function — and its type is a
    kernel type. The function-local static is built on first call, thread-safe by the
    language, and clear of static-initialization order across the kernel dylib.
    `namespaced=False` omits the `namespace ENVZN` wrapper, for text that is already
    inside it (the kernel's headers)."""
    if not statics:
        return []
    out = ["// IDENTITY statics (serde design §4.2 A13): each value built once, read by reference."]
    if namespaced:
        out.append("namespace ENVZN {")
    for key, (cxx_type, value) in statics.items():
        out += [
            f"#ifndef EV_STATIC_{key}",
            f"#define EV_STATIC_{key}",
            f"inline const {cxx_type}& _ev_static_{key}() {{",
            f"    static const {cxx_type} v = {value};",
            "    return v;",
            "}",
            "#endif",
        ]
    out += ["} // namespace ENVZN", ""] if namespaced else [""]
    return out


def _address_of(emitter, node) -> str:
    """`&x` — except a CONSTANT table borrowed whole behind the switch gate, which
    has no store to address: its view (`_constant_table_view`, §19.2 / E8)."""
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
    ir.IrNdWiden: lower_node,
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


# #48 #3 — every IrStmtNode routes through node_lowering's indent-aware `lower_stmt`
# interpreter (all stmt lowerings are computed delegates to their `_s_Ir*` method).
# Like _EXPR_EMIT this dict is now purely the exhaustiveness registry the pass-test
# asserts; the real per-node stmt dispatch is node_lowering._STMT_TABLE.
def _c_str(text: str) -> str:
    """A C++ string literal for `text`."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


_STMT_EMIT: dict[type, Callable[..., str]] = {
    ir.IrLet: lower_stmt,
    ir.IrAssign: lower_stmt,
    ir.IrIndexAssign: lower_stmt,
    ir.IrMultiAssign: lower_stmt,
    ir.IrNdForEach: lower_stmt,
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
