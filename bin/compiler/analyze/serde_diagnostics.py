# ─────────────────────────────────────────────────────────────────────────────
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Analyzer-side legality for the derive-by-use serialization surface (I.P).
#   Serde is DERIVE-BY-USE: a type participates because it is *used* at a
#   (de)serialization site, not because it carries an opt-in marker. So this pass
#   starts at the USE SITES —
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
#       Codec.parse[T](text) / Codec.parseStrict[T](text)   (reconstruct)
#       x->toJson() / x->toDataValue()                      (serialize)
#
#   — and walks the type graph reachable from each target, diagnosing every shape
#   the v1 codec cannot synthesize.
#
#   ALL legality lives here. The EvIR synthesis pass (3D) lowers a program these
#   codes have already proven legal — it makes no legality decisions, per the
#   phase rule (bin/CLAUDE.md).
#
#   Codes raised:
#     E6100  a reconstructed CLASS declares no RESTORE          (use site)
#     E6101  a reachable field's type cannot be serialized      (field)
#     E6102  an interface/abstract-typed field (open polymorphism — deferred)
#     E6103  a Dictionary key with no reversible text form
#     E6104  a REFERENCE field (cross-object graph fixup — deferred)
#     E6105  a parse target declared outside this module (needs the .evir sidecar)
#     E6106  DERIVED with no RESTORE to compute it              (declaration)
#
#   Constitution: I.P.  Design: docs/specifications-drafted/serde_design.md.
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.serde_diagnostics — derive-by-use codec legality (I.P)."""

from __future__ import annotations

from compiler.common import ces
from compiler.analyze.templates import uses as template_uses
from compiler.common import primitives
from compiler.analyze.support import _iter_method_calls
from compiler.analyze.resolve_names import resolved_of, resolved_table
from compiler.common.resolved_type import ResolvedType
from compiler.common.type_reading import is_dynamic_array, is_fixed_array

# The reconstruct façade (`Codec.parse[T]`) and the serialize sugar.
_RECONSTRUCT_METHODS = ("parse", "parseStrict", "fromDataValue")
_SERIALIZE_METHODS = ("toJson", "toDataValue")

# The mandatory reconstruct hook (I.P.c). A reserved METHOD NAME, not a keyword —
# so `INIT` can call the very same method.
_RESTORE = "RESTORE"

# Scalar leaves of the type matrix (serde_design §7.1). Every one of these has a
# document representation the codec can emit directly.
_SERIALIZABLE_BUILTINS = frozenset(
    {
        "String",
        "ByteBuffer",
        "DynamicString",
        "DynamicByteBuffer",
        "DateTime",
        "TimeDuration",
        "DataValue",
    }
)

# Collections whose serializability is decided by their element/value type.
# DEAD-CANDIDATE 2026-09-15 — hand-copied from `GROUP Collectors`
# (kernel/src/interfaces.ev). The kernel declares that group; the compiler now
# READS it (`kernel_inventory.active_group("Collectors")`) instead of mirroring
# it. Three of the four mirrors in the compiler had already drifted from the
# original — all three were missing `OwnedList`.
# _ELEMENT_CONTAINERS = frozenset({
#     "Array", "Set", "Queue", "Stack", "Deque", "LinkedList", "SortedList", "Box",
# })


# The LAST-RESORT answer when no kernel inventory was scanned — see the guard in
# `_element_containers`. Kept deliberately, not revived by accident: a fallback
# that is never consulted is dead code, but this one is consulted every time the
# pass runs without a kernel (the pass-unit harness), and its absence silently
# turned `Array[Tag]` into "a reconstructed CLASS with no RESTORE".
_ELEMENT_CONTAINERS_FALLBACK = frozenset(
    {
        "Array",
        "OrderedArray",
        "Set",
        "Queue",
        "Stack",
        "Deque",
        "LinkedList",
        "SortedList",
        "Box",
        "OwnedList",
    }
)


def _element_containers() -> frozenset:
    """Collections whose serializability follows their ELEMENT type — the
    `Collectors` group less the keyed ones, which `_KEYED_CONTAINERS` owns.
    A derivation, so a new collection is covered the day it is declared.

    GUARDED ON EMPTY (2026-09-16), which is what `active_group` asks every
    caller to do and this one did not:

        "Empty means the question cannot be answered — no headers were
         scanned — and a caller must fall back to its own knowledge rather
         than conclude the group has no members."

    A pass-unit test compiles a snippet with no kernel and therefore no scanned
    inventory, so the group came back empty, `Array` stopped being a container,
    and the walk demanded `RESTORE` of it — three `test_serde` failures whose
    message named a rule the snippet already satisfied.
    """
    from compiler.common.kernel_inventory import active_group

    live = active_group("Collectors")
    if not live:
        live = _ELEMENT_CONTAINERS_FALLBACK
    return live - _KEYED_CONTAINERS


_KEYED_CONTAINERS = frozenset({"Dictionary"})

# A Dictionary key must have a canonical, lossless, REVERSIBLE text form (I.P.g).
# A float has none: its text is not a canonical round-trip. `number` is out
# because its float arm is reachable at runtime.
# A map key survives the round-trip through TEXT if it renders and re-parses
# exactly: the integers, the characters, and boolean. DERIVED — the hand-written
# set carried five non-primitives (`char`, `i128`, `int`, `u128`, `uint`).
_TEXT_KEY_PRIMITIVES = primitives.names_of_kind(*primitives.INT_KINDS, "char", "boolean")


def _fire(code: int, src: str, line: int, detail: str, at=None) -> None:
    """Dual-mode report: the CES reporter in a real build, a ValueError in the
    pass-unit harness (where `ces._ces` is None). Mirrors clone_diagnostics."""
    if ces._ces:
        ces._ces.report_fatal(code, src, line, 0, detail=detail, at=at)
    raise ValueError(f"E{code}: {detail}")


def _type_name(t) -> str:
    # M2: an instance is named by its template, as the generic was in run 1.
    return template_uses.head(t)


def _is_reference_field(f) -> bool:
    # REFERENCE / MUTABLE REFERENCE are recorded as FLAGS by parse_field_decl (on
    # the field and/or its TypeRef); only unrecognized keywords land in
    # `modifiers` — which is exactly why DERIVED does.
    if getattr(f, "is_reference", False) or getattr(f, "is_mutable_reference", False):
        return True
    t = getattr(f, "type", None)
    return bool(getattr(t, "is_reference", False) or getattr(t, "is_mutable_reference", False))


def _is_derived_field(f) -> bool:
    return "DERIVED" in (getattr(f, "modifiers", None) or [])


def _has_restore(cls) -> bool:
    return any(getattr(m, "name", "") == _RESTORE for m in (getattr(cls, "methods", None) or []))


# ── the Serializable closure ─────────────────────────────────────────────────
def populate_serializable_types(program, ctx=None) -> None:
    """Compute the DERIVE-BY-USE serializable closure and write it to
    `program.symbols.serializable_types`.

    This is what makes `TEMPLATE: GIVEN TYPE T IS Serializable:` mean something.
    A type does NOT satisfy that constraint by declaring `IMPLEMENTS Serializable`
    — the whole point of derive-by-use is that it declares nothing (I.P.a). It
    satisfies the constraint when the compiler *can synthesize* a codec for it:
    when every non-DERIVED field is itself serializable. So the qualifier check
    (E2114) consults this closure, not the implements list.

    Fixed-point, exactly like `populate_blittable_types` / `populate_cloneable`:
    seed with the scalar leaves of the type matrix, then admit a STRUCT / CLASS /
    VALUE CLASS whose every non-DERIVED field is already in the closure, until
    nothing changes. A type-graph cycle (Person -> Company -> Person) is admitted
    on the pass where its last un-admitted field lands, so cycles terminate.

    This says only "a codec CAN be synthesized". WHY a type is out — which field,
    which shape — is the use-site walk's job (`diagnose_serde`), which reports the
    precise E61xx code against the offending field.
    """
    tables = getattr(program, "symbols", None)
    if tables is None:
        return

    ok: set[str] = set()
    for p in primitives.all_active():
        if p.name != "opaque":  # type-erased: no document form
            ok.add(p.name)
    ok |= _SERIALIZABLE_BUILTINS
    ok |= set((getattr(tables, "enums", None) or {}).keys())

    structs = list(getattr(program, "structs", None) or [])
    classes = list(getattr(program, "classes", None) or [])
    for d in (getattr(tables, "structs", None) or {}).values():
        if d not in structs:
            structs.append(d)
    for d in (getattr(tables, "classes", None) or {}).values():
        if d not in classes:
            classes.append(d)

    def _field_ok(f) -> bool:
        if _is_derived_field(f) or getattr(f, "is_constant", False):
            return True  # DERIVED never travels (I.P.d)
        if _is_reference_field(f):
            return False  # back-pointer — deferred (I.P.f)
        return _type_ok(getattr(f, "type", None))

    def _type_ok(t) -> bool:
        name = _type_name(t)
        if not name:
            return False
        params = template_uses.type_args(t)  # M3
        if name in _KEYED_CONTAINERS:
            return bool(params) and all(_type_ok(x) for x in params[:2])
        if name in _element_containers():
            return all(_type_ok(x) for x in params[:1]) if params else False
        grp = (getattr(tables, "groups", None) or {}).get(name)
        if grp is not None:
            # A GROUP (externally-tagged closed polymorphism) is serializable when
            # every member type is — the synthesizer's v1 scope is class members,
            # but the closure just asks "are all members in the closure".
            members = grp.qualified_members  # as written: `ok` is keyed by that spelling
            return bool(members) and all(m in ok for m in members)
        return name in ok

    changed = True
    while changed:
        changed = False
        for d in structs + classes:
            name = getattr(d, "name", "")
            if not name or name in ok:
                continue
            if all(_field_ok(f) for f in (getattr(d, "fields", None) or [])):
                ok.add(name)
                changed = True

    tables.serializable_types = ok


# ── the synthesized codec SIGNATURES (3D.1) ──────────────────────────────────
# A derive-by-use codec exists in no source file, so the ANALYZER cannot type a
# call to it. Splitting the synthesis solves that without special-casing the type
# checker anywhere:
#
#   * HERE (analyze, pre-typing) — inject the SIGNATURES onto each first-party
#     serializable type, so `p->toJson()` type-checks like any other method call
#     and the ordinary pipe-XOR / overload / emit machinery just works.
#   * build_ir (3D) — fill the BODIES as real EvIR nodes, and DROP any signature
#     nothing called, so an unused type emits no dead codec.
#
# The alternative — teaching expr_typing about a method that does not exist — would
# have put serde knowledge in the type checker and skipped the pipe-return
# machinery entirely. This keeps the codec an ordinary method from the moment it is
# named.
from compiler.analyze.control_flow_scope import index_for  # noqa: E402
from compiler.analyze.support import SERDE_SYNTH  # noqa: E402 — marker on an injected MethodDecl

_SYNTH_NAMES = ("serialize", "toJson")  # the codec surface (toJson: 3D.1b)


def inject_serde_methods(program, ctx=None) -> None:
    """Inject `serialize(Serializer) RETURNS STATUS` and
    `toJson() RETURNS (String | STATUS)` onto every FIRST-PARTY type the serde
    closure admits. Signatures only — `build_ir` supplies the bodies (3D)."""
    from compiler.common.ast_nodes import MethodDecl, Param, TypeRef

    tables = getattr(program, "symbols", None)
    if tables is None:
        return
    # NEVER inject into the kernel. It is zero-dep and its `.headers` are the
    # public surface every module resolves against — a codec method leaking in
    # there corrupts type resolution for the whole tree. (It did: the first probe
    # build wrote `serialize`/`toJson` into every kernel class AND namespace, and
    # `Serializer` stopped resolving anywhere.)
    _mod = getattr(ctx, "module_name", None) or getattr(program, "module_name", None) or ""
    if _mod == "ENVZN":
        return
    ok = getattr(tables, "serializable_types", None) or set()

    for decl in list(getattr(program, "classes", None) or []):
        name = getattr(decl, "name", "")
        if name not in ok:
            continue
        # A NAMESPACE is stateless (no instance, no fields) — there is nothing to
        # serialize, and `program.classes` carries them alongside real classes.
        if getattr(decl, "is_namespace", False) or getattr(decl, "is_singleton", False):
            continue
        have = {getattr(m, "name", "") for m in (getattr(decl, "methods", None) or [])}
        if "serialize" not in have:
            m = MethodDecl(
                name="serialize",
                params=[
                    Param(name="s", type=TypeRef("Serializer"), is_mutable_reference=True)
                ],  # Serializable.serialize
                return_type=TypeRef("STATUS"),
                return_name="",
                body=[],
            )
            setattr(m, SERDE_SYNTH, True)
            m.source_file = getattr(decl, "source_file", "")
            m.line = getattr(decl, "line", 0)
            decl.methods.append(m)
        # 3D.1b — `toJson()`, the pipe-XOR facade. NOTE the AST flag is
        # `return_is_pipe`, NOT `is_pipe_return`: setting the wrong one silently
        # produces the COMMA return shape (both slots always populated), which is a
        # different contract entirely.
        if "toJson" not in have:
            m = MethodDecl(
                name="toJson",
                params=[],
                return_type=TypeRef("String"),
                return_name="text",
                body=[],
                extra_returns=[Param(name="status", type=TypeRef("STATUS"))],
            )
            m.return_is_pipe = True
            setattr(m, SERDE_SYNTH, True)
            m.source_file = getattr(decl, "source_file", "")
            m.line = getattr(decl, "line", 0)
            decl.methods.append(m)


def prune_serde_methods(program, ctx=None) -> None:
    """Drop every injected codec signature nothing actually calls.

    The injection (above) runs BEFORE typing, so it cannot know which types are
    serialized — it has to offer the signature to every serializable type, or the
    call would not type-check. This pass runs AFTER typing, when the call sites are
    resolvable, and removes the rest.

    It is not an optimisation. Without it every serializable class in every module
    — the whole kernel included — would carry a `serialize`/`toJson` in its
    `.headers` and its emit, which is both a false public surface and (per the
    derive-by-use principle, I.P.a) a codec for a type nobody serializes."""
    tables = getattr(program, "symbols", None)
    expr_types = resolved_table(program)
    if tables is None or expr_types is None:
        return

    used: set = set()
    for call in _iter_method_calls(program):
        if getattr(call, "method", "") not in _SYNTH_NAMES:
            continue
        recv_t = resolved_of(expr_types, getattr(call, "obj", None))
        nm = _type_name(recv_t)
        if nm:
            used.add(nm)

    # A nested object is a whole sub-document: the owner's synthesized codec CALLS
    # the child's `serialize`, so the child's signature must survive even though no
    # source line ever names it. Follow the field graph, not just the call sites.
    by_name = {getattr(d, "name", ""): d for d in (getattr(program, "classes", None) or [])}
    stack = list(used)
    while stack:
        decl = by_name.get(stack.pop())
        if decl is None:
            continue
        for f in getattr(decl, "fields", None) or []:
            if _is_derived_field(f) or getattr(f, "is_constant", False):
                continue
            nm = _type_name(getattr(f, "type", None))
            if nm in by_name and nm not in used:
                used.add(nm)
                stack.append(nm)
            # A GROUP field's owner CALLS each member's `serialize` (the tagged
            # arm), so every member's signature must survive too.
            grp = (getattr(tables, "groups", None) or {}).get(nm)
            if grp is not None:
                for mem in grp.qualified_members:  # as written: `by_name` key
                    if mem in by_name and mem not in used:
                        used.add(mem)
                        stack.append(mem)

    for decl in getattr(program, "classes", None) or []:
        if getattr(decl, "name", "") in used:
            continue
        decl.methods = [m for m in (decl.methods or []) if not getattr(m, SERDE_SYNTH, False)]


class _Walker:
    """Walks the type graph reachable from one use-site target, memoized so a
    type-graph cycle (Person -> Company -> Person) terminates (I.P.e)."""

    def __init__(self, tables, src: str, first_party: set):
        self.tables = tables
        self.src = src
        self.first_party = first_party
        self.seen: set[str] = set()
        self.serializable: set[str] = set()  # the reachable proven-serializable set

    # ── type classification ──────────────────────────────────────────────────
    def _is_interface(self, name: str) -> bool:
        t = self.tables
        if t is None:
            return False
        if t.is_interface(name):
            return True
        cls = t.lookup_class(name)
        return bool(cls is not None and getattr(cls, "is_abstract", False))

    def _key_is_text_representable(self, k) -> bool:
        name = _type_name(k)
        if name in _TEXT_KEY_PRIMITIVES or name == "String":
            return True
        # A plain ENUM serializes by case name — a canonical, reversible form.
        return bool(self.tables is not None and self.tables.is_enum(name))

    # ── the walk ─────────────────────────────────────────────────────────────
    def check_type(
        self, t, line: int, where: str, *, reconstruct: bool, in_array: bool = False
    ) -> None:
        """Diagnose one type reachable from a use site. `where` names the path
        that got us here, so a failure deep in a nested type still reads."""
        name = _type_name(t)
        if not name or name in self.seen:
            return

        # M3. A receiver's RESOLVED type names its instance's arguments through
        # the instance declaration (the tables); a written TypeRef carries them.
        resolved = isinstance(t, ResolvedType)
        params = template_uses.type_args(t, self.tables if resolved else None)

        # A NATIVE array (`String[]`, `Widget[]`) or a fixed-size array. The
        # element name is the TypeRef's own name, so without this it would walk
        # through as a bare scalar and serialize as ONE value — silently wrong.
        if (
            (is_dynamic_array(t) or is_fixed_array(t))
            if resolved
            else (getattr(t, "is_array", False) or list(getattr(t, "fixed_dims", None) or []))
        ):
            _fire(
                6107,
                self.src,
                line,
                f"{where}: a native `{name}[]` has no synthesized codec in V1 — "
                f"use `Array[{name}]`",
            )
            return

        # Collections. `Array[E]` is the ONE synthesized collection (I.P.h); its
        # element is checked by the same rules. Everything else — Dictionary
        # included, until its concrete implementation can be named — is deferred
        # and DIAGNOSED, never half-supported.
        if name in _KEYED_CONTAINERS and params:
            # The key rule (I.P.g) still holds and is still worth saying — it is
            # the FIRST thing that would be wrong once Dictionary lands.
            if not self._key_is_text_representable(params[0]):
                _fire(
                    6103,
                    self.src,
                    line,
                    f"{where}: Dictionary key {_type_name(params[0])!r} has no "
                    f"canonical, reversible text form",
                )
            _fire(
                6107,
                self.src,
                line,
                f"{where}: `Dictionary` has no synthesized codec in V1 — it is an "
                f"interface, so the codec cannot know which implementation to build",
            )
            return
        if name in _element_containers():
            if name != "Array":
                _fire(
                    6107,
                    self.src,
                    line,
                    f"{where}: `{name}` has no synthesized codec in V1 — use `Array[T]`",
                )
                return
            if in_array:
                _fire(
                    6107,
                    self.src,
                    line,
                    f"{where}: an `Array` of `Array` has no synthesized codec in V1",
                )
                return
            for e in params[:1]:
                self.check_type(
                    e, line, f"{where} -> {name} element", reconstruct=reconstruct, in_array=True
                )
            return

        # Scalar leaves: primitives (opaque excepted — a type-erased slot has no
        # document form) and the built-in value types with a matrix cell.
        if primitives.is_active(name):
            if name == "opaque":
                _fire(
                    6101,
                    self.src,
                    line,
                    f"{where}: `opaque` is type-erased and has no document form",
                )
            self.serializable.add(name)
            return
        if name in _SERIALIZABLE_BUILTINS:
            self.serializable.add(name)
            return
        if self.tables is not None and self.tables.is_enum(name):
            self.serializable.add(name)  # plain ENUM -> the case name
            return

        # Open polymorphism — deferred to the L2 runtime registry (I.P.f).
        if self._is_interface(name):
            _fire(
                6102,
                self.src,
                line,
                f"{where}: {name!r} is an interface/abstract type — open "
                f"polymorphism is not synthesized in V1",
            )

        decl = None
        if self.tables is not None:
            decl = self.tables.lookup_class(name) or self.tables.structs.get(name)
        if decl is None:
            return  # unresolved — undefined_type_diagnostics owns E2103

        # The V1 first-party bound (I.P.f) applies to EVERY reachable type, not
        # only the use-site target: synthesizing a codec needs the type's FIELD
        # BODIES, and a dependency ships signatures only until the `.evir` sidecar
        # lands. Without this a dep-declared NESTED field would pass silently and
        # then be unlowerable in 3D — a legality decision leaking into the emitter,
        # which the phase rule forbids.
        if name not in self.first_party:
            _fire(
                6105,
                self.src,
                line,
                f"{where}: {name!r} is declared in a dependency — the codec needs "
                f"its field bodies, which are not available across a module "
                f"boundary in V1",
            )

        self.seen.add(name)

        is_struct = self.tables.is_struct(name)
        is_class = not is_struct

        # A reconstructed CLASS must declare RESTORE (I.P.c) — its "discharge
        # papers": compute the DERIVED fields, then validate the invariants.
        if reconstruct and is_class and not _has_restore(decl):
            _fire(
                6100,
                self.src,
                line,
                f"CLASS {name!r} is reconstructed here but declares no "
                f"`MODIFY METHOD RESTORE() RETURNS STATUS`",
            )

        for f in getattr(decl, "fields", None) or []:
            if _is_derived_field(f):
                continue  # DERIVED never travels (I.P.d)
            if getattr(f, "is_constant", False):
                continue
            fname = f"{name}.{f.name}"
            if _is_reference_field(f):
                _fire(
                    6104,
                    self.src,
                    line,
                    f"{fname}: a REFERENCE field is a back-pointer — "
                    f"cross-object graph fixup is not synthesized in V1",
                )
            self.check_type(f.type, line, fname, reconstruct=reconstruct)

        self.serializable.add(name)


# ── DERIVED misuse — a DECLARATION check, not a use-site one ──────────────────
def _check_derived_declarations(program, src: str) -> None:
    """E6106. `DERIVED` is only meaningful where a `RESTORE` exists to compute
    it (I.P.d), so a DERIVED field on a STRUCT — which has no RESTORE, and no
    behavior at all — or on a CLASS that declares none, is always wrong. That is
    true whether or not the type is ever serialized, so it is diagnosed at the
    declaration rather than waiting for a use site."""
    for s in getattr(program, "structs", None) or []:
        for f in getattr(s, "fields", None) or []:
            if _is_derived_field(f):
                _fire(
                    6106,
                    getattr(s, "source_file", "") or src,
                    getattr(f, "line", 0) or getattr(s, "line", 0),
                    f"STRUCT {s.name}.{f.name} is DERIVED, but a STRUCT has no "
                    f"RESTORE to compute it",
                    at=f,
                )
    for c in getattr(program, "classes", None) or []:
        derived = [f for f in (getattr(c, "fields", None) or []) if _is_derived_field(f)]
        if derived and not _has_restore(c):
            f = derived[0]
            _fire(
                6106,
                getattr(c, "source_file", "") or src,
                getattr(f, "line", 0) or getattr(c, "line", 0),
                f"CLASS {c.name}.{f.name} is DERIVED, but {c.name} declares no "
                f"RESTORE to compute it",
                at=f,
            )


def diagnose_serde(program, ctx=None, index=None) -> None:
    """Pass entry point. Derive-by-use: walk every (de)serialization use site and
    diagnose the type graph reachable from its target."""
    src = getattr(program, "source_file", "") or ""
    _check_derived_declarations(program, src)

    tables = getattr(program, "symbols", None)
    expr_types = resolved_table(program, index)
    if tables is None or expr_types is None:
        return

    first_party = set(
        [getattr(c, "name", "") for c in (getattr(program, "classes", None) or [])]
        + [getattr(s, "name", "") for s in (getattr(program, "structs", None) or [])]
    )
    reachable: set[str] = set()

    # Every call off the shared node index (Phase 7 step 8). Each use site's
    # findings are reported in the use site's own file: the walker was handed
    # the module's first file for every call, so a serde error at a call in a
    # second file named the wrong one. (Inject, prune and the closure are left as
    # they are — docs/specifications-drafted/serde-explicit-codecs-design.md
    # retires all three.)
    for entry in index_for(program, index, src).nodes_of_kind("MethodCallExpr"):
        call = entry.node
        mname = getattr(call, "method", "")
        tyargs = list(getattr(call, "type_args", None) or [])
        line = getattr(call, "line", 0) or 0

        target = None
        reconstruct = False
        if mname in _RECONSTRUCT_METHODS and tyargs:
            target, reconstruct = tyargs[0], True
        elif mname in _SERIALIZE_METHODS:
            recv_t = resolved_of(expr_types, getattr(call, "obj", None))
            if recv_t is not None and _type_name(recv_t):
                target, reconstruct = recv_t, False
        if target is None:
            continue

        tname = _type_name(target)
        w = _Walker(tables, entry.source_file or src, first_party)
        w.check_type(target, line, tname or "<target>", reconstruct=reconstruct)
        reachable |= w.serializable

    # The serializable types this program's (de)serialization sites actually
    # reach, for the EvIR synthesis pass (3D) to consume. Its OWN field: until
    # Phase 7 step 1 this overwrote `serializable_types`, the derive-by-use
    # CLOSURE that `GIVEN TYPE T IS Serializable` is satisfied from, so every
    # qualifier check that ran after this pass judged against the narrower
    # reachable set instead (a type serializable by the closure but serialized
    # nowhere in this program failed the qualifier).
    tables.serde_reachable_types = reachable


# ── DEAD-CANDIDATE 2026-10-07 — the whole-program call walk `diagnose_serde` used before the
# node index (Phase 7 step 8); remove after a clean full-suite run.
#     for call in _iter_method_calls(program):
#         mname = getattr(call, "method", "")
#         tyargs = list(getattr(call, "type_args", None) or [])
#         line = getattr(call, "line", 0) or 0
#         …
#         w = _Walker(tables, src, first_party)
