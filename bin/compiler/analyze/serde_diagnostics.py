# ─────────────────────────────────────────────────────────────────────────────
# compiler/analyze/serde_diagnostics.py — shared serde constants + the DERIVED check
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.analyze.serde_diagnostics
#
# ── Purpose ──────────────────────────────────────────────────────────────────
#   Two things the explicit AUTO codecs (`analyze/auto_codec.py`) read:
#
#     * the serde type vocabulary: which collections follow their element type
#       (`_element_containers`), which are keyed (`_KEYED_CONTAINERS`), and which
#       primitives a Dictionary key may be (`_TEXT_KEY_PRIMITIVES`);
#     * the DERIVED-field declaration check, `_check_derived_declarations`.
#
#   Codes raised:
#     E6106  DERIVED with no RESTORE to compute it              (declaration)
#
#   The derive-by-use pass that once lived here (the use-site walk and its
#   closure, signature injection and pruning) is commented out below.
#
#   Constitution: I.P.
# ─────────────────────────────────────────────────────────────────────────────
"""compiler.analyze.serde_diagnostics — shared serde constants and the DERIVED check (I.P)."""

from __future__ import annotations

from compiler.common import ces
from compiler.analyze.templates import uses as template_uses
from compiler.common import primitives
# DEAD-CANDIDATE 2026-12-03 — imported only by the derive-by-use pass, retired below:
# from compiler.analyze.support import _iter_method_calls
# from compiler.analyze.resolve_names import resolved_of, resolved_table
# from compiler.common.resolved_type import ResolvedType
# from compiler.common.type_reading import is_dynamic_array, is_fixed_array

# DEAD-CANDIDATE 2026-12-03 — read only by diagnose_serde, retired below.
# Remove after a clean full run:
# # The reconstruct façade (`Codec.parse[T]`) and the serialize sugar.
# _RECONSTRUCT_METHODS = ("parse", "parseStrict", "fromDataValue")
# _SERIALIZE_METHODS = ("toJson", "toDataValue")

# The mandatory reconstruct hook (I.P.c). A reserved METHOD NAME, not a keyword —
# so `INIT` can call the very same method.
_RESTORE = "RESTORE"

# DEAD-CANDIDATE 2026-12-03 — read only by populate_serializable_types and _Walker, retired
# below. Remove after a clean full run:
# # Scalar leaves of the type matrix. Every one of these has a
# # document representation the codec can emit directly.
# _SERIALIZABLE_BUILTINS = frozenset(
#     {
#         "String",
#         "ByteBuffer",
#         "DynamicString",
#         "DynamicByteBuffer",
#         "DateTime",
#         "TimeDuration",
#         "DataValue",
#     }
# )

# Collections whose serializability is decided by their element/value type.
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
    """Does:    lists the collections whose serializability follows their ELEMENT type: the
             `Collectors` group less the keyed ones, which `_KEYED_CONTAINERS` owns.
    When:    auto_codec._kind.
    Expects: nothing.
    Returns: the set of container names. A derivation, so a new collection is covered the day it is
             declared.
    Mutates: nothing.
    Fails:   falls back to `_ELEMENT_CONTAINERS_FALLBACK` when the group is empty (no headers were
             scanned).
    Errors:  never.

    GUARDED ON EMPTY, which is what `active_group` asks every caller to do: empty means
    the question cannot be answered, not that the group has no members. A pass-unit test compiles a
    snippet with no kernel and therefore no scanned inventory, so the group came back empty, `Array`
    stopped being a container, and the walk demanded `RESTORE` of it — three `test_serde` failures
    whose message named a rule the snippet already satisfied.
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
    """Does:    reports a fatal serde diagnostic.
    When:    _check_derived_declarations.
    Expects: code: the error number. src, line: the location. detail: the per-site message. at: the
             node to span, or None.
    Returns: never.
    Mutates: nothing.
    Fails:   never returns.
    Errors:  E<code> through CES, fatal, so the build fails; with no CES engine, a ValueError
             carrying the code and detail. Mirrors clone_diagnostics.
    """
    if ces._ces:
        ces._ces.report_fatal(code, src, line, 0, detail=detail, at=at)
    raise ValueError(f"E{code}: {detail}")


def _type_name(t) -> str:
    """Does:    names a type by its template's head (an instance is named by its template, as
             the generic was in run 1).
    When:    tests/test_templates_m2_sites.py.
    Expects: t: a TypeRef, a ResolvedType, or None.
    Returns: template_uses.head(t).
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    # An instance is named by its template, as the generic was in run 1.
    return template_uses.head(t)


# DEAD-CANDIDATE 2026-12-03 — read only by populate_serializable_types and _Walker, retired
# below. Remove after a clean full run:
# def _is_reference_field(f) -> bool:
#     """Does:    tests whether a field is a REFERENCE or MUTABLE REFERENCE.
#     When:    populate_serializable_types and _Walker.check_type.
#     Expects: f: a field declaration.
#     Returns: True when the flag is set on the field or on its TypeRef.
#     Mutates: nothing.
#     Fails:   never.
#     Errors:  never.
#
#     REFERENCE / MUTABLE REFERENCE are recorded as FLAGS by parse_field_decl; only unrecognized
#     keywords land in `modifiers` — which is exactly why DERIVED does.
#     """
#     # REFERENCE / MUTABLE REFERENCE are recorded as FLAGS by parse_field_decl (on
#     # the field and/or its TypeRef); only unrecognized keywords land in
#     # `modifiers` — which is exactly why DERIVED does.
#     if getattr(f, "is_reference", False) or getattr(f, "is_mutable_reference", False):
#         return True
#     t = getattr(f, "type", None)
#     return bool(getattr(t, "is_reference", False) or getattr(t, "is_mutable_reference", False))


def _is_derived_field(f) -> bool:
    """Does:    tests whether a field is declared DERIVED.
    When:    _check_derived_declarations.
    Expects: f: a field declaration.
    Returns: True when "DERIVED" is among its modifiers.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return "DERIVED" in (getattr(f, "modifiers", None) or [])


def _has_restore(cls) -> bool:
    """Does:    tests whether a class declares a RESTORE method.
    When:    _check_derived_declarations.
    Expects: cls: a class or struct declaration.
    Returns: True when a method named RESTORE exists.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return any(getattr(m, "name", "") == _RESTORE for m in (getattr(cls, "methods", None) or []))


# DEAD-CANDIDATE 2026-12-03 — no caller in compiler/ or tests/: pipeline_definition no longer
# runs the derive-by-use pass; explicit AUTO codecs replace it. Remove after a clean full run:
# # ── the Serializable closure ─────────────────────────────────────────────────
# def populate_serializable_types(program, ctx=None) -> None:
#     """Does:    computes the DERIVE-BY-USE serializable closure: every type a codec CAN be
#              synthesized for.
#     When:    no caller: pipeline_definition no longer runs its pass; explicit AUTO codecs
#              replace it.
#     Expects: program: the analyzed Program. ctx: unused.
#     Returns: nothing.
#     Mutates: program.symbols.serializable_types.
#     Fails:   does nothing without symbol tables.
#     Errors:  never.
#
#     This is what made `TEMPLATE: GIVEN TYPE T IS Serializable:` mean something. A type does NOT
#    satisfy that constraint by declaring `IMPLEMENTS Serializable` — derive-by-use declares nothing
#     (I.P.a). It satisfies it when every non-DERIVED field is itself serializable, so the qualifier
#     check (E2114) consulted this closure, not the implements list. Fixed-point, like
#     `populate_blittable_types` / `populate_cloneable`: seed with the scalar leaves of the type
#    matrix (every primitive but `opaque`, the built-in value types, the enums), then admit a STRUCT
#    / CLASS / VALUE CLASS whose every non-DERIVED field is in the closure, until nothing changes; a
#     type-graph cycle (Person -> Company -> Person) terminates. WHY a type is out is the use-site
#     walk's job (`diagnose_serde`).
#     """
#     tables = getattr(program, "symbols", None)
#     if tables is None:
#         return
#
#     ok: set[str] = set()
#     for p in primitives.all_active():
#         if p.name != "opaque":  # type-erased: no document form
#             ok.add(p.name)
#     ok |= _SERIALIZABLE_BUILTINS
#     ok |= set((getattr(tables, "enums", None) or {}).keys())
#
#     structs = list(getattr(program, "structs", None) or [])
#     classes = list(getattr(program, "classes", None) or [])
#     for d in (getattr(tables, "structs", None) or {}).values():
#         if d not in structs:
#             structs.append(d)
#     for d in (getattr(tables, "classes", None) or {}).values():
#         if d not in classes:
#             classes.append(d)
#
#     def _field_ok(f) -> bool:
#         """Does:    tests whether one field is serializable under the closure so far.
#         When:    populate_serializable_types, for each field of a candidate type.
#         Expects: f: a field declaration.
#         Returns: True for a DERIVED or CONSTANT field (DERIVED never travels, I.P.d); False for a
#                 REFERENCE field (a back-pointer, deferred, I.P.f); otherwise _type_ok of its type.
#         Mutates: nothing.
#         Fails:   never.
#         Errors:  never.
#         """
#         if _is_derived_field(f) or getattr(f, "is_constant", False):
#             return True  # DERIVED never travels (I.P.d)
#         if _is_reference_field(f):
#             return False  # back-pointer — deferred (I.P.f)
#         return _type_ok(getattr(f, "type", None))
#
#     def _type_ok(t) -> bool:
#         """Does:    tests whether a type is serializable under the closure so far.
#         When:    _field_ok; recursively for type arguments.
#         Expects: t: a TypeRef, or None.
#         Returns: for a Dictionary, whether it has arguments and its key and value are; for an
#                  element container, whether its element is (False with none); for a GROUP, whether
#                  it has members and every one is in the closure; otherwise whether its name is.
#         Mutates: nothing.
#         Fails:   returns False for a type with no name.
#         Errors:  never.
#         """
#         name = _type_name(t)
#         if not name:
#             return False
#         params = template_uses.type_args(t)  # M3
#         if name in _KEYED_CONTAINERS:
#             return bool(params) and all(_type_ok(x) for x in params[:2])
#         if name in _element_containers():
#             return all(_type_ok(x) for x in params[:1]) if params else False
#         grp = (getattr(tables, "groups", None) or {}).get(name)
#         if grp is not None:
#             # A GROUP (externally-tagged closed polymorphism) is serializable when
#             # every member type is — the synthesizer's v1 scope is class members,
#             # but the closure just asks "are all members in the closure".
#             members = grp.qualified_members  # as written: `ok` is keyed by that spelling
#             return bool(members) and all(m in ok for m in members)
#         return name in ok
#
#     changed = True
#     while changed:
#         changed = False
#         for d in structs + classes:
#             name = getattr(d, "name", "")
#             if not name or name in ok:
#                 continue
#             if all(_field_ok(f) for f in (getattr(d, "fields", None) or [])):
#                 ok.add(name)
#                 changed = True
#
#     tables.serializable_types = ok


# DEAD-CANDIDATE 2026-12-03 — the signature-injection note, imports and names read only by
# inject_serde_methods and prune_serde_methods, retired below. Remove after a clean full run:
# # ── the synthesized codec SIGNATURES ─────────────────────────────────────────
# # A derive-by-use codec exists in no source file, so the ANALYZER cannot type a
# # call to it. Splitting the synthesis solves that without special-casing the type
# # checker anywhere:
# #
# #   * HERE (analyze, pre-typing) — inject the SIGNATURES onto each first-party
# #     serializable type, so `p->toJson()` type-checks like any other method call
# #     and the ordinary pipe-XOR / overload / emit machinery just works.
# #   * build_ir — fill the BODIES as real EvIR nodes, and DROP any signature
# #     nothing called, so an unused type emits no dead codec.
# #
# # The alternative — teaching expr_typing about a method that does not exist — would
# # have put serde knowledge in the type checker and skipped the pipe-return
# # machinery entirely. This keeps the codec an ordinary method from the moment it is
# # named.
# from compiler.analyze.control_flow_scope import index_for  # noqa: E402
# from compiler.analyze.support import SERDE_SYNTH  # noqa: E402 — marker on an injected MethodDecl
#
# _SYNTH_NAMES = ("serialize", "toJson")  # the codec surface


# DEAD-CANDIDATE 2026-12-03 — no caller in compiler/ or tests/: pipeline_definition no longer
# runs the derive-by-use pass; explicit AUTO codecs replace it. Remove after a clean full run:
# def inject_serde_methods(program, ctx=None) -> None:
#   """Does:    adds `serialize(Serializer) RETURNS STATUS` and `toJson() RETURNS (String | STATUS)`
#              signatures to every FIRST-PARTY class the serde closure admits; `build_ir` supplies
#              the bodies.
#     When:    no caller: pipeline_definition no longer runs its pass; explicit AUTO codecs
#              replace it.
#   Expects: program: the analyzed Program, with serializable_types. ctx: the pass context, read for
#              module_name.
#     Returns: nothing.
#     Mutates: the methods list of each admitted class: each missing method is appended, marked
#              SERDE_SYNTH.
#     Fails:   does nothing without symbol tables or for the kernel; skips a NAMESPACE or SINGLETON
#              (stateless) and a method the class already has.
#     Errors:  never.
#
#     NEVER inject into the kernel: its `.headers` are the public surface every module resolves
#   against. The first probe build wrote `serialize`/`toJson` into every kernel class AND namespace,
#     and `Serializer` stopped resolving anywhere. The `toJson` flag is `return_is_pipe`, NOT
#     `is_pipe_return`: the wrong one silently produces the COMMA return shape.
#     """
#     from compiler.common.ast_nodes import MethodDecl, Param, TypeRef
#
#     tables = getattr(program, "symbols", None)
#     if tables is None:
#         return
#     # NEVER inject into the kernel. It is zero-dep and its `.headers` are the
#     # public surface every module resolves against — a codec method leaking in
#     # there corrupts type resolution for the whole tree. (It did: the first probe
#     # build wrote `serialize`/`toJson` into every kernel class AND namespace, and
#     # `Serializer` stopped resolving anywhere.)
#     _mod = getattr(ctx, "module_name", None) or getattr(program, "module_name", None) or ""
#     if _mod == "ENVZN":
#         return
#     ok = getattr(tables, "serializable_types", None) or set()
#
#     for decl in list(getattr(program, "classes", None) or []):
#         name = getattr(decl, "name", "")
#         if name not in ok:
#             continue
#         # A NAMESPACE is stateless (no instance, no fields) — there is nothing to
#         # serialize, and `program.classes` carries them alongside real classes.
#         if getattr(decl, "is_namespace", False) or getattr(decl, "is_singleton", False):
#             continue
#         have = {getattr(m, "name", "") for m in (getattr(decl, "methods", None) or [])}
#         if "serialize" not in have:
#             m = MethodDecl(
#                 name="serialize",
#                 params=[
#                     Param(name="s", type=TypeRef("Serializer"), is_mutable_reference=True)
#                 ],  # Serializable.serialize
#                 return_type=TypeRef("STATUS"),
#                 return_name="",
#                 body=[],
#             )
#             setattr(m, SERDE_SYNTH, True)
#             m.source_file = getattr(decl, "source_file", "")
#             m.line = getattr(decl, "line", 0)
#             decl.methods.append(m)
#         # `toJson()`, the pipe-XOR facade. NOTE the AST flag is
#         # `return_is_pipe`, NOT `is_pipe_return`: setting the wrong one silently
#         # produces the COMMA return shape (both slots always populated), which is a
#         # different contract entirely.
#         if "toJson" not in have:
#             m = MethodDecl(
#                 name="toJson",
#                 params=[],
#                 return_type=TypeRef("String"),
#                 return_name="text",
#                 body=[],
#                 extra_returns=[Param(name="status", type=TypeRef("STATUS"))],
#             )
#             m.return_is_pipe = True
#             setattr(m, SERDE_SYNTH, True)
#             m.source_file = getattr(decl, "source_file", "")
#             m.line = getattr(decl, "line", 0)
#             decl.methods.append(m)


# DEAD-CANDIDATE 2026-12-03 — no caller in compiler/ or tests/: pipeline_definition no longer
# runs the derive-by-use pass; explicit AUTO codecs replace it. Remove after a clean full run:
# def prune_serde_methods(program, ctx=None) -> None:
#     """Does:    drops every injected codec signature nothing calls, after typing has made the call
#              sites resolvable.
#     When:    no caller: pipeline_definition no longer runs its pass; explicit AUTO codecs
#              replace it.
#     Expects: program: the analyzed Program, with symbols and resolved types. ctx: unused.
#     Returns: nothing.
#     Mutates: the methods list of every class nothing serializes: SERDE_SYNTH methods are removed.
#     Fails:   does nothing without symbol tables or resolved types.
#     Errors:  never.
#
#    A class survives when a `serialize`/`toJson` call names it, or when it is reachable through the
#   non-DERIVED fields or GROUP members of one that does, since the owner's codec calls the child's.
#     Not an optimisation: without it every serializable class would carry a false public codec
#     surface in its `.headers` and its emit (I.P.a).
#     """
#     tables = getattr(program, "symbols", None)
#     expr_types = resolved_table(program)
#     if tables is None or expr_types is None:
#         return
#
#     used: set = set()
#     for call in _iter_method_calls(program):
#         if getattr(call, "method", "") not in _SYNTH_NAMES:
#             continue
#         recv_t = resolved_of(expr_types, getattr(call, "obj", None))
#         nm = _type_name(recv_t)
#         if nm:
#             used.add(nm)
#
#     # A nested object is a whole sub-document: the owner's synthesized codec CALLS
#     # the child's `serialize`, so the child's signature must survive even though no
#     # source line ever names it. Follow the field graph, not just the call sites.
#     by_name = {getattr(d, "name", ""): d for d in (getattr(program, "classes", None) or [])}
#     stack = list(used)
#     while stack:
#         decl = by_name.get(stack.pop())
#         if decl is None:
#             continue
#         for f in getattr(decl, "fields", None) or []:
#             if _is_derived_field(f) or getattr(f, "is_constant", False):
#                 continue
#             nm = _type_name(getattr(f, "type", None))
#             if nm in by_name and nm not in used:
#                 used.add(nm)
#                 stack.append(nm)
#             # A GROUP field's owner CALLS each member's `serialize` (the tagged
#             # arm), so every member's signature must survive too.
#             grp = (getattr(tables, "groups", None) or {}).get(nm)
#             if grp is not None:
#                 for mem in grp.qualified_members:  # as written: `by_name` key
#                     if mem in by_name and mem not in used:
#                         used.add(mem)
#                         stack.append(mem)
#
#     for decl in getattr(program, "classes", None) or []:
#         if getattr(decl, "name", "") in used:
#             continue
#         decl.methods = [m for m in (decl.methods or []) if not getattr(m, SERDE_SYNTH, False)]


# DEAD-CANDIDATE 2026-12-03 — built only by diagnose_serde, retired below.
# Remove after a clean full run:
# class _Walker:
#     """Walks the type graph reachable from one use-site target, memoized so a
#     type-graph cycle (Person -> Company -> Person) terminates (I.P.e)."""
#
#     def __init__(self, tables, src: str, first_party: set):
#         """Does:    sets up a walk of the type graph reachable from one use-site target.
#         When:    diagnose_serde, once per use site.
#         Expects: tables: the symbol tables, or None. src: the use site's file. first_party: the
#                  names of this program's classes and structs.
#         Returns: nothing.
#         Mutates: self: tables, src, first_party, and empty `seen` and `serializable` sets.
#         Fails:   never.
#         Errors:  never.
#         """
#         self.tables = tables
#         self.src = src
#         self.first_party = first_party
#         self.seen: set[str] = set()
#         self.serializable: set[str] = set()  # the reachable proven-serializable set
#
#     # ── type classification ──────────────────────────────────────────────────
#     def _is_interface(self, name: str) -> bool:
#         """Does:    tests whether a type is an interface or an abstract class.
#         When:    check_type, for open polymorphism (E6102).
#         Expects: name: a type name.
#         Returns: True for an interface or an abstract class; False otherwise or without tables.
#         Mutates: nothing.
#         Fails:   never.
#         Errors:  never.
#         """
#         t = self.tables
#         if t is None:
#             return False
#         if t.is_interface(name):
#             return True
#         cls = t.lookup_class(name)
#         return bool(cls is not None and getattr(cls, "is_abstract", False))
#
#     def _key_is_text_representable(self, k) -> bool:
#         """Does:    tests whether a Dictionary key type has a canonical, reversible text form.
#         When:    check_type, for a keyed container (I.P.g).
#         Expects: k: the key type.
#       Returns: True for an integer, char or boolean primitive, String, or a plain ENUM (serialized
#                  by case name).
#         Mutates: nothing.
#         Fails:   never.
#         Errors:  never.
#         """
#         name = _type_name(k)
#         if name in _TEXT_KEY_PRIMITIVES or name == "String":
#             return True
#         # A plain ENUM serializes by case name — a canonical, reversible form.
#         return bool(self.tables is not None and self.tables.is_enum(name))
#
#     # ── the walk ─────────────────────────────────────────────────────────────
#     def check_type(
#         self, t, line: int, where: str, *, reconstruct: bool, in_array: bool = False
#     ) -> None:
#         """Does:    diagnoses one type reachable from a use site, then its fields, recursively.
#       When:    diagnose_serde, on each use site's target; recursively for elements and fields. The
#                  walk itself has no caller: pipeline_definition no longer runs its pass; explicit
#                  AUTO codecs replace it.
#         Expects: t: a TypeRef or ResolvedType. line: the use site's line. where: the path that got
#                here, so a failure deep in a nested type still reads. reconstruct: True for a parse
#                  target. in_array: True inside an `Array` element.
#         Returns: nothing.
#         Mutates: self.seen and self.serializable.
#         Fails:   does nothing for a type with no name, one already seen, or one that does not
#                  resolve (E2103 is undefined_type_diagnostics').
#         Errors:  E6107 for a native or fixed array, a Dictionary, a collection other than `Array`,
#                  or an `Array` of `Array`; E6103 before it for a Dictionary key with no text form;
#                  E6101 for `opaque`; E6102 for an interface or abstract type; E6105 for a type a
#                dependency declares (its field bodies are not available across a module boundary in
#                V1); E6100 for a reconstructed CLASS with no RESTORE (I.P.c); E6104 for a REFERENCE
#                  field. Each is fatal, through _fire.
#         """
#         name = _type_name(t)
#         if not name or name in self.seen:
#             return
#
#         # M3. A receiver's RESOLVED type names its instance's arguments through
#         # the instance declaration (the tables); a written TypeRef carries them.
#         resolved = isinstance(t, ResolvedType)
#         params = template_uses.type_args(t, self.tables if resolved else None)
#
#         # A NATIVE array (`String[]`, `Widget[]`) or a fixed-size array. The
#         # element name is the TypeRef's own name, so without this it would walk
#         # through as a bare scalar and serialize as ONE value — silently wrong.
#         if (
#             (is_dynamic_array(t) or is_fixed_array(t))
#             if resolved
#             else (getattr(t, "is_array", False) or list(getattr(t, "fixed_dims", None) or []))
#         ):
#             _fire(
#                 6107,
#                 self.src,
#                 line,
#                 f"{where}: a native `{name}[]` has no synthesized codec in V1 — "
#                 f"use `Array[{name}]`",
#             )
#             return
#
#         # Collections. `Array[E]` is the ONE synthesized collection (I.P.h); its
#         # element is checked by the same rules. Everything else — Dictionary
#         # included, until its concrete implementation can be named — is deferred
#         # and DIAGNOSED, never half-supported.
#         if name in _KEYED_CONTAINERS and params:
#             # The key rule (I.P.g) still holds and is still worth saying — it is
#             # the FIRST thing that would be wrong once Dictionary lands.
#             if not self._key_is_text_representable(params[0]):
#                 _fire(
#                     6103,
#                     self.src,
#                     line,
#                     f"{where}: Dictionary key {_type_name(params[0])!r} has no "
#                     f"canonical, reversible text form",
#                 )
#             _fire(
#                 6107,
#                 self.src,
#                 line,
#                 f"{where}: `Dictionary` has no synthesized codec in V1 — it is an "
#                 f"interface, so the codec cannot know which implementation to build",
#             )
#             return
#         if name in _element_containers():
#             if name != "Array":
#                 _fire(
#                     6107,
#                     self.src,
#                     line,
#                     f"{where}: `{name}` has no synthesized codec in V1 — use `Array[T]`",
#                 )
#                 return
#             if in_array:
#                 _fire(
#                     6107,
#                     self.src,
#                     line,
#                     f"{where}: an `Array` of `Array` has no synthesized codec in V1",
#                 )
#                 return
#             for e in params[:1]:
#                 self.check_type(
#                     e, line, f"{where} -> {name} element", reconstruct=reconstruct, in_array=True
#                 )
#             return
#
#         # Scalar leaves: primitives (opaque excepted — a type-erased slot has no
#         # document form) and the built-in value types with a matrix cell.
#         if primitives.is_active(name):
#             if name == "opaque":
#                 _fire(
#                     6101,
#                     self.src,
#                     line,
#                     f"{where}: `opaque` is type-erased and has no document form",
#                 )
#             self.serializable.add(name)
#             return
#         if name in _SERIALIZABLE_BUILTINS:
#             self.serializable.add(name)
#             return
#         if self.tables is not None and self.tables.is_enum(name):
#             self.serializable.add(name)  # plain ENUM -> the case name
#             return
#
#         # Open polymorphism — deferred to the L2 runtime registry (I.P.f).
#         if self._is_interface(name):
#             _fire(
#                 6102,
#                 self.src,
#                 line,
#                 f"{where}: {name!r} is an interface/abstract type — open "
#                 f"polymorphism is not synthesized in V1",
#             )
#
#         decl = None
#         if self.tables is not None:
#             decl = self.tables.lookup_class(name) or self.tables.structs.get(name)
#         if decl is None:
#             return  # unresolved — undefined_type_diagnostics owns E2103
#
#         # The V1 first-party bound (I.P.f) applies to EVERY reachable type, not
#         # only the use-site target: synthesizing a codec needs the type's FIELD
#         # BODIES, and a dependency ships signatures only until the `.evir` sidecar
#         # lands. Without this a dep-declared NESTED field would pass silently and
#         # then be unlowerable in build_ir — a legality decision leaking into the emitter,
#         # which the phase rule forbids.
#         if name not in self.first_party:
#             _fire(
#                 6105,
#                 self.src,
#                 line,
#                 f"{where}: {name!r} is declared in a dependency — the codec needs "
#                 f"its field bodies, which are not available across a module "
#                 f"boundary in V1",
#             )
#
#         self.seen.add(name)
#
#         is_struct = self.tables.is_struct(name)
#         is_class = not is_struct
#
#         # A reconstructed CLASS must declare RESTORE (I.P.c) — its "discharge
#         # papers": compute the DERIVED fields, then validate the invariants.
#         if reconstruct and is_class and not _has_restore(decl):
#             _fire(
#                 6100,
#                 self.src,
#                 line,
#                 f"CLASS {name!r} is reconstructed here but declares no "
#                 f"`MODIFY METHOD RESTORE() RETURNS STATUS`",
#             )
#
#         for f in getattr(decl, "fields", None) or []:
#             if _is_derived_field(f):
#                 continue  # DERIVED never travels (I.P.d)
#             if getattr(f, "is_constant", False):
#                 continue
#             fname = f"{name}.{f.name}"
#             if _is_reference_field(f):
#                 _fire(
#                     6104,
#                     self.src,
#                     line,
#                     f"{fname}: a REFERENCE field is a back-pointer — "
#                     f"cross-object graph fixup is not synthesized in V1",
#                 )
#             self.check_type(f.type, line, fname, reconstruct=reconstruct)
#
#         self.serializable.add(name)


# ── DERIVED misuse — a DECLARATION check, not a use-site one ──────────────────
def _check_derived_declarations(program, src: str) -> None:
    """Does:    rejects a DERIVED field where no RESTORE exists to compute it (I.P.d): on any
             STRUCT, or on a CLASS that declares no RESTORE.
    When:    auto_codec.synthesize; tests/test_serde.py.
    Expects: program: the analyzed Program. src: the fallback source path.
    Returns: nothing.
    Mutates: nothing.
    Fails:   does nothing when no such field exists.
    Errors:  E6106 at the first such field, in its type's own file; fatal, through _fire.

    That is true whether or not the type is ever serialized, so it is diagnosed at the declaration
    rather than waiting for a use site.
    """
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


# DEAD-CANDIDATE 2026-12-03 — no caller in compiler/ or tests/: pipeline_definition no longer
# runs the derive-by-use pass; explicit AUTO codecs (auto_codec) replace it.
# Remove after a clean full run:
# def diagnose_serde(program, ctx=None, index=None) -> None:
#    """Does:    walks every (de)serialization use site — `parse`, `parseStrict` and `fromDataValue`
#              with a type argument (reconstruct), `toJson` and `toDataValue` on a typed receiver
#              (serialize) — and diagnoses the type graph reachable from its target.
#     When:    no caller: pipeline_definition no longer runs its pass; explicit AUTO codecs
#              replace it.
#     Expects: program: the analyzed Program. ctx: unused. index: the node index, or None to build
#              one.
#     Returns: nothing.
#     Mutates: program.symbols.serde_reachable_types: the serializable types the sites reach.
#     Fails:   after the DERIVED check, does nothing without symbol tables or resolved types.
#     Errors:  E6106 through _check_derived_declarations; E6100 to E6107 through _Walker.check_type.
#              All fatal.
#
#     Each use site's findings are reported in the use site's own file. The reachable set is its OWN
#     field, kept apart from `serializable_types`, the derive-by-use closure, so a qualifier check
#     that runs after this pass does not judge against the narrower set.
#     """
#     src = getattr(program, "source_file", "") or ""
#     _check_derived_declarations(program, src)
#
#     tables = getattr(program, "symbols", None)
#     expr_types = resolved_table(program, index)
#     if tables is None or expr_types is None:
#         return
#
#     first_party = set(
#         [getattr(c, "name", "") for c in (getattr(program, "classes", None) or [])]
#         + [getattr(s, "name", "") for s in (getattr(program, "structs", None) or [])]
#     )
#     reachable: set[str] = set()
#
#     # Every call off the shared node index. Each use site's findings are
#     # reported in the use site's own file, so a serde error at a call in a
#     # second file names that file. (Inject, prune and the closure are left as
#     # they are: explicit AUTO codecs retire all three.)
#     for entry in index_for(program, index, src).nodes_of_kind("MethodCallExpr"):
#         call = entry.node
#         mname = getattr(call, "method", "")
#         tyargs = list(getattr(call, "type_args", None) or [])
#         line = getattr(call, "line", 0) or 0
#
#         target = None
#         reconstruct = False
#         if mname in _RECONSTRUCT_METHODS and tyargs:
#             target, reconstruct = tyargs[0], True
#         elif mname in _SERIALIZE_METHODS:
#             recv_t = resolved_of(expr_types, getattr(call, "obj", None))
#             if recv_t is not None and _type_name(recv_t):
#                 target, reconstruct = recv_t, False
#         if target is None:
#             continue
#
#         tname = _type_name(target)
#         w = _Walker(tables, entry.source_file or src, first_party)
#         w.check_type(target, line, tname or "<target>", reconstruct=reconstruct)
#         reachable |= w.serializable
#
#     # The serializable types this program's (de)serialization sites actually
#     # reach, for the EvIR synthesis pass to consume. Its OWN field, apart from
#     # `serializable_types`, the derive-by-use CLOSURE that `GIVEN TYPE T IS
#     # Serializable` is satisfied from, so a qualifier check that runs after this
#     # pass never judges against the narrower reachable set (a type serializable
#     # by the closure but serialized nowhere in this program still passes).
#     tables.serde_reachable_types = reachable
