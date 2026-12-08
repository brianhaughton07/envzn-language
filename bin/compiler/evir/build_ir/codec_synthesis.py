# ─────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/codec_synthesis.py — the derive-by-use serde codec, as EvIR.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

# DEAD-CANDIDATE 2026-12-03 — synthesize_codecs has no caller: AUTO codec bodies are written in
# Envzn before analysis, in analyze/auto_codec.py; the analyzer pass that injected these
# signatures is retired too. Remove after a clean full run:
# """Synthesize the derive-by-use serde codec as EvIR NODES.
#
# The analyzer injected the codec SIGNATURES (`analyze/serde_diagnostics.py`), so a
# call to `p->toJson()` type-checks like any other method. This pass supplies the
# BODIES, as real `Ir*` nodes, and drops any signature nothing called.
#
# Why EvIR nodes rather than C++ text in the emitter (which is how AUTO clone() and
# the value-class copy-ctor are synthesized): the codec is ownership-heavy — it
# writes privates, hands off ownership, and must free on failure — and EvIR-node
# synthesis is what puts it through the OFA memory-safety verify phase. Measured:
# `run_verify`'s CFG walk visits every synthesized body.
#
# Placement: `build_ir/driver.py` was the one caller, post-lower and pre-freeze, so
# BOTH `emit_cpp` and `emit_hpp` would see the result. AUTO codec bodies are now
# written in Envzn before analysis (analyze/auto_codec.py), so nothing calls
# `synthesize_codecs` today. It cannot live in `verify/`: `run_verify` is a checker,
# and only `emit_cpp` calls it, so a codec synthesized there would be missing from
# the header.
#
# The file covers serialize (below), reconstruct (injectors, sink and parse
# namespace), child-sink delegation over the type graph, the type matrix, and strict
# parsing.
#
# The SERIALIZE side:
#
#     METHOD serialize(Serializer s) RETURNS STATUS {
#         s->beginObject()
#         s->putKey("name")   s->putString(.name)      // per non-DERIVED field
#         s->putKey("age")    s->putNumber(.age)
#         s->endObject()
#         RETURN (SUCCESS)
#     }
#
#     METHOD toJson() RETURNS (String text | STATUS status) {
#         JsonWriter w := CREATE Json::JsonWriter()
#         STATUS st = .serialize(w)                    // concrete writer -> Serializer param
#         IF st IS FAILURE THEN { status = st  RETURN (status) }
#         text := w->result()
#         RETURN (text)
#     }
#
# The writer is bound as its CONCRETE type and passed straight into the
# `serialize(Serializer)` param. That is legal because a borrowed class param is a
# base POINTER (`Serializer*`) rather than an owning `const _ev_unique<T>&` — so a
# concrete `JsonWriter*` converts to the interface slot, with no interface-typed local
# and no recovery of the concrete type for `result()`.
# """
#
# from __future__ import annotations
#
# import dataclasses as dc
#
# from compiler.common import primitives
# from compiler.common.ast_nodes import TypeRef as _AstTypeRef
# from compiler.common.conversions import DECIMAL_PARSE_FN
# from compiler.evir import nodes as ir
# from compiler.evir import shape_queries
# from compiler.evir.facts import MethodId
# from compiler.evir.module import IrModule
# from compiler.common.resolved_type import (
#     STATUS,
#     ResolvedType,
#     RefShape,
#     TypeId,
#     TypeKind,
#     LANGUAGE_MODULE,
# )
# from compiler.common.type_resolution import resolve_typeref
# from compiler.evir.ir_walker import fill_empty_spans
#
#
# # The SIGNATURE of a synthesized call is the declared one. Serde's sink and helper
# # calls are built here by hand, and a hand-written parameter list said `String`
# # where `Serializer.putKey` declares `REFERENCE String`: the call then named a
# # different function than its definition (its method symbol carried no `&`) and
# # every reader saw an ownership the callee never asked for. `synthesize_codecs`
# # installs the builder's resolver — the one a SOURCE call goes through — so each
# # hand-built MethodId becomes the declared one, modes and returns included. The
# # hand-written form stands only where no declaration resolves.
# _RESOLVE = None
#
#
# def _mid(owner=None, name="", params=(), returns=(), **kw) -> MethodId:
#     """Does:    builds the MethodId of a synthesized call, taking the DECLARED one when the
#              builder's resolver finds it.
#   When:    every hand-built call in this module: _sink_call, _equals, the _Synth body builders and
#              _rewrite_parse_calls.fix; test_translate_requests_1019 tests it directly.
#   Expects: owner: the TypeId that declares the method, or None. name: the method name. params: the
#              argument types as written here. returns: the return types as written here. kw: any
#              other MethodId field.
#    Returns: the resolver's MethodId when `_RESOLVE` is installed, `owner` is set, and the resolved
#              id has `params_declared`; otherwise a new MethodId from the arguments as given.
#     Mutates: nothing
#     Fails:   falls back to the hand-written MethodId when no resolver is installed or nothing
#              resolves.
#     Errors:  none of its own; an error inside the installed resolver propagates.
#     """
#     if _RESOLVE is not None and owner is not None:
#         declared = _RESOLVE(owner, name, tuple(params))
#         if declared is not None and declared.params_declared:
#             return declared
#     return MethodId(owner=owner, name=name, params=params, returns=returns, **kw)
#
#
# # The JSON text backend. It lives in the `Json` MODULE (the kernel holds the
# # format-neutral value model; a format is a module, I.P.b), so a type whose
# # `toJson()` is synthesized must have Json as a declared dependency.
# #
# # The TypeId is LOOKED UP in the TypeUniverse rather than hand-built: the C++
# # qualification reads `TypeId.namespace` (not `.module`), so a hand-built id
# # lowers to a bare `JsonWriter` that clang cannot see. Taking the universe's own
# # id guarantees the synthesized nodes carry exactly what build_ir would.
# def _dep_class_id(u, name: str):
#    """Does:    finds a dependency class's TypeId by name in the type universe and gives it the C++
#              namespace a qualified source reference would carry.
#     When:    _Synth.__init__, for `JsonWriter` and `JsonReader`.
#     Expects: u: the type universe. name: the bare class name.
#     Returns: the first universe TypeId whose name matches, with `namespace` set to its module when
#              it had none; None when no class has that name.
#     Mutates: nothing
#     Fails:   returns None when the universe has no such class (no Json dependency).
#     Errors:  never
#     """
#     for tid in getattr(u, "classes", {}):
#         if tid.name == name:
#             # The C++ qualifier lives on `TypeId.namespace`, and a cross-module
#             # type only acquires one when the SOURCE writes it (`Json::JsonWriter`)
#             # — the universe's own id carries `module='Json', namespace=None`.
#             # Synthesis has no source to read it from, so stamp it here, exactly as
#             # a qualified source reference would.
#             return dc.replace(tid, namespace=tid.namespace or tid.module)
#     return None
#
#
# _SERIALIZER = ResolvedType(TypeKind.INTERFACE, TypeId("Serializer", "", "ENVZN"))
# # TEMPORARY SCAFFOLDING: this synthesizer is a removal candidate. The sinks built here
# # write only the Serializer's original nine events, so each EXTENDS `_SINK_BASE`, which
# # was meant to forward the five newer ones (putInt64 / putUint64 / putFloat64 /
# # putStringBytes / putKeyBytes). The kernel `SerializerAdapter` it names has been
# # REMOVED, so `_SINK_BASE` names a class that no longer exists, and this module must not
# # be re-enabled as it stands. The drive loop calls `Reconstructor.read`.
# _SINK_BASE = TypeId("SerializerAdapter", "", "ENVZN")
# _STRING = ResolvedType(TypeKind.CLASS, TypeId("String", "", "ENVZN"))
# _NUMBER = ResolvedType(TypeKind.PRIMITIVE, TypeId("number", None, LANGUAGE_MODULE))
# _BOOLEAN = ResolvedType(TypeKind.PRIMITIVE, TypeId("boolean", None, LANGUAGE_MODULE))
#
# # The Serializer event whose payload matches a field's type: the JSON-native
# # scalars here; the type matrix covers the rest (decimal128 -> string,
# # ByteBuffer -> base64, DateTime -> RFC-3339, enum -> case name, …).
# # The integer-shaped primitives: the `*_int` kinds plus the characters, which
# # are byte-width integers whose kind is "char". DERIVED — the hand-written set
# # named `int`/`uint` (not primitives) and MISSED int128/uint128 and
# # char16/char32, so a 128-bit or wide-char field fell out of codec synthesis
# # while the `p.kind` arm below already admitted the 128s.
# _INT_PRIMS = primitives.names_of_kind(*primitives.INT_KINDS, "char")
# # was ("float32", "float64", "float", "double") — the last two are not primitives
# _FLOAT_PRIMS = primitives.names_of_kind("float")
#
#
# def _sink_call(sink: ir.IrExpr, name: str, args: tuple, params: tuple) -> ir.IrCall:
#     """Does:    builds `s->put*(…)`, a MODIFY call through the abstract Serializer.
#     When:    _Synth.serialize_body and the serialize-side builders (_put_field, _put_value,
#              _put_group, _put_enum_pair, _put_complex_pair).
#     Expects: sink: the Serializer expression. name: the event name (`putKey`, `beginObject`, …).
#              args: the argument expressions. params: their types, for the MethodId.
#     Returns: an INSTANCE IrCall on `sink` returning STATUS.
#     Mutates: nothing
#     Fails:   never
#     Errors:  none of its own; an error in the resolver `_mid` consults propagates.
#     """
#     return ir.IrCall(
#         recv=sink,
#         kind=ir.CallKind.INSTANCE,
#         callee=_mid(
#             owner=TypeId("Serializer", "", "ENVZN"), name=name, params=params, returns=(STATUS,)
#         ),
#         args=args,
#         type=STATUS,
#     )
#
#
# def _string_lit(text: str) -> ir.IrExpr:
#     """Does:    builds a String literal node.
#     When:    throughout the module, wherever a key name, a format pattern or a FAILURE message is
#              written.
#     Expects: text: the literal's text.
#     Returns: an IrStringLit typed String.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#     """
#     return ir.IrStringLit(value=text, type=_STRING)
#
#
# # ── RECONSTRUCT ────────────────────────────────────────────────────────
# # Three synthesized things, because reconstruct cannot be one method:
# #
# #   1. per-field INJECTORS on T. The sink is a SEPARATE class, so it cannot touch
# #      T's PRIVATE fields; a method ON T can (the same trust boundary the
# #      synthesized copy-ctor already uses). The developer never sees them.
# #   2. `T__Sink IMPLEMENTS Serializer` — the state machine. The reader pushes ONE
# #      flat event stream (kernel interfaces.ev:530: "a reconstruct event stream IS
# #      a serialize event stream"), so the sink routes each value to a field by the
# #      pending key, then `result()` runs RESTORE and hands over ownership.
# #   3. `NAMESPACE T__Codec { parse(String) }` — the drive loop. A namespace, not
# #      the sink, is its home, and it cannot live on T (no instance exists yet). A
# #      namespace has no instance, which is exactly right.
# #
# # Key dispatch is an `->equals()` chain: `==` on a String is E8013, and there is no
# # MATCH-on-String anywhere in the kernel. That is the shape the hand-written
# # reference (kernel_probe/serdeSinkProbe) uses, and this reproduces it.
# _BOOL = ResolvedType(TypeKind.PRIMITIVE, TypeId("boolean", None, LANGUAGE_MODULE))
# _STRING_ID = TypeId("String", "", "ENVZN")
# _INT32 = ResolvedType(TypeKind.PRIMITIVE, TypeId("int32", None, LANGUAGE_MODULE))
# _INT64 = ResolvedType(
#     TypeKind.PRIMITIVE, TypeId("int64", None, LANGUAGE_MODULE)
# )  # a FOR_RANGE counter
#
# # The type matrix. A JSON document has four scalar events, but Envzn has many
# # more scalar-ish types, so several travel ENCODED: a `ByteBuffer` is a base64
# # String, a `decimal128` its canonical text, a `DateTime` an RFC-3339 String, and
# # so on. Such a cell has a WIRE type (what the event carries) distinct from its
# # field type, plus an ENCODE (serialize) and a DECODE (reconstruct). This first
# # cell is ByteBuffer; the rest slot into the same seam (`_scalar_codec`).
# _BYTEBUFFER = ResolvedType(TypeKind.CLASS, TypeId("ByteBuffer", "", "ENVZN"))
# _BASE64_ID = TypeId("Base64Codec", "", "ENVZN")
# _DATETIME = ResolvedType(TypeKind.CLASS, TypeId("DateTime", "", "ENVZN"))
# _DATETIME_ID = TypeId("DateTime", "", "ENVZN")
# _DTF_ID = TypeId("DateTimeFactory", "", "ENVZN")  # kernel SINGLETON
# _TIMEDURATION = ResolvedType(TypeKind.CLASS, TypeId("TimeDuration", "", "ENVZN"))
# _TIMEDURATION_ID = TypeId("TimeDuration", "", "ENVZN")
# _DURATIONTEXT_ID = TypeId("DurationText", "", "ENVZN")  # kernel NAMESPACE (parse)
# # The RFC-3339 profile the DateTime cell round-trips through (I.P.i). `format`
# # writes it; `parseDateTime` reads it back — the round-trip is proven by
# # smokes/dateTimeFormatParseSmoke.
# _DT_PATTERN = "YYYY-MM-DDTHH:mm:ss.SSS"
# # decimal128 is a VALUE primitive (not a class), and it travels as its canonical
# # decimal TEXT. Encode is a registered `decimal128 INTO String` conversion; decode
# # is the compiler-assembled `String INTO decimal128` (DecimalText.parseDecimalParts
# # + the DECIMAL_PARSE_FN sentinel), fallible — a non-canonical string is a FAILURE.
# _DECIMAL = ResolvedType(TypeKind.PRIMITIVE, TypeId("decimal128", None, LANGUAGE_MODULE))
# _DECIMAL_PARTS = "DecimalText::parseDecimalParts"
# # char32 is a single Unicode code point — a one-character String on the wire.
# # Encode is the registered `char32 INTO String` (CharConverter, total). Decode has
# # no conversion (there is no `String INTO char32`), so it is synthesised inline:
# # require exactly one code point, then read it with `String[0]`. Fallible — a
# # multi- or zero-character string is a decode FAILURE.
# _CHAR32 = ResolvedType(TypeKind.PRIMITIVE, TypeId("char32", None, LANGUAGE_MODULE))
# _ENCODED_CELLS = frozenset({"ByteBuffer", "DateTime", "TimeDuration", "decimal128", "char32"})
# # EnumReflection — the kernel NAMESPACE holding the generic name<->value logic
# # over `EnumKind[]` (the IDENTITY(Enum).cases table). The synthesized enum codec
# # calls into it rather than emitting a per-enum lookup of its own.
# _ENUMREFL_ID = TypeId("EnumReflection", "", "ENVZN")
#
#
# def _sink_name(c) -> str:
#     """Does:    names the reconstruct sink class of a codec type: `<T>__Sink`.
#     When:    _Synth.sink_class and _Synth.codec_namespace.
#     Expects: c: the IrClass the sink reconstructs.
#     Returns: the name string.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#     """
#     return f"{c.id.name}__Sink"
#
#
# def _sink_id_for(tid: TypeId) -> TypeId:
#     """Does:    builds the TypeId of the sink for a type id: `<T>__Sink` in T's namespace and
#              module.
#     When:    _Synth._child_sink_id, and _Synth.group_sink_class for each member's sink.
#     Expects: tid: the TypeId of the type the sink reconstructs.
#     Returns: the new TypeId.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#     """
#     return TypeId(f"{tid.name}__Sink", tid.namespace, tid.module)
#
#
# def _child_field(f) -> str:
#     """Does:    names the parent sink's slot for the delegate that reconstructs field `f`:
#              `__child_<f>`.
#     When:    _Synth._child_slot, _open_child, _end_object and sink_class.
#     Expects: f: the field whose child sink the slot holds.
#     Returns: the slot name.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#     """
#     return f"__child_{f.name}"
#
#
# def _int(n: int) -> ir.IrExpr:
#     """Does:    builds an int32 literal.
#     When:    the sink builders, for slot numbers, depths and masks.
#     Expects: n: the value.
#     Returns: an IrIntLit typed int32.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#     """
#     return ir.IrIntLit(value=n, type=_INT32)
#
#
# def _self_int(name: str) -> ir.IrExpr:
#     """Does:    builds a read of an int32 field on the receiver, `.name`.
#    When:    the sink builders, reading the `__ck`, `__cd`, `__ak`, `__sd`, `__seen`, `__which` and
#              `__gd` counters.
#     Expects: name: the field name.
#     Returns: an IrFieldRead on IrSelf typed int32.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#     """
#     return ir.IrFieldRead(obj=ir.IrSelf(type=None), field=name, type=_INT32)
#
#
# def _self_bool(name: str) -> ir.IrExpr:
#     """Does:    builds a read of a boolean field on the receiver, `.name`.
#     When:    _strict_reject, _Synth._open_child, _Synth._result_body and _Synth.group_sink_class,
#              reading `__strict`.
#     Expects: name: the field name.
#     Returns: an IrFieldRead on IrSelf typed boolean.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#     """
#     return ir.IrFieldRead(obj=ir.IrSelf(type=None), field=name, type=_BOOL)
#
#
# def _set_int(name: str, value: ir.IrExpr) -> ir.IrStmt:
#     """Does:    builds `.name = value`, a VALUE assignment to a field of the receiver.
#     When:    the sink builders, setting their int32 counters and the `__seen` mask.
#     Expects: name: the field name. value: the expression assigned.
#     Returns: a self-rooted IrAssign of kind VALUE.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#     """
#     return ir.IrAssign(name=name, self_root=True, chain=(), value=value, kind=ir.AssignKind.VALUE)
#
#
# def _fail(msg: str) -> ir.IrStmt:
#     """Does:    builds `RETURN (FAILURE(msg))`, a sink event or result rejecting the document.
#     When:    _strict_reject.
#     Expects: msg: the failure message.
#     Returns: an IrReturn of a FAILURE status literal.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#     """
#     return ir.IrReturn(
#         value=ir.IrStatusLit(kind=ir.StatusKind.FAILURE, msg=_string_lit(msg), type=STATUS)
#     )
#
#
# def _strict_reject(msg: str) -> ir.IrStmt:
#     """Does:    builds `IF .__strict THEN RETURN (FAILURE(msg))`: under strict `parseStrict` an
#              UNKNOWN key is fatal, not skipped (serde `deny_unknown_fields`).
#     When:    _Synth._begin_object, _begin_array, _dispatch and _put_null, on the unknown-key path.
#     Expects: msg: the failure message.
#     Returns: the IrIf. Under lenient `parse` `.__strict` is FALSE and control falls through to the
#              caller's skip tail.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#     """
#     return _then(_self_bool("__strict"), (_fail(msg),))
#
#
# def _cmp(op: str, left: ir.IrExpr, right: ir.IrExpr) -> ir.IrExpr:
#     """Does:    builds a boolean binary comparison.
#     When:    the sink builders, comparing counters (`==`, `>`, `!=`).
#     Expects: op: the operator. left, right: the operands.
#     Returns: an IrBinary typed boolean.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#     """
#     return ir.IrBinary(op=op, left=left, right=right, type=_BOOL)
#
#
# def _then(cond: ir.IrExpr, body: tuple) -> ir.IrIf:
#     """Does:    builds a one-clause `IF cond THEN { body }` with no ELSE.
#     When:    the sink builders, for every guarded arm.
#     Expects: cond: the boolean condition. body: the tuple of statements.
#     Returns: the IrIf.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#     """
#     return ir.IrIf(clauses=(ir.IrClause(cond=cond, body=body),))
#
#
# def _codec_ns_name(c) -> str:
#     """Does:    names the parse namespace of a codec type: `<T>__Codec`.
#     When:    _Synth.codec_namespace.
#     Expects: c: the IrClass the namespace parses.
#     Returns: the name string.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#     """
#     return f"{c.id.name}__Codec"
#
#
# def _injector_name(f) -> str:
#     """Does:    names the per-field injector method on T: `__serde_set_<f>`.
#     When:    _Synth.injectors, which declares it, and the sink builders that call it (_dispatch,
#              _begin_array, _end_object, sink_class).
#     Expects: f: the field the injector writes.
#     Returns: the method name.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#     """
#     return f"__serde_set_{f.name}"
#
#
# def _adder_name(f) -> str:
#     """Does:    names the per-field method on T that appends one element to an Array-typed field:
#              `__serde_add_<f>`.
#     When:    _Synth.injectors and _decoding_adder, which declare it; _array_dispatch and
#              _end_object, which call it.
#     Expects: f: the Array-typed field.
#     Returns: the method name.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#     """
#     return f"__serde_add_{f.name}"
#
#
# def _equals(recv, lit: str):
#     """Does:    builds `recv->equals("lit")`, the key test of the sink's dispatch chain (`==` on a
#              String is E8013).
#     When:    the sink builders, matching the pending key or the GROUP tag against a name.
#     Expects: recv: the String expression. lit: the text to compare with.
#     Returns: an INSTANCE IrCall of `String.equals` typed boolean.
#     Mutates: nothing
#     Fails:   never
#     Errors:  none of its own; an error in the resolver `_mid` consults propagates.
#     """
#     return ir.IrCall(
#         recv=recv,
#         kind=ir.CallKind.INSTANCE,
#         callee=_mid(owner=_STRING_ID, name="equals", params=(_STRING,), returns=(_BOOL,)),
#         args=(_string_lit(lit),),
#         type=_BOOL,
#     )
#
#
# def _ok():
#     """Does:    builds `RETURN (SUCCESS)`.
#   When:    the sink builders and _Synth._assign_from_wire, ending every arm that accepts an event.
#     Expects: nothing.
#     Returns: an IrReturn of a SUCCESS status literal.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#     """
#     return ir.IrReturn(value=ir.IrStatusLit(kind=ir.StatusKind.SUCCESS, type=STATUS))
#
#
# class _Synth:
#     def __init__(self, u, by_name: dict, conv_registry: dict):
#        """Does:    sets up the synthesizer for one module: the first-party classes, the conversion
#                  registry, and the kernel and Json types the codec nodes name.
#         When:    _synthesize, once per module.
#         Expects: u: the type universe. by_name: the module's own classes, keyed by name.
#                  conv_registry: the conversion registry, {(src, tgt): {ns, fn, fallible}}
#                  (the encoded cells).
#         Returns: nothing
#        Mutates: self: u, by_name, conv, jw_id / jr_id / jw_t (None without a Json dependency), the
#                  empty `_sinkable` memo, `_mod` (the module of the first class, None when there is
#                  none), and the resolved enumkind_t, enumkind_arr_t, number_cls, complex_t and
#                  complex_cls.
#       Fails:   when a kernel type does not resolve, falls back to a hand-built ResolvedType for it
#                  (EnumKind, Array of EnumKind, the bare `number` primitive, `complex` / Complex).
#         Errors:  never; every exception from resolve_typeref is caught.
#         """
#         self.u = u
#         self.by_name = by_name  # first-party classes, by name
#         self.conv = conv_registry  # {(src,tgt): {ns,fn,fallible}} — encoded cells
#         self.jw_id = _dep_class_id(u, "JsonWriter")
#         self.jr_id = _dep_class_id(u, "JsonReader")
#         self.jw_t = ResolvedType(TypeKind.CLASS, self.jw_id) if self.jw_id is not None else None
#         self._sinkable: dict = {}
#         # The module a synthesized codec class lives in (the root's) — carried into
#         # every synthesized TypeId so the C++ qualification matches build_ir's.
#         self._mod = next((c.id.module for c in by_name.values()), None)
#         # Enum cells travel as a {"name","value"} PAIR OBJECT (rename- AND
#         # reorder-resilient). The per-enum case table is compile-time data the
#         # compiler emits (the IDENTITY(Enum).cases model); the GENERIC name<->value
#         # logic lives in the kernel `EnumReflection` namespace over `EnumKind[]`.
#         # Resolve those two kernel types the same way build_ir does.
#         try:
#             self.enumkind_t = resolve_typeref(_AstTypeRef("EnumKind"), u)
#             self.enumkind_arr_t = resolve_typeref(_AstTypeRef("EnumKind", is_array=True), u)
#         except Exception:  # noqa: BLE001
#             self.enumkind_t = ResolvedType(TypeKind.STRUCT, TypeId("EnumKind", "", "ENVZN"))
#             self.enumkind_arr_t = ResolvedType(
#                 TypeKind.CLASS, TypeId("Array", "", "ENVZN"), args=(self.enumkind_t,)
#             )
#         # The `Number` value-class type (for the widen construction). Resolve it the
#         # same way build_ir does; fall back to the bare `number` primitive.
#         try:
#             self.number_cls = resolve_typeref(_AstTypeRef("Number"), u)
#         except Exception:  # noqa: BLE001
#             self.number_cls = _NUMBER
#         # A `complex` also travels as a PAIR OBJECT `{"re","im"}` (two numbers),
#         # the same object-cell shape as an enum. `complex_t` is the primitive (the
#         # field / result type); `complex_cls` is the backing `Complex` value-class,
#         # whose `(re, imag)` ctor the reconstruct calls — exactly what the
#         # `real + coeff im` literal lowers to (lower_expr._lower_ComplexLit).
#         try:
#             self.complex_t = resolve_typeref(_AstTypeRef("complex"), u)
#             self.complex_cls = resolve_typeref(_AstTypeRef("Complex"), u)
#         except Exception:  # noqa: BLE001
#             self.complex_t = ResolvedType(
#                 TypeKind.PRIMITIVE, TypeId("complex", None, LANGUAGE_MODULE)
#             )
#             self.complex_cls = ResolvedType(TypeKind.VALUE_CLASS, TypeId("Complex", "", "ENVZN"))
#
#     # ── enum cells (a plain ENUM travels as a {"name","value"} pair) ─────
#     def _enum_info(self, t):
#         """Does:    looks up the EnumInfo for a field's type.
#         When:    _pair_enum.
#         Expects: t: the field's ResolvedType, or None.
#         Returns: the universe's EnumInfo for `t.decl.name`; None when `t` or its decl is None, or
#                  the name is no enum.
#         Mutates: nothing
#         Fails:   returns None for anything that is not an enum.
#         Errors:  never
#         """
#         if t is None or t.decl is None:
#             return None
#         return self.u.enum_of(t.decl.name)
#
#     def _pair_enum(self, t):
#        """Does:    tests whether a field is a plain ENUM, an OBJECT-shape value cell reconstructed
#                  through a pair child sink.
#         When:    _pair_child, _put_field, and _synthesize when it builds the pair sinks.
#         Expects: t: the field's ResolvedType, or None.
#         Returns: the EnumInfo when `t` has kind ENUM; None otherwise. The kind guard keeps a class
#                  that merely shares an enum's name out.
#         Mutates: nothing
#         Fails:   returns None for anything that is not an ENUM.
#         Errors:  never
#         """
#         if t is None or t.kind is not TypeKind.ENUM:
#             return None
#         return self._enum_info(t)
#
#     def _enum_type(self, t):
#         """Does:    builds the canonical ENUM ResolvedType for a field type: kind ENUM, the
#                  module-qualified id.
#         When:    _pair_sink_id, _child_result_t and pair_sink_class.
#         Expects: t: an enum-typed ResolvedType whose decl is set.
#         Returns: the ResolvedType.
#         Mutates: nothing
#         Fails:   never
#         Errors:  AttributeError when `t.decl` is None: a compiler bug, never a user error.
#         """
#         tid = self.u.type_id(t.decl.name)
#         return ResolvedType(TypeKind.ENUM, tid)
#
#     def _pair_sink_id(self, t) -> TypeId:
#        """Does:    names the small per-type reconstruct sink of a pair cell: `<Enum>__PairSink` or
#                  `Complex__PairSink`.
#         When:    _child_sink_id, pair_sink_class, complex_pair_sink_class, and _synthesize when it
#                  keys the pair sinks.
#         Expects: t: an enum- or complex-typed ResolvedType.
#       Returns: the TypeId. For an enum it is in the enum's own namespace and module; for `complex`
#                  it is in the module being compiled (`self._mod`), never ENVZN.
#         Mutates: nothing
#         Fails:   never
#         Errors:  AttributeError when `t` is neither: a compiler bug, never a user error.
#
#         Synthesized INTO the module being compiled: for a first-party enum that is the enum's own
#         module; for the kernel `complex` it must NOT land in ENVZN, so `self._mod` is the correct
#         home either way.
#         """
#         if self._complex_child(t):
#             return TypeId("Complex__PairSink", "", self._mod)
#         tid = self._enum_type(t).decl
#         return TypeId(f"{tid.name}__PairSink", tid.namespace, tid.module)
#
#     def _enum_cases_lit(self, t, info) -> ir.IrExpr:
#        """Does:    builds the compile-time case table `[ EnumKind("LOW", 5), EnumKind("HIGH", 40),
#                  … ]`, the IDENTITY(Enum).cases value built directly.
#         When:    _put_enum_pair and pair_sink_class, as the table argument to EnumReflection.
#         Expects: t: the enum type (unused). info: its EnumInfo.
#         Returns: an IrArrayLit typed Array of EnumKind. Each case carries its ACTUAL ordinal
#                  (`EnumInfo.values`, dev-assignable and possibly non-sequential), matching
#                  `static_cast<int32_t>(case)`; when `values` and `cases` differ in length the
#                  ordinals fall back to 1..n.
#         Mutates: nothing
#         Fails:   never
#         Errors:  AssertionError when EnumKind did not resolve to a declaration: a compiler bug,
#                  never a user error.
#         """
#         ek = self.enumkind_t
#         assert ek.decl is not None  # a resolved struct type
#         vals = (
#             info.values
#             if len(info.values) == len(info.cases)
#             else tuple(range(1, len(info.cases) + 1))
#         )
#         elems = tuple(
#             ir.IrCreate(
#                 cls=ek.decl,
#                 type_args=(),
#                 args=(_string_lit(nm), ir.IrIntLit(value=val, type=_INT32)),
#                 type=ek,
#             )
#             for nm, val in zip(info.cases, vals)
#         )
#         return ir.IrArrayLit(elements=elems, type=self.enumkind_arr_t)
#
#     def _enum_ord(self, read: ir.IrExpr) -> ir.IrExpr:
#        """Does:    builds `static_cast<int32_t>(v)`, an enum value's ordinal (a C++20 `enum class`
#                  does not widen to int implicitly).
#         When:    _put_enum_pair.
#         Expects: read: the enum-valued expression.
#         Returns: an IrPrimCast to int32.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         return ir.IrPrimCast(value=read, type=_INT32)
#
#     # ── narrow numerics (a concrete int/float travels as a JSON number) ───
#     def _is_narrow_numeric(self, t) -> bool:
#         """Does:    tests whether a type is a concrete numeric other than `number`: one that
#                  serializes by WIDENING into `number` and reconstructs through the registered
#                  `number` -> T conversion.
#         When:    _put_field, _put_value, _wire_type, _decode_call and injectors.
#         Expects: t: a ResolvedType.
#         Returns: True when `t` takes the putNumber event, is not `number` itself, and the registry
#                  holds a (`number`, T) conversion; False otherwise.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#
#         Gated on the conversion existing in the registry, which scopes the cell to exactly the
#         fixable types (int8..int64, uint8..uint64, float32). char8 and byte have no `number AS T`
#         and stay out. The old note said float64 stays out too, but _decode_call honours a TOTAL
#         `number INTO float64`: whether float64 is in depends only on the registry.
#         """
#         nm = t.decl.name if t.decl is not None else ""
#         return bool(
#             self._event_for(t) == "putNumber" and nm != "number" and ("number", nm) in self.conv
#         )
#
#     def _widen_number(self, read: ir.IrExpr, t) -> ir.IrExpr:
#         """Does:    builds `Number(static_cast<int64_t|uint64_t|double>(read))`, the exact-typed
#                  widen build_ir uses (`_Builder._widen_into_number`), so the Number constructor is
#                  chosen unambiguously.
#        When:    _put_value and _put_enum_pair on the serialize side, and complex_pair_sink_class's
#                  `_zero`.
#         Expects: read: the numeric expression. t: its type.
#        Returns: an IrCreate of Number around an IrPrimCast: to uint64 for uint64; to int64 for the
#                  integer kinds and the byte-width `char` kinds; to float64 for a float. `read`
#                  itself when `t` is no primitive or another kind.
#         Mutates: nothing
#         Fails:   returns `read` unchanged when `t` has no widening.
#         Errors:  never
#
#         A bare `int -> Number` is ambiguous in C++; the cast pins the int64 constructor, so even
#         `char8_t -> Number` is not left ambiguous.
#         """
#         nm = t.decl.name if t.decl is not None else ""
#         p = primitives.get(nm)
#         if p is None:
#             return read
#         if nm == "uint64":
#             scalar = "uint64"
#         elif nm in _INT_PRIMS or p.kind in ("signed_int", "unsigned_int"):
#             # int8..int64 / uint8..uint32 / and the byte-width integers char8, byte
#             # (kind "char", not "*_int") all fit int64 — the cast pins the
#             # int64 Number ctor so `char8_t -> Number` is not left ambiguous.
#             scalar = "int64"
#         elif p.kind == "float":
#             scalar = "float64"
#         else:
#             return read
#         cast = ir.IrPrimCast(
#           value=read, type=ResolvedType(TypeKind.PRIMITIVE, TypeId(scalar, None, LANGUAGE_MODULE))
#         )
#         ncls = self.number_cls.decl or TypeId("Number", "", "ENVZN")
#         return ir.IrCreate(cls=ncls, type_args=(), args=(cast,), type=self.number_cls)
#
#     # ── the type graph ────────────────────────────────────────────────
#     #
#     # Three field shapes, and the whole type graph turns on telling them apart:
#     #
#     #   scalar          one event            `putString(.name)`
#     #   nested object   a whole sub-document recurse / delegate to a child sink
#     #   Array[E]        a whole sub-array    loop / accumulate between begin+endArray
#     #
#     # An Array of objects is both of the last two at once — each element opens a
#     # child sink, and the sealed element is APPENDED rather than assigned.
#     def array_elem(self, t):
#         """Does:    reads the element type of an `Array[E]` field.
#         When:    the shape tests and builders throughout _Synth (child_class, array_fields,
#                  is_sinkable, _put_field, injectors, sink_class, …).
#         Expects: t: a ResolvedType, never None.
#         Returns: `E` for an `Array[E]` with one type argument, or for a template instance
#                  (`ENVZN:Array[int32]`) whose argument is in its name and resolves; None
#                  otherwise. A native `E[]` is a different, fixed-length shape that synthesis
#                  declines for now.
#         Mutates: nothing
#         Fails:   returns None for a non-Array, and when an instance's argument fails to resolve.
#         Errors:  never; an exception from resolve_typeref is caught.
#         """
#         if (
#             t.kind is TypeKind.CLASS
#             and t.decl is not None
#             and t.decl.name == "Array"
#             and len(t.args) == 1
#         ):
#             return t.args[0]
#         # A template INSTANCE (`ENVZN:Array[int32]`) carries no args — they are
#         # in its name, and its declaration keeps them as `template_args`.
#         if (
#             t.kind is TypeKind.CLASS
#             and t.decl is not None
#             and not t.args
#             and shape_queries.template_name_of(t.decl.name) == "Array"
#         ):
#             targs = shape_queries.template_args_of(t.decl.name)
#             if len(targs) == 1:
#                 try:
#                     return resolve_typeref(targs[0], self.u)
#                 except Exception:  # noqa: BLE001
#                     return None
#         return None
#
#     def nested_class(self, t) -> ir.IrClass | None:
#         """Does:    finds the first-party CLASS a field of type `t` nests directly.
#         When:    child_class, _put_value, is_sinkable, injectors and sink_class.
#         Expects: t: a ResolvedType.
#         Returns: the IrClass of that name in this module; None for a scalar (String included), a
#                  non-CLASS kind, or a class this module does not declare.
#         Mutates: nothing
#         Fails:   returns None for everything that is not a first-party class.
#         Errors:  never
#         """
#         if self._event_for(t) is not None:
#             return None  # a scalar — String included
#         if t.kind is not TypeKind.CLASS or t.decl is None:
#             return None
#         return self.by_name.get(t.decl.name)
#
#     def child_class(self, t) -> ir.IrClass | None:
#         """Does:    finds the class a field of type `t` needs a CHILD SINK for: the nested type
#                  itself, or an Array's element type.
#         When:    _is_child_field, _child_slot, _child_sink_id, _child_result_t, _open_child,
#                  _begin_object, reachable and _post_order.
#         Expects: t: a ResolvedType.
#         Returns: the first-party IrClass, or None.
#         Mutates: nothing
#         Fails:   returns None when neither `t` nor its element is a first-party class.
#         Errors:  never
#         """
#         e = self.array_elem(t)
#         return self.nested_class(e if e is not None else t)
#
#     # An OBJECT-shape value cell (a plain enum today) reconstructs through a child
#     # sink too — the SAME begin/endObject delegation as a nested class, but its
#     # `result()` yields a VALUE (the enum), not an owned object, so it is
#     # value-COPIED into the field rather than moved. `_child_*` funnel the two
#     # cases so the delegation machinery stays type-agnostic.
#     def _complex_child(self, t) -> bool:
#         """Does:    tests whether `t` is the `complex` primitive, an object-shape value cell
#                  (`{re,im}`).
#         When:    _pair_child and _pair_sink_id.
#         Expects: t: a ResolvedType, or None.
#         Returns: True for the `complex` primitive; False otherwise, None included.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         return bool(
#             t is not None
#             and t.kind is TypeKind.PRIMITIVE
#             and t.decl is not None
#             and t.decl.name == "complex"
#         )
#
#     # ── GROUP cells (externally-tagged closed polymorphism) ──────────────
#     def _group_child(self, t):
#         """Does:    tests whether `t` is a GROUP within the v1 scope: every member a first-party
#                  class.
#         When:    _put_field, _is_child_field, _child_sink_id, _child_result_t, _open_child,
#                  injectors, is_sinkable, reachable, _post_order and _synthesize.
#         Expects: t: a ResolvedType, or None.
#         Returns: the GroupInfo when every member is a class this module declares; None for a
#                  non-GROUP, a group with no members, or one with a non-first-party or primitive
#                  member (which defers the whole group).
#         Mutates: nothing
#         Fails:   returns None for anything outside the v1 scope.
#         Errors:  never
#
#         A GROUP field travels as an externally-tagged one-key object `{"Member": {…}}` and
#         reconstructs through a per-group sink that dispatches on the tag.
#         """
#         if t is None or t.kind is not TypeKind.GROUP or t.decl is None:
#             return None
#         info = self.u.group_of(t.decl.name)
#         if info is None or not info.members:
#             return None
#         for m in info.members:
#             if m.name not in self.by_name:
#                 return None  # a non-first-party / primitive member
#         return info
#
#     def _group_members(self, t):
#         """Does:    lists a GROUP's members as `[(name, member CLASS ResolvedType), …]` in
#                  declaration order.
#         When:    _put_group and group_sink_class.
#         Expects: t: a GROUP type that _group_child accepted.
#         Returns: the list.
#         Mutates: nothing
#         Fails:   never
#         Errors:  AttributeError when `t` names no GROUP: a compiler bug, never a user error.
#         """
#         info = self.u.group_of(t.decl.name)
#         return [(m.name, ResolvedType(TypeKind.CLASS, m)) for m in info.members]
#
#     def _group_sink_id(self, t) -> TypeId:
#        """Does:    names the tag-dispatching reconstruct sink of a GROUP: `<Group>__GroupSink`, in
#                  the module being compiled.
#         When:    _child_sink_id, group_sink_class, and _synthesize when it keys the group sinks.
#         Expects: t: a GROUP type.
#         Returns: the TypeId.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         return TypeId(f"{t.decl.name}__GroupSink", "", self._mod)
#
#     def _pair_child(self, t):
#         """Does:    classifies the object-shape value cell a field of type `t` is.
#         When:    _is_child_field, _child_sink_id, _child_result_t, _child_moved, _put_field,
#                  is_sinkable and _synthesize.
#         Expects: t: a ResolvedType, or None.
#         Returns: "enum" or "complex", each reconstructed through a per-type PAIR child sink (both
#                  capture two scalar keys and build the value in `result()`); None otherwise.
#         Mutates: nothing
#         Fails:   returns None for anything that is not a pair cell.
#         Errors:  never
#         """
#         if self._pair_enum(t) is not None:
#             return "enum"
#         if self._complex_child(t):
#             return "complex"
#         return None
#
#     def _is_child_field(self, f) -> bool:
#         """Does:    tests whether a field reconstructs through a child sink: a nested class (or an
#                  Array of one), a pair cell, or a GROUP.
#         When:    child_fields.
#         Expects: f: an IrField.
#         Returns: True or False.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         return (
#             self.child_class(f.type) is not None
#             or self._pair_child(f.type) is not None
#             or self._group_child(f.type) is not None
#         )
#
#     def _child_sink_id(self, f) -> TypeId:
#         """Does:    picks the TypeId of the child sink a field delegates to.
#         When:    _child_slot.
#         Expects: f: a field _is_child_field accepted.
#         Returns: the pair sink's id for a pair cell, the group sink's for a GROUP, else
#                  `<Child>__Sink` for the nested class.
#         Mutates: nothing
#         Fails:   never
#         Errors:  AssertionError when `f` is no child field: a compiler bug, never a user error.
#         """
#         if self._pair_child(f.type) is not None:
#             return self._pair_sink_id(f.type)
#         if self._group_child(f.type) is not None:
#             return self._group_sink_id(f.type)
#         child = self.child_class(f.type)
#         assert child is not None  # not a pair/group child → a class child
#         return _sink_id_for(child.id)
#
#     def _child_result_t(self, f):
#         """Does:    names the type the child sink's `result()` yields for a field.
#         When:    _end_object, building the seal of each child.
#         Expects: f: a field _is_child_field accepted.
#         Returns: the ENUM type or `complex` for a pair child, the GROUP itself for a group child,
#                  else the nested CLASS.
#         Mutates: nothing
#         Fails:   never
#         Errors:  AttributeError when `f` is no child field: a compiler bug, never a user error.
#         """
#         kind = self._pair_child(f.type)
#         if kind == "enum":
#             return self._enum_type(f.type)
#         if kind == "complex":
#             return self.complex_t
#         if self._group_child(f.type) is not None:
#             return f.type  # the group value (the variant)
#         return ResolvedType(TypeKind.CLASS, self.child_class(f.type).id)
#
#     def _child_moved(self, f) -> bool:
#        """Does:    tests whether a child sink's result is MOVED into its field rather than COPIED.
#         When:    _end_object.
#         Expects: f: a child field.
#        Returns: True for a nested object or a GROUP; False for a pair-child value (enum, complex),
#                  which is copied.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         return self._pair_child(f.type) is None
#
#     def child_fields(self, c: ir.IrClass) -> list:
#         """Does:    lists a class's codec fields that reconstruct through a child sink.
#         When:    sink_class, _forward, _begin_object, _end_object, reachable and _post_order.
#         Expects: c: the IrClass.
#         Returns: the fields, in declaration order; empty when there are none.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         return [f for f in self._codec_fields(c) if self._is_child_field(f)]
#
#     def array_fields(self, c: ir.IrClass) -> list:
#         """Does:    lists a class's codec fields that are `Array[E]`.
#         When:    sink_class, _begin_object, _begin_array, _end_array and _array_dispatch.
#         Expects: c: the IrClass.
#         Returns: the fields, in declaration order; empty when there are none.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         return [f for f in self._codec_fields(c) if self.array_elem(f.type) is not None]
#
#     def index_of(self, c: ir.IrClass, f) -> int:
#         """Does:    gives a field its 1-based slot number among the class's codec fields.
#         When:    the sink builders (_forward, _open_child, _mark_seen, _begin_object, _end_object,
#                  _begin_array, _array_dispatch).
#         Expects: c: the IrClass. f: one of its codec fields.
#         Returns: the slot number.
#         Mutates: nothing
#         Fails:   never
#         Errors:  ValueError when `f` is not a codec field of `c`: a compiler bug, never a user
#                  error.
#
#         `__ck`/`__ak` both carry one of these, so a field that is BOTH an array and an
#         object-element (Array[Person]) is the same slot in each — no second numbering to keep in
#         step.
#         """
#         return self._codec_fields(c).index(f) + 1
#
#     # ── strict (`parseStrict`): missing-field detection ──────────────────
#     # A `__seen` int32 bitmask records which fields' keys arrived. `parseStrict`
#     # requires EVERY declared field (serde treats a missing required field as an
#     # error); `parse` never reads the mask. The mask holds bits 0..30 (int32 sign
#     # bit excluded), so a type with >31 codec fields opts out of missing-detection
#     # — no real serde type is near that, and it is logged, never silent.
#     def _seen_tracked(self, c) -> bool:
#         """Does:    tests whether a class's sink records which keys arrived in its `__seen` mask.
#         When:    _open_child, _begin_array, _dispatch, _put_null and _result_body.
#         Expects: c: the IrClass.
#         Returns: True for 1 to 31 codec fields; False for none or more than 31 (the int32 mask's
#                  sign bit is excluded).
#         Mutates: nothing
#         Fails:   returns False for a type too wide for the mask, which then opts out of
#                  missing-field detection.
#         Errors:  never
#         """
#         return 0 < len(self._codec_fields(c)) <= 31
#
#     def _seen_full_mask(self, c) -> int:
#         """Does:    computes the `__seen` value that means every codec field's key arrived.
#         When:    _result_body.
#         Expects: c: the IrClass.
#         Returns: `(1 << n) - 1` for n codec fields.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         return (1 << len(self._codec_fields(c))) - 1
#
#     def _mark_seen(self, c, f) -> ir.IrStmt:
#         """Does:    builds `.__seen = .__seen BOR (1 << slot)`, recording that a field's key was
#                  recognised.
#         When:    _open_child, _begin_array, _dispatch and _put_null, where each field's key is
#                  matched.
#         Expects: c: the IrClass. f: the field.
#         Returns: the IrAssign. It is idempotent, so a duplicate key is harmless.
#         Mutates: nothing
#         Fails:   never
#         Errors:  none of its own; ValueError from index_of propagates.
#         """
#         bit = 1 << (self.index_of(c, f) - 1)
#         return _set_int(
#            "__seen", ir.IrBinary(op="BOR", left=_self_int("__seen"), right=_int(bit), type=_INT32)
#         )
#
#     def is_sinkable(self, c: ir.IrClass) -> bool:
#         """Does:    tests whether synthesis can reconstruct a class: every codec field a scalar it
#                  can emit, a pair cell, an all-class GROUP whose members are sinkable, a sinkable
#                  nested class, or an Array of any of these.
#         When:    _synthesize (choosing the parse roots), sink_class, and itself recursively.
#         Expects: c: the IrClass.
#         Returns: True or False.
#         Mutates: self._sinkable, the memo keyed by class name.
#         Fails:   returns False for a shape synthesis cannot express yet.
#         Errors:  never
#
#         Memoized — and a cycle answers True on the way down, so a self-referential type graph
#         terminates (I.P.e).
#         """
#         hit = self._sinkable.get(c.id.name)
#         if hit is not None:
#             return hit
#         self._sinkable[c.id.name] = True  # cycle: assume, then confirm
#         ok = True
#         for f in self._codec_fields(c):
#             t = f.type
#             e = self.array_elem(t)
#             if e is not None:
#                 t = e  # an Array is as serializable as its element
#             if self._event_for(t) is not None:
#                 continue
#             if self._pair_child(t) is not None:
#                 continue  # an object-shape value cell (enum)
#             ginfo = self._group_child(t)
#             if ginfo is not None:
#                 # a GROUP is sinkable iff every member class is (v1: all-class groups)
#                 grp_ok = True
#                 for m in ginfo.members:
#                     mc = self.by_name.get(m.name)
#                     if mc is None or not self.is_sinkable(mc):
#                         grp_ok = False
#                         break
#                 if grp_ok:
#                     continue
#                 ok = False
#                 break
#             child = self.nested_class(t)
#             if child is None or not self.is_sinkable(child):
#                 ok = False
#                 break
#         self._sinkable[c.id.name] = ok
#         return ok
#
#     def reachable(self, seeds) -> set:
#        """Does:    collects `seeds` plus every first-party class reachable through a nested field,
#                  an Array's element or a GROUP member: the types whose codec must exist for the
#                  seeds' codecs to compile.
#         When:    _synthesize, on the types a serialize or toJson call names.
#         Expects: seeds: class names.
#         Returns: the set of class names; a seed this module does not declare is left out.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         out: set = set()
#         stack = [self.by_name[n] for n in seeds if n in self.by_name]
#         while stack:
#             c = stack.pop()
#             if c.id.name in out:
#                 continue
#             out.add(c.id.name)
#             for f in self.child_fields(c):
#                 child = self.child_class(f.type)
#                 if child is not None:  # a pair-child (enum) is not a class
#                     stack.append(child)
#                 ginfo = self._group_child(f.type)
#                 if ginfo is not None:  # a GROUP reaches each member class
#                     for m in ginfo.members:
#                         mc = self.by_name.get(m.name)
#                         if mc is not None:
#                             stack.append(mc)
#         return out
#
#     # ── the serialize body ───────────────────────────────────────────────────
#     def _put_value(self, val: ir.IrExpr, t, sink: ir.IrExpr):
#         """Does:    builds the serialize event that writes ONE value of type `t`.
#         When:    _put_field, and _encoded_value_elem_body for each element.
#         Expects: val: the value expression. t: its type. sink: the Serializer expression.
#         Returns: a putString call for a String or an encoded cell (via _encode), putBool for a
#                  boolean, putNumber for a numeric (widened first when narrow), and a call to the
#                  nested class's own `serialize(sink)` for a first-party class; None otherwise.
#         Mutates: nothing
#         Fails:   returns None when synthesis cannot express the type yet (the type matrix
#                  does not cover it).
#         Errors:  never
#         """
#         nm = t.decl.name if t.decl is not None else ""
#
#         if t.kind is TypeKind.CLASS and nm == "String":
#             return _sink_call(sink, "putString", (val,), (_STRING,))
#         if self._is_encoded(t):
#             # An encoded cell travels as a String; encode(val) produces it
#             # (base64 for ByteBuffer, RFC-3339 text for DateTime, …).
#             return _sink_call(sink, "putString", (self._encode(t, val),), (_STRING,))
#         if t.kind is TypeKind.PRIMITIVE and nm == "boolean":
#             return _sink_call(sink, "putBool", (val,), (_BOOLEAN,))
#         if t.kind is TypeKind.PRIMITIVE and (
#             nm == "number" or nm in _INT_PRIMS or nm in _FLOAT_PRIMS
#         ):
#             # Every numeric is one JSON number event. A `number` field goes straight
#             # in; a concrete int/float is WIDENED into `number` first (a bare
#             # `int -> Number` is ambiguous — _widen_number pins the ctor).
#             payload = self._widen_number(val, t) if self._is_narrow_numeric(t) else val
#             return _sink_call(sink, "putNumber", (payload,), (_NUMBER,))
#
#         # A nested object is a whole sub-document: RECURSE into the child's own
#         # synthesized `serialize`, which writes its own beginObject/…/endObject
#         # into the same sink.
#         child = self.nested_class(t)
#         if child is not None:
#             return ir.IrCall(
#                 recv=val,
#                 kind=ir.CallKind.INSTANCE,
#                 callee=_mid(
#                     owner=child.id, name="serialize", params=(_SERIALIZER,), returns=(STATUS,)
#                 ),
#                 args=(sink,),
#                 type=STATUS,
#             )
#         return None
#
#     def _put_field(self, f: ir.IrField, sink: ir.IrExpr) -> list | None:
#         """Does:    builds the statements that write one FIELD: its key, then its value.
#         When:    serialize_body, once per codec field.
#         Expects: f: the IrField. sink: the Serializer expression.
#       Returns: the statement list: putKey then the value event; for an Array, beginArray, an index
#                  loop over the elements, endArray (an encoded or narrow numeric primitive element
#                  walks through _encoded_value_elem_body instead); for a pair cell or GROUP, its
#                  object. None when any part cannot be expressed.
#         Mutates: nothing
#         Fails:   returns None for a shape synthesis cannot emit yet.
#         Errors:  never
#
#         A String or ByteBuffer element is CLONED per element (serialize only). KNOWN COST: the
#         String family keeps the owning-handle param ABI, so `arr[i]`,
#         a borrow, cannot pass to `putString` / `Base64Codec.toBase64`. It disappears the day
#         String-family params also become borrow pointers.
#         """
#         t = f.type
#         read = ir.IrFieldRead(obj=ir.IrSelf(type=None), field=f.name, type=t)
#         key = ir.IrExprStmt(expr=_sink_call(sink, "putKey", (_string_lit(f.name),), (_STRING,)))
#
#         # An Array is a whole sub-array: beginArray, one element event per
#         # element, endArray.
#         elem = self.array_elem(t)
#         if elem is not None:
#             # An ENCODED VALUE element (decimal128) cannot be read through the
#             # subscript into a free-function conversion — a value-array element fed
#             # to `INTO` needs materialising to a plain local first (the subscript
#             # pipe would mis-emit).
#             # So walk it by index (`_encoded_value_elem_body`: the subscript pipe
#             # borrows the element), materialise a value, then encode.
#             if (
#                 self._is_encoded(elem) or self._is_narrow_numeric(elem)
#             ) and elem.kind is TypeKind.PRIMITIVE:
#                 loop_body = self._encoded_value_elem_body(read, elem, sink)
#                 if loop_body is None:
#                     return None
#                 return [
#                     key,
#                     ir.IrExprStmt(expr=_sink_call(sink, "beginArray", (), ())),
#                     loop_body,
#                     ir.IrExprStmt(expr=_sink_call(sink, "endArray", (), ())),
#                 ]
#             i = ir.IrVarRef(name="_i", binding=ir.Binding.LOCAL, type=_INT32)
#             at: ir.IrExpr = ir.IrIndex(
#                 obj=read, index=i, container=ir.ContainerKind.OP_INDEX, type=elem
#             )
#             if (
#                 elem.kind is TypeKind.CLASS
#                 and elem.decl is not None
#                 and elem.decl.name in ("String", "ByteBuffer")
#             ):
#                 # KNOWN COST. A general borrowed class param is a base pointer, so
#                 # an object element passes straight through. But the String FAMILY
#                 # (String, ByteBuffer) keeps the owning-handle param ABI, so the
#                 # element sink (`putString`) and the ByteBuffer encoder
#                 # (`Base64Codec.toBase64`) still take `const _ev_unique<T>&` — and
#                 # `arr[i]` yields a `T&` borrow, which cannot convert to it. So the
#                 # codec CLONES the element: one clone per element, serialize only.
#                 # It disappears the day String-family params also become borrow
#                 # pointers.
#                 at = ir.IrCall(
#                     recv=at,
#                     kind=ir.CallKind.INSTANCE,
#                     callee=_mid(owner=elem.decl, name="clone", params=(), returns=(elem,)),
#                     args=(),
#                     type=elem,
#                 )
#             item = self._put_value(at, elem, sink)
#             if item is None:
#                 return None
#             return [
#                 key,
#                 ir.IrExprStmt(expr=_sink_call(sink, "beginArray", (), ())),
#                 ir.IrLoop(
#                     form=ir.LoopForm.FOR_RANGE,
#                     var="_i",
#                     counter_type=_INT64,
#                     from_expr=ir.IrIntLit(value=0, type=_INT64),
#                     to_expr=ir.IrCall(
#                         recv=read,
#                         kind=ir.CallKind.INSTANCE,
#                         callee=_mid(owner=t.decl, name="size", params=(), returns=(_INT32,)),
#                         args=(),
#                         type=_INT32,
#                     ),
#                     exclusive=True,
#                     body=(ir.IrExprStmt(expr=item),),
#                 ),
#                 ir.IrExprStmt(expr=_sink_call(sink, "endArray", (), ())),
#             ]
#
#         pc = self._pair_child(t)
#         if pc == "enum":
#             return self._put_enum_pair(f, t, self._pair_enum(t), sink, key)
#         if pc == "complex":
#             return self._put_complex_pair(f, t, sink, key)
#
#         ginfo = self._group_child(t)
#         if ginfo is not None:
#             return self._put_group(f, t, ginfo, sink, key)
#
#         val = self._put_value(read, t, sink)
#         if val is None:
#             return None
#         return [key, ir.IrExprStmt(expr=val)]
#
#     def _put_group(self, f, t, info, sink, key) -> list:
#         """Does:    serializes a GROUP value as an externally-tagged one-key object:
#                  `{"<ActiveMember>": <the member's own object>}`.
#         When:    _put_field, for a GROUP field.
#       Expects: f: the field. t: its GROUP type. info: its GroupInfo (unused). sink: the Serializer
#                  expression. key: the field's putKey statement.
#         Returns: the statements: the key, beginObject, a MATCH over the variant, endObject.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#
#         A `MATCH` over the variant (subject_kind=GROUP → a `get_if<Ti>` chain) fires exactly the
#         active member's arm; that arm writes its type name as the key and delegates to the
#         member's own synthesized `serialize`.
#         """
#         read = ir.IrFieldRead(obj=ir.IrSelf(type=None), field=f.name, type=t)
#         arms = []
#         for name, m_t in self._group_members(t):
#             arms.append(
#                 ir.IrMatchArm(
#                     bind_type=m_t,
#                     bind_name="_gm",
#                     body=(
#                         ir.IrExprStmt(
#                             expr=_sink_call(sink, "putKey", (_string_lit(name),), (_STRING,))
#                         ),
#                         ir.IrExprStmt(
#                             expr=ir.IrCall(
#                                 kind=ir.CallKind.INSTANCE,
#                                 recv=ir.IrVarRef(name="_gm", binding=ir.Binding.LOCAL, type=m_t),
#                                 callee=_mid(
#                                     owner=m_t.decl,
#                                     name="serialize",
#                                     params=(_SERIALIZER,),
#                                     returns=(STATUS,),
#                                 ),
#                                 args=(sink,),
#                                 type=STATUS,
#                             )
#                         ),
#                     ),
#                 )
#             )
#         return [
#             key,
#             ir.IrExprStmt(expr=_sink_call(sink, "beginObject", (), ())),
#             ir.IrMatch(subject=read, subject_kind=ir.MatchSubject.GROUP, arms=tuple(arms)),
#             ir.IrExprStmt(expr=_sink_call(sink, "endObject", (), ())),
#         ]
#
#     def _put_enum_pair(self, f, t, info, sink, key) -> list:
#         """Does:    serializes a plain enum as `{"name":"HIGH","value":2}`.
#         When:    _put_field, for an enum field.
#         Expects: f: the field. t: its enum type. info: its EnumInfo. sink: the Serializer
#                  expression. key: the field's putKey statement.
#        Returns: the statements: an `__eord_<f>` int32 local holding the ordinal, the key, then the
#                  two-key object.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#
#         The pair survives a case RENAME (the value maps back) and a REORDER (the name maps
#         back). `name` comes from the kernel `EnumReflection.name(cases, ordinal)`; `value` is the
#         ordinal itself (`static_cast<int32_t>(v)`).
#         """
#         read = ir.IrFieldRead(obj=ir.IrSelf(type=None), field=f.name, type=t)
#         ord_name = f"__eord_{f.name}"
#         ord_ref = ir.IrVarRef(name=ord_name, binding=ir.Binding.LOCAL, type=_INT32)
#         name_call = ir.IrCall(
#             recv=None,
#             kind=ir.CallKind.QUALIFIED,
#             callee=_mid(
#                 owner=_ENUMREFL_ID,
#                 name="name",
#                 params=(self.enumkind_arr_t, _INT32),
#                 returns=(_STRING,),
#             ),
#             args=(self._enum_cases_lit(t, info), ord_ref),
#             type=_STRING,
#         )
#         return [
#             ir.IrLet(
#                 name=ord_name, type=_INT32, kind=ir.AssignKind.VALUE, init=self._enum_ord(read)
#             ),
#             key,
#             ir.IrExprStmt(expr=_sink_call(sink, "beginObject", (), ())),
#             ir.IrExprStmt(expr=_sink_call(sink, "putKey", (_string_lit("name"),), (_STRING,))),
#             ir.IrExprStmt(expr=_sink_call(sink, "putString", (name_call,), (_STRING,))),
#             ir.IrExprStmt(expr=_sink_call(sink, "putKey", (_string_lit("value"),), (_STRING,))),
#             ir.IrExprStmt(
#                 expr=_sink_call(
#                     sink, "putNumber", (self._widen_number(ord_ref, _INT32),), (_NUMBER,)
#                 )
#             ),
#             ir.IrExprStmt(expr=_sink_call(sink, "endObject", (), ())),
#         ]
#
#     def _put_complex_pair(self, f, t, sink, key) -> list:
#         """Does:    serializes a `complex` as `{"re":<number>,"im":<number>}`.
#         When:    _put_field, for a complex field.
#       Expects: f: the field. t: its type. sink: the Serializer expression. key: the field's putKey
#                  statement.
#         Returns: the statements: the key, beginObject, the two keyed putNumber events, endObject.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#
#         The two components are read through the public `real()` / `imaginary()` accessors, each
#         already a `number`, so they go straight into `putNumber`.
#         """
#         read = ir.IrFieldRead(obj=ir.IrSelf(type=None), field=f.name, type=t)
#         cdecl = self.complex_cls.decl
#
#         def _part(method: str) -> ir.IrExpr:
#             """Does:    builds a call of one complex accessor on the field.
#             When:    _put_complex_pair, for `real` and `imaginary`.
#             Expects: method: the accessor name.
#             Returns: an INSTANCE IrCall typed number.
#             Mutates: nothing
#             Fails:   never
#             Errors:  never
#             """
#             return ir.IrCall(
#                 recv=read,
#                 kind=ir.CallKind.INSTANCE,
#                 callee=_mid(owner=cdecl, name=method, params=(), returns=(_NUMBER,)),
#                 args=(),
#                 type=_NUMBER,
#             )
#
#         return [
#             key,
#             ir.IrExprStmt(expr=_sink_call(sink, "beginObject", (), ())),
#             ir.IrExprStmt(expr=_sink_call(sink, "putKey", (_string_lit("re"),), (_STRING,))),
#             ir.IrExprStmt(expr=_sink_call(sink, "putNumber", (_part("real"),), (_NUMBER,))),
#             ir.IrExprStmt(expr=_sink_call(sink, "putKey", (_string_lit("im"),), (_STRING,))),
#             ir.IrExprStmt(expr=_sink_call(sink, "putNumber", (_part("imaginary"),), (_NUMBER,))),
#             ir.IrExprStmt(expr=_sink_call(sink, "endObject", (), ())),
#         ]
#
#     def _encoded_value_elem_body(self, arr_read, elem, sink) -> ir.IrStmt | None:
#        """Does:    builds the index walk that serializes an Array whose element is a value-encoded
#                  or narrow numeric primitive.
#         When:    _put_field, for such an Array.
#       Expects: arr_read: the read of the Array field. elem: the element type. sink: the Serializer
#                  expression.
#         Returns: the FOR_RANGE IrLoop; None when the element has no put event.
#         Mutates: nothing
#         Fails:   returns None when _put_value cannot express the element.
#         Errors:  never
#
#             FOR _i = 0 UNTIL arr->size() {
#                 IF arr[_i] THEN {                 // bounds-checked subscript pipe
#                     REFERENCE <elem> _e =@ $=      // borrow the element
#                     <elem> _v = _e                // MATERIALISE to a value
#                     put*(encode(_v))
#                 }
#             }
#
#         A FOR/IN walk would be cleaner, but it allocates an owning ArrayIterator that leaks here
#         (Array[decimal128] is an OBJECT array — Decimal128 is not blittable). The subscript
#         borrows the element and allocates nothing. The materialise is load-bearing: a value-array
#         element cannot feed a conversion directly (E2086 / cheat-sheet).
#         """
#         ref_t = ResolvedType(TypeKind.REFERENCE, args=(elem,), ref_shape=RefShape.IMMUT)
#         i = ir.IrVarRef(name="_i", binding=ir.Binding.LOCAL, type=_INT32)
#         subscript = ir.IrIndex(
#             obj=arr_read, index=i, container=ir.ContainerKind.OP_INDEX, type=elem
#         )
#         put = self._put_value(
#             ir.IrVarRef(name="_v", binding=ir.Binding.LOCAL, type=elem), elem, sink
#         )
#         if put is None:
#             return None
#         tmp = "__el"
#         loop_body = ir.IrPipeIf(
#             temp_name=tmp,
#             call=subscript,
#             status_slot=1,
#             then_body=(
#                 ir.IrLet(
#                     name="_e",
#                     type=ref_t,
#                     kind=ir.AssignKind.REFBIND,
#                     init=ir.IrPipeRead(
#                         temp_name=tmp, slot_kind=ir.PipeSlotKind.SLOT, slot_index=0, type=ref_t
#                     ),
#                 ),
#                 ir.IrLet(
#                     name="_v",
#                     type=elem,
#                     kind=ir.AssignKind.VALUE,
#                     init=ir.IrVarRef(name="_e", binding=ir.Binding.LOCAL, type=ref_t),
#                 ),
#                 ir.IrExprStmt(expr=put),
#             ),
#             else_body=(),
#         )
#         return ir.IrLoop(
#             form=ir.LoopForm.FOR_RANGE,
#             var="_i",
#             counter_type=_INT64,
#             from_expr=ir.IrIntLit(value=0, type=_INT64),
#             to_expr=ir.IrCall(
#                 recv=arr_read,
#                 kind=ir.CallKind.INSTANCE,
#                 callee=_mid(owner=arr_read.type.decl, name="size", params=(), returns=(_INT32,)),
#                 args=(),
#                 type=_INT32,
#             ),
#             exclusive=True,
#             body=(loop_body,),
#         )
#
#     # ── the toJson() facade ──────────────────────────────────────────
#     def to_json_body(self, c: ir.IrClass) -> tuple:
#         """Does:    builds the body of `x->toJson()`: drive the type's own synthesized `serialize`
#                  into a `JsonWriter` and hand back its text, pipe-XOR `(String text | STATUS
#                  status)`.
#         When:    _synthesize, for a type a call site names, when the module depends on Json.
#         Expects: c: the IrClass.
#         Returns: the statements: create the writer, call serialize, return the STATUS on FAILURE,
#                  then take and return `result()`. Empty when there is no JsonWriter (no Json
#                  dependency); _synthesize checks for that first and drops the stub instead.
#         Mutates: nothing
#         Fails:   returns () without a Json dependency.
#         Errors:  never
#
#         The writer is bound as its CONCRETE type and passed straight into the
#         `serialize(Serializer)` param — legal because a borrowed class param is a base pointer,
#         so a `JsonWriter*` converts to the `Serializer*` slot, with no interface-typed local and
#         no recovery of the concrete type for `result()`.
#         """
#         jw_t = self.jw_t
#         if jw_t is None:
#             return ()  # no Json dependency — the caller drops the stub
#         self_t = ResolvedType(TypeKind.CLASS, c.id)
#         w = ir.IrVarRef(name="_w", binding=ir.Binding.LOCAL, type=jw_t)
#         st = ir.IrVarRef(name="_st", binding=ir.Binding.LOCAL, type=STATUS)
#
#         # JsonWriter _w := CREATE Json::JsonWriter()
#         mk = ir.IrLet(
#             name="_w",
#             type=jw_t,
#             kind=ir.AssignKind.DEEP,
#             init=ir.IrCreate(cls=self.jw_id, type_args=(), args=(), type=jw_t),
#         )
#         # STATUS _st = .serialize(_w)   — concrete JsonWriter into a Serializer param
#         call_ser = ir.IrCall(
#             recv=ir.IrSelf(type=self_t),
#             kind=ir.CallKind.INSTANCE,
#             callee=_mid(owner=c.id, name="serialize", params=(_SERIALIZER,), returns=(STATUS,)),
#             args=(w,),
#             type=STATUS,
#         )
#         let_st = ir.IrLet(name="_st", type=STATUS, kind=ir.AssignKind.VALUE, init=call_ser)
#         # IF _st IS FAILURE THEN { status = _st  RETURN (status) }
#         fail_clause = ir.IrClause(
#             cond=ir.IrIsStatus(
#                 subject=st,
#                 kind=ir.StatusKind.FAILURE,
#                 type=ResolvedType(TypeKind.PRIMITIVE, TypeId("boolean", None, LANGUAGE_MODULE)),
#             ),
#             body=(
#                 ir.IrAssign(
#                     name="status", self_root=False, chain=(), value=st, kind=ir.AssignKind.VALUE
#                 ),
#                 ir.IrReturn(
#                     value=ir.IrVarRef(name="status", binding=ir.Binding.LOCAL, type=STATUS)
#                 ),
#             ),
#         )
#         fail = ir.IrIf(clauses=(fail_clause,))  # NOTE the trailing comma — a
#         # 1-tuple, not a parenthesised
#         # expression (drop_insertion
#         # iterates `clauses`)
#         # text := _w->result()
#         set_text = ir.IrAssign(
#             name="text",
#             self_root=False,
#             chain=(),
#             value=ir.IrCall(
#                 recv=w,
#                 kind=ir.CallKind.INSTANCE,
#                 callee=_mid(owner=self.jw_id, name="result", params=(), returns=(_STRING,)),
#                 args=(),
#                 type=_STRING,
#             ),
#             kind=ir.AssignKind.DEEP,
#         )
#         ret = ir.IrReturn(value=ir.IrVarRef(name="text", binding=ir.Binding.LOCAL, type=_STRING))
#         return (mk, let_st, fail, set_text, ret)
#
#     # ── the injectors, the sink, and the parse namespace ───────────────
#     def _codec_fields(self, c: ir.IrClass):
#         """Does:    lists the fields the codec travels: non-DERIVED, non-CONSTANT, non-REFERENCE.
#         When:    nearly every _Synth builder, and _synthesize.
#         Expects: c: the IrClass.
#         Returns: the fields, in declaration order.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         return [
#             f
#             for f in c.fields
#             if not f.is_constant
#             and f.ref_shape is RefShape.NONE
#             and not getattr(f, "is_derived", False)
#         ]
#
#     def injectors(self, c: ir.IrClass) -> tuple:
#       """Does:    builds the field-writing methods ON the type, since the sink is a separate class
#                  and cannot write T's privates: `__serde_set_<f>(T v)` per codec field, and
#                  `__serde_add_<f>(E v)` per Array field.
#         When:    _synthesize, for every type that got a sink.
#         Expects: c: the IrClass.
#         Returns: the INTERNAL MODIFY IrMethods, as a tuple.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#
#        A setter's param OWNS (moves) only what the caller owns: a sealed child, a fresh Array or a
#        GROUP variant. A scalar, String included, reaches the sink as a BORROW off the event stream
#         and is copied. An ENCODED cell's param is the WIRE type, decoded in the body. An adder
#         moves an object element in (`append`) and copies a scalar (`appendCopy`); an encoded or
#         narrow numeric element goes through _decoding_adder.
#         """
#         out = []
#         for f in self._codec_fields(c):
#             # MOVE only what the caller actually OWNS: a sealed child (out of a
#             # child sink) or a fresh Array. A scalar — String included — reaches
#             # the sink as a BORROW off the event stream, so its injector must
#             # copy; a owning param there would be an owning by-value slot the sink
#             # has nothing to fill it with. An ENCODED cell's param is the WIRE type
#             # (a base64 String), decoded inside the body.
#             moved = (
#                 self.nested_class(f.type) is not None
#                 or self.array_elem(f.type) is not None
#                 or self._group_child(f.type) is not None
#             )  # variant is move-only
#             out.append(
#                 ir.IrMethod(
#                     name=_injector_name(f),
#                     params=(ir.IrParam(name="v", type=self._wire_type(f.type), owns=moved),),
#                     return_type=STATUS,
#                     return_name="",
#                     body=self._assign_from_wire(
#                         f.name, True, f.type, f"{c.id.name}.{f.name}", is_move=moved
#                     ),
#                     is_modify=True,
#                     is_internal=True,
#                 )
#             )
#
#             elem = self.array_elem(f.type)
#             if elem is None:
#                 continue
#             # Same rule one level down: an OBJECT element is moved in off its
#             # child sink (`append`), a scalar element is copied off the event
#             # stream (`appendCopy`). An ENCODED element decodes first, then appends
#             # the owned result via `append`.
#             e_obj = self.nested_class(elem) is not None
#             if self._is_encoded(elem) or self._is_narrow_numeric(elem):
#                 out.append(self._decoding_adder(f, elem, c))
#                 continue
#             out.append(
#                 ir.IrMethod(
#                     name=_adder_name(f),
#                     params=(ir.IrParam(name="v", type=elem, owns=e_obj),),
#                     return_type=STATUS,
#                     return_name="",
#                     body=(
#                         ir.IrReturn(
#                             value=ir.IrCall(
#                                 kind=ir.CallKind.INSTANCE,
#                                 recv=ir.IrFieldRead(
#                                     obj=ir.IrSelf(type=None), field=f.name, type=f.type
#                                 ),
#                                 callee=_mid(
#                                     owner=f.type.decl,
#                                     name="append" if e_obj else "appendCopy",
#                                     params=(elem,),
#                                     returns=(STATUS,),
#                                 ),
#                                args=(ir.IrVarRef(name="v", binding=ir.Binding.PARAM, type=elem),),
#                                 type=STATUS,
#                             )
#                         ),
#                     ),
#                     is_modify=True,
#                     is_internal=True,
#                 )
#             )
#         return tuple(out)
#
#     def _decoding_adder(self, f, elem, c) -> ir.IrMethod:
#        """Does:    builds `__serde_add_<f>(WireType v)` for an Array whose element is encoded or a
#                  narrow numeric: decode the wire value, then append the result.
#         When:    injectors.
#         Expects: f: the Array field. elem: its element type. c: the owning IrClass.
#         Returns: the INTERNAL MODIFY IrMethod. A total decode appends directly; a fallible one
#                  appends in the success arm and returns FAILURE("<T>.<f>: could not decode <E>
#                  element") otherwise.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#
#         A decode FAILURE (bad base64) propagates as the adder's own FAILURE. An OBJECT element is
#         moved into `append`'s owning slot; a VALUE element (decimal128) is value-copied via
#         `appendCopy`.
#         """
#         arr_read = ir.IrFieldRead(obj=ir.IrSelf(type=None), field=f.name, type=f.type)
#         v = ir.IrVarRef(name="v", binding=ir.Binding.PARAM, type=self._wire_type(elem))
#         tmp = f"__dec_{f.name}_elem"
#
#         # Bind the decoded element to an OWNING local, then append it.
#         # An OBJECT element is moved into `append`'s owning slot; a VALUE element
#         # (decimal128) is value-copied via `appendCopy`. (A bare owning VarRef into
#         # a owning slot moves — passing the pipe read straight in would not, and the
#         # move-only handle has no copy ctor.)
#         e_obj = elem.kind in (TypeKind.CLASS, TypeKind.INTERFACE, TypeKind.VALUE_CLASS)
#         dv = ir.IrVarRef(name="_dv", binding=ir.Binding.LOCAL, type=elem)
#         dec = self._decode_call(elem, v)
#
#         def _append(init) -> tuple:
#             """Does:    builds `<elem> _dv = <init> RETURN arr->append(_dv)`: bind the decoded
#                      element to a local, then append it.
#             When:    _decoding_adder, for its total and its success path.
#             Expects: init: the decoded element expression.
#             Returns: the two statements. An OBJECT element binds DEEP and moves via `append`; a
#                      VALUE element (decimal128 / float64) value-copies via `appendCopy`.
#             Mutates: nothing
#             Fails:   never
#             Errors:  never
#
#             A bare owning VarRef into `append`'s owning slot moves; passing the pipe read straight
#             in would not, and the move-only handle has no copy ctor.
#             """
#             return (
#                 ir.IrLet(
#                     name="_dv",
#                     type=elem,
#                     kind=ir.AssignKind.DEEP if e_obj else ir.AssignKind.VALUE,
#                     init=init,
#                 ),
#                 ir.IrReturn(
#                     value=ir.IrCall(
#                         recv=arr_read,
#                         kind=ir.CallKind.INSTANCE,
#                         callee=_mid(
#                             owner=f.type.decl,
#                             name="append" if e_obj else "appendCopy",
#                             params=(elem,),
#                             returns=(STATUS,),
#                         ),
#                         args=(dv,),
#                         type=STATUS,
#                     )
#                 ),
#             )
#
#         if dec is not None and not getattr(dec, "fallible", True):
#             # A TOTAL element decode (`number INTO float64`): no STATUS arm — the
#             # converted value appends directly.
#             body: tuple = _append(dec)
#         else:
#             body = (
#                 ir.IrPipeIf(
#                     temp_name=tmp,
#                     call=dec,
#                     status_slot=1,
#                     then_body=_append(
#                         ir.IrPipeRead(
#                             temp_name=tmp, slot_kind=ir.PipeSlotKind.SLOT, slot_index=0, type=elem
#                         )
#                     ),
#                     else_body=(
#                         ir.IrReturn(
#                             value=ir.IrStatusLit(
#                                 kind=ir.StatusKind.FAILURE,
#                                 msg=_string_lit(
#                                     f"{c.id.name}.{f.name}: could not decode "
#                                     f"{elem.decl.name} element"
#                                 ),
#                                 type=STATUS,
#                             )
#                         ),
#                     ),
#                 ),
#             )
#         return ir.IrMethod(
#             name=_adder_name(f),
#             params=(ir.IrParam(name="v", type=self._wire_type(elem)),),
#             return_type=STATUS,
#             return_name="",
#             body=body,
#             is_modify=True,
#             is_internal=True,
#         )
#
#     # ── child-sink delegation ──────────────────────────────────────────
#     #
#     # The reader pushes ONE FLAT event stream, so a nested object arrives as
#     # `putKey("address") beginObject … endObject` inside the parent's own stream.
#     # The parent therefore keeps a concretely-typed child sink per nested field
#     # (synthesis knows the child's type — it never needs an interface handle) and
#     # forwards every event to it between the matching begin/end.
#     #
#     # Four counters carry the state:
#     #   `__ck`  which field's child sink is open (0 = none, else its slot number)
#     #   `__cd`  how deep inside that child we are — the child's OWN nesting is its
#     #           problem, but the parent must know which `endObject` is the one that
#     #           seals it.
#     #   `__ak`  which field's ARRAY is open (0 = none). An Array of objects has BOTH
#     #           set while an element is in flight: `__ak` says where the elements
#     #           go, `__ck` says which one is being built.
#     #   `__sd`  skip depth: an UNKNOWN object/array-valued key is a whole subtree
#     #           to discard (lenient). Without this the subtree's keys would fall
#     #           through into the parent's own dispatch and silently corrupt it.
#     def _child_slot(self, f):
#         """Does:    describes the child sink a field delegates to.
#         When:    _forward, _open_child, _end_object and sink_class.
#         Expects: f: a child field.
#         Returns: `(child, sink_id, recv)`: the nested IrClass for an object field, None for a pair
#                  or group child; the sink's TypeId either way; and the read of the `__child_<f>`
#                  slot.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         sink_id = self._child_sink_id(f)
#         return (
#             self.child_class(f.type),
#             sink_id,
#             ir.IrFieldRead(
#                 obj=ir.IrSelf(type=None),
#                 field=_child_field(f),
#                 type=ResolvedType(TypeKind.CLASS, sink_id),
#             ),
#         )
#
#     def _fresh_array(self, f) -> ir.IrExpr:
#         """Does:    builds `CREATE Array[E]()`, an empty array to fill.
#         When:    _begin_array, which resets the field to it, and sink_class, which defaults the
#                  field.
#         Expects: f: an Array field.
#       Returns: the IrCreate. A template instance (`ENVZN:Array[int32]`) already names its argument
#                  and gets no type_args; passing it again would spell
#                  `Array_instance<int32_t>`.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         # An instance (`ENVZN:Array[int32]`) already names its argument; passing it
#         # again spells `Array_instance<int32_t>`.
#         targs = (self.array_elem(f.type),) if f.type.args else ()
#         return ir.IrCreate(cls=f.type.decl, type_args=targs, args=(), type=f.type)
#
#     def _forward(self, c, event: str, args: tuple, params: tuple) -> tuple:
#        """Does:    builds the delegation arms `IF (.__ck == i) { RETURN (.__child_i->event(…)) }`,
#                  one per child field.
#         When:    the sink event builders (_begin_object, _end_object, _begin_array, _end_array,
#                  _dispatch, _put_null) and sink_class's putKey.
#         Expects: c: the IrClass. event: the Serializer event. args: its argument expressions.
#                  params: their types.
#         Returns: the arms as a tuple; empty when the class has no child field.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         children = self.child_fields(c)
#         if not children:
#             return ()
#         arms = []
#         for f in children:
#             _, sink_id, recv = self._child_slot(f)
#             call = ir.IrCall(
#                 recv=recv,
#                 kind=ir.CallKind.INSTANCE,
#                 callee=_mid(owner=sink_id, name=event, params=params, returns=(STATUS,)),
#                 args=args,
#                 type=STATUS,
#             )
#             arms.append(
#                 _then(
#                     _cmp("==", _self_int("__ck"), _int(self.index_of(c, f))),
#                     (ir.IrReturn(value=call),),
#                 )
#             )
#         return tuple(arms)
#
#     def _skip_guard(self, delta: int) -> tuple:
#        """Does:    builds the guard that swallows every event inside a skipped subtree: `IF (.__sd
#                  > 0) { … RETURN (SUCCESS) }`.
#         When:    every sink event builder, first.
#       Expects: delta: +1 on a begin event, -1 on an end event, 0 otherwise; it moves `__sd` by one
#                  in that direction.
#         Returns: a one-element tuple holding the IrIf.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         body: list = []
#         if delta:
#             body.append(
#                 _set_int(
#                     "__sd",
#                     ir.IrBinary(
#                         op="+" if delta > 0 else "-",
#                         left=_self_int("__sd"),
#                         right=_int(1),
#                         type=_INT32,
#                     ),
#                 )
#             )
#         body.append(_ok())
#         return (_then(_cmp(">", _self_int("__sd"), _int(0)), tuple(body)),)
#
#     def _open_child(self, c, f) -> tuple:
#         """Does:    builds the statements that open a field's child sink: create it, record its
#                  slot, start its depth at 1.
#         When:    _begin_object, for a keyed child or an object element of an open Array.
#         Expects: c: the IrClass. f: the child field.
#       Returns: the statements, ending in RETURN (SUCCESS); a `__seen` mark first when the class is
#                  tracked.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#
#         An object-class OR group child sink takes `INIT(boolean strict)`, so this sink's own
#         `.__strict` passes down (strictness covers the whole tree). A pair child sink (enum /
#         complex — a fixed 2-key shape) stays nullary.
#         """
#         i = self.index_of(c, f)
#         _, sink_id, _ = self._child_slot(f)
#         # An object-class OR group child sink takes `INIT(boolean strict)`, so
#         # pass this sink's own `.__strict` down (strictness covers the whole tree). A
#         # pair child sink (enum / complex — a fixed 2-key shape) stays nullary.
#       takes_strict = self.child_class(f.type) is not None or self._group_child(f.type) is not None
#         cargs: tuple = (_self_bool("__strict"),) if takes_strict else ()
#         seen: tuple = (self._mark_seen(c, f),) if self._seen_tracked(c) else ()
#         return seen + (
#             ir.IrAssign(
#                 name=_child_field(f),
#                 self_root=True,
#                 chain=(),
#                 value=ir.IrCreate(
#                     cls=sink_id,
#                     type_args=(),
#                     args=cargs,
#                     type=ResolvedType(TypeKind.CLASS, sink_id),
#                 ),
#                 kind=ir.AssignKind.DEEP,
#             ),
#             _set_int("__ck", _int(i)),
#             _set_int("__cd", _int(1)),
#             _ok(),
#         )
#
#     def _begin_object(self, c) -> tuple:
#         """Does:    builds the body of the sink's `beginObject` event.
#         When:    sink_class.
#         Expects: c: the IrClass.
#         Returns: the statements, in order: the skip guard; inside an open child, deepen `__cd` and
#                  forward; inside an open Array, open the element's child sink (or skip an object
#                  among scalars); under a known key, open that field's child; under an unknown key,
#                  the strict reject then skip the subtree; else SUCCESS, the document's own root
#                  object.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         children = self.child_fields(c)
#         stmts: list = list(self._skip_guard(+1))
#         if children:
#             # already inside a child: this object is ITS business, not ours
#             stmts.append(
#                 _then(
#                     _cmp(">", _self_int("__ck"), _int(0)),
#                     (
#                         _set_int(
#                             "__cd",
#                           ir.IrBinary(op="+", left=_self_int("__cd"), right=_int(1), type=_INT32),
#                         ),
#                     )
#                     + self._forward(c, "beginObject", (), ()),
#                 )
#             )
#
#         # Inside an OPEN ARRAY, an object is the next ELEMENT — it carries no key.
#         obj_arrays = [f for f in self.array_fields(c) if self.child_class(f.type) is not None]
#         if self.array_fields(c):
#             arms: list = []
#             for f in obj_arrays:
#                 arms.append(
#                     _then(
#                         _cmp("==", _self_int("__ak"), _int(self.index_of(c, f))),
#                         self._open_child(c, f),
#                     )
#                 )
#             # an object inside an array of SCALARS is not an element we can take
#             arms.append(_set_int("__sd", _int(1)))
#             arms.append(_ok())
#             stmts.append(_then(_cmp(">", _self_int("__ak"), _int(0)), tuple(arms)))
#
#         pending = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="pendingKey", type=_STRING)
#         keyed: list = [
#             ir.IrAssign(
#                 name="hasKey",
#                 self_root=True,
#                 chain=(),
#                 value=ir.IrBoolLit(value=False, type=_BOOL),
#                 kind=ir.AssignKind.VALUE,
#             )
#         ]
#         for f in children:
#             if self.array_elem(f.type) is not None:
#                 continue  # an Array opens on beginArray, not here
#             keyed.append(_then(_equals(pending, f.name), self._open_child(c, f)))
#         # An object under a key we do not know: strict rejects (deny_unknown_fields),
#         # lenient discards the whole subtree.
#         keyed.append(_strict_reject(f"parseStrict[{c.id.name}]: unknown key"))
#         keyed.append(_set_int("__sd", _int(1)))
#         keyed.append(_ok())
#
#         has_key = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="hasKey", type=_BOOL)
#         stmts.append(_then(has_key, tuple(keyed)))
#         stmts.append(_ok())  # the document's own root object
#         return tuple(stmts)
#
#     def _end_object(self, c) -> tuple:
#       """Does:    builds the body of the sink's `endObject` event, which seals the open child when
#                  its depth returns to 0.
#         When:    sink_class.
#         Expects: c: the IrClass.
#         Returns: the statements. The seal takes the child's `result()`, passes it to the field's
#                  injector (or adder, for an Array element), clears the slot and returns the
#                  injector's STATUS; a child that rejects its document fails the parent with the
#                  child's own message.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#
#         The child's `result()` runs its RESTORE, post-order, so the child is valid before the
#         parent's own RESTORE ever sees it.
#         """
#         children = self.child_fields(c)
#         stmts: list = list(self._skip_guard(-1))
#         if not children:
#             stmts.append(_ok())
#             return tuple(stmts)
#
#         # `__cd` hits 0 on the endObject that SEALS the open child: run its
#         # `result()` (which runs the child's RESTORE — post-order, so the child is
#         # valid before the parent's own RESTORE ever sees it), inject it, and close
#         # the slot. A child that rejects its own document fails the parent with the
#         # child's own message.
#         seal: list = []
#         for f in children:
#             i = self.index_of(c, f)
#             is_elem = self.array_elem(f.type) is not None
#             _, sink_id, recv = self._child_slot(f)
#             child_t = self._child_result_t(f)
#             moved = self._child_moved(f)
#             cv_kind = ir.AssignKind.DEEP if moved else ir.AssignKind.VALUE
#             tmp = f"__cpipe_{f.name}"
#             done = ir.IrPipeIf(
#                 temp_name=tmp,
#                 call=ir.IrCall(
#                     recv=recv,
#                     kind=ir.CallKind.INSTANCE,
#                   callee=_mid(owner=sink_id, name="result", params=(), returns=(child_t, STATUS)),
#                     args=(),
#                     type=child_t,
#                 ),
#                 status_slot=1,
#                 then_body=(
#                     ir.IrLet(
#                         name="_cv",
#                         type=child_t,
#                         kind=cv_kind,
#                         init=ir.IrPipeRead(
#                             temp_name=tmp,
#                             slot_kind=ir.PipeSlotKind.SLOT,
#                             slot_index=0,
#                             type=child_t,
#                         ),
#                     ),
#                     ir.IrLet(
#                         name="_ci",
#                         type=STATUS,
#                         kind=ir.AssignKind.VALUE,
#                         init=ir.IrCall(
#                             kind=ir.CallKind.INSTANCE,
#                             recv=ir.IrFieldRead(
#                                 obj=ir.IrSelf(type=None),
#                                 field="target",
#                                 type=ResolvedType(TypeKind.CLASS, c.id),
#                             ),
#                             callee=_mid(
#                                 owner=c.id,
#                                 name=(_adder_name(f) if is_elem else _injector_name(f)),
#                                 params=(child_t if is_elem else f.type,),
#                                 returns=(STATUS,),
#                             ),
#                           args=(ir.IrVarRef(name="_cv", binding=ir.Binding.LOCAL, type=child_t),),
#                             type=STATUS,
#                         ),
#                     ),
#                     ir.IrAssign(
#                         name=_child_field(f),
#                         self_root=True,
#                         chain=(),
#                         value=ir.IrEmpty(type=ResolvedType(TypeKind.CLASS, sink_id)),
#                         kind=ir.AssignKind.DEEP,
#                     ),
#                     _set_int("__ck", _int(0)),
#                     ir.IrReturn(
#                         value=ir.IrVarRef(name="_ci", binding=ir.Binding.LOCAL, type=STATUS)
#                     ),
#                 ),
#                 else_body=(
#                     ir.IrReturn(
#                         value=ir.IrStatusLit(
#                             kind=ir.StatusKind.FAILURE,
#                             msg=ir.IrPipeRead(
#                                 temp_name=tmp,
#                                 slot_kind=ir.PipeSlotKind.STATUS_MSG,
#                                 slot_index=1,
#                                 type=_STRING,
#                             ),
#                             type=STATUS,
#                         )
#                     ),
#                 ),
#             )
#             seal.append(_then(_cmp("==", _self_int("__ck"), _int(i)), (done,)))
#
#         stmts.append(
#             _then(
#                 _cmp(">", _self_int("__ck"), _int(0)),
#                 (
#                     _set_int(
#                         "__cd",
#                         ir.IrBinary(op="-", left=_self_int("__cd"), right=_int(1), type=_INT32),
#                     ),
#                     _then(_cmp("==", _self_int("__cd"), _int(0)), tuple(seal)),
#                 )
#                 + self._forward(c, "endObject", (), ())
#                 + (_ok(),),
#             )
#         )
#         stmts.append(_ok())
#         return tuple(stmts)
#
#     def _begin_array(self, c) -> tuple:
#         """Does:    builds the body of the sink's `beginArray` event.
#         When:    sink_class.
#         Expects: c: the IrClass.
#         Returns: the statements: the skip guard; forwarding to an open child; skipping an array
#                  nested in an open array (Array[Array[…]] is not synthesized); under a known Array
#                  key, reset the field to a fresh empty Array and record its slot in `__ak`; under
#                  any other key, the strict reject then skip.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#
#         The reset is deliberate: the document is the truth, not whatever T's INIT left there.
#         """
#         arrays = self.array_fields(c)
#         pending = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="pendingKey", type=_STRING)
#         target = ir.IrFieldRead(
#             obj=ir.IrSelf(type=None), field="target", type=ResolvedType(TypeKind.CLASS, c.id)
#         )
#         has_key = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="hasKey", type=_BOOL)
#
#         stmts: list = list(self._skip_guard(+1))
#         stmts.extend(self._forward(c, "beginArray", (), ()))
#         if arrays:
#             # An array nested inside an open array is a shape no field of this
#             # type has (Array[Array[…]] is not synthesized) — skip it.
#             stmts.append(
#                 _then(_cmp(">", _self_int("__ak"), _int(0)), (_set_int("__sd", _int(1)), _ok()))
#             )
#
#         keyed: list = [
#             ir.IrAssign(
#                 name="hasKey",
#                 self_root=True,
#                 chain=(),
#                 value=ir.IrBoolLit(value=False, type=_BOOL),
#                 kind=ir.AssignKind.VALUE,
#             )
#         ]
#         for f in arrays:
#             seen: tuple = (self._mark_seen(c, f),) if self._seen_tracked(c) else ()
#             keyed.append(
#                 _then(
#                     _equals(pending, f.name),
#                     seen
#                     + (
#                         ir.IrExprStmt(
#                             expr=ir.IrCall(
#                                 recv=target,
#                                 kind=ir.CallKind.INSTANCE,
#                                 callee=_mid(
#                                     owner=c.id,
#                                     name=_injector_name(f),
#                                     params=(f.type,),
#                                     returns=(STATUS,),
#                                 ),
#                                 args=(self._fresh_array(f),),
#                                 type=STATUS,
#                             )
#                         ),
#                         _set_int("__ak", _int(self.index_of(c, f))),
#                         _ok(),
#                     ),
#                 )
#             )
#         # An array under an unknown key: strict rejects, lenient skips.
#         keyed.append(_strict_reject(f"parseStrict[{c.id.name}]: unknown key"))
#         keyed.append(_set_int("__sd", _int(1)))
#         keyed.append(_ok())
#
#         stmts.append(_then(has_key, tuple(keyed)))
#         stmts.append(_ok())
#         return tuple(stmts)
#
#     def _end_array(self, c) -> tuple:
#         """Does:    builds the body of the sink's `endArray` event: close the open Array slot.
#         When:    sink_class.
#         Expects: c: the IrClass.
#         Returns: the statements: the skip guard, forwarding to an open child, then `__ak = 0` when
#                  an Array was open.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         stmts: list = list(self._skip_guard(-1))
#         stmts.extend(self._forward(c, "endArray", (), ()))
#         if self.array_fields(c):
#             stmts.append(
#                 _then(_cmp(">", _self_int("__ak"), _int(0)), (_set_int("__ak", _int(0)), _ok()))
#             )
#         stmts.append(_ok())
#         return tuple(stmts)
#
#     def _array_dispatch(self, c, event: str, vt) -> tuple:
#        """Does:    builds the arms that route a scalar inside an OPEN array to that field's adder,
#                  as the next ELEMENT with no key involved.
#         When:    _dispatch.
#         Expects: c: the IrClass. event: the scalar event. vt: its value type.
#        Returns: a one-element tuple holding the guard on `__ak`; empty when the class has no Array
#                  field. An element of the wrong type is DRIFT, not corruption, and is dropped.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         arrays = [
#             f for f in self.array_fields(c) if self._event_for(self.array_elem(f.type)) == event
#         ]
#         if not self.array_fields(c):
#             return ()
#         v = ir.IrVarRef(name="v", binding=ir.Binding.PARAM, type=vt)
#         target = ir.IrFieldRead(
#             obj=ir.IrSelf(type=None), field="target", type=ResolvedType(TypeKind.CLASS, c.id)
#         )
#         arms: list = []
#         for f in arrays:
#             arms.append(
#                 _then(
#                     _cmp("==", _self_int("__ak"), _int(self.index_of(c, f))),
#                     (
#                         ir.IrReturn(
#                             value=ir.IrCall(
#                                 recv=target,
#                                 kind=ir.CallKind.INSTANCE,
#                                 callee=_mid(
#                                     owner=c.id,
#                                     name=_adder_name(f),
#                                     params=(self._wire_type(self.array_elem(f.type)),),
#                                     returns=(STATUS,),
#                                 ),
#                                 args=(v,),
#                                 type=STATUS,
#                             )
#                         ),
#                     ),
#                 )
#             )
#         # An element of the wrong type is DRIFT, not corruption — drop it.
#         arms.append(_ok())
#         return (_then(_cmp(">", _self_int("__ak"), _int(0)), tuple(arms)),)
#
#     def _dispatch(self, c, event: str, vt) -> tuple:
#         """Does:    builds the body of a scalar `put*` event: route the value to a field by the
#                  pending key.
#         When:    sink_class, for putString, putNumber and putBool.
#         Expects: c: the IrClass. event: the event name. vt: its value type.
#         Returns: the statements: the skip guard, child forwarding, Array element routing, then the
#                keyed dispatch to the field's injector. An unknown key is rejected under strict and
#                  skipped under lenient.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#
#         IF (.hasKey) { .hasKey = FALSE
#             IF (.pendingKey->equals("name")) { RETURN (.target->__serde_set_name(v)) }
#             …
#             RETURN (SUCCESS) }              // an EXTRA key is skipped, not fatal
#         RETURN (SUCCESS)
#         """
#         target_t = ResolvedType(TypeKind.CLASS, c.id)
#         v = ir.IrVarRef(name="v", binding=ir.Binding.PARAM, type=vt)
#         pending = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="pendingKey", type=_STRING)
#         target = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="target", type=target_t)
#
#         inner: list = [
#             ir.IrAssign(
#                 name="hasKey",
#                 self_root=True,
#                 chain=(),
#                 value=ir.IrBoolLit(value=False, type=_BOOL),
#                 kind=ir.AssignKind.VALUE,
#             )
#         ]
#         for f in self._codec_fields(c):
#             if self._event_for(f.type) != event:
#                 continue
#             call = ir.IrCall(
#                 recv=target,
#                 kind=ir.CallKind.INSTANCE,
#                 callee=_mid(
#                     owner=c.id,
#                     name=_injector_name(f),
#                     params=(self._wire_type(f.type),),
#                     returns=(STATUS,),
#                 ),
#                 args=(v,),
#                 type=STATUS,
#             )
#             body: tuple = (self._mark_seen(c, f),) if self._seen_tracked(c) else ()
#             inner.append(_then(_equals(pending, f.name), body + (ir.IrReturn(value=call),)))
#         # No field matched a present key → an EXTRA scalar key. Strict rejects it
#         # (deny_unknown_fields); lenient skips it.
#         inner.append(_strict_reject(f"parseStrict[{c.id.name}]: unknown key"))
#         inner.append(_ok())
#
#         has_key = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="hasKey", type=_BOOL)
#         return (
#             self._skip_guard(0)
#             + self._forward(c, event, (v,), (vt,))
#             + self._array_dispatch(c, event, vt)
#             + (ir.IrIf(clauses=(ir.IrClause(cond=has_key, body=tuple(inner)),)), _ok())
#         )
#
#     def _put_null(self, c) -> tuple:
#         """Does:    builds the body of the sink's `putNull` event, a `null` VALUE.
#         When:    sink_class.
#         Expects: c: the IrClass.
#         Returns: the statements. On a known key the field is left defaulted but recorded as SEEN
#                  (the key was present); on an unknown key strict rejects (deny_unknown_fields),
#                  lenient skips.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         pending = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="pendingKey", type=_STRING)
#         inner: list = [
#             ir.IrAssign(
#                 name="hasKey",
#                 self_root=True,
#                 chain=(),
#                 value=ir.IrBoolLit(value=False, type=_BOOL),
#                 kind=ir.AssignKind.VALUE,
#             )
#         ]
#         for f in self._codec_fields(c):
#             body: tuple = (self._mark_seen(c, f),) if self._seen_tracked(c) else ()
#             inner.append(_then(_equals(pending, f.name), body + (_ok(),)))
#         inner.append(_strict_reject(f"parseStrict[{c.id.name}]: unknown key"))
#         inner.append(_ok())
#         has_key = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="hasKey", type=_BOOL)
#         return (
#             self._skip_guard(0)
#             + self._forward(c, "putNull", (), ())
#             + (ir.IrIf(clauses=(ir.IrClause(cond=has_key, body=tuple(inner)),)), _ok())
#         )
#
#     def _event_for(self, t) -> str | None:
#         """Does:    names the Serializer event whose payload matches a type.
#         When:    nested_class, is_sinkable, _is_narrow_numeric, _dispatch and _array_dispatch.
#         Expects: t: a ResolvedType.
#         Returns: "putString" for String and the encoded cells (ByteBuffer, DateTime, TimeDuration,
#                  decimal128, char32); "putBool" for boolean; "putNumber" for `number` and every
#                  integer and float primitive; None for anything else.
#         Mutates: nothing
#         Fails:   returns None for a type with no scalar event.
#         Errors:  never
#         """
#         nm = t.decl.name if t.decl is not None else ""
#         if t.kind is TypeKind.CLASS and nm == "String":
#             return "putString"
#         if t.kind is TypeKind.CLASS and nm in ("ByteBuffer", "DateTime", "TimeDuration"):
#             return "putString"  # encoded cell, travels as a String
#         if t.kind is TypeKind.PRIMITIVE and nm in ("decimal128", "char32"):
#             return "putString"  # decimal text / one-char string
#         if t.kind is TypeKind.PRIMITIVE and nm == "boolean":
#             return "putBool"
#         if t.kind is TypeKind.PRIMITIVE and (
#             nm == "number" or nm in _INT_PRIMS or nm in _FLOAT_PRIMS
#         ):
#             return "putNumber"
#         return None
#
#     # ── encoded scalar cells (wire type ≠ field type) ────────────────────
#     def _is_encoded(self, t) -> bool:
#       """Does:    tests whether a scalar travels as a DIFFERENT type than it stores, so it needs a
#                  total ENCODE on serialize and a fallible DECODE on reconstruct (I.P.i).
#         When:    _put_value, _put_field, _wire_type and injectors.
#         Expects: t: a ResolvedType.
#         Returns: True for ByteBuffer, DateTime, TimeDuration, decimal128 and char32 (a CLASS or
#                  PRIMITIVE of those names); False otherwise.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#
#         Every encoded cell here travels as a String. Most are classes (ByteBuffer, DateTime);
#         decimal128 is a value PRIMITIVE.
#         """
#         nm = t.decl.name if t.decl is not None else ""
#         return nm in _ENCODED_CELLS and t.kind in (TypeKind.CLASS, TypeKind.PRIMITIVE)
#
#     def _wire_type(self, t):
#         """Does:    names the type the sink event carries for a field of type `t`.
#         When:    injectors, _decoding_adder, _assign_from_wire, _dispatch and _array_dispatch.
#         Expects: t: a ResolvedType.
#         Returns: String for an encoded cell, `number` for a narrow numeric, else `t` itself.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         if self._is_encoded(t):
#             return _STRING
#         if self._is_narrow_numeric(t):
#             return _NUMBER
#         return t
#
#     def _encode(self, t, read: ir.IrExpr) -> ir.IrExpr:
#         """Does:    builds the serialize value: the total ENCODE to the String wire form for an
#                  encoded cell, identity for a native scalar.
#         When:    _put_value.
#         Expects: t: the value's type. read: the value expression.
#         Returns: `Base64Codec.toBase64(bb)` for ByteBuffer, `dt->format(<RFC-3339 pattern>)` for
#                 DateTime, `td->format()` for TimeDuration, the registered `INTO String` conversion
#                  for decimal128 and char32; `read` itself otherwise.
#         Mutates: nothing
#         Fails:   when the registry lacks the decimal128 or char32 conversion, builds the IrConvert
#                  with the default namespace and an empty function name.
#         Errors:  never
#         """
#         nm = t.decl.name if t.decl is not None else ""
#         if nm == "ByteBuffer":
#             # `Base64Codec.toBase64(bb)` — a kernel NAMESPACE call (recv=None). Its
#             # `ByteBuffer` param keeps the handle ABI (String family), so the owning
#             # read passes straight in.
#             return ir.IrCall(
#                 recv=None,
#                 kind=ir.CallKind.QUALIFIED,
#                 callee=_mid(
#                     owner=_BASE64_ID, name="toBase64", params=(_BYTEBUFFER,), returns=(_STRING,)
#                 ),
#                 args=(read,),
#                 type=_STRING,
#             )
#         if nm == "DateTime":
#             # `dt->format("YYYY-MM-DDTHH:mm:ss.SSS")` — an INSTANCE method on the
#             # value itself; total (every DateTime has a text form).
#             return ir.IrCall(
#                 recv=read,
#                 kind=ir.CallKind.INSTANCE,
#                 callee=_mid(
#                     owner=_DATETIME_ID, name="format", params=(_STRING,), returns=(_STRING,)
#                 ),
#                 args=(_string_lit(_DT_PATTERN),),
#                 type=_STRING,
#             )
#         if nm == "TimeDuration":
#             # `td->format()` — an INSTANCE method producing ISO-8601 duration text;
#             # total (every duration has a text form).
#             return ir.IrCall(
#                 recv=read,
#                 kind=ir.CallKind.INSTANCE,
#                 callee=_mid(owner=_TIMEDURATION_ID, name="format", params=(), returns=(_STRING,)),
#                 args=(),
#                 type=_STRING,
#             )
#         if nm == "decimal128":
#             # `d INTO String` — the registered decimal→text conversion, total.
#             entry = self.conv.get(("decimal128", "String"))
#             return ir.IrConvert(
#                 kind="INTO",
#                 value=read,
#                 conv_ns=entry["ns"] if entry else "DecimalConversions",
#                 conv_fn=entry["fn"] if entry else "",
#                 fallible=False,
#                 type=_STRING,
#             )
#         if nm == "char32":
#             # `c INTO String` — the registered one-char-string conversion, total.
#             entry = self.conv.get(("char32", "String"))
#             return ir.IrConvert(
#                 kind="INTO",
#                 value=read,
#                 conv_ns=entry["ns"] if entry else "CharConverter",
#                 conv_fn=entry["fn"] if entry else "",
#                 fallible=False,
#                 type=_STRING,
#             )
#         return read
#
#     def _decode_call(self, t, wire_var: ir.IrExpr):
#         """Does:    builds the DECODE of an encoded or narrow numeric cell from its wire value.
#         When:    _assign_from_wire and _decoding_adder.
#         Expects: t: the field or element type. wire_var: the wire-typed value expression.
#         Returns: a fallible `(t | STATUS)` call or conversion: Base64Codec.fromBase64,
#                  DateTimeFactory.parseDateTime, DurationText::parse, the `INTO decimal128` parse,
#                  the `INTO char32` conversion; for a narrow numeric the registered `number` -> T
#                  conversion, AS when fallible and INTO when total. None for a native scalar, whose
#                  wire value IS the value.
#         Mutates: nothing
#         Fails:   returns None when `t` needs no decode.
#         Errors:  never
#         """
#         nm = t.decl.name if t.decl is not None else ""
#         if nm == "ByteBuffer":
#             return ir.IrCall(
#                 recv=None,
#                 kind=ir.CallKind.QUALIFIED,
#                 callee=_mid(
#                     owner=_BASE64_ID,
#                     name="fromBase64",
#                     params=(_STRING,),
#                     returns=(_BYTEBUFFER, STATUS),
#                 ),
#                 args=(wire_var,),
#                 type=_BYTEBUFFER,
#             )
#         if nm == "DateTime":
#             # `DateTimeFactory->parseDateTime(text, pattern)` — a SINGLETON call
#             # (recv=None, owner=the singleton), fallible: a malformed date is a
#             # decode FAILURE, propagated out of parse.
#             return ir.IrCall(
#                 recv=None,
#                 kind=ir.CallKind.QUALIFIED,
#                 callee=_mid(
#                     owner=_DTF_ID,
#                     name="parseDateTime",
#                     params=(_STRING, _STRING),
#                     returns=(_DATETIME, STATUS),
#                 ),
#                 args=(wire_var, _string_lit(_DT_PATTERN)),
#                 type=_DATETIME,
#             )
#         if nm == "TimeDuration":
#             # `DurationText::parse(text)` — a NAMESPACE call (recv=None), fallible:
#             # a malformed duration string is a decode FAILURE, propagated out of parse.
#             return ir.IrCall(
#                 recv=None,
#                 kind=ir.CallKind.QUALIFIED,
#                 callee=_mid(
#                     owner=_DURATIONTEXT_ID,
#                     name="parse",
#                     params=(_STRING,),
#                     returns=(_TIMEDURATION, STATUS),
#                 ),
#                 args=(wire_var,),
#                 type=_TIMEDURATION,
#             )
#         if nm == "decimal128":
#             # `text INTO decimal128` — the compiler-assembled parse (no kernel
#             # operator can construct the value primitive): the emitter renders the
#             # DECIMAL_PARSE_FN IIFE around `DecimalText::parseDecimalParts`, which
#             # yields `(decimal128 | STATUS)`. Fallible.
#             return ir.IrConvert(
#                 kind="INTO",
#                 value=wire_var,
#                 conv_ns=_DECIMAL_PARTS,
#                 conv_fn=DECIMAL_PARSE_FN,
#                 fallible=True,
#                 type=_DECIMAL,
#             )
#         if nm == "char32":
#             # `text INTO char32` — the registered exact-or-FAILURE conversion
#             # (CharConverter: one code point converts, any other length fails).
#             entry = self.conv.get(("String", "char32"))
#             return ir.IrConvert(
#                 kind="INTO",
#                 value=wire_var,
#                 conv_ns=entry["ns"] if entry else "CharConverter",
#                 conv_fn=entry["fn"] if entry else "",
#                 fallible=True,
#                 type=_CHAR32,
#             )
#         if self._is_narrow_numeric(t):
#             # `number AS/INTO <T>` — the registered numeric extraction. Most are a
#             # fallible `AS` (int64/float arm -> the concrete type; out-of-range or
#             # wrong-arm is a decode FAILURE), but a TOTAL one exists — `number INTO
#             # float64` never fails (every subtype widens to double) — so honour the
#             # registry's own fallibility rather than assuming AS.
#             entry = self.conv[("number", nm)]
#             fallible = bool(entry["fallible"])
#             return ir.IrConvert(
#                 kind="AS" if fallible else "INTO",
#                 value=wire_var,
#                 conv_ns=entry["ns"],
#                 conv_fn=entry["fn"],
#                 fallible=fallible,
#                 type=t,
#             )
#         return None
#
#     # A cell whose decode is not a single fallible call but a synthesised statement
#     def _assign_from_wire(
#         self, dest_name: str, self_root: bool, t, where: str, is_move: bool = False
#     ) -> tuple:
#       """Does:    builds the statements that turn the wire var `v` into a value of type `t`, write
#                  it to `dest_name`, then `RETURN (SUCCESS)`.
#         When:    injectors, for each setter's body.
#        Expects: dest_name: the field written. self_root: whether it is a field of the receiver. t:
#                 its type. where: the `<T>.<f>` label for the failure message. is_move: whether the
#                  plain assignment moves.
#        Returns: one assignment for a native scalar or a total decode; for a fallible decode a pipe
#                  IF whose FAILURE arm returns FAILURE("<where>: could not decode <T>").
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#
#         A decode FAILURE (bad base64, a malformed date, a multi-char code point) propagates as the
#         injector's own FAILURE.
#         """
#         wire_t = self._wire_type(t)
#         v = ir.IrVarRef(name="v", binding=ir.Binding.PARAM, type=wire_t)
#         dec = self._decode_call(t, v)
#         is_obj = t.kind in (
#             TypeKind.CLASS,
#             TypeKind.INTERFACE,
#             TypeKind.VALUE_CLASS,
#             TypeKind.GROUP,
#         )  # move, not copy
#         if dec is None:
#             return (
#                 ir.IrAssign(
#                     name=dest_name,
#                     self_root=self_root,
#                     chain=(),
#                     value=v,
#                     kind=ir.AssignKind.DEEP if is_obj else ir.AssignKind.VALUE,
#                     is_move=is_move,
#                 ),
#                 _ok(),
#             )
#         if not getattr(dec, "fallible", True):
#             # A TOTAL decode (e.g. `number INTO float64`): assign the converted
#             # value straight in — there is no STATUS arm to branch on.
#             return (
#                 ir.IrAssign(
#                     name=dest_name,
#                     self_root=self_root,
#                     chain=(),
#                     value=dec,
#                     kind=ir.AssignKind.DEEP if is_obj else ir.AssignKind.VALUE,
#                 ),
#                 _ok(),
#             )
#         tmp = f"__dec_{dest_name}"
#         return (
#             ir.IrPipeIf(
#                 temp_name=tmp,
#                 call=dec,
#                 status_slot=1,
#                 then_body=(
#                     ir.IrAssign(
#                         name=dest_name,
#                         self_root=self_root,
#                         chain=(),
#                         value=ir.IrPipeRead(
#                             temp_name=tmp, slot_kind=ir.PipeSlotKind.SLOT, slot_index=0, type=t
#                         ),
#                         kind=ir.AssignKind.DEEP if is_obj else ir.AssignKind.VALUE,
#                     ),
#                     _ok(),
#                 ),
#                 else_body=(
#                     ir.IrReturn(
#                         value=ir.IrStatusLit(
#                             kind=ir.StatusKind.FAILURE,
#                             msg=_string_lit(f"{where}: could not decode {t.decl.name}"),
#                             type=STATUS,
#                         )
#                     ),
#                 ),
#             ),
#         )
#
#     def sink_class(self, c: ir.IrClass) -> ir.IrClass | None:
#       """Does:    builds `INTERNAL CLASS T__Sink`, the reconstruct state machine: scalars dispatch
#                by key, a nested object delegates to a child sink, an Array accumulates between its
#                  begin/endArray.
#         When:    _synthesize, once per class in post-order under a parse target.
#         Expects: c: the IrClass to reconstruct.
#         Returns: the FINAL INTERNAL IrClass, EXTENDS `_SINK_BASE` (SerializerAdapter), with its
#                  `INIT(boolean strict)`, the nine events and `result()`; None when `c` is not
#                  sinkable.
#         Mutates: self._sinkable, through is_sinkable.
#         Fails:   returns None for a shape synthesis cannot express yet.
#         Errors:  never
#
#         The INIT creates the target with `CREATE T()` (the synthetic default ctor) and defaults
#         every nested and Array field through its injector: a MISSING key must leave a DEFAULTED
#         child or `[]`, not a null handle. Cost: one wasted allocation per
#         nested field when T's INIT already defaulted it (the E2079 tax).
#         `result()` runs RESTORE then MOVEs the instance out; on a RESTORE failure the partial
#         instance dies with the sink, so nothing leaks.
#
#         `_SINK_BASE` names the kernel SerializerAdapter, which no longer exists; this module
#         must not be re-enabled as it stands.
#         """
#         if not self.is_sinkable(c):
#             return None  # a shape synthesis cannot express yet
#
#         children = self.child_fields(c)
#         arrays = self.array_fields(c)
#         target_t = ResolvedType(TypeKind.CLASS, c.id)
#         sink_id = TypeId(_sink_name(c), c.id.namespace, c.id.module)
#
#         # INIT() { .hasKey = FALSE   .target := CREATE T()   … }
#         # CREATE T() with no args reaches the SYNTHETIC default ctor the emitter
#         # already generates for a class whose INITs are all parameterised — the
#         # same "fresh, not-yet-sealed instance" the copy-ctor synthesis builds.
#         # INIT(boolean strict): `parse` passes FALSE, `parseStrict` passes TRUE.
#         # The flag rides down into every child object sink so strictness
#         # covers the whole reconstructed tree.
#         init_body: list = [
#             ir.IrAssign(
#                 name="hasKey",
#                 self_root=True,
#                 chain=(),
#                 value=ir.IrBoolLit(value=False, type=_BOOL),
#                 kind=ir.AssignKind.VALUE,
#             ),
#             ir.IrAssign(
#                 name="__strict",
#                 self_root=True,
#                 chain=(),
#                 value=ir.IrVarRef(name="strict", binding=ir.Binding.PARAM, type=_BOOL),
#                 kind=ir.AssignKind.VALUE,
#             ),
#             _set_int("__seen", _int(0)),
#             _set_int("__sd", _int(0)),
#         ]
#         if arrays:
#             init_body.append(_set_int("__ak", _int(0)))
#         if children:
#             init_body.append(_set_int("__ck", _int(0)))
#             init_body.append(_set_int("__cd", _int(0)))
#             for f in children:
#                 _, csid, _ = self._child_slot(f)
#                 # No delegate is open yet — but a class-typed field must still be
#                 # assigned on every INIT path (E2079 / I.E.e.i).
#                 init_body.append(
#                     ir.IrAssign(
#                         name=_child_field(f),
#                         self_root=True,
#                         chain=(),
#                         value=ir.IrEmpty(type=ResolvedType(TypeKind.CLASS, csid)),
#                         kind=ir.AssignKind.VALUE,
#                     )
#                 )
#         init_body.append(
#             ir.IrAssign(
#                 name="target",
#                 self_root=True,
#                 chain=(),
#                 value=ir.IrCreate(cls=c.id, type_args=(), args=(), type=target_t),
#                 kind=ir.AssignKind.DEEP,
#             )
#         )
#         # A MISSING nested key must leave a DEFAULTED child, not a null one.
#         # `CREATE T()` reaches T's no-arg INIT if it has one —
#         # but T need not have one, and the codec cannot depend on the developer
#         # having written it, so the sink establishes the invariant itself.
#         # Cost: one wasted allocation per nested field when T's INIT already
#         # defaulted it. (The E2079 tax.)
#         #
#         # An Array field is defaulted the same way — to an EMPTY array, so a
#         # missing key yields `[]` rather than a null handle.
#         for f in self._codec_fields(c):
#             if self.array_elem(f.type) is not None:
#                 default: ir.IrExpr = self._fresh_array(f)
#             else:
#                 child = self.nested_class(f.type)
#                 if child is None:
#                     continue
#                 default = ir.IrCreate(
#                   cls=child.id, type_args=(), args=(), type=ResolvedType(TypeKind.CLASS, child.id)
#                 )
#             init_body.append(
#                 ir.IrExprStmt(
#                     expr=ir.IrCall(
#                         kind=ir.CallKind.INSTANCE,
#                         recv=ir.IrFieldRead(
#                             obj=ir.IrSelf(type=None), field="target", type=target_t
#                         ),
#                         callee=_mid(
#                            owner=c.id, name=_injector_name(f), params=(f.type,), returns=(STATUS,)
#                         ),
#                         args=(default,),
#                         type=STATUS,
#                     )
#                 )
#             )
#         init = ir.IrInit(params=(ir.IrParam(name="strict", type=_BOOL),), body=tuple(init_body))
#
#         def ev(name, params, body, modify=True):
#             """Does:    builds one STATUS-returning event method of the sink.
#             When:    sink_class, for each of its nine events.
#             Expects: name: the event name. params: its IrParams. body: its statements. modify:
#                      whether it is a MODIFY method (default True).
#             Returns: the IrMethod.
#             Mutates: nothing
#             Fails:   never
#             Errors:  never
#             """
#             return ir.IrMethod(
#                 name=name,
#                 params=params,
#                 return_type=STATUS,
#                 return_name="",
#                 body=body,
#                 is_modify=modify,
#             )
#
#         methods = [
#             ev(
#                 "putKey",
#                 (ir.IrParam(name="v", type=_STRING),),
#                 self._skip_guard(0)
#                 + self._forward(
#                     c,
#                     "putKey",
#                     (ir.IrVarRef(name="v", binding=ir.Binding.PARAM, type=_STRING),),
#                     (_STRING,),
#                 )
#                 + (
#                     ir.IrAssign(
#                         name="pendingKey",
#                         self_root=True,
#                         chain=(),
#                         value=ir.IrVarRef(name="v", binding=ir.Binding.PARAM, type=_STRING),
#                         kind=ir.AssignKind.DEEP,
#                     ),
#                     ir.IrAssign(
#                         name="hasKey",
#                         self_root=True,
#                         chain=(),
#                         value=ir.IrBoolLit(value=True, type=_BOOL),
#                         kind=ir.AssignKind.VALUE,
#                     ),
#                     _ok(),
#                 ),
#             ),
#             ev(
#                 "putString",
#                 (ir.IrParam(name="v", type=_STRING),),
#                 self._dispatch(c, "putString", _STRING),
#             ),
#             ev(
#                 "putNumber",
#                 (ir.IrParam(name="v", type=_NUMBER),),
#                 self._dispatch(c, "putNumber", _NUMBER),
#             ),
#           ev("putBool", (ir.IrParam(name="v", type=_BOOL),), self._dispatch(c, "putBool", _BOOL)),
#             ev("putNull", (), self._put_null(c)),
#             ev("beginObject", (), self._begin_object(c)),
#             ev("endObject", (), self._end_object(c)),
#             ev("beginArray", (), self._begin_array(c)),
#             ev("endArray", (), self._end_array(c)),
#             # result(): seal — RESTORE, then MOVE the instance out. On a RESTORE
#             # failure the partial instance is never handed over; it dies with the
#             # sink, so there is nothing to leak (proved in experiment E1b, 0 bytes).
#             ir.IrMethod(
#                 name="result",
#                 params=(),
#                 return_type=target_t,
#                 return_name="value",
#                 extra_returns=(ir.IrParam(name="status", type=STATUS),),
#                 is_pipe_return=True,
#                 pipe_info=ir.PipeInfo(
#                     slot_types=(target_t, STATUS), ref_flags=(False, False), status_idx=1
#                 ),
#                 is_modify=True,
#                 body=self._result_body(c, target_t),
#             ),
#         ]
#         fields = [
#             ir.IrField(name="target", type=target_t, is_internal=True),
#             ir.IrField(name="pendingKey", type=_STRING, is_internal=True),
#             ir.IrField(name="hasKey", type=_BOOL, is_internal=True),
#             ir.IrField(name="__strict", type=_BOOL, is_internal=True),  # strict mode
#             ir.IrField(name="__seen", type=_INT32, is_internal=True),  # strict-mode mask
#             ir.IrField(name="__sd", type=_INT32, is_internal=True),
#         ]
#         if arrays:
#             fields.append(ir.IrField(name="__ak", type=_INT32, is_internal=True))
#         if children:
#             fields.append(ir.IrField(name="__ck", type=_INT32, is_internal=True))
#             fields.append(ir.IrField(name="__cd", type=_INT32, is_internal=True))
#             for f in children:
#                 _, csid, _ = self._child_slot(f)
#                 fields.append(
#                     ir.IrField(
#                         name=_child_field(f),
#                         type=ResolvedType(TypeKind.CLASS, csid),
#                         is_internal=True,
#                     )
#                 )
#         return ir.IrClass(
#             id=sink_id,
#             fields=tuple(fields),
#             init=init,
#             extra_inits=(),
#             methods=tuple(methods),
#             extends=_SINK_BASE,
#             is_internal=True,
#             is_final=True,
#         )
#
#     def _result_body(self, c, target_t) -> tuple:
#       """Does:    builds the body of the sink's `result()`: the strict missing-key check, RESTORE,
#                  then MOVE the target out.
#         When:    sink_class.
#         Expects: c: the IrClass. target_t: its type.
#         Returns: the statements. When `__seen` is tracked, a strict sink whose mask is incomplete
#                 sets `status` to FAILURE("parseStrict[<T>]: missing required key") and returns it;
#                  a RESTORE FAILURE is returned through `status` likewise.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#
#         The missing-field check runs BEFORE RESTORE: a missing key is fatal regardless of what
#         RESTORE would compute from the defaulted value. `result()` is a pipe-return
#         (`T | STATUS`), so a FAILURE must ride the named STATUS slot, not a bare `RETURN FAILURE`,
#         which the pipe machinery would push into slot 0.
#         """
#         target = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="target", type=target_t)
#         # Strict MISSING-field check, BEFORE RESTORE (a missing key is fatal
#         # regardless of what RESTORE would compute from the defaulted value).
#         # `IF (.__strict AND ((.__seen BAND full) != full)) { RETURN FAILURE }`.
#         missing: tuple = ()
#         if self._seen_tracked(c):
#             mask = self._seen_full_mask(c)
#             incomplete = _cmp(
#                 "!=",
#                 ir.IrBinary(op="BAND", left=_self_int("__seen"), right=_int(mask), type=_INT32),
#                 _int(mask),
#             )
#            cond = ir.IrBinary(op="AND", left=_self_bool("__strict"), right=incomplete, type=_BOOL)
#             # `result()` is a pipe-return (`T | STATUS`) — a FAILURE must ride the
#             # named STATUS slot, not a bare `RETURN FAILURE` (which the pipe machinery
#             # would push into slot 0). Mirror the RESTORE-failure block below.
#             missing = (
#                 _then(
#                     cond,
#                     (
#                         ir.IrAssign(
#                             name="status",
#                             self_root=False,
#                             chain=(),
#                             value=ir.IrStatusLit(
#                                 kind=ir.StatusKind.FAILURE,
#                                msg=_string_lit(f"parseStrict[{c.id.name}]: missing required key"),
#                                 type=STATUS,
#                             ),
#                             kind=ir.AssignKind.VALUE,
#                         ),
#                         ir.IrReturn(
#                            value=ir.IrVarRef(name="status", binding=ir.Binding.LOCAL, type=STATUS)
#                         ),
#                     ),
#                 ),
#             )
#         st = ir.IrVarRef(name="_rs", binding=ir.Binding.LOCAL, type=STATUS)
#         restore = ir.IrCall(
#             recv=target,
#             kind=ir.CallKind.INSTANCE,
#             callee=_mid(owner=c.id, name="RESTORE", params=(), returns=(STATUS,)),
#             args=(),
#             type=STATUS,
#         )
#         fail = ir.IrIf(
#             clauses=(
#                 ir.IrClause(
#                     cond=ir.IrIsStatus(subject=st, kind=ir.StatusKind.FAILURE, type=_BOOL),
#                     body=(
#                         ir.IrAssign(
#                             name="status",
#                             self_root=False,
#                             chain=(),
#                             value=st,
#                             kind=ir.AssignKind.VALUE,
#                         ),
#                         ir.IrReturn(
#                            value=ir.IrVarRef(name="status", binding=ir.Binding.LOCAL, type=STATUS)
#                         ),
#                     ),
#                 ),
#             )
#         )
#         return missing + (
#             ir.IrLet(name="_rs", type=STATUS, kind=ir.AssignKind.VALUE, init=restore),
#             fail,
#             ir.IrAssign(
#                 name="value", self_root=False, chain=(), value=target, kind=ir.AssignKind.DEEP
#             ),  # MOVE out of the field
#             ir.IrReturn(value=ir.IrVarRef(name="value", binding=ir.Binding.LOCAL, type=target_t)),
#         )
#
#     def codec_namespace(self, c: ir.IrClass, reader_id) -> ir.IrNamespace:
#         """Does:    builds `NAMESPACE T__Codec { parse / parseStrict (String) RETURNS (T | STATUS)
#                  }`, the drive loop.
#         When:    _synthesize, for each top-level parse target.
#         Expects: c: the IrClass. reader_id: the JsonReader TypeId.
#        Returns: the IrNamespace with the two methods. Each creates the sink and the reader, drives
#                  `Reconstructor.read`, returns its FAILURE, then takes the sink's `result()`.
#         Mutates: nothing
#         Fails:   a FAILURE from the sink's `result()` is reported as "parse[<T>]: RESTORE rejected
#                  the document", whatever the sink's own message was.
#         Errors:  never
#
#         A namespace is its natural home: it has no instance, which is exactly right for a
#         stateless entry point, and it cannot live on T (no T instance exists yet). (It could
#         live on the sink — the sink can pass ITSELF to `read` — but the namespace is the cleaner
#         home.)
#
#         Both entry points share one drive loop and one `T__Sink`; they differ ONLY by the
#         `strict` flag passed to `CREATE T__Sink(strict)`. `parse` is lenient (unknown key
#         skipped, missing key defaulted); `parseStrict` rejects either (serde
#         `deny_unknown_fields` + required fields).
#         """
#         target_t = ResolvedType(TypeKind.CLASS, c.id)
#         sink_id = TypeId(_sink_name(c), c.id.namespace, c.id.module)
#         sink_t = ResolvedType(TypeKind.CLASS, sink_id)
#         reader_t = ResolvedType(TypeKind.CLASS, reader_id)
#
#         text = ir.IrVarRef(name="text", binding=ir.Binding.PARAM, type=_STRING)
#         # The sink and reader are bound as their CONCRETE types and passed straight
#         # into the interface params (`read(Serializer)`) — a borrowed class
#         # param is a base pointer. No interface-typed local, no concrete-type recovery.
#         sink = ir.IrVarRef(name="_sink", binding=ir.Binding.LOCAL, type=sink_t)
#         rdr = ir.IrVarRef(name="_r", binding=ir.Binding.LOCAL, type=reader_t)
#         st = ir.IrVarRef(name="_st", binding=ir.Binding.LOCAL, type=STATUS)
#
#         drive = ir.IrCall(
#             recv=rdr,
#             kind=ir.CallKind.INSTANCE,
#             callee=_mid(
#                 owner=TypeId("Reconstructor", "", "ENVZN"),
#                 name="read",
#                 params=(_SERIALIZER,),
#                 returns=(STATUS,),
#             ),
#             args=(sink,),
#             type=STATUS,
#         )
#         fail = ir.IrIf(
#             clauses=(
#                 ir.IrClause(
#                     cond=ir.IrIsStatus(subject=st, kind=ir.StatusKind.FAILURE, type=_BOOL),
#                     body=(
#                         ir.IrAssign(
#                             name="status",
#                             self_root=False,
#                             chain=(),
#                             value=st,
#                             kind=ir.AssignKind.VALUE,
#                         ),
#                         ir.IrReturn(
#                            value=ir.IrVarRef(name="status", binding=ir.Binding.LOCAL, type=STATUS)
#                         ),
#                     ),
#                 ),
#             )
#         )
#         # IF _sink->result() THEN { value := $=  RETURN (value) }
#         res_call = ir.IrCall(
#             recv=sink,
#             kind=ir.CallKind.INSTANCE,
#             callee=_mid(owner=sink_id, name="result", params=(), returns=(target_t, STATUS)),
#             args=(),
#             type=target_t,
#         )
#         pipe = ir.IrPipeIf(
#             temp_name="__pipe_1",
#             call=res_call,
#             status_slot=1,
#             then_body=(
#                 ir.IrAssign(
#                     name="value",
#                     self_root=False,
#                     chain=(),
#                     value=ir.IrPipeRead(
#                         temp_name="__pipe_1",
#                         slot_kind=ir.PipeSlotKind.SLOT,
#                         slot_index=0,
#                         type=target_t,
#                     ),
#                     kind=ir.AssignKind.DEEP,
#                 ),
#                 ir.IrReturn(
#                     value=ir.IrVarRef(name="value", binding=ir.Binding.LOCAL, type=target_t)
#                 ),
#             ),
#             else_body=(
#                 ir.IrAssign(
#                     name="status",
#                     self_root=False,
#                     chain=(),
#                     value=ir.IrStatusLit(
#                         kind=ir.StatusKind.FAILURE,
#                         msg=_string_lit(f"parse[{c.id.name}]: RESTORE rejected the document"),
#                         type=STATUS,
#                     ),
#                     kind=ir.AssignKind.VALUE,
#                 ),
#                 ir.IrReturn(
#                     value=ir.IrVarRef(name="status", binding=ir.Binding.LOCAL, type=STATUS)
#                 ),
#             ),
#         )
#
#         def method(name: str, strict: bool) -> ir.IrMethod:
#             """Does:    builds one entry point of the codec namespace.
#             When:    codec_namespace, for `parse` (lenient) and `parseStrict` (strict).
#             Expects: name: the method name. strict: the flag passed to the sink's INIT.
#            Returns: the pipe-returning IrMethod `(String text) RETURNS (T value | STATUS status)`.
#             Mutates: nothing
#             Fails:   never
#             Errors:  never
#             """
#             body = (
#                 ir.IrLet(
#                     name="_sink",
#                     type=sink_t,
#                     kind=ir.AssignKind.DEEP,
#                     init=ir.IrCreate(
#                         cls=sink_id,
#                         type_args=(),
#                         args=(ir.IrBoolLit(value=strict, type=_BOOL),),
#                         type=sink_t,
#                     ),
#                 ),
#                 ir.IrLet(
#                     name="_r",
#                     type=reader_t,
#                     kind=ir.AssignKind.DEEP,
#                     init=ir.IrCreate(cls=reader_id, type_args=(), args=(text,), type=reader_t),
#                 ),
#                 ir.IrLet(name="_st", type=STATUS, kind=ir.AssignKind.VALUE, init=drive),
#                 fail,
#                 pipe,
#             )
#             return ir.IrMethod(
#                 name=name,
#                 params=(ir.IrParam(name="text", type=_STRING),),
#                 return_type=target_t,
#                 return_name="value",
#                 extra_returns=(ir.IrParam(name="status", type=STATUS),),
#                 is_pipe_return=True,
#                 pipe_info=ir.PipeInfo(
#                     slot_types=(target_t, STATUS), ref_flags=(False, False), status_idx=1
#                 ),
#                 body=body,
#             )
#
#         return ir.IrNamespace(
#             id=TypeId(_codec_ns_name(c), c.id.namespace, c.id.module),
#             methods=(method("parse", False), method("parseStrict", True)),
#         )
#
#     def pair_sink_class(self, t, info) -> ir.IrClass:
#         """Does:    builds `INTERNAL CLASS <Enum>__PairSink`, the reconstruct sink for an enum's
#                  `{"name":"HIGH","value":2}` pair.
#         When:    _synthesize, once per enum a sinkable type reconstructs.
#         Expects: t: the enum type. info: its EnumInfo.
#         Returns: the FINAL INTERNAL IrClass, EXTENDS `_SINK_BASE`. `result()` resolves the name
#                  first, then the value, and fails with "parse[<Enum>]: no case matches the
#                  serialized name or value".
#         Mutates: nothing
#         Fails:   a `value` that does not narrow to int32, or a registry without `number AS int32`,
#                  leaves `__value` at 0 (drift-lenient).
#         Errors:  never
#
#         It captures the two scalar keys, then `result()` reconstructs NAME-FIRST-THEN-VALUE via
#         the kernel `EnumReflection` (so a renamed case recovers by value, a reordered one by
#         name). The parent's begin/endObject delegation drives it exactly like a nested-class
#         child; only `result()` yields a VALUE rather than an object.
#
#         The parent consumes the pair's own `{`/`}`, so this sink only ever sees the inner
#         `putKey`/`put*` events — begin/end are no-op SUCCESS stubs the Serializer contract still
#         requires.
#         """
#         sink_id = self._pair_sink_id(t)
#         enum_t = self._enum_type(t)
#         name_read = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="__name", type=_STRING)
#         value_read = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="__value", type=_INT32)
#         pending = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="pendingKey", type=_STRING)
#         has_key = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="hasKey", type=_BOOL)
#         clear_key = ir.IrAssign(
#             name="hasKey",
#             self_root=True,
#             chain=(),
#             value=ir.IrBoolLit(value=False, type=_BOOL),
#             kind=ir.AssignKind.VALUE,
#         )
#
#         init = ir.IrInit(
#             params=(),
#             body=(
#                 ir.IrAssign(
#                     name="__name",
#                     self_root=True,
#                     chain=(),
#                     value=_string_lit(""),
#                     kind=ir.AssignKind.DEEP,
#                 ),
#                 _set_int("__value", _int(0)),
#                 ir.IrAssign(
#                     name="pendingKey",
#                     self_root=True,
#                     chain=(),
#                     value=_string_lit(""),
#                     kind=ir.AssignKind.DEEP,
#                 ),
#                 ir.IrAssign(
#                     name="hasKey",
#                     self_root=True,
#                     chain=(),
#                     value=ir.IrBoolLit(value=False, type=_BOOL),
#                     kind=ir.AssignKind.VALUE,
#                 ),
#             ),
#         )
#
#         def ev(name, params, body):
#             """Does:    builds one MODIFY event method of the enum pair sink, returning STATUS.
#             When:    pair_sink_class, for each event and its begin/end stubs.
#             Expects: name: the event name. params: its IrParams. body: its statements.
#             Returns: the IrMethod.
#             Mutates: nothing
#             Fails:   never
#             Errors:  never
#             """
#             return ir.IrMethod(
#                 name=name,
#                 params=params,
#                 return_type=STATUS,
#                 return_name="",
#                 body=body,
#                 is_modify=True,
#             )
#
#         v_str = ir.IrVarRef(name="v", binding=ir.Binding.PARAM, type=_STRING)
#         put_key = ev(
#             "putKey",
#             (ir.IrParam(name="v", type=_STRING),),
#             (
#                 ir.IrAssign(
#                     name="pendingKey",
#                     self_root=True,
#                     chain=(),
#                     value=v_str,
#                     kind=ir.AssignKind.DEEP,
#                 ),
#                 ir.IrAssign(
#                     name="hasKey",
#                     self_root=True,
#                     chain=(),
#                     value=ir.IrBoolLit(value=True, type=_BOOL),
#                     kind=ir.AssignKind.VALUE,
#                 ),
#                 _ok(),
#             ),
#         )
#         # putString — the "name" arm.
#         put_string = ev(
#             "putString",
#             (ir.IrParam(name="v", type=_STRING),),
#             (
#                 ir.IrIf(
#                     clauses=(
#                         ir.IrClause(
#                             cond=has_key,
#                             body=(
#                                 clear_key,
#                                 ir.IrIf(
#                                     clauses=(
#                                         ir.IrClause(
#                                             cond=_equals(pending, "name"),
#                                             body=(
#                                                 ir.IrAssign(
#                                                     name="__name",
#                                                     self_root=True,
#                                                     chain=(),
#                                                     value=v_str,
#                                                     kind=ir.AssignKind.DEEP,
#                                                 ),
#                                             ),
#                                         ),
#                                     )
#                                 ),
#                             ),
#                         ),
#                     )
#                 ),
#                 _ok(),
#             ),
#         )
#         # putNumber — the "value" arm. The wire `number` narrows to int32 through the
#         # registered `number AS int32`; a non-integral value just leaves the default
#         # (drift-lenient), and `result()` then falls back to the name / fails.
#         v_num = ir.IrVarRef(name="v", binding=ir.Binding.PARAM, type=_NUMBER)
#         entry = self.conv.get(("number", "int32"))
#         if entry is not None:
#             store_value: tuple = (
#                 ir.IrPipeIf(
#                     temp_name="__env",
#                     status_slot=1,
#                     call=ir.IrConvert(
#                         kind="AS",
#                         value=v_num,
#                         conv_ns=entry["ns"],
#                         conv_fn=entry["fn"],
#                         fallible=True,
#                         type=_INT32,
#                     ),
#                     then_body=(
#                         ir.IrAssign(
#                             name="__value",
#                             self_root=True,
#                             chain=(),
#                             value=ir.IrPipeRead(
#                                 temp_name="__env",
#                                 slot_kind=ir.PipeSlotKind.SLOT,
#                                 slot_index=0,
#                                 type=_INT32,
#                             ),
#                             kind=ir.AssignKind.VALUE,
#                         ),
#                     ),
#                     else_body=(),
#                 ),
#             )
#         else:
#             store_value = ()
#         put_number = ev(
#             "putNumber",
#             (ir.IrParam(name="v", type=_NUMBER),),
#             (
#                 ir.IrIf(
#                     clauses=(
#                         ir.IrClause(
#                             cond=has_key,
#                             body=(
#                                 clear_key,
#                                 ir.IrIf(
#                                     clauses=(
#                                         ir.IrClause(
#                                             cond=_equals(pending, "value"), body=store_value
#                                         ),
#                                     )
#                                 ),
#                             ),
#                         ),
#                     )
#                 ),
#                 _ok(),
#             ),
#         )
#         # A null / bool value for either key just leaves the default.
#         put_bool = ev("putBool", (ir.IrParam(name="v", type=_BOOL),), (clear_key, _ok()))
#         put_null = ev("putNull", (), (clear_key, _ok()))
#         # begin/end never fire (the parent owns the pair's braces) — SUCCESS stubs.
#         stub = lambda nm: ev(nm, (), (_ok(),))  # noqa: E731
#
#         # result() — name first, then value.
#         val_local = ir.IrVarRef(name="value", binding=ir.Binding.LOCAL, type=enum_t)
#
#         def _take(slot_temp) -> tuple:
#             """Does:    builds the success arm of an EnumReflection lookup: cast the found ordinal
#                      to the enum, store it in `value`, return it.
#             When:    pair_sink_class, for the by-name and by-value lookups.
#             Expects: slot_temp: the pipe temp holding the lookup's result.
#             Returns: the two statements.
#             Mutates: nothing
#             Fails:   never
#             Errors:  never
#             """
#             return (
#                 ir.IrAssign(
#                     name="value",
#                     self_root=False,
#                     chain=(),
#                     value=ir.IrPrimCast(
#                         value=ir.IrPipeRead(
#                             temp_name=slot_temp,
#                             slot_kind=ir.PipeSlotKind.SLOT,
#                             slot_index=0,
#                             type=_INT32,
#                         ),
#                         type=enum_t,
#                     ),
#                     kind=ir.AssignKind.VALUE,
#                 ),
#                 ir.IrReturn(value=val_local),
#             )
#
#         by_value = ir.IrPipeIf(
#             temp_name="__rv",
#             status_slot=1,
#             call=ir.IrCall(
#                 recv=None,
#                 kind=ir.CallKind.QUALIFIED,
#                 callee=_mid(
#                     owner=_ENUMREFL_ID,
#                     name="checkValue",
#                     params=(self.enumkind_arr_t, _INT32),
#                     returns=(_INT32, STATUS),
#                 ),
#                 args=(self._enum_cases_lit(t, info), value_read),
#                 type=_INT32,
#             ),
#             then_body=_take("__rv"),
#             else_body=(
#                 ir.IrAssign(
#                     name="status",
#                     self_root=False,
#                     chain=(),
#                     value=ir.IrStatusLit(
#                         kind=ir.StatusKind.FAILURE,
#                         msg=_string_lit(
#                             f"parse[{t.decl.name}]: no case matches the serialized name or value"
#                         ),
#                         type=STATUS,
#                     ),
#                     kind=ir.AssignKind.VALUE,
#                 ),
#                 ir.IrReturn(
#                     value=ir.IrVarRef(name="status", binding=ir.Binding.LOCAL, type=STATUS)
#                 ),
#             ),
#         )
#         by_name = ir.IrPipeIf(
#             temp_name="__rn",
#             status_slot=1,
#             call=ir.IrCall(
#                 recv=None,
#                 kind=ir.CallKind.QUALIFIED,
#                 callee=_mid(
#                     owner=_ENUMREFL_ID,
#                     name="valueForName",
#                     params=(self.enumkind_arr_t, _STRING),
#                     returns=(_INT32, STATUS),
#                 ),
#                 args=(self._enum_cases_lit(t, info), name_read),
#                 type=_INT32,
#             ),
#             then_body=_take("__rn"),
#             else_body=(by_value,),
#         )
#         result = ir.IrMethod(
#             name="result",
#             params=(),
#             return_type=enum_t,
#             return_name="value",
#             extra_returns=(ir.IrParam(name="status", type=STATUS),),
#             is_pipe_return=True,
#             pipe_info=ir.PipeInfo(
#                 slot_types=(enum_t, STATUS), ref_flags=(False, False), status_idx=1
#             ),
#             is_modify=True,
#             body=(by_name,),
#         )
#
#         return ir.IrClass(
#             id=sink_id,
#             fields=(
#                 ir.IrField(name="__name", type=_STRING, is_internal=True),
#                 ir.IrField(name="__value", type=_INT32, is_internal=True),
#                 ir.IrField(name="pendingKey", type=_STRING, is_internal=True),
#                 ir.IrField(name="hasKey", type=_BOOL, is_internal=True),
#             ),
#             init=init,
#             extra_inits=(),
#             methods=(
#                 put_key,
#                 put_string,
#                 put_number,
#                 put_bool,
#                 put_null,
#                 stub("beginObject"),
#                 stub("endObject"),
#                 stub("beginArray"),
#                 stub("endArray"),
#                 result,
#             ),
#             extends=_SINK_BASE,
#             is_internal=True,
#             is_final=True,
#         )
#
#     def complex_pair_sink_class(self, t) -> ir.IrClass:
#         """Does:    builds `INTERNAL CLASS Complex__PairSink`, the reconstruct sink for a
#                  `complex`'s `{"re":…,"im":…}` pair.
#         When:    _synthesize, once when a sinkable type has a complex field.
#         Expects: t: the complex type.
#         Returns: the FINAL INTERNAL IrClass, EXTENDS `_SINK_BASE`; its `result()` never fails.
#         Mutates: nothing
#         Fails:   a component key that is missing, or carries a non-number, leaves that component 0
#                  (drift-lenient).
#         Errors:  AssertionError when the Complex value-class has no declaration: a compiler bug,
#                  never a user error.
#
#         It captures the two `number` keys, then `result()` builds the value through the SAME node
#         the `real + coeff im` literal lowers to (`IrCreate(Complex, (re, imag))`) — total, since a
#         complex from two numbers never fails. Driven by the parent's begin/endObject delegation
#         exactly like the enum pair sink; the constructor it lowers to lives only in the emitted
#         C++, never in a `.ev`.
#         """
#         sink_id = self._pair_sink_id(t)
#         complex_t = self.complex_t
#         re_read = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="__re", type=_NUMBER)
#         im_read = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="__im", type=_NUMBER)
#         pending = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="pendingKey", type=_STRING)
#         has_key = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="hasKey", type=_BOOL)
#         clear_key = ir.IrAssign(
#             name="hasKey",
#             self_root=True,
#             chain=(),
#             value=ir.IrBoolLit(value=False, type=_BOOL),
#             kind=ir.AssignKind.VALUE,
#         )
#
#         def _zero():
#             """Does:    builds the `number` zero a component starts at: the widen node build_ir
#                      uses.
#             When:    complex_pair_sink_class's INIT, for `__re` and `__im`.
#             Expects: nothing.
#             Returns: an IrCreate of Number around an int64 cast of 0.
#             Mutates: nothing
#             Fails:   never
#             Errors:  never
#             """
#             # `number __re = 0` — the widen node build_ir uses; the Number ctor it
#             # lowers to appears only in the emitted C++.
#             return self._widen_number(ir.IrIntLit(value=0, type=_INT32), _INT32)
#
#         init = ir.IrInit(
#             params=(),
#             body=(
#                 ir.IrAssign(
#                     name="__re", self_root=True, chain=(), value=_zero(), kind=ir.AssignKind.VALUE
#                 ),
#                 ir.IrAssign(
#                     name="__im", self_root=True, chain=(), value=_zero(), kind=ir.AssignKind.VALUE
#                 ),
#                 ir.IrAssign(
#                     name="pendingKey",
#                     self_root=True,
#                     chain=(),
#                     value=_string_lit(""),
#                     kind=ir.AssignKind.DEEP,
#                 ),
#                 ir.IrAssign(
#                     name="hasKey",
#                     self_root=True,
#                     chain=(),
#                     value=ir.IrBoolLit(value=False, type=_BOOL),
#                     kind=ir.AssignKind.VALUE,
#                 ),
#             ),
#         )
#
#         def ev(name, params, body):
#             """Does:    builds one MODIFY event method of the complex pair sink, returning STATUS.
#             When:    complex_pair_sink_class, for each event and its begin/end stubs.
#             Expects: name: the event name. params: its IrParams. body: its statements.
#             Returns: the IrMethod.
#             Mutates: nothing
#             Fails:   never
#             Errors:  never
#             """
#             return ir.IrMethod(
#                 name=name,
#                 params=params,
#                 return_type=STATUS,
#                 return_name="",
#                 body=body,
#                 is_modify=True,
#             )
#
#         v_str = ir.IrVarRef(name="v", binding=ir.Binding.PARAM, type=_STRING)
#         put_key = ev(
#             "putKey",
#             (ir.IrParam(name="v", type=_STRING),),
#             (
#                 ir.IrAssign(
#                     name="pendingKey",
#                     self_root=True,
#                     chain=(),
#                     value=v_str,
#                     kind=ir.AssignKind.DEEP,
#                 ),
#                 ir.IrAssign(
#                     name="hasKey",
#                     self_root=True,
#                     chain=(),
#                     value=ir.IrBoolLit(value=True, type=_BOOL),
#                     kind=ir.AssignKind.VALUE,
#                 ),
#                 _ok(),
#             ),
#         )
#         v_num = ir.IrVarRef(name="v", binding=ir.Binding.PARAM, type=_NUMBER)
#
#         def _store(field, key_name):
#             """Does:    builds `IF .pendingKey->equals(key) { .field = v }`.
#             When:    complex_pair_sink_class's putNumber, for `re` and `im`.
#             Expects: field: the component field (`__re` / `__im`). key_name: the JSON key.
#             Returns: the IrIf.
#             Mutates: nothing
#             Fails:   never
#             Errors:  never
#             """
#             return ir.IrIf(
#                 clauses=(
#                     ir.IrClause(
#                         cond=_equals(pending, key_name),
#                         body=(
#                             ir.IrAssign(
#                                 name=field,
#                                 self_root=True,
#                                 chain=(),
#                                 value=v_num,
#                                 kind=ir.AssignKind.VALUE,
#                             ),
#                         ),
#                     ),
#                 )
#             )
#
#         # putNumber — the "re"/"im" arms. A number under either key is stored; any
#         # other key just leaves the default (drift-lenient).
#         put_number = ev(
#             "putNumber",
#             (ir.IrParam(name="v", type=_NUMBER),),
#             (
#                 ir.IrIf(
#                     clauses=(
#                         ir.IrClause(
#                             cond=has_key,
#                             body=(
#                                 clear_key,
#                                 _store("__re", "re"),
#                                 _store("__im", "im"),
#                             ),
#                         ),
#                     )
#                 ),
#                 _ok(),
#             ),
#         )
#         # A string / bool / null value for a component key is drift — leave the default.
#         put_string = ev("putString", (ir.IrParam(name="v", type=_STRING),), (clear_key, _ok()))
#         put_bool = ev("putBool", (ir.IrParam(name="v", type=_BOOL),), (clear_key, _ok()))
#         put_null = ev("putNull", (), (clear_key, _ok()))
#         stub = lambda nm: ev(nm, (), (_ok(),))  # noqa: E731
#
#         # result() — build the complex from the two captured numbers (total).
#         cdecl = self.complex_cls.decl
#         assert cdecl is not None  # a resolved Complex value-class
#         build = ir.IrCreate(cls=cdecl, type_args=(), args=(re_read, im_read), type=complex_t)
#         result = ir.IrMethod(
#             name="result",
#             params=(),
#             return_type=complex_t,
#             return_name="value",
#             extra_returns=(ir.IrParam(name="status", type=STATUS),),
#             is_pipe_return=True,
#             pipe_info=ir.PipeInfo(
#                 slot_types=(complex_t, STATUS), ref_flags=(False, False), status_idx=1
#             ),
#             is_modify=True,
#             body=(
#                 ir.IrAssign(
#                     name="value", self_root=False, chain=(), value=build, kind=ir.AssignKind.VALUE
#                 ),
#                 ir.IrReturn(
#                     value=ir.IrVarRef(name="value", binding=ir.Binding.LOCAL, type=complex_t)
#                 ),
#             ),
#         )
#
#         return ir.IrClass(
#             id=sink_id,
#             fields=(
#                 ir.IrField(name="__re", type=_NUMBER, is_internal=True),
#                 ir.IrField(name="__im", type=_NUMBER, is_internal=True),
#                 ir.IrField(name="pendingKey", type=_STRING, is_internal=True),
#                 ir.IrField(name="hasKey", type=_BOOL, is_internal=True),
#             ),
#             init=init,
#             extra_inits=(),
#             methods=(
#                 put_key,
#                 put_string,
#                 put_number,
#                 put_bool,
#                 put_null,
#                 stub("beginObject"),
#                 stub("endObject"),
#                 stub("beginArray"),
#                 stub("endArray"),
#                 result,
#             ),
#             extends=_SINK_BASE,
#             is_internal=True,
#             is_final=True,
#         )
#
#     def group_sink_class(self, t, info) -> ir.IrClass:
#         """Does:    builds `INTERNAL CLASS <Group>__GroupSink`, which reconstructs an
#                  externally-tagged GROUP value `{"Member": {…}}`.
#         When:    _synthesize, once per GROUP a sinkable type's field names, before that type's own
#                  sink.
#         Expects: t: the GROUP type. info: its GroupInfo (unused).
#        Returns: the FINAL INTERNAL IrClass, EXTENDS `_SINK_BASE`, with `INIT(boolean strict)`. Its
#                 `result()` fails with "parse[<Group>]: the tag named no member" when no member was
#                  sealed.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#
#         It records the single tag key, then on the member's `beginObject` dispatches on that
#         RUNTIME tag to open the matching member's own sink, forwards the member's events to it,
#         and on the sealing `endObject` moves the rebuilt member into the group variant. Driven by
#         the parent's begin/endObject delegation exactly like a class child; only its internals
#         fan out per member (v1: all-class groups). The strict flag rides down into each member's
#         sink, so strictness covers the whole tree.
#         """
#         sink_id = self._group_sink_id(t)
#         members = self._group_members(t)  # [(name, member CLASS type), …]
#         group_t = t
#
#         def gc(name):
#             """Does:    names the group sink's slot for one member's sink: `__gc_<name>`.
#             When:    group_sink_class and its `forward`.
#             Expects: name: the member name.
#             Returns: the slot name.
#             Mutates: nothing
#             Fails:   never
#             Errors:  never
#             """
#             return f"__gc_{name}"
#
#         def which_gt0():
#             """Does:    builds `.__which > 0`, the test that a member's sink is open.
#             When:    group_sink_class and its `scalar`, guarding every forwarded event.
#             Expects: nothing.
#             Returns: the boolean IrBinary.
#             Mutates: nothing
#             Fails:   never
#             Errors:  never
#             """
#             return _cmp(">", _self_int("__which"), _int(0))
#
#         tag_read = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="__tag", type=_STRING)
#         has_key = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="hasKey", type=_BOOL)
#         has_done = ir.IrFieldRead(obj=ir.IrSelf(type=None), field="__done", type=_BOOL)
#         clear_key = ir.IrAssign(
#             name="hasKey",
#             self_root=True,
#             chain=(),
#             value=ir.IrBoolLit(value=False, type=_BOOL),
#             kind=ir.AssignKind.VALUE,
#         )
#
#         def forward(event, args, params):
#             """Does:    builds `IF (.__which == i) { RETURN .__gc_Mi->event(…) }`, one arm per
#                      member.
#             When:    group_sink_class and its `scalar`, for every event while a member is open.
#             Expects: event: the Serializer event. args: its argument expressions. params: their
#                      types.
#             Returns: the arms, as a tuple.
#             Mutates: nothing
#             Fails:   never
#             Errors:  never
#             """
#             out = []
#             for idx, (name, m_t) in enumerate(members, start=1):
#                 sid = _sink_id_for(m_t.decl)
#                 recv = ir.IrFieldRead(
#                   obj=ir.IrSelf(type=None), field=gc(name), type=ResolvedType(TypeKind.CLASS, sid)
#                 )
#                 out.append(
#                     _then(
#                         _cmp("==", _self_int("__which"), _int(idx)),
#                         (
#                             ir.IrReturn(
#                                 value=ir.IrCall(
#                                     recv=recv,
#                                     kind=ir.CallKind.INSTANCE,
#                                     callee=_mid(
#                                         owner=sid, name=event, params=params, returns=(STATUS,)
#                                     ),
#                                     args=args,
#                                     type=STATUS,
#                                 )
#                             ),
#                         ),
#                     )
#                 )
#             return tuple(out)
#
#         # INIT(boolean strict) — the flag rides down from the parent sink into
#         # each member's own object sink, so strictness covers the whole tree.
#         init_body: list = [
#             ir.IrAssign(
#                 name="__tag",
#                 self_root=True,
#                 chain=(),
#                 value=_string_lit(""),
#                 kind=ir.AssignKind.DEEP,
#             ),
#             ir.IrAssign(
#                 name="hasKey",
#                 self_root=True,
#                 chain=(),
#                 value=ir.IrBoolLit(value=False, type=_BOOL),
#                 kind=ir.AssignKind.VALUE,
#             ),
#             ir.IrAssign(
#                 name="__strict",
#                 self_root=True,
#                 chain=(),
#                 value=ir.IrVarRef(name="strict", binding=ir.Binding.PARAM, type=_BOOL),
#                 kind=ir.AssignKind.VALUE,
#             ),
#             _set_int("__which", _int(0)),
#             _set_int("__gd", _int(0)),
#             ir.IrAssign(
#                 name="__done",
#                 self_root=True,
#                 chain=(),
#                 value=ir.IrBoolLit(value=False, type=_BOOL),
#                 kind=ir.AssignKind.VALUE,
#             ),
#         ]
#         for name, m_t in members:
#             sid = _sink_id_for(m_t.decl)
#             init_body.append(
#                 ir.IrAssign(
#                     name=gc(name),
#                     self_root=True,
#                     chain=(),
#                     value=ir.IrEmpty(type=ResolvedType(TypeKind.CLASS, sid)),
#                     kind=ir.AssignKind.VALUE,
#                 )
#             )
#         init = ir.IrInit(params=(ir.IrParam(name="strict", type=_BOOL),), body=tuple(init_body))
#
#         def ev(name, params, body):
#             """Does:    builds one MODIFY event method of the group sink, returning STATUS.
#             When:    group_sink_class and its `scalar`.
#             Expects: name: the event name. params: its IrParams. body: its statements.
#             Returns: the IrMethod.
#             Mutates: nothing
#             Fails:   never
#             Errors:  never
#             """
#             return ir.IrMethod(
#                 name=name,
#                 params=params,
#                 return_type=STATUS,
#                 return_name="",
#                 body=body,
#                 is_modify=True,
#             )
#
#         v_str = ir.IrVarRef(name="v", binding=ir.Binding.PARAM, type=_STRING)
#         put_key = ev(
#             "putKey",
#             (ir.IrParam(name="v", type=_STRING),),
#             (_then(which_gt0(), forward("putKey", (v_str,), (_STRING,))),)
#             + (
#                 ir.IrAssign(
#                     name="__tag", self_root=True, chain=(), value=v_str, kind=ir.AssignKind.DEEP
#                 ),
#                 ir.IrAssign(
#                     name="hasKey",
#                     self_root=True,
#                     chain=(),
#                     value=ir.IrBoolLit(value=True, type=_BOOL),
#                     kind=ir.AssignKind.VALUE,
#                 ),
#                 _ok(),
#             ),
#         )
#
#         def scalar(event, vt):
#             """Does:    builds a scalar event of the group sink: forward to the open member, else
#                      SUCCESS.
#             When:    group_sink_class, for putString, putNumber and putBool.
#             Expects: event: the event name. vt: its value type.
#             Returns: the IrMethod.
#             Mutates: nothing
#             Fails:   never
#             Errors:  never
#             """
#             v = ir.IrVarRef(name="v", binding=ir.Binding.PARAM, type=vt)
#             return ev(
#                 event,
#                 (ir.IrParam(name="v", type=vt),),
#                 (
#                     _then(which_gt0(), forward(event, (v,), (vt,))),
#                     _ok(),
#                 ),
#             )
#
#         put_string = scalar("putString", _STRING)
#         put_number = scalar("putNumber", _NUMBER)
#         put_bool = scalar("putBool", _BOOL)
#         put_null = ev(
#             "putNull",
#             (),
#             (
#                 _then(which_gt0(), forward("putNull", (), ())),
#                 _ok(),
#             ),
#         )
#
#         # beginObject: inside a member → deepen + forward; else open the tagged member.
#         open_arms = []
#         for idx, (name, m_t) in enumerate(members, start=1):
#             sid = _sink_id_for(m_t.decl)
#             open_arms.append(
#                 _then(
#                     _equals(tag_read, name),
#                     (
#                         ir.IrAssign(
#                             name=gc(name),
#                             self_root=True,
#                             chain=(),
#                             value=ir.IrCreate(
#                                 cls=sid,
#                                 type_args=(),
#                                 args=(_self_bool("__strict"),),
#                                 type=ResolvedType(TypeKind.CLASS, sid),
#                             ),
#                             kind=ir.AssignKind.DEEP,
#                         ),
#                         _set_int("__which", _int(idx)),
#                         _set_int("__gd", _int(1)),
#                         _ok(),
#                     ),
#                 )
#             )
#         begin_object = ev(
#             "beginObject",
#             (),
#             (
#                 _then(
#                     which_gt0(),
#                     (
#                         _set_int(
#                             "__gd",
#                           ir.IrBinary(op="+", left=_self_int("__gd"), right=_int(1), type=_INT32),
#                         ),
#                     )
#                     + forward("beginObject", (), ()),
#                 ),
#                 _then(has_key, (clear_key,) + tuple(open_arms) + (_ok(),)),
#                 _ok(),
#             ),
#         )
#
#         # endObject: `__gd` hits 0 on the member's own closing brace → seal it.
#         seal_arms = []
#         for idx, (name, m_t) in enumerate(members, start=1):
#             sid = _sink_id_for(m_t.decl)
#             recv = ir.IrFieldRead(
#                 obj=ir.IrSelf(type=None), field=gc(name), type=ResolvedType(TypeKind.CLASS, sid)
#             )
#             tmp = f"__gseal_{name}"
#             pipe = ir.IrPipeIf(
#                 temp_name=tmp,
#                 status_slot=1,
#                 call=ir.IrCall(
#                     recv=recv,
#                     kind=ir.CallKind.INSTANCE,
#                     callee=_mid(owner=sid, name="result", params=(), returns=(m_t, STATUS)),
#                     args=(),
#                     type=m_t,
#                 ),
#                 then_body=(
#                     # member → the group variant (the emitter wraps the member).
#                     ir.IrAssign(
#                         name="__result",
#                         self_root=True,
#                         chain=(),
#                         value=ir.IrPipeRead(
#                             temp_name=tmp, slot_kind=ir.PipeSlotKind.SLOT, slot_index=0, type=m_t
#                         ),
#                         kind=ir.AssignKind.DEEP,
#                     ),
#                     ir.IrAssign(
#                         name="__done",
#                         self_root=True,
#                         chain=(),
#                         value=ir.IrBoolLit(value=True, type=_BOOL),
#                         kind=ir.AssignKind.VALUE,
#                     ),
#                     ir.IrAssign(
#                         name=gc(name),
#                         self_root=True,
#                         chain=(),
#                         value=ir.IrEmpty(type=ResolvedType(TypeKind.CLASS, sid)),
#                         kind=ir.AssignKind.DEEP,
#                     ),
#                     _set_int("__which", _int(0)),
#                     _ok(),
#                 ),
#                 else_body=(
#                     ir.IrReturn(
#                         value=ir.IrStatusLit(
#                             kind=ir.StatusKind.FAILURE,
#                             msg=ir.IrPipeRead(
#                                 temp_name=tmp,
#                                 slot_kind=ir.PipeSlotKind.STATUS_MSG,
#                                 slot_index=1,
#                                 type=_STRING,
#                             ),
#                             type=STATUS,
#                         )
#                     ),
#                 ),
#             )
#             seal_arms.append(_then(_cmp("==", _self_int("__which"), _int(idx)), (pipe,)))
#         end_object = ev(
#             "endObject",
#             (),
#             (
#                 _then(
#                     which_gt0(),
#                     (
#                         _set_int(
#                             "__gd",
#                           ir.IrBinary(op="-", left=_self_int("__gd"), right=_int(1), type=_INT32),
#                         ),
#                         _then(_cmp("==", _self_int("__gd"), _int(0)), tuple(seal_arms)),
#                     )
#                     + forward("endObject", (), ()),
#                 ),
#                 _ok(),
#             ),
#         )
#         begin_array = ev(
#             "beginArray", (), (_then(which_gt0(), forward("beginArray", (), ())), _ok())
#         )
#         end_array = ev("endArray", (), (_then(which_gt0(), forward("endArray", (), ())), _ok()))
#
#         # result() — hand over the reconstructed variant, or FAILURE if the tag
#         # named no member.
#         result = ir.IrMethod(
#             name="result",
#             params=(),
#             return_type=group_t,
#             return_name="value",
#             extra_returns=(ir.IrParam(name="status", type=STATUS),),
#             is_pipe_return=True,
#             pipe_info=ir.PipeInfo(
#                 slot_types=(group_t, STATUS), ref_flags=(False, False), status_idx=1
#             ),
#             is_modify=True,
#             body=(
#                 _then(
#                     has_done,
#                     (
#                         ir.IrAssign(
#                             name="value",
#                             self_root=False,
#                             chain=(),
#                             value=ir.IrFieldRead(
#                                 obj=ir.IrSelf(type=None), field="__result", type=group_t
#                             ),
#                             kind=ir.AssignKind.DEEP,
#                         ),
#                         ir.IrReturn(
#                            value=ir.IrVarRef(name="value", binding=ir.Binding.LOCAL, type=group_t)
#                         ),
#                     ),
#                 ),
#                 ir.IrAssign(
#                     name="status",
#                     self_root=False,
#                     chain=(),
#                     value=ir.IrStatusLit(
#                         kind=ir.StatusKind.FAILURE,
#                         msg=_string_lit(f"parse[{t.decl.name}]: the tag named no member"),
#                         type=STATUS,
#                     ),
#                     kind=ir.AssignKind.VALUE,
#                 ),
#                 ir.IrReturn(
#                     value=ir.IrVarRef(name="status", binding=ir.Binding.LOCAL, type=STATUS)
#                 ),
#             ),
#         )
#
#         fields = [
#             ir.IrField(name="__tag", type=_STRING, is_internal=True),
#             ir.IrField(name="hasKey", type=_BOOL, is_internal=True),
#             ir.IrField(name="__strict", type=_BOOL, is_internal=True),  # strict mode
#             ir.IrField(name="__which", type=_INT32, is_internal=True),
#             ir.IrField(name="__gd", type=_INT32, is_internal=True),
#             ir.IrField(name="__done", type=_BOOL, is_internal=True),
#             ir.IrField(name="__result", type=group_t, is_internal=True),
#         ]
#         for name, m_t in members:
#             sid = _sink_id_for(m_t.decl)
#             fields.append(
#                ir.IrField(name=gc(name), type=ResolvedType(TypeKind.CLASS, sid), is_internal=True)
#             )
#         return ir.IrClass(
#             id=sink_id,
#             fields=tuple(fields),
#             init=init,
#             extra_inits=(),
#             methods=(
#                 put_key,
#                 put_string,
#                 put_number,
#                 put_bool,
#                 put_null,
#                 begin_object,
#                 end_object,
#                 begin_array,
#                 end_array,
#                 result,
#             ),
#             extends=_SINK_BASE,
#             is_internal=True,
#             is_final=True,
#         )
#
#     def serialize_body(self, c: ir.IrClass) -> tuple | None:
#         """Does:    builds the body of `serialize(Serializer s)`: `beginObject`, per codec field
#                  `putKey` + `put*`, `endObject`, `RETURN (SUCCESS)`.
#         When:    _synthesize, filling an injected empty `serialize` stub.
#         Expects: c: the IrClass.
#         Returns: the statements; None when any field cannot be emitted.
#         Mutates: nothing
#         Fails:   returns None for a shape synthesis cannot emit yet, and the stub is dropped.
#         Errors:  never
#         """
#         sink = ir.IrVarRef(name="s", binding=ir.Binding.PARAM, type=_SERIALIZER)
#         stmts: list = [ir.IrExprStmt(expr=_sink_call(sink, "beginObject", (), ()))]
#
#         for f in self._codec_fields(c):
#             put = self._put_field(f, sink)
#             if put is None:
#                 return None  # a shape synthesis cannot emit yet
#             stmts.extend(put)
#
#         stmts.append(ir.IrExprStmt(expr=_sink_call(sink, "endObject", (), ())))
#         stmts.append(ir.IrReturn(value=ir.IrStatusLit(kind=ir.StatusKind.SUCCESS, type=STATUS)))
#         return tuple(stmts)
#
#
# def _parse_targets(root: IrModule) -> set:
#     """Does:    collects the types named at a `Codec.parse[T]` / `parseStrict[T]` site.
#     When:    _synthesize.
#     Expects: root: the module's IR.
#     Returns: the set of type names. The type argument is on `IrCall.type_args` — carried,
#              fully-resolved, since abbf23cb.
#     Mutates: nothing
#     Fails:   reads only class methods and INIT bodies, so a call in a namespace is not found.
#     Errors:  never
#     """
#     out: set = set()
#
#     def walk(n):
#         """Does:    walks one node and every dataclass under it, recording each parse call's type
#                  argument.
#         When:    _parse_targets, on each statement, and itself recursively.
#         Expects: n: an IR node.
#         Returns: nothing
#         Mutates: the enclosing `out` set.
#         Fails:   never
#         Errors:  never
#         """
#         if (
#             isinstance(n, ir.IrCall)
#             and n.callee.name in ("parse", "parseStrict")
#             and getattr(n, "type_args", None)
#         ):
#             t = n.type_args[0]
#             if t.decl is not None:
#                 out.add(t.decl.name)
#         for f in getattr(n, "__dataclass_fields__", {}):
#             v = getattr(n, f, None)
#             if isinstance(v, (tuple, list)):
#                 for x in v:
#                     if hasattr(x, "__dataclass_fields__"):
#                         walk(x)
#             elif hasattr(v, "__dataclass_fields__"):
#                 walk(v)
#
#     for c in root.classes:
#         for m in c.methods:
#             for st in m.body:
#                 walk(st)
#         if c.init is not None:
#             for st in c.init.body:
#                 walk(st)
#     return out
#
#
# def _rewrite_parse_calls(root: IrModule, targets: set) -> IrModule:
#     """Does:    points every `Codec.parse[T](text)` / `parseStrict[T]` call whose T got a codec at
#              the synthesized `T__Codec::parse` / `parseStrict`.
#     When:    _synthesize, after the codec namespaces are added.
#     Expects: root: the module's IR. targets: the names of the types with a codec namespace.
#     Returns: the rebuilt module.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#
#     The facade in `Json/src/Codec.ev` is a stub returning FAILURE — a dependency's method
#     body cannot be synthesized into, and a generic body could not name a per-type sink
#     anyway. So the CALL is redirected instead: same surface, same pipe-XOR shape, now backed
#     by the real codec.
#     """
#
#     def fix(n):
#         """Does:    rewrites one node when it is a parse call to redirect.
#         When:    _map_exprs, which applies it to every node.
#         Expects: n: an IR node.
#         Returns: a copy of the IrCall with no receiver, no type_args and the codec namespace's
#                  MethodId, keeping the method name (`parse` and `parseStrict` are distinct entry
#                  points); otherwise `n` itself.
#         Mutates: nothing
#         Fails:   never
#         Errors:  never
#         """
#         if isinstance(n, ir.IrCall):
#             if (
#                 n.callee.name in ("parse", "parseStrict")
#                 and getattr(n, "type_args", None)
#                 and n.type_args[0].decl is not None
#                 and n.type_args[0].decl.name in targets
#             ):
#                 t = n.type_args[0]
#                 tid = t.decl
#                 # Preserve the method name — `parse` and `parseStrict` are distinct
#                 # entry points on the synthesized codec namespace.
#                 return dc.replace(
#                     n,
#                     recv=None,
#                     type_args=(),
#                     callee=_mid(
#                         owner=TypeId(_codec_ns_name_from(tid), tid.namespace, tid.module),
#                         name=n.callee.name,
#                         params=(_STRING,),
#                         returns=(t, STATUS),
#                     ),
#                 )
#         return n
#
#     return _map_exprs(root, fix)
#
#
# def _codec_ns_name_from(tid) -> str:
#     """Does:    names the parse namespace from a type id: `<T>__Codec`.
#     When:    _rewrite_parse_calls.fix.
#     Expects: tid: the TypeId.
#     Returns: the name string.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#     """
#     return f"{tid.name}__Codec"
#
#
# def _map_exprs(root: IrModule, fn):
#     """Does:    rewrites every node in every class method and INIT body, bottom-up (the tree is
#              frozen, so changed nodes are rebuilt with `dc.replace`).
#     When:    _rewrite_parse_calls.
#     Expects: root: the module's IR. fn: the per-node rewrite, given each node after its children.
#     Returns: the rebuilt module; every class is rebuilt even when nothing in it changed.
#     Mutates: nothing
#     Fails:   never
#     Errors:  none of its own; an error raised by `fn` propagates.
#
#     Namespace bodies are not rewritten, and a child held in a list (rather than a tuple) is
#     not descended into.
#     """
#
#     def rew(n):
#         """Does:    rewrites one node's dataclass and tuple children, then the node itself through
#                  `fn`.
#         When:    _map_exprs, on each statement, and itself recursively.
#         Expects: n: any value; a non-dataclass passes through.
#         Returns: the rewritten node; `n` itself for a non-dataclass.
#         Mutates: nothing
#         Fails:   never
#         Errors:  none of its own; an error raised by `fn` propagates.
#         """
#         if not hasattr(n, "__dataclass_fields__"):
#             return n
#         changed = {}
#         for f in n.__dataclass_fields__:
#             v = getattr(n, f, None)
#             if isinstance(v, tuple):
#                 nv = tuple(rew(x) if hasattr(x, "__dataclass_fields__") else x for x in v)
#                 if nv != v:
#                     changed[f] = nv
#             elif hasattr(v, "__dataclass_fields__"):
#                 nv = rew(v)
#                 if nv is not v:
#                     changed[f] = nv
#         if changed:
#             n = dc.replace(n, **changed)
#         return fn(n)
#
#     new_classes = []
#     for c in root.classes:
#         ms = tuple(dc.replace(m, body=tuple(rew(s) for s in m.body)) for m in c.methods)
#         init = (
#             dc.replace(c.init, body=tuple(rew(s) for s in c.init.body))
#             if c.init is not None
#             else None
#         )
#         new_classes.append(dc.replace(c, methods=ms, init=init))
#     return dc.replace(root, classes=tuple(new_classes))
#
#
# def synthesize_codecs(root: IrModule, u, conv_registry=None, resolve=None) -> IrModule:
#   """Does:    fills the bodies of the injected codec signatures and drops the ones nothing called.
#     When:    no live caller: AUTO codec bodies are written in Envzn before analysis
#              (analyze/auto_codec.py). tests/test_translate_requests_1019.py imports the
#              module to test `_mid`.
#   Expects: root: the module's IR. u: the type universe. conv_registry: the conversion registry, or
#              None. resolve: the builder's declared-signature resolver, `resolve(owner, name,
#              arg_types)`, or None.
#     Returns: a rebuilt module (the IR is frozen — `dc.replace`, the `drop_insertion.py` pattern).
#     Mutates: the module global `_RESOLVE`, set to `resolve` for the call and reset to None
#              afterwards, even when synthesis raises.
#     Fails:   never
#     Errors:  none of its own; an error during synthesis propagates.
#
#     Every synthesized call takes its MethodId from `resolve` (see `_mid`).
#     """
#     global _RESOLVE
#     _RESOLVE = resolve
#     try:
#         return _synthesize(root, u, conv_registry)
#     finally:
#         _RESOLVE = None
#
#
# def _synthesize(root: IrModule, u, conv_registry=None) -> IrModule:
#     """Does:    runs the codec synthesis for one module: serialize and toJson bodies, injectors,
#              sinks and parse namespaces for the types the module uses, then redirects the parse
#              calls.
#     When:    synthesize_codecs.
#   Expects: root: the module's IR. u: the type universe. conv_registry: the conversion registry, or
#              None.
#    Returns: the rebuilt module: unused codec stubs stripped, the new sinks appended to the classes
#              (pair sinks first, then in post-order), the codec namespaces appended to the
#            namespaces. When nothing calls a codec and nothing parses, only the stubs are stripped.
#     Mutates: nothing
#     Fails:   builds no sink or namespace without a Json dependency (no JsonReader); drops a stub
#              whose shape cannot be synthesized yet.
#     Errors:  never
#     """
#     seed_called = _called_codec_owners(root)
#     targets = _parse_targets(root)
#     if not seed_called and not targets:
#         return _strip_all_codecs(root)
#
#     by_name = {c.id.name: c for c in root.classes}
#     synth = _Synth(u, by_name, conv_registry or {})
#
#     # A codec is only as reachable as the type graph under it. A nested
#     # object's `serialize` is CALLED by its owner's, and its sink is CREATED by its
#     # owner's, so the whole reachable set needs bodies — not just the types a call
#     # site names.
#     called = synth.reachable(seed_called)
#
#     # RECONSTRUCT. Every `Codec.parse[T]` target, and every type
#     # reachable below it, gets: injectors ON T (the sink cannot write T's privates)
#     # and a `T__Sink` state machine. Only the TOP-LEVEL target gets a `T__Codec`
#     # namespace — that is the drive loop, and only it is entered from a call site.
#     new_sinks: list = []
#     new_namespaces: list = []
#     ok_targets: set = set()
#     if targets and synth.jr_id is not None:
#         roots = [n for n in sorted(targets) if n in by_name and synth.is_sinkable(by_name[n])]
#         # a child sink is a FIELD of its parent's, so it must be complete first
#         group_built: set = set()
#         for name in _post_order(synth, roots):
#             c = by_name[name]
#             # A GROUP sink FIELDS its member sinks (already emitted — the members are
#             # earlier in post-order) and is itself FIELDED by this parent's sink, so
#             # emit it here, right before the parent's own sink.
#             for f in synth._codec_fields(c):
#                 ginfo = synth._group_child(f.type)
#                 if ginfo is None:
#                     continue
#                 gkey = synth._group_sink_id(f.type).name
#                 if gkey not in group_built:
#                     # Requested by the field that names the GROUP — this module's
#                     # own source, where the GROUP decl may live in a dependency.
#                     new_sinks.append(
#                         fill_empty_spans(synth.group_sink_class(f.type, ginfo), f.span)
#                     )
#                     group_built.add(gkey)
#             sink = synth.sink_class(c)
#             if sink is None:
#                 continue  # a shape synthesis cannot express yet
#             new_sinks.append(fill_empty_spans(sink, c.span))
#             ok_targets.add(name)
#         for name in roots:
#             new_namespaces.append(
#                 fill_empty_spans(
#                     synth.codec_namespace(by_name[name], synth.jr_id), by_name[name].span
#                 )
#             )
#     new_classes = []
#     for c in root.classes:
#         # A parse-only target has no `serialize` call site, so it is not in
#         # `called` — but it still needs its injectors.
#         if c.id.name not in called and c.id.name not in ok_targets:
#             new_classes.append(_strip_codecs(c))
#             continue
#         methods = []
#         for m in c.methods:
#             if m.name == "serialize" and not m.body:
#                 body = synth.serialize_body(c)
#                 if body is None:
#                     continue  # unsupported shape — drop the stub
#                 methods.append(fill_empty_spans(dc.replace(m, body=body), c.span))
#             elif m.name == "toJson" and not m.body:
#                 if synth.jw_id is None or c.id.name not in seed_called:
#                     continue  # no Json dep, or a nested type nobody calls
#                     # `toJson` ON — its `serialize` is the reachable part
#                methods.append(fill_empty_spans(dc.replace(m, body=synth.to_json_body(c)), c.span))
#             else:
#                 methods.append(m)
#         # The per-field injectors live ON the type.
#         if c.id.name in ok_targets:
#             methods.extend(fill_empty_spans(m, c.span) for m in synth.injectors(c))
#         new_classes.append(dc.replace(c, methods=tuple(methods)))
#
#     # One PAIR sink per object-shape value cell any sinkable type reconstructs:
#     # `<Enum>__PairSink` per enum, one `Complex__PairSink` for `complex`. They are
#     # leaves (no child sinks of their own) and are FIELDED by the parent sinks that
#     # own the cell, so they must be DECLARED FIRST — prepend them to `new_sinks`.
#     pair_sinks: dict = {}
#     for name in ok_targets:
#         for f in synth._codec_fields(by_name[name]):
#             kind = synth._pair_child(f.type)
#             if kind is None:
#                 continue
#             key = synth._pair_sink_id(f.type).name
#             if key in pair_sinks:
#                 continue
#             if kind == "enum":
#                 pair_sinks[key] = fill_empty_spans(
#                     synth.pair_sink_class(f.type, synth._pair_enum(f.type)), f.span
#                 )
#             elif kind == "complex":
#                 pair_sinks[key] = fill_empty_spans(synth.complex_pair_sink_class(f.type), f.span)
#     new_sinks = list(pair_sinks.values()) + new_sinks
#
#     root = dc.replace(
#         root,
#         classes=tuple(new_classes) + tuple(new_sinks),
#         namespaces=root.namespaces + tuple(new_namespaces),
#     )
#     ns_targets = {ns.id.name[: -len("__Codec")] for ns in new_namespaces}
#     if ns_targets:
#         root = _rewrite_parse_calls(root, ns_targets)
#     return root
#
#
# def _post_order(synth: _Synth, roots: list) -> list:
#     """Does:    orders the parse roots and every class under them children before parents.
#     When:    _synthesize, before building the sinks.
#     Expects: synth: the synthesizer. roots: the parse-target class names.
#     Returns: the class names, each once; a type-graph cycle is broken at the first revisit.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#
#     A child sink is a FIELD of its parent's, so its class must be complete by the time the
#     parent's is emitted.
#     """
#     out: list = []
#     seen: set = set()
#
#     def visit(name: str):
#         """Does:    visits one class: its child classes and GROUP members first, then itself.
#         When:    _post_order, on each root, and itself recursively.
#         Expects: name: a class name in `synth.by_name`.
#         Returns: nothing
#         Mutates: the enclosing `out` list and `seen` set.
#         Fails:   does nothing for a name already seen.
#         Errors:  never
#         """
#         if name in seen:
#             return  # also breaks a type-graph cycle
#         seen.add(name)
#         c = synth.by_name[name]
#         for f in synth.child_fields(c):
#             child = synth.child_class(f.type)
#             if child is not None:
#                 visit(child.id.name)
#             ginfo = synth._group_child(f.type)
#             if ginfo is not None:  # a GROUP's members are children too
#                 for m in ginfo.members:
#                     if m.name in synth.by_name:
#                         visit(m.name)
#         out.append(name)
#
#     for r in roots:
#         visit(r)
#     return out
#
#
# def _called_codec_owners(root: IrModule) -> set:
#     """Does:    collects the types whose codec is actually USED: the owner of every `serialize` or
#              `toJson` call.
#     When:    _synthesize.
#     Expects: root: the module's IR.
#     Returns: the set of owner names.
#     Mutates: nothing
#     Fails:   reads only class methods and INIT bodies, so a call in a namespace is not found.
#     Errors:  never
#
#     One specialization per type that a call site names, never a codec for a type nobody
#     serializes (dispatch iii).
#     """
#     owners: set = set()
#
#     def walk(n):
#        """Does:    walks one node and every dataclass under it, recording each codec call's owner.
#         When:    _called_codec_owners, on each statement, and itself recursively.
#         Expects: n: an IR node.
#         Returns: nothing
#         Mutates: the enclosing `owners` set.
#         Fails:   never
#         Errors:  never
#         """
#         if isinstance(n, ir.IrCall) and n.callee.name in ("serialize", "toJson"):
#             if n.callee.owner is not None:
#                 owners.add(n.callee.owner.name)
#         for f in getattr(n, "__dataclass_fields__", {}):
#             v = getattr(n, f, None)
#             if isinstance(v, (tuple, list)):
#                 for x in v:
#                     if hasattr(x, "__dataclass_fields__"):
#                         walk(x)
#             elif hasattr(v, "__dataclass_fields__"):
#                 walk(v)
#
#     for c in root.classes:
#         for m in c.methods:
#             for s in m.body:
#                 walk(s)
#         if c.init is not None:
#             for s in c.init.body:
#                 walk(s)
#     return owners
#
#
# def _strip_codecs(c: ir.IrClass) -> ir.IrClass:
#     """Does:    removes a class's injected-but-unused codec signatures: an empty `serialize` or
#              `toJson`.
#     When:    _synthesize and _strip_all_codecs.
#     Expects: c: the IrClass.
#     Returns: a copy without those methods; `c` itself when it had none.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#
#     An empty body would emit as C++ with no return.
#     """
#     keep = tuple(m for m in c.methods if not (m.name in ("serialize", "toJson") and not m.body))
#     return c if len(keep) == len(c.methods) else dc.replace(c, methods=keep)
#
#
# def _strip_all_codecs(root: IrModule) -> IrModule:
#     """Does:    strips the unused codec signatures from every class of a module.
#     When:    _synthesize, when nothing calls a codec and nothing parses.
#     Expects: root: the module's IR.
#     Returns: the rebuilt module.
#     Mutates: nothing
#     Fails:   never
#     Errors:  never
#     """
#     return dc.replace(root, classes=tuple(_strip_codecs(c) for c in root.classes))
