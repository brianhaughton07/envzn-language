# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/debug_dump.py — DebugDumpMixin — SNAPSHOT / STACKTRACE and the
# ASSERT / UNREACHABLE! failure dump, lowered to ordinary EvIR.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# The debug output is a statement list carried on the node (`dump`), built here
# UNCONDITIONALLY: the EvIR is target-independent (evir/module.py), so build_ir
# cannot know whether `-debug` is on. Each backend decides whether to emit it.
#
# Every line is a call into the kernel's `NAMESPACE DebugDump` (kernel/src/
# DebugDump.ev) — `CallKind.NAMESPACE`, its arguments built the way this phase
# builds the same SOURCE expression. A binding read, a field read, `x IS VALID`
# and `d INTO String` are lowered from a synthesized AST node through
# `lower_expr`, so they are exactly the nodes a developer's source would
# produce, and every later pass (shape transitions, coerce_stamp, arg ops,
# symbols, foreign ops) stamps them as it stamps source.
#
# A CALL is the exception: this phase names its callee by declaration
# (`_dd_declared`) and never asks a resolver. The analyzer records the callee of
# every call in source (`program.call_resolutions`); a call written here, after
# the analyzer, has no record, and the only alternative is a second resolver in
# build_ir. None is needed: each callee is one declaration, found by name and
# arity — `DebugDump`'s methods do not overload, and `size()` / `toString()`
# take no arguments.
#
# The per-type rendering is a port of the C++ emitter's retired SNAPSHOT renderer:
# the same categories, in the same order, with the same text.
from __future__ import annotations

import dataclasses as _dc
from typing import TYPE_CHECKING

from compiler.common import primitives
from compiler.common.instance_names import instance_template, written_type
from compiler.common.ast_nodes import (
    ConvertExpr as _AstConvertExpr,
    FieldAccess as _AstFieldAccess,
    IsValidExpr as _AstIsValidExpr,
    SelfRef as _AstSelfRef,
    StringLit as _AstStringLit,
    TypeRef as _AstTypeRef,
    VarRef as _AstVarRef,
)
from compiler.common.resolved_type import RefShape, TypeKind, ValueShape
from compiler.common.spans import stamp_like
from compiler.common.type_resolution import resolve_typeref
from compiler.evir.value_shape import classify_value_shape

from .. import nodes as ir
from ..facts import MethodId
from .support import _span

if TYPE_CHECKING:
    from ._surface import _BuilderSurface

    _MixinBase = _BuilderSurface
else:
    _MixinBase = object


# The kernel namespace the generated calls target, and the module declaring it.
_DUMP_NAMESPACE = "DebugDump"
_DUMP_MODULE = "ENVZN"

_TEXT_TYPES = frozenset({"String", "DynamicString"})
_SEQ_TYPES = frozenset({"LinkedList", "Array", "Stack", "Queue", "Deque", "SortedList", "Set"})
_MAP_TYPES = frozenset({"ChainedHashDictionary", "RedBlackTreeDictionary", "Dictionary"})
_MAX_DEPTH = 4
_PAD = "  "


def _head_name(t) -> str:
    """Does:    names the head of a type, wrappers peeled: the emitter's `_snapshot_type_name`,
             unchanged.
    When:    _source_name, _written_name, _dump_value (to find a root class) and _dd_pin.
    Expects: t: a ResolvedType.
    Returns: the head declaration's name; "?" when the head has no declaration. A template
             instance's is its MANGLED name (`_EV_IM5ENVZN10LinkedListA5int32E`): the
             key its declaration is found by, never what a reader is shown (_source_name
             and _written_name are that).
    Mutates: nothing.
    Fails:   answers "?" for a head with no declaration.
    Errors:  never.
    """
    h = t.head if t.is_wrapper else t
    return h.decl.name if h.decl is not None else "?"


def _source_name(t) -> str:
    """Does:    names `t`'s head as the SOURCE writes it: a template instance's template
             (`LinkedList`), else the head name.
    When:    _written_name, and _dump_value, which shows it on a SNAPSHOT line and uses it to
             decide whether `t` is text or a collection.
    Expects: t: a ResolvedType.
    Returns: the template name for an instance; otherwise _head_name's answer, "?" included.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    name = _head_name(t)
    it = instance_template(name)
    return it[1] if it is not None else name


def _written_name(t) -> str:
    """Does:    spells `t` as the source writes it, arguments included: `LinkedList[int32]`.
    When:    _dump_value, for the type shown after `@` on a SNAPSHOT line.
    Expects: t: a ResolvedType.
    Returns: for a template instance with a type symbol (`ENVZN:LinkedList[int32]`), the
             unqualified written type read from that symbol; otherwise the source head name
             followed by `[a,b]` over `t.args` when it has any, as before.
    Mutates: nothing.
    Fails:   falls back to the head-and-args spelling when the symbol cannot be read
             (written_type raises ValueError).
    Errors:  never.
    """
    h = t.head if t.is_wrapper else t
    if instance_template(_head_name(t)) is not None and getattr(h, "symbol", None):
        try:
            return written_type(h.symbol, qualified=False)
        except ValueError:
            pass
    ps = t.args or ()
    return _source_name(t) + (("[" + ",".join(_source_name(p) for p in ps) + "]") if ps else "")


class DebugDumpMixin(_MixinBase):
    # ── entry points (called from lower_stmt) ──────────────────────────────
    def _dump_snapshot(self, s, bindings) -> "tuple[ir.IrStmt, ...]":
        """Does:    builds IrSnapshot.dump: the header line, then a line per binding.
        When:    lower_stmt's _lower_SnapshotStmt.
        Expects: s: the SnapshotStmt AST node. bindings: the in-scope IrBindings, from
                 _capture_scope.
        Returns: the DebugDump call statements as a tuple: `DebugDump.header("<file>:<line>")`,
                 with ` in LABEL <chain>` added inside a labelled loop or block, then each
                 binding's lines; () when _dump_enabled is False.
        Mutates: nothing.
        Fails:   returns () when the dump is disabled.
        Errors:  none of its own; an error lowering a synthesized read propagates, and
                 AssertionError when DebugDump lacks a method it calls: a compiler bug, never a
                 user error.
        """
        if not self._dump_enabled():
            return ()
        sp = _span(s)
        chain = self._label_chain_text()
        at = f"{self._dump_file(sp.file)}:{sp.line}" + (f" in LABEL {chain}" if chain else "")
        out = [self._dd_call(s, "header", (self._dd_text(s, at),))]
        out += self._dump_bindings(s, bindings)
        return tuple(out)

    def _dump_file(self, path: str) -> str:
        """Does:    names the header's file relative to the module's source base, never as an
                 absolute path, which would bake the machine into the `.evir` as a literal.
        When:    _dump_snapshot, building the header line.
        Expects: path: the statement span's file, absolute, relative or "".
        Returns: "<source>" for an empty path; the path relative to self._dump_src_base when the
                 base is set and the path is absolute; otherwise an absolute path's own file name,
                 or a relative path unchanged.
        Mutates: nothing.
        Fails:   falls back to the file name when relpath raises ValueError (no common root).
        Errors:  never.
        """
        import os

        base = getattr(self, "_dump_src_base", "")
        if not path:
            return "<source>"
        if base and os.path.isabs(path):
            try:
                return os.path.relpath(path, base)
            except ValueError:
                pass
        return os.path.basename(path) if os.path.isabs(path) else path

    def _dump_failure(self, s, bindings) -> "tuple[ir.IrStmt, ...]":
        """Does:    builds IrAssert.dump / IrUnreachable.dump: the scope, then the shadow stack.
        When:    lower_stmt's _lower_AssertStmt and _lower_UnreachableStmt.
        Expects: s: the AssertStmt or UnreachableStmt AST node. bindings: the in-scope
                 IrBindings, from _capture_scope.
        Returns: the statements as a tuple: a `  --- scope at failure ---` line, each binding's
                 lines, then `DebugDump.stack()`; () when _dump_enabled is False.
        Mutates: nothing.
        Fails:   returns () when the dump is disabled.
        Errors:  none of its own; an error lowering a synthesized read propagates, and
                 AssertionError when DebugDump lacks a method it calls: a compiler bug, never a
                 user error.
        """
        if not self._dump_enabled():
            return ()
        out = [self._dd_line(s, "  --- scope at failure ---")]
        out += self._dump_bindings(s, bindings)
        out.append(self._dd_call(s, "stack", ()))
        return tuple(out)

    def _dump_stacktrace(self, s) -> "tuple[ir.IrStmt, ...]":
        """Does:    builds IrStacktrace.dump: the lexical LABEL chain (when inside one), then the
                 shadow stack.
        When:    lower_stmt's _lower_StacktraceStmt.
        Expects: s: the StacktraceStmt AST node.
        Returns: the statements as a tuple: a `LABEL <chain>` line when the statement sits inside
                 a labelled loop or block, then `DebugDump.stack()`; () when _dump_enabled is
                 False.
        Mutates: nothing.
        Fails:   returns () when the dump is disabled.
        Errors:  none of its own; AssertionError when DebugDump lacks a method it calls: a
                 compiler bug, never a user error.

        The chain is LEXICAL (where in the method this statement sits) and the stack DYNAMIC
        (who called whom), so both are printed.
        """
        if not self._dump_enabled():
            return ()
        chain = self._label_chain_text()
        out = [self._dd_line(s, f"LABEL {chain}")] if chain else []
        out.append(self._dd_call(s, "stack", ()))
        return tuple(out)

    # ── the lexical LABEL chain (pushed by builder.lower_stmt) ─────────────
    def _label_chain_text(self) -> str:
        """Does:    renders the lexical LABEL chain as `outer > inner`.
        When:    _dump_snapshot and _dump_stacktrace; builder.lower_stmt pushes and pops the chain.
        Expects: nothing; it reads self._label_chain.
        Returns: the labels joined by ` > `, outermost first; "" outside every labelled loop or
                 block.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        return " > ".join(getattr(self, "_label_chain", ()) or ())

    # ── gating ─────────────────────────────────────────────────────────────
    def _dump_namespace_id(self):
        """Does:    finds the universe's own TypeId for the kernel's `DebugDump` namespace, never
                 a hand-built one (a hand-built id misses the universe key).
        When:    _dump_enabled, and _dd_call for the owner of every generated call.
        Expects: nothing; it reads self.u.
        Returns: the TypeId; None when this build's world has no such namespace in module ENVZN.
        Mutates: nothing.
        Fails:   returns None when the kernel's DebugDump is not in the universe.
        Errors:  never.
        """
        tid = self.u.type_id(_DUMP_NAMESPACE)
        if tid.module != _DUMP_MODULE or not self.u.is_namespace(tid):
            return None
        return tid

    def _dump_enabled(self) -> bool:
        """Does:    decides whether a debug dump is built at all.
        When:    _dump_snapshot, _dump_failure and _dump_stacktrace, first.
        Expects: nothing; it reads self.u and self._cur_class.
        Returns: False when the world has no kernel DebugDump to call (a bare unit-test snippet
                 built without the kernel: there is then nothing for a backend to emit), and False
                 inside the kernel's DebugDump itself (its own lines must not dump); True
                 otherwise, including inside a class of another module that is also named
                 DebugDump.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if self._dump_namespace_id() is None:
            return False
        cur = getattr(self, "_cur_class", None)
        if cur is not None and getattr(cur, "name", None) == _DUMP_NAMESPACE:
            return self.u.type_id(cur.name).module != _DUMP_MODULE
        return True

    # ── node construction ──────────────────────────────────────────────────
    def _dd_stamp(self, node):
        """Does:    stamps a synthesized node with the value shape `lower_expr` stamps on every
                 expression it builds.
        When:    _dd_declared_call and _dd_pin, on the nodes they build directly.
        Expects: node: a newly built IR expression.
        Returns: the node itself when its shape is VALUE, otherwise a copy carrying
                 `value_shape`.
        Mutates: nothing; the input node is never changed.
        Fails:   never.
        Errors:  never.
        """
        shape = classify_value_shape(node, self.u, ctx=self)
        if shape is not ValueShape.VALUE:
            node = _dc.replace(node, value_shape=shape)
        return node

    def _dd_ast(self, node, s):
        """Does:    positions a synthesized AST node at the statement it serves.
        When:    _dd_lower, and _dump_bindings / _dump_value, on each read node they build.
        Expects: node: a synthesized AST node. s: the debug statement's AST node.
        Returns: `node` itself, stamped.
        Mutates: node: its source file and line/column fields, set from `s` (stamp_like).
        Fails:   leaves `node` unpositioned when `s` has no line.
        Errors:  never.

        Every node is stamped where it is CREATED (stamp_like positions one node, not its
        children), so a read nested in a field access or a call still names a line.
        """
        return stamp_like(node, s)

    def _dd_lower(self, ast_node, s):
        """Does:    lowers a synthesized SOURCE expression through the ordinary path.
        When:    every debug_dump site that needs a value: text, binding reads, IS VALID tests,
                 `.re` / `.imag` reads, `INTO String`, and a method call's receiver.
        Expects: ast_node: a synthesized AST expression. s: the debug statement's AST node.
        Returns: the IR expression lower_expr builds for it.
        Mutates: ast_node: positioned at `s` (see _dd_ast).
        Fails:   never.
        Errors:  none of its own; an error in lower_expr (IrBuildError for an untyped node)
                 propagates.
        """
        return self.lower_expr(self._dd_ast(ast_node, s))

    def _dd_text(self, s, text: str):
        """Does:    builds a String literal, the way a source String literal is built.
        When:    _dump_snapshot (the header), _dd_line, _dump_value (a count's header and unit)
                 and _dd_labels.
        Expects: s: the debug statement's AST node. text: the literal's value.
        Returns: the lowered String literal expression.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error in lower_expr propagates.
        """
        return self._dd_lower(_AstStringLit(value=text), s)

    def _dd_call(self, s, name: str, args) -> "ir.IrExprStmt":
        """Does:    builds `DebugDump.<name>(args)` as a statement, as `_lower_MethodCallExpr`
                 builds a source call on a NAMESPACE receiver.
        When:    every generated dump line: _dump_snapshot (header), _dump_failure and
                 _dump_stacktrace (stack), _dd_line, _dump_value (text, count) and
                 _dump_primitive.
        Expects: s: the debug statement's AST node. name: a DebugDump method. args: its lowered
                 argument expressions, as many as that method declares.
        Returns: an IrExprStmt around a NAMESPACE IrCall with no receiver.
        Mutates: nothing.
        Fails:   never.
        Errors:  AssertionError when DebugDump declares no `name` taking len(args) arguments: a
                 compiler bug, never a user error.
        """
        sp = _span(s)
        args = tuple(args)
        call = self._dd_declared_call(
            None, self._dump_namespace_id(), name, args, ir.CallKind.NAMESPACE, s
        )
        return ir.IrExprStmt(expr=call, span=sp)

    def _dd_declared(self, owner, name: str, arity: int):
        """Does:    finds the declaration of `owner`'s method `name` taking `arity` arguments.
        When:    _dd_declared_call, for every call this mixin writes.
        Expects: owner: the declaring type, whose `name` keys self._method_overloads.
                 name: the method name. arity: the number of arguments.
        Returns: the first MethodDecl of that name with that many parameters. The overload index
                 lists a name's declarations own first, up the EXTENDS chain, so the first is the
                 most-derived: an override shadows what it overrides.
        Mutates: nothing.
        Fails:   never.
        Errors:  AssertionError when no declaration matches: a compiler bug, never a user error.

        Nothing is matched by type: these callees do not overload (`DebugDump`'s names are
        unique; `size()` / `toString()` take nothing), and a callee with no declaration fails
        here rather than guessing.
        """
        cands = [
            m
            for m in (
                (self._method_overloads.get(getattr(owner, "name", None), {}) or {}).get(name) or []
            )
            if len(getattr(m, "params", None) or []) == arity
        ]
        if not cands:
            raise AssertionError(
                f"SNAPSHOT: {getattr(owner, 'name', None)}.{name}/{arity} has no declaration"
            )
        return cands[0]

    def _dd_declared_call(self, recv, owner, name: str, args, kind, s):
        """Does:    builds `recv.name(args)` (or `owner.name(args)` with no receiver), its callee
                 and its type taken from the declaration _dd_declared names.
        When:    _dd_call (NAMESPACE calls on DebugDump) and _dd_method (instance calls).
        Expects: recv: the lowered receiver, or None for a namespace call. owner: the declaring
                 type. name: the method. args: the lowered arguments. kind: the ir.CallKind.
                 s: the debug statement's AST node, for the span.
        Returns: a stamped IrCall whose MethodId carries the declaration's parameter and return
                 types (`params_declared=True`); its type is the declared return type, or void
                 when there is none.
        Mutates: nothing.
        Fails:   never.
        Errors:  AssertionError from _dd_declared when no declaration matches: a compiler bug,
                 never a user error.
        """
        decl = self._dd_declared(owner, name, len(args))
        callee = MethodId(
            owner=owner,
            name=name,
            params=self._decl_param_types(decl),
            returns=self._decl_return_types(decl),
            params_declared=True,
        )
        rt = getattr(decl, "return_type", None)
        call = ir.IrCall(
            recv=recv,
            callee=callee,
            args=tuple(args),
            kind=kind,
            returns_reference=bool(getattr(decl, "returns_is_reference", False)),
            type_args=(),
            type=(self.resolve_typeref(rt) if rt is not None else None) or self._lit("void"),
            span=_span(s),
        )
        return self._dd_stamp(call)

    def _dd_method(self, read, name: str, s):
        """Does:    builds `read.name()`: a no-argument method of the value `read` reads, called on
                 the class that declares it (the owner `_lower_MethodCallExpr` takes for an
                 instance receiver).
        When:    _dump_value: `size()` on a collection, `toString()` on a DynamicString.
        Expects: read: the AST expression that reads the receiver. name: the method.
                 s: the debug statement's AST node.
        Returns: a stamped INSTANCE IrCall; the owner is the receiver head's backing class, else
                 its declaration.
        Mutates: read: positioned at `s` (see _dd_ast).
        Fails:   never.
        Errors:  none of its own; AssertionError from _dd_declared when the owner declares no
                 such method: a compiler bug, never a user error.
        """
        recv = self._dd_lower(read, s)
        head = recv.type.head if recv.type is not None else None
        backing = head.backing if head is not None and head.kind is TypeKind.PRIMITIVE else None
        owner = (backing or head.decl) if head is not None else None
        return self._dd_declared_call(recv, owner, name, (), ir.CallKind.INSTANCE, s)

    def _dd_line(self, s, text: str) -> "ir.IrExprStmt":
        """Does:    builds `DebugDump.line("<text>")`, a line printed as written.
        When:    _dump_failure, _dump_stacktrace and _dump_value (the @-forms, braces and
                 `(empty)` lines).
        Expects: s: the debug statement's AST node. text: the line's text.
        Returns: the IrExprStmt _dd_call builds.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; AssertionError from _dd_call when DebugDump has no `line`: a
                 compiler bug, never a user error.
        """
        return self._dd_call(s, "line", (self._dd_text(s, text),))

    def _dd_pin(self, value, type_name: str, s):
        """Does:    pins `value` to exactly the scalar `type_name`.
        When:    _dump_value (a collection's size as int64) and _dump_primitive (each writer's
                 argument type).
        Expects: value: a lowered expression. type_name: a primitive type name. s: the debug
                 statement's AST node, for the span.
        Returns: `value` unchanged when it is already that PRIMITIVE type; otherwise a stamped
                 IrPrimCast to it, the node build_ir writes to pin an expression to a scalar type.
        Mutates: nothing.
        Fails:   never.
        Errors:  never.
        """
        if (
            value.type is not None
            and _head_name(value.type) == type_name
            and value.type.kind is TypeKind.PRIMITIVE
        ):
            return value
        return self._dd_stamp(ir.IrPrimCast(value=value, type=self._lit(type_name), span=_span(s)))

    # ── the bindings ───────────────────────────────────────────────────────
    def _dump_bindings(self, s, bindings) -> list:
        """Does:    builds the lines for every in-scope binding.
        When:    _dump_snapshot and _dump_failure.
        Expects: s: the debug statement's AST node. bindings: IrBindings from _capture_scope; a
                 binding of kind "self" is a field of the receiver.
        Returns: a list of statements: each binding's _dump_value lines, in binding order, at
                 the first indent. A field is shown as `SELF.<name>` and read as `.name`; any
                 other binding by its name, read as a variable.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error lowering a read propagates.
        """
        out: list = []
        for b in bindings:
            if b.kind == "self":
                disp = f"SELF.{b.name}"
                read = self._dd_ast(
                    _AstFieldAccess(obj=self._dd_ast(_AstSelfRef(), s), field=b.name), s
                )
            else:
                disp = b.name
                read = self._dd_ast(_AstVarRef(name=b.name), s)
            out += self._dump_value(s, disp, b.type, read, _PAD, 0, frozenset())
        return out

    def _dump_value(self, s, name, t, read, pad, depth, path) -> list:
        """Does:    builds one value's lines (A.2, recursive): same categories, order and text as
                 the emitter's `_snapshot_emit_value`.
        When:    _dump_bindings, and itself for each field of a class value.
        Expects: s: the debug statement's AST node. name: the label shown. t: the value's
                 ResolvedType, or None. read: the SOURCE expression that reads it (an AST node,
                 lowered at each use). pad: the text printed before `name`. depth: the nesting
                 level. path: the class names already open on this branch (cycle guard).
        Returns: a list of statements, by category: `name@?` with no type; `name@T[]` for a raw
                 value array (elements never touched); a primitive's writer (_dump_primitive);
                 `DebugDump.text` for String / DynamicString (a DynamicString through its
                 `toString()`); for a sequence or map collection, IF IS VALID its `count` (size
                 as int64, "items" or "pairs") ELSE a `(empty)` line; for a class this module
                 declares, under depth 4 and not on `path`, IF IS VALID a `{`, each field's lines,
                 `}` ELSE `(empty)`, skipping untyped, `__foreign__` and REFERENCE fields;
                 otherwise the handle form `name@Type`.
        Mutates: nothing.
        Fails:   falls back to the handle form for a dependency's class, at the depth limit, on a
                 cycle, and for a primitive with no DebugDump writer.
        Errors:  none of its own; an error lowering a read propagates.
        """
        if t is None:
            return [self._dd_line(s, f"{pad}{name}@?")]
        if t.kind in (TypeKind.ARRAY, TypeKind.FIXED_ARRAY, TypeKind.SSO_ARRAY):
            # A raw value array (`T[]`) — the @-form; never touch elements.
            return [self._dd_line(s, f"{pad}{name}@{_written_name(t.inner)}[]")]
        tname = _source_name(t)
        if t.kind is TypeKind.PRIMITIVE and tname != "opaque":
            prim = self._dump_primitive(s, name, tname, read, pad)
            if prim is not None:
                return prim
        if tname in _TEXT_TYPES:
            v = self._dd_lower(read, s)
            if tname == "DynamicString":
                # `text` takes a String; a DynamicString shows its content through
                # its own `toString()`, as a developer would write it.
                v = self._dd_method(read, "toString", s)
            return [self._dd_call(s, "text", (*self._dd_labels(s, pad, tname, name), v))]
        # Class-handle types below.
        if tname in _SEQ_TYPES or tname in _MAP_TYPES:
            unit = "pairs" if tname in _MAP_TYPES else "items"
            header = f"{pad}{name}@{_written_name(t)}"
            size = self._dd_method(read, "size", s)
            count = self._dd_call(
                s,
                "count",
                (self._dd_text(s, header), self._dd_pin(size, "int64", s), self._dd_text(s, unit)),
            )
            return [self._dd_guard(s, read, (count,), (self._dd_line(s, f"{header} (empty)"),))]
        cd = self._dump_root_class(_head_name(t))
        if cd is not None and depth < _MAX_DEPTH and tname not in path:
            child_path = path | {tname}
            body = [self._dd_line(s, f"{pad}{name}@{_written_name(t)} {{")]
            tparams = tuple(getattr(cd, "type_params", None) or ())
            for f in getattr(cd, "fields", None) or []:
                ftref = getattr(f, "type", None)
                if ftref is None:
                    continue
                ftype = resolve_typeref(ftref, self.u, type_params=tparams)
                if ftype is None or _head_name(ftype) == "__foreign__":
                    continue
                # Skip REFERENCE fields — raw pointers that may be expired.
                if (
                    getattr(f, "is_reference", False)
                    or getattr(f, "is_mutable_reference", False)
                    or ftype.kind is TypeKind.REFERENCE
                    or getattr(ftype, "ref_shape", RefShape.NONE) is not RefShape.NONE
                ):
                    continue
                body += self._dump_value(
                    s,
                    f.name,
                    ftype,
                    self._dd_ast(_AstFieldAccess(obj=read, field=f.name), s),
                    pad + _PAD,
                    depth + 1,
                    child_path,
                )
            body.append(self._dd_line(s, f"{pad}}}"))
            return [
                self._dd_guard(
                    s,
                    read,
                    tuple(body),
                    (self._dd_line(s, f"{pad}{name}@{_written_name(t)} (empty)"),),
                )
            ]
        # An unknown class (dep / kernel), max depth, or a cycle — the handle form.
        return [self._dd_line(s, f"{pad}{name}@{_written_name(t)}")]

    def _dd_labels(self, s, pad, tname, name):
        """Does:    builds the (pad, type, name) String arguments every value line takes.
        When:    _dump_value (text values) and _dump_primitive.
        Expects: s: the debug statement's AST node. pad: the indent text. tname: the type's
                 source name. name: the label shown.
        Returns: a 3-tuple of lowered String literals.
        Mutates: nothing.
        Fails:   never.
        Errors:  none of its own; an error in lower_expr propagates.
        """
        return (self._dd_text(s, pad), self._dd_text(s, tname), self._dd_text(s, name))

    def _dd_guard(self, s, read, then_body, else_body) -> "ir.IrIf":
        """Does:    builds `IF <read> IS VALID THEN <then_body> ELSE <else_body>`.
        When:    _dump_value, around a collection's count and a class value's fields.
        Expects: s: the debug statement's AST node. read: the AST expression read and tested.
                 then_body / else_body: the statements of each branch.
        Returns: an IrIf with one clause and an ELSE body.
        Mutates: read: positioned at `s` when the IS VALID test is lowered.
        Fails:   never.
        Errors:  none of its own; an error lowering the test propagates.
        """
        cond = self._dd_lower(_AstIsValidExpr(expr=read, negated=False), s)
        return ir.IrIf(
            clauses=(ir.IrClause(cond=cond, body=tuple(then_body)),),
            else_body=tuple(else_body),
            span=_span(s),
        )

    def _dump_primitive(self, s, name, tname, read, pad):
        """Does:    builds a primitive value's line, by the primitive's kind.
        When:    _dump_value, for a PRIMITIVE type other than `opaque`.
        Expects: s: the debug statement's AST node. name: the label shown. tname: the primitive's
                 name. read: the AST expression that reads the value. pad: the indent text.
        Returns: a one-statement list: `integer` (int64) or `wideInteger` (int128, over 64 bits)
                 for a signed int; `unsignedInteger` (uint64) or `wideUnsigned` (uint128) for an
                 unsigned int or binary; `real` (float64); `flag` (boolean); `codePoint` (uint32)
                 for a char; `number`; `complex` with its `re` and `imag`; `bare` with the value
                 `INTO String` for a decimal. None for a kind with no DebugDump writer.
        Mutates: nothing.
        Fails:   returns None for a kind with no writer (the C ABI boundary types), which then
                 falls through to the handle form as the emitter's ladder would have shown
                 `<unprintable>`.
        Errors:  none of its own; an error lowering the read propagates.
        """
        p = primitives.get(tname)
        kind = p.kind if p is not None else None
        width = p.bit_width if p is not None else None
        labels = self._dd_labels(s, pad, tname, name)
        if kind == "signed_int":
            if width is not None and width > 64:
                return [
                    self._dd_call(
                        s,
                        "wideInteger",
                        (*labels, self._dd_pin(self._dd_lower(read, s), "int128", s)),
                    )
                ]
            return [
                self._dd_call(
                    s, "integer", (*labels, self._dd_pin(self._dd_lower(read, s), "int64", s))
                )
            ]
        if kind in ("unsigned_int", "binary"):
            if width is not None and width > 64:
                return [
                    self._dd_call(
                        s,
                        "wideUnsigned",
                        (*labels, self._dd_pin(self._dd_lower(read, s), "uint128", s)),
                    )
                ]
            return [
                self._dd_call(
                    s,
                    "unsignedInteger",
                    (*labels, self._dd_pin(self._dd_lower(read, s), "uint64", s)),
                )
            ]
        if kind == "float":
            return [
                self._dd_call(
                    s, "real", (*labels, self._dd_pin(self._dd_lower(read, s), "float64", s))
                )
            ]
        if kind == "boolean":
            return [
                self._dd_call(
                    s, "flag", (*labels, self._dd_pin(self._dd_lower(read, s), "boolean", s))
                )
            ]
        if kind == "char":
            return [
                self._dd_call(
                    s, "codePoint", (*labels, self._dd_pin(self._dd_lower(read, s), "uint32", s))
                )
            ]
        if kind == "number":
            return [self._dd_call(s, "number", (*labels, self._dd_lower(read, s)))]
        if kind == "complex":
            re = self._dd_lower(_AstFieldAccess(obj=read, field="re"), s)
            im = self._dd_lower(_AstFieldAccess(obj=read, field="imag"), s)
            return [self._dd_call(s, "complex", (*labels, re, im))]
        if kind == "decimal":
            text = self._dd_lower(
                _AstConvertExpr(kind="INTO", value=read, target=_AstTypeRef("String")), s
            )
            return [self._dd_call(s, "bare", (*labels, text))]
        return None

    def _dump_root_class(self, tname: str):
        """Does:    finds the ROOT module's declaration of class `tname`: the module being lowered
                 (the emitter's `_root_class_index`).
        When:    _dump_value, deciding whether a class value's fields can be shown.
        Expects: tname: the type's head name (a template instance's mangled name).
        Returns: the ClassDecl; None for a dependency's class, a namespace, or no class at all.
        Mutates: nothing.
        Fails:   returns None when the root module declares no such class.
        Errors:  never.
        """
        cd = (getattr(self, "_root_class_decls", None) or {}).get(tname)
        if cd is None or getattr(cd, "is_namespace", False):
            return None
        return cd
