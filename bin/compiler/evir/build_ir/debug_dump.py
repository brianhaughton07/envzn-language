# ────────────────────────────────────────────────────────────────────────────
# compiler/evir/build_ir/debug_dump.py — DebugDumpMixin — SNAPSHOT / STACKTRACE and the
# ASSERT / UNREACHABLE! failure dump, lowered to ordinary EvIR.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Design: docs/specifications-drafted/snapshot-stacktrace-c-design.md §3, §4.2.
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
# The per-type rendering is a port of the C++ emitter's `_snapshot_emit_value`
# (cxx_emit/emitter/snapshot.py, now DEAD-CANDIDATE): the same categories, in the
# same order, with the same text.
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
    """The nominal/primitive head name of a ResolvedType (wrappers peeled) — the
    emitter's `_snapshot_type_name`, unchanged. A template instance's is its MANGLED
    name (`_EV_IM5ENVZN10LinkedListA5int32E`, #76): the key its declaration is found by,
    never what a reader is shown — `_source_name` / `_written_name` are that."""
    h = t.head if t.is_wrapper else t
    return h.decl.name if h.decl is not None else "?"


def _source_name(t) -> str:
    """The name the SOURCE writes for `t`'s head: a template instance's template
    (`LinkedList`), else the head name. What a SNAPSHOT line shows and what decides
    whether `t` is a collection."""
    name = _head_name(t)
    it = instance_template(name)
    return it[1] if it is not None else name


def _written_name(t) -> str:
    """`t` as the source writes it, arguments included: `LinkedList[int32]`. An
    instance reads its arguments from its type symbol (`ENVZN:LinkedList[int32]`); a
    type that is not one shows its head and any `args`, as before."""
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
        """IrSnapshot.dump: the header line, then every binding."""
        if not self._dump_enabled():
            return ()
        sp = _span(s)
        chain = self._label_chain_text()
        at = f"{self._dump_file(sp.file)}:{sp.line}" + (f" in LABEL {chain}" if chain else "")
        out = [self._dd_call(s, "header", (self._dd_text(s, at),))]
        out += self._dump_bindings(s, bindings)
        return tuple(out)

    def _dump_file(self, path: str) -> str:
        """The header's file, relative to the module's source base: never an absolute
        path, which would bake the machine into the `.evir` as a literal (Brian,
        2026-11-12). With no base, the file's own name."""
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
        """IrAssert.dump / IrUnreachable.dump: the scope, then the shadow stack."""
        if not self._dump_enabled():
            return ()
        out = [self._dd_line(s, "  --- scope at failure ---")]
        out += self._dump_bindings(s, bindings)
        out.append(self._dd_call(s, "stack", ()))
        return tuple(out)

    def _dump_stacktrace(self, s) -> "tuple[ir.IrStmt, ...]":
        """IrStacktrace.dump: the lexical LABEL chain (when inside one), then the
        shadow stack. The chain is LEXICAL (where in the method this statement
        sits) and the stack DYNAMIC (who called whom), so both are printed."""
        if not self._dump_enabled():
            return ()
        chain = self._label_chain_text()
        out = [self._dd_line(s, f"LABEL {chain}")] if chain else []
        out.append(self._dd_call(s, "stack", ()))
        return tuple(out)

    # ── the lexical LABEL chain (pushed by builder.lower_stmt) ─────────────
    def _label_chain_text(self) -> str:
        """`outer > inner`, or "" outside every labelled loop / block."""
        return " > ".join(getattr(self, "_label_chain", ()) or ())

    # ── gating ─────────────────────────────────────────────────────────────
    def _dump_namespace_id(self):
        """The universe's own TypeId for `DebugDump` (never hand-built — a hand-built
        id misses the universe key), or None when this build's world has no such
        namespace."""
        tid = self.u.type_id(_DUMP_NAMESPACE)
        if tid.module != _DUMP_MODULE or not self.u.is_namespace(tid):
            return None
        return tid

    def _dump_enabled(self) -> bool:
        """False inside DebugDump itself (its own lines must not dump), and when the
        world has no kernel DebugDump to call (a bare unit-test snippet built
        without the kernel): there is then nothing for a backend to emit."""
        if self._dump_namespace_id() is None:
            return False
        cur = getattr(self, "_cur_class", None)
        if cur is not None and getattr(cur, "name", None) == _DUMP_NAMESPACE:
            return self.u.type_id(cur.name).module != _DUMP_MODULE
        return True

    # ── node construction ──────────────────────────────────────────────────
    def _dd_stamp(self, node):
        """The value shape `lower_expr` stamps on every expression it builds."""
        shape = classify_value_shape(node, self.u, ctx=self)
        if shape is not ValueShape.VALUE:
            node = _dc.replace(node, value_shape=shape)
        return node

    def _dd_ast(self, node, s):
        """A synthesized AST node, positioned at the statement it serves. Every node
        is stamped where it is CREATED — `stamp_like` positions one node, not its
        children — so a read nested in a field access or a call still names a line."""
        return stamp_like(node, s)

    def _dd_lower(self, ast_node, s):
        """Lower a synthesized SOURCE expression through the ordinary path."""
        return self.lower_expr(self._dd_ast(ast_node, s))

    def _dd_text(self, s, text: str):
        """A String literal, built as a source String literal is."""
        return self._dd_lower(_AstStringLit(value=text), s)

    def _dd_call(self, s, name: str, args) -> "ir.IrExprStmt":
        """`DebugDump.<name>(args)` as a statement — built as `_lower_MethodCallExpr`
        builds a source call on a NAMESPACE receiver."""
        sp = _span(s)
        args = tuple(args)
        call = self._dd_declared_call(
            None, self._dump_namespace_id(), name, args, ir.CallKind.NAMESPACE, s
        )
        return ir.IrExprStmt(expr=call, span=sp)

    def _dd_declared(self, owner, name: str, arity: int):
        """The declaration of `owner`'s method `name` taking `arity` arguments. The
        overload index lists a name's declarations own first, up the EXTENDS chain,
        so the first is the most-derived: an override shadows what it overrides.
        Nothing is matched: these callees do not overload by type (`DebugDump`'s
        names are unique; `size()` / `toString()` take nothing), and a callee with
        no declaration is a compiler bug that fails here rather than guessing."""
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
        """`recv.name(args)` (or `owner.name(args)` with no receiver), its callee and
        its type taken from the declaration `_dd_declared` names."""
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
        """`read.name()` — a no-argument method of the value `read` reads, called on
        the class that declares it (the owner `_lower_MethodCallExpr` takes for an
        instance receiver)."""
        recv = self._dd_lower(read, s)
        head = recv.type.head if recv.type is not None else None
        owner = (head.backing or head.decl) if head is not None else None
        return self._dd_declared_call(recv, owner, name, (), ir.CallKind.INSTANCE, s)

    def _dd_line(self, s, text: str) -> "ir.IrExprStmt":
        return self._dd_call(s, "line", (self._dd_text(s, text),))

    def _dd_pin(self, value, type_name: str, s):
        """`value` as exactly `type_name` — an IrPrimCast when its type differs, the
        node build_ir writes to pin an expression to a scalar type."""
        if (
            value.type is not None
            and _head_name(value.type) == type_name
            and value.type.kind is TypeKind.PRIMITIVE
        ):
            return value
        return self._dd_stamp(ir.IrPrimCast(value=value, type=self._lit(type_name), span=_span(s)))

    # ── the bindings ───────────────────────────────────────────────────────
    def _dump_bindings(self, s, bindings) -> list:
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
        """One value's lines (A.2, recursive). `read` is the SOURCE expression that
        reads it (an AST node, lowered at each use); `pad` the text printed before
        `name`; `path` the class names already open on this branch (cycle guard).
        Same categories, order and text as the emitter's `_snapshot_emit_value`."""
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
        """The (pad, type, name) String arguments every value line takes."""
        return (self._dd_text(s, pad), self._dd_text(s, tname), self._dd_text(s, name))

    def _dd_guard(self, s, read, then_body, else_body) -> "ir.IrIf":
        """`IF <read> IS VALID THEN <then_body> ELSE <else_body>`."""
        cond = self._dd_lower(_AstIsValidExpr(expr=read, negated=False), s)
        return ir.IrIf(
            clauses=(ir.IrClause(cond=cond, body=tuple(then_body)),),
            else_body=tuple(else_body),
            span=_span(s),
        )

    def _dump_primitive(self, s, name, tname, read, pad):
        """A primitive value's line, by the primitive's kind; None for a kind with
        no DebugDump writer (the C ABI boundary types), which then falls through to
        the handle form as the emitter's ladder would have shown `<unprintable>`."""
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
        """The ROOT module's declaration of class `tname` (the module being lowered —
        the emitter's `_root_class_index`), or None: a dependency's class, a
        namespace, or no class at all."""
        cd = (getattr(self, "_root_class_decls", None) or {}).get(tname)
        if cd is None or getattr(cd, "is_namespace", False):
            return None
        return cd
