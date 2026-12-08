# ─────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/names.py — name mangling.
# The IrEmitter, cxx_emit/instances and type_lowering use it.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# PRESERVED intact: name mangling is genuine codegen, not the
# typing/resolution masquerade the IR deletes. C++ spellings live HERE and only
# here (translate request cpp_names_to_cxx_emit): the EvIR carries the
# Envzn name, the facts that change a spelling (`flipped_handle`) and the
# cross-backend `symbol`, and this module turns them into C++.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

# Full C++20 keyword set. A method/field name colliding with one
# gets a trailing `_` — applied at BOTH the declaration and every call site.
CPP_KEYWORDS = frozenset(
    {
        "alignas",
        "alignof",
        "and",
        "and_eq",
        "asm",
        "atomic_cancel",
        "atomic_commit",
        "atomic_noexcept",
        "auto",
        "bitand",
        "bitor",
        "bool",
        "break",
        "case",
        "catch",
        "char",
        "char8_t",
        "char16_t",
        "char32_t",
        "class",
        "compl",
        "concept",
        "const",
        "consteval",
        "constexpr",
        "constinit",
        "const_cast",
        "continue",
        "co_await",
        "co_return",
        "co_yield",
        "decltype",
        "default",
        "delete",
        "do",
        "double",
        "dynamic_cast",
        "else",
        "enum",
        "explicit",
        "export",
        "extern",
        "false",
        "float",
        "for",
        "friend",
        "goto",
        "if",
        "inline",
        "int",
        "long",
        "mutable",
        "namespace",
        "new",
        "noexcept",
        "not",
        "not_eq",
        "nullptr",
        "operator",
        "or",
        "or_eq",
        "private",
        "protected",
        "public",
        "register",
        "reinterpret_cast",
        "requires",
        "return",
        "short",
        "signed",
        "sizeof",
        "static",
        "static_assert",
        "static_cast",
        "struct",
        "switch",
        "template",
        "this",
        "thread_local",
        "throw",
        "true",
        "try",
        "typedef",
        "typeid",
        "typename",
        "union",
        "unsigned",
        "using",
        "virtual",
        "void",
        "volatile",
        "wchar_t",
        "while",
        "xor",
        "xor_eq",
    }
)


# The C++ TYPE a primitive lowers to, when that spelling is an identifier an
# Envzn method could also be named. A method spelled like one hides the type in
# its class's scope: `METHOD binary() RETURNS binary` emitted `binary binary()`,
# and every later `binary` in the class was the method — clang's "must use
# 'struct' tag to refer to type 'binary'". Mangled exactly like a keyword.
def _primitive_cpp_types() -> frozenset[str]:
    """Does:    collects the C++ type spellings of the active primitives that are plain
             identifiers (`binary`), the names a method must not take.
    When:    once, at import, to build CPP_TYPE_NAMES.
    Expects: nothing.
    Returns: the spellings as a frozenset; a primitive with no C++ spelling, or one that is
             not an identifier, is left out.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    from compiler.common import primitives

    return frozenset(
        p.cpp for p in primitives.all_active() if p.cpp is not None and p.cpp.isidentifier()
    )


CPP_TYPE_NAMES = _primitive_cpp_types()


def cpp_method_name(name: str) -> str:
    """Does:    spells a method name for C++: a trailing `_` on a collision with a C++ keyword
             or with the C++ spelling of a primitive type (`binary`).
    When:    the emitter, at the declaration and at every call site: emitter/decl_method.py,
             dispatch.py, call_core.py, pipe.py; tests/test_formatter_opaque_phase1.py.
    Expects: name: the Envzn method name.
    Returns: `name + "_"` on a collision, else `name` unchanged.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    NOT applied to FOREIGN / NAMESPACE call names, which must match the external symbol
    verbatim; build_ir knows the call kind and skips those.
    """
    return name + "_" if (name in CPP_KEYWORDS or name in CPP_TYPE_NAMES) else name


def cpp_field_name(field: str, method_names: frozenset[str]) -> str:
    """Does:    spells a field name for C++: a field whose name collides with a method on the
             same class is stored as `_field` (leading underscore).
    When:    no caller in compiler/ or tests/ today.
    Expects: field: the field's name. method_names: the class's method names.
    Returns: `"_" + field` on a collision, else `field` unchanged.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return "_" + field if field in method_names else field


# A LOCAL or PARAMETER named after a C++ keyword (`explicit`,
# `register`, `typename`, …) is a legal Envzn name: Envzn's keywords are
# upper-case. It gets the same trailing `_` a colliding method name gets, applied
# once to the whole EvIR before emission, so every site that spells the name —
# declaration, read, write, drop, loop variable, named return — agrees. The EvIR
# itself keeps the Envzn name; only the C++ is renamed. Fields, classes and
# FOREIGN names are out of scope (a FOREIGN name must match its C symbol).
#
# Each entry: node class name → the fields that bind or name a local there.
_LOCAL_NAME_FIELDS: dict[str, tuple[str, ...]] = {
    "IrLet": ("name",),
    "IrMultiSlot": ("name",),
    "IrLoop": ("var", "index_var"),
    "IrMatchArm": ("bind_name",),
    "IrRecover": ("bind_name",),
    "IrDrop": ("var",),
    "IrBinding": ("name",),
    "IrParam": ("name",),
    "IrMethod": ("return_name",),
    "IrMethodSig": ("return_name",),
}


def _kw(v):
    """Does:    suffixes a name with `_` when it is a C++ keyword.
    When:    mangle_keyword_locals, on each local-binding field, local or parameter
             reference, and local assignment target.
    Expects: v: a name, or any other value.
    Returns: `v + "_"` for a string in CPP_KEYWORDS; otherwise `v` itself, so `is` tells
             the caller nothing changed.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return v + "_" if isinstance(v, str) and v in CPP_KEYWORDS else v


def mangle_keyword_locals(node):
    """Does:    renames every local and parameter whose name is a C++ keyword to carry a
             trailing `_`, across a whole EvIR value.
    When:    mangle_keywords, on a module's root and on its dependencies.
    Expects: node: an EvIR node, module, fact, or a tuple or list of them.
    Returns: the renamed copy; the SAME object when nothing collides (the common case), so
             the emitted C++ and golden are byte-identical for every program without one.
    Mutates: nothing; changed nodes are copied with dataclasses.replace.
    Fails:   never.
    Errors:  never.

    Every site that spells the name — declaration, read, write, drop, loop variable,
    named return — is renamed together, so they agree. The EvIR itself keeps the Envzn
    name; only the C++ is renamed. Fields, classes and FOREIGN names are out of scope.
    """
    import dataclasses as _dc
    from compiler.evir import nodes as _ir
    from compiler.evir.ir_walker import child_field_names

    # Per class: is it an EvIR dataclass (a node, the module, a fact) the walk enters?
    enters: dict = {}

    def walk(v):
        """Does:    rebuilds one value with its keyword-named locals renamed, sharing every part
                 that did not change.
        When:    mangle_keyword_locals, recursively over every child field of an EvIR
                 dataclass and every element of a tuple or list.
        Expects: v: any value; only dataclasses defined under `compiler.evir`, tuples and lists
                 are entered.
        Returns: v itself when nothing below it changed; otherwise a new tuple, list or node.
                 Renamed: the fields _LOCAL_NAME_FIELDS lists for the node's class, the name of
                 an IrVarRef bound LOCAL or PARAM, and the name of an IrAssign that is not
                 rooted at self.
        Mutates: the enclosing `enters` cache, one entry per class seen.
        Fails:   never.
        Errors:  never.
        """
        if isinstance(v, tuple):
            parts = tuple(walk(x) for x in v)
            return parts if any(a is not b for a, b in zip(parts, v)) else v
        if isinstance(v, list):
            parts = [walk(x) for x in v]
            return parts if any(a is not b for a, b in zip(parts, v)) else v
        cls = type(v)
        entered = enters.get(cls)
        if entered is None:
            entered = enters[cls] = _dc.is_dataclass(cls) and cls.__module__.startswith(
                "compiler.evir"
            )
        if not entered:
            return v
        changes = {}
        # Only the fields that can hold an EvIR value; a node's type layer holds no local.
        for field_name in child_field_names(cls):
            old = getattr(v, field_name)
            new = walk(old)
            if new is not old:
                changes[field_name] = new
        for fname in _LOCAL_NAME_FIELDS.get(cls.__name__, ()):
            old = changes.get(fname, getattr(v, fname))
            if _kw(old) is not old:
                changes[fname] = _kw(old)
        if isinstance(v, _ir.IrVarRef) and v.binding in (_ir.Binding.LOCAL, _ir.Binding.PARAM):
            if _kw(v.name) is not v.name:
                changes["name"] = _kw(v.name)
        if isinstance(v, _ir.IrAssign) and not v.self_root and _kw(v.name) is not v.name:
            changes["name"] = _kw(v.name)
        return _dc.replace(v, **changes) if changes else v

    return walk(node)


def mangle_keywords(evir):
    """Does:    applies mangle_keyword_locals to an EvIR's module and its dependencies: the
             rename an IrEmitter needs before it spells a name.
    When:    emitter/shell.py, before emitting; cxx_emit/instances.py, on an instance's view.
    Expects: evir: an EvIR with `root` and `deps`.
    Returns: a copy with the renamed root and deps; the SAME object when nothing collides.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    root = mangle_keyword_locals(evir.root)
    deps = mangle_keyword_locals(evir.deps)
    if root is evir.root and deps is evir.deps:
        return evir
    import dataclasses as _dc

    return _dc.replace(evir, root=root, deps=deps)


FLIPPED_HANDLE_SUFFIX = "__h"


def cxx_spelling(node) -> str:
    """Does:    spells the C++ name of a reference, a local's declaration or a field.
    When:    the emitter, wherever it writes such a name: emitter/call_args.py, call_core.py,
             expr_ref.py, stmt_assign.py, decl_method.py, decl_init.py and others.
    Expects: node: an IR node with `name`, and optionally `symbol` and `flipped_handle`.
    Returns: the node's `symbol` when it has one (a FOREIGN BIND constant's
             `_ev_fbc_<NAME>`, which the preprocessor leaves alone); else the handle an L-8
             OWNING->HANDLE flip re-declared (`x__h`, a second C++ variable beside the
             owning `x`); else the Envzn name itself.
    Mutates: nothing.
    Fails:   never.
    Errors:  AttributeError when the node has no symbol and no `name`.
    """
    symbol = getattr(node, "symbol", None)
    if symbol:
        return symbol
    name = node.name
    if getattr(node, "flipped_handle", False):
        return name + FLIPPED_HANDLE_SUFFIX
    return name


# ── instance names: the C++ renderings of a type symbol ──────────────────────
# The symbol — `ENVZN:Array[ENVZN:String]` — is the analyzer's and the IR's name for an
# instance; `[`, `]` and `:` are fatal
# or unsafe in a C++ identifier and in a build file name, so each consumer gets its
# own rendering, all derived from the one string. The symbol is read with
# `common.template_names.parse`'s grammar, re-stated here so this stage imports no
# analyzer code (run_stage_layering: cxx_emit reads only common/ and the evir contract).

import hashlib as _hashlib


# The symbol grammar and its length-prefixed encoding are shared with the
# analyzer, which names generic-METHOD instances, so they live in `common/`.
from compiler.common.instance_names import _encode, _parse_symbol  # noqa: E402,F401


# `instance_identifier` moved to `common/instance_names` (LLVM_EMIT_WORKLIST B11):
# a dispatcher's name is built from it, and the LLVM backend must not import this one. Re-exported.
from compiler.common.instance_names import instance_identifier  # noqa: E402,F401


# The inverse of `instance_identifier` lives in `common/instance_names`,
# so the analyzer reads an instance back without a backend import; re-exported here.
from compiler.common.instance_names import symbol_of_identifier  # noqa: E402,F401


# An instance's file name is backend-neutral and the analyzer refuses a clash (E9063),
# so it lives in `common/` and is re-exported here for the backend.
from compiler.common.instance_names import instance_file_stem  # noqa: E402,F401


def instance_file_name(symbol: str, ext: str) -> str:
    """Does:    names a template instance's file: its stem plus an extension.
    When:    tests/test_cxx_names.py; cxx_emit/instances.py builds names from the stem
             directly.
    Expects: symbol: the instance's type symbol. ext: `.hpp`, `.cpp` or `.ll`.
    Returns: the stem plus `ext`: one stem for every backend.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return instance_file_stem(symbol) + ext


def instance_guard(symbol: str) -> str:
    """Does:    names the include guard every copy of an instance's header shares, so a
             unit that reaches two copies (the kernel's and a module's) compiles the class
             once.
    When:    cxx_emit/instances.py, writing an instance's header; tests/test_cxx_names.py.
    Expects: symbol: the instance's type symbol.
    Returns: `_EV_INST_` plus the first sixteen hex digits of the symbol's SHA-256.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Sixteen hex digits: a collision here would silently skip a different class.
    """
    return "_EV_INST_" + _hashlib.sha256(symbol.encode()).hexdigest()[:16]
