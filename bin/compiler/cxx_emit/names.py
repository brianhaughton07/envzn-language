# ─────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/names.py — name mangling, carried over from bin/compiler/emit/names.py.
# STEP 49a: landed (preserved verbatim). INERT until the IrEmitter uses it.
# Design: evir-step2-design/DESIGN.md §6.
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# PRESERVED intact (IR_DESIGN §5): name mangling is genuine codegen, not the
# typing/resolution masquerade the IR deletes. C++ spellings live HERE and only
# here (translate request cpp_names_to_cxx_emit, 2026-10-19): the EvIR carries the
# Envzn name, the facts that change a spelling (`flipped_handle`) and the
# cross-backend `symbol`, and this module turns them into C++.
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

# Full C++20 keyword set (names.py:63). A method/field name colliding with one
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
    from compiler.common import primitives

    return frozenset(
        p.cpp for p in primitives.all_active() if p.cpp is not None and p.cpp.isidentifier()
    )


CPP_TYPE_NAMES = _primitive_cpp_types()


def cpp_method_name(name: str) -> str:
    """names.py:85 — trailing `_` on a C++ keyword collision, or on a collision
    with the C++ spelling of a primitive type (`binary`). NOT applied to
    FOREIGN / NAMESPACE call names (must match the external symbol verbatim) —
    build_ir knows the call kind and skips those."""
    return name + "_" if (name in CPP_KEYWORDS or name in CPP_TYPE_NAMES) else name


def cpp_field_name(field: str, method_names: frozenset[str]) -> str:
    """names.py:121 — a field whose name collides with a method on the same class
    is stored as `_field` (leading underscore)."""
    return "_" + field if field in method_names else field


# gh #485 — a LOCAL or PARAMETER named after a C++ keyword (`explicit`,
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
    return v + "_" if isinstance(v, str) and v in CPP_KEYWORDS else v


def mangle_keyword_locals(node):
    """Return `node` with every C++-keyword local/param name suffixed `_`.
    Returns the SAME object when nothing collides (the common case), so the
    emitted C++ and golden are byte-identical for every program without one."""
    import dataclasses as _dc
    from compiler.evir import nodes as _ir
    from compiler.evir.ir_walker import child_field_names

    # Per class: is it an EvIR dataclass (a node, the module, a fact) the walk enters?
    enters: dict = {}

    def walk(v):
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
    """`evir` with `mangle_keyword_locals` applied to its module and its
    dependencies — the rename an `IrEmitter` needs before it spells a name. The
    SAME object when nothing collides."""
    root = mangle_keyword_locals(evir.root)
    deps = mangle_keyword_locals(evir.deps)
    if root is evir.root and deps is evir.deps:
        return evir
    import dataclasses as _dc

    return _dc.replace(evir, root=root, deps=deps)


FLIPPED_HANDLE_SUFFIX = "__h"


def cxx_spelling(node) -> str:
    """The C++ name of a reference, a local's declaration or a field: the node's
    `symbol` when it has one (a FOREIGN BIND constant's `_ev_fbc_<NAME>`, which the
    preprocessor leaves alone), else the handle an L-8 OWNING→HANDLE flip
    re-declared (`x__h`, a second C++ variable beside the owning `x`), else the
    Envzn name itself."""
    symbol = getattr(node, "symbol", None)
    if symbol:
        return symbol
    name = node.name
    if getattr(node, "flipped_handle", False):
        return name + FLIPPED_HANDLE_SUFFIX
    return name


# ── instance names: the C++ renderings of a §9 type symbol ───────────────────
# (template-monomorphization design §9.1–§9.3). The symbol — `ENVZN:Array[ENVZN:String]`
# — is the analyzer's and the IR's name for an instance; `[`, `]` and `:` are fatal
# or unsafe in a C++ identifier and in a build file name, so each consumer gets its
# own rendering, all derived from the one string. The symbol is read with
# `common.template_names.parse`'s grammar, re-stated here so this stage imports no
# analyzer code (run_stage_layering: cxx_emit reads only common/ and the evir contract).

import hashlib as _hashlib


# The §9 symbol grammar and its length-prefixed encoding are shared with the
# analyzer, which names generic-METHOD instances (§11), so they live in `common/`.
from compiler.common.instance_names import _encode, _parse_symbol  # noqa: E402,F401


# `instance_identifier` moved to `common/instance_names` (2026-11-12, LLVM_EMIT_WORKLIST B11):
# a dispatcher's name is built from it, and the LLVM backend must not import this one. Re-exported.
from compiler.common.instance_names import instance_identifier  # noqa: E402,F401
# DEAD-CANDIDATE 2026-11-12 — moved verbatim to common/instance_names.py. Remove
# after a clean full run:
# def instance_identifier(symbol: str) -> str:
#     """§9.1: `ENVZN:Array[ENVZN:String]` → `_EV_IM5ENVZN5ArrayAM5ENVZN6StringE`.
#
#     A length prefix consumes exactly its identifier, so an `N`, `A` or `E` inside
#     a name never misparses, and the encoding is reversible
#     (`symbol_of_identifier`). Unlike the file stem it cannot collide: two modules'
#     classes merging silently in one link is the failure it exists to prevent."""
#     module, name, args, end = _parse_symbol(symbol)
#     if end != len(symbol) or module is None:
#         raise ValueError(f"not a type symbol: {symbol!r}")
#     return "_EV_I" + _encode(module, name, args)


# The inverse of `instance_identifier` moved to `common/instance_names` (2026-11-04),
# so the analyzer reads an instance back without a backend import; re-exported here.
from compiler.common.instance_names import symbol_of_identifier  # noqa: E402,F401
# DEAD-CANDIDATE 2026-11-04 — moved verbatim to common/instance_names.py. Remove
# after a clean full run:
# def symbol_of_identifier(ident: str) -> str:
#     """The inverse of `instance_identifier`."""
#     if not ident.startswith("_EV_I"):
#         raise ValueError(f"not an instance identifier: {ident!r}")
#
#     def num(i):
#         j = i
#         while ident[j].isdigit():
#             j += 1
#         return int(ident[i:j]), j
#
#     def take(i):
#         n, j = num(i)
#         return ident[j:j + n], j + n
#
#     def typ(i):
#         if ident[i] != "M":
#             name, i = take(i)
#             # a C-ABI or UNSAFE primitive wrote its `.` as `_` (`C_size_t` → `C.size_t`)
#             for prefix in ("C", "UNSAFE"):
#                 if name.startswith(prefix + "_"):
#                     return prefix + "." + name[len(prefix) + 1:], i
#             return name, i
#         module, i = take(i + 1)
#         name, i = take(i)
#         while i < len(ident) and ident[i] == "N":
#             part, i = take(i + 1)
#             name += "$" + part
#         args = []
#         if i < len(ident) and ident[i] == "A":
#             i += 1
#             while ident[i] != "E":
#                 a, i = typ(i)
#                 args.append(a)
#             i += 1
#         return f"{module}:{name}" + (f"[{','.join(args)}]" if args else ""), i
#
#     out, end = typ(5)
#     if end != len(ident):
#         raise ValueError(f"trailing text in {ident!r}")
#     return out


# §9.2's file name is backend-neutral and the analyzer refuses a clash (E9063),
# so it lives in `common/` and is re-exported here for the backend.
from compiler.common.instance_names import instance_file_stem  # noqa: E402,F401


def instance_file_name(symbol: str, ext: str) -> str:
    """The stem plus `.hpp` / `.cpp` / `.ll` — one stem for every backend."""
    return instance_file_stem(symbol) + ext


def instance_guard(symbol: str) -> str:
    """§9.3: the include guard every copy of an instance's header shares, so a unit
    that reaches two copies (the kernel's and a module's) compiles the class once.
    Sixteen hex digits: a collision here would silently skip a different class."""
    return "_EV_INST_" + _hashlib.sha256(symbol.encode()).hexdigest()[:16]
