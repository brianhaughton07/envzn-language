# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/kernel_names.py — the names the ENVZN kernel reserves and exposes
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

"""The names the ENVZN kernel reserves and exposes — reserved module names,
the bare type-position names the namespace validator accepts, the kernel's
interfaces, abstract classes and singletons. Pure data."""

from __future__ import annotations

from compiler.common import primitives
from compiler.common.primitives import CXX_RESERVED_TYPES as _CXX_TYPES


RESERVED_EV_NAMES: frozenset[str] = frozenset(
    {
        # Kernel singletons reserved against shadowing by a user-module name —
        # `cd ../<X>` would otherwise let a user redeclare these. Each entry
        # corresponds to a `<Name>.ev` shipping in `kernel/src/`.
        # `Json` is not reserved: it is a sibling module (`Json/`), not a kernel
        # class, and reserving it would block that very module. Don't add `Json`
        # unless a kernel class with that name returns.
        "System",
        "Stdio",
        "Process",
        "Math",
        "Convert",
        "File",
        "Path",
    }
)


# 4B.1b carve-out: kernel type names a module IS still allowed to declare.
# `NetworkError` — the kernel's `kernel/src/NetworkError.ev` is a
# self-documented vestigial placeholder ("the production NetworkError lives in
# the Networking module … will likely be removed"); the legitimate definition
# is `Networking/NetworkError.ev`. TODO: remove the kernel placeholder (regen
# ENVZN.headers), then drop this exemption so the rule has no holes.
_KERNEL_SHADOW_EXEMPT: frozenset[str] = frozenset({"NetworkError"})


# Return-shape syntax — reserved at the namespace level (cannot be used
# as user identifiers / class names) but NOT type primitives. Lives here
# rather than in primitives.py because `RETURNS VOID` is syntax, not a
# declarable type. All three casings are reserved defensively so that
# `class Void { ... }` / `int void = 0` / etc. are rejected up front.
_RETURN_SHAPE_NAMES: frozenset[str] = frozenset({"void", "Void", "VOID"})


# Names accepted by the namespace validator as legal bare type-position
# tokens. Sourced from `primitives.reserved_names()` (canonicals +
# aliases for active and reserved primitives), plus return-shape names,
# the built-in `Numeric` GROUP, and the `_cxx*` reserved-namespace types.
# Type-parameter names are NOT here: they come from each declaration's `GIVEN`.
_PRIMITIVE_TYPE_NAMES: frozenset[str] = (
    primitives.reserved_names()
    | primitives.BUILTIN_TYPE_NAMES  # the SHARED declaration-free builtins — see
    # primitives.BUILTIN_TYPE_NAMES. Previously this
    # set omitted them and got the text builtins only
    # via the kernel's own symbols, so a builtin the
    # kernel does not declare was rejected here while
    # `name_resolves` accepted it.
    | _RETURN_SHAPE_NAMES
    | {"Numeric"}  # built-in GROUP
    | set(_CXX_TYPES.keys())
)


# Interfaces and abstract classes exposed by ENVZN. Used to reject shortcut
# `CREATE(args)` when LHS is an abstract type.
# Kept alongside the kernel-symbols fallback; audit when ENVZN.headers changes.
_EV_INTERFACES: frozenset[str] = frozenset(
    {
        "Hashable",
        "Equatable",
        "Comparable",
        "Iterator",
        "BidirectionalIterator",
        "Cloneable",  # kernel reserved interface
    }
)


_EV_ABSTRACT_CLASSES: frozenset[str] = frozenset()


# ENVZN singletons — accessed via their class name without instantiation.
# Methods via `->` (e.g. `Math->sqrt(x)`); fields via `.` (e.g. `Math.PI`).
# Used by the analyzer to reject `Math.sqrt(x)` and similar. File and Path are
# instantiable (not singletons); System is a base class for user apps to extend.
# `Json` is not a kernel singleton but a sibling module, and that module's own
# analyzer owns the `Json->parse(...)` vs `Json.parse(...)` discrimination.
_EV_SINGLETONS: frozenset[str] = frozenset(
    {
        "Process",
    }
)


# Set algebra: each operator is a call to the kernel Set method it names.
# The C++ backend writes the call (cxx_emit/emitter/expr_operator.py) and the
# instance-reach pass keeps that method's body (evir/instance_reach.py) — no
# IrCall carries it, so both read the one table.
SET_OP_METHOD = {"|+|": "unionWith", "|&|": "intersectionWith", "|-|": "differenceWith"}
