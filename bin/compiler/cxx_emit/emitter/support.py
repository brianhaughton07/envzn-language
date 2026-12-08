# ────────────────────────────────────────────────────────────────────────────
# compiler/cxx_emit/emitter/support.py — leaf vocabulary: shared C++-mapping constants + _cstring_literal helper.
# ────────────────────────────────────────────────────────────────────────────
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from compiler.common import primitives


_BINOP_CPP = {"AND": "&&", "OR": "||"}  # most ops pass through verbatim


# char-literal C++ escapes + integer-literal width thresholds (emit/emitter.py).
_CHAR_CPP_ESCAPES = {"\n": "\\n", "\t": "\\t", "\\": "\\\\", "'": "\\'", "\r": "\\r", "\0": "\\0"}


_INT64_MAX = 9223372036854775807  # 2^63 - 1


_UINT64_MAX = 18446744073709551615  # 2^64 - 1


# integer-shaped primitives (emit/lookup.py:_is_integer_primitive) — power/factorial.
# Derived — the integer primitives PLUS `binary`, which shares their lowering
# (a `binary` is a byte-wide integer in C++ terms, and this set drives integer
# emit paths, not the octet TYPE rules).
_INTEGER_PRIMITIVES: frozenset = primitives.names_of_kind(
    *primitives.INT_KINDS
) | primitives.names_of_kind("binary")


# bitwise/shift keyword operators → C++ (emit/emitter.py:1931, Bug #17).
_BIT_BINARY = {"BAND": "&", "BOR": "|", "BXOR": "^", "LSHIFT": "<<", "RSHIFT": ">>", "ASHIFT": ">>"}


# Bug #28 set algebra operators → Set wrapper methods. One table, in common/,
# because evir/instance_reach.py must keep the bodies these calls reach.
from compiler.common.kernel_names import SET_OP_METHOD as _SET_OP_METHOD  # noqa: E402,F401 (re-exported to expr_operator)


def _cpp_int_literal(v, fmt: str = "", digits: str = "") -> str:
    """C++ source for an integer literal of (signed) value `v`.

    `fmt` is the SOURCE BASE the developer wrote ("" decimal | "hex" | "bin") and
    `digits` the payload behind it, both carried from `IrIntLit`. A "hex" literal
    is REPRODUCED, not rebuilt: `0x` + the source digits exactly as written. A
    mask written `0x3F` and emitted `63` loses the one thing its spelling carried
    — that it is six bits wide — and rebuilding it from the value would lose the
    padding too (`0x0A` -> `0xA`, 186 such occurrences in kernel/src alone).

    Only NON-NEGATIVE values up to UINT64_MAX take the hex form. The negative and
    >64-bit paths below assemble multi-part expressions whose correctness is the
    point, and a hex skin over them would be change for its own sake.

    "bin" is carried through the whole chain but not yet re-emitted — Brian scoped
    this change to hex (2026-08-25). Emitting it is `0b` + `digits` and nothing
    else, since C++14 has the literal; it is a one-line change when asked for.

    Positive values keep the historical forms: above UINT64_MAX → assembled from
    hi/lo `unsigned __int128` halves; above INT64_MAX → the `ull` suffix;
    otherwise the bare decimal. A NEGATIVE value past INT64_MAX can't just prefix
    `-` onto those — `-9223372036854775808ull` negates in UNSIGNED 64-bit (mod
    2^64) and widens to __int128 with the WRONG sign. So such a magnitude folds
    the sign into a correctly-typed form: INT64_MIN via the canonical
    `(-MAX - 1)` (no overflow, no unsigned), wider magnitudes by negating an
    __int128-cast positive literal."""
    if not isinstance(v, int):
        return str(v)
    if v >= 0:
        if v > _UINT64_MAX:
            return (
                f"(((unsigned __int128){v >> 64}ull << 64) "
                f"| (unsigned __int128){v & _UINT64_MAX}ull)"
            )
        _hex = f"0x{digits}" if (fmt == "hex" and digits) else ""
        if v > _INT64_MAX:
            return f"{_hex}ull" if _hex else f"{v}ull"
        return _hex or str(v)
    m = -v
    if m <= _INT64_MAX:
        return str(v)  # fits int64 (e.g. -5)
    if m == _INT64_MAX + 1:
        return "(-9223372036854775807ll - 1)"  # INT64_MIN, exactly
    if m <= _UINT64_MAX:
        return f"(-(__int128){m}ull)"  # negate a positive int128
    if m == 1 << 127:
        # INT128_MIN. Negating 2^127 as a signed __int128 overflows before the
        # minus applies, so it is not a constant expression; build it as
        # (-MAX - 1), the same form the int64 branch above uses.
        return (
            "(-(__int128)(((unsigned __int128)0x7FFFFFFFFFFFFFFFull << 64) "
            "| (unsigned __int128)0xFFFFFFFFFFFFFFFFull) - 1)"
        )
    return (
        f"(-(__int128)(((unsigned __int128){m >> 64}ull << 64) "
        f"| (unsigned __int128){m & _UINT64_MAX}ull))"
    )


def _cstring_literal(s: str) -> str:
    """Envzn string value → C++ `"..."` with \\xNN escapes for non-ASCII bytes
    (UTF-8 byte sequence). emit/args.py:_emit_cstring_literal."""
    out = ['"']
    for ch in s:
        o = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif 0x20 <= o < 0x7F:
            out.append(ch)
        else:
            for b in ch.encode("utf-8"):
                out.append(f"\\x{b:02x}")
    out.append('"')
    return "".join(out)
