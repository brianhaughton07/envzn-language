# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/overload_resolution.py — which overload a call names, by conversion cost
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
# ─────────────────────────────────────────────────────────────────────────────

"""Overload resolution: which method a call with these argument types names, by the
cost of the conversions each candidate needs. Read by the analyzer and by build_ir,
so it lives in common/.

Both sides are RESOLVED types: an argument type is the
caller's resolved expression type, and a candidate's declared parameter TypeRef is
resolved through the `resolve` the caller passes — in the callee's scope, which only
the caller holds. The rule itself reads the same facts it read from the TypeRefs
(the head's name, its type arguments), through `common/type_reading`."""

from __future__ import annotations

from enum import Enum

from compiler.common import primitives
from compiler.common.ast_nodes import BinaryExpr, CharLit, FloatLit, INTEGER_LITERALS, UnaryExpr
from compiler.common.resolved_type import TypeKind
from compiler.common.type_reading import head_args, head_name


def _canon(name):
    """Does:    folds a type name to its canonical primitive spelling, so aliases compare equal.
    When:    resolve_overload_strict and the rankers here (_widening_cost, _literal_cost,
             _literal_fits, _type_names_match); analyze/support._const_fits, which imports it.
    Expects: name: a type name, or None or "".
    Returns: the canonical name (`char` -> `char32`); a name that is not a primitive unchanged; None
             or "" handed back as given, so None still compares as None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    # An absent name has no canonical form; hand it back so None still compares as None.
    if not name:
        return name
    return primitives.canonical(name) or name


# The out-of-family rank. Any value > 0 would do — the tuple ordering is what
# enforces the precedence — but a distinctly large one keeps the intent legible
# in a debugger.
_CROSS_FAMILY = 1


def resolve_overload(candidates, arg_types, resolve):
    """Does:    picks the candidate method whose parameter type names match `arg_types`, falling
             back to the first candidate.
    When:    no caller in the compiler: analyze/support re-exports it for older importers, and
             build_ir's type_inference call to it is commented out. The analyzer and build_ir use
             resolve_overload_strict.
    Expects: candidates: the methods sharing one name on one class. arg_types: the call's argument
             resolved types, or None; a None or `?` slot is a wildcard. resolve: maps a declared
             parameter TypeRef to its resolved type.
    Returns: the first candidate with the same argument count whose every typed slot names the same
             head type; `candidates[0]` when there is one candidate, no argument types or no match
             (historical first-match); None when `candidates` is empty.
    Mutates: nothing.
    Fails:   a call no overload accepts still gets `candidates[0]`, never a refusal: this is the
             silent guess resolve_overload_strict exists to replace.
    Errors:  none of its own; an error raised by `resolve` propagates.

    Overload-by-arg-type resolution, in one place so the emitter's FINAL-method
    inliner overload pick and its method-return-type lookup share one implementation
    instead of duplicating it. Head names only: it cannot tell `Column[int64]` from
    `Column[float64]` (see _type_names_match).
    """
    # No method of that name at all: there is nothing to pick.
    if not candidates:
        return None
    # With one candidate or no argument types there is nothing to discriminate on,
    # so the historical first-match below answers directly.
    if arg_types is not None and len(candidates) > 1:
        for candidate in candidates:
            candidate_params = getattr(candidate, "params", None) or []
            # A different argument count can never be this overload.
            if len(candidate_params) != len(arg_types):
                continue
            all_slots_match = True
            for parameter, argument_type in zip(candidate_params, arg_types):
                parameter_type_name = head_name(_parameter_type(parameter, resolve))
                argument_type_name = head_name(argument_type)
                if argument_type_name is None or argument_type_name == "?":
                    continue  # wildcard slot
                # One mismatched slot rules the whole candidate out.
                if parameter_type_name != argument_type_name:
                    all_slots_match = False
                    break
            # First candidate whose every typed slot matches wins.
            if all_slots_match:
                return candidate
    return candidates[0]


class Resolution(Enum):
    """Why a call-site resolution succeeded or didn't. THREE-valued on purpose:
    collapsing UNDECIDABLE into a fabricated signature is the defect this whole
    effort exists to remove, and collapsing it into NOT_FOUND would reject legal
    code the resolver simply cannot see yet (an unbound type parameter inside a
    template body, for one — those wait on monomorphization)."""

    RESOLVED = "resolved"  # a real declaration was found and matched
    NOT_FOUND = "not_found"  # no declaration of that name on that owner
    WRONG_ARITY = "wrong_arity"  # candidates exist; NONE takes this many arguments
    NO_MATCH = "no_match"  # right arity available; none accepts these TYPES
    AMBIGUOUS = "ambiguous"  # >1 candidate accepts them — genuinely undecided
    UNDECIDABLE = "undecidable"  # cannot be known here — do NOT diagnose


def resolve_overload_strict(
    candidates, arg_types, arg_exprs=None, type_params=None, *, resolve, lens_distance=None
):
    """Does:    resolves a call to one overload and says why when it cannot, never guessing.
    When:    analyze/support.resolve_callee, for every call and CREATE the analyzer resolves;
             analyze/expr_diagnostics._resolve_super_init, for a `SUPER(...)` call.
    Expects: candidates: the methods sharing one name on one owner. arg_types: the argument resolved
             types, or None when unknown; a None or `?` slot is a wildcard. arg_exprs: the argument
             expressions, or None; a literal among them is ranked by value. type_params: the
             type-parameter names in scope, or None. resolve: maps a declared parameter TypeRef to
             its resolved type, in the callee's scope. lens_distance: (argument type, parameter
             type) -> EXTENDS/IMPLEMENTS edges between them, or None when not a lens; or None for no
             lens matching.
    Returns: a pair (decl, Resolution): (the candidate, RESOLVED) for a lone candidate whose arity
             fits (not checked for a variadic tail or unknown argument types), for one fitting
             candidate among several, or for a unique cheapest fit; (None, NOT_FOUND) for no
             candidates; (None, WRONG_ARITY) when no candidate takes this many arguments; (None,
             AMBIGUOUS) for several candidates and no argument types, or a tie at the cheapest cost;
             (None, UNDECIDABLE) when nothing fits but a candidate mentions an unbound type
             parameter, unless exactly one candidate takes this many arguments, which is then
             RESOLVED; (None, NO_MATCH) otherwise.
    Mutates: nothing.
    Fails:   every failure is a Resolution value, never an exception; UNDECIDABLE means the call
             cannot be judged before monomorphization and must not be diagnosed.
    Errors:  none of its own; an error raised by `resolve` or `lens_distance` propagates.

    A slot fits by, cheapest first: an exact match (head and type arguments; never
    for a literal), a literal that fits by value (_literal_fits, ranked by
    _literal_cost), an implicit primitive widening (_widening_cost), or a lens. Costs
    are (out-of-family slots, lens distance, total width), summed over the arguments
    and compared lexicographically: an exact match beats every widening, a nearer lens
    beats a farther one, and two lenses at one distance stay AMBIGUOUS. An
    array and a scalar whose heads agree never fit each other.

    A single candidate resolves WITHOUT checking argument types, because there is no
    choice to make. Whether those arguments actually FIT is check (c)'s question,
    asked later against the returned signature. Conflating the two here is what would
    make an arity error look like a resolution failure. Its ARITY is still checked,
    except for a VARIADIC tail, the one open arity.
    """
    # No declaration of the name on this owner.
    if not candidates:
        return None, Resolution.NOT_FOUND
    if len(candidates) == 1:
        # ARITY is still checked. The rule below — "a single candidate resolves
        # without checking argument types" — is about TYPES, and conflating the
        # two makes `Resolution.WRONG_ARITY` unreachable for every name with
        # exactly one declaration: the arity branch further down is only reached
        # when several candidates exist. `CREATE Main()` against a lone
        # `INIT(String[] argv)` resolved cleanly and silently under that gap.
        #
        # Unlike a type mismatch, an arity mismatch needs no type reasoning and
        # cannot be wrong. A VARIADIC tail is the one open arity, so it is
        # excluded here rather than left for each caller to re-discover.
        lone_candidate_params = getattr(candidates[0], "params", None) or []
        if (
            arg_types is not None
            and not any(
                getattr(parameter, "variadic", False) for parameter in lone_candidate_params
            )
            and len(lone_candidate_params) != len(arg_types)
        ):
            return None, Resolution.WRONG_ARITY
        return candidates[0], Resolution.RESOLVED
    if arg_types is None:
        return None, Resolution.AMBIGUOUS  # nothing to discriminate on
    argument_expressions = list(arg_exprs or ())
    matches = []
    costs = []
    for candidate in candidates:
        candidate_params = getattr(candidate, "params", None) or []
        # A different argument count can never be this overload.
        if len(candidate_params) != len(arg_types):
            continue
        fits = True
        # (out-of-family slots, lens distance, total width) — summed across the
        # argument list, compared lexicographically, so family loses to nothing and
        # a widening to a lens outranks a literal's width.
        cost = [0, 0, 0]
        for argument_index, (parameter, argument_type) in enumerate(
            zip(candidate_params, arg_types)
        ):
            parameter_type = _parameter_type(parameter, resolve)
            argument_type_name = head_name(argument_type)
            if argument_type_name is None or argument_type_name == "?":
                continue  # wildcard slot — cannot disqualify
            # An array and a scalar are never one type, though an array's head is
            # its element (`float64[,]` reads `float64`): `Nd.add(g, twos)` matched
            # both `add(float64[,], float64[,])` and `add(float64[,], float64)`.
            # Judged only where the heads agree — the one place the element hides the
            # shape — so a type parameter, an `opaque` or a lens slot is untouched.
            parameter_shape = _array_shape(parameter_type)
            argument_shape = _array_shape(argument_type)
            if (
                parameter_shape is not None
                and argument_shape is not None
                and parameter_shape != argument_shape
                and _canon(head_name(parameter_type)) == _canon(argument_type_name)
            ):
                fits = False
                break
            # ALIASES are the same type spelled differently: `char` IS `char32`
            # (primitives.py declares it among char32's aliases), so comparing
            # raw spellings rejected `DynamicString.append(char)` against its
            # real `append(char32)` overload and left the call unresolvable.
            # A LITERAL never takes the exact-name path. Its recorded type is
            # the CONTEXT-FREE DEFAULT that typing assigns with no slot in view
            # (`5` types int64), not a width the developer wrote — so letting it
            # match a same-named parameter exactly hands that default an
            # authority it does not have, and `f(5)` against int8/int32/int64
            # picks int64 for free, beating the int8 the adoption rule requires.
            # A literal has no inherent width; it is ranked, never matched.
            if not _is_literal(
                argument_expressions[argument_index]
                if argument_index < len(argument_expressions)
                else None
            ):
                if _type_names_match(parameter_type, argument_type):
                    continue  # exact — costs nothing
            # A LITERAL argument has no inherent width — it is a VALUE, and it
            # adopts the slot it lands in when it fits. At an overloaded call the
            # slot IS the parameter, which is not chosen yet, so the literal fell
            # back to its context-free default and then failed a name compare:
            # `sampleVariance(x, 1)` typed `1` as int64 and so matched neither
            # `(Vector, int32)` nor `(Vector)`.
            #
            # This is NOT sibling-mixing. A typed int64 VARIABLE still never
            # matches an int32 parameter — int32 and int64 are distinct types and
            # stay so. Only a literal moves, only within its own numeric family,
            # and only when its value fits. Same rule as expr_typing's
            # `_literal_adopts` (it delegates to `literal_types.adopts`): "a typed
            # variable never adopts".
            if argument_index < len(argument_expressions) and _literal_fits(
                argument_expressions[argument_index], parameter_type
            ):
                family_rank, width = _literal_cost(
                    argument_expressions[argument_index], parameter_type
                )
                cost[0] += family_rank
                cost[2] += width
                continue
            # A typed primitive reaching a slot it widens into IMPLICITLY (the
            # lattice of I.J.iii.c, `primitives.widens_to`: same-signedness integer
            # to a wider one, any integer to a float, float32 to float64 — never a
            # sign change). When the argument widens into several overloads, the
            # widening that changes least wins: staying in the
            # family beats leaving it, then the narrowest target. A `uint32` into
            # `(int64 | uint64 | float32 | float64)` takes `uint64`; `int64` is not
            # in the running at all, a sign change being explicit.
            # A literal is ranked by adoption above, never by its default's width.
            is_literal = _is_literal(
                argument_expressions[argument_index]
                if argument_index < len(argument_expressions)
                else None
            )
            widening = None if is_literal else _widening_cost(argument_type, parameter_type)
            if widening is not None:
                cost[0] += widening[0]
                cost[2] += widening[1]
                continue
            # A class reaching a parameter typed as one of its lenses.
            distance = (
                lens_distance(argument_type, parameter_type) if lens_distance is not None else None
            )
            if distance is not None:
                cost[1] += distance
                continue
            # Not an exact match, a fitting literal or a lens: this slot rejects the candidate.
            fits = False
            break
        # Every slot accepted its argument, so the candidate is in the running at this cost.
        if fits:
            matches.append(candidate)
            costs.append(tuple(cost))
    # Exactly one overload accepts the arguments: no tie-break needed.
    if len(matches) == 1:
        return matches[0], Resolution.RESOLVED
    if matches:
        # ADOPTION TIE-BREAK. A literal fits several slots at once — `-5` fits
        # `abs(int32)` AND `abs(float64)` — so "fits" alone cannot choose, and
        # reporting that as ambiguous would flag `abs(-5)`, which compiles and
        # runs today. The adoption rule already says which slot wins: the
        # literal's family is settled first by the decimal point, and within
        # that family it takes the SMALLEST width that holds its value.
        # Widening out of the family is what is left when the
        # family offers no slot — never something width can argue for.
        cheapest_cost = min(costs)
        # A unique cheapest slot is the adoption rule's answer; a tie stays ambiguous below.
        if costs.count(cheapest_cost) == 1:
            return matches[costs.index(cheapest_cost)], Resolution.RESOLVED
    # ZERO matches and SEVERAL are different errors and must not share a verdict.
    # Zero means "no overload of this name accepts these arguments" — the
    # `CREATE NumberColumn(name, Column[String], src)` shape, which the legacy
    # matcher answers by silently returning `candidates[0]` and leaving clang to
    # find it. Several means the call is genuinely undecided. The first names a
    # wrong call; the second names an under-specified one.
    if matches:
        return None, Resolution.AMBIGUOUS
    # ARITY and TYPE are different failures and must not share a verdict.
    # "No overload takes 3 arguments" is decidable from the DECLARATION alone —
    # it needs no type reasoning, it cannot be wrong, and it is check (b).
    # "An overload takes 1 argument but not one of THAT type" needs the full
    # assignability rule and is check (c), which is not
    # live yet. Reporting the second as the first is how a correct call gets
    # rejected: `append((v RSHIFT 8) BAND 0xFF)` has the right arity and a
    # provably-masked argument, and only check (c) can judge it.
    if not any(
        len(getattr(candidate, "params", None) or []) == len(arg_types) for candidate in candidates
    ):
        return None, Resolution.WRONG_ARITY
    # A NO_MATCH is a hard error, so it may only be reported when every
    # candidate was actually COMPARABLE. If any candidate takes an unbound type
    # parameter, this call cannot be judged until monomorphization binds it
    # — that is UNDECIDABLE, and reporting it as a mismatch would reject correct
    # generic code (templates get their own pass).
    if any(
        _mentions_type_param(_parameter_type(parameter, resolve), type_params)
        for candidate in candidates
        for parameter in (getattr(candidate, "params", None) or [])
    ):
        # ONE candidate of the call's arity is no choice at all: a different argument
        # count can never be the overload, so this is the lone-candidate rule above,
        # applied to the candidates the arity leaves, and whether its arguments fit stays
        # check (c)'s question. Without it a second `appendRange(other, off, n)` beside
        # `NativeArray[T].appendRange(other)` left every call on a `binary[]` receiver
        # unresolved, and build_ir refused to choose (an E9039 at 0:0).
        same_arity = [
            candidate
            for candidate in candidates
            if len(getattr(candidate, "params", None) or []) == len(arg_types)
        ]
        if len(same_arity) == 1:
            return same_arity[0], Resolution.RESOLVED
        return None, Resolution.UNDECIDABLE
    return None, Resolution.NO_MATCH


def is_literal_argument(expr) -> bool:
    """Does:    tests whether a call argument is a literal, in the public form of _is_literal.
    When:    analyze/expr_diagnostics._check_create_args, which hands a format argument's literal to
             resolution by its type alone.
    Expects: expr: an argument expression, or None.
    Returns: True for a numeric or char literal, signed or not, and for a constant integer
             expression; False otherwise.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    return _is_literal(expr)


def _const_int(expr):
    """Does:    evaluates a compile-time-constant integer expression built from integer literals,
             unary +/- and binary +/-.
    When:    _is_literal, _literal_cost and _literal_fits here; analyze/support._const_fits, which
             imports it.
    Expects: expr: an AST expression, or None.
    Returns: the integer value; None for anything else, including a float, a char, a variable or any
             other operator.
    Mutates: nothing.
    Fails:   returns None for what it cannot evaluate, so the caller falls through to the ordinary
             type comparison.
    Errors:  never.

    `computeBitsN(52, 0 - 1074, ...)` writes a negative constant as a subtraction,
    and the adoption rule should treat it exactly as it treats `-1074`: the value is
    known at compile time, so the expression has no more inherent width than a
    literal does. Only `+`/`-` over constants: this is a width question, not a
    constant folder. (Moved here from analyze/support.py so overload resolution ranks
    `roundTo(0 - 2)` as it ranks `roundTo(-2)`.)
    """
    if isinstance(expr, INTEGER_LITERALS):
        return getattr(expr, "value", None)
    if isinstance(expr, UnaryExpr) and getattr(expr, "op", None) in ("-", "+"):
        v = _const_int(getattr(expr, "expr", None))
        return None if v is None else (-v if expr.op == "-" else v)
    if isinstance(expr, BinaryExpr) and getattr(expr, "op", None) in ("+", "-"):
        left = _const_int(getattr(expr, "left", None))
        right = _const_int(getattr(expr, "right", None))
        if left is None or right is None:
            return None
        return left + right if expr.op == "+" else left - right
    return None


def _is_literal(expr) -> bool:
    """Does:    tests whether an expression is a literal: a numeric or char literal, sign and all,
             or a constant integer expression.
    When:    resolve_overload_strict, deciding whether a slot is ranked by value;
             is_literal_argument; analyze/support.slot_verdict, which imports it.
    Expects: expr: an AST expression, or None.
    Returns: True for `5`, `-5`, `0 - 5`, `2.5`, `'a'`; False for `-x` and for None.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.
    """
    if _const_int(expr) is not None:
        return True
    while isinstance(expr, UnaryExpr) and getattr(expr, "op", None) in ("-", "+"):
        expr = getattr(expr, "expr", None)
    return isinstance(expr, (*INTEGER_LITERALS, FloatLit, CharLit))


_INTEGER_KINDS = frozenset({"signed_int", "unsigned_int", "binary"})
_UNBOUNDED_WIDTH = 1 << 16


def _widening_cost(argument_type, parameter_type) -> "tuple[int, int] | None":
    """Does:    ranks a typed primitive argument widening implicitly into a primitive parameter.
    When:    resolve_overload_strict, for a non-literal argument that matched no slot exactly.
    Expects: argument_type, parameter_type: resolved types, or None.
    Returns: (family, width), lower is better: family 0 when the argument stays in its family
             (integer to integer, float to float) and _CROSS_FAMILY when it leaves it; width is the
             parameter's bit width, or 1 << 16 for `number`, which has none. None when either is not
             a primitive, the two are the same, or `primitives.widens_to` refuses.
    Mutates: nothing.
    Fails:   returns None when the argument does not widen; another rule may still accept the slot.
    Errors:  never.

    Same shape as _literal_cost and compared the same way, so the widening that
    changes least wins: staying in the family beats leaving it,
    then the narrowest target.
    """
    argument_name = _canon(head_name(argument_type) or "")
    parameter_name = _canon(head_name(parameter_type) or "")
    source = primitives.get(argument_name)
    target = primitives.get(parameter_name)
    if (
        source is None
        or target is None
        or argument_name == parameter_name
        or not primitives.widens_to(argument_name, parameter_name)
    ):
        return None
    same_family = (source.kind in _INTEGER_KINDS and target.kind in _INTEGER_KINDS) or (
        source.kind == "float" and target.kind == "float"
    )
    # `number` has no fixed width: it is the widest target, so it is the last chosen.
    return (0 if same_family else _CROSS_FAMILY, target.bit_width or _UNBOUNDED_WIDTH)


def _literal_cost(expr, param_type) -> tuple[int, int]:
    """Does:    ranks a slot a literal already fits, by family first and width second.
    When:    resolve_overload_strict, after _literal_fits accepts the slot.
    Expects: expr: the literal argument expression. param_type: the parameter's resolved type.
    Returns: (family, width), lower is better: family 0 when the literal and the slot share a family
             (integer or constant integer expression into an integer kind, float into float, char
             into char), else _CROSS_FAMILY; width the slot's bit width, or 0 when it has none.
             (_CROSS_FAMILY, 0) for a non-primitive slot.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Two decisions in order, and the ORDER is the rule:

      1. **Family is decided first, by the decimal point.** A literal written
         with one is a float, full stop; one written without is an int. The
         parser has already made that call (it is `FloatLit` vs `IntLit`), so
         this function reads the verdict rather than re-deriving it. A literal
         therefore never leaves its own family while a slot in that family is
         available; widening an int into a float parameter is what happens when
         there is no int slot, not a candidate weighed against one.
      2. **Width breaks ties inside the family**: the narrowest slot that holds
         the value, the "smallest size available" half of the adoption rule.

    Returned as a TUPLE so the comparison is lexicographic: no width difference
    can ever outvote the family decision, which is what "decided first" means.
    """
    parameter_primitive = primitives.get(_canon(head_name(param_type) or ""))
    # A non-primitive slot has no family or width to rank by; it ranks as out-of-family.
    if parameter_primitive is None:
        return (_CROSS_FAMILY, 0)
    # A sign is not part of the literal's family: `-5` is as much an int as `5`.
    unsigned_literal = expr
    while isinstance(unsigned_literal, UnaryExpr) and getattr(unsigned_literal, "op", None) in (
        "-",
        "+",
    ):
        unsigned_literal = getattr(unsigned_literal, "expr", None)
    same_family = (
        (
            (isinstance(unsigned_literal, INTEGER_LITERALS) or _const_int(expr) is not None)
            and parameter_primitive.kind in ("signed_int", "unsigned_int", "binary")
        )
        or (isinstance(unsigned_literal, FloatLit) and parameter_primitive.kind == "float")
        or (isinstance(unsigned_literal, CharLit) and parameter_primitive.kind == "char")
    )
    return (0 if same_family else _CROSS_FAMILY, getattr(parameter_primitive, "bit_width", 0) or 0)


def _literal_fits(expr, param_type) -> bool:
    """Does:    tests whether a literal argument fits a parameter's type by value.
    When:    resolve_overload_strict, before it ranks a literal slot; analyze/support.slot_verdict,
             which imports it.
    Expects: expr: an argument expression, or None. param_type: the parameter's resolved type, or
             None.
    Returns: True when: the slot is `number` and the literal is a float or a constant integer; a
             float literal meets a float slot; a char literal meets any char slot; a constant
             integer meets a float slot, or an integer-family slot (signed, unsigned, binary) whose
             range holds its value. False otherwise.
    Mutates: nothing.
    Fails:   returns False for None arguments, an unnamed or non-primitive slot, a non-literal, and
             an integer kind with no known range.
    Errors:  never.

    An integer literal never fits a char slot, so it never silently becomes a
    character. A SIGNED literal is still a literal: the parser builds `-5` as
    UnaryExpr("-", IntLit(5)), so the integer case is judged by the value _const_int
    folds and the float case unwraps the sign. A char literal is not checked
    against the slot's width here.

    The same rule lives in common/literal_types (`fits`, `adopts`), which
    analyze/expr_typing._literal_adopts now calls. Collapsing the two is
    deliberately NOT done mid-phase: the literal_types rule decides TYPES, and a
    change there moves emit.
    """
    # No argument expression or no declared slot type: nothing to judge a fit against.
    if expr is None or param_type is None:
        return False
    param_type_name = head_name(param_type)
    # An unnamed slot type cannot be looked up as a primitive.
    if not param_type_name:
        return False
    parameter_primitive = primitives.get(_canon(param_type_name))
    # Literals adopt only primitive slots; a class parameter is never a fit by value.
    if parameter_primitive is None:
        return False
    # A SIGNED literal is still a literal. The parser builds `-5` as
    # UnaryExpr("-", IntLit(5)), so an `isinstance(expr, INTEGER_LITERALS)` test sees a
    # UnaryExpr and declines — which made `abs(-5)` match neither `abs(int32)`
    # nor `abs(float64)` and report NO_MATCH on a smoke that compiles and runs.
    # The integer case is judged by the VALUE it denotes (`_const_int` folds the
    # sign, and a `0 - 5` spelling, into it); the float case unwraps the sign to
    # reach the literal node, since a float's fit is by family alone.
    constant = _const_int(expr)
    while (
        isinstance(expr, UnaryExpr)
        and getattr(expr, "op", None) in ("-", "+")
        and isinstance(getattr(expr, "expr", None), (*INTEGER_LITERALS, FloatLit))
    ):
        expr = expr.expr
    # Every fixed-width integer or float widens into `number`, so
    # a numeric literal fits a `number` slot whatever its value. `_literal_cost`
    # ranks it out of family, so a fixed-width slot that holds the value still wins.
    if parameter_primitive.kind == "number":
        return constant is not None or isinstance(expr, FloatLit)
    # A float literal fits only a float slot.
    if isinstance(expr, FloatLit):
        return parameter_primitive.kind == "float"
    # A char literal fits only a char slot.
    if isinstance(expr, CharLit):
        return parameter_primitive.kind == "char"
    # Anything that is not a literal or a constant integer expression never adopts by value.
    if constant is None:
        return False
    # An integer always widens into a float slot, whatever its value.
    if parameter_primitive.kind == "float":
        return True
    # Outside the integer family an integer literal never fits — it never becomes a char.
    if parameter_primitive.kind not in ("signed_int", "unsigned_int", "binary"):
        return False
    lowest_value, highest_value = primitives.int_range(parameter_primitive)
    # An integer kind with no known range cannot prove the value fits.
    if lowest_value is None or highest_value is None:
        return False
    # `constant` already carries the sign (`-5`, `0 - 5`).
    return lowest_value <= constant <= highest_value


def _array_shape(t) -> "str | None":
    """Does:    classifies a type's array shape for overload matching.
    When:    resolve_overload_strict, so an array argument never matches a scalar parameter whose
             head is its element.
    Expects: t: a resolved type, or None.
    Returns: "nd" for `T[,]`; "array" for `T[]`, `T[N]` or `T[N+]` (a fixed array lands in a `T[]`
             slot); "scalar" otherwise; None for None or an unknown `?` type.
    Mutates: nothing.
    Fails:   returns None when the type is not known, which never disqualifies.
    Errors:  never.
    """
    from compiler.common.type_reading import is_dynamic_array, is_fixed_array, is_ndarray

    if t is None or head_name(t) in (None, "?"):
        return None
    if is_ndarray(t):
        return "nd"
    if is_dynamic_array(t) or is_fixed_array(t):
        return "array"
    return "scalar"


def _parameter_type(parameter, resolve):
    """Does:    resolves a candidate parameter's declared type through the caller's `resolve`.
    When:    resolve_overload and resolve_overload_strict, for every slot they compare.
    Expects: parameter: a parameter declaration with a `type`. resolve: the caller's
             TypeRef-to-resolved-type function.
    Returns: the resolved type; None when the parameter declares no type.
    Mutates: nothing.
    Fails:   never.
    Errors:  none of its own; an error raised by `resolve` propagates.
    """
    declared = getattr(parameter, "type", None)
    return resolve(declared) if declared is not None else None


def _mentions_type_param(resolved, tparams) -> bool:
    """Does:    tests whether a parameter's type mentions an unbound type parameter, in its head or
             any type argument.
    When:    resolve_overload_strict, deciding UNDECIDABLE rather than NO_MATCH.
    Expects: resolved: a resolved type, or None. tparams: the type-parameter names in scope, or
             None.
    Returns: True for `T`, `T[]`, `Array[T]` and `Dictionary[String, T]` when `T` is in `tparams`;
             False otherwise.
    Mutates: nothing.
    Fails:   returns False when there is no type or no type parameter in scope.
    Errors:  never.

    A parameter that does is not decidable here: its real type is fixed at
    instantiation.
    """
    # No type to inspect, or no type parameters in scope to mention.
    if resolved is None or not tparams:
        return False
    # The type itself is a type parameter (`T`, and `T[]` through its element).
    if resolved.kind is TypeKind.TYPE_PARAM and head_name(resolved) in tparams:
        return True
    return any(_mentions_type_param(type_argument, tparams) for type_argument in resolved.args)


def _type_names_match(pt, at) -> bool:
    """Does:    tests whether two types name the same type, head and type arguments.
    When:    resolve_overload_strict, for an exact-match slot; itself, for each type argument.
    Expects: pt: the parameter's resolved type. at: the argument's resolved type.
    Returns: True when the canonical heads agree and every type argument matches, positionally and
             recursively, or either side has no type arguments; False when the heads differ or the
             argument counts differ.
    Mutates: nothing.
    Fails:   never.
    Errors:  never.

    Comparing head names alone cannot separate overloads that differ only in a
    generic argument, and the corpus has them: `NumberColumn` declares
    `INIT(String, mda::Column[int64], ...)` alongside
    `INIT(String, mda::Column[float64], ...)`. Both heads are `Column`, so a
    head-only compare matched BOTH and the call was unresolvable, while the legacy
    `resolve_overload`, which is equally head-only, silently returned
    `candidates[0]` and so resolved a float64 call against the int64 overload.

    A side that carries no type arguments is a wildcard, so a partially-known
    instantiation narrows without being able to wrongly reject.
    """
    parameter_type_name = head_name(pt)
    argument_type_name = head_name(at)
    # Different heads are different types, whatever their arguments.
    if _canon(parameter_type_name) != _canon(argument_type_name):
        return False
    parameter_type_arguments = list(head_args(pt))
    argument_type_arguments = list(head_args(at))
    if not parameter_type_arguments or not argument_type_arguments:
        return True  # one side uninstantiated — no evidence
    # `Map[K, V]` against `Map[K]` cannot be the same instantiation.
    if len(parameter_type_arguments) != len(argument_type_arguments):
        return False
    return all(
        _type_names_match(parameter_type_argument, argument_type_argument)
        for parameter_type_argument, argument_type_argument in zip(
            parameter_type_arguments, argument_type_arguments
        )
    )
