// EV_numeric.hpp — checked arithmetic and the numeric helpers.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// What is here:
//   - the checked integer operations: `/`, `%`, `~/`, `+ - *` and the shifts,
//     each of which raises MathError where C would be undefined or would wrap;
//   - the "proven" forms the compiler uses where it has proved a check
//     unnecessary, and the counters that test those proofs;
//   - integer power and factorial, and float power;
//   - `EvNumeric`, a value that holds any numeric primitive.
//
// This is a floor header: it depends on no kernel class. It has no namespace
// of its own: ENVZN.hpp includes it from inside `namespace ENVZN { ... }`.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics. A family generated per type
// shares one comment: above its `#define`, or one carrying an `Applies to:` line.
#pragma once

#include <algorithm>          // std::max, std::swap
#include <cstdint>            // int32_t, uint8_t
#include <cstring>            // std::memcpy, std::memmove
#include <initializer_list>   // std::initializer_list
#include <utility>            // std::move
#include <type_traits>        // std::conditional_t / is_void_v (checked-binop width)
#include <variant>            // std::variant (for EvNumeric below)

// The two raises this file uses. They are declared here and defined in
// EV_helpers.hpp, where the Error classes are complete; their contracts are
// with the definitions. The first raises IndexOutOfBoundsError, the second
// MathError.
[[noreturn]] void _value_array_throw_oob(int64_t idx, int64_t length);
[[noreturn]] void _ev_math_throw(const char* msg);

// Floor division, `~/`. The result is an integer, floored toward negative
// infinity (`-7 ~/ 2 == -4`).
//
// Does:    a ~/ b: the quotient rounded toward negative infinity, as an R.
// When:    the `~/` operator.
// Expects: a, b: integers or floats. R: the result type, an integer.
// Returns: the floored quotient.
// Frees:   nothing.
// Fails:   never returns on a zero divisor, a non-finite float operand, or a result outside R's
//          (for floats, int64's) range.
// Panics:  MathError: "floor division by zero", "floor division on a non-finite operand" or "floor
//          division result out of range".
template <typename R, typename A, typename B>
inline R _ev_floordiv(A a, B b) {
    if (b == 0) _ev_math_throw("floor division by zero");
    if constexpr (std::is_floating_point<A>::value || std::is_floating_point<B>::value) {
        double da = static_cast<double>(a);
        double db = static_cast<double>(b);
        if (!std::isfinite(da) || !std::isfinite(db))
            _ev_math_throw("floor division on a non-finite operand");
        double q = std::floor(da / db);
        if (q < -9223372036854775808.0 || q >= 9223372036854775808.0)
            _ev_math_throw("floor division result out of range");
        return static_cast<R>(q);
    } else {
        R aa = static_cast<R>(a);
        R bb = static_cast<R>(b);
        if constexpr (std::is_signed<R>::value) {
            if (bb == -1 && aa == std::numeric_limits<R>::min())
                _ev_math_throw("floor division result out of range");
        }
        R q = aa / bb;
        if constexpr (std::is_signed<R>::value) {
            R rem = aa % bb;
            if (rem != 0 && ((aa < 0) != (bb < 0))) q -= 1;  // floor toward negative infinity
        }
        return q;
    }
}

// ── Checked integer `/`, `%` and shifts ──────────────────────────────────────
//
// The raw machine operations are undefined for three inputs, and what an
// undefined operation does differs by target:
//   * `n / 0`: returns 0 on ARM, and kills the process (SIGFPE) on x86, so the
//     same program computes a wrong answer on one and crashes on the other.
//   * the minimum value divided by -1: the true quotient is not representable.
//   * a shift by more than the operand's width.
// None of that is compatible with the memory-safety floor (Constitution I.A).
// So each of these checks first and raises MathError, which unwinds like any
// PANIC: CLEANUP and FINALLY run, and RECOVER (MathError) catches it. A defect
// becomes a graceful, recoverable failure.
//
// Cost: none where it matters. The compiler uses these only where it cannot
// prove the operand safe; a constant non-zero divisor or a constant in-range
// shift count is the raw operator. That is the same prove-or-check model as the
// array bounds check and HOTLOOP (Constitution I.H.iii(f)). The floor is never
// traded, so unlike ASSERT these are not removed under `-prod`.
//
// Float division is not undefined (it yields an infinity or a NaN), so it is
// deliberately left raw and never comes here.

// Does:    a / b, truncated toward zero, as an R.
// When:    an integer `/` the compiler could not prove safe.
// Expects: a, b: integers. R: the result type.
// Returns: the quotient.
// Frees:   nothing.
// Fails:   never returns on a zero divisor, or on the minimum value divided by -1.
// Panics:  MathError: "division by zero" or "division overflow (minimum value divided by -1)".
template <typename R, typename A, typename B>
inline R _ev_checkdiv(A a, B b) {
    R aa = static_cast<R>(a);
    R bb = static_cast<R>(b);
    if (bb == 0) _ev_math_throw("division by zero");
    if constexpr (std::is_signed<R>::value) {
        // The minimum divided by -1 overflows: the quotient is not representable in R.
        if (bb == -1 && aa == std::numeric_limits<R>::min())
            _ev_math_throw("division overflow (minimum value divided by -1)");
    }
    return static_cast<R>(aa / bb);
}

// Does:    a % b, as an R; the sign follows `a`.
// When:    an integer `%` the compiler could not prove safe.
// Expects: a, b: integers. R: the result type.
// Returns: the remainder.
// Frees:   nothing.
// Fails:   never returns on a zero divisor, or on the minimum value modulo -1.
// Panics:  MathError: "modulo by zero" or "modulo overflow (minimum value modulo -1)".
template <typename R, typename A, typename B>
inline R _ev_checkmod(A a, B b) {
    R aa = static_cast<R>(a);
    R bb = static_cast<R>(b);
    if (bb == 0) _ev_math_throw("modulo by zero");
    if constexpr (std::is_signed<R>::value) {
        // The minimum modulo -1 is undefined for the same reason the division is.
        if (bb == -1 && aa == std::numeric_limits<R>::min())
            _ev_math_throw("modulo overflow (minimum value modulo -1)");
    }
    return static_cast<R>(aa % bb);
}

// Checked `+`, `-` and `*`: the overflow-PANIC default of Constitution
// I.F.ii(a.iii). A bare integer `+`, `-` or `*` whose result leaves the type's
// range raises MathError (it unwinds with CLEANUP, and RECOVER can catch it);
// it never wraps silently. `__builtin_{add,sub,mul}_overflow` computes into
// `res` and reports overflow in one instruction and a well-predicted branch.
// The compiler uses these only where it cannot prove the operation safe. The
// explicit modular escape is `&+ &- &*` (Constitution I.F.ii(a.iv), the
// ev_wrap* functions), which never comes here.
//
// The check runs at R, the Envzn result type, which the compiler passes
// explicitly. It must not run at the type the machine's integer promotions
// would give, because that is not the width Envzn says the expression has. For
// any R narrower than `int` the two disagree, silently:
//
//     int8 a = 100
//     int8 c = a + a        // checked at `int`: 200 fits, so no PANIC,
//                           // then truncated into 8 bits: c == -56
//
// That would be a wrong answer with no diagnostic.
//
// R defaults to `void`, so the two-argument form compiles too; with R = void
// the check runs at the promoted type of `a OP b`.
//
// The operands are taken by const reference and cast to R inside, so a value
// that is not itself an integer but converts to one becomes a plain integer
// before it reaches the overflow builtin.
//
// Does:    a + b, a - b or a * b (by name), as an R.
// When:    an integer `+`, `-` or `*` the compiler could not prove safe.
// Expects: a, b: integers. R: the Envzn result type.
// Returns: the exact result.
// Frees:   nothing.
// Fails:   never returns when the result leaves R's range.
// Panics:  MathError: "integer addition overflow", "integer subtraction overflow" or "integer
//          multiplication overflow".
// Applies to: _ev_checkadd, _ev_checksub, _ev_checkmul
#define EV_CHECKED_BINOP(name, builtin, cppop, msg)                            \
    template <typename R = void, typename A, typename B>                       \
    inline auto name(const A& a, const B& b) {                                 \
        using W = std::conditional_t<std::is_void_v<R>, decltype(a cppop b), R>;\
        W aa = static_cast<W>(a), bb = static_cast<W>(b), res;                 \
        if (builtin(aa, bb, &res)) _ev_math_throw(msg);                        \
        return res;                                                            \
    }

EV_CHECKED_BINOP(_ev_checkadd, __builtin_add_overflow, +, "integer addition overflow")
EV_CHECKED_BINOP(_ev_checksub, __builtin_sub_overflow, -, "integer subtraction overflow")
EV_CHECKED_BINOP(_ev_checkmul, __builtin_mul_overflow, *, "integer multiplication overflow")
#undef EV_CHECKED_BINOP

// ── Proven arithmetic, and the test of the proofs ────────────────────────────
// `_ev_proven_{add,sub,mul}` marks an operation the compiler proved cannot
// overflow its result width. In an ordinary build these are the raw operation:
// one inlined instruction, no branch and no exit from the loop, which is the
// point, since it is the exit (not the compare) that stops a loop from being
// rotated and unrolled.
//
// Under `-DEV_VERIFY_ELISION` they test the proof. The operation is performed
// with overflow detection, and a violation is counted, not raised, so one run
// reports every violation instead of stopping at the first. A non-zero
// violation count means the compiler dropped a check that was needed, and the
// build must be treated as failed.
//
// `checked` counts executions, because a run that verified nothing would
// report zero violations and look exactly like a clean one. Zero violations
// means something only beside a non-zero checked count.
#ifdef EV_VERIFY_ELISION
inline unsigned long long _ev_elision_checked    = 0;
inline unsigned long long _ev_elision_violations = 0;

// Bounds proofs are counted separately from arithmetic ones. Both are proofs
// the compiler made, but they fail differently: a wrong overflow proof yields a
// wrong number, and a wrong bounds proof is an out-of-bounds read, which breaks
// the memory-safety floor (Constitution I.A). The report must say which kind
// failed without the run being repeated.
//
// The bounds counters are the ones in EV_arr.c: an array's proven cell
// (`_ev_arr_proven_at`, below) counts into them, so these names refer to the
// same three and one report covers both.
inline unsigned long long& _ev_bounds_checked     = ::ev_arr_bounds_checked;
inline unsigned long long& _ev_bounds_violations  = ::ev_arr_bounds_violations;

// Proven writes are bounds proofs too, so they count into the two bounds
// counters above, and a wrong one fails the test exactly as a wrong read does.
// This third counter only says how many of the bounds checks were writes.
inline unsigned long long& _ev_fill_writes        = ::ev_arr_fill_writes;

// Prints the five counters to standard error when the program ends.
struct _EvElisionReport {
    ~_EvElisionReport() {
        std::fprintf(stderr,
                     "EV_ELISION checked=%llu violations=%llu "
                     "bounds_checked=%llu bounds_violations=%llu fill_writes=%llu\n",
                     _ev_elision_checked, _ev_elision_violations,
                     _ev_bounds_checked, _ev_bounds_violations, _ev_fill_writes);
    }
};
inline _EvElisionReport _ev_elision_report_instance;

// Does:    a + b, a - b or a * b (by name), with no overflow check.
// When:    an integer operation the compiler proved cannot overflow.
// Expects: a, b: integers.
// Returns: the result.
// Frees:   nothing.
// Fails:   never; under EV_VERIFY_ELISION an overflow is counted, not raised.
// Panics:  never.
// Applies to: _ev_proven_add, _ev_proven_sub, _ev_proven_mul
#define _EV_PROVEN_OP(NAME, OP, BUILTIN)                                       \
    template <typename A, typename B>                                          \
    inline auto NAME(const A& a, const B& b) -> decltype(a OP b) {             \
        decltype(a OP b) aa = a, bb = b, res;                                  \
        ++_ev_elision_checked;                                                 \
        if (BUILTIN(aa, bb, &res)) ++_ev_elision_violations;                   \
        return res;                                                            \
    }
#else
#define _EV_PROVEN_OP(NAME, OP, BUILTIN)                                       \
    template <typename A, typename B>                                          \
    inline auto NAME(const A& a, const B& b) -> decltype(a OP b) {             \
        return a OP b;                                                         \
    }
#endif

_EV_PROVEN_OP(_ev_proven_add, +, __builtin_add_overflow)
_EV_PROVEN_OP(_ev_proven_sub, -, __builtin_sub_overflow)
_EV_PROVEN_OP(_ev_proven_mul, *, __builtin_mul_overflow)
#undef _EV_PROVEN_OP

// `_ev_proven_at`: the same for a subscript. It marks an index the compiler
// proved in range, so the bounds branch is gone and the element is read
// straight out of the storage. In an ordinary build it is `arr.proven_at(i)`,
// the container's own unchecked access; the container owns that access and
// this helper owns only the counting.
//
// Under -DEV_VERIFY_ELISION it evaluates the claim again, `0 <= i <
// arr.length()`, and counts a violation instead of raising, so one run reports
// every violation. It still performs the read, deliberately: the point is to
// survey every such site in a realistic run.
//
// A forwarding reference and `decltype(auto)` keep constness and value
// category intact, because a write target must stay assignable.
//
// The index is `int64_t`, matching an array's length. A narrower index would
// truncate, and past 2^31 the truncation is negative: a read before the block,
// on the one path where nothing checks.
//
// Does:    element `i` of `arr`, with no bounds check.
// When:    a subscript the compiler proved in range.
// Expects: arr: any container with `proven_at` and `length`. i: proven in range.
// Returns: a reference to the element.
// Frees:   nothing.
// Fails:   never; a violation is only counted (EV_VERIFY_ELISION).
// Panics:  never.
template <typename A>
inline decltype(auto) _ev_proven_at(A&& arr, int64_t i) {
#ifdef EV_VERIFY_ELISION
    ++_ev_bounds_checked;
    if (i < 0 || i >= arr.length()) ++_ev_bounds_violations;
#endif
    return arr.proven_at(i);
}

// The same for a plain array of cells, which is what a CONSTANT table is. Its
// length is its extent, so the test compares against `N`, and the read is the
// cell itself. Overload resolution prefers this form to the one above for any
// array.
//
// Does:    cell `i` of a fixed array, with no bounds check.
// When:    a subscript of a CONSTANT table that the compiler proved in range.
// Expects: arr: the array. i: proven in range.
// Returns: a reference to the cell.
// Frees:   nothing.
// Fails:   never; a violation is only counted (EV_VERIFY_ELISION).
// Panics:  never.
template <typename T, std::size_t N>
inline T& _ev_proven_at(T (&arr)[N], int64_t i) {
#ifdef EV_VERIFY_ELISION
    ++_ev_bounds_checked;
    if (i < 0 || i >= (int64_t)N) ++_ev_bounds_violations;
#endif
    return arr[i];
}

// An array's proven cell: the same claims over the array's storage, `EvArr`
// (STRUCT EvArr in structs.ev, complete here through EV_foreign.hpp). These are
// not on NativeArray's surface, so a developer cannot reach them; the compiler
// uses them where it proved the index. They count into the counters in
// EV_arr.c, which the three references above name. EV_arr.h declares the same
// four as C functions.
//
// Does:    the address of cell `i`, with no bounds check.
// When:    a read the compiler proved in range.
// Expects: a: a live array. i: proven in range. esz: the element's size.
// Returns: a pointer into a's block.
// Frees:   nothing.
// Fails:   never; a violation is only counted (EV_VERIFY_ELISION).
// Panics:  never.
inline void* _ev_arr_proven_at(const ::EvArr* a, int64_t i, size_t esz) {
#ifdef EV_VERIFY_ELISION
    ++_ev_bounds_checked;
    if (i < 0 || i >= a->length) ++_ev_bounds_violations;
#endif
    return (char*)a->data + i * (int64_t)esz;
}

// An N-D array's proven cell: `c` holds one coordinate per axis (`rank` of
// them), each proven inside its extent, so the cell is the column-major offset
// with no check per axis. Under -DEV_VERIFY_ELISION each coordinate is checked
// against `dims[k]`, and an out-of-range access counts as one violation.
//
// Does:    the address of the cell at coordinates `c`, with no bounds check.
// When:    an N-D read the compiler proved in range.
// Expects: a: a live array. c: `rank` coordinates, each proven in range. esz: the element's size.
// Returns: a pointer into a's block.
// Frees:   nothing.
// Fails:   never; a violation is only counted (EV_VERIFY_ELISION).
// Panics:  never.
inline void* _ev_ndarr_proven_at(const ::EvNdArr* a, const int64_t* c, int rank, size_t esz) {
    int64_t off = 0;
#ifdef EV_VERIFY_ELISION
    ++_ev_bounds_checked;
    for (int k = 0; k < rank; ++k) {
        if (c[k] < 0 || c[k] >= a->dims[k]) { ++_ev_bounds_violations; break; }
    }
#endif
    for (int k = 0; k < rank; ++k) off += c[k] * a->strides[k];
    return (char*)a->data + off * (int64_t)esz;
}

// The claim is `0 <= i < capacity`: the cell is past the length by design (the
// length is set once, after the loop), and it is real storage, never a grow. A
// violating write lands in the per-thread scratch cell, so the heap survives.
//
// Does:    the address to write cell `i`, with no bounds check.
// When:    a write the compiler proved within capacity (a loop that fills to a stated size).
// Expects: a: a live array. i: proven below capacity. esz: the element's size.
// Returns: the cell; the scratch cell for a violation under EV_VERIFY_ELISION.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
inline void* _ev_arr_write_proven_at(::EvArr* a, int64_t i, size_t esz) {
#ifdef EV_VERIFY_ELISION
    ++_ev_bounds_checked;
    ++_ev_fill_writes;
    if (i < 0 || i >= a->capacity) {
        ++_ev_bounds_violations;
        return ::ev_arr__scratch_cell(esz);
    }
#endif
    return (char*)a->data + i * (int64_t)esz;
}

// The length after cells were written straight into the block (a proven fill
// loop, or a FOREIGN call with a LOAD array reporting its count), clamped to
// [0, capacity]. A negative count (C's error return) leaves the array empty,
// and a count past the capacity (an snprintf reporting what it would have
// written) is held at the capacity, so nothing C was not allowed to write
// becomes live.
//
// Does:    sets the length to `n`, clamped to [0, capacity].
// When:    after a proven fill loop, or after C filled a LOAD array.
// Expects: a: a live array. n: the number of cells written.
// Returns: nothing.
// Frees:   nothing.
// Fails:   never; an out-of-range `n` is clamped.
// Panics:  never.
inline void _ev_arr_set_filled(::EvArr* a, int64_t n) {
    if (n < 0) n = 0;
    if (n > a->capacity) n = a->capacity;
    a->length = n;
}

// `_ev_write_proven_at`: the write form, for a container with `proven_at` and
// `capacity`. The compiler uses it only for `dst[dst.length] = e` in a counted
// loop over [0, n) that fills an array `CREATE(n)` reserved just above it
// (Constitution I.H.iii(f.ii)). The cell is past the current length by design,
// since the length is set once after the loop, so the claim is `0 <= i <
// capacity`, not `< length`: the slot is real storage, never a grow.
//
// Under -DEV_VERIFY_ELISION it counts that claim as a bounds check. A violating
// write is not performed, unlike a violating read: a wrong write would corrupt
// the heap and could end the run before the counts print. It lands in a
// per-thread scratch cell instead, and the violation is counted.
//
// Does:    the element to write at `i`, with no bounds check.
// When:    a write the compiler proved within capacity.
// Expects: arr: any container with `proven_at` and `capacity`. i: proven below capacity.
// Returns: a reference to the element; to a scratch cell for a violation under EV_VERIFY_ELISION.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
template <typename A>
inline decltype(auto) _ev_write_proven_at(A&& arr, int64_t i) {
#ifdef EV_VERIFY_ELISION
    ++_ev_bounds_checked;
    ++_ev_fill_writes;
    if (i < 0 || i >= arr.capacity()) {
        ++_ev_bounds_violations;
        using _Cell = std::remove_reference_t<decltype(arr.proven_at(i))>;
        static thread_local _Cell _scratch{};
        return static_cast<decltype(arr.proven_at(i))>(_scratch);
    }
#endif
    return arr.proven_at(i);
}

// Shifts. The legal count is in [0, W), where W is the declared width of the
// shifted operand, `sizeof(T) * 8` (Constitution I.F.ii(c.iv)). The raw
// operator is laxer: it promotes anything narrower than `int`, and so would
// quietly run `int8 x LSHIFT 10` as a 32-bit shift truncated back to 0. Envzn
// refuses it: a value cannot be shifted by more than its own width. Shifting
// significant bits off the end is legitimate; only the count is policed.
//
// The shift itself is evaluated after the usual promotion (defined, since the
// count is known to be below W <= 64) and cast back to T.

// Does:    v << n or v >> n (by name), as a T.
// When:    a shift whose count the compiler could not prove in range.
// Expects: v: the value. n: the count, any integer type.
// Returns: the shifted value.
// Frees:   nothing.
// Fails:   never returns on a count below 0 or at or above T's width.
// Panics:  MathError: "left-shift count out of range for the operand's width" (or "right-shift
//          ...").
// Applies to: _ev_shl, _ev_shr
template <typename T, typename N>
inline T _ev_shl(T v, N n) {
    if (n < 0 || static_cast<std::uint64_t>(n) >= sizeof(T) * 8)
        _ev_math_throw("left-shift count out of range for the operand's width");
    return static_cast<T>(v << n);
}

template <typename T, typename N>
inline T _ev_shr(T v, N n) {
    if (n < 0 || static_cast<std::uint64_t>(n) >= sizeof(T) * 8)
        _ev_math_throw("right-shift count out of range for the operand's width");
    return static_cast<T>(v >> n);
}

// A value that holds any one of Envzn's integer or floating-point primitives.
// It is used where a value is known only to belong to GROUP Numeric.
using EvNumeric = std::variant<
    int8_t, int16_t, int32_t, int64_t, __int128,
    uint8_t, uint16_t, uint32_t, uint64_t, unsigned __int128,
    float, double
>;

// ── Power and factorial: what `x ^ y` and `x!` become. Both raise MathError
//    on overflow, as `+ - *` do. EV_numeric_native.h has the same two in C,
//    returning a status. ──────────────────────────────────────────────────────

// Integer power, by squaring. The exponent is never negative here: the
// compiler sends a negative exponent to float `^`.
//
// Does:    base ^ exp by squaring, every multiply checked.
// When:    integer `^`.
// Expects: base, exp: T; exp <= 0 gives 1.
// Returns: the power.
// Frees:   nothing.
// Fails:   never returns when a product leaves T's range.
// Panics:  MathError: "integer power overflow".
// C-EQUIVALENT (#117): ev_ipow_<w> for the ten integer widths, in EV_numeric_native.c. Delete with the C++ backend at stage 10.
template<class T>
inline T ev_ipow(T base, T exp) {
    // Integer `^` shares the overflow rule (Constitution I.F.ii(a.iii)): a
    // product that leaves T's range raises MathError and does not wrap. Each
    // multiply (into `result`, and the square for the next bit) is checked; the
    // square is guarded by `exp > 0`, so it is only computed, and only checked,
    // when a further bit will use it.
    T result = 1;
    while (exp > 0) {
        if (exp & 1) {
            if (__builtin_mul_overflow(result, base, &result))
                _ev_math_throw("integer power overflow");
        }
        exp >>= 1;
        if (exp > 0) {
            if (__builtin_mul_overflow(base, base, &base))
                _ev_math_throw("integer power overflow");
        }
    }
    return result;
}

// Float power: `^` whose result type is float64, which includes every negative
// exponent. It is libm's `pow`, named here so the binding is in one place.
//
// Does:    base ^ exp, as a float64.
// When:    `^` with a float result.
// Expects: base, exp: any float64.
// Returns: the power; an infinity or a NaN as IEEE 754 says.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
// C-EQUIVALENT (#117): pow itself, in libm. Delete with the C++ backend at stage 10.
inline double _ev_pow(double base, double exp) { return ::pow(base, exp); }

// Integer factorial: the product 1*2*...*n. An empty product is 1, so n <= 1
// yields 1, including a negative n at run time.
//
// Does:    n! (factorial), every multiply checked.
// When:    postfix `!`.
// Expects: n: T; n <= 1 gives 1.
// Returns: the factorial.
// Frees:   nothing.
// Fails:   never returns when a product leaves T's range.
// Panics:  MathError: "integer factorial overflow".
// C-EQUIVALENT (#117): ev_factorial_<w> for the ten integer widths, in EV_numeric_native.c. Delete with the C++ backend at stage 10.
template<class T>
inline T ev_factorial(T n) {
    // `!` shares the overflow rule (Constitution I.F.ii(a.iii)): 13! overflows
    // int32 and 21! overflows int64, and each is a MathError, not a silent wrap.
    T result = 1;
    for (T i = 2; i <= n; ++i)
        if (__builtin_mul_overflow(result, i, &result))
            _ev_math_throw("integer factorial overflow");
    return result;
}
