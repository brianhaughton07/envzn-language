// EV_tuple.hpp — `_EvTuple<Ts...>`: the tuple behind a multi-value RETURNS and a pipe result.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// A method that returns several values returns one of these. It is a recursive
// heterogeneous tuple with index-based `_EvGet`, a `_EvMakeTuple` helper, and
// brace or variadic construction, and nothing more (no structured bindings, no
// apply, no size query). It can hold move-only members such as `_ev_unique<T>`.
//
// It uses nothing from the standard library: moves and forwards are
// `static_cast`s, and a few local type helpers stand in for <type_traits>. It
// has no namespace of its own: ENVZN.hpp includes it from inside
// `namespace ENVZN { ... }`, before the kernel's emitted class headers, so
// those classes can return one.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#pragma once

// ── local type helpers: remove a reference, remove const/volatile, both
//    (decay), enable-if, and "is this an _EvTuple" ──
template <class T> struct _ev_rm_ref_      { using type = T; };
template <class T> struct _ev_rm_ref_<T&>  { using type = T; };
template <class T> struct _ev_rm_ref_<T&&> { using type = T; };
template <class T> struct _ev_rm_cv_             { using type = T; };
template <class T> struct _ev_rm_cv_<const T>    { using type = T; };
template <class T> struct _ev_rm_cv_<volatile T> { using type = T; };
template <class T>
using _ev_decay_t_ = typename _ev_rm_cv_<typename _ev_rm_ref_<T>::type>::type;
template <bool, class T = void> struct _ev_enable_if_ {};
template <class T> struct _ev_enable_if_<true, T> { using type = T; };
template <class T> struct _ev_is_evtuple_ { static constexpr bool value = false; };

// ── the tuple: a head value and a tail tuple; the empty tuple ends the chain ──
template <class... Ts> struct _EvTuple;
template <> struct _EvTuple<> {
    _EvTuple() = default;
    _EvTuple(const _EvTuple<>&) = default;
    _EvTuple(_EvTuple<>&&) = default;
};
template <class... Xs> struct _ev_is_evtuple_<_EvTuple<Xs...>> { static constexpr bool value = true; };

template <class H, class... T>
struct _EvTuple<H, T...> {
    H head;
    _EvTuple<T...> tail;
    _EvTuple() = default;
    _EvTuple(const _EvTuple&) = default;
    _EvTuple(_EvTuple&&) = default;

    // Does:    builds a tuple from one value per slot, forwarding each.
    // When:    a RETURN of several values.
    // Expects: one argument per slot. A single `_EvTuple` argument is excluded
    //          here, so a copy, a move or a conversion takes the constructors
    //          around this one instead.
    // Returns: the tuple.
    // Frees:   nothing; a moved-from argument is left empty.
    // Fails:   never.
    // Panics:  only if a slot's own constructor does.
    template <class UH, class... UT,
              class = typename _ev_enable_if_<
                  !(sizeof...(UT) == 0 && _ev_is_evtuple_<_ev_decay_t_<UH>>::value)>::type>
    _EvTuple(UH&& h, UT&&... t)
        : head(static_cast<UH&&>(h)), tail(static_cast<UT&&>(t)...) {}
    // Does:    builds a tuple from a tuple of other slot types, slot by slot.
    // When:    a returned tuple's slot types differ from the declared ones.
    // Expects: o: a tuple with the same number of slots, each convertible.
    // Returns: the tuple.
    // Frees:   nothing; the moving form leaves `o`'s slots moved-from.
    // Fails:   never.
    // Panics:  only if a slot's own constructor does.
    // Applies to: the copying and the moving converting constructors below.
    // They are instantiated only when used, so move-only slots stay move-only.
    template <class UH, class... UT>
    _EvTuple(const _EvTuple<UH, UT...>& o) : head(o.head), tail(o.tail) {}
    template <class UH, class... UT>
    _EvTuple(_EvTuple<UH, UT...>&& o)
        : head(static_cast<UH&&>(o.head)),
          tail(static_cast<_EvTuple<UT...>&&>(o.tail)) {}
};

// ── index-based get ──
//
// Does:    slot `I` of a tuple.
// When:    reading one value of a multi-value return.
// Expects: t: the tuple. I: a slot index, 0-based, known at compile time.
// Returns: a reference to the slot; the rvalue form moves the slot out.
// Frees:   nothing.
// Fails:   never; an index past the last slot does not compile.
// Panics:  never.
// Applies to: the three _EvGet forms below (mutable, const, and rvalue).
template <int I, class H, class... T>
constexpr auto& _EvGet(_EvTuple<H, T...>& t) {
    if constexpr (I == 0) return t.head; else return _EvGet<I - 1>(t.tail);
}
template <int I, class H, class... T>
constexpr const auto& _EvGet(const _EvTuple<H, T...>& t) {
    if constexpr (I == 0) return t.head; else return _EvGet<I - 1>(t.tail);
}
template <int I, class H, class... T>
constexpr auto&& _EvGet(_EvTuple<H, T...>&& t) {
    if constexpr (I == 0) return static_cast<H&&>(t.head);
    else return _EvGet<I - 1>(static_cast<_EvTuple<T...>&&>(t.tail));
}

// ── make-tuple ──
//
// Does:    builds a tuple whose slot types are the arguments' value types.
// When:    a RETURN of several values where the slot types are deduced.
// Expects: one argument per slot.
// Returns: the tuple; each slot is a value, never a reference.
// Frees:   nothing.
// Fails:   never.
// Panics:  only if a slot's own constructor does.
template <class... Ts>
_EvTuple<_ev_decay_t_<Ts>...> _EvMakeTuple(Ts&&... ts) {
    return _EvTuple<_ev_decay_t_<Ts>...>(static_cast<Ts&&>(ts)...);
}
