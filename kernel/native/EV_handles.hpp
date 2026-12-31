// EV_handles.hpp — non-owning weak handles + unique owners.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// This is the run-time side of Envzn's ownership model (Constitution I.I):
//
//   _ev_unique<T>   the owning handle of an ordinary class instance. One
//                   pointer, movable and not copyable, so a second owner is a
//                   compile error and not a run-time bug.
//
//   _ev_shared<T>   the owning handle of a SHARED CLASS instance. One pointer;
//                   the count of owners is stored in the 8 bytes before the
//                   object.
//
//   make_ev_unique / make_ev_shared / make_ev_owned
//                   the functions that allocate an object, run its INIT, and
//                   return its handle.
//
//   the lens functions
//                   a parent class or an interface is a lens on an object, not
//                   a base it is destroyed through. These convert between a
//                   class and its lenses, and drop an object through its type
//                   descriptor when it is held as something other than its own
//                   class.
//
//   the borrow traits
//                   what a REFERENCE or MUTABLE REFERENCE to a type parameter
//                   is: a pointer for every class, a reference for a primitive.
//
//   _ev_duplicate, _ev_construct and their relatives
//                   one spelling of "copy", "create" and "is it present" that
//                   is right whether a type parameter is a class held through
//                   a handle or a value held directly.
//
//   EvRaised, _ev_raise
//                   how a PANIC is raised.
//
//   _ev_drop_guard, the recover stack
//                   what a raise asks before it throws: whether a RECOVER
//                   will catch it, or the program must begin stopping.
//                   (`_ev_forever`, the never-destroyed static, is in
//                   EV_forever.hpp, which ENVZN.hpp includes earlier.)
//
//   _ev_ctrl        the layout of the control block that EV_ctrl_native.c
//                   implements in C. No handle in this file uses one.
//
// A REFERENCE is a plain pointer: the compiler proves at compile time that
// every read through one is valid, so nothing is checked at run time.
//
// This is a floor header: it depends on no kernel class. It has no namespace
// of its own: ENVZN.hpp includes it from inside `namespace ENVZN { ... }`.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics. Where several overloads
// or members do one job, one comment covers them and names them in an
// `Applies to:` line.
#pragma once


// _ev_ctrl: the control block.
//
//   alive         true while the object is constructed and not yet destroyed.
//                 Written with release ordering and read with acquire ordering.
//   weak_count    the number of holders of the block itself. The block is freed
//                 when it reaches 0.
//   strong_count  not used by any handle in this file: a shared object keeps its
//                 count in the 8 bytes before the object. The field is here so
//                 the layout matches EV_ctrl_native.c.
struct _ev_ctrl {
    std::atomic<bool>     alive;
    std::atomic<uint32_t> weak_count;
    std::atomic<uint32_t> strong_count;

    _ev_ctrl(bool initial_alive, uint32_t initial_weak_count,
             uint32_t initial_strong_count = 0) noexcept
        : alive(initial_alive),
          weak_count(initial_weak_count),
          strong_count(initial_strong_count) {}

    _ev_ctrl(const _ev_ctrl&) = delete;
    _ev_ctrl& operator=(const _ev_ctrl&) = delete;
};

// EV_ctrl_native.c defines this same layout in C, so that its four functions can
// be called by name. A divergence between the two must be a build failure, not
// memory corruption found at run time, so both sides pin the size and every
// offset. These must be edited together with the `_Static_assert`s in that file.
//
// They prove that the layouts agree, not that `std::atomic<uint32_t>` and
// `_Atomic uint32_t` interoperate: matching size and offset is necessary and not
// sufficient. Every mainstream implementation makes them compatible; neither
// language standard guarantees it.
static_assert(sizeof(_ev_ctrl) == 12,
              "control block must stay 12 bytes — EV_ctrl_native.c disagrees");
static_assert(offsetof(_ev_ctrl, alive) == 0,
              "control-block field order changed on one side only");
static_assert(offsetof(_ev_ctrl, weak_count) == 4,
              "control-block field order changed on one side only");
static_assert(offsetof(_ev_ctrl, strong_count) == 8,
              "control-block field order changed on one side only");


// ── Dropping through the type descriptor ──────────────────────────────────────
//
// No class has a virtual destructor: a parent class or an interface is a lens on
// the object, never a base the object is deleted through. A handle whose static
// type is exactly the object's class destroys it directly. Any other handle, one
// typed by a parent class or by an interface, drops it through its descriptor,
// in `_ev_dispatch_drop`, which each executable defines over every class it
// contains. (A `delete` through a base with no virtual destructor would run only
// the base's destructor and leak the rest, silently.)
//
// Does:    destroys and frees an object, choosing by its concrete class.
// When:    an object held through a lens reaches its end of life.
// Expects: self: a live object whose first field is its type descriptor.
// Returns: nothing.
// Frees:   the object and everything it owns.
// Fails:   a class with no case is a compiler defect: it reports and aborts
//          (the dispatch-miss report in EV_type.h).
// Panics:  never.
extern "C" void _ev_dispatch_drop(void* self);

// Is `T` itself a SHARED class? A SHARED class carries a marker that names
// itself, so a class that merely inherits the marker, or has none, is not one.
template <class T>
concept _ev_is_shared_type = requires { typename T::_ev_shared_self; }
                             && std::is_same_v<typename T::_ev_shared_self, T>;

// The concrete class's own drop: what a case of `_ev_dispatch_drop` calls. A
// SHARED object lives in a `[ count : 8 ][ T ]` allocation (make_ev_shared), so
// it is destroyed in place and freed at `obj - 8`.
//
// Does:    destroys and frees an object whose concrete class is exactly T.
// When:    the last owner of the object lets go.
// Expects: p: a live object of class exactly T.
// Returns: nothing.
// Frees:   the object; for a SHARED class, the whole allocation including its count.
// Fails:   never.
// Panics:  only if the class's CLEANUP does.
template <class T>
inline void _ev_drop_exact(T* p) noexcept {
    // Its own marker, not an inherited one: a subclass of a SHARED class that is
    // not itself SHARED was allocated by make_ev_unique.
    if constexpr (_ev_is_shared_type<T>) {
        void* base = reinterpret_cast<char*>(p) - 8;
        p->~T();
        reinterpret_cast<std::atomic<uint64_t>*>(base)->~atomic();
        ::operator delete(base);
    } else {
        delete p;
    }
}

// Compared by content: one type can have a descriptor in each of two images.
//
// Does:    whether `p`'s concrete class is exactly T.
// When:    choosing between a direct drop and a drop through the descriptor.
// Expects: p: a live object.
// Returns: true when the descriptor is T's; an object with no descriptor counts as T.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
template <class T>
inline bool _ev_is_exactly(const T* p) noexcept {
    const ::EvType* t = p->_classname;
    return t == nullptr || t == &T::_ev_type
        || (t->name_hash == T::_ev_type.name_hash
            && __builtin_strcmp(t->name, T::_ev_type.name) == 0);
}

// Is `T` itself an interface? An interface carries a marker that names itself.
// A class that implements interfaces inherits their markers and must not be
// mistaken for one.
template <class T>
concept _ev_is_lens_type = requires { typename T::_ev_lens_self; }
                           && std::is_same_v<typename T::_ev_lens_self, T>;

// Does `T` implement interface `I`? This is a compile-time `WHEN T IMPLEMENTS
// I`. Every class and interface publishes the set of its lenses as
// `_ev_has_lens` (itself and every ancestor). Anything that publishes none (a
// primitive, a hand-written type) implements nothing.
//
// Does:    whether I is one of T's lenses.
// When:    a `WHEN T IMPLEMENTS I` inside a generic class.
// Expects: I, T: types, at compile time.
// Returns: true or false, a compile-time constant.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
// Applies to: _ev_implements_impl, _ev_implements_v
template <class I, class T>
constexpr bool _ev_implements_impl() {
    if constexpr (requires { T::template _ev_has_lens<I>; }) {
        return T::template _ev_has_lens<I>;
    } else {
        return false;
    }
}
template <class I, class T>
inline constexpr bool _ev_implements_v = _ev_implements_impl<I, T>();

// Must a slot of T be constructed before it is used? True for a type with
// virtual functions and for a VALUE CLASS, whose default is its INIT(). For
// every other type, zero bytes are already a valid empty slot. (This is the
// `zero_is_empty` fact of `EvElem` in EV_arr.h, seen from the other side.)
template <class T, class = void>
struct _ev_is_value_class : std::false_type {};
template <class T>
struct _ev_is_value_class<T, std::void_t<typename T::_ev_borrows_by_ref>> : std::true_type {};
template <class T>
inline constexpr bool _ev_constructs_slot_v = std::is_polymorphic_v<T> || _ev_is_value_class<T>::value;

// _ev_lens_cast<P>(x): the object a pointer or a handle names, seen as another
// class or interface pointer `P`. Every lens is the object's own address, so
// this is a change of type and nothing else. The compiler has proved a widening;
// a narrowing is proved at run time by the descriptor before this is used.
//
// Does:    the same object, as a pointer of type P.
// When:    an object passed or stored as one of its lenses.
// Expects: p: an object pointer, or an owning handle. P: the pointer type wanted.
// Returns: the pointer, unchanged in value.
// Frees:   nothing; ownership does not move.
// Fails:   never.
// Panics:  never.
// Applies to: both _ev_lens_cast forms
template <class P, class X>
inline P _ev_lens_cast(X* p) noexcept {
    return static_cast<P>(const_cast<void*>(static_cast<const void*>(p)));
}

// _ev_as_lens(p): a returned object pointer, which converts to whatever class or
// interface pointer the function declares. The compiler has proved the widening.
//
// Does:    wraps a pointer so that it converts to any object pointer type.
// When:    a RETURN of an object as one of its lenses.
// Expects: p: an object pointer.
// Returns: a value that converts to `P*` for any P.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
// Applies to: _ev_as_lens_t, _ev_as_lens
struct _ev_as_lens_t {
    void* p;
    template <class P> operator P*() const noexcept { return static_cast<P*>(p); }
};
template <class X>
inline _ev_as_lens_t _ev_as_lens(X* p) noexcept {
    return {const_cast<void*>(static_cast<const void*>(p))};
}

template <class T> class _ev_unique;
template <class P, class X>
inline P _ev_lens_cast(const _ev_unique<X>& h) noexcept { return _ev_lens_cast<P>(h.get()); }

// Does:    converts a returned value to the declared return type R.
// When:    a RETURN whose value is a lens or a handle of another type.
// Expects: x: a pointer or a handle. R: the declared return type.
// Returns: the value as an R; a pointer keeps its address.
// Frees:   nothing; a handle is moved into the result.
// Fails:   never.
// Panics:  never.
template <class R, class X>
inline R _ev_lens_return(X&& x) {
    if constexpr (std::is_pointer_v<R> && std::is_pointer_v<std::remove_cvref_t<X>>) {
        return static_cast<R>(const_cast<void*>(static_cast<const void*>(x)));
    } else {
        return R(static_cast<X&&>(x));
    }
}

// Does:    destroys and frees an object owned through a handle of static type T.
// When:    an owning handle lets go of its object.
// Expects: p: a live object.
// Returns: nothing.
// Frees:   the object: directly when T is its class, through its descriptor when T is a lens.
// Fails:   never.
// Panics:  only if the class's CLEANUP does.
template <class T>
inline void _ev_drop(T* p) noexcept {
    if constexpr (_ev_is_lens_type<T>) {
        _ev_dispatch_drop(p);                       // an interface: always a lens
    } else if constexpr (requires (const T* q) { q->_classname; T::_ev_type; }) {
        if (_ev_is_exactly(p)) _ev_drop_exact(p);
        else _ev_dispatch_drop(p);                  // held through a parent class
    } else {
        delete p;                                   // a value class on the heap
    }
}


// _ev_fn<F>: the return type and the parameter types of a function type. A
// dispatcher's signature is published beside its declaration, and the executable
// defines the dispatcher from that published type, so the definition cannot
// drift from the declaration a library was compiled against.
template <class F> struct _ev_fn;
template <class R, class... A>
struct _ev_fn<R(A...)> {
    using ret = R;
    template <std::size_t I> using arg = std::tuple_element_t<I, std::tuple<A...>>;
};


template <class T> class _ev_weak;    // declared only; this file does not define it
template <class T> class _ev_shared;  // defined below


// _ev_unique<T>: the owning handle of a class instance. It holds one pointer.
// Moving it transfers the object and leaves the source empty; it cannot be
// copied. An empty handle is how an EMPTY class value is represented.
//
// A handle is normally made by `make_ev_unique<T>(args...)`, which allocates
// the object and runs its INIT.
template <class T>
class _ev_unique {
    T*         _ptr;

    template <class U, class... Args>
    friend _ev_unique<U> make_ev_unique(Args&&...);

    // Every `_ev_unique` is a friend of every other, so the converting
    // constructors below can take another's pointer.
    template <class U> friend class _ev_unique;

public:
    // Does:    makes an EMPTY handle.
    // When:    a class-typed field or local before it is assigned.
    // Expects: nothing, or nullptr.
    // Returns: an empty handle.
    // Frees:   nothing.
    // Fails:   never.
    // Panics:  never.
    // Applies to: the default constructor and the constructor from nullptr
    constexpr _ev_unique() noexcept : _ptr(nullptr) {}
    constexpr _ev_unique(std::nullptr_t) noexcept
        : _ptr(nullptr) {}

    // The adopting constructor. The compiler uses it where a call returns an
    // object as a raw pointer (a `clone()`, for example) and the result must be
    // owned. A developer never writes it.
    //
    // Does:    takes ownership of an object from a raw pointer.
    // When:    a call returned an owned object as a pointer.
    // Expects: p: an object nobody else owns, or nullptr. The second form takes a pointer to a
    //          class of which T is a lens.
    // Returns: the handle.
    // Frees:   nothing now; the handle frees the object when it is destroyed.
    // Fails:   never.
    // Panics:  never.
    // Applies to: both adopting constructors
    explicit _ev_unique(T* p) noexcept : _ptr(p) {}

    // Adopting a class pointer into one of its lenses. The contract is above.
    template <class U>
        requires (!std::is_same_v<U, T> && !std::is_convertible_v<U*, T*>
                  && requires { U::template _ev_has_lens<T>; })
    explicit _ev_unique(U* p) noexcept : _ptr(static_cast<T*>(static_cast<void*>(p))) {}

    // Not copyable.
    _ev_unique(const _ev_unique&)            = delete;
    _ev_unique& operator=(const _ev_unique&) = delete;

    // Movable.
    //
    // Does:    takes the object from another handle, which is left empty.
    // When:    an owner hands its object on.
    // Expects: other: a handle of the same type, or of a type that converts to T: a derived class,
    //          another interface of the object, or a class of which T is a lens.
    // Returns: the handle.
    // Frees:   nothing on construction; move assignment first frees the object this handle held.
    // Fails:   never.
    // Panics:  never.
    // Applies to: the move constructor, the three converting move constructors and move assignment
    _ev_unique(_ev_unique&& other) noexcept
        : _ptr(other._ptr) {
        other._ptr  = nullptr;
    }

    // From a handle whose pointer type converts to T's: a derived class to its
    // base. The object is dropped through its descriptor when the time comes, so no
    // virtual destructor is needed. The contract is above.
    template <class U,
              class = std::enable_if_t<!std::is_same_v<U, T>
                                       && std::is_convertible_v<U*, T*>>>
    _ev_unique(_ev_unique<U>&& other) noexcept
        : _ptr(other._ptr) {
        other._ptr  = nullptr;
    }

    // Between two interfaces of the same object. The pointer types are unrelated,
    // and both are the object's own address. The contract is above.
    template <class U>
        requires (!std::is_same_v<U, T> && !std::is_convertible_v<U*, T*>
                  && _ev_is_lens_type<T> && _ev_is_lens_type<U>)
    _ev_unique(_ev_unique<U>&& other) noexcept
        : _ptr(static_cast<T*>(static_cast<void*>(other._ptr))) {
        other._ptr = nullptr;
    }

    // From a class into one of its lenses: an interface it has, or a class of its
    // EXTENDS chain. The compiler has proved the widening; it is a copy of the
    // object's address. The contract is above.
    template <class U>
        requires (!std::is_same_v<U, T> && !std::is_convertible_v<U*, T*>
                  && !(_ev_is_lens_type<T> && _ev_is_lens_type<U>)
                  && requires { U::template _ev_has_lens<T>; })
    _ev_unique(_ev_unique<U>&& other) noexcept
        : _ptr(static_cast<T*>(static_cast<void*>(other._ptr))) {
        static_assert(U::template _ev_has_lens<T>, "not one of the class's lenses");
        other._ptr = nullptr;
    }

    _ev_unique& operator=(_ev_unique&& other) noexcept {
        if (this != &other) {
            _destroy();
            _ptr  = other._ptr;
            other._ptr  = nullptr;
        }
        return *this;
    }

    // Does:    frees the object this handle owns, if any.
    // When:    the handle's end of life.
    // Expects: nothing.
    // Returns: nothing.
    // Frees:   the object (`_ev_drop`).
    // Fails:   never.
    // Panics:  only if the class's CLEANUP does.
    ~_ev_unique() { _destroy(); }

    // Does:    the object, without giving up ownership.
    // When:    reading or calling through the handle.
    // Expects: a non-empty handle, for `->` and `*`.
    // Returns: get: the pointer, or nullptr. `->` and `*`: the object.
    // Frees:   nothing.
    // Fails:   never; `->` or `*` on an empty handle is undefined behaviour, which the compiler
    //          prevents by requiring an IS VALID test.
    // Panics:  never.
    // Applies to: get, operator->, operator*
    T*   get()        const noexcept { return _ptr; }
    T*   operator->() const noexcept { return _ptr; }
    T&   operator*()  const noexcept { return *_ptr; }

    // The implicit conversion to `const T&`, so a handle can be passed where a
    // read-only T is expected. It is valid for as long as the handle lives; a
    // temporary handle lives to the end of the full expression, which is what a
    // `const T&` parameter needs.
    //
    // Does:    the object, as a const reference.
    // When:    a handle passed where `const T&` is expected.
    // Expects: a non-empty handle.
    // Returns: a reference to the object.
    // Frees:   nothing.
    // Fails:   never.
    // Panics:  never.
    operator T const&() const& noexcept { return *_ptr; }

    // A temporary handle converts to `T&&`, so a VALUE CLASS local declared from a
    // call that returns a handle, such as
    //
    //     DynamicString dup = ds->clone()
    //
    // is move-constructed from the object. The handle then frees the allocation;
    // the contents now live in `dup`.
    //
    // Does:    the object, as an rvalue to move from.
    // When:    a VALUE CLASS initialised from a temporary handle.
    // Expects: a non-empty temporary handle.
    // Returns: an rvalue reference to the object.
    // Frees:   nothing; the handle still frees the moved-from object.
    // Fails:   never.
    // Panics:  never.
    operator T&&() && noexcept { return std::move(*_ptr); }

    // Does:    whether the handle holds an object.
    // When:    IS VALID, and comparisons with nullptr.
    // Expects: nothing.
    // Returns: true when it holds one.
    // Frees:   nothing.
    // Fails:   never.
    // Panics:  never.
    // Applies to: is_valid, operator bool, operator== and operator!= with nullptr
    bool is_valid()   const noexcept { return _ptr != nullptr; }
    explicit operator bool() const noexcept { return _ptr != nullptr; }

    // Comparison with nullptr, declared so that `handle != nullptr` picks these
    // and no other `operator==`. The contract is above.
    bool operator==(std::nullptr_t) const noexcept { return _ptr == nullptr; }
    bool operator!=(std::nullptr_t) const noexcept { return _ptr != nullptr; }

    // release(): give the object up without freeing it. The caller becomes its
    // owner and must free it, normally by adopting the pointer into another handle.
    //
    // Does:    returns the object and leaves the handle empty.
    // When:    passing ownership out as a raw pointer.
    // Expects: nothing.
    // Returns: the pointer, or nullptr.
    // Frees:   nothing; the caller now owns the object.
    // Fails:   never.
    // Panics:  never.
    T* release() noexcept {
        T* p = _ptr;
        _ptr = nullptr;
        return p;
    }

private:
    // Does:    frees the object, if any, and leaves the handle empty.
    // When:    the destructor and move assignment.
    // Expects: nothing.
    // Returns: nothing.
    // Frees:   the object (`_ev_drop`).
    // Fails:   never.
    // Panics:  only if the class's CLEANUP does.
    void _destroy() noexcept {
        if (!_ptr) return;
        _ev_drop(_ptr);
        _ptr = nullptr;
   }
};


// _ev_shared<T>: the owning, counted handle of a SHARED CLASS instance.
//
// It is what owns a `SHARED CLASS` monitor, and it is what a
// `SHARED MUTABLE REFERENCE` field holds (Constitution I.I.iv(c)). Every holder
// co-owns: the object lives until the last handle lets go (Constitution
// I.K.ii(e.i)). The count is a backstop at run time, never a licence: the
// compiler still proves at every place a holder is made that the owner outlives
// it (E3048), so the count never makes an unprovable program legal.
//
// LAYOUT. The handle is one word, a pointer to the object. The allocation is
// `[ count : 8 ][ T ]`: the count is the 8-byte word at `obj - 8`, and the
// allocation starts, and is freed, at `obj - 8`. That needs `alignof(T) <= 8`,
// which the compiler guarantees (E3049: a SHARED CLASS cannot carry an int128,
// uint128 or decimal128 field); `make_ev_shared` asserts it again.
//
// Every lens on the object is the object's own address, so a handle typed as a
// parent class or an interface finds the same count.
//
// There is no control block, and nothing observes a shared object weakly: WEAK
// and SHARED are mutually exclusive in the language.
//
// Freedom from leaks is not a property of this handle at run time: a cycle of
// owners would never reach a last drop. The compiler rejects such a cycle
// (E3033, Constitution I.I.i(b.i)).
template <class T>
class _ev_shared {
    T* _ptr;

    template <class U, class... Args>
    friend _ev_shared<U> make_ev_shared(Args&&...);

    // Every `_ev_shared` is a friend of every other, so the converting
    // constructors below can take another's pointer.
    template <class U> friend class _ev_shared;

    // Where the object starts, which is where the count sits before. Every lens is
    // the object's own address, so this is the pointer itself.
    //
    // Does:    the start of the object `p` names.
    // When:    finding the count.
    // Expects: p: a live shared object, as any of its lenses.
    // Returns: the object's address.
    // Frees:   nothing.
    // Fails:   never.
    // Panics:  never.
    static void* _top(const T* p) noexcept {
        return const_cast<void*>(static_cast<const void*>(p));
    }

    // Does:    the object's count of owners.
    // When:    every retain, release and use_count.
    // Expects: p: a live shared object.
    // Returns: the atomic count at `obj - 8`.
    // Frees:   nothing.
    // Fails:   never.
    // Panics:  never.
    static std::atomic<uint64_t>* _count(const T* p) noexcept {
        return reinterpret_cast<std::atomic<uint64_t>*>(
            static_cast<char*>(_top(p)) - 8);
    }

    // Does:    adds one owner.
    // When:    a handle is copied, or `share` takes a new one.
    // Expects: nothing.
    // Returns: nothing.
    // Frees:   nothing.
    // Fails:   never; an empty handle does nothing.
    // Panics:  never.
    void _retain() noexcept {
        if (_ptr) _count(_ptr)->fetch_add(1, std::memory_order_relaxed);
    }

    // Does:    removes this owner, and destroys the object if it was the last.
    // When:    the handle is destroyed or assigned over.
    // Expects: nothing.
    // Returns: nothing; the handle is left empty.
    // Frees:   the object and its allocation, when the count reaches zero.
    // Fails:   never; an empty handle does nothing.
    // Panics:  only if the class's CLEANUP does.
    void _release() noexcept {
        if (!_ptr) return;
        T* p = _ptr;
        _ptr = nullptr;
        std::atomic<uint64_t>* c = _count(p);
        if (c->fetch_sub(1, std::memory_order_acq_rel) == 1) {
            // The last owner. Held as exactly its own class: destroy in place and
            // free at obj - 8. Held through a lens (a parent class or an
            // interface): drop through the descriptor, whose case does the same
            // for the concrete class (`_ev_drop_exact`).
            if constexpr (requires (const T* q) { q->_classname; T::_ev_type; }) {
                if (!_ev_is_exactly(p)) { _ev_dispatch_drop(p); return; }
            } else if constexpr (_ev_is_lens_type<T>) {
                _ev_dispatch_drop(p);
                return;
            }
            void* base = static_cast<char*>(_top(p)) - 8;
            p->~T();
            c->~atomic();
            ::operator delete(base);
        }
    }

public:
    // Does:    makes an EMPTY handle.
    // When:    a field or local before it is assigned.
    // Expects: nothing, or nullptr.
    // Returns: an empty handle.
    // Frees:   nothing.
    // Fails:   never.
    // Panics:  never.
    // Applies to: the default constructor and the constructor from nullptr
    constexpr _ev_shared() noexcept : _ptr(nullptr) {}
    constexpr _ev_shared(std::nullptr_t) noexcept : _ptr(nullptr) {}

    // The adopting constructor. It takes over one count that already travels with
    // `p` (a pointer handed out by `release()`, such as a returned object). It does
    // not add one.
    //
    // Does:    takes over one existing count on a shared object.
    // When:    a call returned a shared object as a pointer.
    // Expects: p: an object in a `make_ev_shared` allocation, carrying a count for this handle; or
    //          nullptr.
    // Returns: the handle.
    // Frees:   nothing now; the handle releases its count when it is destroyed.
    // Fails:   never.
    // Panics:  never.
    explicit _ev_shared(T* p) noexcept : _ptr(p) {}

    // share(p): take a new count on the shared object `p` points at. This is what
    // `.f =@ p` does when it binds a SHARED MUTABLE REFERENCE field from a borrowed
    // parameter.
    //
    // Does:    makes a new owner of a shared object.
    // When:    binding a SHARED MUTABLE REFERENCE field from a borrowed object.
    // Expects: p: a live shared object, or nullptr.
    // Returns: a handle; the count is one higher.
    // Frees:   nothing.
    // Fails:   never.
    // Panics:  never.
    static _ev_shared share(T* p) noexcept {
        _ev_shared h(p);
        h._retain();
        return h;
    }

    // The implicit conversion to `const T&`, as on `_ev_unique`.
    //
    // Does:    the object, as a const reference.
    // When:    a handle passed where `const T&` is expected.
    // Expects: a non-empty handle.
    // Returns: a reference to the object.
    // Frees:   nothing.
    // Fails:   never.
    // Panics:  never.
    operator T const&() const& noexcept { return *_ptr; }

    // Copyable: each copy is another owner.
    //
    // Does:    makes another owner of the same object.
    // When:    a shared handle is copied or assigned.
    // Expects: other: a handle of the same type, or of a type that converts to T: a derived class,
    //          another interface of the object, or a class of which T is a lens.
    // Returns: the handle; the count is one higher.
    // Frees:   nothing on construction; copy assignment first releases what this handle held.
    // Fails:   never.
    // Panics:  only if a released object's CLEANUP does.
    // Applies to: the copy constructor, the three converting copy constructors and copy assignment
    _ev_shared(const _ev_shared& other) noexcept : _ptr(other._ptr) { _retain(); }

    _ev_shared& operator=(const _ev_shared& other) noexcept {
        if (this != &other) {
            _ev_shared keep(other);          // retain first, in case `other` is reachable only through this
            _release();
            _ptr = keep._ptr;
            keep._ptr = nullptr;
        }
        return *this;
    }

    // Movable: a move transfers ownership and does not touch the count.
    //
    // Does:    takes another handle's ownership, leaving it empty.
    // When:    a shared handle is moved.
    // Expects: other: as for the copy forms.
    // Returns: the handle; the count is unchanged.
    // Frees:   nothing on construction; move assignment first releases what this handle held.
    // Fails:   never.
    // Panics:  only if a released object's CLEANUP does.
    // Applies to: the move constructor, the three converting move constructors and move assignment
    _ev_shared(_ev_shared&& other) noexcept : _ptr(other._ptr) { other._ptr = nullptr; }

    _ev_shared& operator=(_ev_shared&& other) noexcept {
        if (this != &other) {
            _release();
            _ptr = other._ptr;
            other._ptr = nullptr;
        }
        return *this;
    }

    // From a handle whose pointer type converts to T's (a derived class to its
    // base), by copy and by move. It is sound because the lens is the object's own
    // address, with the count before it, and the last release drops through the
    // descriptor. The contracts are above.
    template <class U,
              class = std::enable_if_t<!std::is_same_v<U, T>
                                       && std::is_convertible_v<U*, T*>>>
    _ev_shared(const _ev_shared<U>& other) noexcept : _ptr(other._ptr) {
        _retain();
    }

    template <class U,
              class = std::enable_if_t<!std::is_same_v<U, T>
                                       && std::is_convertible_v<U*, T*>>>
    _ev_shared(_ev_shared<U>&& other) noexcept : _ptr(other._ptr) {
        other._ptr = nullptr;
    }

    // Between two interfaces of the same object: the same object, at the same
    // address, behind the same count. The contracts are above.
    template <class U>
        requires (!std::is_same_v<U, T> && !std::is_convertible_v<U*, T*>
                  && _ev_is_lens_type<T> && _ev_is_lens_type<U>)
    _ev_shared(const _ev_shared<U>& other) noexcept
        : _ptr(static_cast<T*>(static_cast<void*>(other._ptr))) {
        _retain();
    }
    template <class U>
        requires (!std::is_same_v<U, T> && !std::is_convertible_v<U*, T*>
                  && _ev_is_lens_type<T> && _ev_is_lens_type<U>)
    _ev_shared(_ev_shared<U>&& other) noexcept
        : _ptr(static_cast<T*>(static_cast<void*>(other._ptr))) {
        other._ptr = nullptr;
    }

    // From a SHARED class into one of its lenses, as on `_ev_unique`. The contracts
    // are above.
    template <class U>
        requires (!std::is_same_v<U, T> && !std::is_convertible_v<U*, T*>
                  && !(_ev_is_lens_type<T> && _ev_is_lens_type<U>)
                  && requires { U::template _ev_has_lens<T>; })
    _ev_shared(const _ev_shared<U>& other) noexcept
        : _ptr(static_cast<T*>(static_cast<void*>(other._ptr))) {
        _retain();
    }
    template <class U>
        requires (!std::is_same_v<U, T> && !std::is_convertible_v<U*, T*>
                  && !(_ev_is_lens_type<T> && _ev_is_lens_type<U>)
                  && requires { U::template _ev_has_lens<T>; })
    _ev_shared(_ev_shared<U>&& other) noexcept
        : _ptr(static_cast<T*>(static_cast<void*>(other._ptr))) {
        other._ptr = nullptr;
    }

    // Does:    removes this owner, destroying the object if it was the last.
    // When:    the handle's end of life.
    // Expects: nothing.
    // Returns: nothing.
    // Frees:   the object and its allocation, when the count reaches zero.
    // Fails:   never.
    // Panics:  only if the class's CLEANUP does.
    ~_ev_shared() { _release(); }

    // Does:    the object, without giving up ownership; and whether there is one.
    // When:    reading or calling through the handle; IS VALID.
    // Expects: a non-empty handle, for `->` and `*`.
    // Returns: get: the pointer, or nullptr. is_valid, operator bool and the nullptr comparisons:
    //          whether the handle holds an object.
    // Frees:   nothing.
    // Fails:   never; `->` or `*` on an empty handle is undefined behaviour, which the compiler
    //          prevents by requiring an IS VALID test.
    // Panics:  never.
    // Applies to: get, operator->, operator*, is_valid, operator bool, operator== and operator!=
    //             with nullptr
    T*   get()        const noexcept { return _ptr; }
    T*   operator->() const noexcept { return _ptr; }
    T&   operator*()  const noexcept { return *_ptr; }
    bool is_valid()   const noexcept { return _ptr != nullptr; }
    explicit operator bool() const noexcept { return _ptr != nullptr; }

    bool operator==(std::nullptr_t) const noexcept { return _ptr == nullptr; }
    bool operator!=(std::nullptr_t) const noexcept { return _ptr != nullptr; }

    // release(): hand the pointer out together with this handle's count. The
    // adopting constructor takes it back. This is how a shared object is returned
    // from a method, as on `_ev_unique`.
    //
    // Does:    returns the object, with its count, and leaves the handle empty.
    // When:    passing ownership out as a raw pointer.
    // Expects: nothing.
    // Returns: the pointer, or nullptr.
    // Frees:   nothing; the caller now holds this handle's count.
    // Fails:   never.
    // Panics:  never.
    T* release() noexcept { T* p = _ptr; _ptr = nullptr; return p; }

    // Does:    the number of owners right now.
    // When:    tests, and tools that look for an object held too long.
    // Expects: nothing.
    // Returns: the count; 0 for an empty handle.
    // Frees:   nothing.
    // Fails:   never; another thread may change the count at once.
    // Panics:  never.
    uint64_t use_count() const noexcept {
        return _ptr ? _count(_ptr)->load(std::memory_order_relaxed) : 0;
    }
};


// _ev_weak_target<T>: the class a storage type names. It is T itself, or X when
// T is `_ev_unique<X>` or `_ev_shared<X>`. `_ev_underlying_t`, below, is built
// on it, and that is its use.
//
// The two aliases after it, `_ev_weak_t` and `_ev_ref_t`, name `_ev_weak`, which
// this file declares and does not define, so neither can be instantiated.
template <class T>
struct _ev_weak_target {
    using type = T;
};

template <class T>
struct _ev_weak_target<_ev_unique<T>> {
    using type = T;
};

template <class T>
struct _ev_weak_target<_ev_shared<T>> {
    using type = T;
};

template <class T>
using _ev_weak_t = _ev_weak<typename _ev_weak_target<T>::type>;


template <class T>
using _ev_ref_t = std::conditional_t<
    std::is_arithmetic_v<typename _ev_weak_target<T>::type>,
    std::optional<typename _ev_weak_target<T>::type>,
    _ev_weak<typename _ev_weak_target<T>::type>
>;


// _ev_optional_t<T>: how a value that may be absent is stored. A handle is its
// own empty state (a null pointer), so `_ev_unique<X>` and `_ev_shared<X>` stay
// as they are; any other T is wrapped in `std::optional`.
template <class T>
struct _ev_optional_select { using type = std::optional<T>; };

template <class T>
struct _ev_optional_select<_ev_unique<T>> { using type = _ev_unique<T>; };

template <class T>
struct _ev_optional_select<_ev_shared<T>> { using type = _ev_shared<T>; };

template <class T>
using _ev_optional_t = typename _ev_optional_select<T>::type;


// _ev_underlying_t<T>: the class behind a storage type. It strips
// `_ev_unique<X>` or `_ev_shared<X>` down to `X`, and leaves any other type as
// it is. A compile-time question about a type parameter (does it implement an
// interface?) has to be asked of the class, not of the handle that stores it.
template <class T>
using _ev_underlying_t = typename _ev_weak_target<T>::type;


// _ev_ref_of(v): a plain pointer to what `v` refers to, whatever `v` is. Inside
// a generic class the element type may be a class held through a handle, where
// the pointer is `v.get()`, or a value, where it is `&v`; a pointer that is
// already a borrow is returned as it is. The overloads let one expression serve
// all of them, and keep constness: a const handle gives a pointer to const.
//
// Does:    a pointer to the object or value `v` names.
// When:    a REFERENCE to an element inside a generic class.
// Expects: v: a handle, a value, or a pointer that is already a borrow.
// Returns: the pointer; nullptr for an empty handle.
// Frees:   nothing; ownership does not move.
// Fails:   never.
// Panics:  never.
// Applies to: every _ev_ref_of overload
template <class T>
inline auto* _ev_ref_of(_ev_unique<T>& v) noexcept { return v.get(); }
template <class T>
inline auto* _ev_ref_of(const _ev_unique<T>& v) noexcept { return v.get(); }
template <class T>
inline auto* _ev_ref_of(_ev_shared<T>& v) noexcept { return v.get(); }
template <class T>
inline auto* _ev_ref_of(const _ev_shared<T>& v) noexcept { return v.get(); }
template <class T>
inline T* _ev_ref_of(T& v) noexcept { return &v; }
template <class T>
inline const T* _ev_ref_of(const T& v) noexcept { return &v; }

// The two forms for a pointer that is already a borrow, const and mutable.
// They return it unchanged and do not take its address again. The contract is
// above.
template <class T>
inline const T* _ev_ref_of(const T* p) noexcept { return p; }
template <class T>
inline T* _ev_ref_of(T* p) noexcept { return p; }


// ev_is_blittable<T>: is a T fully described by its bytes, so that copying the
// bytes copies the value? True for arithmetic types and enums. The compiler
// emits a specialization for each VALUE CLASS and STRUCT that qualifies, in that
// type's own header. A use that is compiled before its specialization is visible
// gets the general answer, "not blittable", which costs speed and never
// correctness.
template <class T>
struct ev_is_blittable
    : std::bool_constant<std::is_arithmetic_v<T> || std::is_enum_v<T>> {};

// `binary` is the octet (EV_binary.hpp). It is a one-field struct, not an
// arithmetic type or an enum, so the general rule above would say "not
// blittable". It is blittable by every measure the name means: size 1, trivially
// copyable, standard layout, a unique object representation, and bit-identical
// to `uint8_t`.
template <> struct ev_is_blittable<binary> : std::true_type {};

template <class T>
inline constexpr bool ev_is_blittable_v = ev_is_blittable<T>::value;

// _ev_array_copy_elem(x): a deep, owning copy of one element.
//
// Does:    copies one element: a handle's object is cloned, anything else is copied by value.
// When:    copying an array element by element.
// Expects: x: an element; an empty handle is allowed.
// Returns: the copy; an empty handle copies to an empty handle.
// Frees:   nothing; the caller owns the copy.
// Fails:   never.
// Panics:  if the element's clone() does; out of memory.
// Applies to: both _ev_array_copy_elem forms
template <class U>
inline _ev_unique<U> _ev_array_copy_elem(const _ev_unique<U>& h) {
    return h ? _ev_unique<U>(ev_clone(h.get())) : _ev_unique<U>(nullptr);
}
template <class U>
inline U _ev_array_copy_elem(const U& v) {
    return v;
}


// THE BORROW TRAITS: what a REFERENCE or a MUTABLE REFERENCE to a type T is
// (Constitution I.I.vi). Every class is borrowed by pointer; only a non-class (a
// primitive, an enum) or a class-backed primitive is borrowed by reference:
//
//                         _ev_unique<X> / _ev_shared<X>   other class   non-class / class-backed primitive
//   _ev_borrow_t<T>       const X*                        const T*      const T&
//   _ev_mut_borrow_t<T>   X*                              T*            T&
//
// So, for a type parameter K:
//
//     K = _ev_unique<String>  ->  const String*
//     K = int32_t             ->  const int32_t&
//     K = Money (VALUE CLASS) ->  const Money*
//
// A borrow of a class is never an owning handle. If it were, code holding only
// a plain borrow could not pass it on without cloning the object into a new
// handle, which is a deep copy on every keyed operation of a dictionary.
//
// The rule is keyed on `std::is_class_v`, which is well-defined on an incomplete
// type, and that is why a VALUE CLASS is borrowed by pointer too. A type that
// implements an interface of itself (`Money IMPLEMENTS Equatable OF Money`)
// needs the answer while it is still incomplete; a rule that separated value
// classes from other classes would need a marker that cannot be seen at that
// point, and the two places would then disagree about the type. With one rule
// for every class they agree by construction. Nothing is lost: a VALUE CLASS has
// no absent state, so the pointer is never null, and members are reached with
// `->` either way.
//
// The class-backed primitives (`binary`, `complex`, `number`, `decimal128`) are
// primitives in the language, so they take the primitive column. Their
// specializations below name kernel classes that are only declared here; a
// specialization on an incomplete type is legal, and declaring it here, ahead of
// every class body, keeps it visible at every use.
class Complex;
class Number;
class Decimal128;

template <class T> struct _ev_borrow_is_ref
    : std::bool_constant<!std::is_class_v<T>> {};
template <> struct _ev_borrow_is_ref<binary>     : std::true_type {};
template <> struct _ev_borrow_is_ref<Complex>    : std::true_type {};
template <> struct _ev_borrow_is_ref<Number>     : std::true_type {};
template <> struct _ev_borrow_is_ref<Decimal128> : std::true_type {};

template <class T> struct _ev_borrow {
    using type = std::conditional_t<_ev_borrow_is_ref<T>::value, const T&, const T*>;
};
template <class T> struct _ev_borrow<_ev_unique<T>> { using type = const T*; };
template <class T> struct _ev_borrow<_ev_shared<T>> { using type = const T*; };
template <class T> using _ev_borrow_t = typename _ev_borrow<T>::type;

template <class T> struct _ev_mut_borrow {
    using type = std::conditional_t<_ev_borrow_is_ref<T>::value, T&, T*>;
};
template <class T> struct _ev_mut_borrow<_ev_unique<T>> { using type = T*; };
template <class T> struct _ev_mut_borrow<_ev_shared<T>> { using type = T*; };
template <class T> using _ev_mut_borrow_t = typename _ev_mut_borrow<T>::type;



// _ev_adopt_clone<T>(p): turn the raw pointer a `clone()` returns into storage
// of type T, inside a generic class. There are two kinds of storage:
//   - a handle (T is `_ev_unique<X>` or `_ev_shared<X>`): adopt the pointer;
//   - a value (T is X, a VALUE CLASS such as DynamicString): move the object out
//     of the heap into the value, and free the clone.
// This lets a generic collection write one expression for both kinds.
//
// Does:    makes a T from an owned clone pointer.
// When:    storing the result of clone() in an element of type T.
// Expects: p: an object the caller owns, from clone().
// Returns: the T: a handle that owns the object, or the value moved out of it.
// Frees:   the clone's allocation, when T is a value.
// Fails:   never.
// Panics:  never.
template <class T>
inline T _ev_adopt_clone(_ev_underlying_t<T>* p) {
    if constexpr (!std::is_same_v<T, _ev_underlying_t<T>>) {
        return T(p);                                  // handle: adopt
    } else {
        _ev_underlying_t<T> v = std::move(*p);        // value: move out
        delete p;                                     // free the clone's allocation
        return v;
    }
}


// _ev_is_owning_handle<T>: true when the storage type T is an owning handle
// (`_ev_unique<X>` or `_ev_shared<X>`), false for a value (a VALUE CLASS, a
// STRUCT, a primitive). `DUPLICATE` and the functions below ask it, because
// "is this held through a handle?" is not the same question as "can this be
// cloned?": a VALUE CLASS can be cloned and is stored by value.
template <class T> struct _ev_is_owning_handle : std::false_type {};
template <class X> struct _ev_is_owning_handle<_ev_unique<X>> : std::true_type {};
template <class X> struct _ev_is_owning_handle<_ev_shared<X>> : std::true_type {};
template <class T>
inline constexpr bool _ev_is_owning_handle_v = _ev_is_owning_handle<T>::value;

// _ev_self(x): the object a receiver names, as the pointer a method takes for
// `self`. A pointer is itself; an owning handle gives its object; a value (a
// VALUE CLASS, a CONSTANT, a dereferenced reference) gives its own address.
//
// Does:    a pointer to the object `x` names.
// When:    calling a method on `x`.
// Expects: x: a pointer, an owning handle, or a value.
// Returns: the pointer; nullptr for an empty handle.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
template <class X>
inline auto _ev_self(X&& x) noexcept {
    using D = std::remove_cvref_t<X>;
    if constexpr (std::is_pointer_v<D>) {
        return x;
    } else if constexpr (_ev_is_owning_handle_v<D>) {
        return x.get();
    } else {
        return std::addressof(x);
    }
}



// _ev_borrow_of(v): the `_ev_borrow_t<T>` form of `v`, whatever `v` is. Inside
// a generic class it is not known until the class is instantiated whether the
// type parameter is a class (borrowed as a pointer) or a primitive (borrowed as
// a reference). It is one function with `if constexpr`, not overloads, because a
// pointer argument would match a pointer overload and a reference overload
// equally well.
//
// Does:    a read borrow of `v`.
// When:    passing an element as a REFERENCE inside a generic class.
// Expects: v: a handle, a class value, or a primitive.
// Returns: `const X*` for a handle, `const T*` for another class, `const T&` otherwise.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
template <class T>
inline _ev_borrow_t<T> _ev_borrow_of(const T& v) noexcept {
    if constexpr (_ev_is_owning_handle_v<T>) return v.get();   // a handle: const X*
    else if constexpr (_ev_borrow_is_ref<T>::value) return v;   // a non-class or a primitive: const T&
    else                                      return &v;         // a class: const T*
}

// _ev_mut_borrow_of(v): the same for a MUTABLE REFERENCE.
//
// Does:    a write borrow of `v`.
// When:    passing an element as a MUTABLE REFERENCE inside a generic class.
// Expects: v: a handle, a class value, or a primitive, held mutably.
// Returns: `X*` for a handle, `T*` for another class, `T&` otherwise.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
template <class T>
inline _ev_mut_borrow_t<T> _ev_mut_borrow_of(T& v) noexcept {
    if constexpr (_ev_is_owning_handle_v<T>) return v.get();   // a handle: X*
    else if constexpr (_ev_borrow_is_ref<T>::value) return v;   // a non-class or a primitive: T&
    else                                      return &v;         // a class: T*
}

// _ev_duplicate<T>(v): a deep copy of an element of a generic class, right for
// any storage type. This is what `DUPLICATE` becomes. An owning handle's object
// is cloned; a VALUE CLASS, a STRUCT or a primitive is copied by value, which is
// already a deep, independent copy.
//
// Does:    copies `v` deeply.
// When:    DUPLICATE of an owned element.
// Expects: v: a handle (not empty) or a value.
// Returns: the copy, in the same storage type.
// Frees:   nothing; the caller owns the copy.
// Fails:   never.
// Panics:  if the element's clone() does; out of memory.
template <class T>
inline T _ev_duplicate(const T& v) {
    if constexpr (_ev_is_owning_handle_v<T>) {
        // The deep-copy counter (EV_clonecount_native.hpp). It counts in this
        // branch only: this is where a heap object is duplicated. The value
        // branch below copies bytes, which is not a deep copy, and counting it
        // would make "zero deep copies" impossible to assert. The increment is
        // compiled only under -DEV_COUNT_CLONES.
#ifdef EV_COUNT_CLONES
        ++::ev_clone_counter;
#endif
        return _ev_adopt_clone<T>(ev_clone(_ev_self(v)));
    } else {
        return v;
    }
}

// _ev_duplicate_ref<T>(p): `DUPLICATE` of a REFERENCE operand. The operand is a
// plain pointer to the element's class, and the result is new storage of type
// T: an owning handle adopts a clone of the object, and a value is copied from
// the pointer. So `DUPLICATE value` in a generic body is one expression whether
// `value` is owned or borrowed.
//
// Does:    copies deeply the object or value `p` points at.
// When:    DUPLICATE of a borrowed element.
// Expects: p: a live object or value.
// Returns: the copy, as a T.
// Frees:   nothing; the caller owns the copy.
// Fails:   never.
// Panics:  if the element's clone() does; out of memory.
template <class T>
inline T _ev_duplicate_ref(const _ev_underlying_t<T>* p) {
    if constexpr (_ev_is_owning_handle_v<T>) {
        // Counted for the same reason as in _ev_duplicate above: this is the same
        // deep copy for a borrowed operand, and a container's clone() reaches
        // it, so leaving it out would undercount every such clone().
#ifdef EV_COUNT_CLONES
        ++::ev_clone_counter;
#endif
        return _ev_adopt_clone<T>(ev_clone(_ev_self(p)));
    } else {
        return *p;
    }
}


// _ev_duplicate_borrow<T>(b): `DUPLICATE` of a borrow of a type parameter.
//
// A borrow of a type parameter has two forms, and they are the same only when T
// is a class:
//
//   (a) a `REFERENCE K` parameter     `_ev_borrow_t<K>`               (the second function)
//   (b) a `=@` REFERENCE local        `const _ev_underlying_t<T>*`    (this function)
//
// For a class T held through a handle both are a pointer to the class, and (a)
// serves. For a primitive or a class-backed primitive, (a) is `const T&` while
// (b) is still `const T*`, so (b) needs its own overload: without it,
// `DUPLICATE value` where `value` is a `=@` local fails to compile for every
// primitive element type. Such a failure does not show when the kernel is built:
// a generic body is compiled only when a module instantiates it.
//
// This overload is restricted to exactly that case, a T whose borrow is a
// reference. For every other class `_ev_borrow_t<T>` is already `const T*`, the
// other function's own signature, and a second function with that signature
// would make the call ambiguous.
//
// Does:    copies the value `p` points at.
// When:    DUPLICATE of a `=@` local whose element type is a primitive.
// Expects: p: a live value.
// Returns: the copy.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
template <class T, std::enable_if_t<!_ev_is_owning_handle_v<T>
                                    && _ev_borrow_is_ref<T>::value, int> = 0>
inline T _ev_duplicate_borrow(const _ev_underlying_t<T>* p) {
    return *p;                      // a value copy: nothing is owned and nothing is cloned
}

// Does:    copies deeply what the borrow `b` names.
// When:    DUPLICATE of a REFERENCE parameter whose type is a type parameter.
// Expects: b: a borrow: a pointer for a class, a reference for a primitive.
// Returns: the copy, as a T: a handle owning a clone, or a value.
// Frees:   nothing; the caller owns the copy.
// Fails:   never.
// Panics:  if the element's clone() does; out of memory.
template <class T>
inline T _ev_duplicate_borrow(_ev_borrow_t<T> b) {
    if constexpr (_ev_is_owning_handle_v<T>) {
#ifdef EV_COUNT_CLONES
        ++::ev_clone_counter;
#endif
        return _ev_adopt_clone<T>(ev_clone(_ev_self(b)));
    } else if constexpr (std::is_pointer_v<_ev_borrow_t<T>>) {
        // A class that is not held through a handle: a VALUE CLASS or a STRUCT.
        // `_ev_borrow_t<T>` is `const T*` for every class but a class-backed
        // primitive (see `_ev_borrow`), so `b` is a pointer here, and the value
        // it points at is what must be copied. A value class's copy
        // constructor copies everything it holds.
        return *b;
    } else {
        // A non-class T or a class-backed primitive: `_ev_borrow_t<T>` is
        // `const T&`, which is already the value.
        return b;
    }
}


// _ev_is_present<T>(v): `IS VALID` for an element of a generic class. An owning
// handle is present when it is not empty; a value has no EMPTY state, so it is
// always present. A generic body can therefore write `value IS NOT VALID` for
// both kinds.
//
// Does:    whether `v` holds a value.
// When:    IS VALID on an element inside a generic class.
// Expects: v: a handle or a value.
// Returns: true for a non-empty handle, and for every value.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
template <class T>
inline bool _ev_is_present(const T& v) {
    if constexpr (!std::is_same_v<T, _ev_underlying_t<T>>) {
        return static_cast<bool>(v);                  // a handle: not empty
    } else {
        return true;                                  // a value: always present
    }
}


// _ev_stamp_classname(p): a new object's `_classname`, the first field of every
// object class, is pointed at its concrete class's type descriptor (EV_type.h).
// It is done here, once, after the object is allocated, so no constructor
// carries it. A value class has no `_classname` and nothing is done.
//
// Does:    records an object's concrete class in the object.
// When:    right after an object is allocated, before its INIT runs.
// Expects: p: a new object.
// Returns: nothing.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
template <class T>
inline void _ev_stamp_classname(T* p) noexcept {
    if constexpr (requires { T::_ev_type; } && requires (T* q) { q->_classname; }) {
        p->_classname = &T::_ev_type;
    }
}


// Does:    the same, for an object held by value.
// When:    an Error built by value in hand-written code.
// Expects: e: the object.
// Returns: the object, with its class recorded.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
template <class T>
inline T _ev_stamped(T e) {
    _ev_stamp_classname(&e);
    return e;
}


// make_ev_unique<T>(args...): create a class instance and return its owner.
//
// An object class has no constructor of its own. The object is allocated with
// every field at its default, its class is recorded before its INIT runs
// (because an INIT may call a method that its class decides), and then its INIT
// chain, `_ev_init`, runs. The compiler emits one `_ev_init` per INIT; the right
// one is found from the type of the object pointer.
//
// Does:    allocates a T, runs its INIT with `args`, and returns the handle that owns it.
// When:    CREATE of an ordinary class.
// Expects: args: the INIT's arguments.
// Returns: the owning handle.
// Frees:   nothing; the handle frees the object.
// Fails:   never returns when the INIT panics: the object is freed and the panic continues.
// Panics:  whatever the INIT raises; out of memory.
template <class T, class... Args>
_ev_unique<T> make_ev_unique(Args&&... args) {
    if constexpr (requires { typename T::_ev_flat_init; }
                  && (sizeof...(Args) != 1 || !(std::is_same_v<std::remove_cvref_t<Args>, T> && ...))) {
        // An object class: allocate, record the class, then run the INIT chain.
        T* p = new T();
        _ev_stamp_classname(p);
        try {
            _ev_init(p, std::forward<Args>(args)...);
        } catch (...) {
            // The INIT never finished, so the object never existed: no CLEANUP
            // runs (a null `_classname` tells the destructor so), and its fields
            // are freed. The levels of the INIT chain that did finish were
            // cleaned up by the chain itself.
            p->_classname = nullptr;
            delete p;
            throw;
        }
        return _ev_unique<T>(p);
    } else {
        T* p = new T(std::forward<Args>(args)...);
        _ev_stamp_classname(p);
        return _ev_unique<T>(p);
    }
}

// EvRaised: what a PANIC throws. Error classes are not related to each other as
// C++ types, so a handler cannot select by the static type of what was thrown.
// Every PANIC throws one EvRaised that owns the raised object, and a RECOVER
// chain is one handler for EvRaised that tries its clauses in order, asking
// `ev_is` of the object's descriptor, and throws again when none matches. The
// object is dropped through its descriptor, once, when the carrier that owns it
// is destroyed. It can be moved and not copied.
struct EvRaised {
    void* obj;
    explicit EvRaised(void* o) noexcept : obj(o) {}
    EvRaised(EvRaised&& r) noexcept : obj(r.obj) { r.obj = nullptr; }
    EvRaised(const EvRaised&) = delete;
    EvRaised& operator=(const EvRaised&) = delete;
    ~EvRaised() { if (obj) _ev_dispatch_drop(obj); }
};

// ── drops and the recover stack: what program stopping needs at a raise ─────
// (graceful-exit design, docs/specifications-drafted/graceful-exit-on-panic-design.md,
// P3-P5). The C side, the stop state and the drop depth, is EV_stop.h, which
// ENVZN.hpp includes at global scope before this header.

// _ev_drop_guard: a scope that is a drop.
//
// Does:    raises this thread's drop depth for the guard's lifetime. Inside a drop no
//          kernel wait raises ProgramStop (ev_may_raise_stop), because a raise out
//          of a destructor ends the process.
// When:    the first statement of every emitted CLEANUP function and CLEANUP
//          destructor; a task spawned inside a drop runs under one too
//          (EV_task_native.hpp).
// Expects: nothing.
// Returns: the guard.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
struct _ev_drop_guard {
    _ev_drop_guard() noexcept { ::ev_drop_enter(); }
    ~_ev_drop_guard() { ::ev_drop_leave(); }
    _ev_drop_guard(const _ev_drop_guard&) = delete;
    _ev_drop_guard& operator=(const _ev_drop_guard&) = delete;
};

// _ev_recover_frame: one entry on this thread's recover stack.
//
// The stack holds one frame per TRY with RECOVER clauses whose try block is
// running on this thread, innermost on top, linked through `prev`. Each frame
// lives in the C++ frame of its TRY (no allocation). A PARALLEL task's thread
// starts with a PARENT_LINK frame whose `parent` continues the walk on the frames
// that enclosed its CONCURRENT on the spawning thread: a task's failure is raised
// again at the join, so those are the RECOVERs that can still catch it. They
// outlive the task, because the CONCURRENT joins every task before its block,
// and so those frames, can end.
struct _ev_recover_frame {
    enum : uint8_t { CLAUSES = 0, PARENT_LINK = 1 };
    const ::EvType* const* types;       // CLAUSES: the clause types, in order
    uint32_t n;                         // CLAUSES: how many
    uint8_t kind;
    const _ev_recover_frame* prev;      // the next frame out, on this thread
    const _ev_recover_frame* parent;    // PARENT_LINK: the spawning thread's top
};

// The top of this thread's recover stack; null when no TRY with RECOVER is active.
inline thread_local const _ev_recover_frame* _ev_rf_top = nullptr;

// _ev_recover_guard: a TRY's clause types on the recover stack.
//
// Does:    pushes a CLAUSES frame for the guard's lifetime, and pops it after.
// When:    the first statement of the try block of every TRY with RECOVER clauses.
// Expects: t: the clause types, in clause order, valid for the guard's lifetime (the
//          emitter writes a function-local constant table). n: their count.
// Returns: the guard.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
struct _ev_recover_guard {
    _ev_recover_frame f;
    _ev_recover_guard(const ::EvType* const* t, uint32_t n) noexcept
        : f{t, n, _ev_recover_frame::CLAUSES, _ev_rf_top, nullptr} { _ev_rf_top = &f; }
    ~_ev_recover_guard() { _ev_rf_top = f.prev; }
    _ev_recover_guard(const _ev_recover_guard&) = delete;
    _ev_recover_guard& operator=(const _ev_recover_guard&) = delete;
};

// _ev_parent_link_guard: a task thread's link to its spawner's recover stack.
//
// Does:    pushes a PARENT_LINK frame for the guard's lifetime, and pops it after.
// When:    the first statement a PARALLEL task runs (`_ev_task_scope::spawn`).
// Expects: parent: the spawning thread's recover-stack top when the CONCURRENT
//          began, or null.
// Returns: the guard.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
struct _ev_parent_link_guard {
    _ev_recover_frame f;
    explicit _ev_parent_link_guard(const _ev_recover_frame* parent) noexcept
        : f{nullptr, 0, _ev_recover_frame::PARENT_LINK, _ev_rf_top, parent} { _ev_rf_top = &f; }
    ~_ev_parent_link_guard() { _ev_rf_top = f.prev; }
    _ev_parent_link_guard(const _ev_parent_link_guard&) = delete;
    _ev_parent_link_guard& operator=(const _ev_parent_link_guard&) = delete;
};

// Does:    whether a raise of an object of class `t` will be caught by a RECOVER
//          that is active now, on this thread or, through a task's PARENT_LINK,
//          on the thread whose CONCURRENT will raise it again.
// When:    _ev_raise, before it throws.
// Expects: t: the raised object's descriptor, or null (then nothing matches).
// Returns: true when some active clause's type is `t` or a lens of it (ev_is).
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
inline bool _ev_raise_will_be_caught(const ::EvType* t) noexcept {
    if (t == nullptr) return false;
    const _ev_recover_frame* f = _ev_rf_top;
    while (f != nullptr) {
        if (f->kind == _ev_recover_frame::CLAUSES) {
            for (uint32_t i = 0; i < f->n; ++i) {
                if (::ev_is(t, f->types[i])) return true;
            }
            f = f->prev;
        } else {
            f = f->parent;
        }
    }
    return false;
}

// Does:    FNV-1a 64 of a NUL-terminated name, at compile time: the same function as
//          the compiler's `EvType.name_hash` and EV_personality.c's ev_type_hash.
// When:    _ev_program_stop_hash, below.
// Expects: s: NUL-terminated.
// Returns: the hash.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
constexpr uint64_t _ev_name_hash(const char* s) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (; *s != 0; ++s) {
        h ^= static_cast<uint64_t>(static_cast<unsigned char>(*s));
        h *= 1099511628211ULL;
    }
    return h;
}

// ProgramStop's type symbol and its hash. ProgramStop is identified BY NAME here,
// not by `&ProgramStop::_ev_type`: this header is part of the floor, included
// before the kernel's classes are declared, so the class does not exist yet. A
// descriptor is compared by content anyway (EV_type.h): the hash first, then the
// name, so a collision can never answer yes.
inline constexpr const char* _ev_program_stop_name = "ENVZN:ProgramStop";
inline constexpr uint64_t _ev_program_stop_hash = _ev_name_hash("ENVZN:ProgramStop");

// Does:    whether `t` is ProgramStop's descriptor.
// When:    _ev_raise.
// Expects: t: a descriptor, or null.
// Returns: true for ProgramStop.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
inline bool _ev_is_program_stop(const ::EvType* t) noexcept {
    return t != nullptr && t->name_hash == _ev_program_stop_hash && t->name != nullptr
        && std::strcmp(t->name, _ev_program_stop_name) == 0;
}

// _ev_raise(err): PANIC. The error, built by value, is moved to the heap and
// thrown in its carrier.
//
// Does:    raises `err`. When no active RECOVER will catch it, it first begins
//          program stopping, recording the error's message as the first reason, so
//          every wait the unwinding reaches already sees the stop (P3). A
//          ProgramStop is a consequence of a stop, never a reason of its own: it
//          only begins stopping.
// When:    a PANIC statement, and the kernel's own raises.
// Expects: err: the Error object, by value.
// Returns: never.
// Frees:   nothing; the carrier owns the heap copy and drops it.
// Fails:   always: it raises.
// Panics:  always: the error given.
template <class T>
[[noreturn]] inline void _ev_raise(T&& err) {
    using D = std::remove_cvref_t<T>;
    // DEAD-CANDIDATE 2026-12-30 the raise now asks the recover stack first (graceful exit, P3):
    //     throw EvRaised(static_cast<void*>(new D(std::forward<T>(err))));
    D* raised = new D(std::forward<T>(err));
    const ::EvType* tag = ::ev_tag_of(raised);
    if constexpr (requires { D::_ev_type; }) {
        if (tag == nullptr) tag = &D::_ev_type;
    }
    if (!_ev_raise_will_be_caught(tag)) {
        if (_ev_is_program_stop(tag)) {
            ::ev_stop_begin();
        } else if constexpr (requires(D* p) { p->msg.store; }) {
            ::ev_stop_begin_with_msg(EV_STOP_REPORT_PREFIX, &raised->msg.store, 1);
        } else {
            ::ev_stop_begin();
        }
    }
    throw EvRaised(static_cast<void*>(raised));
}

// _ev_build_value<T>(args...): an object built in place, by value, with the
// same steps as make_ev_unique and no allocation. Hand-written code that raises
// an Error uses it, and so does a program's entry object.
//
// Does:    builds a T by value and runs its INIT with `args`.
// When:    an Error about to be raised; a program's entry object.
// Expects: args: the INIT's arguments.
// Returns: the object.
// Frees:   nothing.
// Fails:   never returns when the INIT panics.
// Panics:  whatever the INIT raises.
template <class T, class... Args>
inline T _ev_build_value(Args&&... args) {
    if constexpr (requires { typename T::_ev_flat_init; }
                  && (sizeof...(Args) != 1 || !(std::is_same_v<std::remove_cvref_t<Args>, T> && ...))) {
        T v{};
        _ev_stamp_classname(&v);
        try {
            _ev_init(&v, std::forward<Args>(args)...);
        } catch (...) {
            v._classname = nullptr;     // it never existed: no CLEANUP (as in make_ev_unique)
            throw;
        }
        return v;
    } else {
        T v(std::forward<Args>(args)...);
        _ev_stamp_classname(&v);
        return v;
    }
}


// make_ev_shared<T>(args...): create a SHARED CLASS instance and return its
// first owner.
//
// One allocation, `[ count : 8 ][ T ]`: the count starts at 1, for this first
// owner, and the handle points at T, at `base + 8`.
//
// Does:    allocates a T with its count, runs its INIT with `args`, and returns the first owning
//          handle.
// When:    CREATE of a SHARED CLASS.
// Expects: args: the INIT's arguments. T needs at most 8-byte alignment.
// Returns: the handle; the count is 1.
// Frees:   nothing; the last handle frees the object.
// Fails:   never returns when the INIT panics: the allocation is freed and the panic continues.
// Panics:  whatever the INIT raises; out of memory.
template <class T, class... Args>
_ev_shared<T> make_ev_shared(Args&&... args) {
    static_assert(alignof(T) <= 8,
                  "a SHARED object must need at most 8-byte alignment (E3049)");
    void* base = ::operator new(8 + sizeof(T));
    auto* count = ::new (base) std::atomic<uint64_t>(1);
    T* ptr;
    if constexpr (requires { typename T::_ev_flat_init; }) {
        // An object class: allocate, record the class, then run the INIT chain (as in make_ev_unique).
        ptr = ::new (static_cast<char*>(base) + 8) T();
        _ev_stamp_classname(ptr);
        try {
            _ev_init(ptr, std::forward<Args>(args)...);
        } catch (...) {
            ptr->_classname = nullptr;  // it never existed: no CLEANUP (as in make_ev_unique)
            ptr->~T();
            count->~atomic();
            ::operator delete(base);
            throw;
        }
        return _ev_shared<T>(ptr);
    } else {
        try {
            ptr = ::new (static_cast<char*>(base) + 8) T(std::forward<Args>(args)...);
        } catch (...) {
            count->~atomic();
            ::operator delete(base);
            throw;
        }
        _ev_stamp_classname(ptr);
        return _ev_shared<T>(ptr);
    }
}


// _ev_share(p): a new owner of the shared object `p` borrows. This is what
// `.f =@ p` becomes when it binds a SHARED MUTABLE REFERENCE field.
//
// Does:    makes a new owner of a shared object.
// When:    binding a SHARED MUTABLE REFERENCE field from a borrowed object.
// Expects: p: a live shared object, or nullptr.
// Returns: a handle; the count is one higher.
// Frees:   nothing.
// Fails:   never.
// Panics:  never.
template <class T>
inline _ev_shared<T> _ev_share(T* p) noexcept { return _ev_shared<T>::share(p); }


// ── creating a value of a type parameter: _ev_handle_element, _ev_construct ───
//
// `_ev_handle_element<T>`: the class an owning handle holds (X, from
// `_ev_unique<X>` or `_ev_shared<X>`); T itself when T is not a handle.
template <class T> struct _ev_handle_element            { using type = T; };
template <class X> struct _ev_handle_element<_ev_unique<X>> { using type = X; };
template <class X> struct _ev_handle_element<_ev_shared<X>> { using type = X; };

// `_ev_construct<H>(args...)`: create a value of a type parameter H.
//
// A type parameter stands for a storage type, not a class: for a VALUE CLASS, H
// is the class itself, but for an ordinary class H is an owning handle. So
// `CREATE H()` inside a generic class cannot simply construct an H: for a
// handle that would give the EMPTY handle, with no object allocated, and the
// first method call through it would dereference null. This creates the object
// and returns it in whatever form H is.
//
// Does:    creates an object and returns it as an H.
// When:    CREATE of a type parameter inside a generic class.
// Expects: args: the INIT's arguments.
// Returns: a handle that owns a new object, or a new value.
// Frees:   nothing; the result owns what was allocated.
// Fails:   never returns when the INIT panics.
// Panics:  whatever the INIT raises; out of memory.
template <class H, class... Args>
inline H _ev_construct(Args&&... args) {
    if constexpr (_ev_is_owning_handle_v<H>) {
        using X = typename _ev_handle_element<H>::type;
        if constexpr (std::is_same_v<H, _ev_shared<X>>) {
            return make_ev_shared<X>(std::forward<Args>(args)...);
        } else {
            return make_ev_unique<X>(std::forward<Args>(args)...);
        }
    } else {
        return H(std::forward<Args>(args)...);
    }
}


// ── which owning handle a class gets ─────────────────────────────────────────
//
// `_ev_is_shared_eligible<X>`: is the class X owned through the counted
// `_ev_shared<X>`? The default is no, and the class is owned through
// `_ev_unique<X>`. The compiler emits a specialization that says yes for each
// SHARED CLASS that needs it, so the answer travels with the type, including
// through a type parameter: a container of such a class holds counted handles
// while a container of any other class holds unique ones.
template <class X>
struct _ev_is_shared_eligible : std::false_type {};

template <class X>
inline constexpr bool _ev_is_shared_eligible_v = _ev_is_shared_eligible<X>::value;

// `_ev_owned_t<X>`: the owning handle of class X: `_ev_shared<X>` when X is
// shared-eligible, otherwise `_ev_unique<X>`. Every owning field, local,
// parameter and return value of class X has this type, so the choice is made in
// one place.
template <class X>
using _ev_owned_t =
    std::conditional_t<_ev_is_shared_eligible_v<X>, _ev_shared<X>, _ev_unique<X>>;

// make_ev_owned<X>(args...): create an X under its owning handle.
//
// Does:    creates an X and returns the kind of handle its class calls for.
// When:    CREATE of a class whose owning handle is chosen by `_ev_owned_t`.
// Expects: args: the INIT's arguments.
// Returns: `_ev_shared<X>` (from make_ev_shared) or `_ev_unique<X>` (from make_ev_unique).
// Frees:   nothing; the handle frees the object.
// Fails:   never returns when the INIT panics.
// Panics:  whatever the INIT raises; out of memory.
template <class X, class... Args>
_ev_owned_t<X> make_ev_owned(Args&&... args) {
    if constexpr (_ev_is_shared_eligible_v<X>) {
        return make_ev_shared<X>(std::forward<Args>(args)...);
    } else {
        return make_ev_unique<X>(std::forward<Args>(args)...);
    }
}


// ── String and ByteBuffer fields: built on first read ────────────────────────
//
// `String` and `ByteBuffer` are never EMPTY (Constitution I.D.vii(b)): an empty
// string is the present value `""`, not absence. A field of one is therefore
// observably `""` from the moment its object exists, whether or not `INIT`
// assigned it, and the compiler may build the storage for it later
// (Constitution I.E(e.ii)).
//
// Such a field is held through an owning handle. Building an empty object for
// every such field of every new object would cost an allocation per field, one
// that the developer's own `INIT` usually replaces at once. Leaving the handle
// empty and reading it directly would dereference null. So the field starts
// empty, with no allocation, and every read goes through `_ev_lazy`, which
// builds `""` on the first read if nothing was assigned. An assignment in
// `INIT` costs what it always did, a field that is never read costs nothing,
// and a field that is read before it is assigned yields `""`.
//
// The cost is one well-predicted test per read. This is the rule of Constitution
// I.A at work: the machinery is inside the compiler and the kernel, and the
// developer's side says only "a String is always there".
//
// Does:    the handle `h`, holding an empty T if it held nothing.
// When:    every read of a String or ByteBuffer field.
// Expects: h: the field's handle.
// Returns: the same handle, now never empty.
// Frees:   nothing; the handle owns what was built.
// Fails:   never.
// Panics:  out of memory only.
// Applies to: both _ev_lazy forms
template <class T>
inline _ev_unique<T>& _ev_lazy(_ev_unique<T>& h) {
    if (!h) { h = make_ev_unique<T>(); }
    return h;
}

template <class T>
inline const _ev_unique<T>& _ev_lazy(const _ev_unique<T>& h) {
    // The const form exists because a method that does not modify its object
    // must still see `""`. It is sound because the field is declared `mutable`:
    // building the empty value changes nothing observable. The value was
    // already `""`; only its storage was not yet built.
    if (!h) { const_cast<_ev_unique<T>&>(h) = make_ev_unique<T>(); }
    return h;
}
