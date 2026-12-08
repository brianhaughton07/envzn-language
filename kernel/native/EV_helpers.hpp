// EV_helpers.hpp — the runtime helpers that need the kernel classes complete.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Everything here needs String or another kernel class to be a complete type,
// so ENVZN.hpp includes this file last, after the kernel's emitted class
// headers:
//   - the bridges between a String and UTF-8 bytes or a C string;
//   - the STATUS functions that take a run-time message;
//   - the functions that build and raise the kernel's own errors (an index out
//     of bounds, a math error, a lens mismatch, an encoding error);
//   - the writers to standard error and the abort used by ASSERT;
//   - the two checked reads of `_UnsafeHandle<T>`.
// Most are declared earlier, in a floor header, so the kernel classes can call
// them; where a contract is given with the declaration, the definition here
// points at it.
//
// This file has no namespace of its own: ENVZN.hpp includes it from inside
// `namespace ENVZN { ... }`.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#pragma once

// The `threadName` every PANIC records at the point it is raised (Constitution
// I.M.ii(b)). It reads the thread-local `_ev_current_task`
// (EV_task_native.hpp) and needs `Task` complete, which is why it is here.
//
// Does:    the current task's name, as a String.
// When:    building an Error at a PANIC.
// Expects: nothing.
// Returns: the name; the empty String on a thread that is not inside a task
//          body (the main thread, a raw thread).
// Frees:   nothing; the caller owns the String.
// Fails:   never.
// Panics:  out of memory only.
inline _ev_unique<String> _ev_current_thread_name() {
    if (_ev_current_task == nullptr) {
        return _string_from_utf8("");
    }
    return _ev_unique<String>(_EV_FM5ENVZN4Task_name_9f9d5dc0233bbe0e(_ev_current_task));   // Task.name(), under its emitted name
}

// Declared in EV_format.hpp, with its contract; the body is further down.
inline std::ostream& operator<<(std::ostream& os, const _ev_unique<String>& s);

// The bridges between UTF-8 bytes and a String. Each is the Envzn
// `TextEncoding` function of the same job, and every byte array is the kernel's
// own `char8[]` (`_ev_utf8`). The contracts are in EV_status.hpp, where these
// are declared.
inline _ev_unique<String> _string_from_utf8(const _ev_utf8& bytes) {
    return _ev_unique<String>(TextEncoding::stringFromBytes(bytes.store.data, bytes.store.length));
}
inline _ev_unique<String> _string_from_utf8(const char* s) {
    return _ev_unique<String>(TextEncoding::stringFromCString(const_cast<char*>(s)));
}
inline _ev_unique<String> _string_from_utf8(const char8_t* s) {
    return _ev_unique<String>(TextEncoding::stringFromCString(
        const_cast<void*>(static_cast<const void*>(s))));
}
inline _ev_utf8 _utf8_from_string(const String* s) {
    if (!s) return _ev_utf8();
    return TextEncoding::utf8Of(s);
}
inline _ev_utf8 _utf8_from_string(const _ev_unique<String>& s) { return _utf8_from_string(s.get()); }
inline _ev_utf8 _utf8_from_string(const std::unique_ptr<String>& s) { return _utf8_from_string(s.get()); }

// A C string: the bytes and one NUL past them. The returned array lives until
// the end of the full expression at the FOREIGN call, which passes its
// `.store.data`. The contract is in EV_status.hpp.
[[noreturn]] inline void _ev_encoding_throw(const char* msg);

// C-EQUIVALENT (#117): ev_arr_to_cstr, for every overload below once UTFCodec has encoded, in EV_cstr.c. Delete with the C++ backend at stage 10.
inline _ev_utf8 _cstr_from_string(const String* s) {
    // ev_utf32_to_cstr (EV_cstr.h) encodes, allocates and terminates in one call, and refuses
    // a String holding U+0000, which a C string would end at (Constitution I.N(h.vi)).
    char* c = nullptr;
    if (ev_utf32_to_cstr(s ? &s->data.store : nullptr, &c) != EV_CSTR_OK) {
        _ev_encoding_throw("a String passed to C holds U+0000, which a C string cannot carry");
    }
    // The C string, its NUL included, becomes the array's storage, as the call sites expect
    // (they pass `.store.data`). ev_arr_free releases it with ev_free, which frees what
    // ev_malloc returned.
    _ev_utf8 bytes;
    // The array's INIT reserved a block of its own; release it before adopting the C
    // string, or it leaks on every crossing.
    ev_arr_free(&bytes.store);
    const int64_t n = static_cast<int64_t>(std::strlen(c)) + 1;
    bytes.store.data = c;
    bytes.store.length = n;
    bytes.store.capacity = n;
    bytes.store.growAt = ev_arr_grow_at_of(n);
    return bytes;
}
inline _ev_utf8 _cstr_from_string(const _ev_unique<String>& s) { return _cstr_from_string(s.get()); }
inline _ev_utf8 _cstr_from_string(const std::unique_ptr<String>& s) { return _cstr_from_string(s.get()); }

// The STATUS functions that take a run-time message. Their contract is in
// EV_status.hpp.
inline _EvStatus _STATUS_FAILURE(_ev_utf8&& msg) { _EvStatus s; s.kind = _EvStatus::StatusKind::FAILURE; _ev_status_msg_bytes(s, msg.store.data, msg.store.length); return s; }
inline _EvStatus _STATUS_FAILURE(_ev_utf8&& msg, int32_t code) { _EvStatus s; s.kind = _EvStatus::StatusKind::FAILURE; s.code = code; _ev_status_msg_bytes(s, msg.store.data, msg.store.length); return s; }
inline _EvStatus _STATUS_PARTIAL(_ev_utf8&& msg) { _EvStatus s; s.kind = _EvStatus::StatusKind::PARTIAL_SUCCESS; _ev_status_msg_bytes(s, msg.store.data, msg.store.length); return s; }
inline _EvStatus _STATUS_PARTIAL(_ev_utf8&& msg, int32_t code) { _EvStatus s; s.kind = _EvStatus::StatusKind::PARTIAL_SUCCESS; s.code = code; _ev_status_msg_bytes(s, msg.store.data, msg.store.length); return s; }

// The body of the `operator<<` declared above; it is here so that
// `_utf8_from_string` is in scope. It writes the UTF-8 bytes one at a time,
// which is fine for a path used only by failure reports and debug output. The
// contract is in EV_format.hpp.
inline std::ostream& operator<<(std::ostream& os, const _ev_unique<String>& s) {
    if (!s) return os;
    _ev_utf8 bytes = _utf8_from_string(s);
    const char* b = static_cast<const char*>(bytes.store.data);
    for (int64_t i = 0; i < bytes.store.length; ++i) {
        os << b[i];
    }
    return os;
}

// The raise for an array index out of bounds. The error's message carries the
// index and the bound it overran, so the report shows both values without the
// caller having to build a message.
//
// Does:    raises IndexOutOfBoundsError, naming the index and the bound.
// When:    a failed array bounds check.
// Expects: idx: the index used. bound: the length or capacity it overran.
// Returns: never.
// Frees:   nothing.
// Fails:   always: it raises.
// Panics:  IndexOutOfBoundsError.
[[noreturn]] inline void _value_array_throw_oob(int64_t idx, int64_t bound) {
    // The message is formatted into a stack buffer and handed to
    // `_string_from_utf8(const char*)`. Two int64s and the surrounding text
    // fit comfortably in 128 bytes (at worst 20 digits each, about 96 bytes).
    //
    // `%lld` with an explicit `long long` cast, not `%d`: the parameters are
    // int64_t, and passing one to `%d` is undefined behaviour. `long long` is
    // the type `%lld` names on every target, and int64_t is not spelled the
    // same everywhere, so the cast is explicit.
    char buf[128];
    std::snprintf(buf, sizeof(buf),
                  "value-array index %lld is out of bounds (length/capacity = %lld)",
                  static_cast<long long>(idx), static_cast<long long>(bound));
    auto msg = _string_from_utf8(buf);
    _ev_raise(_ev_build_value<IndexOutOfBoundsError>(msg.get()));   // the constructor borrows the String; the error is raised as a value
}

// IDENTITY(x) where x is held through a parent class or an interface: the
// object's own class's record, read through its type descriptor, with
// currentLens naming the type it is held as when that is not exactly its class.
// The modifier describes the binding, not the class, so it stays the call site's.
//
// Does:    the Identity record of an object held through a lens.
// When:    IDENTITY on a value whose static type may not be its class.
// Expects: lens: the call site's record. tag: the object's descriptor, or
//          nullptr. lensType: the static type's descriptor.
// Returns: `lens` itself when the object is exactly its static type or its
//          descriptor carries no record; otherwise its class's record, with the
//          call site's modifier.
// Frees:   nothing.
// Fails:   never.
// Panics:  out of memory only.
inline Identity _ev_identity_through(const Identity& lens, const ::EvType* tag,
                                     const ::EvType* lensType) {
    if (tag == nullptr || tag->identity == nullptr) {
        return lens;
    }
    if (tag->name_hash == lensType->name_hash && std::strcmp(tag->name, lensType->name) == 0) {
        return lens;
    }
    Identity out = *static_cast<const Identity*>(tag->identity());
    out.currentLens = _ev_unique<String>(ev_clone(_ev_self(lens.fullname)));
    out.modifier = _ev_unique<String>(ev_clone(_ev_self(lens.modifier)));
    return out;
}

// A checked narrowing found that the object is not the type the assignment
// names. The check runs before the move, so the source still owns the object
// when this raises.
//
// Does:    raises LensMismatchError, naming the object's class and the wanted type.
// When:    a narrowing whose `ev_is` test failed.
// Expects: have: the object's own descriptor, or nullptr (then only the wanted
//          type is named). want: the type the assignment names.
// Returns: never.
// Frees:   nothing.
// Fails:   always: it raises.
// Panics:  LensMismatchError.
[[noreturn]] inline void _ev_lens_mismatch(const ::EvType* have, const ::EvType* want) {
    auto shown = [](const ::EvType* t) {
        return (t->display_fullname != nullptr && t->display_fullname[0] != '\0')
                   ? t->display_fullname : t->name;
    };
    char buf[256];
    if (have != nullptr) {
        std::snprintf(buf, sizeof(buf), "an object of class %s cannot be held as %s",
                      shown(have), shown(want));
    } else {
        std::snprintf(buf, sizeof(buf), "the object is not a %s", shown(want));
    }
    auto msg = _string_from_utf8(buf);
    _ev_raise(_ev_build_value<LensMismatchError>(msg.get()));
}

// The raise behind every checked arithmetic failure: an overflow, a division by
// zero, a shift count out of range. Declared in EV_numeric.hpp; the body is
// here, where MathError is complete.
//
// Does:    raises MathError with `msg` as its message.
// When:    a checked arithmetic operation that cannot give its result.
// Expects: msg: the message, a NUL-terminated string.
// Returns: never.
// Frees:   nothing.
// Fails:   always: it raises.
// Panics:  MathError.
[[noreturn]] inline void _ev_math_throw(const char* msg) {
    auto m = _string_from_utf8(msg);
    // The error is raised as a value, not as a handle to one: that is the
    // convention a RECOVER clause matches. A raised handle would slip past
    // every RECOVER to the entry frame's catch-all.
    _ev_raise(_ev_build_value<MathError>(m.get()));   // the constructor borrows the String
}

// `clone()` of an `opaque` that carries a C handle (Constitution I.D.v). Raised
// as a value, like _ev_math_throw, so `RECOVER (CloneError e)` catches it.
//
// Does:    raises CloneError: a C handle has one owner and cannot be cloned.
// When:    clone() on an opaque that holds a C handle.
// Expects: nothing.
// Returns: never.
// Frees:   nothing.
// Fails:   always: it raises.
// Panics:  CloneError.
[[noreturn]] inline void _ev_opaque_clone_refused() {
    auto m = _string_from_utf8(
        "clone() of an opaque holding a C handle: a C handle has one owner; "
        "lend it with REFERENCE instead");
    _ev_raise(_ev_build_value<CloneError>(m.get()));   // the constructor borrows the String
}

// A String holding U+0000 passed to C (Constitution I.N(h.vi)). Declared above
// `_cstr_from_string`; the body is here, where EncodingError is complete. Raised
// as a value, like _ev_math_throw, so `RECOVER (EncodingError e)` catches it.
//
// Does:    raises EncodingError with `msg` as its message.
// When:    text that cannot take the form asked of it.
// Expects: msg: the message, a NUL-terminated string.
// Returns: never.
// Frees:   nothing.
// Fails:   always: it raises.
// Panics:  EncodingError.
[[noreturn]] inline void _ev_encoding_throw(const char* msg) {
    auto m = _string_from_utf8(msg);
    _ev_raise(_ev_build_value<EncodingError>(m.get()));   // the constructor borrows the String
}

// ── the writers to standard error: fd 2 through `::write`, with no stream.
// They are used by the ASSERT, UNREACHABLE and uncaught-error reports. Their
// contracts are in EV_format.hpp.
inline void _ev_eputs(const char* s) {
    if (!s) return;
    int32_t n = 0; while (s[n]) ++n;
    if (n > 0) (void)::write(2, s, static_cast<size_t>(n));
}

// A String's UTF-8 bytes to standard error, in one write.
inline void _ev_eputs_str(const _ev_unique<String>& s) {
    if (!s) return;
    _ev_utf8 bytes = _utf8_from_string(s);
    if (bytes.store.length > 0)
        (void)::write(2, bytes.store.data, static_cast<size_t>(bytes.store.length));
}

// The trap shared by the programmer-error tier: ASSERT, ASSERT! and
// UNREACHABLE!. Unlike the raises above, it does not raise a recoverable Error
// and does not unwind: abort() runs no CLEANUP, so the program halts over
// state it knows is broken and runs no more code across it. The message and
// source position, and in a -debug build the SNAPSHOT and STACKTRACE, are
// written at the call site before this. The contract is in EV_status.hpp.
[[noreturn]] inline void _ev_assert_abort() {
    // Writes to fd 2 are unbuffered, so there is nothing to flush.
    std::abort();
}

// The bodies of `_UnsafeHandle<T>::operator->()` and `get()`. They are declared
// in EV_unsafe.hpp, with their contract, and defined here, where
// EmptyHandleError is complete. Both check for null and raise on it; otherwise
// they return the wrapped pointer as a T*.
template<typename T>
inline T* _UnsafeHandle<T>::operator->() const {
    if (!ptr) {
        // Raised as a value, which is what `RECOVER (EmptyHandleError e)`
        // matches.
        _ev_raise(_ev_build_value<EmptyHandleError>());
    }
    return static_cast<T*>(ptr);
}

template<typename T>
inline T* _UnsafeHandle<T>::get() const {
    if (!ptr) {
        _ev_raise(_ev_build_value<EmptyHandleError>());
    }
    return static_cast<T*>(ptr);
}
