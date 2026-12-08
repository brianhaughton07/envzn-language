// EV_status.hpp — the STATUS value and the functions that build one.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// `_EvStatus` is what an Envzn `STATUS` value is at run time, and
// `_STATUS_SUCCESS` / `_STATUS_FAILURE` / `_STATUS_PARTIAL` are the
// functions that build one. The forms that take a run-time byte array
// are declared here and defined in EV_helpers.hpp, where String is a
// complete type.
//
// This is a floor header: it depends on no kernel class beyond a
// declaration of `String`. It has no namespace of its own: ENVZN.hpp
// includes it from inside `namespace ENVZN { ... }`.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in
// this order: Does, When, Expects, Returns, Frees, Fails, Panics.
#pragma once

// A STATUS has three kinds (SUCCESS, PARTIAL_SUCCESS, FAILURE), a
// human-readable `message` and a numeric `code`. A code of 0 means "no
// numeric code"; a FAILURE may carry a machine-readable error number (an
// errno from a SETS_ERRNO binding, an HTTP status, a library result code).
// The name starts with an underscore because names with a leading
// underscore are reserved for the compiler and the kernel.
//
// `message` is a fixed inline buffer: NUL-terminated UTF-8, cut at the
// capacity. It is inline and not an owned array on purpose. An owned array
// has a destructor, which would make the pair every fallible method returns,
// `(value | STATUS)`, need a destructor call on every return, and that cost
// dominates a hot fallible call such as a dictionary lookup. A plain buffer
// needs none, so an unread message on the success path costs nothing.
// `$!` and `MATCH` build a `String` from the buffer when they read it,
// through `_string_from_utf8(const char8_t*)`.
inline constexpr int32_t _EV_STATUS_MSG_CAP = 128;   // bytes, the NUL included; long enough for nearly every message

struct _EvStatus {
    enum class StatusKind { SUCCESS, PARTIAL_SUCCESS, FAILURE } kind;
    int32_t code;
    char8_t message[_EV_STATUS_MSG_CAP];

    // The default is an empty SUCCESS. It writes only `message[0]`, not the whole
    // buffer, so making a status does not clear 128 bytes. There is no
    // destructor, so the type is trivially destructible.
    //
    // Does:    makes a SUCCESS with no code and an empty message.
    // When:    every STATUS begins as this.
    // Expects: nothing.
    // Returns: the status.
    // Frees:   nothing.
    // Fails:   never.
    // Panics:  never.
    _EvStatus() noexcept : kind(StatusKind::SUCCESS), code(0) { message[0] = char8_t{0}; }
};

// The C layout `EvStatus` (EV_status_native.h) is the same block, and the two must never
// diverge: the C writers there fill exactly this.
static_assert(sizeof(_EvStatus) == sizeof(::EvStatus), "_EvStatus and EvStatus are one block");
static_assert(offsetof(_EvStatus, code) == offsetof(::EvStatus, code), "code sits where C puts it");
static_assert(offsetof(_EvStatus, message) == offsetof(::EvStatus, msg), "the message too");
static_assert(_EV_STATUS_MSG_CAP == EV_STATUS_MSG_CAP, "one message capacity");
static_assert(static_cast<int>(_EvStatus::StatusKind::FAILURE) == EV_STATUS_FAILURE
              && static_cast<int>(_EvStatus::StatusKind::PARTIAL_SUCCESS) == EV_STATUS_PARTIAL_SUCCESS,
              "the kind ordinals agree");

// Does:    copies a C string into a status's message, cut to fit.
// When:    a STATUS built with a literal message.
// Expects: s: the status. msg: a NUL-terminated string, or nullptr (an empty message).
// Returns: nothing.
// Frees:   nothing.
// Fails:   never; a long message is cut at 127 bytes.
// Panics:  never.
inline void _ev_status_msg_cstr(_EvStatus& s, const char* msg) {
    int32_t i = 0;
    if (msg) {
        for (; msg[i] != '\0' && i < _EV_STATUS_MSG_CAP - 1; ++i) {
            s.message[i] = static_cast<char8_t>(static_cast<uint8_t>(msg[i]));
        }
    }
    s.message[i] = char8_t{0};
}

// Does:    copies `n` UTF-8 bytes into a status's message, cut to fit.
// When:    a STATUS built with a run-time message.
// Expects: s: the status. bytes: `n` readable bytes. n: the count.
// Returns: nothing.
// Frees:   nothing.
// Fails:   never; a long message is cut at 127 bytes, which may split a character.
// Panics:  never.
inline void _ev_status_msg_bytes(_EvStatus& s, const void* bytes, int64_t n) {
    const char8_t* b = static_cast<const char8_t*>(bytes);
    int64_t m = (n < _EV_STATUS_MSG_CAP - 1) ? n : (_EV_STATUS_MSG_CAP - 1);
    for (int64_t i = 0; i < m; ++i) { s.message[i] = b[i]; }
    s.message[m] = char8_t{0};
}

// A run-time UTF-8 message is the kernel's own byte array, `char8[]`, which is
// the class `NativeArray[char8]`. It is only declared here; it is complete by
// EV_helpers.hpp, where the bodies that take one are.
class _EV_IM5ENVZN11NativeArrayA5char8E;
using _ev_utf8 = _EV_IM5ENVZN11NativeArrayA5char8E;

// The functions that build a STATUS. The compiler turns `SUCCESS`,
// `FAILURE(...)` and `PARTIAL_SUCCESS(...)` into calls to these. There are two
// families:
//   - `const char*`, for a literal message (and for strerror's text);
//   - `_ev_utf8&&` (`char8[]`), for a run-time message, already encoded as
//     UTF-8 by `_utf8_from_string`, or passed through from another status.
// The byte-array forms are defined in EV_helpers.hpp.
//
// Does:    makes a STATUS of the named kind, with the given message and code.
// When:    a method returns SUCCESS, FAILURE(...) or PARTIAL_SUCCESS(...).
// Expects: msg: the message; a C string, or a byte array that is consumed.
//          code: the numeric code, when there is one.
// Returns: the status.
// Frees:   nothing; the byte-array forms take their argument's bytes.
// Fails:   never; a long message is cut at 127 bytes.
// Panics:  never.
// Applies to: _STATUS_SUCCESS, _STATUS_FAILURE, _STATUS_PARTIAL
inline _EvStatus _STATUS_SUCCESS()                       { return _EvStatus(); }
inline _EvStatus _STATUS_FAILURE(const char* msg)        { _EvStatus s; s.kind = _EvStatus::StatusKind::FAILURE; _ev_status_msg_cstr(s, msg); return s; }
inline _EvStatus _STATUS_FAILURE(const char* msg, int32_t code) { _EvStatus s; s.kind = _EvStatus::StatusKind::FAILURE; s.code = code; _ev_status_msg_cstr(s, msg); return s; }
inline _EvStatus _STATUS_FAILURE(_ev_utf8&& msg);                  // defined in EV_helpers.hpp
inline _EvStatus _STATUS_FAILURE(_ev_utf8&& msg, int32_t code);
inline _EvStatus _STATUS_PARTIAL(const char* msg)        { _EvStatus s; s.kind = _EvStatus::StatusKind::PARTIAL_SUCCESS; _ev_status_msg_cstr(s, msg); return s; }
inline _EvStatus _STATUS_PARTIAL(const char* msg, int32_t code) { _EvStatus s; s.kind = _EvStatus::StatusKind::PARTIAL_SUCCESS; s.code = code; _ev_status_msg_cstr(s, msg); return s; }
inline _EvStatus _STATUS_PARTIAL(_ev_utf8&& msg);
inline _EvStatus _STATUS_PARTIAL(_ev_utf8&& msg, int32_t code);

// Declared here; the definition is in the kernel's emitted String header,
// which ENVZN.hpp includes later.
class String;

// The bridges between UTF-8 bytes and a String. They are used where a
// FOREIGN BIND returns a String, where `$!` reads a status's message, where a
// STATUS is built from a run-time String, and at the kernel's error paths
// whose messages are C strings. The bodies are in EV_helpers.hpp, where
// UTFCodec is complete; the transcoding itself is UTFCodec's, in Envzn.
//
// Does:    builds a String from UTF-8 bytes.
// When:    C text or a status's message becoming a String.
// Expects: a byte array, a C string, or a status's NUL-terminated message buffer.
// Returns: the String; empty for no bytes.
// Frees:   nothing; the argument stays the caller's.
// Fails:   never; bytes that are not UTF-8 give the empty String.
// Panics:  out of memory only.
// Applies to: _string_from_utf8
inline _ev_unique<String> _string_from_utf8(const _ev_utf8& bytes);
inline _ev_unique<String> _string_from_utf8(const char* s);
inline _ev_unique<String> _string_from_utf8(const char8_t* s);

// Does:    encodes a String as a UTF-8 byte array.
// When:    a String becoming a STATUS message or other UTF-8 bytes.
// Expects: s: a String, as a handle or as a borrowed pointer.
// Returns: the bytes, with no terminator.
// Frees:   nothing; the caller owns the returned array.
// Fails:   never.
// Panics:  out of memory only.
// Applies to: _utf8_from_string
inline _ev_utf8 _utf8_from_string(const _ev_unique<String>& s);
inline _ev_utf8 _utf8_from_string(const std::unique_ptr<String>& s);
inline _ev_utf8 _utf8_from_string(const String* s);   // for a borrowed String

// NUL-terminated UTF-8, for a String argument that C reads as `const char*`.
// Declared here so that the kernel classes that pass Strings to C (File,
// System, NumberConverter) can call it; the bodies are in EV_helpers.hpp.
//
// Does:    encodes a String as a NUL-terminated UTF-8 byte array.
// When:    a String argument crossing to C.
// Expects: s: a String, as a handle or as a borrowed pointer.
// Returns: the bytes, ending in a 0x00.
// Frees:   nothing; the caller owns the returned array.
// Fails:   never returns for a String that holds U+0000.
// Panics:  EncodingError for a String that holds U+0000; out of memory.
// Applies to: _cstr_from_string
inline _ev_utf8 _cstr_from_string(const _ev_unique<String>& s);
inline _ev_utf8 _cstr_from_string(const std::unique_ptr<String>& s);
inline _ev_utf8 _cstr_from_string(const String* s);   // for a borrowed String

// The trap for the programmer-error tier (ASSERT, ASSERT!, UNREACHABLE!): it
// aborts without unwinding. Declared here so the kernel's emitted class
// headers, which come before EV_helpers.hpp, can call it; the body is there.
//
// Does:    ends the program at once, without unwinding.
// When:    a failed ASSERT or an UNREACHABLE! that was reached.
// Expects: nothing; the caller has already written its report.
// Returns: never.
// Frees:   nothing.
// Fails:   always: it aborts.
// Panics:  never; it aborts.
[[noreturn]] void _ev_assert_abort();
