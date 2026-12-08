// EV_format.hpp — declarations for writing a String to a stream and to standard error.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Three declarations. Each body is in EV_helpers.hpp, where String is a
// complete type. They are declared this early because kernel classes use them
// (an ASSERT's failure report) before that point.
//
// String formatting itself is not here: it is `Formatter` and `String.format`,
// written in Envzn.
//
// This file has no namespace of its own: ENVZN.hpp includes it from inside
// `namespace ENVZN { ... }`.
//
// EVERY FUNCTION'S COMMENT answers seven questions, one tag each, in this order:
// Does, When, Expects, Returns, Frees, Fails, Panics.
#pragma once

// Does:    writes a String to an output stream as UTF-8.
// When:    a failure report that builds its message on a stream.
// Expects: os: the stream. s: a String handle.
// Returns: the stream, for chaining.
// Frees:   nothing.
// Fails:   as the stream fails.
// Panics:  never.
inline std::ostream& operator<<(std::ostream& os, const _ev_unique<String>& s);

// The writers to standard error (fd 2), used by the ASSERT, UNREACHABLE and
// uncaught-error reports.

// Does:    writes a C string to standard error.
// When:    a failure report's fixed text.
// Expects: s: a NUL-terminated string.
// Returns: nothing.
// Frees:   nothing.
// Fails:   silently: a write error is dropped.
// Panics:  never.
inline void _ev_eputs(const char* s);

// Does:    writes a String to standard error as UTF-8.
// When:    a failure report's message.
// Expects: s: a String handle.
// Returns: nothing.
// Frees:   nothing.
// Fails:   silently: a write error is dropped.
// Panics:  never.
inline void _ev_eputs_str(const _ev_unique<String>& s);
