// regex_native.h — the five PCRE2 calls Regex cannot bind directly (C, not C++).
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Regex.ev binds the rest of the PCRE2 API itself (match, match data, pattern
// copy/free, name lookup). Each function here exists for exactly one compiler
// limit, named beside it; when that limit is fixed, the function goes and the
// call binds PCRE2 directly. Every function is stateless and reentrant.
//
// This header is also the module's `foreign.headers` entry, so it pins the
// PCRE2 code-unit width before <pcre2.h> for the generated C++ as well.
#ifndef REGEX_NATIVE_H
#define REGEX_NATIVE_H

#ifndef PCRE2_CODE_UNIT_WIDTH
#define PCRE2_CODE_UNIT_WIDTH 8
#endif
#include <pcre2.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// pcre2_compile_8 reports its error through int* and size_t*; a LOAD on a
// pointer-returning binding does not compile (gh #385). So compile returns the
// pattern (NULL on error) and takes no out-parameters ...
pcre2_code_8* ev_regex_compile(const uint8_t* pattern, size_t length, uint32_t options);

// ... and, only when it returned NULL, this compiles again to describe why:
// PCRE2's message into `buffer` and the failing byte offset into *errorOffset.
// pcre2_get_error_message_8 takes unsigned char*, where LOAD binary[] passes
// void* (gh #385). Shaped like read(): returns the length written.
int32_t  ev_regex_compileError(const uint8_t* pattern, size_t length, uint32_t options,
                               void* buffer, size_t capacity, size_t* errorOffset);

// The ovector is a size_t* that Envzn cannot index. An unset group is -1.
int64_t  ev_regex_ovector(pcre2_match_data_8* matchData, int32_t index);

// pcre2_pattern_info_8 writes through void* (gh #385).
uint32_t ev_regex_info(const pcre2_code_8* code, uint32_t what);

// Name `index` of the pattern's name table, which sits behind a pointer Envzn
// cannot read. Shaped like read(): returns the length written, -1 past the end.
int32_t  ev_regex_nameAt(const pcre2_code_8* code, uint32_t index,
                         void* buffer, size_t capacity);

#ifdef __cplusplus
}
#endif

#endif
