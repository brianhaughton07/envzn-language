// typed_arrays.h — a native array of each element type, read and written by C.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// gh #412 and the C signature catalog (I.N (h.vii)). libc has no array parameter
// typed for most Envzn element types, so this C file gives each one a pair:
// `ta_last_<t>` reads `a[count - 1]` through `const T *`, and `ta_fill_<t>` writes
// `value` into `a[0 .. count)` through `T *` (bound under LOAD). The catalog
// compares each prototype with its FOREIGN BIND exactly, so these are the positive
// cases for the pointer rule. Approved by Brian, 2026-10-20.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

// `char16_t` is a C++ keyword and, in C, a <uchar.h> typedef that macOS does not
// ship; both are the unsigned 16-bit code unit a `char16[]` element is.
#ifdef __cplusplus
typedef char16_t ta_char16_t;
#else
typedef uint_least16_t ta_char16_t;
#endif

#ifdef __cplusplus
extern "C" {
#endif

int8_t      ta_last_int8(const int8_t *a, size_t count);
void        ta_fill_int8(int8_t *a, size_t count, int8_t value);
int16_t     ta_last_int16(const int16_t *a, size_t count);
void        ta_fill_int16(int16_t *a, size_t count, int16_t value);
int32_t     ta_last_int32(const int32_t *a, size_t count);
void        ta_fill_int32(int32_t *a, size_t count, int32_t value);
int64_t     ta_last_int64(const int64_t *a, size_t count);
void        ta_fill_int64(int64_t *a, size_t count, int64_t value);
uint8_t     ta_last_uint8(const uint8_t *a, size_t count);
void        ta_fill_uint8(uint8_t *a, size_t count, uint8_t value);
uint16_t    ta_last_uint16(const uint16_t *a, size_t count);
void        ta_fill_uint16(uint16_t *a, size_t count, uint16_t value);
uint32_t    ta_last_uint32(const uint32_t *a, size_t count);
void        ta_fill_uint32(uint32_t *a, size_t count, uint32_t value);
uint64_t    ta_last_uint64(const uint64_t *a, size_t count);
void        ta_fill_uint64(uint64_t *a, size_t count, uint64_t value);
float       ta_last_float32(const float *a, size_t count);
void        ta_fill_float32(float *a, size_t count, float value);
double      ta_last_float64(const double *a, size_t count);
void        ta_fill_float64(double *a, size_t count, double value);
uint16_t    ta_last_char16(const ta_char16_t *a, size_t count);
void        ta_fill_char16(ta_char16_t *a, size_t count, uint16_t value);

// The positive elements of `a[0 .. count)`, or -1 with errno = EINVAL when count
// is 0: an array through a SETS_ERRNO binding.
int32_t     ta_count_positive_int32(const int32_t *a, size_t count);
// `a[0]`, with a signed count: a negative count is refused before C runs.
uint32_t    ta_first_uint32(const uint32_t *a, ssize_t count);

#ifdef __cplusplus
}
#endif
