// typed_arrays.c — the C side of typed_arrays.h.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Each pair is the same two loops over a different element type, so one macro
// states them once. A count of 0 reads nothing and returns 0.
#include <errno.h>

#include "typed_arrays.h"

#define TA_PAIR(name, T, R)                                          \
    R ta_last_##name(const T *a, size_t count) {                     \
        return count == 0 ? (R)0 : (R)a[count - 1];                  \
    }                                                                \
    void ta_fill_##name(T *a, size_t count, R value) {               \
        for (size_t i = 0; i < count; i++) a[i] = (T)value;          \
    }

TA_PAIR(int8, int8_t, int8_t)
TA_PAIR(int16, int16_t, int16_t)
TA_PAIR(int32, int32_t, int32_t)
TA_PAIR(int64, int64_t, int64_t)
TA_PAIR(uint8, uint8_t, uint8_t)
TA_PAIR(uint16, uint16_t, uint16_t)
TA_PAIR(uint32, uint32_t, uint32_t)
TA_PAIR(uint64, uint64_t, uint64_t)
TA_PAIR(float32, float, float)
TA_PAIR(float64, double, double)
TA_PAIR(char16, ta_char16_t, uint16_t)

int32_t ta_count_positive_int32(const int32_t *a, size_t count) {
    if (count == 0) {
        errno = EINVAL;
        return -1;
    }
    int32_t positives = 0;
    for (size_t i = 0; i < count; i++) positives += a[i] > 0;
    return positives;
}

uint32_t ta_first_uint32(const uint32_t *a, ssize_t count) {
    return count > 0 ? a[0] : 0;
}
