/* EV_numeric_native.c — the one external definition of each EV_numeric_native.h
 * function (C99 6.7.4: an `extern` declaration in exactly one translation unit
 * turns the header's inline definition into the exported symbol).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 */
#include "EV_numeric_native.h"

/* The contracts are in EV_numeric_native.h. */
#define EV_NUMERIC_EXTERN(sfx, T)                       \
    extern int ev_ipow_##sfx(T base, T exp, T *out);    \
    extern int ev_factorial_##sfx(T n, T *out);

EV_NUMERIC_EXTERN(i8, int8_t)
EV_NUMERIC_EXTERN(i16, int16_t)
EV_NUMERIC_EXTERN(i32, int32_t)
EV_NUMERIC_EXTERN(i64, int64_t)
EV_NUMERIC_EXTERN(i128, __int128)
EV_NUMERIC_EXTERN(u8, uint8_t)
EV_NUMERIC_EXTERN(u16, uint16_t)
EV_NUMERIC_EXTERN(u32, uint32_t)
EV_NUMERIC_EXTERN(u64, uint64_t)
EV_NUMERIC_EXTERN(u128, unsigned __int128)
