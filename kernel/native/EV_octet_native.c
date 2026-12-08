/* EV_octet_native.c — the one external definition of each EV_octet_native.h function
 * (C99 6.7.4: an `extern` declaration in exactly one translation unit).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 */
#include "EV_octet_native.h"

/* The contracts are in EV_octet_native.h. */
extern int ev_octet_add_i8(uint8_t octet, int8_t n, uint8_t *out);
extern int ev_octet_sub_i8(uint8_t octet, int8_t n, uint8_t *out);
extern int ev_octet_rsub_i8(int8_t n, uint8_t octet, uint8_t *out);
extern int ev_octet_from_i8(int8_t v, uint8_t *out);
extern int ev_octet_add_u8(uint8_t octet, uint8_t n, uint8_t *out);
extern int ev_octet_sub_u8(uint8_t octet, uint8_t n, uint8_t *out);
extern int ev_octet_rsub_u8(uint8_t n, uint8_t octet, uint8_t *out);
extern int ev_octet_from_u8(uint8_t v, uint8_t *out);
extern int ev_octet_add_i16(uint8_t octet, int16_t n, uint8_t *out);
extern int ev_octet_sub_i16(uint8_t octet, int16_t n, uint8_t *out);
extern int ev_octet_rsub_i16(int16_t n, uint8_t octet, uint8_t *out);
extern int ev_octet_from_i16(int16_t v, uint8_t *out);
extern int ev_octet_add_u16(uint8_t octet, uint16_t n, uint8_t *out);
extern int ev_octet_sub_u16(uint8_t octet, uint16_t n, uint8_t *out);
extern int ev_octet_rsub_u16(uint16_t n, uint8_t octet, uint8_t *out);
extern int ev_octet_from_u16(uint16_t v, uint8_t *out);
extern int ev_octet_add_i32(uint8_t octet, int32_t n, uint8_t *out);
extern int ev_octet_sub_i32(uint8_t octet, int32_t n, uint8_t *out);
extern int ev_octet_rsub_i32(int32_t n, uint8_t octet, uint8_t *out);
extern int ev_octet_from_i32(int32_t v, uint8_t *out);
extern int ev_octet_add_u32(uint8_t octet, uint32_t n, uint8_t *out);
extern int ev_octet_sub_u32(uint8_t octet, uint32_t n, uint8_t *out);
extern int ev_octet_rsub_u32(uint32_t n, uint8_t octet, uint8_t *out);
extern int ev_octet_from_u32(uint32_t v, uint8_t *out);
extern int ev_octet_add_i64(uint8_t octet, int64_t n, uint8_t *out);
extern int ev_octet_sub_i64(uint8_t octet, int64_t n, uint8_t *out);
extern int ev_octet_rsub_i64(int64_t n, uint8_t octet, uint8_t *out);
extern int ev_octet_from_i64(int64_t v, uint8_t *out);
extern int ev_octet_add_u64(uint8_t octet, uint64_t n, uint8_t *out);
extern int ev_octet_sub_u64(uint8_t octet, uint64_t n, uint8_t *out);
extern int ev_octet_rsub_u64(uint64_t n, uint8_t octet, uint8_t *out);
extern int ev_octet_from_u64(uint64_t v, uint8_t *out);
extern int ev_octet_add_i128(uint8_t octet, __int128 n, uint8_t *out);
extern int ev_octet_sub_i128(uint8_t octet, __int128 n, uint8_t *out);
extern int ev_octet_rsub_i128(__int128 n, uint8_t octet, uint8_t *out);
extern int ev_octet_from_i128(__int128 v, uint8_t *out);
extern int ev_octet_add_u128(uint8_t octet, unsigned __int128 n, uint8_t *out);
extern int ev_octet_sub_u128(uint8_t octet, unsigned __int128 n, uint8_t *out);
extern int ev_octet_rsub_u128(unsigned __int128 n, uint8_t octet, uint8_t *out);
extern int ev_octet_from_u128(unsigned __int128 v, uint8_t *out);
