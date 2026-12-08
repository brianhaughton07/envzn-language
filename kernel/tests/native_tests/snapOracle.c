/* snapOracle.c — the SNAPSHOT line formatters (EV_snap.c).
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Each case redirects fd 2 into a temporary file, calls one formatter, restores fd 2 and compares
 * the bytes written. Pinned: the header, plain, count and empty lines; every integer width's
 * extremes (INT64_MIN/MAX, UINT64_MAX, the 128-bit limits, zero); floats 0.1, -0.0, ±inf, NaN, a
 * subnormal and 1e20 at `%.17g`; true/false; code points U+0000, U+00E9, U+FFFF, U+10FFFF; text
 * quoted and bare, empty, and non-ASCII (UTF-8 bytes pass through unchanged); all three NumberKind
 * tags at their extremes and an unknown tag; a complex with a negative imaginary part.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "EV_snap.h"
#include "EV_cstructs.h"
#include "ev_oracle.h"

static FILE *tmp;
static int saved;

static void begin(void)
{
    tmp = tmpfile();
    if (tmp == NULL) exit(2);
    saved = dup(2);
    dup2(fileno(tmp), 2);
}

static char out[1024];

static const char *end(void)
{
    dup2(saved, 2);
    close(saved);
    rewind(tmp);
    size_t n = fread(out, 1, sizeof out - 1, tmp);
    out[n] = '\0';
    fclose(tmp);
    return out;
}

#define SAYS(call, want, what)                                                       \
    do {                                                                             \
        begin();                                                                     \
        call;                                                                        \
        const char *_got = end();                                                    \
        EV_CHECK(strcmp(_got, (want)) == 0, "%s: got \"%s\"", (what), _got);         \
    } while (0)

static _EV_ENVZN_NumStore ns_i(int64_t v) { _EV_ENVZN_NumStore s; s.i = v; return s; }
static _EV_ENVZN_NumStore ns_u(uint64_t v) { _EV_ENVZN_NumStore s; s.u = v; return s; }
static _EV_ENVZN_NumStore ns_f(double v) { _EV_ENVZN_NumStore s; s.f = v; return s; }

int main(void)
{
    SAYS(ev_snap_header("app.ev:12"), "SNAPSHOT at app.ev:12\n", "header");
    SAYS(ev_snap_header("app.ev:12 in LABEL outer > inner"),
         "SNAPSHOT at app.ev:12 in LABEL outer > inner\n", "header with labels");
    SAYS(ev_snap_line("  xs@int32[]"), "  xs@int32[]\n", "a plain line");
    SAYS(ev_snap_count("  names@Array[String]", 3, "items"), "  names@Array[String] (3 items)\n", "count");
    SAYS(ev_snap_count("  m@Dictionary[String,int32]", 0, "pairs"),
         "  m@Dictionary[String,int32] (0 pairs)\n", "zero count");

    SAYS(ev_snap_i64("  ", "int64", "a", INT64_MIN), "  int64 a = -9223372036854775808\n", "INT64_MIN");
    SAYS(ev_snap_i64("  ", "int64", "a", INT64_MAX), "  int64 a = 9223372036854775807\n", "INT64_MAX");
    SAYS(ev_snap_i64("  ", "int8", "b", -128), "  int8 b = -128\n", "a widened int8");
    SAYS(ev_snap_u64("  ", "uint64", "c", UINT64_MAX), "  uint64 c = 18446744073709551615\n", "UINT64_MAX");
    SAYS(ev_snap_u64("    ", "byte", "d", 0), "    byte d = 0\n", "zero, deeper pad");

    unsigned __int128 u128max = ~(unsigned __int128)0;
    __int128 i128max = (__int128)(u128max >> 1), i128min = -i128max - 1;
    SAYS(ev_snap_u128("  ", "uint128", "e", u128max),
         "  uint128 e = 340282366920938463463374607431768211455\n", "UINT128_MAX");
    SAYS(ev_snap_i128("  ", "int128", "f", i128min),
         "  int128 f = -170141183460469231731687303715884105728\n", "INT128_MIN");
    SAYS(ev_snap_i128("  ", "int128", "f", i128max),
         "  int128 f = 170141183460469231731687303715884105727\n", "INT128_MAX");
    SAYS(ev_snap_i128("  ", "int128", "f", 0), "  int128 f = 0\n", "int128 zero");

    SAYS(ev_snap_f64("  ", "float64", "g", 0.1), "  float64 g = 0.10000000000000001\n", "0.1 round-trips");
    SAYS(ev_snap_f64("  ", "float64", "g", -0.0), "  float64 g = -0\n", "negative zero");
    SAYS(ev_snap_f64("  ", "float64", "g", INFINITY), "  float64 g = inf\n", "inf");
    SAYS(ev_snap_f64("  ", "float64", "g", -INFINITY), "  float64 g = -inf\n", "-inf");
    SAYS(ev_snap_f64("  ", "float64", "g", NAN), "  float64 g = nan\n", "nan");
    SAYS(ev_snap_f64("  ", "float64", "g", 4.9406564584124654e-324), "  float64 g = 4.9406564584124654e-324\n",
         "the smallest subnormal");
    SAYS(ev_snap_f64("  ", "float32", "h", 1e20), "  float32 h = 1e+20\n", "1e20");

    SAYS(ev_snap_bool("  ", "boolean", "ok", true), "  boolean ok = true\n", "true");
    SAYS(ev_snap_bool("  ", "boolean", "ok", false), "  boolean ok = false\n", "false");

    SAYS(ev_snap_cp("  ", "char32", "c", 0), "  char32 c = U+0000\n", "U+0000");
    SAYS(ev_snap_cp("  ", "char8", "c", 0xE9), "  char8 c = U+00E9\n", "U+00E9");
    SAYS(ev_snap_cp("  ", "char16", "c", 0xFFFF), "  char16 c = U+FFFF\n", "U+FFFF");
    SAYS(ev_snap_cp("  ", "char32", "c", 0x10FFFF), "  char32 c = U+10FFFF\n", "U+10FFFF");

    SAYS(ev_snap_text("  ", "String", "s", "hello", true), "  String s = \"hello\"\n", "quoted text");
    SAYS(ev_snap_text("  ", "String", "s", "", true), "  String s = \"\"\n", "empty text");
    SAYS(ev_snap_text("  ", "String", "s", "caf\xc3\xa9 \xe2\x9c\x93", true),
         "  String s = \"caf\xc3\xa9 \xe2\x9c\x93\"\n", "non-ASCII text passes through");
    SAYS(ev_snap_text("  ", "decimal128", "d", "-12.340", false), "  decimal128 d = -12.340\n", "bare text");

    _EV_ENVZN_NumStore s;
    s = ns_i(INT64_MIN);
    SAYS(ev_snap_number("  ", "number", "n", _EV_ENVZN_NumberKind_INTEGER, &s),
         "  number n = -9223372036854775808\n", "number INTEGER");
    s = ns_u(UINT64_MAX);
    SAYS(ev_snap_number("  ", "number", "n", _EV_ENVZN_NumberKind_UNSIGNED, &s),
         "  number n = 18446744073709551615\n", "number UNSIGNED");
    s = ns_f(-2.5);
    SAYS(ev_snap_number("  ", "number", "n", _EV_ENVZN_NumberKind_FLOAT, &s), "  number n = -2.5\n",
         "number FLOAT");
    s = ns_i(7);
    SAYS(ev_snap_number("  ", "number", "n", 99, &s), "  number n = <number tag 99>\n",
         "an unknown tag is shown, not guessed");
    _EV_ENVZN_NumStore re = ns_i(1), im = ns_f(-2.25);
    SAYS(ev_snap_complex("  ", "complex", "z", _EV_ENVZN_NumberKind_INTEGER, &re,
                         _EV_ENVZN_NumberKind_FLOAT, &im),
         "  complex z = 1 + -2.25im\n", "complex with a negative imaginary part");

    /* The values themselves are enums.ev's (emitted into EV_cstructs.h); restating them here would
       be a second definition. Only that the three tags are distinct is the formatter's concern. */
    EV_CHECK(_EV_ENVZN_NumberKind_INTEGER != _EV_ENVZN_NumberKind_FLOAT
                 && _EV_ENVZN_NumberKind_FLOAT != _EV_ENVZN_NumberKind_UNSIGNED
                 && _EV_ENVZN_NumberKind_INTEGER != _EV_ENVZN_NumberKind_UNSIGNED,
             "NumberKind's three C values are distinct");
    EV_CHECK(sizeof(_EV_ENVZN_NumStore) == 8, "NumStore is 8 bytes, as the C++ union");
    return ev_oracle_finish("snapOracle");
}
