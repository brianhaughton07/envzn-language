/* utfOracle.c — the kernel's own UTF-8 codec (EV_utf_native.c over EV_utf_simd.c) against a
 * strict reference written here.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * UTFCodec.decodeUTF8 / fillUTF8 go through these functions, so every String built from bytes
 * and every String written out does. The suite runs this file twice: as `utf` (the NEON or SSE2
 * front end of the host) and as `utf.scalar` (-DEV_UTF_SIMD_SCALAR, the portable core). What is
 * pinned (docs/specifications-drafted/kernel-utf-codec-design.md §E):
 *   - the WINDOW contract: an offset or count out of range, or a destination too small, is -1;
 *   - decode rejects exactly what Unicode rejects — overlong forms, surrogates, values past
 *     U+10FFFF, truncated sequences, a lone continuation byte — and accepts the rest;
 *   - encode rejects a surrogate or a value past U+10FFFF, never writes past its capacity, and
 *     the length function (and its all-ASCII flag) agrees with the bytes encode writes;
 *   - EXHAUSTIVELY: every scalar value U+0000..U+10FFFF round-trips; every byte class of a
 *     1-4 byte sequence decodes as the reference says;
 *   - every switch point of the fast paths: each character and each invalid pattern at every
 *     offset around the 16-byte block and the 8/4-byte steps, and an ASCII run ending at every
 *     position of a block (including characters that straddle two blocks);
 *   - the script repertoires: ASCII, ISO-8859-1, -15, Windows-1252, the other ISO-8859 Latin
 *     parts, Cyrillic/Greek/Arabic/Hebrew, Chinese, Japanese, Korean, Vietnamese, emoji — every
 *     value, random strings at four ASCII ratios, real-language samples;
 *   - every corrupted byte and every truncation of corpus strings; long mixed buffers;
 *   - 1,000,000 random short byte strings.
 * Where a case can reach a vector path, input and output are heap blocks of exactly the size in
 * play, so the sanitizer builds see any read or write past them.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "EV_utf_native.h"
#include "EV_utf_simd.h"
#include "ev_oracle.h"

/* The reference: a strict decoder (RFC 3629 / Unicode table 3-7). -1 on invalid. */
static int64_t ref_decode(const uint8_t *s, size_t n, uint32_t *out) {
    size_t i = 0;
    int64_t k = 0;
    while (i < n) {
        uint8_t b = s[i];
        uint32_t c;
        size_t len;
        if (b < 0x80) { c = b; len = 1; }
        else if (b >= 0xC2 && b <= 0xDF) { c = b & 0x1F; len = 2; }
        else if (b >= 0xE0 && b <= 0xEF) { c = b & 0x0F; len = 3; }
        else if (b >= 0xF0 && b <= 0xF4) { c = b & 0x07; len = 4; }
        else return -1;
        if (i + len > n) return -1;
        for (size_t j = 1; j < len; ++j) {
            if ((s[i + j] & 0xC0) != 0x80) return -1;
            c = (c << 6) | (s[i + j] & 0x3F);
        }
        if ((len == 3 && c < 0x800) || (len == 4 && (c < 0x10000 || c > 0x10FFFF))) return -1;
        if (c >= 0xD800 && c <= 0xDFFF) return -1;
        out[k++] = c;
        i += len;
    }
    return k;
}

static size_t ref_encode1(uint32_t c, uint8_t *o) {
    if (c < 0x80) { o[0] = (uint8_t)c; return 1; }
    if (c < 0x800) { o[0] = (uint8_t)(0xC0 | (c >> 6)); o[1] = (uint8_t)(0x80 | (c & 0x3F)); return 2; }
    if (c < 0x10000) {
        o[0] = (uint8_t)(0xE0 | (c >> 12)); o[1] = (uint8_t)(0x80 | ((c >> 6) & 0x3F));
        o[2] = (uint8_t)(0x80 | (c & 0x3F)); return 3;
    }
    o[0] = (uint8_t)(0xF0 | (c >> 18)); o[1] = (uint8_t)(0x80 | ((c >> 12) & 0x3F));
    o[2] = (uint8_t)(0x80 | ((c >> 6) & 0x3F)); o[3] = (uint8_t)(0x80 | (c & 0x3F)); return 4;
}

static void decode_case(const char *name, const uint8_t *s, size_t n) {
    uint32_t got[64], want[64];
    int64_t w = ref_decode(s, n, want);
    ssize_t g = ev_utf8_to_utf32(s, n, 0, (int64_t)n, (ev_utf_char32_t *)got, 64);
    EV_CHECK(g == w, "decode %s: %zd, reference %lld", name, g, (long long)w);
    EV_CHECK(g < 0 || memcmp(got, want, (size_t)g * 4) == 0, "decode %s: code points differ", name);
}

static uint64_t xs = 0x9E3779B97F4A7C15ull;
static uint64_t next(void) { xs ^= xs << 13; xs ^= xs >> 7; xs ^= xs << 17; return xs; }

/* ════ The design's test matrix (kernel-utf-codec-design.md §E) ═══════════════════════
 * Every buffer below is compared with ref_decode / ref_encode1. Where a case can reach a
 * vector path, source and destination are heap blocks of EXACTLY the size in play, so
 * ASan sees any read or write past them. */

#define EV_CAP 8192
static uint32_t cp_buf[EV_CAP];
static uint8_t byte_buf[EV_CAP * 4];

/* Count a disagreement in a family: report the first five, count the rest. */
#define EV_TALLY(ok, bad, ...) do { if (!(ok)) { if ((bad)++ < 5) { EV_CHECK(0, __VA_ARGS__); } } } while (0)

/* The UTF-8 length of one value, counted as the codec counts non-scalars. */
static size_t ref_len1(uint32_t c) { return c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : 4; }

/* Decode s[0, n) through the window layer, from and into exact-size heap blocks. */
static int decode_agrees(const uint8_t *s, size_t n) {
    uint8_t *src = (uint8_t *)malloc(n ? n : 1);
    uint32_t *d = (uint32_t *)malloc((n ? n : 1) * sizeof *d);
    if (n) { memcpy(src, s, n); }
    int64_t w = ref_decode(src, n, cp_buf);
    ssize_t g = ev_utf8_to_utf32(src, n, 0, (int64_t)n, (ev_utf_char32_t *)d, n);
    int ok = g == w && (g <= 0 || memcmp(d, cp_buf, (size_t)g * 4) == 0);
    free(d);
    free(src);
    return ok;
}

/* The same without the heap: for the millions of tiny strings of the class sweep. */
static int decode_agrees_fast(const uint8_t *s, size_t n) {
    static uint32_t d[8];
    int64_t w = ref_decode(s, n, cp_buf);
    ssize_t g = ev_utf8_to_utf32(s, n, 0, (int64_t)n, (ev_utf_char32_t *)d, 8);
    return g == w && (g <= 0 || memcmp(d, cp_buf, (size_t)g * 4) == 0);
}

/* Encode cps[0, n) and compare bytes, length and the all-ASCII flag with the reference;
   when every value is a scalar, decode the bytes back to the same values. */
static int roundtrip_agrees(const uint32_t *cps, size_t n) {
    size_t wn = 0, len = 0;
    int scalars = 1, ascii = 1;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t c = cps[i];
        len += ref_len1(c);
        if (c >= 0x80) { ascii = 0; }
        if ((c >= 0xD800 && c <= 0xDFFF) || c > 0x10FFFF) { scalars = 0; }
        else { wn += ref_encode1(c, byte_buf + wn); }
    }
    uint32_t *src = (uint32_t *)malloc((n ? n : 1) * sizeof *src);
    if (n) { memcpy(src, cps, n * sizeof *src); }
    int ok = 1, flag = -1;
    ok &= ev_utf8_length_from_utf32((const ev_utf_char32_t *)src, n, 0, (int64_t)n) == (int64_t)len;
    ok &= ev_utf_simd_utf8_length_ascii(src, n, &flag) == (int64_t)len && flag == ascii;
    uint8_t *out = (uint8_t *)malloc(len ? len : 1);
    ssize_t e = ev_utf32_to_utf8((const ev_utf_char32_t *)src, n, 0, (int64_t)n, out, len);
    if (!scalars) {
        ok &= e == -1;
    } else {
        ok &= e == (ssize_t)wn && (wn == 0 || memcmp(out, byte_buf, wn) == 0);
        if (ascii) {
            ok &= ev_utf_simd_narrow_ascii(src, n, out, len) == (int64_t)n && (wn == 0 || memcmp(out, byte_buf, wn) == 0);
        }
        uint32_t *back = (uint32_t *)malloc((wn ? wn : 1) * sizeof *back);
        ok &= ev_utf8_to_utf32(out, wn, 0, (int64_t)wn, (ev_utf_char32_t *)back, wn) == (ssize_t)n &&
              (n == 0 || memcmp(back, src, n * sizeof *src) == 0);
        free(back);
    }
    free(out);
    free(src);
    return ok;
}

/* ── the repertoires (§E.5): code-point ranges, plus real-language samples ── */
typedef struct { uint32_t lo, hi; } ev_range;
typedef struct {
    const char *name;
    const ev_range *ranges;
    size_t nranges;
    const char *const *samples;
    size_t nsamples;
} ev_repertoire;

#define EV_N(a) (sizeof (a) / sizeof (a)[0])

static const ev_range R_ASCII[] = {{0x00, 0x7F}};
static const ev_range R_LATIN1[] = {{0x00, 0xFF}};
/* ISO-8859-15: Latin-1 with A4 A6 A8 B4 B8 BC BD BE replaced by these eight. */
static const ev_range R_LATIN9[] = {{0x00, 0xA3}, {0xA5, 0xA5}, {0xA7, 0xA7}, {0xA9, 0xB3}, {0xB5, 0xB7},
    {0xB9, 0xBB}, {0xBF, 0xFF}, {0x20AC, 0x20AC}, {0x160, 0x161}, {0x17D, 0x17E}, {0x152, 0x153}, {0x178, 0x178}};
/* Windows-1252: Latin-1 with the 27 characters of its 80..9F slots. */
static const ev_range R_CP1252[] = {{0x00, 0x7F}, {0xA0, 0xFF}, {0x20AC, 0x20AC}, {0x201A, 0x201A},
    {0x192, 0x192}, {0x201E, 0x201E}, {0x2026, 0x2026}, {0x2020, 0x2021}, {0x2C6, 0x2C6}, {0x2030, 0x2030},
    {0x160, 0x160}, {0x2039, 0x2039}, {0x152, 0x152}, {0x17D, 0x17D}, {0x2018, 0x2019}, {0x201C, 0x201D},
    {0x2022, 0x2022}, {0x2013, 0x2014}, {0x2DC, 0x2DC}, {0x2122, 0x2122}, {0x161, 0x161}, {0x203A, 0x203A},
    {0x153, 0x153}, {0x17E, 0x17E}, {0x178, 0x178}};
/* ISO-8859-2/-3/-4/-9/-10/-13/-14/-16 (Latin-2..Latin-10): the union of their repertoires by
   Unicode block — Latin Extended-A, the spacing accents, Romanian comma-below letters, the
   8859-14 Celtic dotted letters, and the quotes 8859-13/-16 carry. A superset is the point. */
static const ev_range R_LATIN_EU[] = {{0xA0, 0xFF}, {0x100, 0x17F}, {0x218, 0x21B}, {0x2C7, 0x2C7},
    {0x2D8, 0x2DD}, {0x2018, 0x201E}, {0x1E02, 0x1E03}, {0x1E0A, 0x1E0B}, {0x1E1E, 0x1E1F}, {0x1E40, 0x1E41},
    {0x1E56, 0x1E57}, {0x1E60, 0x1E61}, {0x1E6A, 0x1E6B}, {0x1E80, 0x1E85}, {0x1EF2, 0x1EF3}, {0x20AC, 0x20AC}};
/* ISO-8859-5/-7/-6/-8: Cyrillic, Greek, Arabic, Hebrew (all 2-byte UTF-8 but the marks). */
static const ev_range R_NONLATIN[] = {{0x400, 0x45F}, {0x2116, 0x2116}, {0x370, 0x3FF}, {0x600, 0x6FF},
    {0x5D0, 0x5EA}, {0x200E, 0x200F}, {0x2017, 0x2017}};
/* Chinese (GB2312/GBK/GB18030): Unified, Ext A, Ext B (4-byte UTF-8), punctuation, fullwidth. */
static const ev_range R_ZH[] = {{0x4E00, 0x9FFF}, {0x3400, 0x4DBF}, {0x20000, 0x2A6DF}, {0x3000, 0x303F},
    {0xFF00, 0xFFEF}};
/* Japanese (Shift-JIS/EUC-JP): kana, halfwidth katakana, kanji. */
static const ev_range R_JA[] = {{0x3040, 0x309F}, {0x30A0, 0x30FF}, {0xFF61, 0xFF9F}, {0x4E00, 0x9FFF}};
/* Korean (EUC-KR / KS X 1001): Hangul syllables and Jamo. */
static const ev_range R_KO[] = {{0xAC00, 0xD7A3}, {0x1100, 0x11FF}, {0x3130, 0x318F}};
/* Vietnamese (Windows-1258/VISCII): precomposed letters, the five combining tone marks, the dong. */
static const ev_range R_VI[] = {{0xC0, 0x1B0}, {0x1EA0, 0x1EF9}, {0x300, 0x303}, {0x309, 0x309},
    {0x323, 0x323}, {0x20AB, 0x20AB}};
/* Emoji and the pieces of emoji sequences: ZWJ, VS-16, skin tones, flags, keycap, tags. */
static const ev_range R_EMOJI[] = {{0x1F300, 0x1FAFF}, {0x2600, 0x27BF}, {0x200D, 0x200D}, {0xFE0F, 0xFE0F},
    {0x1F3FB, 0x1F3FF}, {0x1F1E6, 0x1F1FF}, {0x20E3, 0x20E3}, {0xE0020, 0xE007F}};

static const char *const S_ASCII[] = {"hello, world", "{\"key\": [1, 2, 3]}"};
static const char *const S_LATIN1[] = {"Größe", "façade", "¿Señor?", "naïve café"};
static const char *const S_LATIN9[] = {"Œuvre — 20 €", "Šárka, Žofie, œil, Ÿ"};
static const char *const S_CP1252[] = {"“quoted” – dash…", "‘single’ • 50‰ ™"};
static const char *const S_LATIN_EU[] = {"Zażółć gęślą jaźń", "Příliš žluťoučký kůň", "İstanbul ğış",
    "Ŵales ŷ ẁ", "Știință și țară", "Ģirts Ķēniņš", "Þórður Ægir"};
static const char *const S_NONLATIN[] = {"Привет, мир", "Ελληνικά", "مرحبا بالعالم", "שלום עולם"};
static const char *const S_ZH[] = {"汉字", "漢字", "𠀀𪚥", "中文，标点。"};
static const char *const S_JA[] = {"日本語のテキスト", "ｶﾀｶﾅ", "ひらがなカタカナ"};
static const char *const S_KO[] = {"한국어", "안녕하세요 세계"};
static const char *const S_VI[] = {"Tiếng Việt", "Tie\xCC\x82\xCC\x81ng Vie\xCC\xA3\xCC\x82t", "Đồng ₫"};
static const char *const S_EMOJI[] = {"👨‍👩‍👧‍👦", "🇺🇸", "#️⃣", "👍🏽",
    "\xF0\x9F\x8F\xB4\xF3\xA0\x81\xA7\xF3\xA0\x81\xA2\xF3\xA0\x81\xA5\xF3\xA0\x81\xAE\xF3\xA0\x81\xA7\xF3\xA0\x81\xBF",
    "ok 🙂 ok 😀😃😄"};

#define EV_REP(nm, r, s) {nm, r, EV_N(r), s, EV_N(s)}
static const ev_repertoire REPS[] = {
    EV_REP("ASCII", R_ASCII, S_ASCII),
    EV_REP("ISO-8859-1", R_LATIN1, S_LATIN1),
    EV_REP("ISO-8859-15", R_LATIN9, S_LATIN9),
    EV_REP("Windows-1252", R_CP1252, S_CP1252),
    EV_REP("ISO-8859 Latin-2..10", R_LATIN_EU, S_LATIN_EU),
    EV_REP("ISO-8859 Cyrillic/Greek/Arabic/Hebrew", R_NONLATIN, S_NONLATIN),
    EV_REP("Chinese", R_ZH, S_ZH),
    EV_REP("Japanese", R_JA, S_JA),
    EV_REP("Korean", R_KO, S_KO),
    EV_REP("Vietnamese", R_VI, S_VI),
    EV_REP("Emoji", R_EMOJI, S_EMOJI),
};

/* A random value from a repertoire: a range uniformly, then a value in it. */
static uint32_t rep_pick(const ev_repertoire *r) {
    const ev_range *g = &r->ranges[next() % r->nranges];
    return g->lo + (uint32_t)(next() % (uint64_t)(g->hi - g->lo + 1));
}

/* A random string of n values: ASCII with probability ascii_pct, else from the repertoire. */
static void rep_string(const ev_repertoire *r, uint32_t *out, size_t n, unsigned ascii_pct) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = (next() % 100) < ascii_pct ? (uint32_t)(0x20 + next() % 0x5F) : rep_pick(r);
    }
}

/* UTF-8 of values the reference accepts; returns the byte count. */
static size_t ref_encode(const uint32_t *cps, size_t n, uint8_t *o) {
    size_t w = 0;
    for (size_t i = 0; i < n; ++i) { w += ref_encode1(cps[i], o + w); }
    return w;
}

/* The sample characters the boundary sweeps embed: valid, then invalid. */
static const struct { const char *b; size_t n; } PIECES[] = {
    {"A", 1}, {"\xC3\xA9", 2}, {"\xE2\x82\xAC", 3}, {"\xF0\x9F\x98\x80", 4}, {"\xED\x9F\xBF", 3},
    {"\xEE\x80\x80", 3}, {"\xF4\x8F\xBF\xBF", 4}, {"\xC2\x80", 2},
    {"\xC0\xAF", 2}, {"\xED\xA0\x80", 3}, {"\xF4\x90\x80\x80", 4}, {"\xE2\x82", 2}, {"\x80", 1},
    {"\xFF", 1}, {"\xF0\x9F\x98", 3}, {"\xE0\x9F\xBF", 3}, {"\xF0\x8F\xBF\xBF", 4},
};

static void run_matrix(void) {
    /* ── 3: class-exhaustive decode ─────────────────────────────────────── */
    {
        /* Bytes 3 and 4 are only ever tested for "is it 80..BF", so representatives stand in
           for the 64 continuation bytes there; byte 2 keeps all 64, since its range depends
           on the lead. The non-continuation classes cover every other path. */
        static const uint8_t noncont[] = {0x00, 0x41, 0x7F, 0xC0, 0xC2, 0xE0, 0xED, 0xF0, 0xF5, 0xFF};
        static const uint8_t contrep[] = {0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF};
        uint8_t second[64 + EV_N(noncont)], later[EV_N(contrep) + EV_N(noncont)];
        size_t ns = 0, nl = 0;
        for (unsigned b = 0x80; b <= 0xBF; ++b) { second[ns++] = (uint8_t)b; }
        for (size_t i = 0; i < EV_N(noncont); ++i) { second[ns++] = noncont[i]; later[nl++] = noncont[i]; }
        for (size_t i = 0; i < EV_N(contrep); ++i) { later[nl++] = contrep[i]; }
        long bad = 0, total = 0;
        uint8_t s[4];
        for (unsigned lead = 0; lead < 256; ++lead) {
            s[0] = (uint8_t)lead;
            EV_TALLY(decode_agrees_fast(s, 1), bad, "class sweep: %02X", lead);
            ++total;
            for (size_t a = 0; a < ns; ++a) {
                s[1] = second[a];
                EV_TALLY(decode_agrees_fast(s, 2), bad, "class sweep: %02X %02X", s[0], s[1]);
                ++total;
                for (size_t b = 0; b < nl; ++b) {
                    s[2] = later[b];
                    EV_TALLY(decode_agrees_fast(s, 3), bad, "class sweep: %02X %02X %02X", s[0], s[1], s[2]);
                    ++total;
                    for (size_t c = 0; c < nl; ++c) {
                        s[3] = later[c];
                        EV_TALLY(decode_agrees_fast(s, 4), bad, "class sweep: %02X %02X %02X %02X", s[0], s[1], s[2], s[3]);
                        ++total;
                    }
                }
            }
        }
        EV_CHECK(bad == 0, "%ld of %ld class-sweep strings disagree with the reference", bad, total);
    }

    /* ── 4: block-boundary sweep ─────────────────────────────────────────── */
    {
        /* each piece at every offset 0..31, with padding after of every length 0..48, the
           padding ASCII or cut from a cycle of 1-4 byte characters (cut anywhere: a cut
           character is just more input the reference rules on) */
        static const uint8_t cycle[] = "a\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80z";
        const size_t cyc = sizeof cycle - 1;
        long bad = 0;
        uint8_t buf[128];
        for (size_t p = 0; p < EV_N(PIECES); ++p) {
            for (int mixed = 0; mixed < 2; ++mixed) {
                for (size_t pre = 0; pre < 32; ++pre) {
                    for (size_t post = 0; post <= 48; ++post) {
                        size_t n = 0;
                        for (size_t i = 0; i < pre; ++i) { buf[n++] = mixed ? cycle[i % cyc] : (uint8_t)('a' + i % 26); }
                        memcpy(buf + n, PIECES[p].b, PIECES[p].n);
                        n += PIECES[p].n;
                        for (size_t i = 0; i < post; ++i) { buf[n++] = mixed ? cycle[(i + 3) % cyc] : (uint8_t)('A' + i % 26); }
                        EV_TALLY(decode_agrees(buf, n), bad, "boundary sweep: piece %zu, pre %zu, post %zu, mixed %d", p, pre, post, mixed);
                    }
                }
            }
        }
        EV_CHECK(bad == 0, "%ld boundary-sweep buffers disagree with the reference", bad);
    }

    /* ── 4b: short-window sweep (lengths 0..40, every 16/8/4/1 step boundary) ── */
    {
        static const uint32_t odd[] = {0xE9, 0x20AC, 0x1F600, 0x7FF, 0x800, 0xFFFF, 0x10000, 0x10FFFF,
                                        0xD800, 0xDFFF, 0x110000, 0xFFFFFFFF};
        long bad = 0;
        uint8_t buf[64];
        uint32_t cps[64];
        for (size_t n = 0; n <= 40; ++n) {
            for (size_t i = 0; i < n; ++i) { buf[i] = (uint8_t)('a' + i % 26); cps[i] = buf[i]; }
            EV_TALLY(decode_agrees(buf, n), bad, "short sweep: ASCII length %zu", n);
            EV_TALLY(roundtrip_agrees(cps, n), bad, "short sweep: ASCII encode length %zu", n);
            for (size_t at = 0; at < n; ++at) {
                for (size_t p = 1; p < EV_N(PIECES); ++p) {
                    if (at + PIECES[p].n > n) { continue; }
                    uint8_t b2[64];
                    memcpy(b2, buf, n);
                    memcpy(b2 + at, PIECES[p].b, PIECES[p].n);
                    EV_TALLY(decode_agrees(b2, n), bad, "short sweep: length %zu, piece %zu at %zu", n, p, at);
                }
                for (size_t v = 0; v < EV_N(odd); ++v) {
                    uint32_t c2[64];
                    memcpy(c2, cps, n * sizeof *c2);
                    c2[at] = odd[v];
                    EV_TALLY(roundtrip_agrees(c2, n), bad, "short sweep: encode length %zu, %X at %zu", n, odd[v], at);
                }
            }
        }
        EV_CHECK(bad == 0, "%ld short-window cases disagree with the reference", bad);
    }

    /* ── 4c: first-non-ASCII sweep ───────────────────────────────────────── */
    {
        long bad = 0;
        uint8_t buf[96];
        /* an ASCII run of every length 0..31 (one block or into the second), then each piece,
           then ASCII to 48 bytes: a 3- or 4-byte piece at 13..15 or 29..31 straddles a block */
        for (size_t k = 0; k < 32; ++k) {
            for (size_t p = 0; p < EV_N(PIECES); ++p) {
                size_t n = 0;
                for (size_t i = 0; i < k; ++i) { buf[n++] = (uint8_t)('0' + i % 10); }
                memcpy(buf + n, PIECES[p].b, PIECES[p].n);
                n += PIECES[p].n;
                while (n < 48) { buf[n++] = 'x'; }
                EV_TALLY(decode_agrees(buf, n), bad, "first-non-ASCII: run %zu, piece %zu", k, p);
            }
        }
        /* two and three non-ASCII characters in one block, at every pair of positions */
        for (size_t a = 0; a < 16; ++a) {
            for (size_t b = a + 2; b < 16; ++b) {
                memset(buf, 'q', 32);
                memcpy(buf + a, "\xC3\xA9", 2);
                if (b + 3 <= 32) { memcpy(buf + b, "\xE2\x82\xAC", 3); }
                EV_TALLY(decode_agrees(buf, 32), bad, "first-non-ASCII: pair %zu, %zu", a, b);
                if (b + 6 <= 32) {
                    memcpy(buf + b + 3, "\xF0\x9F\x98\x80", 4);
                    EV_TALLY(decode_agrees(buf, 32), bad, "first-non-ASCII: triple %zu, %zu", a, b);
                }
            }
        }
        /* The classifier, through decode, on every 16-bit pattern: a set bit is a lone 80, so
           the block is valid only when the pattern is zero. A missed high bit would be widened
           as U+0080 and accepted: caught here. (A spurious bit only costs speed: the validator
           decodes the ASCII byte the same.) */
        for (uint32_t m = 0; m < 0x10000; ++m) {
            for (size_t i = 0; i < 16; ++i) { buf[i] = (m >> i) & 1 ? 0x80 : (uint8_t)('A' + i); }
            EV_TALLY(decode_agrees(buf, 16), bad, "classifier: pattern %04X", m);
        }
        EV_CHECK(bad == 0, "%ld first-non-ASCII cases disagree with the reference", bad);
    }

    /* ── 5: repertoire corpora ───────────────────────────────────────────── */
    {
        static const unsigned ratios[] = {0, 50, 90, 99};
        static uint32_t cps[EV_CAP];
        for (size_t r = 0; r < EV_N(REPS); ++r) {
            const ev_repertoire *rep = &REPS[r];
            long bad = 0;
            /* (a) every value of the repertoire, in order, 2048 at a time */
            size_t n = 0;
            for (size_t g = 0; g < rep->nranges; ++g) {
                for (uint32_t c = rep->ranges[g].lo;; ++c) {
                    cps[n++] = c;
                    if (n == 2048) {
                        EV_TALLY(roundtrip_agrees(cps, n), bad, "%s: in-order chunk ending U+%04X", rep->name, c);
                        n = 0;
                    }
                    if (c == rep->ranges[g].hi) { break; }
                }
            }
            EV_TALLY(roundtrip_agrees(cps, n), bad, "%s: last in-order chunk", rep->name);
            /* (b) random strings at four ASCII ratios */
            for (size_t q = 0; q < EV_N(ratios); ++q) {
                for (int t = 0; t < 2500; ++t) {
                    const size_t len = 1 + (size_t)(next() % 128);
                    rep_string(rep, cps, len, ratios[q]);
                    EV_TALLY(roundtrip_agrees(cps, len), bad, "%s: random string %d at %u%% ASCII", rep->name, t, ratios[q]);
                    const size_t bn = ref_encode(cps, len, byte_buf);
                    EV_TALLY(decode_agrees(byte_buf, bn), bad, "%s: random bytes %d at %u%% ASCII", rep->name, t, ratios[q]);
                }
            }
            /* (c) the real-language samples: valid UTF-8 that decodes and round-trips */
            for (size_t i = 0; i < rep->nsamples; ++i) {
                const uint8_t *s = (const uint8_t *)rep->samples[i];
                const size_t sn = strlen(rep->samples[i]);
                const int64_t w = ref_decode(s, sn, cps);
                EV_CHECK(w > 0, "%s sample %zu is not valid UTF-8 (a typo in this file)", rep->name, i);
                EV_TALLY(decode_agrees(s, sn), bad, "%s: sample %zu", rep->name, i);
                if (w > 0) { EV_TALLY(roundtrip_agrees(cps, (size_t)w), bad, "%s: sample %zu round trip", rep->name, i); }
            }
            EV_CHECK(bad == 0, "%s: %ld corpus cases disagree with the reference", rep->name, bad);
        }
    }

    /* ── 6: corruption sweep ─────────────────────────────────────────────── */
    {
        static const uint8_t subs[] = {0x80, 0xC0, 0xF5, 0xFF};
        long bad = 0;
        uint32_t cps[64];
        uint8_t clean[256], dirty[256];
        for (size_t r = 0; r < EV_N(REPS); ++r) {
            for (int t = 0; t < 100; ++t) {
                /* a string of at most 64 bytes */
                size_t n = 0, bn = 0;
                for (;;) {
                    const uint32_t c = (next() % 100) < 50 ? (uint32_t)('a' + next() % 26) : rep_pick(&REPS[r]);
                    if (bn + ref_len1(c) > 64) { break; }
                    cps[n++] = c;
                    bn += ref_len1(c);
                }
                ref_encode(cps, n, clean);
                for (size_t at = 0; at < bn; ++at) {
                    for (size_t v = 0; v < EV_N(subs); ++v) {
                        memcpy(dirty, clean, bn);
                        dirty[at] = subs[v];
                        EV_TALLY(decode_agrees(dirty, bn), bad, "corruption: %s %d, %02X at %zu", REPS[r].name, t, subs[v], at);
                    }
                }
                for (size_t cut = 0; cut <= bn; ++cut) {
                    EV_TALLY(decode_agrees(clean, cut), bad, "truncation: %s %d at %zu", REPS[r].name, t, cut);
                }
            }
        }
        EV_CHECK(bad == 0, "%ld corrupted or truncated strings disagree with the reference", bad);
    }

    /* ── 7: long random buffers of mixed corpus text, with and without one error ── */
    {
        long bad = 0;
        static uint32_t cps[2048];
        static uint8_t bytes[8192];
        for (int t = 0; t < 2000; ++t) {
            size_t n = 0, bn = 0;
            const size_t target = 256 + (size_t)(next() % (4096 - 256 + 1));
            for (;;) {
                const uint32_t c = (next() % 100) < 60 ? (uint32_t)(0x20 + next() % 0x5F)
                                                       : rep_pick(&REPS[next() % EV_N(REPS)]);
                if (bn + ref_len1(c) > target || n == EV_N(cps)) { break; }
                cps[n++] = c;
                bn += ref_len1(c);
            }
            ref_encode(cps, n, bytes);
            EV_TALLY(roundtrip_agrees(cps, n), bad, "long buffer %d (%zu values)", t, n);
            EV_TALLY(decode_agrees(bytes, bn), bad, "long buffer %d (%zu bytes)", t, bn);
            if (bn > 0) {
                bytes[next() % bn] = (uint8_t)(0x80 | (next() & 0x7F));
                EV_TALLY(decode_agrees(bytes, bn), bad, "long buffer %d with one error", t);
            }
        }
        EV_CHECK(bad == 0, "%ld long buffers disagree with the reference", bad);
    }

    /* ── 8: encode refusals, and nothing written past dstcap ─────────────── */
    {
        static const uint32_t refused[] = {0xD800, 0xDFFF, 0x110000, 0xFFFFFFFF};
        long bad = 0;
        uint32_t cps[40];
        for (int mixed = 0; mixed < 2; ++mixed) {
            for (size_t i = 0; i < 40; ++i) { cps[i] = mixed && i % 3 == 0 ? 0x20AC : (uint32_t)('a' + i % 26); }
            for (size_t at = 0; at < 32; ++at) {
                for (size_t v = 0; v < EV_N(refused); ++v) {
                    uint32_t c2[40];
                    memcpy(c2, cps, sizeof c2);
                    c2[at] = refused[v];
                    uint8_t out[200];
                    EV_TALLY(ev_utf32_to_utf8((const ev_utf_char32_t *)c2, 40, 0, 40, out, sizeof out) == -1, bad,
                             "encode accepted %X at %zu (mixed %d)", refused[v], at, mixed);
                }
            }
            /* dstcap one byte short of the exact size: refused, and the guard bytes intact */
            for (size_t n = 1; n <= 40; ++n) {
                size_t len = 0;
                for (size_t i = 0; i < n; ++i) { len += ref_len1(cps[i]); }
                uint8_t out[200];
                memset(out, 0xAA, sizeof out);
                const ssize_t e = ev_utf32_to_utf8((const ev_utf_char32_t *)cps, n, 0, (int64_t)n, out, len - 1);
                int intact = 1;
                for (size_t i = len - 1; i < sizeof out; ++i) { intact &= out[i] == 0xAA; }
                EV_TALLY(e == -1 && intact, bad, "encode %zu values into %zu bytes: %zd, guard %s", n, len - 1, e, intact ? "intact" : "WRITTEN");
            }
        }
        EV_CHECK(bad == 0, "%ld encode refusal cases failed", bad);
    }

    /* ── the engine's own contracts, called directly (§I.4) ──────────────── */
    {
        uint32_t d[32];
        const uint8_t s[] = "abcdefghijklmnopqrstuvwxyz";
        EV_CHECK(ev_utf_simd_decode(s, 0, NULL, 0) == 0, "engine decode n = 0");
        EV_CHECK(ev_utf_simd_decode(s, 26, d, 25) == -1, "engine decode dstcap < n");
        EV_CHECK(ev_utf_simd_decode(s, 26, d, 26) == 26 && d[25] == 'z', "engine decode dstcap = n");
        EV_CHECK(ev_utf_simd_decode(NULL, 3, d, 32) == -1, "engine decode NULL src");
        const uint32_t c[] = {'a', 0xE9, 0x20AC, 0x1F600, 0xD800, 0x110000};
        uint8_t o[32];
        EV_CHECK(ev_utf_simd_encode(c, 4, o, 10) == 10, "engine encode exact");
        EV_CHECK(ev_utf_simd_encode(c, 4, o, 9) == -1, "engine encode one short");
        EV_CHECK(ev_utf_simd_encode(c, 5, o, 32) == -1, "engine encode surrogate");
        EV_CHECK(ev_utf_simd_encode(c + 5, 1, o, 32) == -1, "engine encode past U+10FFFF");
        EV_CHECK(ev_utf_simd_encode(c, 0, NULL, 0) == 0, "engine encode n = 0");
        EV_CHECK(ev_utf_simd_encode(NULL, 1, o, 32) == -1, "engine encode NULL src");
        EV_CHECK(ev_utf_simd_utf8_length(c, 6) == 1 + 2 + 3 + 4 + 3 + 4, "engine length counts non-scalars by range");
        EV_CHECK(ev_utf_simd_utf8_length(NULL, 0) == 0, "engine length n = 0");
        int flag = -1;
        EV_CHECK(ev_utf_simd_utf8_length_ascii(c, 1, &flag) == 1 && flag == 1, "engine length_ascii: ASCII");
        EV_CHECK(ev_utf_simd_utf8_length_ascii(c, 2, &flag) == 3 && flag == 0, "engine length_ascii: not ASCII");
        EV_CHECK(ev_utf_simd_utf8_length_ascii(c, 0, &flag) == 0 && flag == 1, "engine length_ascii: n = 0");
        uint32_t a[24];
        for (size_t i = 0; i < 24; ++i) { a[i] = (uint32_t)('A' + i); }
        EV_CHECK(ev_utf_simd_narrow_ascii(a, 24, o, 24) == 24 && o[23] == 'X', "engine narrow exact");
        EV_CHECK(ev_utf_simd_narrow_ascii(a, 24, o, 23) == -1, "engine narrow dstcap < n");
        long bad = 0;
        for (size_t at = 0; at < 24; ++at) {
            uint32_t b[24];
            memcpy(b, a, sizeof b);
            b[at] = 0x80;
            EV_TALLY(ev_utf_simd_narrow_ascii(b, 24, o, 24) == -1, bad, "engine narrow accepted 0x80 at %zu", at);
        }
        /* a refusal in the scalar tail after the 8-value blocks, too */
        for (size_t n = 9; n <= 15; ++n) {
            for (size_t at = 8; at < n; ++at) {
                uint32_t b[16];
                memcpy(b, a, sizeof b);
                b[at] = 0x7FF;
                EV_TALLY(ev_utf_simd_narrow_ascii(b, n, o, n) == -1, bad, "engine narrow accepted 0x7FF in the tail (%zu of %zu)", at, n);
            }
        }
        EV_CHECK(bad == 0, "%ld narrow refusals failed", bad);
    }
}

int main(void) {
    /* ── valid, each length class ─────────────────────────────────────── */
    decode_case("empty", (const uint8_t *)"", 0);
    decode_case("ascii", (const uint8_t *)"hello", 5);
    decode_case("2-byte", (const uint8_t *)"\xC3\xA9", 2);
    decode_case("3-byte", (const uint8_t *)"\xE2\x82\xAC", 3);
    decode_case("4-byte", (const uint8_t *)"\xF0\x9F\x98\x80", 4);
    decode_case("max", (const uint8_t *)"\xF4\x8F\xBF\xBF", 4);
    decode_case("nul", (const uint8_t *)"a\0b", 3);
    /* ── invalid: every class Unicode rejects ─────────────────────────── */
    decode_case("lone-continuation", (const uint8_t *)"\x80", 1);
    decode_case("overlong-2", (const uint8_t *)"\xC0\xAF", 2);
    decode_case("overlong-2b", (const uint8_t *)"\xC1\xBF", 2);
    decode_case("overlong-3", (const uint8_t *)"\xE0\x80\xAF", 3);
    decode_case("overlong-4", (const uint8_t *)"\xF0\x80\x80\xAF", 4);
    decode_case("surrogate-lo", (const uint8_t *)"\xED\xA0\x80", 3);
    decode_case("surrogate-hi", (const uint8_t *)"\xED\xBF\xBF", 3);
    decode_case("past-10ffff", (const uint8_t *)"\xF4\x90\x80\x80", 4);
    decode_case("f5", (const uint8_t *)"\xF5\x80\x80\x80", 4);
    decode_case("ff", (const uint8_t *)"\xFF", 1);
    decode_case("truncated-3", (const uint8_t *)"\xE2\x82", 2);
    decode_case("truncated-4", (const uint8_t *)"\xF0\x9F\x98", 3);
    decode_case("bad-continuation", (const uint8_t *)"\xE2\x28\xA1", 3);

    /* ── the window contract ──────────────────────────────────────────── */
    {
        const uint8_t s[] = "abcdef";
        ev_utf_char32_t d[8];
        EV_CHECK(ev_utf8_to_utf32(s, 6, 2, 3, d, 8) == 3 && d[0] == 'c' && d[2] == 'e', "decode window [2,5)");
        EV_CHECK(ev_utf8_to_utf32(s, 6, 0, 0, d, 8) == 0, "decode n = 0");
        EV_CHECK(ev_utf8_to_utf32(s, 6, 6, 0, d, 8) == 0, "decode off = len, n = 0");
        EV_CHECK(ev_utf8_to_utf32(s, 6, -1, 2, d, 8) == -1, "decode off < 0");
        EV_CHECK(ev_utf8_to_utf32(s, 6, 0, -1, d, 8) == -1, "decode n < 0");
        EV_CHECK(ev_utf8_to_utf32(s, 6, 7, 0, d, 8) == -1, "decode off > len");
        EV_CHECK(ev_utf8_to_utf32(s, 6, 4, 3, d, 8) == -1, "decode off + n > len");
        EV_CHECK(ev_utf8_to_utf32(s, 6, 0, 6, d, 5) == -1, "decode dst smaller than n");
        EV_CHECK(ev_utf8_to_utf32(s, 6, INT64_MAX, 1, d, 8) == -1, "decode off = INT64_MAX");
        EV_CHECK(ev_utf8_to_utf32(s, 6, 1, INT64_MAX, d, 8) == -1, "decode n = INT64_MAX");
        /* a window that splits a multi-byte character is invalid UTF-8 inside it */
        const uint8_t e[] = "x\xE2\x82\xACy";
        EV_CHECK(ev_utf8_to_utf32(e, 5, 0, 3, d, 8) == -1, "decode window cutting a character");
        EV_CHECK(ev_utf8_to_utf32(e, 5, 1, 3, d, 8) == 1 && d[0] == 0x20AC, "decode window holding it");
    }
    {
        const ev_utf_char32_t c[] = {'a', 0xE9, 0x20AC, 0x1F600};
        uint8_t o[16];
        EV_CHECK(ev_utf8_length_from_utf32(c, 4, 0, 4) == 10, "length of a+e+euro+emoji is 10");
        EV_CHECK(ev_utf8_length_from_utf32(c, 4, 1, 2) == 5, "length of a window");
        EV_CHECK(ev_utf8_length_from_utf32(c, 4, -1, 1) == -1, "length off < 0");
        EV_CHECK(ev_utf8_length_from_utf32(c, 4, 3, 2) == -1, "length off + n > len");
        EV_CHECK(ev_utf32_to_utf8(c, 4, 0, 4, o, 16) == 10, "encode all four");
        EV_CHECK(ev_utf32_to_utf8(c, 4, 0, 4, o, 9) == -1, "encode into too small a dst");
        EV_CHECK(ev_utf32_to_utf8(c, 4, 2, 1, o, 16) == 3 && o[0] == 0xE2, "encode a window");
        EV_CHECK(ev_utf32_to_utf8(c, 4, 0, 0, o, 16) == 0, "encode n = 0");
        EV_CHECK(ev_utf32_to_utf8(c, 4, 0, -1, o, 16) == -1, "encode n < 0");
        const ev_utf_char32_t sur[] = {'a', 0xD800};
        const ev_utf_char32_t big[] = {0x110000};
        EV_CHECK(ev_utf32_to_utf8(sur, 2, 0, 2, o, 16) == -1, "encode rejects a surrogate");
        EV_CHECK(ev_utf32_to_utf8(big, 1, 0, 1, o, 16) == -1, "encode rejects past U+10FFFF");
    }

    /* ── exhaustive: every scalar value round-trips ───────────────────── */
    {
        long bad = 0;
        for (uint32_t c = 0; c <= 0x10FFFF; ++c) {
            if (c >= 0xD800 && c <= 0xDFFF) continue;
            ev_utf_char32_t in = c, back[4] = {0, 0, 0, 0};   /* dst must hold n BYTES' worth of units */
            uint8_t o[4], want[4];
            size_t wn = ref_encode1(c, want);
            ssize_t n = ev_utf32_to_utf8(&in, 1, 0, 1, o, 4);
            if (n != (ssize_t)wn || memcmp(o, want, wn) != 0 ||
                ev_utf8_length_from_utf32(&in, 1, 0, 1) != (int64_t)wn ||
                ev_utf8_to_utf32(o, wn, 0, (int64_t)wn, back, 4) != 1 || back[0] != c) {
                if (bad++ < 5) { EV_CHECK(0, "scalar U+%04X does not round-trip", c); }
            }
        }
        EV_CHECK(bad == 0, "%ld of 1,112,064 scalar values fail to round-trip", bad);
    }
    /* ── 1,000,000 random byte strings, biased toward the lead and continuation ranges ── */
    {
        long bad = 0;
        uint8_t s[24];
        uint32_t got[24], want[24];
        for (int t = 0; t < 1000000; ++t) {
            size_t n = (size_t)(next() % 24);
            for (size_t i = 0; i < n; ++i) {
                uint64_t r = next();
                s[i] = (r & 3) == 0 ? (uint8_t)(0x80 | (r >> 8 & 0x3F))
                     : (r & 3) == 1 ? (uint8_t)(0xC0 + (r >> 8) % 0x40)
                                    : (uint8_t)(r >> 8);
            }
            int64_t w = ref_decode(s, n, want);
            ssize_t g = ev_utf8_to_utf32(s, n, 0, (int64_t)n, (ev_utf_char32_t *)got, 24);
            if (g != w || (g > 0 && memcmp(got, want, (size_t)g * 4) != 0)) {
                if (bad++ < 5) { EV_CHECK(0, "random string %d: %zd, reference %lld", t, g, (long long)w); }
            }
        }
        EV_CHECK(bad == 0, "%ld of 1,000,000 random strings disagree with the reference", bad);
    }
    run_matrix();
    return ev_oracle_finish("utfOracle");
}
