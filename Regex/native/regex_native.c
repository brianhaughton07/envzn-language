// regex_native.c — see regex_native.h for why each function exists.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
#include "regex_native.h"

#include <string.h>

pcre2_code_8* ev_regex_compile(const uint8_t* pattern, size_t length, uint32_t options) {
    int errorCode = 0;
    PCRE2_SIZE offset = 0;
    return pcre2_compile_8(pattern, length, options, &errorCode, &offset, NULL);
}

int32_t ev_regex_compileError(const uint8_t* pattern, size_t length, uint32_t options,
                              void* buffer, size_t capacity, size_t* errorOffset) {
    int errorCode = 0;
    PCRE2_SIZE offset = 0;
    pcre2_code_8* code = pcre2_compile_8(pattern, length, options, &errorCode, &offset, NULL);
    *errorOffset = offset;
    if (code != NULL) {
        pcre2_code_free_8(code);
        return 0;
    }
    int written = pcre2_get_error_message_8(errorCode, (PCRE2_UCHAR8*)buffer, capacity);
    return (written < 0) ? 0 : written;
}

int64_t ev_regex_ovector(pcre2_match_data_8* matchData, int32_t index) {
    PCRE2_SIZE value = pcre2_get_ovector_pointer_8(matchData)[index];
    return (value == PCRE2_UNSET) ? -1 : (int64_t)value;
}

uint32_t ev_regex_info(const pcre2_code_8* code, uint32_t what) {
    uint32_t value = 0;
    return (pcre2_pattern_info_8(code, what, &value) == 0) ? value : 0;
}

int32_t ev_regex_nameAt(const pcre2_code_8* code, uint32_t index,
                        void* buffer, size_t capacity) {
    uint32_t count = 0;
    uint32_t entrySize = 0;
    PCRE2_SPTR8 table = NULL;
    pcre2_pattern_info_8(code, PCRE2_INFO_NAMECOUNT, &count);
    if (index >= count) return -1;
    pcre2_pattern_info_8(code, PCRE2_INFO_NAMEENTRYSIZE, &entrySize);
    pcre2_pattern_info_8(code, PCRE2_INFO_NAMETABLE, &table);
    // Each entry: a 2-byte group number, then the NUL-terminated name.
    const char* name = (const char*)(table + (size_t)index * entrySize + 2);
    size_t length = strlen(name);
    if (length > capacity) length = capacity;
    memcpy(buffer, name, length);
    return (int32_t)length;
}
