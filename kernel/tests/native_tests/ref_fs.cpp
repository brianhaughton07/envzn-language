// ref_fs.cpp — the REF side of fsOracle: today's EV_path_native.hpp (std::filesystem)
// behind the C names of EV_fs_native.h.
//
// The Data Science Group, LLC (c) 2026
// Designed and Authored by Brian Haughton
// SPDX-License-Identifier: MIT
//
// Links the staged kernel (needs lib,build).
#include "ENVZN.hpp"
#include "EV_fs_native.h"
#include "EV_path_native.hpp"      /* the C++ reference: ENVZN.hpp no longer includes it (483ac3e3b) */

extern "C" int32_t ev_fs_exists(const char* p) { return ev_path_exists(p); }
extern "C" int32_t ev_fs_is_directory(const char* p) { return ev_path_is_directory(p); }
extern "C" int32_t ev_fs_is_regular_file(const char* p) { return ev_path_is_regular_file(p); }
extern "C" const char* ev_fs_canonical(const char* p) { return ev_path_canonical(p); }
extern "C" int64_t ev_fs_mtime_ns(const char* p) { return ev_path_mtime_ns(p); }
extern "C" int32_t ev_fs_remove_all(const char* p) { return ev_path_remove_all(p); }
extern "C" bool ev_env_is_set(const char* n) { return ev_env_has(n); }
