/*
Copyright (c) 2026 Lean FRO. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
#pragma once
#include <cstring>
#include <new>
#include <cstdint>
#if defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#endif
#include "util/alloc.h"

namespace lean {

static constexpr size_t FLAT_MMAP_THRESHOLD = 32768;

inline void * flat_alloc_zeroed(size_t bytes) {
#if defined(__linux__) || defined(__APPLE__)
    if (bytes > FLAT_MMAP_THRESHOLD) {
        void * p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED)
            throw std::bad_alloc();
        return p;
    }
#endif
    lean::allocator<uint8_t> alloc;
    uint8_t * p = alloc.allocate(bytes);
    std::memset(p, 0, bytes);
    return p;
}

inline void flat_free(void * p, size_t bytes) {
    if (!p) return;
#if defined(__linux__) || defined(__APPLE__)
    if (bytes > FLAT_MMAP_THRESHOLD) {
        munmap(p, bytes);
        return;
    }
#endif
    lean::allocator<uint8_t> alloc;
    alloc.deallocate(static_cast<uint8_t *>(p), bytes);
}

inline size_t flat_double_capacity(size_t cap, size_t slot_bytes) {
    if (cap > SIZE_MAX / slot_bytes / 2)
        throw std::bad_alloc();
    return 2 * cap;
}
}
