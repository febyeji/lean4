/*
Copyright (c) 2026 Lean FRO. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
*/
#pragma once
#include "util/flat_table.h"
#include "kernel/environment.h"

namespace lean {
inline size_t flat_mix_u32(uint32_t h, unsigned shift) {
    uint64_t x = h;
    x ^= x >> 16;
    x *= 11400714819323198485ULL;
    return static_cast<size_t>(x >> shift);
}

inline size_t flat_mix_u64(uint64_t h, unsigned shift) {
    h ^= h >> 33;
    h *= 11400714819323198485ULL;
    return static_cast<size_t>(h >> shift);
}

inline uint8_t flat_tag_u32(uint32_t h) {
    uint8_t t = static_cast<uint8_t>(h >> 24);
    return t ? t : 1;
}

inline bool flat_expr_eq_slow(lean_object * k, expr const & e) {
    expr const & kr = TO_REF(expr, k);
    if (get_data(kr) != get_data(e))
        return false;
    if (kr.kind() != e.kind())
        return false;
    return is_equal(kr, e);
}

// Compact 17B/slot open-addressed map: [kv[cap] (16B) | ctrl[cap] (1B)], 75% max load.
class flat_expr_expr_map {
    struct kv {
        lean_object * m_key;
        lean_object * m_val;
    };
    uint8_t * m_buf = nullptr;
    size_t    m_cap = 0;
    size_t    m_size = 0;
    unsigned  m_shift = 0;

    static constexpr size_t bytes_for(size_t cap) { return cap * (sizeof(kv) + 1); }
    static kv * kvs_of(uint8_t * buf) { return reinterpret_cast<kv *>(buf); }
    static uint8_t * ctrl_of(uint8_t * buf, size_t cap) { return buf + cap * sizeof(kv); }

    void grow() {
        if (m_cap == 0) {
            uint8_t * new_buf = static_cast<uint8_t *>(flat_alloc_zeroed(bytes_for(16)));
            m_buf = new_buf;
            m_cap = 16;
            m_shift = 60;
            return;
        }
        uint8_t * old_buf = m_buf;
        size_t old_cap = m_cap;
        size_t new_cap = flat_double_capacity(old_cap, bytes_for(1));
        unsigned new_shift = m_shift - 1;
        uint8_t * new_buf = static_cast<uint8_t *>(flat_alloc_zeroed(bytes_for(new_cap)));
        kv * old_kvs = kvs_of(old_buf);
        uint8_t * old_ctrl = ctrl_of(old_buf, old_cap);
        kv * new_kvs = kvs_of(new_buf);
        uint8_t * new_ctrl = ctrl_of(new_buf, new_cap);
        size_t mask = new_cap - 1;

        for (size_t j = 0; j < old_cap; ++j) {
            if (uint8_t c = old_ctrl[j]) {
                uint32_t h = hash(TO_REF(expr, old_kvs[j].m_key));
                size_t i = flat_mix_u32(h, new_shift);
                while (new_ctrl[i])
                    i = (i + 1) & mask;
                new_ctrl[i] = c;
                new_kvs[i] = old_kvs[j];
            }
        }
        m_buf = new_buf;
        m_cap = new_cap;
        m_shift = new_shift;
        flat_free(old_buf, bytes_for(old_cap));
    }

public:
    flat_expr_expr_map() = default;
    flat_expr_expr_map(flat_expr_expr_map const &) = delete;
    flat_expr_expr_map & operator=(flat_expr_expr_map const &) = delete;

    ~flat_expr_expr_map() {
        if (m_buf) {
            kv * kvs = kvs_of(m_buf);
            uint8_t * ctrl = ctrl_of(m_buf, m_cap);
            for (size_t i = 0; i < m_cap; ++i) {
                if (ctrl[i]) {
                    lean_dec(kvs[i].m_key);
                    lean_dec(kvs[i].m_val);
                }
            }
            flat_free(m_buf, bytes_for(m_cap));
        }
    }

    lean_object * find_raw(expr const & e) const {
        if (m_cap == 0)
            return nullptr;
        uint32_t h = hash(e);
        uint8_t tag = flat_tag_u32(h);
        kv * kvs = kvs_of(m_buf);
        uint8_t * ctrl = ctrl_of(m_buf, m_cap);
        size_t mask = m_cap - 1;
        size_t i = flat_mix_u32(h, m_shift);
        while (uint8_t c = ctrl[i]) {
            if (c == tag) {
                lean_object * k = kvs[i].m_key;
                if (k == e.raw() || flat_expr_eq_slow(k, e))
                    return kvs[i].m_val;
            }
            i = (i + 1) & mask;
        }
        return nullptr;
    }

    void insert(expr const & e, expr const & v) {
        if (m_cap == 0 || m_size >= m_cap - m_cap / 4)
            grow();
        uint32_t h = hash(e);
        uint8_t tag = flat_tag_u32(h);
        kv * kvs = kvs_of(m_buf);
        uint8_t * ctrl = ctrl_of(m_buf, m_cap);
        size_t mask = m_cap - 1;
        size_t i = flat_mix_u32(h, m_shift);
        while (uint8_t c = ctrl[i]) {
            if (c == tag) {
                lean_object * k = kvs[i].m_key;
                if (k == e.raw() || flat_expr_eq_slow(k, e))
                    return;
            }
            i = (i + 1) & mask;
        }
        ctrl[i] = tag;
        kvs[i] = kv{e.to_obj_arg(), v.to_obj_arg()};
        m_size++;
    }
};

// Compact 17B/slot open-addressed pair set: [pairs[cap] (16B) | ctrl[cap] (1B)], 75% max load.
class flat_expr_pair_set {
    struct pair_kv {
        lean_object * m_first;
        lean_object * m_second;
    };
    uint8_t * m_buf = nullptr;
    size_t    m_cap = 0;
    size_t    m_size = 0;
    unsigned  m_shift = 0;

    static constexpr size_t bytes_for(size_t cap) { return cap * (sizeof(pair_kv) + 1); }
    static pair_kv * pairs_of(uint8_t * buf) { return reinterpret_cast<pair_kv *>(buf); }
    static uint8_t * ctrl_of(uint8_t * buf, size_t cap) { return buf + cap * sizeof(pair_kv); }

    static uint32_t pair_hash(expr const & a, expr const & b) {
        return static_cast<uint32_t>(hash(hash(a), hash(b)));
    }

    static bool pair_eq(pair_kv const & p, expr const & a, expr const & b) {
        if (p.m_first != a.raw() && !flat_expr_eq_slow(p.m_first, a))
            return false;
        if (p.m_second != b.raw() && !flat_expr_eq_slow(p.m_second, b))
            return false;
        return true;
    }

    void grow() {
        if (m_cap == 0) {
            uint8_t * new_buf = static_cast<uint8_t *>(flat_alloc_zeroed(bytes_for(16)));
            m_buf = new_buf;
            m_cap = 16;
            m_shift = 60;
            return;
        }
        uint8_t * old_buf = m_buf;
        size_t old_cap = m_cap;
        size_t new_cap = flat_double_capacity(old_cap, bytes_for(1));
        unsigned new_shift = m_shift - 1;
        uint8_t * new_buf = static_cast<uint8_t *>(flat_alloc_zeroed(bytes_for(new_cap)));
        pair_kv * old_pairs = pairs_of(old_buf);
        uint8_t * old_ctrl = ctrl_of(old_buf, old_cap);
        pair_kv * new_pairs = pairs_of(new_buf);
        uint8_t * new_ctrl = ctrl_of(new_buf, new_cap);
        size_t mask = new_cap - 1;

        for (size_t j = 0; j < old_cap; ++j) {
            if (uint8_t c = old_ctrl[j]) {
                uint32_t h = pair_hash(TO_REF(expr, old_pairs[j].m_first), TO_REF(expr, old_pairs[j].m_second));
                size_t i = flat_mix_u32(h, new_shift);
                while (new_ctrl[i])
                    i = (i + 1) & mask;
                new_ctrl[i] = c;
                new_pairs[i] = old_pairs[j];
            }
        }
        m_buf = new_buf;
        m_cap = new_cap;
        m_shift = new_shift;
        flat_free(old_buf, bytes_for(old_cap));
    }

public:
    flat_expr_pair_set() = default;
    flat_expr_pair_set(flat_expr_pair_set const &) = delete;
    flat_expr_pair_set & operator=(flat_expr_pair_set const &) = delete;

    ~flat_expr_pair_set() {
        if (m_buf) {
            pair_kv * pairs = pairs_of(m_buf);
            uint8_t * ctrl = ctrl_of(m_buf, m_cap);
            for (size_t i = 0; i < m_cap; ++i) {
                if (ctrl[i]) {
                    lean_dec(pairs[i].m_first);
                    lean_dec(pairs[i].m_second);
                }
            }
            flat_free(m_buf, bytes_for(m_cap));
        }
    }

    bool contains(expr const & a, expr const & b) const {
        if (m_cap == 0)
            return false;
        uint32_t h = pair_hash(a, b);
        uint8_t tag = flat_tag_u32(h);
        pair_kv * pairs = pairs_of(m_buf);
        uint8_t * ctrl = ctrl_of(m_buf, m_cap);
        size_t mask = m_cap - 1;
        size_t i = flat_mix_u32(h, m_shift);
        while (uint8_t c = ctrl[i]) {
            if (c == tag && pair_eq(pairs[i], a, b))
                return true;
            i = (i + 1) & mask;
        }
        return false;
    }

    void insert(expr const & a, expr const & b) {
        if (m_cap == 0 || m_size >= m_cap - m_cap / 4)
            grow();
        uint32_t h = pair_hash(a, b);
        uint8_t tag = flat_tag_u32(h);
        pair_kv * pairs = pairs_of(m_buf);
        uint8_t * ctrl = ctrl_of(m_buf, m_cap);
        size_t mask = m_cap - 1;
        size_t i = flat_mix_u32(h, m_shift);
        while (uint8_t c = ctrl[i]) {
            if (c == tag && pair_eq(pairs[i], a, b))
                return;
            i = (i + 1) & mask;
        }
        ctrl[i] = tag;
        pairs[i] = pair_kv{a.to_obj_arg(), b.to_obj_arg()};
        m_size++;
    }
};

class flat_env_cache {
    struct slot {
        lean_object * m_name;
        uint64_t      m_hash;
        lean_object * m_cinfo; // nullptr means cached absent
    };
    slot *   m_slots = nullptr;
    size_t   m_cap = 0;
    size_t   m_size = 0;
    unsigned m_shift = 0;

    void grow() {
        if (m_cap == 0) {
            slot * new_slots = static_cast<slot *>(flat_alloc_zeroed(32 * sizeof(slot)));
            m_slots = new_slots;
            m_cap = 32;
            m_shift = 59;
            return;
        }
        slot * old_slots = m_slots;
        size_t old_cap = m_cap;
        size_t new_cap = flat_double_capacity(old_cap, sizeof(slot));
        unsigned new_shift = m_shift - 1;
        slot * new_slots = static_cast<slot *>(flat_alloc_zeroed(new_cap * sizeof(slot)));
        size_t mask = new_cap - 1;
        for (size_t j = 0; j < old_cap; ++j) {
            if (old_slots[j].m_name) {
                size_t i = flat_mix_u64(old_slots[j].m_hash, new_shift);
                while (new_slots[i].m_name)
                    i = (i + 1) & mask;
                new_slots[i] = old_slots[j];
            }
        }
        m_slots = new_slots;
        m_cap = new_cap;
        m_shift = new_shift;
        flat_free(old_slots, old_cap * sizeof(slot));
    }

public:
    flat_env_cache() = default;
    flat_env_cache(flat_env_cache const &) = delete;
    flat_env_cache & operator=(flat_env_cache const &) = delete;

    ~flat_env_cache() {
        if (m_slots) {
            for (size_t i = 0; i < m_cap; ++i) {
                if (m_slots[i].m_name) {
                    lean_dec(m_slots[i].m_name);
                    if (m_slots[i].m_cinfo)
                        lean_dec(m_slots[i].m_cinfo);
                }
            }
            flat_free(m_slots, m_cap * sizeof(slot));
        }
    }

    optional<constant_info> find(environment const & env, name const & n) {
        uint64_t h = n.hash();
        size_t i = 0;
        if (m_cap > 0) {
            size_t mask = m_cap - 1;
            i = flat_mix_u64(h, m_shift);
            while (lean_object * k = m_slots[i].m_name) {
                if (k == n.raw() || (m_slots[i].m_hash == h && lean_name_eq(k, n.raw()))) {
                    if (m_slots[i].m_cinfo)
                        return some_constant_info(constant_info(m_slots[i].m_cinfo, true));
                    else
                        return none_constant_info();
                }
                i = (i + 1) & mask;
            }
        }
        optional<constant_info> r = env.find(n);
        if (m_cap == 0 || m_size >= m_cap - m_cap / 4) {
            grow();
            size_t mask = m_cap - 1;
            i = flat_mix_u64(h, m_shift);
            while (m_slots[i].m_name)
                i = (i + 1) & mask;
        }
        lean_object * cinfo_ptr = r ? r->to_obj_arg() : nullptr;
        m_slots[i] = slot{n.to_obj_arg(), h, cinfo_ptr};
        m_size++;
        return r;
    }
};

}
