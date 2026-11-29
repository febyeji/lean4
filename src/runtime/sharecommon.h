/*
Copyright (c) 2024 Amazon.com, Inc. or its affiliates. All Rights Reserved.
Released under Apache 2.0 license as described in the file LICENSE.

Author: Leonardo de Moura
*/
#pragma once
#include <vector>
#include "runtime/object_ref.h"

namespace lean {
extern "C" LEAN_EXPORT uint8 lean_sharecommon_eq(b_obj_arg o1, b_obj_arg o2);
extern "C" LEAN_EXPORT uint64_t lean_sharecommon_hash(b_obj_arg o);

/*
A faster version of `sharecommon_fn` which only uses a local state.
It optimizes the number of RC operations, the strategy for caching results,
and uses flat tables for pointer lookup and hash-consing.
*/
class LEAN_EXPORT sharecommon_quick_fn {
protected:
    struct cache_slot {
        lean_object * m_key;
        lean_object * m_val;
    };

    /*
    We use `m_cache` to ensure we do **not** traverse a DAG as a tree.
    We use pointer equality for this collection.
    */
    cache_slot * m_cache_slots = nullptr;
    size_t       m_cache_cap = 0;
    size_t       m_cache_size = 0;
    unsigned     m_cache_shift = 0;

    /* Set of maximally shared terms. AKA hash-consing table:
       packed [lean_object* objs[cap] | uint32_t hashes[cap]] (12B/slot). */
    lean_object ** m_set_objs = nullptr;
    size_t         m_set_cap = 0;
    size_t         m_set_size = 0;
    unsigned       m_set_shift = 0;

    /*
    If `true`, `check_cache` will also check `m_set`.
    This is useful when the input term may contain terms that have already
    been hashconsed.
    */
    bool m_check_set;

    void grow_cache();
    void grow_set();
    lean_object * cache_find(lean_object * a) const;
    void cache_insert(lean_object * a, lean_object * r);
    lean_object * set_find(lean_object * a) const;
    lean_object * set_find_or_insert(lean_object * obj);

    lean_object * check_cache(lean_object * a);
    lean_object * save(lean_object * a, lean_object * new_a);
    lean_object * visit_terminal(lean_object * a);
    lean_object * visit_array(lean_object * a);
    lean_object * visit_ctor(lean_object * a);
    lean_object * visit(lean_object * a);
public:
    sharecommon_quick_fn(bool s = false):m_check_set(s) {}
    sharecommon_quick_fn(sharecommon_quick_fn const &) = delete;
    sharecommon_quick_fn & operator=(sharecommon_quick_fn const &) = delete;
    ~sharecommon_quick_fn();
    void set_check_set(bool f) { m_check_set = f; }
    lean_object * operator()(lean_object * a) {
        return visit(a);
    }
};

/*
Similar to `sharecommon_quick_fn`, but we save the entry points and result values to ensure
they are not deleted.
*/
class LEAN_EXPORT sharecommon_persistent_fn : private sharecommon_quick_fn {
    std::vector<object_ref> m_saved;
public:
    sharecommon_persistent_fn(bool s = false):sharecommon_quick_fn(s) {}
    void set_check_set(bool f) { m_check_set = f; }
    lean_object * operator()(lean_object * e);
};

};
