/*
Copyright (c) 2013 Microsoft Corporation. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.

Author: Leonardo de Moura
*/
#include <algorithm>
#include "kernel/abstract.h"
#include "kernel/replace_fn.h"

namespace lean {
namespace {
struct abstract_hash_table {
    struct slot {
        uint64_t      m_hash;
        lean_object * m_expr;
        lean_object * m_name;
        size_t        m_idx;
        uint8_t       m_is_mvar;
    };
    static constexpr size_t INLINE_CAP = 128;
    slot *   m_slots = nullptr;
    size_t   m_cap = 0;
    unsigned m_shift = 0;
    slot     m_inline[INLINE_CAP];

    abstract_hash_table() = default;
    abstract_hash_table(abstract_hash_table const &) = delete;
    abstract_hash_table & operator=(abstract_hash_table const &) = delete;
    ~abstract_hash_table() {
        if (m_slots && m_slots != m_inline)
            replace_free_raw(m_slots, m_cap * sizeof(slot));
    }

    void init(size_t n) {
        if (n > SIZE_MAX / sizeof(slot) / 4)
            throw std::bad_alloc();
        size_t cap = 16;
        unsigned bits = 4;
        while (cap < n * 2) {
            cap <<= 1;
            bits++;
        }
        m_cap = cap;
        m_shift = 64 - bits;
        if (cap <= INLINE_CAP) {
            m_slots = m_inline;
            std::memset(m_inline, 0, cap * sizeof(slot));
        } else {
            m_slots = static_cast<slot *>(replace_alloc_raw(cap * sizeof(slot)));
        }
    }

    void insert_if_absent(lean_object * v, lean_object * nm, size_t idx, uint8_t is_mvar) {
        uint64_t h = lean_name_hash(nm) ^ (static_cast<uint64_t>(is_mvar) * 0x9e3779b97f4a7c15ULL);
        size_t mask = m_cap - 1;
        size_t i = static_cast<size_t>((h * 11400714819323198485ULL) >> m_shift);
        while (m_slots[i].m_expr) {
            if (m_slots[i].m_is_mvar == is_mvar &&
                (m_slots[i].m_expr == v || (m_slots[i].m_hash == h && lean_name_eq(m_slots[i].m_name, nm))))
                return;
            i = (i + 1) & mask;
        }
        m_slots[i] = slot{h, v, nm, idx, is_mvar};
    }

    bool find(lean_object * m_raw, lean_object * nm, uint8_t is_mvar, size_t & out_idx) const {
        uint64_t h = lean_name_hash(nm) ^ (static_cast<uint64_t>(is_mvar) * 0x9e3779b97f4a7c15ULL);
        size_t mask = m_cap - 1;
        size_t i = static_cast<size_t>((h * 11400714819323198485ULL) >> m_shift);
        while (m_slots[i].m_expr) {
            if (m_slots[i].m_is_mvar == is_mvar &&
                (m_slots[i].m_expr == m_raw || (m_slots[i].m_hash == h && lean_name_eq(m_slots[i].m_name, nm)))) {
                out_idx = m_slots[i].m_idx;
                return true;
            }
            i = (i + 1) & mask;
        }
        return false;
    }
};
} // namespace

expr abstract(expr const & e, size_t n, expr const * subst) {
    lean_assert(std::all_of(subst, subst+n, [](expr const & e) { return !has_loose_bvars(e) && is_fvar(e); }));
    if (!has_fvar(e) || n == 0)
        return e;
    abstract_hash_table tab;
    bool use_tab = (n >= 8);
    if (use_tab) {
        tab.init(n);
        size_t i = n;
        while (i > 0) {
            --i;
            tab.insert_if_absent(subst[i].raw(), fvar_name(subst[i]).raw(), i, 0);
        }
    }
    struct policy {
        size_t                      m_n;
        expr const *                m_subst;
        abstract_hash_table const * m_tab;
        bool can_skip(expr const & m, unsigned) const {
            return !has_fvar(m);
        }
        optional<expr> visit_unmemoized(expr const &, unsigned) const { return none_expr(); }
        optional<expr> visit_memoized_leaf(expr const & m, unsigned offset) const {
            if (is_fvar(m)) {
                if (m_tab) {
                    size_t idx = 0;
                    if (m_tab->find(m.raw(), fvar_name(m).raw(), 0, idx))
                        return some_expr(mk_bvar(nat(offset + m_n - idx - 1)));
                    return some_expr(m);
                }
                size_t i = m_n;
                while (i > 0) {
                    --i;
                    if (is_eqp(m_subst[i], m) || fvar_name(m_subst[i]) == fvar_name(m))
                        return some_expr(mk_bvar(nat(offset + m_n - i - 1)));
                }
                return some_expr(m);
            }
            return none_expr();
        }
    };
    return replace_expr_fn<policy, true>(policy{n, subst, use_tab ? &tab : nullptr})(e);
}

static object * lean_expr_abstract_core(object * e0, size_t n, object * subst) {
    lean_assert(n <= lean_array_size(subst));
    expr const & e = reinterpret_cast<expr const &>(e0);
    if ((!has_fvar(e) && !has_expr_mvar(e)) || n == 0) {
        lean_inc(e0);
        return e0;
    }
    object ** subst_data = lean_array_cptr(subst);
    bool has_subst_fvar = false;
    bool has_subst_mvar = false;
    for (size_t i = 0; i < n; ++i) {
        object * v = subst_data[i];
        if (is_fvar_core(v)) has_subst_fvar = true;
        else if (is_mvar_core(v)) has_subst_mvar = true;
    }
    uint64_t skip_mask = (has_subst_fvar ? (1ULL << 40) : 0ULL) | (has_subst_mvar ? (1ULL << 41) : 0ULL);
    if ((get_data(e) & skip_mask) == 0) {
        lean_inc(e0);
        return e0;
    }
    abstract_hash_table tab;
    bool use_tab = (n >= 8);
    if (use_tab) {
        tab.init(n);
        size_t i = n;
        while (i > 0) {
            --i;
            object * v = subst_data[i];
            if (is_fvar_core(v))
                tab.insert_if_absent(v, fvar_name_core(v).raw(), i, 0);
            else if (is_mvar_core(v))
                tab.insert_if_absent(v, mvar_name_core(v).raw(), i, 1);
        }
    }
    struct policy {
        size_t                      m_n;
        object **                   m_subst;
        uint64_t                    m_skip_mask;
        bool                        m_has_fvar;
        bool                        m_has_mvar;
        abstract_hash_table const * m_tab;
        bool can_skip(expr const & m, unsigned) const {
            return (get_data(m) & m_skip_mask) == 0;
        }
        optional<expr> visit_unmemoized(expr const &, unsigned) const { return none_expr(); }
        optional<expr> visit_memoized_leaf(expr const & m, unsigned offset) const {
            bool fv = m_has_fvar && is_fvar(m);
            bool mv = !fv && m_has_mvar && is_mvar(m);
            if (fv || mv) {
                if (m_tab) {
                    size_t i = 0;
                    lean_object * nm = fv ? fvar_name(m).raw() : mvar_name(m).raw();
                    if (m_tab->find(m.raw(), nm, mv ? 1 : 0, i)) {
                        size_t idx = static_cast<size_t>(offset) + m_n - i - 1;
                        return some_expr(mk_bvar(nat(idx)));
                    }
                    return some_expr(m);
                }
                if (m_n == 1) {
                    object * v = m_subst[0];
                    if (fv && is_fvar_core(v) && (v == m.raw() || fvar_name_core(v) == fvar_name(m))) {
                        size_t idx = static_cast<size_t>(offset);
                        return some_expr(mk_bvar(nat(idx)));
                    }
                    if (mv && is_mvar_core(v) && (v == m.raw() || mvar_name_core(v) == mvar_name(m))) {
                        size_t idx = static_cast<size_t>(offset);
                        return some_expr(mk_bvar(nat(idx)));
                    }
                    return some_expr(m);
                }
                size_t i = m_n;
                while (i > 0) {
                    --i;
                    object * v = m_subst[i];
                    if (fv && is_fvar_core(v) && (v == m.raw() || fvar_name_core(v) == fvar_name(m))) {
                        size_t idx = static_cast<size_t>(offset) + m_n - i - 1;
                        return some_expr(mk_bvar(nat(idx)));
                    }
                    if (mv && is_mvar_core(v) && (v == m.raw() || mvar_name_core(v) == mvar_name(m))) {
                        size_t idx = static_cast<size_t>(offset) + m_n - i - 1;
                        return some_expr(mk_bvar(nat(idx)));
                    }
                }
                return some_expr(m);
            }
            return none_expr();
        }
    };
    expr r = replace_expr_fn<policy, true>(policy{n, subst_data, skip_mask, has_subst_fvar, has_subst_mvar, use_tab ? &tab : nullptr})(e);
    return r.steal();
}

extern "C" LEAN_EXPORT object * lean_expr_abstract_range(object * e, object * n, object * subst) {
    if (!lean_is_scalar(n))
        return lean_expr_abstract_core(e, lean_array_size(subst), subst);
    else
        return lean_expr_abstract_core(e, std::min(lean_unbox(n), lean_array_size(subst)), subst);
}

extern "C" LEAN_EXPORT object * lean_expr_abstract(object * e, object * subst) {
    return lean_expr_abstract_core(e, lean_array_size(subst), subst);
}
}
