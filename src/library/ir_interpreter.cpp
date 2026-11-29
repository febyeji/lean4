/*
Copyright (c) 2019 Microsoft Corporation. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.

Author: Sebastian Ullrich

A fast bytecode-lowering interpreter for evaluating λRC IR code.

Implementation
==============

IR declarations are lowered lazily on first execution into a compact 16-byte flat bytecode stream with statically
resolved frame sizes, join-point targets, dense case jump tables, self-tail-call opcodes, computed-goto threaded
dispatch, and inline call-site caches.

Imported declaration lookups and compiled bytecode persist per-thread in a compact 2-slot LRU keyed by the
private import header and native-code preference. Resolve each name once per interpreter using
its current visibility. Imported declarations with the same IR object can then share compiled
code across public and private views. Local declarations stay in the active interpreter.

For native calls, we dispatch directly to unboxed native C symbols when the ABI matches (eliminating `_boxed` wrappers,
borrowed-argument RC churn, and scalar boxing/unboxing allocations) and inline-dispatch hot runtime primitives.
*/
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>
#ifdef LEAN_WINDOWS
#include <windows.h>
#include <psapi.h>
#else
#include <dlfcn.h>
#endif
#include "library/ir_interpreter.h"
#include "runtime/flet.h"
#include "runtime/apply.h"
#include "runtime/interrupt.h"
#include "runtime/io.h"
#include "runtime/option_ref.h"
#include "runtime/array_ref.h"
#include "kernel/trace.h"
#include "library/constants.h"
#include "library/time_task.h"
#include "library/ir_types.h"
#include "library/init_attribute.h"
#include "util/nat.h"
#include "util/option_declarations.h"
#include "util/name_hash_map.h"

#ifndef LEAN_DEFAULT_INTERPRETER_PREFER_NATIVE
#define LEAN_DEFAULT_INTERPRETER_PREFER_NATIVE true
#endif

namespace lean {
namespace ir {
// C++ wrappers of Lean data types

typedef object_ref lit_val;
typedef object_ref ctor_info;

static inline type to_type(object * obj) {
    if (!is_scalar(obj)) throw exception("unsupported IRType");
    else return static_cast<type>(unbox(obj));
}
static inline type cnstr_get_type(object_ref const & o, unsigned i) { return to_type(cnstr_get(o.raw(), i)); }

static inline bool arg_is_irrelevant(arg const & a) { return is_scalar(a.raw()); }
static inline var_id const & arg_var_id(arg const & a) { lean_assert(!arg_is_irrelevant(a)); return cnstr_get_ref_t<var_id>(a, 0); }

enum class lit_val_kind { Num, Str };
static inline lit_val_kind lit_val_tag(lit_val const & l) { return static_cast<lit_val_kind>(cnstr_tag(l.raw())); }
static inline nat const & lit_val_num(lit_val const & l) { lean_assert(lit_val_tag(l) == lit_val_kind::Num); return cnstr_get_ref_t<nat>(l, 0); }
static inline string_ref const & lit_val_str(lit_val const & l) { lean_assert(lit_val_tag(l) == lit_val_kind::Str); return cnstr_get_ref_t<string_ref>(l, 0); }

static inline nat const & ctor_info_tag(ctor_info const & c) { return cnstr_get_ref_t<nat>(c, 1); }
static inline nat const & ctor_info_size(ctor_info const & c) { return cnstr_get_ref_t<nat>(c, 2); }
static inline nat const & ctor_info_usize(ctor_info const & c) { return cnstr_get_ref_t<nat>(c, 3); }
static inline nat const & ctor_info_ssize(ctor_info const & c) { return cnstr_get_ref_t<nat>(c, 4); }

static inline bool get_bool_field(object * o, unsigned num_obj_fields) {
    return cnstr_get_uint8(o, sizeof(void*)*num_obj_fields);
}

enum class expr_kind { Ctor, Reset, Reuse, Proj, UProj, SProj, FAp, PAp, Ap, Box, Unbox, Lit, IsShared, IsTaggedPtr };
static inline expr_kind expr_tag(expr const & e) { return static_cast<expr_kind>(cnstr_tag(e.raw())); }
static inline ctor_info const & expr_ctor_info(expr const & e) { lean_assert(expr_tag(e) == expr_kind::Ctor); return cnstr_get_ref_t<ctor_info>(e, 0); }
static inline array_ref<arg> const & expr_ctor_args(expr const & e) { lean_assert(expr_tag(e) == expr_kind::Ctor); return cnstr_get_ref_t<array_ref<arg>>(e, 1); }
static inline nat const & expr_reset_num_objs(expr const & e) { lean_assert(expr_tag(e) == expr_kind::Reset); return cnstr_get_ref_t<nat>(e, 0); }
static inline var_id const & expr_reset_obj(expr const & e) { lean_assert(expr_tag(e) == expr_kind::Reset); return cnstr_get_ref_t<var_id>(e, 1); }
static inline var_id const & expr_reuse_obj(expr const & e) { lean_assert(expr_tag(e) == expr_kind::Reuse); return cnstr_get_ref_t<var_id>(e, 0); }
static inline ctor_info const & expr_reuse_ctor(expr const & e) { lean_assert(expr_tag(e) == expr_kind::Reuse); return cnstr_get_ref_t<ctor_info>(e, 1); }
static inline bool expr_reuse_update_header(expr const & e) { lean_assert(expr_tag(e) == expr_kind::Reuse); return get_bool_field(e.raw(), 3); }
static inline array_ref<arg> const & expr_reuse_args(expr const & e) { lean_assert(expr_tag(e) == expr_kind::Reuse); return cnstr_get_ref_t<array_ref<arg>>(e, 2); }
static inline nat const & expr_proj_idx(expr const & e) { lean_assert(expr_tag(e) == expr_kind::Proj); return cnstr_get_ref_t<nat>(e, 0); }
static inline var_id const & expr_proj_obj(expr const & e) { lean_assert(expr_tag(e) == expr_kind::Proj); return cnstr_get_ref_t<var_id>(e, 1); }
static inline nat const & expr_uproj_idx(expr const & e) { lean_assert(expr_tag(e) == expr_kind::UProj); return cnstr_get_ref_t<nat>(e, 0); }
static inline var_id const & expr_uproj_obj(expr const & e) { lean_assert(expr_tag(e) == expr_kind::UProj); return cnstr_get_ref_t<var_id>(e, 1); }
static inline nat const & expr_sproj_idx(expr const & e) { lean_assert(expr_tag(e) == expr_kind::SProj); return cnstr_get_ref_t<nat>(e, 0); }
static inline nat const & expr_sproj_offset(expr const & e) { lean_assert(expr_tag(e) == expr_kind::SProj); return cnstr_get_ref_t<nat>(e, 1); }
static inline var_id const & expr_sproj_obj(expr const & e) { lean_assert(expr_tag(e) == expr_kind::SProj); return cnstr_get_ref_t<var_id>(e, 2); }
static inline fun_id const & expr_fap_fun(expr const & e) { lean_assert(expr_tag(e) == expr_kind::FAp); return cnstr_get_ref_t<fun_id>(e, 0); }
static inline array_ref<arg> const & expr_fap_args(expr const & e) { lean_assert(expr_tag(e) == expr_kind::FAp); return cnstr_get_ref_t<array_ref<arg>>(e, 1); }
static inline fun_id const & expr_pap_fun(expr const & e) { lean_assert(expr_tag(e) == expr_kind::PAp); return cnstr_get_ref_t<name>(e, 0); }
static inline array_ref<arg> const & expr_pap_args(expr const & e) { lean_assert(expr_tag(e) == expr_kind::PAp); return cnstr_get_ref_t<array_ref<arg>>(e, 1); }
static inline var_id const & expr_ap_fun(expr const & e) { lean_assert(expr_tag(e) == expr_kind::Ap); return cnstr_get_ref_t<var_id>(e, 0); }
static inline array_ref<arg> const & expr_ap_args(expr const & e) { lean_assert(expr_tag(e) == expr_kind::Ap); return cnstr_get_ref_t<array_ref<arg>>(e, 1); }
static inline type expr_box_type(expr const & e) { lean_assert(expr_tag(e) == expr_kind::Box); return cnstr_get_type(e, 0); }
static inline var_id const & expr_box_obj(expr const & e) { lean_assert(expr_tag(e) == expr_kind::Box); return cnstr_get_ref_t<var_id>(e, 1); }
static inline var_id const & expr_unbox_obj(expr const & e) { lean_assert(expr_tag(e) == expr_kind::Unbox); return cnstr_get_ref_t<var_id>(e, 0); }
static inline lit_val const & expr_lit_val(expr const & e) { lean_assert(expr_tag(e) == expr_kind::Lit); return cnstr_get_ref_t<lit_val>(e, 0); }
static inline var_id const & expr_is_shared_obj(expr const & e) { lean_assert(expr_tag(e) == expr_kind::IsShared); return cnstr_get_ref_t<var_id>(e, 0); }
static inline var_id const & expr_is_tagged_ptr_obj(expr const & e) { lean_assert(expr_tag(e) == expr_kind::IsTaggedPtr); return cnstr_get_ref_t<var_id>(e, 0); }

typedef object_ref param;
static inline var_id const & param_var(param const & p) { return cnstr_get_ref_t<var_id>(p, 0); }
static inline bool param_borrow(param const & p) { return get_bool_field(p.raw(), 2); }
static inline type param_type(param const & p) { return cnstr_get_type(p, 1); }

typedef object_ref alt_core;
enum class alt_core_kind { Ctor, Default };
static inline alt_core_kind alt_core_tag(alt_core const & a) { return static_cast<alt_core_kind>(cnstr_tag(a.raw())); }
static inline ctor_info const & alt_core_ctor_info(alt_core const & a) { lean_assert(alt_core_tag(a) == alt_core_kind::Ctor); return cnstr_get_ref_t<ctor_info>(a, 0); }
static inline fn_body const & alt_core_ctor_cont(alt_core const & a) { lean_assert(alt_core_tag(a) == alt_core_kind::Ctor); return cnstr_get_ref_t<fn_body>(a, 1); }
static inline fn_body const & alt_core_default_cont(alt_core const & a) { lean_assert(alt_core_tag(a) == alt_core_kind::Default); return cnstr_get_ref_t<fn_body>(a, 0); }

enum class fn_body_kind { VDecl, JDecl, Set, SetTag, USet, SSet, Inc, Dec, Del, Case, Ret, Jmp, Unreachable };
static inline fn_body_kind fn_body_tag(fn_body const & a) { return is_scalar(a.raw()) ? static_cast<fn_body_kind>(unbox(a.raw())) : static_cast<fn_body_kind>(cnstr_tag(a.raw())); }
static inline var_id const & fn_body_vdecl_var(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::VDecl); return cnstr_get_ref_t<var_id>(b, 0); }
static inline type fn_body_vdecl_type(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::VDecl); return cnstr_get_type(b, 1); }
static inline expr const & fn_body_vdecl_expr(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::VDecl); return cnstr_get_ref_t<expr>(b, 2); }
static inline fn_body const & fn_body_vdecl_cont(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::VDecl); return cnstr_get_ref_t<fn_body>(b, 3); }
static inline jp_id const & fn_body_jdecl_id(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::JDecl); return cnstr_get_ref_t<jp_id>(b, 0); }
static inline array_ref<param> const & fn_body_jdecl_params(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::JDecl); return cnstr_get_ref_t<array_ref<param>>(b, 1); }
static inline fn_body const & fn_body_jdecl_body(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::JDecl); return cnstr_get_ref_t<fn_body>(b, 2); }
static inline fn_body const & fn_body_jdecl_cont(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::JDecl); return cnstr_get_ref_t<fn_body>(b, 3); }
static inline var_id const & fn_body_set_var(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::Set); return cnstr_get_ref_t<var_id>(b, 0); }
static inline nat const & fn_body_set_idx(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::Set); return cnstr_get_ref_t<nat>(b, 1); }
static inline arg const & fn_body_set_arg(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::Set); return cnstr_get_ref_t<arg>(b, 2); }
static inline fn_body const & fn_body_set_cont(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::Set); return cnstr_get_ref_t<fn_body>(b, 3); }
static inline var_id const & fn_body_set_tag_var(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::SetTag); return cnstr_get_ref_t<var_id>(b, 0); }
static inline nat const & fn_body_set_tag_cidx(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::SetTag); return cnstr_get_ref_t<nat>(b, 1); }
static inline fn_body const & fn_body_set_tag_cont(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::SetTag); return cnstr_get_ref_t<fn_body>(b, 2); }
static inline var_id const & fn_body_uset_target(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::USet); return cnstr_get_ref_t<var_id>(b, 0); }
static inline nat const & fn_body_uset_idx(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::USet); return cnstr_get_ref_t<nat>(b, 1); }
static inline var_id const & fn_body_uset_source(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::USet); return cnstr_get_ref_t<var_id>(b, 2); }
static inline fn_body const & fn_body_uset_cont(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::USet); return cnstr_get_ref_t<fn_body>(b, 3); }
static inline var_id const & fn_body_sset_target(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::SSet); return cnstr_get_ref_t<var_id>(b, 0); }
static inline nat const & fn_body_sset_idx(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::SSet); return cnstr_get_ref_t<nat>(b, 1); }
static inline nat const & fn_body_sset_offset(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::SSet); return cnstr_get_ref_t<nat>(b, 2); }
static inline var_id const & fn_body_sset_source(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::SSet); return cnstr_get_ref_t<var_id>(b, 3); }
static inline type fn_body_sset_type(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::SSet); return cnstr_get_type(b, 4); }
static inline fn_body const & fn_body_sset_cont(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::SSet); return cnstr_get_ref_t<fn_body>(b, 5); }
static inline var_id const & fn_body_inc_var(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::Inc); return cnstr_get_ref_t<var_id>(b, 0); }
static inline nat const & fn_body_inc_val(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::Inc); return cnstr_get_ref_t<nat>(b, 1); }
static inline fn_body const & fn_body_inc_cont(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::Inc); return cnstr_get_ref_t<fn_body>(b, 2); }
static inline var_id const & fn_body_dec_var(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::Dec); return cnstr_get_ref_t<var_id>(b, 0); }
static inline nat const & fn_body_dec_val(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::Dec); return cnstr_get_ref_t<nat>(b, 1); }
static inline fn_body const & fn_body_dec_cont(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::Dec); return cnstr_get_ref_t<fn_body>(b, 2); }
static inline var_id const & fn_body_del_var(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::Del); return cnstr_get_ref_t<var_id>(b, 0); }
static inline fn_body const & fn_body_del_cont(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::Del); return cnstr_get_ref_t<fn_body>(b, 1); }
static inline var_id const & fn_body_case_var(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::Case); return cnstr_get_ref_t<var_id>(b, 1); }
static inline type fn_body_case_var_type(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::Case); return cnstr_get_type(b, 2); }
static inline array_ref<alt_core> const & fn_body_case_alts(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::Case); return cnstr_get_ref_t<array_ref<alt_core>>(b, 3); }
static inline arg const & fn_body_ret_arg(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::Ret); return cnstr_get_ref_t<arg>(b, 0); }
static inline jp_id const & fn_body_jmp_jp(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::Jmp); return cnstr_get_ref_t<jp_id>(b, 0); }
static inline array_ref<arg> const & fn_body_jmp_args(fn_body const & b) { lean_assert(fn_body_tag(b) == fn_body_kind::Jmp); return cnstr_get_ref_t<array_ref<arg>>(b, 1); }

typedef object_ref decl;
enum class decl_kind { Fun, Extern };
static inline decl_kind decl_tag(decl const & a) { return is_scalar(a.raw()) ? static_cast<decl_kind>(unbox(a.raw())) : static_cast<decl_kind>(cnstr_tag(a.raw())); }
static inline fun_id const & decl_fun_id(decl const & b) { return cnstr_get_ref_t<fun_id>(b, 0); }
static inline array_ref<param> const & decl_params(decl const & b) { return cnstr_get_ref_t<array_ref<param>>(b, 1); }
static inline type decl_type(decl const & b) { return cnstr_get_type(b, 2); }
static inline fn_body const & decl_fun_body(decl const & b) {
    if (decl_tag(b) != decl_kind::Fun) {
        throw exception(sstream() << "(interpreter) IR of declaration '" << decl_fun_id(b) << "' not available; this may point to a missing `meta` check in a metaprogram");
    }
    return cnstr_get_ref_t<fn_body>(b, 3);
}

extern "C" object * lean_ir_find_env_decl(object * env, object * n);
static inline option_ref<decl> find_ir_decl(elab_environment const & env, name const & n) {
    return option_ref<decl>(lean_ir_find_env_decl(env.to_obj_arg(), n.to_obj_arg()));
}

extern "C" object * lean_ir_find_env_decl_boxed(object * env, object * n);
static inline option_ref<decl> find_ir_decl_boxed(elab_environment const & env, name const & n) {
    return option_ref<decl>(lean_ir_find_env_decl_boxed(env.to_obj_arg(), n.to_obj_arg()));
}

extern "C" uint8_t l_Lean_Environment_isImportedConst(b_obj_arg env, b_obj_arg decl_name);

extern "C" double lean_float_of_nat(lean_obj_arg a);
extern "C" float lean_float32_of_nat(lean_obj_arg a);

static name * g_interpreter_prefer_native = nullptr;
DEBUG_CODE(static name * g_interpreter_step = nullptr;)
DEBUG_CODE(static name * g_interpreter_call = nullptr;)

static name_hash_map<object *> * g_init_globals;

extern "C" obj_res lean_get_symbol_stem(obj_arg env, obj_arg fn);
static inline string_ref get_symbol_stem(elab_environment const & env, name const & fn) {
    return string_ref(lean_get_symbol_stem(env.to_obj_arg(), fn.to_obj_arg()));
}

extern "C" obj_res lean_mk_mangled_boxed_name(obj_arg str);
static inline string_ref mk_mangled_boxed_name(string_ref const & str) {
    return string_ref(lean_mk_mangled_boxed_name(str.to_obj_arg()));
}

extern "C" object * lean_ir_format_fn_body_head(object * b);
static inline std::string format_fn_body_head(fn_body const & b) {
    object_ref s(lean_ir_format_fn_body_head(b.to_obj_arg()));
    return string_to_std(s.raw());
}

static inline bool type_is_scalar(type t) {
    return t != type::Object && t != type::Tagged && t != type::TObject && t != type::Irrelevant
            && t != type::Void;
}

static inline bool type_is_obj_repr(type t) {
    return t == type::Object || t == type::Tagged || t == type::TObject || t == type::Irrelevant;
}

extern "C" object* lean_get_regular_init_fn_name_for(object* env, object* fn);
static inline optional<name> get_regular_init_fn_name_for(elab_environment const & env, name const & n) {
    return to_optional<name>(lean_get_regular_init_fn_name_for(env.to_obj_arg(), n.to_obj_arg()));
}

extern "C" object* lean_get_export_name_for(object* env, object* fn);
static inline optional<name> get_export_name_for(elab_environment const & env, name const & n) {
    return to_optional<name>(lean_get_export_name_for(env.to_obj_arg(), n.to_obj_arg()));
}

/** \brief Value stored in an interpreter variable slot */
union value {
    uint64   m_num;
    static_assert(sizeof(size_t) <= sizeof(uint64), "uint64 should be the largest unboxed type"); // NOLINT
    double   m_float;
    float    m_float32;
    object * m_obj;

    value() {}
    value(uint64 num): m_num(num) {}
    value(object * o): m_obj(o) {}

    static value from_float(double f) {
        value v;
        v.m_float = f;
        return v;
    }

    static value from_float32(float f) {
        value v;
        v.m_float32 = f;
        return v;
    }
};

static inline object * box_t(value v, type t) {
    switch (t) {
    case type::Float:   return box_float(v.m_float);
    case type::Float32: return box_float32(v.m_float32);
    case type::UInt8:   return box(v.m_num);
    case type::UInt16:  return box(v.m_num);
    case type::UInt32:  return box_uint32(v.m_num);
    case type::UInt64:  return box_uint64(v.m_num);
    case type::USize:   return box_size_t(v.m_num);
    case type::Object:
    case type::Tagged:
    case type::TObject:
    case type::Irrelevant:
    case type::Void:
        return v.m_obj;
    case type::Struct:
    case type::Union:
        throw exception("not implemented yet");
    }
    lean_unreachable();
}

static inline value unbox_t(object * o, type t) {
    switch (t) {
    case type::Float:   return value::from_float(unbox_float(o));
    case type::Float32: return value::from_float32(unbox_float32(o));
    case type::UInt8:   return unbox(o);
    case type::UInt16:  return unbox(o);
    case type::UInt32:  return unbox_uint32(o);
    case type::UInt64:  return unbox_uint64(o);
    case type::USize:   return unbox_size_t(o);
    case type::Irrelevant:
    case type::Void:
    case type::Object:
    case type::Tagged:
    case type::TObject:
        break;
    case type::Struct:
    case type::Union:
        throw exception("not implemented yet");
    }
    lean_unreachable();
}

static inline value read_native_global(void * addr, type t) {
    switch (t) {
    case type::Float:   return value::from_float(*static_cast<double *>(addr));
    case type::Float32: return value::from_float32(*static_cast<float *>(addr));
    case type::UInt8:   return *static_cast<uint8 *>(addr);
    case type::UInt16:  return *static_cast<uint16 *>(addr);
    case type::UInt32:  return *static_cast<uint32 *>(addr);
    case type::UInt64:  return *static_cast<uint64 *>(addr);
    case type::USize:   return *static_cast<size_t *>(addr);
    case type::Object:
    case type::Tagged:
    case type::TObject:
    case type::Irrelevant:
    case type::Void:
        return *static_cast<object **>(addr);
    case type::Struct:
    case type::Union:
        throw exception("not implemented yet");
    }
    lean_unreachable();
}

DEBUG_CODE(
static void print_value(tout & ios, value const & v, type t) {
    if (t == type::Float) {
        ios << v.m_float;
    } else if (t == type::Float32) {
        ios << v.m_float32;
    } else if (type_is_scalar(t)) {
        ios << v.m_num;
    } else {
        if (is_scalar(v.m_obj)) {
            ios << unbox(v.m_obj);
        } else if (v.m_obj == nullptr) {
            ios << "0x0";
        } else {
            ios << v.m_obj;
        }
    }
}

static void print_value(tout const & ios, value const & v, type t) {
    return print_value(const_cast<tout &>(ios), v, t);
}
)

static void * lookup_symbol_in_cur_exe(char const * sym) {
#ifdef LEAN_WINDOWS
    std::vector<HMODULE> hmods(128);
    DWORD bytes_needed;
    lean_always_assert(EnumProcessModules(GetCurrentProcess(), &hmods[0], hmods.size() * sizeof(HMODULE), &bytes_needed));
    unsigned num_mods = bytes_needed / sizeof(HMODULE);
    if (num_mods > hmods.size()) {
        hmods.resize(num_mods);
        lean_always_assert(EnumProcessModules(GetCurrentProcess(), &hmods[0], hmods.size() * sizeof(HMODULE), &bytes_needed));
    } else {
        hmods.resize(num_mods);
    }
    for (HMODULE hmod : hmods) {
        void * addr = reinterpret_cast<void *>(GetProcAddress(hmod, sym));
        if (addr) return addr;
    }
    return nullptr;
#else
    return dlsym(RTLD_DEFAULT, sym);
#endif
}

// =======================================
// Compact flat open-addressed maps

template<typename Val>
class flat_name_map {
    struct slot {
        uint64_t      m_hash;
        lean_object * m_key;
        Val           m_val;
    };
    std::vector<slot> m_slots;
    size_t            m_size = 0;
    unsigned          m_shift = 0;

    void grow(size_t new_cap) {
        unsigned bits = 0;
        for (size_t c = new_cap; c > 1; c >>= 1) bits++;
        unsigned new_shift = 64 - bits;
        std::vector<slot> next(new_cap, slot{0, nullptr, Val{}});
        size_t mask = new_cap - 1;
        for (auto const & s : m_slots) {
            if (!s.m_key) continue;
            size_t i = static_cast<size_t>((s.m_hash * 11400714819323198485ULL) >> new_shift);
            while (next[i].m_key) i = (i + 1) & mask;
            next[i] = s;
        }
        m_slots.swap(next);
        m_shift = new_shift;
    }

public:
    size_t size() const { return m_size; }
    void clear() {
        m_slots.clear();
        m_size = 0;
        m_shift = 0;
    }

    Val * find(lean_object * key_raw) {
        if (m_slots.empty()) return nullptr;
        uint64_t h = lean_name_hash(key_raw);
        size_t mask = m_slots.size() - 1;
        size_t i = static_cast<size_t>((h * 11400714819323198485ULL) >> m_shift);
        while (lean_object * k = m_slots[i].m_key) {
            if (k == key_raw || (m_slots[i].m_hash == h && lean_name_eq(k, key_raw)))
                return &m_slots[i].m_val;
            i = (i + 1) & mask;
        }
        return nullptr;
    }

    void insert(lean_object * key_raw, Val val) {
        if (m_slots.empty()) {
            grow(64);
        } else if ((m_size + 1) * 4 > m_slots.size() * 3) {
            grow(m_slots.size() * 2);
        }
        uint64_t h = lean_name_hash(key_raw);
        size_t mask = m_slots.size() - 1;
        size_t i = static_cast<size_t>((h * 11400714819323198485ULL) >> m_shift);
        while (lean_object * k = m_slots[i].m_key) {
            if (k == key_raw || (m_slots[i].m_hash == h && lean_name_eq(k, key_raw))) {
                m_slots[i].m_val = val;
                return;
            }
            i = (i + 1) & mask;
        }
        m_slots[i] = slot{h, key_raw, val};
        m_size++;
    }

    template<typename Fn>
    void for_each(Fn && fn) {
        for (auto & s : m_slots) {
            if (s.m_key) fn(s.m_key, s.m_val);
        }
    }
};

template<typename Val>
class flat_ptr_map {
    struct slot {
        lean_object * m_key;
        Val           m_val;
    };
    std::vector<slot> m_slots;
    size_t            m_size = 0;
    unsigned          m_shift = 0;

    void grow(size_t new_cap) {
        unsigned bits = 0;
        for (size_t c = new_cap; c > 1; c >>= 1) bits++;
        unsigned new_shift = 64 - bits;
        std::vector<slot> next(new_cap, slot{nullptr, Val{}});
        size_t mask = new_cap - 1;
        for (auto const & s : m_slots) {
            if (!s.m_key) continue;
            size_t i = static_cast<size_t>(((reinterpret_cast<uintptr_t>(s.m_key) >> 3) * 11400714819323198485ULL) >> new_shift);
            while (next[i].m_key) i = (i + 1) & mask;
            next[i] = s;
        }
        m_slots.swap(next);
        m_shift = new_shift;
    }

public:
    size_t size() const { return m_size; }
    void clear() {
        m_slots.clear();
        m_size = 0;
        m_shift = 0;
    }

    Val * find(lean_object * key) {
        if (m_slots.empty()) return nullptr;
        size_t mask = m_slots.size() - 1;
        size_t i = static_cast<size_t>(((reinterpret_cast<uintptr_t>(key) >> 3) * 11400714819323198485ULL) >> m_shift);
        while (lean_object * k = m_slots[i].m_key) {
            if (k == key) return &m_slots[i].m_val;
            i = (i + 1) & mask;
        }
        return nullptr;
    }

    void insert(lean_object * key, Val val) {
        if (m_slots.empty()) {
            grow(64);
        } else if ((m_size + 1) * 4 > m_slots.size() * 3) {
            grow(m_slots.size() * 2);
        }
        size_t mask = m_slots.size() - 1;
        size_t i = static_cast<size_t>(((reinterpret_cast<uintptr_t>(key) >> 3) * 11400714819323198485ULL) >> m_shift);
        while (lean_object * k = m_slots[i].m_key) {
            if (k == key) {
                m_slots[i].m_val = val;
                return;
            }
            i = (i + 1) & mask;
        }
        m_slots[i] = slot{key, val};
        m_size++;
    }
};

// =======================================
// Direct unboxed native call dispatch & self-verifying intrinsics

enum class intrinsic_id : uint8_t {
    None = 0,
    USizeAdd, USizeSub, USizeMul, USizeDiv, USizeMod,
    USizeLand, USizeLor, USizeXor, USizeShl, USizeShr, USizeCompl, USizeNeg,
    USizeDecEq, USizeDecLt, USizeDecLe,
    USizeOfNat, USizeToNat, USizeToUInt64, USizeToUInt32, USizeToUInt16, USizeToUInt8,
    UInt64Add, UInt64Sub, UInt64Mul, UInt64Div, UInt64Mod,
    UInt64Land, UInt64Lor, UInt64Xor, UInt64Shl, UInt64Shr, UInt64Compl, UInt64Neg,
    UInt64DecEq, UInt64DecLt, UInt64DecLe,
    UInt64OfNat, UInt64ToNat, UInt64ToUSize, UInt64ToUInt32, UInt64ToUInt16, UInt64ToUInt8,
    MixHash,
    UInt32Add, UInt32Sub, UInt32Mul, UInt32Div, UInt32Mod,
    UInt32Land, UInt32Lor, UInt32Xor, UInt32Shl, UInt32Shr, UInt32Compl, UInt32Neg,
    UInt32DecEq, UInt32DecLt, UInt32DecLe,
    UInt32OfNat, UInt32ToNat, UInt32ToUSize, UInt32ToUInt64, UInt32ToUInt16, UInt32ToUInt8,
    UInt8Add, UInt8Sub, UInt8Mul, UInt8Div, UInt8Mod,
    UInt8Land, UInt8Lor, UInt8Xor, UInt8Shl, UInt8Shr, UInt8Compl, UInt8Neg,
    UInt8DecEq, UInt8DecLt, UInt8DecLe,
    UInt8OfNat, UInt8ToNat, UInt8ToUSize, UInt8ToUInt32, UInt8ToUInt64, UInt8ToUInt16,
    NatAdd, NatSub, NatMul, NatDiv, NatMod,
    NatDecEq, NatDecLt, NatDecLe,
    NatLand, NatLor, NatXor, NatShl, NatShr,
    ArraySize, ArrayUSize, ArrayUGet, ArrayUGetBorrowed, ArrayUSet,
    ArrayFGet, ArrayFGetBorrowed, ArrayFSet, ArrayPush, ArrayPop,
    NameBeq, NameHash, StringBeq, StringUtf8ByteSize, PtrAddr,
    StRefGet, StRefPut, StRefSwap, StRefTake, StMkRef
};

enum class direct_abi : uint8_t {
    None = 0,
    AllObj,
    P1_U8, P1_U32, P1_U64, P1_USize,
    P2_Obj_U8, P2_U8_Obj, P2_Obj_USize, P2_USize_Obj,
    P2_Obj_U64, P2_U64_Obj, P2_Obj_U32, P2_U32_Obj,
    P2_U8_U8, P2_USize_USize, P2_U64_U64, P2_U32_U32,
    P3_Obj_Obj_U8, P3_Obj_U8_Obj, P3_Obj_Obj_USize, P3_Obj_USize_Obj,
    P3_Obj_Obj_U64, P3_Obj_U8_U8
};

struct native_symbol_cache_entry {
    void * m_addr;
    void * m_unboxed_addr;
    bool   m_boxed;
};

static name_hash_map<native_symbol_cache_entry> * g_native_symbol_cache;
static name_hash_map<bool> * g_non_native_modules;
static std::shared_mutex * g_native_symbol_cache_mutex;

/* getImportedDeclModule (env : Environment) (declName : Name) : Name */
extern "C" obj_res lean_get_imported_decl_module(obj_arg env, obj_arg fn);

/* markNonNativeModule (mod : @& Name) : BaseIO Unit */
extern "C" LEAN_EXPORT obj_res lean_mark_non_native_module(b_obj_arg mod) {
    std::unique_lock<std::shared_mutex> lock(*g_native_symbol_cache_mutex);
    g_non_native_modules->insert({TO_REF(name, mod), true});
    return box(0);
}

void reset_non_native_modules() {
    std::unique_lock<std::shared_mutex> lock(*g_native_symbol_cache_mutex);
    g_non_native_modules->clear();
}



struct intrinsic_spec {
    intrinsic_id m_id;
    uint8_t      m_n_live;
    type         m_live_types[3];
    uint8_t      m_live_borrow[3];
    type         m_ret_type;
};
static name_hash_map<intrinsic_spec> * g_intrinsics;

static void register_intrinsic(name const & fn, intrinsic_id id, type ret,
                               std::initializer_list<std::pair<type, uint8_t>> params) {
    intrinsic_spec s{};
    s.m_id = id;
    s.m_n_live = static_cast<uint8_t>(params.size());
    s.m_ret_type = ret;
    unsigned i = 0;
    for (auto const & p : params) {
        s.m_live_types[i] = p.first;
        s.m_live_borrow[i] = p.second;
        i++;
    }
    g_intrinsics->insert({fn, s});
}

static void init_intrinsics_table() {
    g_intrinsics = new name_hash_map<intrinsic_spec>();
    auto reg_bin_sc = [](char const * ns, char const * op, intrinsic_id id, type t, type ret) {
        register_intrinsic(name{ns, op}, id, ret, {{t, 2}, {t, 2}});
    };
    auto reg_un_sc = [](char const * ns, char const * op, intrinsic_id id, type t, type ret) {
        register_intrinsic(name{ns, op}, id, ret, {{t, 2}});
    };

    // USize
    reg_bin_sc("USize", "add", intrinsic_id::USizeAdd, type::USize, type::USize);
    reg_bin_sc("USize", "sub", intrinsic_id::USizeSub, type::USize, type::USize);
    reg_bin_sc("USize", "mul", intrinsic_id::USizeMul, type::USize, type::USize);
    reg_bin_sc("USize", "div", intrinsic_id::USizeDiv, type::USize, type::USize);
    reg_bin_sc("USize", "mod", intrinsic_id::USizeMod, type::USize, type::USize);
    reg_bin_sc("USize", "land", intrinsic_id::USizeLand, type::USize, type::USize);
    reg_bin_sc("USize", "lor", intrinsic_id::USizeLor, type::USize, type::USize);
    reg_bin_sc("USize", "xor", intrinsic_id::USizeXor, type::USize, type::USize);
    reg_bin_sc("USize", "shiftLeft", intrinsic_id::USizeShl, type::USize, type::USize);
    reg_bin_sc("USize", "shiftRight", intrinsic_id::USizeShr, type::USize, type::USize);
    reg_un_sc("USize", "complement", intrinsic_id::USizeCompl, type::USize, type::USize);
    reg_un_sc("USize", "neg", intrinsic_id::USizeNeg, type::USize, type::USize);
    reg_bin_sc("USize", "decEq", intrinsic_id::USizeDecEq, type::USize, type::UInt8);
    reg_bin_sc("USize", "decLt", intrinsic_id::USizeDecLt, type::USize, type::UInt8);
    reg_bin_sc("USize", "decLe", intrinsic_id::USizeDecLe, type::USize, type::UInt8);
    register_intrinsic(name{"USize", "ofNat"}, intrinsic_id::USizeOfNat, type::USize, {{type::Object, 1}});
    reg_un_sc("USize", "toNat", intrinsic_id::USizeToNat, type::USize, type::Object);
    reg_un_sc("USize", "toUInt64", intrinsic_id::USizeToUInt64, type::USize, type::UInt64);
    reg_un_sc("USize", "toUInt32", intrinsic_id::USizeToUInt32, type::USize, type::UInt32);
    reg_un_sc("USize", "toUInt16", intrinsic_id::USizeToUInt16, type::USize, type::UInt16);
    reg_un_sc("USize", "toUInt8", intrinsic_id::USizeToUInt8, type::USize, type::UInt8);

    // UInt64
    reg_bin_sc("UInt64", "add", intrinsic_id::UInt64Add, type::UInt64, type::UInt64);
    reg_bin_sc("UInt64", "sub", intrinsic_id::UInt64Sub, type::UInt64, type::UInt64);
    reg_bin_sc("UInt64", "mul", intrinsic_id::UInt64Mul, type::UInt64, type::UInt64);
    reg_bin_sc("UInt64", "div", intrinsic_id::UInt64Div, type::UInt64, type::UInt64);
    reg_bin_sc("UInt64", "mod", intrinsic_id::UInt64Mod, type::UInt64, type::UInt64);
    reg_bin_sc("UInt64", "land", intrinsic_id::UInt64Land, type::UInt64, type::UInt64);
    reg_bin_sc("UInt64", "lor", intrinsic_id::UInt64Lor, type::UInt64, type::UInt64);
    reg_bin_sc("UInt64", "xor", intrinsic_id::UInt64Xor, type::UInt64, type::UInt64);
    reg_bin_sc("UInt64", "shiftLeft", intrinsic_id::UInt64Shl, type::UInt64, type::UInt64);
    reg_bin_sc("UInt64", "shiftRight", intrinsic_id::UInt64Shr, type::UInt64, type::UInt64);
    reg_un_sc("UInt64", "complement", intrinsic_id::UInt64Compl, type::UInt64, type::UInt64);
    reg_un_sc("UInt64", "neg", intrinsic_id::UInt64Neg, type::UInt64, type::UInt64);
    reg_bin_sc("UInt64", "decEq", intrinsic_id::UInt64DecEq, type::UInt64, type::UInt8);
    reg_bin_sc("UInt64", "decLt", intrinsic_id::UInt64DecLt, type::UInt64, type::UInt8);
    reg_bin_sc("UInt64", "decLe", intrinsic_id::UInt64DecLe, type::UInt64, type::UInt8);
    register_intrinsic(name{"UInt64", "ofNat"}, intrinsic_id::UInt64OfNat, type::UInt64, {{type::Object, 1}});
    reg_un_sc("UInt64", "toNat", intrinsic_id::UInt64ToNat, type::UInt64, type::Object);
    reg_un_sc("UInt64", "toUSize", intrinsic_id::UInt64ToUSize, type::UInt64, type::USize);
    reg_un_sc("UInt64", "toUInt32", intrinsic_id::UInt64ToUInt32, type::UInt64, type::UInt32);
    reg_un_sc("UInt64", "toUInt16", intrinsic_id::UInt64ToUInt16, type::UInt64, type::UInt16);
    reg_un_sc("UInt64", "toUInt8", intrinsic_id::UInt64ToUInt8, type::UInt64, type::UInt8);
    register_intrinsic(name{"mixHash"}, intrinsic_id::MixHash, type::UInt64, {{type::UInt64, 2}, {type::UInt64, 2}});

    // UInt32
    reg_bin_sc("UInt32", "add", intrinsic_id::UInt32Add, type::UInt32, type::UInt32);
    reg_bin_sc("UInt32", "sub", intrinsic_id::UInt32Sub, type::UInt32, type::UInt32);
    reg_bin_sc("UInt32", "mul", intrinsic_id::UInt32Mul, type::UInt32, type::UInt32);
    reg_bin_sc("UInt32", "div", intrinsic_id::UInt32Div, type::UInt32, type::UInt32);
    reg_bin_sc("UInt32", "mod", intrinsic_id::UInt32Mod, type::UInt32, type::UInt32);
    reg_bin_sc("UInt32", "land", intrinsic_id::UInt32Land, type::UInt32, type::UInt32);
    reg_bin_sc("UInt32", "lor", intrinsic_id::UInt32Lor, type::UInt32, type::UInt32);
    reg_bin_sc("UInt32", "xor", intrinsic_id::UInt32Xor, type::UInt32, type::UInt32);
    reg_bin_sc("UInt32", "shiftLeft", intrinsic_id::UInt32Shl, type::UInt32, type::UInt32);
    reg_bin_sc("UInt32", "shiftRight", intrinsic_id::UInt32Shr, type::UInt32, type::UInt32);
    reg_un_sc("UInt32", "complement", intrinsic_id::UInt32Compl, type::UInt32, type::UInt32);
    reg_un_sc("UInt32", "neg", intrinsic_id::UInt32Neg, type::UInt32, type::UInt32);
    reg_bin_sc("UInt32", "decEq", intrinsic_id::UInt32DecEq, type::UInt32, type::UInt8);
    reg_bin_sc("UInt32", "decLt", intrinsic_id::UInt32DecLt, type::UInt32, type::UInt8);
    reg_bin_sc("UInt32", "decLe", intrinsic_id::UInt32DecLe, type::UInt32, type::UInt8);
    register_intrinsic(name{"UInt32", "ofNat"}, intrinsic_id::UInt32OfNat, type::UInt32, {{type::Object, 1}});
    reg_un_sc("UInt32", "toNat", intrinsic_id::UInt32ToNat, type::UInt32, type::Object);
    reg_un_sc("UInt32", "toUSize", intrinsic_id::UInt32ToUSize, type::UInt32, type::USize);
    reg_un_sc("UInt32", "toUInt64", intrinsic_id::UInt32ToUInt64, type::UInt32, type::UInt64);
    reg_un_sc("UInt32", "toUInt16", intrinsic_id::UInt32ToUInt16, type::UInt32, type::UInt16);
    reg_un_sc("UInt32", "toUInt8", intrinsic_id::UInt32ToUInt8, type::UInt32, type::UInt8);

    // UInt8
    reg_bin_sc("UInt8", "add", intrinsic_id::UInt8Add, type::UInt8, type::UInt8);
    reg_bin_sc("UInt8", "sub", intrinsic_id::UInt8Sub, type::UInt8, type::UInt8);
    reg_bin_sc("UInt8", "mul", intrinsic_id::UInt8Mul, type::UInt8, type::UInt8);
    reg_bin_sc("UInt8", "div", intrinsic_id::UInt8Div, type::UInt8, type::UInt8);
    reg_bin_sc("UInt8", "mod", intrinsic_id::UInt8Mod, type::UInt8, type::UInt8);
    reg_bin_sc("UInt8", "land", intrinsic_id::UInt8Land, type::UInt8, type::UInt8);
    reg_bin_sc("UInt8", "lor", intrinsic_id::UInt8Lor, type::UInt8, type::UInt8);
    reg_bin_sc("UInt8", "xor", intrinsic_id::UInt8Xor, type::UInt8, type::UInt8);
    reg_bin_sc("UInt8", "shiftLeft", intrinsic_id::UInt8Shl, type::UInt8, type::UInt8);
    reg_bin_sc("UInt8", "shiftRight", intrinsic_id::UInt8Shr, type::UInt8, type::UInt8);
    reg_un_sc("UInt8", "complement", intrinsic_id::UInt8Compl, type::UInt8, type::UInt8);
    reg_un_sc("UInt8", "neg", intrinsic_id::UInt8Neg, type::UInt8, type::UInt8);
    reg_bin_sc("UInt8", "decEq", intrinsic_id::UInt8DecEq, type::UInt8, type::UInt8);
    reg_bin_sc("UInt8", "decLt", intrinsic_id::UInt8DecLt, type::UInt8, type::UInt8);
    reg_bin_sc("UInt8", "decLe", intrinsic_id::UInt8DecLe, type::UInt8, type::UInt8);
    register_intrinsic(name{"UInt8", "ofNat"}, intrinsic_id::UInt8OfNat, type::UInt8, {{type::Object, 1}});
    reg_un_sc("UInt8", "toNat", intrinsic_id::UInt8ToNat, type::UInt8, type::Object);
    reg_un_sc("UInt8", "toUSize", intrinsic_id::UInt8ToUSize, type::UInt8, type::USize);
    reg_un_sc("UInt8", "toUInt32", intrinsic_id::UInt8ToUInt32, type::UInt8, type::UInt32);
    reg_un_sc("UInt8", "toUInt64", intrinsic_id::UInt8ToUInt64, type::UInt8, type::UInt64);
    reg_un_sc("UInt8", "toUInt16", intrinsic_id::UInt8ToUInt16, type::UInt8, type::UInt16);

    // Nat
    register_intrinsic(name{"Nat", "add"}, intrinsic_id::NatAdd, type::Object, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"Nat", "sub"}, intrinsic_id::NatSub, type::Object, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"Nat", "mul"}, intrinsic_id::NatMul, type::Object, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"Nat", "div"}, intrinsic_id::NatDiv, type::Object, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"Nat", "mod"}, intrinsic_id::NatMod, type::Object, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"Nat", "beq"}, intrinsic_id::NatDecEq, type::UInt8, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"Nat", "decEq"}, intrinsic_id::NatDecEq, type::UInt8, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"Nat", "ble"}, intrinsic_id::NatDecLe, type::UInt8, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"Nat", "decLe"}, intrinsic_id::NatDecLe, type::UInt8, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"Nat", "decLt"}, intrinsic_id::NatDecLt, type::UInt8, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"Nat", "land"}, intrinsic_id::NatLand, type::Object, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"Nat", "lor"}, intrinsic_id::NatLor, type::Object, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"Nat", "xor"}, intrinsic_id::NatXor, type::Object, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"Nat", "shiftLeft"}, intrinsic_id::NatShl, type::Object, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"Nat", "shiftRight"}, intrinsic_id::NatShr, type::Object, {{type::Object, 1}, {type::Object, 1}});

    // Array
    register_intrinsic(name{"Array", "size"}, intrinsic_id::ArraySize, type::Object, {{type::Object, 1}});
    register_intrinsic(name{"Array", "usize"}, intrinsic_id::ArrayUSize, type::USize, {{type::Object, 1}});
    register_intrinsic(name{"Array", "uget"}, intrinsic_id::ArrayUGet, type::Object, {{type::Object, 1}, {type::USize, 2}});
    register_intrinsic(name{"Array", "ugetBorrowed"}, intrinsic_id::ArrayUGetBorrowed, type::Object, {{type::Object, 1}, {type::USize, 2}});
    register_intrinsic(name{"Array", "uset"}, intrinsic_id::ArrayUSet, type::Object, {{type::Object, 0}, {type::USize, 2}, {type::Object, 0}});
    register_intrinsic(name{"Array", "getInternal"}, intrinsic_id::ArrayFGet, type::Object, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"Array", "fget"}, intrinsic_id::ArrayFGet, type::Object, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"Array", "fgetBorrowed"}, intrinsic_id::ArrayFGetBorrowed, type::Object, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"Array", "set"}, intrinsic_id::ArrayFSet, type::Object, {{type::Object, 0}, {type::Object, 1}, {type::Object, 0}});
    register_intrinsic(name{"Array", "push"}, intrinsic_id::ArrayPush, type::Object, {{type::Object, 0}, {type::Object, 0}});
    register_intrinsic(name{"Array", "pop"}, intrinsic_id::ArrayPop, type::Object, {{type::Object, 0}});

    // Name / String / Ptr / ST
    register_intrinsic(name{"Lean", "Name", "beq"}, intrinsic_id::NameBeq, type::UInt8, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"Lean", "Name", "hash"}, intrinsic_id::NameHash, type::UInt64, {{type::Object, 1}});
    register_intrinsic(name{"String", "beq"}, intrinsic_id::StringBeq, type::UInt8, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"String", "decEq"}, intrinsic_id::StringBeq, type::UInt8, {{type::Object, 1}, {type::Object, 1}});
    register_intrinsic(name{"String", "utf8ByteSize"}, intrinsic_id::StringUtf8ByteSize, type::Object, {{type::Object, 1}});
    register_intrinsic(name{"ptrAddrUnsafe"}, intrinsic_id::PtrAddr, type::USize, {{type::Object, 1}});
    register_intrinsic(name{"ST", "Prim", "Ref", "get"}, intrinsic_id::StRefGet, type::Object, {{type::Object, 1}});
    register_intrinsic(name{"ST", "Prim", "Ref", "put"}, intrinsic_id::StRefPut, type::Object, {{type::Object, 1}, {type::Object, 0}});
    register_intrinsic(name{"ST", "Prim", "Ref", "swap"}, intrinsic_id::StRefSwap, type::Object, {{type::Object, 1}, {type::Object, 0}});
    register_intrinsic(name{"ST", "Prim", "Ref", "take"}, intrinsic_id::StRefTake, type::Object, {{type::Object, 1}});
    register_intrinsic(name{"ST", "Prim", "mkRef"}, intrinsic_id::StMkRef, type::Object, {{type::Object, 0}});
}

static inline bool ir_type_matches_spec(type actual, type expected) {
    if (expected == type::Object)
        return actual == type::Object || actual == type::Tagged || actual == type::TObject;
    return actual == expected;
}

// =======================================
// Compact 16-byte bytecode representation

static constexpr uint32_t IRREL_VAR = 0xFFFFFFFFu;
static constexpr uint32_t INVALID_PC = 0xFFFFFFFFu;

enum class bc_op : uint8_t {
    CtorEmpty = 0, Ctor1, Ctor2, Ctor, Reset, Reuse,
    Proj, UProj, SProj,
    FAp, TailSelfCall, Load, PAp, Ap,
    Box, Unbox, LitObj, LitSmallU64, LitU64, LitF64, LitF32,
    IsShared, IsTaggedPtr,
    Set, SetTag, USet, SSet,
    Inc1, IncN, Dec1, DecN, Del,
    CaseDense, CaseSparse,
    Jmp, Ret, Unreachable
};

struct bc_inst {
    bc_op    op;
    uint8_t  u8;
    uint16_t u16;
    uint32_t dst;
    uint32_t a;
    uint32_t b;
};
static_assert(sizeof(bc_inst) == 16, "bc_inst must be 16 bytes for L1D cache density");

struct ctor_aux {
    uint32_t m_aoff;
    uint32_t m_alen;
    uint32_t m_num_objs;
    uint32_t m_scalar_sz;
};

struct symbol_info;

struct call_site {
    lean_object * m_fn_raw;
};

struct sparse_alt {
    uint32_t m_tag;
    uint32_t m_pc;
};

struct compiled_fn {
    lean_object *             m_fn_raw = nullptr;
    uint32_t                  m_arity = 0;
    uint32_t                  m_frame_size = 0;
    type                      m_ret_type = type::Object;
    decl                      m_decl;
    bool                      m_valid = false;
    std::vector<bc_inst>      m_code;
    std::vector<uint32_t>     m_args;
    std::vector<ctor_aux>     m_ctor_aux;
    std::vector<uint32_t>     m_jump_table;
    std::vector<sparse_alt>   m_sparse_alts;
    std::vector<call_site>    m_call_sites;
    std::vector<uint64_t>     m_lits;
    std::vector<object_ref>   m_lit_refs;

    size_t approx_bytes() const {
        return sizeof(compiled_fn)
            + m_code.capacity() * sizeof(bc_inst)
            + m_args.capacity() * sizeof(uint32_t)
            + m_ctor_aux.capacity() * sizeof(ctor_aux)
            + m_jump_table.capacity() * sizeof(uint32_t)
            + m_sparse_alts.capacity() * sizeof(sparse_alt)
            + m_call_sites.capacity() * sizeof(call_site)
            + m_lits.capacity() * sizeof(uint64_t)
            + m_lit_refs.capacity() * sizeof(object_ref);
    }
};

struct symbol_info {
    decl                      m_decl;
    object *                  m_fn_raw = nullptr;
    void *                    m_boxed_addr = nullptr;
    void *                    m_unboxed_addr = nullptr;
    size_t                    m_arity = 0;
    uint8_t                   m_live_arity = 0;
    type                      m_ret_type = type::Object;
    bool                      m_native_boxed = false;
    bool                      m_is_extern = false;
    bool                      m_is_imported = false;
    bool                      m_skip_compile = false;
    direct_abi                m_direct_abi = direct_abi::None;
    intrinsic_id              m_intrinsic = intrinsic_id::None;
    uint8_t                   m_intr_arg_idx[3] = {0, 0, 0};
    uint8_t                   m_live_idx[16] = {};
    uint8_t                   m_param_types[16] = {};
    uint16_t                  m_param_borrow_mask = 0;
    std::vector<uint8_t>      m_extra_param_types;
    std::vector<uint8_t>      m_extra_param_borrow;
    std::unique_ptr<compiled_fn> m_compiled;

    inline type get_param_type(size_t i) const {
        return static_cast<type>(i < 16 ? m_param_types[i] : m_extra_param_types[i - 16]);
    }
    inline bool get_param_borrow(size_t i) const {
        return i < 16 ? ((m_param_borrow_mask >> i) & 1) != 0 : m_extra_param_borrow[i - 16] != 0;
    }
};

// =======================================
// Bytecode compiler

struct bc_compiler {
    compiled_fn & m_out;
    lean_object * m_self_fn;

    struct jp_info {
        uint32_t m_param_off;
        uint32_t m_num_params;
        uint32_t m_target_pc;
        std::vector<uint32_t> m_patch_pcs;
    };

    struct pending_jp {
        size_t              m_jp_idx;
        fn_body const *     m_body;
        std::vector<size_t> m_scope_snapshot;
    };

    std::vector<jp_info>    m_jps;
    std::vector<size_t>     m_jp_scope;
    std::vector<pending_jp> m_pending;

    bc_compiler(compiled_fn & out, lean_object * self_fn) : m_out(out), m_self_fn(self_fn) {}

    bool record_var(var_id const & v, uint32_t & out_slot) {
        if (!v.is_small()) return false;
        size_t sv = v.get_small_value();
        if (sv == 0 || sv > 0x7FFFFFFEu) return false;
        out_slot = static_cast<uint32_t>(sv - 1);
        if (out_slot + 1 > m_out.m_frame_size)
            m_out.m_frame_size = out_slot + 1;
        return true;
    }

    bool record_arg(arg const & a, uint32_t & out_slot) {
        if (arg_is_irrelevant(a)) {
            out_slot = IRREL_VAR;
            return true;
        }
        return record_var(arg_var_id(a), out_slot);
    }

    bool append_args(array_ref<arg> const & args, uint32_t & out_off, uint32_t & out_len) {
        if (args.size() > UINT16_MAX || m_out.m_args.size() > UINT32_MAX - args.size()) return false;
        out_off = static_cast<uint32_t>(m_out.m_args.size());
        out_len = static_cast<uint32_t>(args.size());
        for (size_t i = 0; i < args.size(); i++) {
            uint32_t slot = 0;
            if (!record_arg(args[i], slot)) return false;
            m_out.m_args.push_back(slot);
        }
        return true;
    }

    uint32_t add_call_site(name const & fn) {
        uint32_t idx = static_cast<uint32_t>(m_out.m_call_sites.size());
        m_out.m_call_sites.push_back(call_site{fn.raw()});
        return idx;
    }

    uint32_t add_lit64(uint64_t val) {
        uint32_t idx = static_cast<uint32_t>(m_out.m_lits.size());
        m_out.m_lits.push_back(val);
        return idx;
    }

    bool compile_body(fn_body const & b0, bool allow_self_tail) {
        fn_body const * bp = &b0;
        while (true) {
            fn_body const & b = *bp;
            switch (fn_body_tag(b)) {
            case fn_body_kind::VDecl: {
                expr const & e = fn_body_vdecl_expr(b);
                fn_body const & cont = fn_body_vdecl_cont(b);
                type vty = fn_body_vdecl_type(b);
                uint32_t dst = 0;
                if (!record_var(fn_body_vdecl_var(b), dst)) return false;

                if (allow_self_tail &&
                    fn_body_tag(cont) == fn_body_kind::Ret &&
                    expr_tag(e) == expr_kind::FAp &&
                    !arg_is_irrelevant(fn_body_ret_arg(cont)) &&
                    arg_var_id(fn_body_ret_arg(cont)) == fn_body_vdecl_var(b) &&
                    lean_name_eq(expr_fap_fun(e).raw(), m_self_fn)) {
                    array_ref<arg> const & fargs = expr_fap_args(e);
                    if (fargs.size() == m_out.m_arity) {
                        uint32_t aoff = 0, alen = 0;
                        if (!append_args(fargs, aoff, alen)) return false;
                        m_out.m_code.push_back(bc_inst{bc_op::TailSelfCall, 0, static_cast<uint16_t>(alen), 0, aoff, 0});
                        return true;
                    }
                }

                if (!compile_expr(e, vty, dst)) return false;
                bp = &cont;
                break;
            }
            case fn_body_kind::JDecl: {
                nat const & jid_nat = fn_body_jdecl_id(b);
                if (!jid_nat.is_small()) return false;
                size_t jid = jid_nat.get_small_value();
                if (jid > 65536) return false;
                array_ref<param> const & jps = fn_body_jdecl_params(b);
                uint32_t poff = static_cast<uint32_t>(m_out.m_args.size());
                uint32_t plen = static_cast<uint32_t>(jps.size());
                for (size_t i = 0; i < jps.size(); i++) {
                    uint32_t pslot = 0;
                    if (!record_var(param_var(jps[i]), pslot)) return false;
                    m_out.m_args.push_back(pslot);
                }
                size_t jp_idx = m_jps.size();
                m_jps.push_back(jp_info{poff, plen, INVALID_PC, {}});
                if (jid >= m_jp_scope.size())
                    m_jp_scope.resize(jid + 1, 0);
                m_jp_scope[jid] = jp_idx + 1;
                m_pending.push_back(pending_jp{jp_idx, &fn_body_jdecl_body(b), m_jp_scope});
                bp = &fn_body_jdecl_cont(b);
                break;
            }
            case fn_body_kind::Set: {
                uint32_t tv = 0, av = 0;
                if (!record_var(fn_body_set_var(b), tv)) return false;
                if (!record_arg(fn_body_set_arg(b), av)) return false;
                size_t idx = fn_body_set_idx(b).get_small_value();
                m_out.m_code.push_back(bc_inst{bc_op::Set, 0, 0, tv, av, static_cast<uint32_t>(idx)});
                bp = &fn_body_set_cont(b);
                break;
            }
            case fn_body_kind::SetTag: {
                uint32_t tv = 0;
                if (!record_var(fn_body_set_tag_var(b), tv)) return false;
                size_t cidx = fn_body_set_tag_cidx(b).get_small_value();
                if (cidx > UINT16_MAX) return false;
                m_out.m_code.push_back(bc_inst{bc_op::SetTag, 0, static_cast<uint16_t>(cidx), tv, 0, 0});
                bp = &fn_body_set_tag_cont(b);
                break;
            }
            case fn_body_kind::USet: {
                uint32_t tv = 0, sv = 0;
                if (!record_var(fn_body_uset_target(b), tv)) return false;
                if (!record_var(fn_body_uset_source(b), sv)) return false;
                size_t idx = fn_body_uset_idx(b).get_small_value();
                m_out.m_code.push_back(bc_inst{bc_op::USet, 0, 0, tv, sv, static_cast<uint32_t>(idx)});
                bp = &fn_body_uset_cont(b);
                break;
            }
            case fn_body_kind::SSet: {
                uint32_t tv = 0, sv = 0;
                if (!record_var(fn_body_sset_target(b), tv)) return false;
                if (!record_var(fn_body_sset_source(b), sv)) return false;
                size_t off = fn_body_sset_idx(b).get_small_value() * sizeof(void *) +
                             fn_body_sset_offset(b).get_small_value();
                m_out.m_code.push_back(bc_inst{bc_op::SSet, static_cast<uint8_t>(fn_body_sset_type(b)), 0, tv, sv, static_cast<uint32_t>(off)});
                bp = &fn_body_sset_cont(b);
                break;
            }
            case fn_body_kind::Inc: {
                uint32_t v = 0;
                if (!record_var(fn_body_inc_var(b), v)) return false;
                size_t n = fn_body_inc_val(b).get_small_value();
                if (n > UINT32_MAX) return false;
                if (n == 1)
                    m_out.m_code.push_back(bc_inst{bc_op::Inc1, 0, 0, v, 0, 0});
                else
                    m_out.m_code.push_back(bc_inst{bc_op::IncN, 0, 0, v, 0, static_cast<uint32_t>(n)});
                bp = &fn_body_inc_cont(b);
                break;
            }
            case fn_body_kind::Dec: {
                uint32_t v = 0;
                if (!record_var(fn_body_dec_var(b), v)) return false;
                size_t n = fn_body_dec_val(b).get_small_value();
                if (n > UINT32_MAX) return false;
                if (n == 1)
                    m_out.m_code.push_back(bc_inst{bc_op::Dec1, 0, 0, v, 0, 0});
                else
                    m_out.m_code.push_back(bc_inst{bc_op::DecN, 0, 0, v, 0, static_cast<uint32_t>(n)});
                bp = &fn_body_dec_cont(b);
                break;
            }
            case fn_body_kind::Del: {
                uint32_t v = 0;
                if (!record_var(fn_body_del_var(b), v)) return false;
                m_out.m_code.push_back(bc_inst{bc_op::Del, 0, 0, v, 0, 0});
                bp = &fn_body_del_cont(b);
                break;
            }
            case fn_body_kind::Case: {
                uint32_t v = 0;
                if (!record_var(fn_body_case_var(b), v)) return false;
                uint8_t is_sc = type_is_scalar(fn_body_case_var_type(b)) ? 1 : 0;
                array_ref<alt_core> const & alts = fn_body_case_alts(b);

                bool has_default = false;
                size_t default_alt_idx = 0;
                size_t max_tag = 0;
                bool can_dense = true;
                size_t num_ctors = 0;
                for (size_t i = 0; i < alts.size(); i++) {
                    alt_core const & a = alts[i];
                    if (alt_core_tag(a) == alt_core_kind::Ctor) {
                        size_t t = ctor_info_tag(alt_core_ctor_info(a)).get_small_value();
                        if (t >= 32) can_dense = false;
                        else if (t > max_tag) max_tag = t;
                        num_ctors++;
                    } else {
                        if (!has_default) {
                            has_default = true;
                            default_alt_idx = i;
                        }
                    }
                }
                if (num_ctors == 0) can_dense = false;

                size_t case_pc = m_out.m_code.size();
                if (can_dense) {
                    uint32_t tbl_off = static_cast<uint32_t>(m_out.m_jump_table.size());
                    uint16_t tbl_len = static_cast<uint16_t>(max_tag + 1);
                    m_out.m_jump_table.resize(tbl_off + tbl_len, INVALID_PC);
                    m_out.m_code.push_back(bc_inst{bc_op::CaseDense, is_sc, tbl_len, INVALID_PC, v, tbl_off});

                    std::vector<size_t> saved_scope = m_jp_scope;
                    uint32_t def_pc = INVALID_PC;
                    if (has_default) {
                        m_jp_scope = saved_scope;
                        def_pc = static_cast<uint32_t>(m_out.m_code.size());
                        if (!compile_body(alt_core_default_cont(alts[default_alt_idx]), allow_self_tail)) return false;
                    }
                    m_out.m_code[case_pc].dst = def_pc;
                    for (uint16_t t = 0; t < tbl_len; t++)
                        m_out.m_jump_table[tbl_off + t] = def_pc;
                    uint8_t seen[32] = {};
                    for (size_t i = 0; i < alts.size(); i++) {
                        alt_core const & a = alts[i];
                        if (alt_core_tag(a) == alt_core_kind::Ctor) {
                            size_t t = ctor_info_tag(alt_core_ctor_info(a)).get_small_value();
                            if (seen[t]) continue;
                            seen[t] = 1;
                            m_jp_scope = saved_scope;
                            uint32_t target_pc = static_cast<uint32_t>(m_out.m_code.size());
                            m_out.m_jump_table[tbl_off + t] = target_pc;
                            if (!compile_body(alt_core_ctor_cont(a), allow_self_tail)) return false;
                        } else {
                            break;
                        }
                    }
                    m_jp_scope = std::move(saved_scope);
                } else {
                    uint32_t tbl_off = static_cast<uint32_t>(m_out.m_sparse_alts.size());
                    size_t active_ctors = 0;
                    for (size_t i = 0; i < alts.size(); i++) {
                        if (alt_core_tag(alts[i]) == alt_core_kind::Ctor) active_ctors++;
                        else break;
                    }
                    if (active_ctors > UINT16_MAX) return false;
                    m_out.m_sparse_alts.resize(tbl_off + active_ctors, sparse_alt{0, INVALID_PC});
                    m_out.m_code.push_back(bc_inst{bc_op::CaseSparse, is_sc, static_cast<uint16_t>(active_ctors), INVALID_PC, v, tbl_off});

                    std::vector<size_t> saved_scope = m_jp_scope;
                    size_t ci = 0;
                    for (size_t i = 0; i < alts.size(); i++) {
                        alt_core const & a = alts[i];
                        m_jp_scope = saved_scope;
                        uint32_t target_pc = static_cast<uint32_t>(m_out.m_code.size());
                        if (alt_core_tag(a) == alt_core_kind::Ctor) {
                            uint32_t tag = static_cast<uint32_t>(ctor_info_tag(alt_core_ctor_info(a)).get_small_value());
                            m_out.m_sparse_alts[tbl_off + ci++] = sparse_alt{tag, target_pc};
                            if (!compile_body(alt_core_ctor_cont(a), allow_self_tail)) return false;
                        } else {
                            m_out.m_code[case_pc].dst = target_pc;
                            if (!compile_body(alt_core_default_cont(a), allow_self_tail)) return false;
                            break;
                        }
                    }
                    m_jp_scope = std::move(saved_scope);
                }
                return true;
            }
            case fn_body_kind::Ret: {
                uint32_t av = 0;
                if (!record_arg(fn_body_ret_arg(b), av)) return false;
                m_out.m_code.push_back(bc_inst{bc_op::Ret, 0, 0, 0, av, 0});
                return true;
            }
            case fn_body_kind::Jmp: {
                nat const & jid_nat = fn_body_jmp_jp(b);
                if (!jid_nat.is_small()) return false;
                size_t jid = jid_nat.get_small_value();
                if (jid >= m_jp_scope.size() || m_jp_scope[jid] == 0) return false;
                size_t jp_idx = m_jp_scope[jid] - 1;
                jp_info & ji = m_jps[jp_idx];
                array_ref<arg> const & jargs = fn_body_jmp_args(b);
                if (jargs.size() != ji.m_num_params) return false;
                uint32_t aoff = 0, alen = 0;
                if (!append_args(jargs, aoff, alen)) return false;
                uint32_t jmp_pc = static_cast<uint32_t>(m_out.m_code.size());
                m_out.m_code.push_back(bc_inst{bc_op::Jmp, 0, static_cast<uint16_t>(alen), ji.m_target_pc, aoff, ji.m_param_off});
                if (ji.m_target_pc == INVALID_PC)
                    ji.m_patch_pcs.push_back(jmp_pc);
                return true;
            }
            case fn_body_kind::Unreachable:
                m_out.m_code.push_back(bc_inst{bc_op::Unreachable, 0, 0, 0, 0, 0});
                return true;
            }
        }
    }

    bool compile_expr(expr const & e, type t, uint32_t dst) {
        switch (expr_tag(e)) {
        case expr_kind::Ctor: {
            ctor_info const & ci = expr_ctor_info(e);
            size_t tag = ctor_info_tag(ci).get_small_value();
            size_t num_objs = ctor_info_size(ci).get_small_value();
            size_t usize = ctor_info_usize(ci).get_small_value();
            size_t ssize = ctor_info_ssize(ci).get_small_value();
            size_t scalar_sz = usize * sizeof(void*) + ssize;
            array_ref<arg> const & cargs = expr_ctor_args(e);
            if (num_objs == 0 && scalar_sz == 0) {
                m_out.m_code.push_back(bc_inst{bc_op::CtorEmpty, 0, static_cast<uint16_t>(tag), dst, 0, 0});
            } else if (num_objs == 1 && cargs.size() == 1 && scalar_sz <= 255) {
                uint32_t a0 = 0;
                if (!record_arg(cargs[0], a0)) return false;
                m_out.m_code.push_back(bc_inst{bc_op::Ctor1, static_cast<uint8_t>(scalar_sz), static_cast<uint16_t>(tag), dst, a0, 0});
            } else if (num_objs == 2 && cargs.size() == 2 && scalar_sz <= 255) {
                uint32_t a0 = 0, a1 = 0;
                if (!record_arg(cargs[0], a0) || !record_arg(cargs[1], a1)) return false;
                m_out.m_code.push_back(bc_inst{bc_op::Ctor2, static_cast<uint8_t>(scalar_sz), static_cast<uint16_t>(tag), dst, a0, a1});
            } else {
                uint32_t aoff = 0, alen = 0;
                if (!append_args(cargs, aoff, alen)) return false;
                uint32_t aux_idx = static_cast<uint32_t>(m_out.m_ctor_aux.size());
                m_out.m_ctor_aux.push_back(ctor_aux{aoff, alen, static_cast<uint32_t>(num_objs), static_cast<uint32_t>(scalar_sz)});
                m_out.m_code.push_back(bc_inst{bc_op::Ctor, 0, static_cast<uint16_t>(tag), dst, aux_idx, 0});
            }
            return true;
        }
        case expr_kind::Reset: {
            uint32_t ov = 0;
            if (!record_var(expr_reset_obj(e), ov)) return false;
            size_t num_objs = expr_reset_num_objs(e).get_small_value();
            m_out.m_code.push_back(bc_inst{bc_op::Reset, 0, 0, dst, ov, static_cast<uint32_t>(num_objs)});
            return true;
        }
        case expr_kind::Reuse: {
            uint32_t ov = 0;
            if (!record_var(expr_reuse_obj(e), ov)) return false;
            ctor_info const & ci = expr_reuse_ctor(e);
            size_t tag = ctor_info_tag(ci).get_small_value();
            size_t num_objs = ctor_info_size(ci).get_small_value();
            size_t usize = ctor_info_usize(ci).get_small_value();
            size_t ssize = ctor_info_ssize(ci).get_small_value();
            uint8_t upd = expr_reuse_update_header(e) ? 1 : 0;
            uint32_t aoff = 0, alen = 0;
            if (!append_args(expr_reuse_args(e), aoff, alen)) return false;
            uint32_t aux_idx = static_cast<uint32_t>(m_out.m_ctor_aux.size());
            m_out.m_ctor_aux.push_back(ctor_aux{aoff, alen, static_cast<uint32_t>(num_objs), static_cast<uint32_t>(usize * sizeof(void*) + ssize)});
            m_out.m_code.push_back(bc_inst{bc_op::Reuse, upd, static_cast<uint16_t>(tag), dst, ov, aux_idx});
            return true;
        }
        case expr_kind::Proj: {
            uint32_t ov = 0;
            if (!record_var(expr_proj_obj(e), ov)) return false;
            size_t idx = expr_proj_idx(e).get_small_value();
            m_out.m_code.push_back(bc_inst{bc_op::Proj, 0, 0, dst, ov, static_cast<uint32_t>(idx)});
            return true;
        }
        case expr_kind::UProj: {
            uint32_t ov = 0;
            if (!record_var(expr_uproj_obj(e), ov)) return false;
            size_t idx = expr_uproj_idx(e).get_small_value();
            m_out.m_code.push_back(bc_inst{bc_op::UProj, 0, 0, dst, ov, static_cast<uint32_t>(idx)});
            return true;
        }
        case expr_kind::SProj: {
            uint32_t ov = 0;
            if (!record_var(expr_sproj_obj(e), ov)) return false;
            size_t off = expr_sproj_idx(e).get_small_value() * sizeof(void *) +
                         expr_sproj_offset(e).get_small_value();
            m_out.m_code.push_back(bc_inst{bc_op::SProj, static_cast<uint8_t>(t), 0, dst, ov, static_cast<uint32_t>(off)});
            return true;
        }
        case expr_kind::FAp: {
            array_ref<arg> const & fargs = expr_fap_args(e);
            uint32_t cs = add_call_site(expr_fap_fun(e));
            if (fargs.size() == 0) {
                m_out.m_code.push_back(bc_inst{bc_op::Load, static_cast<uint8_t>(t), 0, dst, cs, 0});
            } else {
                uint32_t aoff = 0, alen = 0;
                if (!append_args(fargs, aoff, alen)) return false;
                m_out.m_code.push_back(bc_inst{bc_op::FAp, 0, static_cast<uint16_t>(alen), dst, cs, aoff});
            }
            return true;
        }
        case expr_kind::PAp: {
            uint32_t cs = add_call_site(expr_pap_fun(e));
            uint32_t aoff = 0, alen = 0;
            if (!append_args(expr_pap_args(e), aoff, alen)) return false;
            m_out.m_code.push_back(bc_inst{bc_op::PAp, 0, static_cast<uint16_t>(alen), dst, cs, aoff});
            return true;
        }
        case expr_kind::Ap: {
            uint32_t fv = 0;
            if (!record_var(expr_ap_fun(e), fv)) return false;
            uint32_t aoff = 0, alen = 0;
            if (!append_args(expr_ap_args(e), aoff, alen)) return false;
            m_out.m_code.push_back(bc_inst{bc_op::Ap, 0, static_cast<uint16_t>(alen), dst, fv, aoff});
            return true;
        }
        case expr_kind::Box: {
            uint32_t ov = 0;
            if (!record_var(expr_box_obj(e), ov)) return false;
            m_out.m_code.push_back(bc_inst{bc_op::Box, static_cast<uint8_t>(expr_box_type(e)), 0, dst, ov, 0});
            return true;
        }
        case expr_kind::Unbox: {
            uint32_t ov = 0;
            if (!record_var(expr_unbox_obj(e), ov)) return false;
            m_out.m_code.push_back(bc_inst{bc_op::Unbox, static_cast<uint8_t>(t), 0, dst, ov, 0});
            return true;
        }
        case expr_kind::Lit: {
            lit_val const & lv = expr_lit_val(e);
            if (lit_val_tag(lv) == lit_val_kind::Num) {
                nat const & n = lit_val_num(lv);
                switch (t) {
                case type::Float: {
                    lean_inc(n.raw());
                    double d = lean_float_of_nat(n.raw());
                    uint64_t bits = 0;
                    std::memcpy(&bits, &d, sizeof(d));
                    m_out.m_code.push_back(bc_inst{bc_op::LitF64, 0, 0, dst, add_lit64(bits), 0});
                    return true;
                }
                case type::Float32: {
                    lean_inc(n.raw());
                    float f = lean_float32_of_nat(n.raw());
                    uint32_t bits = 0;
                    std::memcpy(&bits, &f, sizeof(f));
                    m_out.m_code.push_back(bc_inst{bc_op::LitF32, 0, 0, dst, bits, 0});
                    return true;
                }
                case type::UInt8:
                case type::UInt16:
                case type::UInt32:
                case type::USize: {
                    uint64_t v = lean_usize_of_nat(n.raw());
                    if (v <= 0xFFFFFFFFULL)
                        m_out.m_code.push_back(bc_inst{bc_op::LitSmallU64, 0, 0, dst, static_cast<uint32_t>(v), 0});
                    else
                        m_out.m_code.push_back(bc_inst{bc_op::LitU64, 0, 0, dst, add_lit64(v), 0});
                    return true;
                }
                case type::UInt64: {
                    uint64_t v = lean_uint64_of_nat(n.raw());
                    if (v <= 0xFFFFFFFFULL)
                        m_out.m_code.push_back(bc_inst{bc_op::LitSmallU64, 0, 0, dst, static_cast<uint32_t>(v), 0});
                    else
                        m_out.m_code.push_back(bc_inst{bc_op::LitU64, 0, 0, dst, add_lit64(v), 0});
                    return true;
                }
                case type::Object:
                case type::Tagged:
                case type::TObject:
                    m_out.m_lit_refs.push_back(n);
                    m_out.m_code.push_back(bc_inst{bc_op::LitObj, 0, 0, dst, add_lit64(reinterpret_cast<uintptr_t>(n.raw())), 0});
                    return true;
                default:
                    return false;
                }
            } else {
                string_ref const & s = lit_val_str(lv);
                m_out.m_lit_refs.push_back(s);
                m_out.m_code.push_back(bc_inst{bc_op::LitObj, 0, 0, dst, add_lit64(reinterpret_cast<uintptr_t>(s.raw())), 0});
                return true;
            }
        }
        case expr_kind::IsShared: {
            uint32_t ov = 0;
            if (!record_var(expr_is_shared_obj(e), ov)) return false;
            m_out.m_code.push_back(bc_inst{bc_op::IsShared, 0, 0, dst, ov, 0});
            return true;
        }
        case expr_kind::IsTaggedPtr: {
            uint32_t ov = 0;
            if (!record_var(expr_is_tagged_ptr_obj(e), ov)) return false;
            m_out.m_code.push_back(bc_inst{bc_op::IsTaggedPtr, 0, 0, dst, ov, 0});
            return true;
        }
        }
        return false;
    }

    bool compile(decl const & d) {
        if (decl_tag(d) != decl_kind::Fun) return false;
        array_ref<param> const & ps = decl_params(d);
        m_out.m_fn_raw = decl_fun_id(d).raw();
        m_out.m_arity = static_cast<uint32_t>(ps.size());
        m_out.m_frame_size = m_out.m_arity;
        m_out.m_ret_type = decl_type(d);
        for (size_t i = 0; i < ps.size(); i++) {
            var_id const & pv = param_var(ps[i]);
            if (!pv.is_small() || pv.get_small_value() != i + 1)
                return false;
        }
        if (!compile_body(decl_fun_body(d), true))
            return false;
        for (size_t idx = 0; idx < m_pending.size(); idx++) {
            size_t jp_idx = m_pending[idx].m_jp_idx;
            fn_body const * body = m_pending[idx].m_body;
            m_jp_scope = m_pending[idx].m_scope_snapshot;
            uint32_t start_pc = static_cast<uint32_t>(m_out.m_code.size());
            m_jps[jp_idx].m_target_pc = start_pc;
            for (uint32_t patch_pc : m_jps[jp_idx].m_patch_pcs) {
                m_out.m_code[patch_pc].dst = start_pc;
            }
            if (!compile_body(*body, true))
                return false;
        }
        m_out.m_code.shrink_to_fit();
        m_out.m_args.shrink_to_fit();
        m_out.m_ctor_aux.shrink_to_fit();
        m_out.m_jump_table.shrink_to_fit();
        m_out.m_sparse_alts.shrink_to_fit();
        m_out.m_call_sites.shrink_to_fit();
        m_out.m_lits.shrink_to_fit();
        m_out.m_lit_refs.shrink_to_fit();
        m_out.m_valid = true;
        return true;
    }
};

static std::unique_ptr<compiled_fn> compile_decl(decl const & d) {
    auto fn = std::make_unique<compiled_fn>();
    fn->m_decl = d;
    bc_compiler comp(*fn, decl_fun_id(d).raw());
    comp.compile(d);
    return fn;
}

// =======================================
// Environment immutable import key & compact 2-slot thread-local LRU cache

// The header owns the imported compacted regions. Symbol reuse also checks the exact IR
// declaration returned for the current visibility by lean_ir_find_env_decl.
extern "C" obj_res l_Lean_Environment_header(b_obj_arg env);
struct env_import_key {
    object_ref m_header;
    bool m_prefer_native = false;

    bool operator==(env_import_key const & o) const {
        return m_header.raw() == o.m_header.raw() && m_prefer_native == o.m_prefer_native;
    }
};

struct env_cache_bucket {
    env_import_key m_key;
    bool m_has_key = false;
    uint64_t m_last_use = 0;

    std::deque<symbol_info>      m_symbol_pool;
    flat_ptr_map<symbol_info *>  m_imported_symbols;

    std::deque<std::unique_ptr<compiled_fn>> m_stub_compiled_pool;
    flat_ptr_map<compiled_fn *>              m_stub_compiled_by_decl;
    size_t m_compiled_bytes = 0;

    static constexpr size_t MAX_COMPILED_BYTES = 2 * 1024 * 1024;
    static constexpr size_t MAX_IMPORTED_SYMBOLS = 16384;

    void clear() {
        m_imported_symbols.clear();
        m_symbol_pool.clear();
        m_stub_compiled_by_decl.clear();
        m_stub_compiled_pool.clear();
        m_compiled_bytes = 0;
        m_has_key = false;
        m_last_use = 0;
        m_key = env_import_key{};
    }

    void reset_for_key(env_import_key const & key, uint64_t tick) {
        clear();
        m_key = key;
        m_has_key = true;
        m_last_use = tick;
    }
};

struct tl_interp_cache;
static std::mutex * g_tl_caches_mutex = nullptr;
static std::vector<tl_interp_cache *> * g_tl_caches = nullptr;

struct frame {
    object * m_fn;
    size_t   m_arg_bp;
    size_t   m_jp_bp;
};

struct tl_interp_cache {
    static constexpr size_t NUM_BUCKETS = 2;
    env_cache_bucket             m_buckets[NUM_BUCKETS];
    uint64_t                     m_tick = 0;
    std::vector<value>           m_arg_stack;
    std::vector<fn_body const *> m_jp_stack;
    std::vector<frame>           m_call_stack;
    bool                         m_registered = false;

    tl_interp_cache() {
        m_arg_stack.reserve(256);
        m_call_stack.reserve(64);
        if (g_tl_caches_mutex && g_tl_caches) {
            std::lock_guard<std::mutex> lk(*g_tl_caches_mutex);
            g_tl_caches->push_back(this);
            m_registered = true;
        }
    }

    void clear_all() {
        for (size_t i = 0; i < NUM_BUCKETS; i++)
            m_buckets[i].clear();
    }

    env_cache_bucket * acquire_bucket(env_import_key const & key, bool can_evict) {
        uint64_t t = ++m_tick;
        for (size_t i = 0; i < NUM_BUCKETS; i++) {
            if (m_buckets[i].m_has_key && m_buckets[i].m_key == key) {
                m_buckets[i].m_last_use = t;
                return &m_buckets[i];
            }
        }
        // Prefer an empty bucket (safe even when nested!)
        for (size_t i = 0; i < NUM_BUCKETS; i++) {
            if (!m_buckets[i].m_has_key) {
                m_buckets[i].reset_for_key(key, t);
                return &m_buckets[i];
            }
        }
        if (!can_evict) return nullptr;
        size_t victim = 0;
        for (size_t i = 1; i < NUM_BUCKETS; i++) {
            if (m_buckets[i].m_last_use < m_buckets[victim].m_last_use)
                victim = i;
        }
        m_buckets[victim].reset_for_key(key, t);
        return &m_buckets[victim];
    }

    ~tl_interp_cache() {
        if (m_registered && g_tl_caches_mutex && g_tl_caches) {
            std::lock_guard<std::mutex> lk(*g_tl_caches_mutex);
            auto it = std::find(g_tl_caches->begin(), g_tl_caches->end(), this);
            if (it != g_tl_caches->end()) g_tl_caches->erase(it);
        }
        clear_all();
    }
};

static thread_local tl_interp_cache g_tl_cache;

class interpreter;
LEAN_THREAD_PTR(interpreter, g_interpreter);

// =======================================
// Typed direct unboxed call helpers

template<typename Ret>
static inline Ret call_all_obj_n(void * fn, unsigned n, object ** a) {
    switch (n) {
    case 1:  return reinterpret_cast<Ret(*)(object*)>(fn)(a[0]);
    case 2:  return reinterpret_cast<Ret(*)(object*,object*)>(fn)(a[0], a[1]);
    case 3:  return reinterpret_cast<Ret(*)(object*,object*,object*)>(fn)(a[0], a[1], a[2]);
    case 4:  return reinterpret_cast<Ret(*)(object*,object*,object*,object*)>(fn)(a[0], a[1], a[2], a[3]);
    case 5:  return reinterpret_cast<Ret(*)(object*,object*,object*,object*,object*)>(fn)(a[0], a[1], a[2], a[3], a[4]);
    case 6:  return reinterpret_cast<Ret(*)(object*,object*,object*,object*,object*,object*)>(fn)(a[0], a[1], a[2], a[3], a[4], a[5]);
    case 7:  return reinterpret_cast<Ret(*)(object*,object*,object*,object*,object*,object*,object*)>(fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6]);
    case 8:  return reinterpret_cast<Ret(*)(object*,object*,object*,object*,object*,object*,object*,object*)>(fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
    case 9:  return reinterpret_cast<Ret(*)(object*,object*,object*,object*,object*,object*,object*,object*,object*)>(fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]);
    case 10: return reinterpret_cast<Ret(*)(object*,object*,object*,object*,object*,object*,object*,object*,object*,object*)>(fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9]);
    case 11: return reinterpret_cast<Ret(*)(object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*)>(fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10]);
    case 12: return reinterpret_cast<Ret(*)(object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*)>(fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11]);
    case 13: return reinterpret_cast<Ret(*)(object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*)>(fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12]);
    case 14: return reinterpret_cast<Ret(*)(object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*)>(fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13]);
    case 15: return reinterpret_cast<Ret(*)(object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*)>(fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14]);
    case 16: return reinterpret_cast<Ret(*)(object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*,object*)>(fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15]);
    default: lean_unreachable();
    }
}

template<typename... Args>
static inline value invoke_typed_ret(void * fn, type ret, Args... args) {
    switch (ret) {
    case type::Object:
    case type::Tagged:
    case type::TObject:
    case type::Irrelevant:
    case type::Void:
        return reinterpret_cast<object*(*)(Args...)>(fn)(args...);
    case type::UInt8:
        return static_cast<uint64>(reinterpret_cast<uint8_t(*)(Args...)>(fn)(args...));
    case type::UInt16:
        return static_cast<uint64>(reinterpret_cast<uint16_t(*)(Args...)>(fn)(args...));
    case type::UInt32:
        return static_cast<uint64>(reinterpret_cast<uint32_t(*)(Args...)>(fn)(args...));
    case type::UInt64:
        return static_cast<uint64>(reinterpret_cast<uint64_t(*)(Args...)>(fn)(args...));
    case type::USize:
        return static_cast<uint64>(reinterpret_cast<size_t(*)(Args...)>(fn)(args...));
    case type::Float:
        return value::from_float(reinterpret_cast<double(*)(Args...)>(fn)(args...));
    case type::Float32:
        return value::from_float32(reinterpret_cast<float(*)(Args...)>(fn)(args...));
    default:
        lean_unreachable();
    }
}

static direct_abi classify_direct_abi(symbol_info & si) {
    if (!si.m_unboxed_addr || si.m_is_extern || si.m_arity > 16 || si.m_ret_type == type::Void) return direct_abi::None;
    switch (si.m_ret_type) {
    case type::Object: case type::Tagged: case type::TObject: case type::Irrelevant: case type::Void:
    case type::UInt8: case type::UInt16: case type::UInt32: case type::UInt64: case type::USize:
    case type::Float: case type::Float32:
        break;
    default:
        return direct_abi::None;
    }
    uint8_t live = 0;
    type live_t[16];
    for (size_t i = 0; i < si.m_arity; i++) {
        type pt = si.get_param_type(i);
        if (pt == type::Void) continue;
        if (live >= 16) return direct_abi::None;
        if (pt == type::Struct || pt == type::Union) return direct_abi::None;
        si.m_live_idx[live] = static_cast<uint8_t>(i);
        live_t[live] = pt;
        live++;
    }
    si.m_live_arity = live;
    if (live == 0) return direct_abi::None;

    bool all_obj = true;
    for (uint8_t i = 0; i < live; i++) {
        if (!type_is_obj_repr(live_t[i])) {
            all_obj = false;
            break;
        }
    }
    if (all_obj) return direct_abi::AllObj;

    auto is_o = [](type t) { return type_is_obj_repr(t); };
    if (live == 1) {
        if (live_t[0] == type::UInt8) return direct_abi::P1_U8;
        if (live_t[0] == type::UInt32) return direct_abi::P1_U32;
        if (live_t[0] == type::UInt64) return direct_abi::P1_U64;
        if (live_t[0] == type::USize) return direct_abi::P1_USize;
    } else if (live == 2) {
        if (is_o(live_t[0]) && live_t[1] == type::UInt8) return direct_abi::P2_Obj_U8;
        if (live_t[0] == type::UInt8 && is_o(live_t[1])) return direct_abi::P2_U8_Obj;
        if (is_o(live_t[0]) && live_t[1] == type::USize) return direct_abi::P2_Obj_USize;
        if (live_t[0] == type::USize && is_o(live_t[1])) return direct_abi::P2_USize_Obj;
        if (is_o(live_t[0]) && live_t[1] == type::UInt64) return direct_abi::P2_Obj_U64;
        if (live_t[0] == type::UInt64 && is_o(live_t[1])) return direct_abi::P2_U64_Obj;
        if (is_o(live_t[0]) && live_t[1] == type::UInt32) return direct_abi::P2_Obj_U32;
        if (live_t[0] == type::UInt32 && is_o(live_t[1])) return direct_abi::P2_U32_Obj;
        if (live_t[0] == type::UInt8 && live_t[1] == type::UInt8) return direct_abi::P2_U8_U8;
        if (live_t[0] == type::USize && live_t[1] == type::USize) return direct_abi::P2_USize_USize;
        if (live_t[0] == type::UInt64 && live_t[1] == type::UInt64) return direct_abi::P2_U64_U64;
        if (live_t[0] == type::UInt32 && live_t[1] == type::UInt32) return direct_abi::P2_U32_U32;
    } else if (live == 3) {
        if (is_o(live_t[0]) && is_o(live_t[1]) && live_t[2] == type::UInt8) return direct_abi::P3_Obj_Obj_U8;
        if (is_o(live_t[0]) && live_t[1] == type::UInt8 && is_o(live_t[2])) return direct_abi::P3_Obj_U8_Obj;
        if (is_o(live_t[0]) && is_o(live_t[1]) && live_t[2] == type::USize) return direct_abi::P3_Obj_Obj_USize;
        if (is_o(live_t[0]) && live_t[1] == type::USize && is_o(live_t[2])) return direct_abi::P3_Obj_USize_Obj;
        if (is_o(live_t[0]) && is_o(live_t[1]) && live_t[2] == type::UInt64) return direct_abi::P3_Obj_Obj_U64;
        if (is_o(live_t[0]) && live_t[1] == type::UInt8 && live_t[2] == type::UInt8) return direct_abi::P3_Obj_U8_U8;
    }
    return direct_abi::None;
}

static void try_match_intrinsic(symbol_info & si, name const & fn) {
    if (!si.m_is_extern || si.m_arity > UINT8_MAX || !g_intrinsics) return;
    auto it = g_intrinsics->find(fn);
    if (it == g_intrinsics->end()) return;
    intrinsic_spec const & sp = it->second;
    if (!ir_type_matches_spec(si.m_ret_type, sp.m_ret_type)) return;
    uint8_t live = 0;
    uint8_t idxs[3] = {0, 0, 0};
    for (size_t i = 0; i < si.m_arity; i++) {
        type pt = si.get_param_type(i);
        if (pt == type::Irrelevant || pt == type::Void) continue;
        if (live >= sp.m_n_live) return;
        if (!ir_type_matches_spec(pt, sp.m_live_types[live])) return;
        if (sp.m_live_borrow[live] != 2) {
            bool b = si.get_param_borrow(i);
            if (b != (sp.m_live_borrow[live] != 0)) return;
        }
        idxs[live] = static_cast<uint8_t>(i);
        live++;
    }
    if (live != sp.m_n_live) return;
    si.m_intrinsic = sp.m_id;
    si.m_intr_arg_idx[0] = idxs[0];
    si.m_intr_arg_idx[1] = idxs[1];
    si.m_intr_arg_idx[2] = idxs[2];
}

static inline value exec_intrinsic(intrinsic_id id, value v0, value v1, value v2) {
    switch (id) {
    case intrinsic_id::USizeAdd:      return lean_usize_add(v0.m_num, v1.m_num);
    case intrinsic_id::USizeSub:      return lean_usize_sub(v0.m_num, v1.m_num);
    case intrinsic_id::USizeMul:      return lean_usize_mul(v0.m_num, v1.m_num);
    case intrinsic_id::USizeDiv:      return lean_usize_div(v0.m_num, v1.m_num);
    case intrinsic_id::USizeMod:      return lean_usize_mod(v0.m_num, v1.m_num);
    case intrinsic_id::USizeLand:     return lean_usize_land(v0.m_num, v1.m_num);
    case intrinsic_id::USizeLor:      return lean_usize_lor(v0.m_num, v1.m_num);
    case intrinsic_id::USizeXor:      return lean_usize_xor(v0.m_num, v1.m_num);
    case intrinsic_id::USizeShl:      return lean_usize_shift_left(v0.m_num, v1.m_num);
    case intrinsic_id::USizeShr:      return lean_usize_shift_right(v0.m_num, v1.m_num);
    case intrinsic_id::USizeCompl:    return lean_usize_complement(v0.m_num);
    case intrinsic_id::USizeNeg:      return lean_usize_neg(v0.m_num);
    case intrinsic_id::USizeDecEq:    return lean_usize_dec_eq(v0.m_num, v1.m_num);
    case intrinsic_id::USizeDecLt:    return lean_usize_dec_lt(v0.m_num, v1.m_num);
    case intrinsic_id::USizeDecLe:    return lean_usize_dec_le(v0.m_num, v1.m_num);
    case intrinsic_id::USizeOfNat:    return lean_usize_of_nat(v0.m_obj);
    case intrinsic_id::USizeToNat:    return lean_usize_to_nat(v0.m_num);
    case intrinsic_id::USizeToUInt64: return lean_usize_to_uint64(v0.m_num);
    case intrinsic_id::USizeToUInt32: return lean_usize_to_uint32(v0.m_num);
    case intrinsic_id::USizeToUInt16: return lean_usize_to_uint16(v0.m_num);
    case intrinsic_id::USizeToUInt8:  return lean_usize_to_uint8(v0.m_num);
    case intrinsic_id::UInt64Add:      return lean_uint64_add(v0.m_num, v1.m_num);
    case intrinsic_id::UInt64Sub:      return lean_uint64_sub(v0.m_num, v1.m_num);
    case intrinsic_id::UInt64Mul:      return lean_uint64_mul(v0.m_num, v1.m_num);
    case intrinsic_id::UInt64Div:      return lean_uint64_div(v0.m_num, v1.m_num);
    case intrinsic_id::UInt64Mod:      return lean_uint64_mod(v0.m_num, v1.m_num);
    case intrinsic_id::UInt64Land:     return lean_uint64_land(v0.m_num, v1.m_num);
    case intrinsic_id::UInt64Lor:      return lean_uint64_lor(v0.m_num, v1.m_num);
    case intrinsic_id::UInt64Xor:      return lean_uint64_xor(v0.m_num, v1.m_num);
    case intrinsic_id::UInt64Shl:      return lean_uint64_shift_left(v0.m_num, v1.m_num);
    case intrinsic_id::UInt64Shr:      return lean_uint64_shift_right(v0.m_num, v1.m_num);
    case intrinsic_id::UInt64Compl:    return lean_uint64_complement(v0.m_num);
    case intrinsic_id::UInt64Neg:      return lean_uint64_neg(v0.m_num);
    case intrinsic_id::UInt64DecEq:    return lean_uint64_dec_eq(v0.m_num, v1.m_num);
    case intrinsic_id::UInt64DecLt:    return lean_uint64_dec_lt(v0.m_num, v1.m_num);
    case intrinsic_id::UInt64DecLe:    return lean_uint64_dec_le(v0.m_num, v1.m_num);
    case intrinsic_id::UInt64OfNat:    return lean_uint64_of_nat(v0.m_obj);
    case intrinsic_id::UInt64ToNat:    return lean_uint64_to_nat(v0.m_num);
    case intrinsic_id::UInt64ToUSize:  return lean_uint64_to_usize(v0.m_num);
    case intrinsic_id::UInt64ToUInt32: return lean_uint64_to_uint32(v0.m_num);
    case intrinsic_id::UInt64ToUInt16: return lean_uint64_to_uint16(v0.m_num);
    case intrinsic_id::UInt64ToUInt8:  return lean_uint64_to_uint8(v0.m_num);
    case intrinsic_id::MixHash:        return lean_uint64_mix_hash(v0.m_num, v1.m_num);
    case intrinsic_id::UInt32Add:      return lean_uint32_add(static_cast<uint32_t>(v0.m_num), static_cast<uint32_t>(v1.m_num));
    case intrinsic_id::UInt32Sub:      return lean_uint32_sub(static_cast<uint32_t>(v0.m_num), static_cast<uint32_t>(v1.m_num));
    case intrinsic_id::UInt32Mul:      return lean_uint32_mul(static_cast<uint32_t>(v0.m_num), static_cast<uint32_t>(v1.m_num));
    case intrinsic_id::UInt32Div:      return lean_uint32_div(static_cast<uint32_t>(v0.m_num), static_cast<uint32_t>(v1.m_num));
    case intrinsic_id::UInt32Mod:      return lean_uint32_mod(static_cast<uint32_t>(v0.m_num), static_cast<uint32_t>(v1.m_num));
    case intrinsic_id::UInt32Land:     return lean_uint32_land(static_cast<uint32_t>(v0.m_num), static_cast<uint32_t>(v1.m_num));
    case intrinsic_id::UInt32Lor:      return lean_uint32_lor(static_cast<uint32_t>(v0.m_num), static_cast<uint32_t>(v1.m_num));
    case intrinsic_id::UInt32Xor:      return lean_uint32_xor(static_cast<uint32_t>(v0.m_num), static_cast<uint32_t>(v1.m_num));
    case intrinsic_id::UInt32Shl:      return lean_uint32_shift_left(static_cast<uint32_t>(v0.m_num), static_cast<uint32_t>(v1.m_num));
    case intrinsic_id::UInt32Shr:      return lean_uint32_shift_right(static_cast<uint32_t>(v0.m_num), static_cast<uint32_t>(v1.m_num));
    case intrinsic_id::UInt32Compl:    return lean_uint32_complement(static_cast<uint32_t>(v0.m_num));
    case intrinsic_id::UInt32Neg:      return lean_uint32_neg(static_cast<uint32_t>(v0.m_num));
    case intrinsic_id::UInt32DecEq:    return lean_uint32_dec_eq(static_cast<uint32_t>(v0.m_num), static_cast<uint32_t>(v1.m_num));
    case intrinsic_id::UInt32DecLt:    return lean_uint32_dec_lt(static_cast<uint32_t>(v0.m_num), static_cast<uint32_t>(v1.m_num));
    case intrinsic_id::UInt32DecLe:    return lean_uint32_dec_le(static_cast<uint32_t>(v0.m_num), static_cast<uint32_t>(v1.m_num));
    case intrinsic_id::UInt32OfNat:    return lean_uint32_of_nat(v0.m_obj);
    case intrinsic_id::UInt32ToNat:    return lean_uint32_to_nat(static_cast<uint32_t>(v0.m_num));
    case intrinsic_id::UInt32ToUSize:  return lean_uint32_to_usize(static_cast<uint32_t>(v0.m_num));
    case intrinsic_id::UInt32ToUInt64: return lean_uint32_to_uint64(static_cast<uint32_t>(v0.m_num));
    case intrinsic_id::UInt32ToUInt16: return lean_uint32_to_uint16(static_cast<uint32_t>(v0.m_num));
    case intrinsic_id::UInt32ToUInt8:  return lean_uint32_to_uint8(static_cast<uint32_t>(v0.m_num));
    case intrinsic_id::UInt8Add:      return lean_uint8_add(static_cast<uint8_t>(v0.m_num), static_cast<uint8_t>(v1.m_num));
    case intrinsic_id::UInt8Sub:      return lean_uint8_sub(static_cast<uint8_t>(v0.m_num), static_cast<uint8_t>(v1.m_num));
    case intrinsic_id::UInt8Mul:      return lean_uint8_mul(static_cast<uint8_t>(v0.m_num), static_cast<uint8_t>(v1.m_num));
    case intrinsic_id::UInt8Div:      return lean_uint8_div(static_cast<uint8_t>(v0.m_num), static_cast<uint8_t>(v1.m_num));
    case intrinsic_id::UInt8Mod:      return lean_uint8_mod(static_cast<uint8_t>(v0.m_num), static_cast<uint8_t>(v1.m_num));
    case intrinsic_id::UInt8Land:     return lean_uint8_land(static_cast<uint8_t>(v0.m_num), static_cast<uint8_t>(v1.m_num));
    case intrinsic_id::UInt8Lor:      return lean_uint8_lor(static_cast<uint8_t>(v0.m_num), static_cast<uint8_t>(v1.m_num));
    case intrinsic_id::UInt8Xor:      return lean_uint8_xor(static_cast<uint8_t>(v0.m_num), static_cast<uint8_t>(v1.m_num));
    case intrinsic_id::UInt8Shl:      return lean_uint8_shift_left(static_cast<uint8_t>(v0.m_num), static_cast<uint8_t>(v1.m_num));
    case intrinsic_id::UInt8Shr:      return lean_uint8_shift_right(static_cast<uint8_t>(v0.m_num), static_cast<uint8_t>(v1.m_num));
    case intrinsic_id::UInt8Compl:    return lean_uint8_complement(static_cast<uint8_t>(v0.m_num));
    case intrinsic_id::UInt8Neg:      return lean_uint8_neg(static_cast<uint8_t>(v0.m_num));
    case intrinsic_id::UInt8DecEq:    return lean_uint8_dec_eq(static_cast<uint8_t>(v0.m_num), static_cast<uint8_t>(v1.m_num));
    case intrinsic_id::UInt8DecLt:    return lean_uint8_dec_lt(static_cast<uint8_t>(v0.m_num), static_cast<uint8_t>(v1.m_num));
    case intrinsic_id::UInt8DecLe:    return lean_uint8_dec_le(static_cast<uint8_t>(v0.m_num), static_cast<uint8_t>(v1.m_num));
    case intrinsic_id::UInt8OfNat:    return lean_uint8_of_nat(v0.m_obj);
    case intrinsic_id::UInt8ToNat:    return lean_uint8_to_nat(static_cast<uint8_t>(v0.m_num));
    case intrinsic_id::UInt8ToUSize:  return lean_uint8_to_usize(static_cast<uint8_t>(v0.m_num));
    case intrinsic_id::UInt8ToUInt32: return lean_uint8_to_uint32(static_cast<uint8_t>(v0.m_num));
    case intrinsic_id::UInt8ToUInt64: return lean_uint8_to_uint64(static_cast<uint8_t>(v0.m_num));
    case intrinsic_id::UInt8ToUInt16: return lean_uint8_to_uint16(static_cast<uint8_t>(v0.m_num));
    case intrinsic_id::NatAdd:   return lean_nat_add(v0.m_obj, v1.m_obj);
    case intrinsic_id::NatSub:   return lean_nat_sub(v0.m_obj, v1.m_obj);
    case intrinsic_id::NatMul:   return lean_nat_mul(v0.m_obj, v1.m_obj);
    case intrinsic_id::NatDiv:   return lean_nat_div(v0.m_obj, v1.m_obj);
    case intrinsic_id::NatMod:   return lean_nat_mod(v0.m_obj, v1.m_obj);
    case intrinsic_id::NatDecEq: return lean_nat_dec_eq(v0.m_obj, v1.m_obj);
    case intrinsic_id::NatDecLt: return lean_nat_dec_lt(v0.m_obj, v1.m_obj);
    case intrinsic_id::NatDecLe: return lean_nat_dec_le(v0.m_obj, v1.m_obj);
    case intrinsic_id::NatLand:  return lean_nat_land(v0.m_obj, v1.m_obj);
    case intrinsic_id::NatLor:   return lean_nat_lor(v0.m_obj, v1.m_obj);
    case intrinsic_id::NatXor:   return lean_nat_lxor(v0.m_obj, v1.m_obj);
    case intrinsic_id::NatShl:   return lean_nat_shiftl(v0.m_obj, v1.m_obj);
    case intrinsic_id::NatShr:   return lean_nat_shiftr(v0.m_obj, v1.m_obj);
    case intrinsic_id::ArraySize:         return lean_array_get_size(v0.m_obj);
    case intrinsic_id::ArrayUSize:        return lean_array_size(v0.m_obj);
    case intrinsic_id::ArrayUGet:         return lean_array_uget(v0.m_obj, v1.m_num);
    case intrinsic_id::ArrayUGetBorrowed: return lean_array_uget_borrowed(v0.m_obj, v1.m_num);
    case intrinsic_id::ArrayUSet:         return lean_array_uset(v0.m_obj, v1.m_num, v2.m_obj);
    case intrinsic_id::ArrayFGet:         return lean_array_fget(v0.m_obj, v1.m_obj);
    case intrinsic_id::ArrayFGetBorrowed: return lean_array_fget_borrowed(v0.m_obj, v1.m_obj);
    case intrinsic_id::ArrayFSet:         return lean_array_fset(v0.m_obj, v1.m_obj, v2.m_obj);
    case intrinsic_id::ArrayPush:         return lean_array_push(v0.m_obj, v1.m_obj);
    case intrinsic_id::ArrayPop:          return lean_array_pop(v0.m_obj);
    case intrinsic_id::NameBeq:            return lean_name_eq(v0.m_obj, v1.m_obj);
    case intrinsic_id::NameHash:           return lean_name_hash(v0.m_obj);
    case intrinsic_id::StringBeq:          return static_cast<uint64>(lean_string_eq(v0.m_obj, v1.m_obj));
    case intrinsic_id::StringUtf8ByteSize: return lean_string_utf8_byte_size(v0.m_obj);
    case intrinsic_id::PtrAddr:            return lean_ptr_addr(v0.m_obj);
    case intrinsic_id::StRefGet:           return lean_st_ref_get(v0.m_obj);
    case intrinsic_id::StRefPut:           return lean_st_ref_put(v0.m_obj, v1.m_obj);
    case intrinsic_id::StRefSwap:          return lean_st_ref_swap(v0.m_obj, v1.m_obj);
    case intrinsic_id::StRefTake:          return lean_st_ref_take(v0.m_obj);
    case intrinsic_id::StMkRef:            return lean_st_mk_ref(v0.m_obj);
    case intrinsic_id::None:
        lean_unreachable();
    }
    lean_unreachable();
}

static inline value call_direct_unboxed(symbol_info const & sym, value const * argv) {
    void * fn = sym.m_unboxed_addr;
    type ret = sym.m_ret_type;
    switch (sym.m_direct_abi) {
    case direct_abi::AllObj: {
        object * objs[16];
        uint8_t n = sym.m_live_arity;
        for (uint8_t i = 0; i < n; i++) objs[i] = argv[sym.m_live_idx[i]].m_obj;
        switch (ret) {
        case type::Object: case type::Tagged: case type::TObject: case type::Irrelevant: case type::Void:
            return call_all_obj_n<object *>(fn, n, objs);
        case type::UInt8:   return static_cast<uint64>(call_all_obj_n<uint8_t>(fn, n, objs));
        case type::UInt16:  return static_cast<uint64>(call_all_obj_n<uint16_t>(fn, n, objs));
        case type::UInt32:  return static_cast<uint64>(call_all_obj_n<uint32_t>(fn, n, objs));
        case type::UInt64:  return static_cast<uint64>(call_all_obj_n<uint64_t>(fn, n, objs));
        case type::USize:   return static_cast<uint64>(call_all_obj_n<size_t>(fn, n, objs));
        case type::Float:   return value::from_float(call_all_obj_n<double>(fn, n, objs));
        case type::Float32: return value::from_float32(call_all_obj_n<float>(fn, n, objs));
        default: lean_unreachable();
        }
    }
    case direct_abi::P1_U8:
        return invoke_typed_ret<uint8_t>(fn, ret, static_cast<uint8_t>(argv[sym.m_live_idx[0]].m_num));
    case direct_abi::P1_U32:
        return invoke_typed_ret<uint32_t>(fn, ret, static_cast<uint32_t>(argv[sym.m_live_idx[0]].m_num));
    case direct_abi::P1_U64:
        return invoke_typed_ret<uint64_t>(fn, ret, argv[sym.m_live_idx[0]].m_num);
    case direct_abi::P1_USize:
        return invoke_typed_ret<size_t>(fn, ret, static_cast<size_t>(argv[sym.m_live_idx[0]].m_num));
    case direct_abi::P2_Obj_U8:
        return invoke_typed_ret<object*, uint8_t>(fn, ret, argv[sym.m_live_idx[0]].m_obj, static_cast<uint8_t>(argv[sym.m_live_idx[1]].m_num));
    case direct_abi::P2_U8_Obj:
        return invoke_typed_ret<uint8_t, object*>(fn, ret, static_cast<uint8_t>(argv[sym.m_live_idx[0]].m_num), argv[sym.m_live_idx[1]].m_obj);
    case direct_abi::P2_Obj_USize:
        return invoke_typed_ret<object*, size_t>(fn, ret, argv[sym.m_live_idx[0]].m_obj, static_cast<size_t>(argv[sym.m_live_idx[1]].m_num));
    case direct_abi::P2_USize_Obj:
        return invoke_typed_ret<size_t, object*>(fn, ret, static_cast<size_t>(argv[sym.m_live_idx[0]].m_num), argv[sym.m_live_idx[1]].m_obj);
    case direct_abi::P2_Obj_U64:
        return invoke_typed_ret<object*, uint64_t>(fn, ret, argv[sym.m_live_idx[0]].m_obj, argv[sym.m_live_idx[1]].m_num);
    case direct_abi::P2_U64_Obj:
        return invoke_typed_ret<uint64_t, object*>(fn, ret, argv[sym.m_live_idx[0]].m_num, argv[sym.m_live_idx[1]].m_obj);
    case direct_abi::P2_Obj_U32:
        return invoke_typed_ret<object*, uint32_t>(fn, ret, argv[sym.m_live_idx[0]].m_obj, static_cast<uint32_t>(argv[sym.m_live_idx[1]].m_num));
    case direct_abi::P2_U32_Obj:
        return invoke_typed_ret<uint32_t, object*>(fn, ret, static_cast<uint32_t>(argv[sym.m_live_idx[0]].m_num), argv[sym.m_live_idx[1]].m_obj);
    case direct_abi::P2_U8_U8:
        return invoke_typed_ret<uint8_t, uint8_t>(fn, ret, static_cast<uint8_t>(argv[sym.m_live_idx[0]].m_num), static_cast<uint8_t>(argv[sym.m_live_idx[1]].m_num));
    case direct_abi::P2_USize_USize:
        return invoke_typed_ret<size_t, size_t>(fn, ret, static_cast<size_t>(argv[sym.m_live_idx[0]].m_num), static_cast<size_t>(argv[sym.m_live_idx[1]].m_num));
    case direct_abi::P2_U64_U64:
        return invoke_typed_ret<uint64_t, uint64_t>(fn, ret, argv[sym.m_live_idx[0]].m_num, argv[sym.m_live_idx[1]].m_num);
    case direct_abi::P2_U32_U32:
        return invoke_typed_ret<uint32_t, uint32_t>(fn, ret, static_cast<uint32_t>(argv[sym.m_live_idx[0]].m_num), static_cast<uint32_t>(argv[sym.m_live_idx[1]].m_num));
    case direct_abi::P3_Obj_Obj_U8:
        return invoke_typed_ret<object*, object*, uint8_t>(fn, ret, argv[sym.m_live_idx[0]].m_obj, argv[sym.m_live_idx[1]].m_obj, static_cast<uint8_t>(argv[sym.m_live_idx[2]].m_num));
    case direct_abi::P3_Obj_U8_Obj:
        return invoke_typed_ret<object*, uint8_t, object*>(fn, ret, argv[sym.m_live_idx[0]].m_obj, static_cast<uint8_t>(argv[sym.m_live_idx[1]].m_num), argv[sym.m_live_idx[2]].m_obj);
    case direct_abi::P3_Obj_Obj_USize:
        return invoke_typed_ret<object*, object*, size_t>(fn, ret, argv[sym.m_live_idx[0]].m_obj, argv[sym.m_live_idx[1]].m_obj, static_cast<size_t>(argv[sym.m_live_idx[2]].m_num));
    case direct_abi::P3_Obj_USize_Obj:
        return invoke_typed_ret<object*, size_t, object*>(fn, ret, argv[sym.m_live_idx[0]].m_obj, static_cast<size_t>(argv[sym.m_live_idx[1]].m_num), argv[sym.m_live_idx[2]].m_obj);
    case direct_abi::P3_Obj_Obj_U64:
        return invoke_typed_ret<object*, object*, uint64_t>(fn, ret, argv[sym.m_live_idx[0]].m_obj, argv[sym.m_live_idx[1]].m_obj, argv[sym.m_live_idx[2]].m_num);
    case direct_abi::P3_Obj_U8_U8:
        return invoke_typed_ret<object*, uint8_t, uint8_t>(fn, ret, argv[sym.m_live_idx[0]].m_obj, static_cast<uint8_t>(argv[sym.m_live_idx[1]].m_num), static_cast<uint8_t>(argv[sym.m_live_idx[2]].m_num));
    case direct_abi::None:
        lean_unreachable();
    }
    lean_unreachable();
}

// =======================================
// Interpreter

class interpreter {
    std::vector<value> &           m_arg_stack;
    std::vector<fn_body const *> & m_jp_stack;
    std::vector<frame> &           m_call_stack;
    size_t                         m_saved_arg_size;
    size_t                         m_saved_jp_size;
    size_t                         m_saved_call_size;

    elab_environment const & m_env;
    options const & m_opts;
    bool m_prefer_native;
    env_cache_bucket * m_bucket;

    struct constant_cache_entry {
        bool  m_is_scalar;
        value m_val;
    };
    std::deque<name>                    m_const_keys;
    flat_name_map<constant_cache_entry> m_constant_cache;

    std::deque<symbol_info>      m_local_symbol_pool;
    flat_name_map<symbol_info *> m_local_symbols;

    std::deque<std::unique_ptr<compiled_fn>> m_local_stub_pool;
    flat_ptr_map<compiled_fn *>              m_local_stub_compiled;

    inline frame & get_frame() {
        return m_call_stack.back();
    }

    inline value & var(var_id const & v) {
        size_t i = get_frame().m_arg_bp + v.get_small_value() - 1;
        lean_assert(i < m_arg_stack.size());
        return m_arg_stack[i];
    }

    struct stack_guard {
        std::vector<value> &           m_args;
        std::vector<fn_body const *> & m_jps;
        std::vector<frame> &           m_calls;
        size_t m_arg_sz;
        size_t m_jp_sz;
        size_t m_call_sz;
        ~stack_guard() {
            m_args.resize(m_arg_sz);
            m_jps.resize(m_jp_sz);
            m_calls.resize(m_call_sz);
        }
    };

public:
    template<class T, class Fn>
    static inline T with_interpreter(elab_environment const & env, options const & opts, name const & fn, Fn && f) {
        if (g_interpreter && is_eqp(g_interpreter->m_env, env) && is_eqp(g_interpreter->m_opts, opts)) {
            return f(*g_interpreter);
        } else {
            time_task t("interpretation", opts, fn);
            scope_trace_env scope_trace(env, opts);
            interpreter interp(env, opts);
            flet<interpreter *> fl(g_interpreter, &interp);
            return f(interp);
        }
    }

private:
    static inline value eval_bvar(value const * frame_ptr, uint32_t idx) {
        return idx == IRREL_VAR ? value(box(0)) : frame_ptr[idx];
    }

    inline value eval_arg(arg const & a) {
        return arg_is_irrelevant(a) ? box(0) : var(arg_var_id(a));
    }

    object * alloc_ctor(ctor_info const & i, array_ref<arg> const & args) {
        size_t tag = ctor_info_tag(i).get_small_value();
        size_t size = ctor_info_size(i).get_small_value();
        size_t usize = ctor_info_usize(i).get_small_value();
        size_t ssize = ctor_info_ssize(i).get_small_value();
        if (size == 0 && usize == 0 && ssize == 0) {
            return box(tag);
        } else {
            object * o = alloc_cnstr(tag, size, usize * sizeof(void *) + ssize);
            for (size_t idx = 0; idx < args.size(); idx++) {
                cnstr_set(o, idx, eval_arg(args[idx]).m_obj);
            }
            return o;
        }
    }

    object * mk_stub_closure(decl const & d, unsigned n, object ** args) {
        unsigned cls_size = 3 + decl_params(d).size();
        object * cls = alloc_closure(get_stub(cls_size), cls_size, 3 + n);
        closure_set(cls, 0, m_env.to_obj_arg());
        closure_set(cls, 1, m_opts.to_obj_arg());
        closure_set(cls, 2, d.to_obj_arg());
        for (unsigned i = 0; i < n; i++)
            closure_set(cls, 3 + i, args[i]);
        return cls;
    }

    void check_system() {
        try {
            lean::check_system("interpreter");
        } catch (stack_space_exception & ex) {
            sstream ss;
            ss << ex.what() << "\n";
            ss << "interpreter stacktrace:\n";
            for (unsigned i = 0; i < m_call_stack.size(); i++) {
                ss << "#" << (i + 1) << " " << TO_REF(name, m_call_stack[m_call_stack.size() - i - 1].m_fn) << "\n";
            }
            throw throwable(ss);
        }
    }

    void populate_symbol_info(symbol_info & si, name const & fn, decl d, native_symbol_cache_entry const & nat_e, bool is_imported) {
        si.m_decl = std::move(d);
        si.m_fn_raw = decl_fun_id(si.m_decl).raw();
        si.m_boxed_addr = nat_e.m_addr;
        si.m_unboxed_addr = nat_e.m_unboxed_addr;
        si.m_native_boxed = nat_e.m_boxed;
        si.m_is_extern = (decl_tag(si.m_decl) == decl_kind::Extern);
        si.m_is_imported = is_imported;
        si.m_ret_type = decl_type(si.m_decl);
        array_ref<param> const & ps = decl_params(si.m_decl);
        si.m_arity = ps.size();
        si.m_param_borrow_mask = 0;
        if (ps.size() > 16) {
            si.m_extra_param_types.resize(ps.size() - 16);
            si.m_extra_param_borrow.resize(ps.size() - 16);
        }
        for (size_t i = 0; i < ps.size(); i++) {
            type pt = param_type(ps[i]);
            bool pb = param_borrow(ps[i]);
            if (i < 16) {
                si.m_param_types[i] = static_cast<uint8_t>(pt);
                if (pb) si.m_param_borrow_mask |= static_cast<uint16_t>(1u << i);
            } else {
                si.m_extra_param_types[i - 16] = static_cast<uint8_t>(pt);
                si.m_extra_param_borrow[i - 16] = pb ? 1 : 0;
            }
        }
        try_match_intrinsic(si, fn);
        if (si.m_boxed_addr) {
            if (si.m_intrinsic == intrinsic_id::None) {
                si.m_direct_abi = classify_direct_abi(si);
            }
        }
    }

    symbol_info * lookup_symbol(name const & fn) {
        lean_object * fn_raw = fn.raw();
        if (symbol_info ** p = m_local_symbols.find(fn_raw))
            return *p;
        decl d = get_decl(fn);
        if (m_bucket) {
            if (symbol_info ** p = m_bucket->m_imported_symbols.find(d.raw())) {
                m_local_symbols.insert((*p)->m_fn_raw, *p);
                return *p;
            }
        }

        native_symbol_cache_entry nat_e{nullptr, nullptr, false};
        bool found_native = false;
        {
            std::shared_lock<std::shared_mutex> lock(*g_native_symbol_cache_mutex);
            auto ne = g_native_symbol_cache->find(fn);
            if (ne != g_native_symbol_cache->end()) {
                nat_e = ne->second;
                found_native = true;
            }
        }
        if (!found_native) {
            std::unique_lock<std::shared_mutex> unique_lock(*g_native_symbol_cache_mutex);
            auto ne = g_native_symbol_cache->find(fn);
            if (ne != g_native_symbol_cache->end()) {
                nat_e = ne->second;
            } else {
                bool is_extern = decl_tag(d) == decl_kind::Extern;
                if ((m_prefer_native || is_extern || has_init_attribute(m_env, fn)) &&
                    (is_extern || !is_from_non_native_module(fn))) {
                    string_ref mangled = get_symbol_stem(m_env, fn);
                    string_ref boxed_mangled = mk_mangled_boxed_name(mangled);
                    void * p_boxed = lookup_symbol_in_cur_exe(boxed_mangled.data());
                    string_ref unboxed_sym = mangled;
                    if (optional<name> exp_n = get_export_name_for(m_env, fn)) {
                        unboxed_sym = exp_n->get_string();
                    }
                    void * p_unboxed = lookup_symbol_in_cur_exe(unboxed_sym.data());
                    if (p_boxed) {
                        nat_e.m_addr = p_boxed;
                        nat_e.m_boxed = true;
                        nat_e.m_unboxed_addr = p_unboxed;
                    } else if (p_unboxed) {
                        nat_e.m_addr = p_unboxed;
                        nat_e.m_boxed = false;
                        nat_e.m_unboxed_addr = p_unboxed;
                    }
                }
                g_native_symbol_cache->insert({ fn, nat_e });
            }
        }

        bool is_imported = m_bucket != nullptr
            && m_bucket->m_imported_symbols.size() < env_cache_bucket::MAX_IMPORTED_SYMBOLS
            && l_Lean_Environment_isImportedConst(m_env.raw(), fn_raw) != 0;

        if (is_imported) {
            m_bucket->m_symbol_pool.emplace_back();
            symbol_info & si = m_bucket->m_symbol_pool.back();
            populate_symbol_info(si, fn, std::move(d), nat_e, true);
            m_bucket->m_imported_symbols.insert(si.m_decl.raw(), &si);
            m_local_symbols.insert(si.m_fn_raw, &si);
            return &si;
        } else {
            m_local_symbol_pool.emplace_back();
            symbol_info & si = m_local_symbol_pool.back();
            populate_symbol_info(si, fn, std::move(d), nat_e, false);
            m_local_symbols.insert(si.m_fn_raw, &si);
            return &si;
        }
    }

    compiled_fn * ensure_compiled(symbol_info & sym) {
        if (sym.m_compiled) return sym.m_compiled.get();
        if (sym.m_skip_compile) return nullptr;
        if (sym.m_is_imported && m_bucket && m_bucket->m_compiled_bytes >= env_cache_bucket::MAX_COMPILED_BYTES)
            return nullptr;
        auto cf = compile_decl(sym.m_decl);
        if (sym.m_is_imported && m_bucket) {
            if (cf->approx_bytes() > env_cache_bucket::MAX_COMPILED_BYTES - m_bucket->m_compiled_bytes) {
                sym.m_skip_compile = true;
                return nullptr;
            }
            m_bucket->m_compiled_bytes += cf->approx_bytes();
        }
        sym.m_compiled = std::move(cf);
        return sym.m_compiled.get();
    }

    compiled_fn * get_or_compile_stub_decl(decl const & d) {
        lean_object * d_raw = d.raw();
        if (m_bucket && lean_is_persistent(d_raw)) {
            if (compiled_fn ** p = m_bucket->m_stub_compiled_by_decl.find(d_raw))
                return *p;
            if (m_bucket->m_compiled_bytes < env_cache_bucket::MAX_COMPILED_BYTES) {
                auto cf = compile_decl(d);
                if (cf->approx_bytes() > env_cache_bucket::MAX_COMPILED_BYTES - m_bucket->m_compiled_bytes)
                    return nullptr;
                m_bucket->m_compiled_bytes += cf->approx_bytes();
                compiled_fn * ptr = cf.get();
                m_bucket->m_stub_compiled_pool.push_back(std::move(cf));
                m_bucket->m_stub_compiled_by_decl.insert(d_raw, ptr);
                return ptr;
            }
        } else {
            if (compiled_fn ** p = m_local_stub_compiled.find(d_raw))
                return *p;
            auto cf = compile_decl(d);
            compiled_fn * ptr = cf.get();
            m_local_stub_pool.push_back(std::move(cf));
            m_local_stub_compiled.insert(d_raw, ptr);
            return ptr;
        }
        return nullptr;
    }

    /** \brief Whether `fn` was imported from a module without native code. Requires `g_native_symbol_cache_mutex`. */
    bool is_from_non_native_module(name const & fn) {
        if (g_non_native_modules->empty())
            return false;
        name mod(lean_get_imported_decl_module(m_env.to_obj_arg(), fn.to_obj_arg()));
        return !mod.is_anonymous() && g_non_native_modules->find(mod) != g_non_native_modules->end();
    }

    decl get_decl(name const & fn) {
        option_ref<decl> d = find_ir_decl(m_env, fn);
        if (!d) {
            throw exception(sstream() << "(interpreter) unknown declaration '" << fn << "'");
        }
        return d.get_val();
    }

    inline void push_frame_raw(object * fn_raw, size_t arg_bp) {
        DEBUG_CODE(lean_trace(*g_interpreter_call,
                              tout() << std::string(m_call_stack.size(), ' ') << TO_REF(name, fn_raw) << "\n";);)
        m_call_stack.push_back(frame{fn_raw, arg_bp, m_jp_stack.size()});
    }

    value load_sym(symbol_info * sym, name const & fn, type t) {
        if (sym && sym->m_boxed_addr) {
            return read_native_global(sym->m_boxed_addr, t);
        }
        lean_object * fn_raw = fn.raw();
        if (constant_cache_entry * ce = m_constant_cache.find(fn_raw)) {
            return ce->m_val;
        }
        auto o_entry = g_init_globals->find(fn);
        if (o_entry != g_init_globals->end()) {
            auto o = o_entry->second;
            return type_is_scalar(t) ? unbox_t(o, t) : o;
        }

        if (!sym) sym = lookup_symbol(fn);
        if (sym->m_boxed_addr) {
            return read_native_global(sym->m_boxed_addr, t);
        }

        if (get_regular_init_fn_name_for(m_env, fn)) {
            throw exception(sstream() << "cannot evaluate `[init]` declaration '" << fn << "' in the same module");
        }
        size_t old_arg_sz = m_arg_stack.size();
        size_t old_jp_sz = m_jp_stack.size();
        size_t old_call_sz = m_call_stack.size();
        if (fn_body_tag(decl_fun_body(sym->m_decl)) == fn_body_kind::Unreachable)
            throw exception(sstream() << "interpreter: cannot evaluate '" << fn
                << "', its IR body is unreachable (likely a dummy extern from incorrect `meta` phase setup)");
        push_frame_raw(sym->m_fn_raw, old_arg_sz);
        stack_guard sg{m_arg_stack, m_jp_stack, m_call_stack, old_arg_sz, old_jp_sz, old_call_sz};
        value r = eval_symbol_body(*sym, old_arg_sz);
        m_const_keys.push_back(fn);
        m_constant_cache.insert(m_const_keys.back().raw(), constant_cache_entry{type_is_scalar(t), r});
        return r;
    }

    value eval_symbol_body(symbol_info & sym, size_t bp) {
#ifdef LEAN_DEBUG
        if (is_trace_class_enabled(*g_interpreter_step) || is_trace_class_enabled(*g_interpreter_call))
            return eval_body_ast(sym.m_decl);
#endif
        compiled_fn * cf = ensure_compiled(sym);
        if (cf && cf->m_valid) {
            return eval_compiled(*cf, bp);
        }
        return eval_body_ast(sym.m_decl);
    }

    value invoke_symbol_values(symbol_info & sym, size_t argc, value const * argv) {
        if (sym.m_intrinsic != intrinsic_id::None) {
            value v0 = argc > sym.m_intr_arg_idx[0] ? argv[sym.m_intr_arg_idx[0]] : value(uint64(0));
            value v1 = argc > sym.m_intr_arg_idx[1] ? argv[sym.m_intr_arg_idx[1]] : value(uint64(0));
            value v2 = argc > sym.m_intr_arg_idx[2] ? argv[sym.m_intr_arg_idx[2]] : value(uint64(0));
            return exec_intrinsic(sym.m_intrinsic, v0, v1, v2);
        }
        size_t old_arg_sz = m_arg_stack.size();
        size_t old_jp_sz = m_jp_stack.size();
        size_t old_call_sz = m_call_stack.size();
        if (sym.m_boxed_addr) {
            if (sym.m_direct_abi != direct_abi::None) {
                push_frame_raw(sym.m_fn_raw, old_arg_sz);
                stack_guard sg{m_arg_stack, m_jp_stack, m_call_stack, old_arg_sz, old_jp_sz, old_call_sz};
                return call_direct_unboxed(sym, argv);
            }
            object ** args2 = static_cast<object **>(LEAN_ALLOCA(argc * sizeof(object *))); // NOLINT
            for (size_t i = 0; i < argc; i++) {
                type pt = sym.get_param_type(i);
                args2[i] = box_t(argv[i], pt);
                if (sym.m_native_boxed && sym.get_param_borrow(i)) {
                    inc(args2[i]);
                }
            }
            push_frame_raw(sym.m_fn_raw, old_arg_sz);
            stack_guard sg{m_arg_stack, m_jp_stack, m_call_stack, old_arg_sz, old_jp_sz, old_call_sz};
            object * o = curry(sym.m_boxed_addr, static_cast<unsigned>(argc), args2);
            type rt = sym.m_ret_type;
            if (type_is_scalar(rt)) {
                lean_assert(sym.m_native_boxed);
                value r = unbox_t(o, rt);
                lean_dec(o);
                return r;
            }
            return o;
        } else {
            if (sym.m_is_extern) {
                name const & fn = decl_fun_id(sym.m_decl);
                string_ref mangled = get_symbol_stem(m_env, fn);
                string_ref boxed_mangled = mk_mangled_boxed_name(mangled);
                throw exception(sstream() << "Could not find native implementation of external declaration '" << fn
                                          << "' (symbols '" << boxed_mangled.data() << "' or '" << mangled.data() << "').\n"
                                          << "For declarations from `Init`, `Std`, or `Lean`, you need to set `supportInterpreter := true` "
                                          << "in the relevant `lean_exe` statement in your `lakefile.lean`.");
            }
            compiled_fn * cf = ensure_compiled(sym);
            if (cf && cf->m_valid) {
                size_t needed = old_arg_sz + cf->m_frame_size;
                if (m_arg_stack.size() < needed)
                    m_arg_stack.resize(needed);
                value * dst_frame = m_arg_stack.data() + old_arg_sz;
                for (size_t i = 0; i < argc; i++)
                    dst_frame[i] = argv[i];
                push_frame_raw(sym.m_fn_raw, old_arg_sz);
                stack_guard sg{m_arg_stack, m_jp_stack, m_call_stack, old_arg_sz, old_jp_sz, old_call_sz};
                return eval_compiled(*cf, old_arg_sz);
            } else {
                for (size_t i = 0; i < argc; i++)
                    m_arg_stack.push_back(argv[i]);
                push_frame_raw(sym.m_fn_raw, old_arg_sz);
                stack_guard sg{m_arg_stack, m_jp_stack, m_call_stack, old_arg_sz, old_jp_sz, old_call_sz};
                return eval_body_ast(sym.m_decl);
            }
        }
    }

    value eval_compiled(compiled_fn & fn, size_t bp) {
        check_system();
        size_t frame_end = bp + fn.m_frame_size;
        if (m_arg_stack.size() < frame_end)
            m_arg_stack.resize(frame_end);
        value * frame = m_arg_stack.data() + bp;
        bc_inst const * code = fn.m_code.data();
        uint32_t const * args_tab = fn.m_args.data();
        bc_inst const * ip = code;
        // Reuse scratch space on loop backedges and tail calls with more than 16 arguments.
        std::vector<value> value_scratch;
        std::vector<object *> object_scratch;
        auto values = [&](size_t n) { value_scratch.resize(n); return value_scratch.data(); };
        auto objects = [&](size_t n) { object_scratch.resize(n); return object_scratch.data(); };

#if defined(__GNUC__) || defined(__clang__)
        static void * const dispatch_tbl[] = {
            &&L_CtorEmpty, &&L_Ctor1, &&L_Ctor2, &&L_Ctor, &&L_Reset, &&L_Reuse,
            &&L_Proj, &&L_UProj, &&L_SProj,
            &&L_FAp, &&L_TailSelfCall, &&L_Load, &&L_PAp, &&L_Ap,
            &&L_Box, &&L_Unbox, &&L_LitObj, &&L_LitSmallU64, &&L_LitU64, &&L_LitF64, &&L_LitF32,
            &&L_IsShared, &&L_IsTaggedPtr,
            &&L_Set, &&L_SetTag, &&L_USet, &&L_SSet,
            &&L_Inc1, &&L_IncN, &&L_Dec1, &&L_DecN, &&L_Del,
            &&L_CaseDense, &&L_CaseSparse,
            &&L_Jmp, &&L_Ret, &&L_Unreachable
        };
        bc_inst ins;
        #define DISPATCH_NEXT() do { ins = *ip++; goto *dispatch_tbl[static_cast<uint8_t>(ins.op)]; } while (0)
        #define OP_LABEL(name) L_##name:
        DISPATCH_NEXT();
#else
        while (true) {
            bc_inst ins = *ip++;
            switch (ins.op) {
        #define DISPATCH_NEXT() break
        #define OP_LABEL(name) case bc_op::name:
#endif

            OP_LABEL(CtorEmpty) {
                frame[ins.dst] = box(ins.u16);
                DISPATCH_NEXT();
            }
            OP_LABEL(Ctor1) {
                object * o = alloc_cnstr(ins.u16, 1, ins.u8);
                cnstr_set(o, 0, eval_bvar(frame, ins.a).m_obj);
                frame[ins.dst] = o;
                DISPATCH_NEXT();
            }
            OP_LABEL(Ctor2) {
                object * o = alloc_cnstr(ins.u16, 2, ins.u8);
                cnstr_set(o, 0, eval_bvar(frame, ins.a).m_obj);
                cnstr_set(o, 1, eval_bvar(frame, ins.b).m_obj);
                frame[ins.dst] = o;
                DISPATCH_NEXT();
            }
            OP_LABEL(Ctor) {
                ctor_aux const & aux = fn.m_ctor_aux[ins.a];
                object * o = alloc_cnstr(ins.u16, aux.m_num_objs, aux.m_scalar_sz);
                uint32_t const * a = args_tab + aux.m_aoff;
                uint32_t n = aux.m_alen;
                for (uint32_t i = 0; i < n; i++) {
                    cnstr_set(o, i, eval_bvar(frame, a[i]).m_obj);
                }
                frame[ins.dst] = o;
                DISPATCH_NEXT();
            }
            OP_LABEL(Proj) {
                frame[ins.dst] = cnstr_get(frame[ins.a].m_obj, ins.b);
                DISPATCH_NEXT();
            }
            OP_LABEL(UProj) {
                frame[ins.dst] = cnstr_get_usize(frame[ins.a].m_obj, ins.b);
                DISPATCH_NEXT();
            }
            OP_LABEL(SProj) {
                object * o = frame[ins.a].m_obj;
                size_t off = ins.b;
                switch (static_cast<type>(ins.u8)) {
                case type::Float:   frame[ins.dst] = value::from_float(cnstr_get_float(o, off)); break;
                case type::Float32: frame[ins.dst] = value::from_float32(cnstr_get_float32(o, off)); break;
                case type::UInt8:   frame[ins.dst] = cnstr_get_uint8(o, off); break;
                case type::UInt16:  frame[ins.dst] = cnstr_get_uint16(o, off); break;
                case type::UInt32:  frame[ins.dst] = cnstr_get_uint32(o, off); break;
                case type::UInt64:  frame[ins.dst] = cnstr_get_uint64(o, off); break;
                default: throw exception("invalid instruction");
                }
                DISPATCH_NEXT();
            }
            OP_LABEL(Inc1) {
                lean_inc(frame[ins.dst].m_obj);
                DISPATCH_NEXT();
            }
            OP_LABEL(IncN) {
                inc(frame[ins.dst].m_obj, ins.b);
                DISPATCH_NEXT();
            }
            OP_LABEL(Dec1) {
                lean_dec(frame[ins.dst].m_obj);
                DISPATCH_NEXT();
            }
            OP_LABEL(DecN) {
                object * o = frame[ins.dst].m_obj;
                for (uint32_t i = 0; i < ins.b; i++) lean_dec(o);
                DISPATCH_NEXT();
            }
            OP_LABEL(Del) {
                lean_del_object(frame[ins.dst].m_obj);
                DISPATCH_NEXT();
            }
            OP_LABEL(CaseDense) {
                unsigned tag = ins.u8 ? static_cast<unsigned>(frame[ins.a].m_num) : lean_obj_tag(frame[ins.a].m_obj);
                uint32_t target = (tag < ins.u16) ? fn.m_jump_table[ins.b + tag] : ins.dst;
                if (LEAN_UNLIKELY(target == INVALID_PC))
                    throw exception("incomplete case");
                ip = code + target;
                DISPATCH_NEXT();
            }
            OP_LABEL(CaseSparse) {
                unsigned tag = ins.u8 ? static_cast<unsigned>(frame[ins.a].m_num) : lean_obj_tag(frame[ins.a].m_obj);
                sparse_alt const * sa = fn.m_sparse_alts.data() + ins.b;
                uint32_t target = ins.dst;
                for (uint16_t i = 0; i < ins.u16; i++) {
                    if (sa[i].m_tag == tag) {
                        target = sa[i].m_pc;
                        break;
                    }
                }
                if (LEAN_UNLIKELY(target == INVALID_PC))
                    throw exception("incomplete case");
                ip = code + target;
                DISPATCH_NEXT();
            }
            OP_LABEL(Jmp) {
                uint32_t n = ins.u16;
                uint32_t const * src = args_tab + ins.a;
                uint32_t const * dst_slots = args_tab + ins.b;
                if (n <= 16) {
                    value tmp[16];
                    for (uint32_t i = 0; i < n; i++) tmp[i] = eval_bvar(frame, src[i]);
                    for (uint32_t i = 0; i < n; i++) frame[dst_slots[i]] = tmp[i];
                } else {
                    value * tmp = values(n);
                    for (uint32_t i = 0; i < n; i++) tmp[i] = eval_bvar(frame, src[i]);
                    for (uint32_t i = 0; i < n; i++) frame[dst_slots[i]] = tmp[i];
                }
                ip = code + ins.dst;
                DISPATCH_NEXT();
            }
            OP_LABEL(Ret) {
                return eval_bvar(frame, ins.a);
            }
            OP_LABEL(FAp) {
                call_site & cs = fn.m_call_sites[ins.a];
                symbol_info * sym = lookup_symbol(TO_REF(name, cs.m_fn_raw));
                frame = m_arg_stack.data() + bp;
                uint32_t argc = ins.u16;
                uint32_t const * a = args_tab + ins.b;
                if (sym->m_intrinsic != intrinsic_id::None) {
                    value v0 = argc > sym->m_intr_arg_idx[0] ? eval_bvar(frame, a[sym->m_intr_arg_idx[0]]) : value(uint64(0));
                    value v1 = argc > sym->m_intr_arg_idx[1] ? eval_bvar(frame, a[sym->m_intr_arg_idx[1]]) : value(uint64(0));
                    value v2 = argc > sym->m_intr_arg_idx[2] ? eval_bvar(frame, a[sym->m_intr_arg_idx[2]]) : value(uint64(0));
                    frame[ins.dst] = exec_intrinsic(sym->m_intrinsic, v0, v1, v2);
                    DISPATCH_NEXT();
                }
#ifndef LEAN_DEBUG
                // Zero-copy fast path for compiled interpreted callees
                if (!sym->m_boxed_addr && !sym->m_is_extern) {
                    compiled_fn * cf = sym->m_compiled.get();
                    if (LEAN_UNLIKELY(!cf)) cf = ensure_compiled(*sym);
                    if (LEAN_LIKELY(cf && cf->m_valid)) {
                        size_t old_arg_sz = m_arg_stack.size();
                        size_t old_jp_sz = m_jp_stack.size();
                        size_t old_call_sz = m_call_stack.size();
                        size_t needed = old_arg_sz + cf->m_frame_size;
                        if (m_arg_stack.size() < needed)
                            m_arg_stack.resize(needed);
                        frame = m_arg_stack.data() + bp;
                        value * dst_frame = m_arg_stack.data() + old_arg_sz;
                        for (uint32_t i = 0; i < argc; i++)
                            dst_frame[i] = eval_bvar(frame, a[i]);
                        push_frame_raw(sym->m_fn_raw, old_arg_sz);
                        value r;
                        {
                            stack_guard sg{m_arg_stack, m_jp_stack, m_call_stack, old_arg_sz, old_jp_sz, old_call_sz};
                            r = eval_compiled(*cf, old_arg_sz);
                        }
                        frame = m_arg_stack.data() + bp;
                        frame[ins.dst] = r;
                        DISPATCH_NEXT();
                    }
                }
#endif
                value arg_buf[16];
                value * argv = argc <= 16 ? arg_buf : values(argc);
                for (uint32_t i = 0; i < argc; i++) argv[i] = eval_bvar(frame, a[i]);
                value r = invoke_symbol_values(*sym, argc, argv);
                frame = m_arg_stack.data() + bp;
                frame[ins.dst] = r;
                DISPATCH_NEXT();
            }
            OP_LABEL(TailSelfCall) {
                uint32_t n = ins.u16;
                uint32_t const * src = args_tab + ins.a;
                if (n <= 16) {
                    value tmp[16];
                    for (uint32_t i = 0; i < n; i++) tmp[i] = eval_bvar(frame, src[i]);
                    for (uint32_t i = 0; i < n; i++) frame[i] = tmp[i];
                } else {
                    value * tmp = values(n);
                    for (uint32_t i = 0; i < n; i++) tmp[i] = eval_bvar(frame, src[i]);
                    for (uint32_t i = 0; i < n; i++) frame[i] = tmp[i];
                }
                ip = code;
                check_system();
                DISPATCH_NEXT();
            }
            OP_LABEL(Load) {
                call_site & cs = fn.m_call_sites[ins.a];
                symbol_info * sym = lookup_symbol(TO_REF(name, cs.m_fn_raw));
                frame = m_arg_stack.data() + bp;
                if (LEAN_LIKELY(sym->m_boxed_addr != nullptr)) {
                    frame[ins.dst] = read_native_global(sym->m_boxed_addr, static_cast<type>(ins.u8));
                    DISPATCH_NEXT();
                }
                value r = load_sym(sym, TO_REF(name, cs.m_fn_raw), static_cast<type>(ins.u8));
                frame = m_arg_stack.data() + bp;
                frame[ins.dst] = r;
                DISPATCH_NEXT();
            }
            OP_LABEL(Ap) {
                uint32_t argc = ins.u16;
                uint32_t const * a = args_tab + ins.b;
                object * fn_obj = frame[ins.a].m_obj;
                object * arg_buf[16];
                object ** argv = argc <= 16 ? arg_buf : objects(argc);
                for (uint32_t i = 0; i < argc; i++) argv[i] = eval_bvar(frame, a[i]).m_obj;
                object * r = apply_n(fn_obj, argc, argv);
                frame = m_arg_stack.data() + bp;
                frame[ins.dst] = r;
                DISPATCH_NEXT();
            }
            OP_LABEL(PAp) {
                call_site & cs = fn.m_call_sites[ins.a];
                symbol_info * sym = lookup_symbol(TO_REF(name, cs.m_fn_raw));
                frame = m_arg_stack.data() + bp;
                uint32_t argc = ins.u16;
                uint32_t const * a = args_tab + ins.b;
                if (sym->m_boxed_addr) {
                    object * cls = alloc_closure(sym->m_boxed_addr, sym->m_arity, argc);
                    for (uint32_t i = 0; i < argc; i++) {
                        closure_set(cls, i, eval_bvar(frame, a[i]).m_obj);
                    }
                    frame[ins.dst] = cls;
                } else {
                    object * arg_buf[16];
                    object ** argv = argc <= 16 ? arg_buf : objects(argc);
                    for (uint32_t i = 0; i < argc; i++) argv[i] = eval_bvar(frame, a[i]).m_obj;
                    frame[ins.dst] = mk_stub_closure(sym->m_decl, argc, argv);
                }
                DISPATCH_NEXT();
            }
            OP_LABEL(Reset) {
                object * o = frame[ins.a].m_obj;
                if (is_exclusive(o)) {
                    for (uint32_t i = 0; i < ins.b; i++) cnstr_release(o, i);
                    frame[ins.dst] = o;
                } else {
                    dec_ref(o);
                    frame[ins.dst] = box(0);
                }
                DISPATCH_NEXT();
            }
            OP_LABEL(Reuse) {
                object * o = frame[ins.a].m_obj;
                ctor_aux const & aux = fn.m_ctor_aux[ins.b];
                uint32_t const * a = args_tab + aux.m_aoff;
                uint32_t alen = aux.m_alen;
                if (is_scalar(o)) {
                    if (aux.m_num_objs == 0 && aux.m_scalar_sz == 0) {
                        frame[ins.dst] = box(ins.u16);
                    } else {
                        object * r = alloc_cnstr(ins.u16, aux.m_num_objs, aux.m_scalar_sz);
                        for (uint32_t i = 0; i < alen; i++)
                            cnstr_set(r, i, eval_bvar(frame, a[i]).m_obj);
                        frame[ins.dst] = r;
                    }
                } else {
                    if (ins.u8) cnstr_set_tag(o, ins.u16);
                    for (uint32_t i = 0; i < alen; i++)
                        cnstr_set(o, i, eval_bvar(frame, a[i]).m_obj);
                    frame[ins.dst] = o;
                }
                DISPATCH_NEXT();
            }
            OP_LABEL(Box) {
                frame[ins.dst] = box_t(frame[ins.a], static_cast<type>(ins.u8));
                DISPATCH_NEXT();
            }
            OP_LABEL(Unbox) {
                frame[ins.dst] = unbox_t(frame[ins.a].m_obj, static_cast<type>(ins.u8));
                DISPATCH_NEXT();
            }
            OP_LABEL(LitObj) {
                object * o = reinterpret_cast<object *>(static_cast<uintptr_t>(fn.m_lits[ins.a]));
                lean_inc(o);
                frame[ins.dst] = o;
                DISPATCH_NEXT();
            }
            OP_LABEL(LitSmallU64) {
                frame[ins.dst] = static_cast<uint64>(ins.a);
                DISPATCH_NEXT();
            }
            OP_LABEL(LitU64) {
                frame[ins.dst] = fn.m_lits[ins.a];
                DISPATCH_NEXT();
            }
            OP_LABEL(LitF64) {
                double d = 0.0;
                uint64_t bits = fn.m_lits[ins.a];
                std::memcpy(&d, &bits, sizeof(d));
                frame[ins.dst] = value::from_float(d);
                DISPATCH_NEXT();
            }
            OP_LABEL(LitF32) {
                float f = 0.0f;
                std::memcpy(&f, &ins.a, sizeof(f));
                frame[ins.dst] = value::from_float32(f);
                DISPATCH_NEXT();
            }
            OP_LABEL(IsShared) {
                frame[ins.dst] = static_cast<uint64>(!is_exclusive(frame[ins.a].m_obj));
                DISPATCH_NEXT();
            }
            OP_LABEL(IsTaggedPtr) {
                frame[ins.dst] = static_cast<uint64>(!is_scalar(frame[ins.a].m_obj));
                DISPATCH_NEXT();
            }
            OP_LABEL(Set) {
                object * o = frame[ins.dst].m_obj;
                lean_assert(is_exclusive(o));
                cnstr_set(o, ins.b, eval_bvar(frame, ins.a).m_obj);
                DISPATCH_NEXT();
            }
            OP_LABEL(SetTag) {
                object * o = frame[ins.dst].m_obj;
                lean_assert(is_exclusive(o));
                cnstr_set_tag(o, ins.u16);
                DISPATCH_NEXT();
            }
            OP_LABEL(USet) {
                object * o = frame[ins.dst].m_obj;
                lean_assert(is_exclusive(o));
                cnstr_set_usize(o, ins.b, frame[ins.a].m_num);
                DISPATCH_NEXT();
            }
            OP_LABEL(SSet) {
                object * o = frame[ins.dst].m_obj;
                lean_assert(is_exclusive(o));
                value v = frame[ins.a];
                size_t off = ins.b;
                switch (static_cast<type>(ins.u8)) {
                case type::Float:   cnstr_set_float(o, off, v.m_float); break;
                case type::Float32: cnstr_set_float32(o, off, v.m_float32); break;
                case type::UInt8:   cnstr_set_uint8(o, off, v.m_num); break;
                case type::UInt16:  cnstr_set_uint16(o, off, v.m_num); break;
                case type::UInt32:  cnstr_set_uint32(o, off, v.m_num); break;
                case type::UInt64:  cnstr_set_uint64(o, off, v.m_num); break;
                default: throw exception("invalid instruction");
                }
                DISPATCH_NEXT();
            }
            OP_LABEL(Unreachable) {
                throw exception("unreachable code");
            }

#if !(defined(__GNUC__) || defined(__clang__))
            }
        }
#endif
        #undef DISPATCH_NEXT
        #undef OP_LABEL
    }

    // Fallback AST evaluator (debug tracing / non-standard var_id)
    value eval_expr_ast(expr const & e, type t) {
        switch (expr_tag(e)) {
        case expr_kind::Ctor:
            return value { alloc_ctor(expr_ctor_info(e), expr_ctor_args(e)) };
        case expr_kind::Reset: {
            object * o = var(expr_reset_obj(e)).m_obj;
            if (is_exclusive(o)) {
                for (size_t i = 0; i < expr_reset_num_objs(e).get_small_value(); i++) cnstr_release(o, i);
                return o;
            } else {
                dec_ref(o);
                return box(0);
            }
        }
        case expr_kind::Reuse: {
            object * o = var(expr_reuse_obj(e)).m_obj;
            if (is_scalar(o)) {
                return alloc_ctor(expr_reuse_ctor(e), expr_reuse_args(e));
            } else {
                if (expr_reuse_update_header(e))
                    cnstr_set_tag(o, ctor_info_tag(expr_reuse_ctor(e)).get_small_value());
                for (size_t i = 0; i < expr_reuse_args(e).size(); i++)
                    cnstr_set(o, i, eval_arg(expr_reuse_args(e)[i]).m_obj);
                return o;
            }
        }
        case expr_kind::Proj:
            return cnstr_get(var(expr_proj_obj(e)).m_obj, expr_proj_idx(e).get_small_value());
        case expr_kind::UProj:
            return cnstr_get_usize(var(expr_uproj_obj(e)).m_obj, expr_uproj_idx(e).get_small_value());
        case expr_kind::SProj: {
            size_t offset = expr_sproj_idx(e).get_small_value() * sizeof(void *) + expr_sproj_offset(e).get_small_value();
            object * o = var(expr_sproj_obj(e)).m_obj;
            switch (t) {
                case type::Float: return value::from_float(cnstr_get_float(o, offset));
                case type::Float32: return value::from_float32(cnstr_get_float32(o, offset));
                case type::UInt8: return cnstr_get_uint8(o, offset);
                case type::UInt16: return cnstr_get_uint16(o, offset);
                case type::UInt32: return cnstr_get_uint32(o, offset);
                case type::UInt64: return cnstr_get_uint64(o, offset);
                default: break;
            }
            throw exception("invalid instruction");
        }
        case expr_kind::FAp: {
            array_ref<arg> const & fargs = expr_fap_args(e);
            if (fargs.size()) {
                symbol_info * sym = lookup_symbol(expr_fap_fun(e));
                value arg_buf[16];
                value * argv = fargs.size() <= 16 ? arg_buf : static_cast<value *>(LEAN_ALLOCA(fargs.size() * sizeof(value))); // NOLINT
                for (size_t i = 0; i < fargs.size(); i++) argv[i] = eval_arg(fargs[i]);
                return invoke_symbol_values(*sym, fargs.size(), argv);
            } else {
                return load_sym(nullptr, expr_fap_fun(e), t);
            }
        }
        case expr_kind::PAp: {
            symbol_info * sym = lookup_symbol(expr_pap_fun(e));
            array_ref<arg> const & pargs = expr_pap_args(e);
            if (sym->m_boxed_addr) {
                object * cls = alloc_closure(sym->m_boxed_addr, sym->m_arity, pargs.size());
                for (unsigned i = 0; i < pargs.size(); i++) closure_set(cls, i, eval_arg(pargs[i]).m_obj);
                return cls;
            } else {
                object ** args = static_cast<object **>(LEAN_ALLOCA(pargs.size() * sizeof(object *))); // NOLINT
                for (size_t i = 0; i < pargs.size(); i++) args[i] = eval_arg(pargs[i]).m_obj;
                return mk_stub_closure(sym->m_decl, pargs.size(), args);
            }
        }
        case expr_kind::Ap: {
            array_ref<arg> const & aargs = expr_ap_args(e);
            object ** args = static_cast<object **>(LEAN_ALLOCA(aargs.size() * sizeof(object *))); // NOLINT
            for (size_t i = 0; i < aargs.size(); i++) args[i] = eval_arg(aargs[i]).m_obj;
            return apply_n(var(expr_ap_fun(e)).m_obj, aargs.size(), args);
        }
        case expr_kind::Box:
            return box_t(var(expr_box_obj(e)), expr_box_type(e));
        case expr_kind::Unbox:
            return unbox_t(var(expr_unbox_obj(e)).m_obj, t);
        case expr_kind::Lit:
            switch (lit_val_tag(expr_lit_val(e))) {
            case lit_val_kind::Num: {
                nat const & n = lit_val_num(expr_lit_val(e));
                switch (t) {
                case type::Float:   lean_inc(n.raw()); return value::from_float(lean_float_of_nat(n.raw()));
                case type::Float32: lean_inc(n.raw()); return value::from_float32(lean_float32_of_nat(n.raw()));
                case type::UInt8: case type::UInt16: case type::UInt32: case type::USize:
                    return lean_usize_of_nat(n.raw());
                case type::UInt64: return lean_uint64_of_nat(n.raw());
                case type::Object: case type::Tagged: case type::TObject:
                    return n.to_obj_arg();
                default: break;
                }
                throw exception("invalid instruction");
            }
            case lit_val_kind::Str:
                return lit_val_str(expr_lit_val(e)).to_obj_arg();
            }
            break;
        case expr_kind::IsShared:
            return !is_exclusive(var(expr_is_shared_obj(e)).m_obj);
        case expr_kind::IsTaggedPtr:
            return !is_scalar(var(expr_is_tagged_ptr_obj(e)).m_obj);
        }
        throw exception(sstream() << "unexpected instruction kind " << static_cast<unsigned>(expr_tag(e)));
    }

    value eval_body_ast(decl const & d) {
        fn_body const & b0 = decl_fun_body(d);
        auto const & info = cnstr_get_ref_t<object_ref>(d, 4);
        size_t args_end = get_frame().m_arg_bp + cnstr_get_ref_t<nat>(info, 2).get_small_value();
        m_arg_stack.resize(args_end);
        m_jp_stack.resize(get_frame().m_jp_bp + cnstr_get_ref_t<nat>(info, 1).get_small_value());
        check_system();
        std::reference_wrapper<fn_body const> b(b0);
        while (true) {
            DEBUG_CODE(lean_trace(*g_interpreter_step,
                                  tout() << std::string(m_call_stack.size(), ' ') << format_fn_body_head(b) << "\n";);)
            switch (fn_body_tag(b)) {
            case fn_body_kind::VDecl: {
                expr const & e = fn_body_vdecl_expr(b);
                fn_body const & cont = fn_body_vdecl_cont(b);
                if (fn_body_tag(cont) == fn_body_kind::Ret &&
                    expr_tag(e) == expr_kind::FAp &&
                    !arg_is_irrelevant(fn_body_ret_arg(cont)) &&
                    arg_var_id(fn_body_ret_arg(cont)) == fn_body_vdecl_var(b) &&
                    lean_name_eq(expr_fap_fun(e).raw(), get_frame().m_fn)) {
                    array_ref<arg> const & args = expr_fap_args(e);
                    size_t old_size = m_arg_stack.size();
                    for (const auto & arg : args) m_arg_stack.push_back(eval_arg(arg));
                    for (size_t i = 0; i < args.size(); i++) m_arg_stack[get_frame().m_arg_bp + i] = m_arg_stack[old_size + i];
                    m_arg_stack.resize(args_end);
                    b = b0;
                    check_system();
                    break;
                }
                value v = eval_expr_ast(e, fn_body_vdecl_type(b));
                var(fn_body_vdecl_var(b)) = v;
                DEBUG_CODE(lean_trace(*g_interpreter_step,
                                      tout() << std::string(m_call_stack.size(), ' ') << "=> x_";
                                      tout() << fn_body_vdecl_var(b).get_small_value() << " = ";
                                      print_value(tout(), var(fn_body_vdecl_var(b)), fn_body_vdecl_type(b));
                                      tout() << "\n";);)
                b = cont;
                break;
            }
            case fn_body_kind::JDecl: {
                size_t i = get_frame().m_jp_bp + fn_body_jdecl_id(b).get_small_value() - 1;
                lean_assert(i < m_jp_stack.size());
                m_jp_stack[i] = &b.get();
                b = fn_body_jdecl_cont(b);
                break;
            }
            case fn_body_kind::Set: {
                object * o = var(fn_body_set_var(b)).m_obj;
                lean_assert(is_exclusive(o));
                cnstr_set(o, fn_body_set_idx(b).get_small_value(), eval_arg(fn_body_set_arg(b)).m_obj);
                b = fn_body_set_cont(b);
                break;
            }
            case fn_body_kind::SetTag: {
                object * o = var(fn_body_set_tag_var(b)).m_obj;
                lean_assert(is_exclusive(o));
                cnstr_set_tag(o, fn_body_set_tag_cidx(b).get_small_value());
                b = fn_body_set_tag_cont(b);
                break;
            }
            case fn_body_kind::USet: {
                object * o = var(fn_body_uset_target(b)).m_obj;
                lean_assert(is_exclusive(o));
                cnstr_set_usize(o, fn_body_uset_idx(b).get_small_value(), var(fn_body_uset_source(b)).m_num);
                b = fn_body_uset_cont(b);
                break;
            }
            case fn_body_kind::SSet: {
                object * o = var(fn_body_sset_target(b)).m_obj;
                size_t offset = fn_body_sset_idx(b).get_small_value() * sizeof(void *) + fn_body_sset_offset(b).get_small_value();
                value v = var(fn_body_sset_source(b));
                lean_assert(is_exclusive(o));
                switch (fn_body_sset_type(b)) {
                    case type::Float: cnstr_set_float(o, offset, v.m_float); break;
                    case type::Float32: cnstr_set_float32(o, offset, v.m_float32); break;
                    case type::UInt8: cnstr_set_uint8(o, offset, v.m_num); break;
                    case type::UInt16: cnstr_set_uint16(o, offset, v.m_num); break;
                    case type::UInt32: cnstr_set_uint32(o, offset, v.m_num); break;
                    case type::UInt64: cnstr_set_uint64(o, offset, v.m_num); break;
                    default: throw exception(sstream() << "invalid instruction");
                }
                b = fn_body_sset_cont(b);
                break;
            }
            case fn_body_kind::Inc:
                inc(var(fn_body_inc_var(b)).m_obj, fn_body_inc_val(b).get_small_value());
                b = fn_body_inc_cont(b);
                break;
            case fn_body_kind::Dec: {
                size_t n = fn_body_dec_val(b).get_small_value();
                for (size_t i = 0; i < n; i++) dec(var(fn_body_dec_var(b)).m_obj);
                b = fn_body_dec_cont(b);
                break;
            }
            case fn_body_kind::Del:
                lean_del_object(var(fn_body_del_var(b)).m_obj);
                b = fn_body_del_cont(b);
                break;
            case fn_body_kind::Case: {
                array_ref<alt_core> const & alts = fn_body_case_alts(b);
                value v = var(fn_body_case_var(b));
                unsigned tag = type_is_scalar(fn_body_case_var_type(b)) ? static_cast<unsigned>(v.m_num) : lean_obj_tag(v.m_obj);
                for (alt_core const & a : alts) {
                    switch (alt_core_tag(a)) {
                        case alt_core_kind::Ctor:
                            if (tag == ctor_info_tag(alt_core_ctor_info(a)).get_small_value()) {
                                b = alt_core_ctor_cont(a);
                                goto done;
                            }
                            break;
                        case alt_core_kind::Default:
                            b = alt_core_default_cont(a);
                            goto done;
                    }
                }
                throw exception("incomplete case");
                done: break;
            }
            case fn_body_kind::Ret:
                return eval_arg(fn_body_ret_arg(b));
            case fn_body_kind::Jmp: {
                fn_body const & jp = *m_jp_stack[get_frame().m_jp_bp + fn_body_jmp_jp(b).get_small_value() - 1];
                lean_assert(fn_body_jdecl_params(jp).size() == fn_body_jmp_args(b).size());
                for (size_t i = 0; i < fn_body_jdecl_params(jp).size(); i++) {
                    var(param_var(fn_body_jdecl_params(jp)[i])) = eval_arg(fn_body_jmp_args(b)[i]);
                }
                b = fn_body_jdecl_body(jp);
                break;
            }
            case fn_body_kind::Unreachable:
                throw exception("unreachable code");
            }
        }
    }

    object * stub_m(object ** args) {
        decl d(args[2]);
        size_t old_arg_sz = m_arg_stack.size();
        size_t old_jp_sz = m_jp_stack.size();
        size_t old_call_sz = m_call_stack.size();
        compiled_fn * cf = nullptr;
#ifndef LEAN_DEBUG
        cf = get_or_compile_stub_decl(d);
#endif
        if (cf && cf->m_valid) {
            size_t arity = cf->m_arity;
            size_t needed = old_arg_sz + cf->m_frame_size;
            if (m_arg_stack.size() < needed)
                m_arg_stack.resize(needed);
            value * dst_frame = m_arg_stack.data() + old_arg_sz;
            for (size_t i = 0; i < arity; i++) dst_frame[i] = args[3 + i];
            push_frame_raw(cf->m_fn_raw, old_arg_sz);
            stack_guard sg{m_arg_stack, m_jp_stack, m_call_stack, old_arg_sz, old_jp_sz, old_call_sz};
            return eval_compiled(*cf, old_arg_sz).m_obj;
        } else {
            size_t arity = decl_params(d).size();
            for (size_t i = 0; i < arity; i++) m_arg_stack.push_back(args[3 + i]);
            push_frame_raw(decl_fun_id(d).raw(), old_arg_sz);
            stack_guard sg{m_arg_stack, m_jp_stack, m_call_stack, old_arg_sz, old_jp_sz, old_call_sz};
            return eval_body_ast(d).m_obj;
        }
    }

    static object * stub_m_aux(object ** args) {
        elab_environment env(args[0]);
        options opts(args[1]);
        return with_interpreter<object *>(env, opts, decl_fun_id(TO_REF(decl, args[2])), [&](interpreter & interp) {
            return interp.stub_m(args);
        });
    }

    static object * stub_3_aux(object * x_1, object * x_2, object * x_3) { object * args[] = { x_1, x_2, x_3 }; return interpreter::stub_m_aux(args); }
    static object * stub_4_aux(object * x_1, object * x_2, object * x_3, object * x_4) { object * args[] = { x_1, x_2, x_3, x_4 }; return interpreter::stub_m_aux(args); }
    static object * stub_5_aux(object * x_1, object * x_2, object * x_3, object * x_4, object * x_5) { object * args[] = { x_1, x_2, x_3, x_4, x_5 }; return interpreter::stub_m_aux(args); }
    static object * stub_6_aux(object * x_1, object * x_2, object * x_3, object * x_4, object * x_5, object * x_6) { object * args[] = { x_1, x_2, x_3, x_4, x_5, x_6 }; return interpreter::stub_m_aux(args); }
    static object * stub_7_aux(object * x_1, object * x_2, object * x_3, object * x_4, object * x_5, object * x_6, object * x_7) { object * args[] = { x_1, x_2, x_3, x_4, x_5, x_6, x_7 }; return interpreter::stub_m_aux(args); }
    static object * stub_8_aux(object * x_1, object * x_2, object * x_3, object * x_4, object * x_5, object * x_6, object * x_7, object * x_8) { object * args[] = { x_1, x_2, x_3, x_4, x_5, x_6, x_7, x_8 }; return interpreter::stub_m_aux(args); }
    static object * stub_9_aux(object * x_1, object * x_2, object * x_3, object * x_4, object * x_5, object * x_6, object * x_7, object * x_8, object * x_9) { object * args[] = { x_1, x_2, x_3, x_4, x_5, x_6, x_7, x_8, x_9 }; return interpreter::stub_m_aux(args); }
    static object * stub_10_aux(object * x_1, object * x_2, object * x_3, object * x_4, object * x_5, object * x_6, object * x_7, object * x_8, object * x_9, object * x_10) { object * args[] = { x_1, x_2, x_3, x_4, x_5, x_6, x_7, x_8, x_9, x_10 }; return interpreter::stub_m_aux(args); }
    static object * stub_11_aux(object * x_1, object * x_2, object * x_3, object * x_4, object * x_5, object * x_6, object * x_7, object * x_8, object * x_9, object * x_10, object * x_11) { object * args[] = { x_1, x_2, x_3, x_4, x_5, x_6, x_7, x_8, x_9, x_10, x_11 }; return interpreter::stub_m_aux(args); }
    static object * stub_12_aux(object * x_1, object * x_2, object * x_3, object * x_4, object * x_5, object * x_6, object * x_7, object * x_8, object * x_9, object * x_10, object * x_11, object * x_12) { object * args[] = { x_1, x_2, x_3, x_4, x_5, x_6, x_7, x_8, x_9, x_10, x_11, x_12 }; return interpreter::stub_m_aux(args); }
    static object * stub_13_aux(object * x_1, object * x_2, object * x_3, object * x_4, object * x_5, object * x_6, object * x_7, object * x_8, object * x_9, object * x_10, object * x_11, object * x_12, object * x_13) { object * args[] = { x_1, x_2, x_3, x_4, x_5, x_6, x_7, x_8, x_9, x_10, x_11, x_12, x_13 }; return interpreter::stub_m_aux(args); }
    static object * stub_14_aux(object * x_1, object * x_2, object * x_3, object * x_4, object * x_5, object * x_6, object * x_7, object * x_8, object * x_9, object * x_10, object * x_11, object * x_12, object * x_13, object * x_14) { object * args[] = { x_1, x_2, x_3, x_4, x_5, x_6, x_7, x_8, x_9, x_10, x_11, x_12, x_13, x_14 }; return interpreter::stub_m_aux(args); }
    static object * stub_15_aux(object * x_1, object * x_2, object * x_3, object * x_4, object * x_5, object * x_6, object * x_7, object * x_8, object * x_9, object * x_10, object * x_11, object * x_12, object * x_13, object * x_14, object * x_15) { object * args[] = { x_1, x_2, x_3, x_4, x_5, x_6, x_7, x_8, x_9, x_10, x_11, x_12, x_13, x_14, x_15 }; return interpreter::stub_m_aux(args); }
    static object * stub_16_aux(object * x_1, object * x_2, object * x_3, object * x_4, object * x_5, object * x_6, object * x_7, object * x_8, object * x_9, object * x_10, object * x_11, object * x_12, object * x_13, object * x_14, object * x_15, object * x_16) { object * args[] = { x_1, x_2, x_3, x_4, x_5, x_6, x_7, x_8, x_9, x_10, x_11, x_12, x_13, x_14, x_15, x_16 }; return interpreter::stub_m_aux(args); }

    void * get_stub(unsigned params) {
        switch (params) {
            case 0: case 1: case 2: lean_unreachable(); // Every stub captures the environment, options and declaration.
            case 3: return reinterpret_cast<void *>(stub_3_aux);
            case 4: return reinterpret_cast<void *>(stub_4_aux);
            case 5: return reinterpret_cast<void *>(stub_5_aux);
            case 6: return reinterpret_cast<void *>(stub_6_aux);
            case 7: return reinterpret_cast<void *>(stub_7_aux);
            case 8: return reinterpret_cast<void *>(stub_8_aux);
            case 9: return reinterpret_cast<void *>(stub_9_aux);
            case 10: return reinterpret_cast<void *>(stub_10_aux);
            case 11: return reinterpret_cast<void *>(stub_11_aux);
            case 12: return reinterpret_cast<void *>(stub_12_aux);
            case 13: return reinterpret_cast<void *>(stub_13_aux);
            case 14: return reinterpret_cast<void *>(stub_14_aux);
            case 15: return reinterpret_cast<void *>(stub_15_aux);
            case 16: return reinterpret_cast<void *>(stub_16_aux);
            default: return reinterpret_cast<void *>(stub_m_aux);
        }
    }

public:
    explicit interpreter(elab_environment const & env, options const & opts)
        : m_arg_stack(g_tl_cache.m_arg_stack),
          m_jp_stack(g_tl_cache.m_jp_stack),
          m_call_stack(g_tl_cache.m_call_stack),
          m_saved_arg_size(m_arg_stack.size()),
          m_saved_jp_size(m_jp_stack.size()),
          m_saved_call_size(m_call_stack.size()),
          m_env(env),
          m_opts(opts) {
        m_prefer_native = opts.get_bool(*g_interpreter_prefer_native, LEAN_DEFAULT_INTERPRETER_PREFER_NATIVE);
        env_import_key key = env_import_key{object_ref(l_Lean_Environment_header(env.raw())), m_prefer_native};
        m_bucket = g_tl_cache.acquire_bucket(key, g_interpreter == nullptr);
    }

    interpreter(interpreter const &) = delete;

    ~interpreter() {
        m_constant_cache.for_each([](lean_object *, constant_cache_entry & e) {
            if (!e.m_is_scalar) dec(e.m_val.m_obj);
        });
        m_arg_stack.resize(m_saved_arg_size);
        m_jp_stack.resize(m_saved_jp_size);
        m_call_stack.resize(m_saved_call_size);
        if (m_saved_arg_size == 0 && m_arg_stack.capacity() > 4096) {
            std::vector<value>().swap(m_arg_stack);
        }
    }

    object * call_boxed(name const & fn, unsigned n, object ** args) {
        symbol_info * sym = lookup_symbol(fn);
        unsigned arity = sym->m_arity;
        object * r;
        if (arity == 0) {
            type t = sym->m_ret_type;
            r = box_t(load_sym(sym, fn, t), t);
            if (!type_is_scalar(t)) inc(r);
        } else if (sym->m_boxed_addr) {
            if (n == arity) return curry(sym->m_boxed_addr, arity, args);
            r = alloc_closure(sym->m_boxed_addr, arity, 0);
        } else {
            option_ref<decl> boxed = find_ir_decl_boxed(m_env, fn);
            decl d = boxed ? boxed.get_val() : sym->m_decl;
            if (n == arity) {
                size_t old_arg_sz = m_arg_stack.size();
                size_t old_jp_sz = m_jp_stack.size();
                size_t old_call_sz = m_call_stack.size();
                compiled_fn * cf = nullptr;
#ifndef LEAN_DEBUG
                cf = (d.raw() == sym->m_decl.raw()) ? ensure_compiled(*sym) : get_or_compile_stub_decl(d);
#endif
                if (cf && cf->m_valid) {
                    size_t needed = old_arg_sz + cf->m_frame_size;
                    if (m_arg_stack.size() < needed) m_arg_stack.resize(needed);
                    value * dst_frame = m_arg_stack.data() + old_arg_sz;
                    for (unsigned i = 0; i < arity; i++) dst_frame[i] = args[i];
                    push_frame_raw(cf->m_fn_raw, old_arg_sz);
                    stack_guard sg{m_arg_stack, m_jp_stack, m_call_stack, old_arg_sz, old_jp_sz, old_call_sz};
                    return eval_compiled(*cf, old_arg_sz).m_obj;
                }
            }
            r = mk_stub_closure(d, 0, nullptr);
        }
        if (n > 0) r = apply_n(r, n, args);
        return r;
    }

    uint32 run_main(list_ref<string_ref> const & args) {
        decl d = get_decl("main");
        array_ref<param> const & params = decl_params(d);
        buffer<object *> call_args;
        if (params.size() == 2) {
            call_args.push_back(args.to_obj_arg());
        } else {
            lean_assert(params.size() == 1);
        }
        object * w = io_mk_world();
        call_args.push_back(w);
        w = call_boxed("main", call_args.size(), &call_args[0]);
        if (io_result_is_ok(w)) {
            int ret = 0;
            lean::expr ret_ty = m_env.get("main").get_type();
            if (is_arrow(ret_ty)) ret_ty = binding_body(ret_ty);
            if (is_const(app_arg(ret_ty), get_uint32_name())) {
                ret = unbox_uint32(io_result_get_value(w));
            }
            dec_ref(w);
            return ret;
        } else {
            io_result_show_error(w);
            dec_ref(w);
            return 1;
        }
    }

    object * run_init(name const & decl_name, name const & init_decl) {
        try {
            object * args[] = { io_mk_world() };
            object * r = call_boxed(init_decl, 1, args);
            if (io_result_is_ok(r)) {
                object * o = io_result_get_value(r);
                mark_persistent(o);
                dec_ref(r);
                symbol_info * sym = lookup_symbol(decl_name);
                if (sym->m_boxed_addr) {
                    *((object **)sym->m_boxed_addr) = o;
                } else {
                    g_init_globals->insert({ decl_name, o });
                }
                return lean_io_result_mk_ok(box(0));
            } else {
                return r;
            }
        } catch (exception & ex) {
            return io_result_mk_error(ex.what());
        }
    }
};

extern "C" object * lean_decl_get_sorry_dep(object * env, object * n);

static inline optional<name> get_sorry_dep(elab_environment const & env, name const & n) {
    return option_ref<name>(lean_decl_get_sorry_dep(env.to_obj_arg(), n.to_obj_arg())).get();
}

object * run_boxed(elab_environment const & env, options const & opts, name const & fn, unsigned n, object **args) {
    if (optional<name> decl_with_sorry = get_sorry_dep(env, fn)) {
        throw exception(sstream() << "cannot evaluate code because '" << *decl_with_sorry
            << "' uses 'sorry' and/or contains errors");
    }
    return interpreter::with_interpreter<object *>(env, opts, fn, [&](interpreter & interp) { return interp.call_boxed(fn, n, args); });
}

uint32 run_main(elab_environment const & env, options const & opts, list_ref<string_ref> const & args) {
    return interpreter::with_interpreter<uint32>(env, opts, "main", [&](interpreter & interp) { return interp.run_main(args); });
}

extern "C" LEAN_EXPORT uint32_t lean_eval_main(b_obj_arg env, b_obj_arg opts, b_obj_arg args) {
    return run_main(TO_REF(elab_environment, env), TO_REF(options, opts), TO_REF(list_ref<string_ref>, args));
}

extern "C" LEAN_EXPORT object * lean_eval_const(object * env, object * opts, object * c) {
    try {
        return mk_cnstr(1, run_boxed(TO_REF(elab_environment, env), TO_REF(options, opts), TO_REF(name, c), 0, 0)).steal();
    } catch (exception & ex) {
        return mk_cnstr(0, string_ref(ex.what())).steal();
    }
}

extern "C" LEAN_EXPORT obj_res lean_run_mod_init_core(b_obj_arg sym) {
    if (void * init = lookup_symbol_in_cur_exe(string_cstr(sym))) {
        auto init_fn = reinterpret_cast<object *(*)(uint8_t)>(init);
        uint8_t builtin = 0;
        object * r = init_fn(builtin);
        if (io_result_is_ok(r)) {
            dec_ref(r);
            return lean_io_result_mk_ok(box(true));
        } else {
            return r;
        }
    } else {
        return lean_io_result_mk_ok(box(false));
    }
}

extern "C" LEAN_EXPORT object * lean_run_init(object * env, object * opts, object * decl, object * init_decl) {
    return interpreter::with_interpreter<object *>(TO_REF(elab_environment, env), TO_REF(options, opts), TO_REF(name, decl), [&](interpreter & interp) {
        return interp.run_init(TO_REF(name, decl), TO_REF(name, init_decl));
    });
}
}

void initialize_ir_interpreter() {
    ir::g_interpreter_prefer_native = new name({"interpreter", "prefer_native"});
    mark_persistent(ir::g_interpreter_prefer_native->raw());
    ir::g_init_globals = new name_hash_map<object *>();
    register_bool_option(*ir::g_interpreter_prefer_native, LEAN_DEFAULT_INTERPRETER_PREFER_NATIVE, "(interpreter) whether to use precompiled code where available");
    DEBUG_CODE({
        ir::g_interpreter_call = new name({"interpreter", "call"});
        mark_persistent(ir::g_interpreter_call->raw());
        register_trace_class(*ir::g_interpreter_call);
        ir::g_interpreter_step = new name({"interpreter", "step"});
        mark_persistent(ir::g_interpreter_step->raw());
        register_trace_class(*ir::g_interpreter_step);
    });
    ir::g_native_symbol_cache = new name_hash_map<ir::native_symbol_cache_entry>();
    ir::g_non_native_modules = new name_hash_map<bool>();
    ir::g_native_symbol_cache_mutex = new std::shared_mutex();
    ir::g_tl_caches_mutex = new std::mutex();
    ir::g_tl_caches = new std::vector<ir::tl_interp_cache *>();
    ir::init_intrinsics_table();
}

void finalize_ir_interpreter() {
    if (ir::g_tl_caches_mutex && ir::g_tl_caches) {
        std::lock_guard<std::mutex> lk(*ir::g_tl_caches_mutex);
        for (ir::tl_interp_cache * c : *ir::g_tl_caches) {
            c->clear_all();
            c->m_registered = false;
        }
        ir::g_tl_caches->clear();
    }
    delete ir::g_intrinsics;
    ir::g_intrinsics = nullptr;
    delete ir::g_tl_caches;
    ir::g_tl_caches = nullptr;
    delete ir::g_tl_caches_mutex;
    ir::g_tl_caches_mutex = nullptr;
    delete ir::g_non_native_modules;
    delete ir::g_native_symbol_cache_mutex;
    ir::g_native_symbol_cache_mutex = nullptr;
    delete ir::g_native_symbol_cache;
    ir::g_native_symbol_cache = nullptr;
    DEBUG_CODE({
        delete ir::g_interpreter_call;
        delete ir::g_interpreter_step;
    });
    delete ir::g_init_globals;
    delete ir::g_interpreter_prefer_native;
}
}
