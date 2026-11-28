/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <algorithm>
#include <cmath>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "util/set.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* Closure combinators, the EDF surface, and the generic-surface composition
 * nodes: add/mix/multiply over BSDF and EDF closures (LAMA combinators move
 * fused with their non-LAMA twins), the uniform/generalized-schlick EDFs,
 * ND_surface / ND_mix_surfaceshader / two-sided ND_surfacematerial /
 * ND_lama_surface / ND_dot_surfaceshader. */

/** Real BSDF closure *combinators* -- lower onto Cycles' only two real
 *  closure-combining node types, AddClosureNode and MixClosureNode (see
 *  scene/shader_nodes.h ~1186-1206; there is no third combining node in this
 *  codebase, e.g. no per-channel/vector closure-weighting node exists).
 *
 *  ND_layer_bsdf is a deliberate, documented boundary and is NOT in this
 *  list: MaterialX's real layering semantics
 *  (libraries/pbrlib/genglsl/mx_layer_bsdf.glsl) are
 *      result.response  = top.response + base.response * top.throughput
 *      result.throughput = top.throughput * base.throughput
 *  i.e. true energy-conserving vertical layering keyed on the *top* layer's
 *  own throughput (transmittance) -- a per-closure quantity that OSL/full
 *  closure trees carry but Cycles' node-graph (AddClosureNode/
 *  MixClosureNode) has no access to. Neither combining node reproduces this;
 *  approximating it with add/mix would be exactly the "proxy/substitute"
 *  mapping this project forbids, so ND_layer_bsdf is honestly rejected
 *  (it never registers and validate()'s trailing rejection refuses it)
 *  rather than implemented. */
constexpr const char *add_bsdf_id = "ND_add_bsdf";
constexpr const char *mix_bsdf_id = "ND_mix_bsdf";
constexpr const char *multiply_bsdff_id = "ND_multiply_bsdfF";
constexpr const char *multiply_bsdfc_id = "ND_multiply_bsdfC";
constexpr const char *lama_add_bsdf_id = "ND_lama_add_bsdf";
constexpr const char *lama_mix_bsdf_id = "ND_lama_mix_bsdf";
constexpr const char *lama_add_edf_id = "ND_lama_add_edf";
constexpr const char *lama_mix_edf_id = "ND_lama_mix_edf";
constexpr const char *generic_surface_id = "ND_surface";
constexpr const char *mix_surfaceshader_id = "ND_mix_surfaceshader";
constexpr const char *lama_surface_id = "ND_lama_surface";
constexpr const char *surface_material_id = "ND_surfacematerial";
constexpr const char *dot_surfaceshader_id = "ND_dot_surfaceshader";
constexpr const char *uniform_edf_id = "ND_uniform_edf";
constexpr const char *mix_edf_id = "ND_mix_edf";
constexpr const char *add_edf_id = "ND_add_edf";
constexpr const char *multiply_edff_id = "ND_multiply_edfF";
constexpr const char *multiply_edfc_id = "ND_multiply_edfC";
constexpr const char *generalized_schlick_edf_id = "ND_generalized_schlick_edf";
constexpr const char *lama_emission_id = "ND_lama_emission";

/* Leaf closure and surface-model ids consulted by this file's membership
 * services; their branches live in lower_closures_leaf.cpp and (surface
 * models) graph.cpp. */
constexpr const char *burley_diffuse_bsdf_id = "ND_burley_diffuse_bsdf";
constexpr const char *oren_nayar_diffuse_bsdf_id = "ND_oren_nayar_diffuse_bsdf";
constexpr const char *translucent_bsdf_id = "ND_translucent_bsdf";
constexpr const char *sheen_bsdf_id = "ND_sheen_bsdf";
constexpr const char *subsurface_bsdf_id = "ND_subsurface_bsdf";
constexpr const char *conductor_bsdf_id = "ND_conductor_bsdf";
constexpr const char *dielectric_bsdf_id = "ND_dielectric_bsdf";
constexpr const char *chiang_hair_bsdf_id = "ND_chiang_hair_bsdf";
constexpr const char *generalized_schlick_bsdf_id = "ND_generalized_schlick_bsdf";
constexpr const char *lama_diffuse_id = "ND_lama_diffuse";
constexpr const char *lama_translucent_id = "ND_lama_translucent";
constexpr const char *lama_sss_id = "ND_lama_sss";
constexpr const char *lama_sheen_id = "ND_lama_sheen";
constexpr const char *lama_conductor_id = "ND_lama_conductor";
constexpr const char *lama_iridescence_id = "ND_lama_iridescence";
constexpr const char *standard_surface_id = "ND_standard_surface_surfaceshader";
constexpr const char *open_pbr_surface_id = "ND_open_pbr_surface_surfaceshader";

/* File-local copies of the leaf family's membership predicates (ledgered:
 * lower_closures_leaf.cpp holds the moved originals; graph.cpp keeps its own
 * is_lama_microfacet_surface_bsdf for the staying
 * generic_surface_closure_output_name service). */
bool is_lama_direct_leaf_bsdf(const string &nodedef)
{
  return nodedef == lama_diffuse_id || nodedef == lama_translucent_id || nodedef == lama_sss_id ||
         nodedef == lama_sheen_id;
}

bool is_lama_microfacet_surface_bsdf(const string &nodedef)
{
  return nodedef == lama_conductor_id || nodedef == lama_iridescence_id;
}

bool is_bsdf_combinator(const string &nodedef)
{
  return nodedef == add_bsdf_id || nodedef == mix_bsdf_id || nodedef == multiply_bsdff_id ||
         nodedef == multiply_bsdfc_id || nodedef == lama_add_bsdf_id ||
         nodedef == lama_mix_bsdf_id;
}

bool supported_generic_surface_closure(const string &nodedef)
{
  return nodedef == burley_diffuse_bsdf_id || nodedef == oren_nayar_diffuse_bsdf_id ||
         nodedef == translucent_bsdf_id || nodedef == sheen_bsdf_id ||
         nodedef == subsurface_bsdf_id || nodedef == conductor_bsdf_id ||
         nodedef == dielectric_bsdf_id || nodedef == chiang_hair_bsdf_id ||
         nodedef == generalized_schlick_bsdf_id || is_lama_direct_leaf_bsdf(nodedef) ||
         is_lama_microfacet_surface_bsdf(nodedef) || nodedef == uniform_edf_id ||
         nodedef == lama_emission_id || nodedef == dot_surfaceshader_id ||
         nodedef == mix_bsdf_id || nodedef == mix_edf_id || nodedef == add_bsdf_id ||
         nodedef == add_edf_id || nodedef == multiply_bsdff_id || nodedef == multiply_bsdfc_id ||
         nodedef == multiply_edff_id || nodedef == multiply_edfc_id ||
         nodedef == lama_add_bsdf_id || nodedef == lama_mix_bsdf_id ||
         nodedef == lama_add_edf_id || nodedef == lama_mix_edf_id ||
         nodedef == generalized_schlick_edf_id;
}

/** ND_surface thin_walled=true admission (mirrors the reader's
 *  thin_walled_invariant_bsdf()). MaterialX thin_walled only changes how
 *  transmitted light enters the object (refraction into a closed medium or a
 *  subsurface walk vs. straight through a thin sheet); the OSL reference
 *  mx_surface ignores it entirely. Every Cycles closure that neither refracts
 *  nor enters a volume is already a two-sided thin sheet, so a bsdf tree made
 *  only of such closures lowers identically for thin_walled true and false:
 *  exact, not approximate. Refracting/volumetric leaves fail closed. */
bool thin_walled_invariant_closure(const unordered_map<string, const Node *> &nodes_by_name,
                                   const string &node_name,
                                   const int depth = 0)
{
  const auto it = nodes_by_name.find(node_name);
  if (depth > 64 || it == nodes_by_name.end()) {
    return false;
  }
  const Node &node = *it->second;
  if (node.nodedef == translucent_bsdf_id || node.nodedef == oren_nayar_diffuse_bsdf_id ||
      node.nodedef == burley_diffuse_bsdf_id || node.nodedef == sheen_bsdf_id ||
      node.nodedef == conductor_bsdf_id || node.nodedef == lama_diffuse_id ||
      node.nodedef == lama_translucent_id || node.nodedef == lama_sheen_id ||
      node.nodedef == lama_conductor_id || node.nodedef == generalized_schlick_bsdf_id)
  {
    /* generalized_schlick_bsdf is only ever admitted as scatter_mode R. */
    return true;
  }
  if (node.nodedef == mix_bsdf_id || node.nodedef == add_bsdf_id ||
      node.nodedef == multiply_bsdff_id || node.nodedef == multiply_bsdfc_id ||
      node.nodedef == lama_add_bsdf_id || node.nodedef == lama_mix_bsdf_id)
  {
    bool has_closure = false;
    for (const auto &[name, link] : node.links) {
      if (link.type != Type::SurfaceShader && link.type != Type::BSDF) {
        continue;
      }
      has_closure = true;
      if (!thin_walled_invariant_closure(nodes_by_name, link.source_node, depth + 1)) {
        return false;
      }
    }
    return has_closure;
  }
  return false;
}

Type generic_surface_closure_type(const string &nodedef)
{
  if (nodedef == uniform_edf_id || nodedef == lama_emission_id || nodedef == mix_edf_id ||
      nodedef == add_edf_id || nodedef == lama_mix_edf_id || nodedef == lama_add_edf_id ||
      nodedef == multiply_edff_id || nodedef == multiply_edfc_id ||
      nodedef == generalized_schlick_edf_id)
  {
    return Type::LightShader;
  }
  return Type::SurfaceShader;
}

bool surface_shader_mix_has_unit_opacity(const Node &node,
                                         const unordered_map<string, const Node *> &nodes_by_name,
                                         unordered_set<string> *active_nodes)
{
  if (!active_nodes->insert(node.name).second) {
    return false;
  }
  const auto finish = [&](const bool result) {
    active_nodes->erase(node.name);
    return result;
  };

  if (node.nodedef == generic_surface_id) {
    return finish(!node.links.contains("opacity") && !node.inputs.contains("opacity"));
  }
  if (node.nodedef == standard_surface_id) {
    const auto opacity = node.color3_inputs.find("opacity");
    return finish(!node.links.contains("opacity") &&
                  (opacity == node.color3_inputs.end() || opacity->second == one_float3()));
  }
  if (node.nodedef == open_pbr_surface_id) {
    /* Unit geometry_opacity (omitted or literal 1.0, never linked). */
    const auto opacity = node.inputs.find("geometry_opacity");
    return finish(!node.links.contains("geometry_opacity") &&
                  (opacity == node.inputs.end() || opacity->second == 1.0f));
  }
  if (node.nodedef == mix_surfaceshader_id) {
    const auto fg = node.links.find("fg");
    const auto bg = node.links.find("bg");
    if (fg == node.links.end() || bg == node.links.end()) {
      return finish(false);
    }
    const Node *const *fg_node = ValidateContext::find(nodes_by_name, fg->second.source_node);
    const Node *const *bg_node = ValidateContext::find(nodes_by_name, bg->second.source_node);
    if (fg_node == nullptr || bg_node == nullptr) {
      return finish(false);
    }
    return finish(surface_shader_mix_has_unit_opacity(**fg_node, nodes_by_name, active_nodes) &&
                  surface_shader_mix_has_unit_opacity(**bg_node, nodes_by_name, active_nodes));
  }
  const Type *out_type = ValidateContext::find(node.outputs, "out");
  if (out_type != nullptr && *out_type == Type::SurfaceShader &&
      supported_generic_surface_closure(node.nodedef))
  {
    return finish(true);
  }
  return finish(false);
}

bool surface_shader_mix_has_unit_opacity(const Node &node,
                                         const unordered_map<string, const Node *> &nodes_by_name)
{
  unordered_set<string> active_nodes;
  return surface_shader_mix_has_unit_opacity(node, nodes_by_name, &active_nodes);
}

/* Signature adapted on the move (ledgered): the god original took
 * nodes_by_name and called the file-internal validate_link(); the family
 * copy routes the same check through the context. */
bool multiply_bsdfc_per_channel_valid(const Node &node, const ValidateContext &ctx)
{
  const auto in1 = node.links.find("in1");
  if (in1 == node.links.end()) {
    return false;
  }
  const auto source = ctx.nodes_by_name.find(in1->second.source_node);
  if (source == ctx.nodes_by_name.end() ||
      (source->second->nodedef != "ND_oren_nayar_diffuse_bsdf" &&
       source->second->nodedef != "ND_burley_diffuse_bsdf"))
  {
    return false;
  }
  const auto link = node.links.find("in2");
  const auto literal = node.color3_inputs.find("in2");
  if ((link != node.links.end()) == (literal != node.color3_inputs.end())) {
    return false;
  }
  return link != node.links.end() ?
             ctx.valid_link(link->second, Type::Color3) :
             (std::isfinite(literal->second.x) && std::isfinite(literal->second.y) &&
              std::isfinite(literal->second.z));
}

/* ---------------------------------------------------------------------- */
/* validate() handler: the god chain's branch order and heads for this
 * family's ids (uniform_edf pair -> generic_surface -> mix_surfaceshader ->
 * surfacematerial -> dot_surfaceshader -> lama_surface -> mix pair ->
 * generalized_schlick_edf -> add pair -> multiply_edf -> multiply_bsdf ->
 * is_bsdf_combinator -> the chain's trailing rejection). */

bool validate_closures_combine(const Node &node, const ValidateContext &ctx)
{
  const unordered_map<string, const Node *> &nodes_by_name = ctx.nodes_by_name;
  /* nullptr-checked source lookup: the cross-node admission pass has already
   * verified every link target exists, so a miss is unreachable and fails
   * closed (the god chain's unguarded map reads would have thrown). */
  const auto source_nodedef = [&](const Link &link) -> const string * {
    const Node *const *entry = ValidateContext::find(nodes_by_name, link.source_node);
    return entry == nullptr ? nullptr : &(*entry)->nodedef;
  };

  if (node.nodedef == uniform_edf_id || node.nodedef == lama_emission_id) {
    const auto output = node.outputs.find("out");
    const auto color = node.links.find("color");
    const float3 *color_value = ctx.find(node.color3_inputs, "color");
    const bool has_color_value = color_value != nullptr;
    if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
        (color != node.links.end() &&
         (has_color_value || color->second.type != Type::Color3 ||
          !ctx.valid_link(color->second, Type::Color3))) ||
        (has_color_value && !ctx.finite(*color_value)) ||
        node.links.size() != size_t(color != node.links.end()) ||
        node.color3_inputs.size() != size_t(has_color_value) || !node.inputs.empty() ||
        !node.int_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == generic_surface_id) {
    const auto output = node.outputs.find("out");
    const auto bsdf = node.links.find("bsdf");
    const auto edf = node.links.find("edf");
    const auto opacity = node.links.find("opacity");
    const float *opacity_value = ctx.find(node.inputs, "opacity");
    const int *thin_walled_value = ctx.find(node.int_inputs, "thin_walled");
    const bool has_opacity_value = opacity_value != nullptr;
    const bool has_thin_walled_value = thin_walled_value != nullptr;
    const string *bsdf_nodedef = bsdf != node.links.end() ? source_nodedef(bsdf->second) : nullptr;
    const string *edf_nodedef = edf != node.links.end() ? source_nodedef(edf->second) : nullptr;
    if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
        (bsdf == node.links.end() && edf == node.links.end()) ||
        (bsdf != node.links.end() &&
         (bsdf->second.type != Type::SurfaceShader ||
          !ctx.valid_link(bsdf->second, Type::SurfaceShader) || bsdf_nodedef == nullptr ||
          !supported_generic_surface_closure(*bsdf_nodedef) ||
          generic_surface_closure_type(*bsdf_nodedef) != Type::SurfaceShader)) ||
        (edf != node.links.end() &&
         (edf->second.type != Type::SurfaceShader ||
          !ctx.valid_link(edf->second, Type::SurfaceShader) || edf_nodedef == nullptr ||
          !supported_generic_surface_closure(*edf_nodedef) ||
          generic_surface_closure_type(*edf_nodedef) != Type::LightShader)) ||
        (opacity != node.links.end() &&
         (has_opacity_value || opacity->second.type != Type::Float ||
          !ctx.valid_link(opacity->second, Type::Float))) ||
        (has_opacity_value && !std::isfinite(*opacity_value)) ||
        (has_thin_walled_value && *thin_walled_value != 0 &&
         (*thin_walled_value != 1 ||
          (bsdf != node.links.end() &&
           !thin_walled_invariant_closure(nodes_by_name, bsdf->second.source_node)))) ||
        node.links.size() != size_t(bsdf != node.links.end()) + size_t(edf != node.links.end()) +
                                 size_t(opacity != node.links.end()) ||
        node.inputs.size() != size_t(has_opacity_value) ||
        node.int_inputs.size() != size_t(has_thin_walled_value) || !node.color3_inputs.empty() ||
        !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
        !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
        !node.string_inputs.empty() || !node.asset_inputs.empty() || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == mix_surfaceshader_id) {
    const auto output = node.outputs.find("out");
    const auto fg = node.links.find("fg");
    const auto bg = node.links.find("bg");
    const auto mix = node.links.find("mix");
    const float *mix_value = ctx.find(node.inputs, "mix");
    const bool has_mix_value = mix_value != nullptr;
    const Node *const *fg_source = fg != node.links.end() ?
                                       ValidateContext::find(nodes_by_name,
                                                             fg->second.source_node) :
                                       nullptr;
    const Node *const *bg_source = bg != node.links.end() ?
                                       ValidateContext::find(nodes_by_name,
                                                             bg->second.source_node) :
                                       nullptr;
    if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
        fg == node.links.end() || bg == node.links.end() ||
        !ctx.valid_link(fg->second, Type::SurfaceShader) ||
        !ctx.valid_link(bg->second, Type::SurfaceShader) || fg_source == nullptr ||
        bg_source == nullptr ||
        !surface_shader_mix_has_unit_opacity(**fg_source, nodes_by_name) ||
        !surface_shader_mix_has_unit_opacity(**bg_source, nodes_by_name) ||
        (mix != node.links.end() &&
         (has_mix_value || mix->second.type != Type::Float ||
          !ctx.valid_link(mix->second, Type::Float))) ||
        (has_mix_value && !std::isfinite(*mix_value)) ||
        node.links.size() != size_t(2 + (mix != node.links.end())) ||
        node.inputs.size() != size_t(has_mix_value) || !node.int_inputs.empty() ||
        !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == surface_material_id) {
    const auto output = node.outputs.find("out");
    const auto front = node.links.find("surfaceshader");
    const auto back = node.links.find("backsurfaceshader");
    const Node *const *front_source = front != node.links.end() ?
                                          ValidateContext::find(nodes_by_name,
                                                                front->second.source_node) :
                                          nullptr;
    const Node *const *back_source = back != node.links.end() ?
                                         ValidateContext::find(nodes_by_name,
                                                               back->second.source_node) :
                                         nullptr;
    if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
        front == node.links.end() || back == node.links.end() ||
        !ctx.valid_link(front->second, Type::SurfaceShader) ||
        !ctx.valid_link(back->second, Type::SurfaceShader) || front_source == nullptr ||
        back_source == nullptr ||
        !surface_shader_mix_has_unit_opacity(**front_source, nodes_by_name) ||
        !surface_shader_mix_has_unit_opacity(**back_source, nodes_by_name) ||
        node.links.size() != 2 || !node.inputs.empty() || !node.int_inputs.empty() ||
        !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == dot_surfaceshader_id) {
    const auto output = node.outputs.find("out");
    const auto input = node.links.find("in");
    const bool has_note = node.string_inputs.find("note") != node.string_inputs.end();
    if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
        input == node.links.end() || !ctx.valid_link(input->second, Type::SurfaceShader) ||
        node.links.size() != 1 || node.string_inputs.size() != size_t(has_note) ||
        !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
        !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
        !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
        !node.asset_inputs.empty() || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == lama_surface_id) {
    const auto output = node.outputs.find("out");
    const auto front = node.links.find("materialFront");
    const auto back = node.links.find("materialBack");
    const auto presence = node.links.find("presence");
    const float *presence_value = ctx.find(node.inputs, "presence");
    const bool has_presence_value = presence_value != nullptr;
    const string *front_nodedef = front != node.links.end() ? source_nodedef(front->second) :
                                                              nullptr;
    const string *back_nodedef = back != node.links.end() ? source_nodedef(back->second) :
                                                            nullptr;
    if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
        front == node.links.end() || !ctx.valid_link(front->second, Type::SurfaceShader) ||
        front_nodedef == nullptr ||
        generic_surface_closure_type(*front_nodedef) != Type::SurfaceShader ||
        !supported_generic_surface_closure(*front_nodedef) ||
        (back != node.links.end() &&
         (!ctx.valid_link(back->second, Type::SurfaceShader) || back_nodedef == nullptr ||
          generic_surface_closure_type(*back_nodedef) != Type::SurfaceShader ||
          !supported_generic_surface_closure(*back_nodedef))) ||
        (presence != node.links.end() &&
         (has_presence_value || presence->second.type != Type::Float ||
          !ctx.valid_link(presence->second, Type::Float))) ||
        (has_presence_value && !std::isfinite(*presence_value)) ||
        node.links.size() !=
            size_t(1 + (back != node.links.end()) + (presence != node.links.end())) ||
        node.inputs.size() != size_t(has_presence_value) || !node.int_inputs.empty() ||
        !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  const Type *node_out_type = ctx.find(node.outputs, "out");
  /* mix_bsdf_id/lama_mix_bsdf_id are likewise dual-purpose (see the leaf
   * family's closure-producer comment) -- mix_edf_id/lama_mix_edf_id have no
   * other flavor and are always SurfaceShader-typed. */
  if (((node.nodedef == mix_bsdf_id || node.nodedef == lama_mix_bsdf_id) &&
       node_out_type != nullptr && *node_out_type == Type::SurfaceShader) ||
      node.nodedef == mix_edf_id || node.nodedef == lama_mix_edf_id)
  {
    const auto output = node.outputs.find("out");
    const auto fg = node.links.find("fg");
    const auto bg = node.links.find("bg");
    const auto mix = node.links.find("mix");
    const float *mix_value = ctx.find(node.inputs, "mix");
    const bool has_mix_value = mix_value != nullptr;
    const Type closure_type = generic_surface_closure_type(node.nodedef);
    const string *fg_nodedef = fg != node.links.end() ? source_nodedef(fg->second) : nullptr;
    const string *bg_nodedef = bg != node.links.end() ? source_nodedef(bg->second) : nullptr;
    if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
        fg == node.links.end() || bg == node.links.end() ||
        !ctx.valid_link(fg->second, Type::SurfaceShader) ||
        !ctx.valid_link(bg->second, Type::SurfaceShader) || fg_nodedef == nullptr ||
        bg_nodedef == nullptr || generic_surface_closure_type(*fg_nodedef) != closure_type ||
        generic_surface_closure_type(*bg_nodedef) != closure_type ||
        !supported_generic_surface_closure(*fg_nodedef) ||
        !supported_generic_surface_closure(*bg_nodedef) ||
        (mix != node.links.end() &&
         (has_mix_value || mix->second.type != Type::Float ||
          !ctx.valid_link(mix->second, Type::Float))) ||
        (has_mix_value && !std::isfinite(*mix_value)) ||
        node.links.size() != size_t(2 + (mix != node.links.end())) ||
        node.inputs.size() != size_t(has_mix_value) || !node.int_inputs.empty() ||
        !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  if (node.nodedef == generalized_schlick_edf_id) {
    const auto output = node.outputs.find("out");
    const auto base = node.links.find("base");
    const Type closure_type = generic_surface_closure_type(node.nodedef);
    const auto color0 = node.color3_inputs.find("color0");
    const auto color90 = node.color3_inputs.find("color90");
    const auto exponent = node.inputs.find("exponent");
    const float3 color0_value = color0 != node.color3_inputs.end() ? color0->second :
                                                                     make_float3(1.0f);
    const float3 color90_value = color90 != node.color3_inputs.end() ? color90->second :
                                                                       make_float3(1.0f);
    const bool same_color = color0_value == color90_value;
    const bool uniform_color = same_color && std::isfinite(color0_value.x) &&
                               std::isfinite(color0_value.y) && std::isfinite(color0_value.z) &&
                               color0_value.x == color0_value.y &&
                               color0_value.y == color0_value.z;
    const string *base_nodedef = base != node.links.end() ? source_nodedef(base->second) :
                                                            nullptr;
    const Link *color0_link = ctx.find(node.links, "color0");
    const Link *color90_link = ctx.find(node.links, "color90");
    const Link *exponent_link = ctx.find(node.links, "exponent");
    if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
        base == node.links.end() || !ctx.valid_link(base->second, Type::SurfaceShader) ||
        base_nodedef == nullptr || generic_surface_closure_type(*base_nodedef) != closure_type ||
        !supported_generic_surface_closure(*base_nodedef) ||
        /* Directional/chromatic factors fold into a base ND_uniform_edf
         * emission color. */
        (!uniform_color && (*base_nodedef != uniform_edf_id || !ctx.finite(color0_value) ||
                            !ctx.finite(color90_value))) ||
        (exponent != node.inputs.end() && !std::isfinite(exponent->second)) ||
        /* color0/color90 may be Color3 links (non-scalar route over
         * ND_uniform_edf only). */
        (color0_link != nullptr &&
         (color0 != node.color3_inputs.end() || *base_nodedef != uniform_edf_id ||
          !ctx.valid_link(*color0_link, Type::Color3))) ||
        (color90_link != nullptr &&
         (color90 != node.color3_inputs.end() || *base_nodedef != uniform_edf_id ||
          !ctx.valid_link(*color90_link, Type::Color3))) ||
        (exponent_link != nullptr &&
         (exponent != node.inputs.end() || *base_nodedef != uniform_edf_id ||
          !ctx.valid_link(*exponent_link, Type::Float))) ||
        node.links.size() != 1 + size_t(node.links.contains("color0")) +
                                 size_t(node.links.contains("color90")) +
                                 size_t(node.links.contains("exponent")) ||
        node.color3_inputs.size() != size_t(color0 != node.color3_inputs.end()) +
                                         size_t(color90 != node.color3_inputs.end()) ||
        node.inputs.size() != size_t(exponent != node.inputs.end()) ||
        !node.int_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  /* add_bsdf_id/lama_add_bsdf_id are likewise dual-purpose (see the leaf
   * family's closure-producer comment) -- add_edf_id/lama_add_edf_id have no
   * other flavor and are always SurfaceShader-typed. */
  if (((node.nodedef == add_bsdf_id || node.nodedef == lama_add_bsdf_id) &&
       node_out_type != nullptr && *node_out_type == Type::SurfaceShader) ||
      node.nodedef == add_edf_id || node.nodedef == lama_add_edf_id)
  {
    const auto output = node.outputs.find("out");
    const auto in1 = node.links.find("in1");
    const auto in2 = node.links.find("in2");
    const Type closure_type = generic_surface_closure_type(node.nodedef);
    const bool lama_add = node.nodedef == lama_add_bsdf_id || node.nodedef == lama_add_edf_id;
    /* Each LAMA weight is a finite literal XOR a float link. */
    const auto weight_ok = [&](const char *name) {
      const auto literal = node.inputs.find(name);
      const auto link = node.links.find(name);
      if ((literal != node.inputs.end()) == (link != node.links.end())) {
        return false;
      }
      return literal != node.inputs.end() ? std::isfinite(literal->second) :
                                            ctx.valid_link(link->second, Type::Float);
    };
    const size_t weight_links = size_t(node.links.contains("weight1")) +
                                size_t(node.links.contains("weight2"));
    const string *in1_nodedef = in1 != node.links.end() ? source_nodedef(in1->second) : nullptr;
    const string *in2_nodedef = in2 != node.links.end() ? source_nodedef(in2->second) : nullptr;
    if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
        in1 == node.links.end() || in2 == node.links.end() ||
        !ctx.valid_link(in1->second, Type::SurfaceShader) ||
        !ctx.valid_link(in2->second, Type::SurfaceShader) || in1_nodedef == nullptr ||
        in2_nodedef == nullptr || generic_surface_closure_type(*in1_nodedef) != closure_type ||
        generic_surface_closure_type(*in2_nodedef) != closure_type ||
        !supported_generic_surface_closure(*in1_nodedef) ||
        !supported_generic_surface_closure(*in2_nodedef) ||
        node.links.size() != 2 + (lama_add ? weight_links : 0) ||
        (lama_add ? (!weight_ok("weight1") || !weight_ok("weight2") ||
                     node.inputs.size() + weight_links != 2) :
                    !node.inputs.empty()) ||
        !node.int_inputs.empty() || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  /* ND_multiply_edfF/ND_multiply_edfC -- see the constant declarations
   * above. Unlike multiply_bsdff_id/multiply_bsdfc_id just below, these
   * have no BSDF-typed flavor (mirrors mix_edf_id/add_edf_id further
   * above), so there is no Type::SurfaceShader dual-purpose gate: any node
   * with this nodedef is admitted here directly. */
  if (node.nodedef == multiply_edff_id || node.nodedef == multiply_edfc_id) {
    const auto output = node.outputs.find("out");
    const auto in1 = node.links.find("in1");
    const Type closure_type = generic_surface_closure_type(node.nodedef);
    bool ok = false;
    if (node.nodedef == multiply_edff_id) {
      const auto in2_literal = node.inputs.find("in2");
      ok = in2_literal != node.inputs.end() && !node.links.contains("in2") &&
           std::isfinite(in2_literal->second) && node.inputs.size() == 1 &&
           node.color3_inputs.empty();
    }
    else {
      /* Only a literal, uniform-channel (R==G==B) tint is admitted here --
       * same genuine Cycles limitation (MixClosureNode.fac is a single
       * scalar) as multiply_bsdfc_id below. */
      const auto in2_literal = node.color3_inputs.find("in2");
      ok = in2_literal != node.color3_inputs.end() && !node.links.contains("in2") &&
           std::isfinite(in2_literal->second.x) && std::isfinite(in2_literal->second.y) &&
           std::isfinite(in2_literal->second.z) &&
           in2_literal->second.x == in2_literal->second.y &&
           in2_literal->second.y == in2_literal->second.z && node.color3_inputs.size() == 1 &&
           node.inputs.empty();
    }
    const string *in1_nodedef = in1 != node.links.end() ? source_nodedef(in1->second) : nullptr;
    if (!ok || output == node.outputs.end() || output->second != Type::SurfaceShader ||
        in1 == node.links.end() || !ctx.valid_link(in1->second, Type::SurfaceShader) ||
        in1_nodedef == nullptr || generic_surface_closure_type(*in1_nodedef) != closure_type ||
        !supported_generic_surface_closure(*in1_nodedef) ||
        node.links.size() != 1 || !node.int_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  /* multiply_bsdff_id/multiply_bsdfc_id are dual-purpose like
   * add_bsdf_id/mix_bsdf_id above -- when SurfaceShader-typed (generic
   * <surface> closure-graph flavor, produced by
   * read_connected_surface_closure()'s multiply_bsdfF/C branch in
   * usdshade_reader.cpp) they need this dedicated admission; when
   * BSDF-typed they fall through to the generic is_bsdf_combinator
   * dispatch further below unchanged. Unlike add_bsdf_id/mix_bsdf_id
   * there is no edf flavor (ND_multiply_edfF/C are distinct nodedefs,
   * validated in the dedicated block just above), so this is gated on
   * multiply_bsdff_id/multiply_bsdfc_id specifically. */
  if ((node.nodedef == multiply_bsdff_id || node.nodedef == multiply_bsdfc_id) &&
      node_out_type != nullptr && *node_out_type == Type::SurfaceShader)
  {
    const auto output = node.outputs.find("out");
    const auto in1 = node.links.find("in1");
    const Type closure_type = generic_surface_closure_type(node.nodedef);
    bool ok = false;
    if (node.nodedef == multiply_bsdff_id) {
      const auto in2_literal = node.inputs.find("in2");
      ok = in2_literal != node.inputs.end() && !node.links.contains("in2") &&
           std::isfinite(in2_literal->second) && node.inputs.size() == 1 &&
           node.color3_inputs.empty();
    }
    else {
      /* Only a literal, uniform-channel (R==G==B) tint is admitted here --
       * see the matching BSDF-typed multiply_bsdfc_id comment further
       * below (is_bsdf_combinator's validate case) for why. */
      const auto in2_literal = node.color3_inputs.find("in2");
      ok = core_multiply_bsdfc_is_per_channel(node) ?
               multiply_bsdfc_per_channel_valid(node, ctx) &&
                   node.color3_inputs.size() + node.links.size() == 2 && node.inputs.empty() :
               (in2_literal != node.color3_inputs.end() && !node.links.contains("in2") &&
                std::isfinite(in2_literal->second.x) && std::isfinite(in2_literal->second.y) &&
                std::isfinite(in2_literal->second.z) &&
                in2_literal->second.x == in2_literal->second.y &&
                in2_literal->second.y == in2_literal->second.z &&
                node.color3_inputs.size() == 1 && node.inputs.empty());
    }
    const string *in1_nodedef = in1 != node.links.end() ? source_nodedef(in1->second) : nullptr;
    if (!ok || output == node.outputs.end() || output->second != Type::SurfaceShader ||
        in1 == node.links.end() || !ctx.valid_link(in1->second, Type::SurfaceShader) ||
        in1_nodedef == nullptr || generic_surface_closure_type(*in1_nodedef) != closure_type ||
        !supported_generic_surface_closure(*in1_nodedef) ||
        node.links.size() != (node.links.contains("in2") ? 2u : 1u) ||
        !node.int_inputs.empty() || !node.float4_inputs.empty() ||
        !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
        !node.asset_inputs.empty() || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }

  /* Real BSDF closure combinators: ND_add_bsdf, ND_mix_bsdf,
   * ND_multiply_bsdfF, ND_multiply_bsdfC. `in1`/`in2` (or `fg`/`bg` for
   * mix_bsdf) must themselves resolve to a lowerable Type::BSDF subgraph
   * -- the link validity check inspects the link's own type/shape, and the
   * surrounding per-node validation over source.nodes already validates every
   * other node in the graph (including that link's source node) against
   * this same dispatch, so a source node that is neither a bsdf-producer
   * leaf nor another combinator is rejected there, not here. */
  if (is_bsdf_combinator(node.nodedef)) {
    const auto output = node.outputs.find("out");
    if (output == node.outputs.end() || output->second != Type::BSDF ||
        node.outputs.size() != 1 || !node.int_inputs.empty() || !node.vector2_inputs.empty() ||
        !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
        !node.float4_inputs.empty() || !node.string_inputs.empty() ||
        !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
        !node.asset_inputs.empty())
    {
      return false;
    }

    bool ok = false;
    if (node.nodedef == add_bsdf_id || node.nodedef == lama_add_bsdf_id) {
      const auto in1 = node.links.find("in1");
      const auto in2 = node.links.find("in2");
      const auto weight1 = node.inputs.find("weight1");
      const auto weight2 = node.inputs.find("weight2");
      const bool lama_add = node.nodedef == lama_add_bsdf_id;
      /* Each LAMA weight is a finite literal XOR a float link. */
      const auto weight_ok = [&](const char *name) {
        const auto literal = node.inputs.find(name);
        const auto link = node.links.find(name);
        if ((literal != node.inputs.end()) == (link != node.links.end())) {
          return false;
        }
        return literal != node.inputs.end() ? std::isfinite(literal->second) :
                                              ctx.valid_link(link->second, Type::Float);
      };
      const size_t weight_links = size_t(node.links.contains("weight1")) +
                                  size_t(node.links.contains("weight2"));
      (void)weight1;
      (void)weight2;
      ok = in1 != node.links.end() && in2 != node.links.end() &&
           ctx.valid_link(in1->second, Type::BSDF) && ctx.valid_link(in2->second, Type::BSDF) &&
           node.links.size() == 2 + (lama_add ? weight_links : 0) &&
           (lama_add ? (weight_ok("weight1") && weight_ok("weight2") &&
                        node.inputs.size() + weight_links == 2) :
                       node.inputs.empty()) &&
           node.color3_inputs.empty();
    }
    else if (node.nodedef == multiply_bsdff_id) {
      /* Scale a BSDF by a literal float weight. `in2` must be literal --
       * it is lowered as MixClosureNode.fac, see the mix_bsdf comment
       * below for why a linked float is real capability there; here it is
       * kept literal-only to match multiply_bsdfC's genuine literal-only
       * limitation (see that branch's comment) rather than diverging
       * without reason between the two multiply_bsdf* siblings. */
      const auto in1 = node.links.find("in1");
      const auto in2_literal = node.inputs.find("in2");
      ok = in1 != node.links.end() && ctx.valid_link(in1->second, Type::BSDF) &&
           in2_literal != node.inputs.end() && !node.links.contains("in2") &&
           std::isfinite(in2_literal->second) && node.links.size() == 1 &&
           node.inputs.size() == 1 && node.color3_inputs.empty();
    }
    else if (node.nodedef == multiply_bsdfc_id) {
      /* Scale a BSDF by a color3 tint. Cycles has no per-channel closure
       * weighting primitive (MixClosureNode.fac is a single scalar, and
       * there is no other closure-combining node in shader_nodes.h/.cpp)
       * -- so only a literal, uniform-channel (R==G==B) tint is admitted,
       * since that degenerates exactly to a scalar MixClosureNode.fac
       * with no loss. A non-uniform tint, or one fed by a link, is
       * rejected here rather than approximated.
       *
       * Rejected alternative: recursively folding a non-uniform literal
       * tint into the underlying bsdf-producer leaf's own literal
       * color-role socket (mirroring the VDF coefficient folding in
       * usdshade_reader.cpp's read_vdf_coefficients()). That was not
       * implemented: `in1`'s source node can be referenced by more than
       * one downstream link (the IR Node graph shares nodes by
       * name), so mutating its stored literal color in place to bake in
       * the tint would silently corrupt any other consumer of that same
       * bsdf-producer node -- correctly doing so would require detecting
       * single-use and/or cloning the producer node, which is
       * disproportionate complexity for representing content that could
       * already just author the tint directly into the producer's own
       * color-role literal. */
      const auto in1 = node.links.find("in1");
      const auto in2_literal = node.color3_inputs.find("in2");
      const bool uniform = in2_literal != node.color3_inputs.end() &&
                           std::isfinite(in2_literal->second.x) &&
                           std::isfinite(in2_literal->second.y) &&
                           std::isfinite(in2_literal->second.z) &&
                           in2_literal->second.x == in2_literal->second.y &&
                           in2_literal->second.y == in2_literal->second.z;
      ok = in1 != node.links.end() && ctx.valid_link(in1->second, Type::BSDF) &&
           node.inputs.empty() &&
           (core_multiply_bsdfc_is_per_channel(node) ?
                multiply_bsdfc_per_channel_valid(node, ctx) &&
                    node.color3_inputs.size() + node.links.size() == 2 :
                uniform && !node.links.contains("in2") && node.links.size() == 1 &&
                    node.color3_inputs.size() == 1);
    }
    else if (node.nodedef == mix_bsdf_id || node.nodedef == lama_mix_bsdf_id) {
      /* `mix` may be literal or linked: the ND_mix_float/ND_mix_color3
       * lowering already connects a linked "mix" factor straight into a
       * Mix*Node's Fac-equivalent socket -- MixClosureNode.fac is the same
       * kind of plain SVM float socket, so there is no genuine capability
       * gap here; restricting it to literal-only would be arbitrary
       * caution, not a real limitation. */
      const auto fg = node.links.find("fg");
      const auto bg = node.links.find("bg");
      const auto mix_literal = node.inputs.find("mix");
      const auto mix_link = node.links.find("mix");
      ok = fg != node.links.end() && bg != node.links.end() &&
           ctx.valid_link(fg->second, Type::BSDF) && ctx.valid_link(bg->second, Type::BSDF) &&
           ((mix_literal != node.inputs.end()) != (mix_link != node.links.end())) &&
           (mix_literal == node.inputs.end() || std::isfinite(mix_literal->second)) &&
           (mix_link == node.links.end() || ctx.valid_link(mix_link->second, Type::Float)) &&
           node.links.size() == size_t(2 + (mix_link != node.links.end())) &&
           node.inputs.size() == size_t(mix_literal != node.inputs.end()) &&
           node.color3_inputs.empty();
    }

    if (!ok) {
      return false;
    }
    return true;
  }
  /* The god chain's trailing unsupported-node rejection for this family's
   * ids (a flavor matching no branch above fell through every chain branch
   * before the move). */
  return false;
}

/* ---------------------------------------------------------------------- */
/* Creation-pass handler, in god chain order: the hoisted mix_bsdf pair
 * branch (which matched every flavor of those ids at the loop top), the
 * dot_surfaceshader alias branch, then the creation segment's nested closure
 * arms, then the shared name/registration tail. */

bool lower_create_closures_combine(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  if (node.nodedef == mix_bsdf_id || node.nodedef == lama_mix_bsdf_id) {
    /* mix(bg, fg, mixValue) per libraries/pbrlib/genglsl/mx_mix_bsdf.glsl:
     * result = mix(bg, fg, mixValue) = bg*(1-mixValue) + fg*mixValue.
     * Cycles' svm_node_mix_closure() weights Closure1 by (1-fac) and
     * Closure2 by fac -- so Closure1=bg, Closure2=fg, Fac=mix (wired in
     * the connect handler). */
    MixClosureNode *mix = graph->create_node<MixClosureNode>();
    if (!node.links.contains("mix")) {
      const float *mix_value = ctx.require(node.inputs, "mix", node, "input");
      if (mix_value == nullptr) {
        return false;
      }
      mix->set_fac(*mix_value);
    }
    mix->name = node.name;
    ctx.lowered_nodes.emplace(node.name, mix);
    return true;
  }
  if (node.nodedef == dot_surfaceshader_id) {
    const Link *in = ctx.require(node.links, "in", node, "link");
    if (in == nullptr) {
      return false;
    }
    ShaderNode *lowered = ctx.require_lowered(in->source_node, node);
    if (lowered == nullptr) {
      return false;
    }
    ctx.lowered_nodes.emplace(node.name, lowered);
    return true;
  }

  ShaderNode *lowered = nullptr;
  bool preserve_lowered_name = false;
  const Type *out_type = ctx.find(node.outputs, "out");
  if (node.nodedef == uniform_edf_id || node.nodedef == lama_emission_id) {
    EmissionNode *emission = graph->create_node<EmissionNode>();
    if (const auto input = node.color3_inputs.find("color");
        input != node.color3_inputs.end())
    {
      emission->set_color(input->second);
    }
    emission->set_strength(1.0f);
    lowered = emission;
  }
  else if (node.nodedef == generic_surface_id) {
    ShaderNode *composed = nullptr;
    if (node.links.find("bsdf") != node.links.end() &&
        node.links.find("edf") != node.links.end())
    {
      AddClosureNode *add = graph->create_node<AddClosureNode>();
      add->name = node.name + ".add";
      ctx.lowered_nodes.emplace(add->name, add);
      composed = add;
    }
    if (node.links.find("opacity") != node.links.end() ||
        node.inputs.find("opacity") != node.inputs.end())
    {
      TransparentBsdfNode *transparent = graph->create_node<TransparentBsdfNode>();
      transparent->name = node.name + ".transparent";
      MixClosureNode *mix = graph->create_node<MixClosureNode>();
      mix->name = node.name + ".opacity";
      if (const auto opacity = node.inputs.find("opacity"); opacity != node.inputs.end()) {
        mix->set_fac(opacity->second);
      }
      ctx.lowered_nodes.emplace(transparent->name, transparent);
      lowered = mix;
    }
    else if (composed) {
      lowered = composed;
    }
    else {
      lowered = graph->create_node<AddClosureNode>();
    }
    preserve_lowered_name = true;
  }
  else if (node.nodedef == mix_surfaceshader_id) {
    MixClosureNode *mix = graph->create_node<MixClosureNode>();
    mix->name = node.name;
    preserve_lowered_name = true;
    if (const auto input = node.inputs.find("mix"); input != node.inputs.end()) {
      mix->set_fac(input->second);
    }
    lowered = mix;
  }
  else if (node.nodedef == surface_material_id) {
    /* Two-sided surfacematerial: NO Backfacing split; the front surface shades
     * both faces (see the connect-handler comment; reviewed 2026-11-22).
     * An AddClosure placeholder keeps the node name for any SurfaceShader
     * consumer; the connect handler gives it Closure1 = front. */
    AddClosureNode *placeholder = graph->create_node<AddClosureNode>();
    placeholder->name = node.name;
    lowered = placeholder;
    preserve_lowered_name = true;
  }
  else if (node.nodedef == lama_surface_id) {
    /* No Backfacing split, even for a connected materialBack: see the
     * connect-handler comment for this nodedef; reviewed 2026-11-22. */
    if (node.links.find("presence") != node.links.end() ||
        node.inputs.find("presence") != node.inputs.end())
    {
      TransparentBsdfNode *transparent = graph->create_node<TransparentBsdfNode>();
      transparent->name = node.name + ".transparent";
      MixClosureNode *presence = graph->create_node<MixClosureNode>();
      presence->name = node.name;
      if (const auto input = node.inputs.find("presence"); input != node.inputs.end()) {
        presence->set_fac(input->second);
      }
      ctx.lowered_nodes.emplace(transparent->name, transparent);
      lowered = presence;
    }
    else {
      lowered = graph->create_node<AddClosureNode>();
    }
    preserve_lowered_name = true;
  }
  /* mix_bsdf_id/add_bsdf_id are dual-purpose like oren_nayar_diffuse_bsdf_id
   * -- when SurfaceShader-typed (generic <surface> closure-graph flavor)
   * they need this dedicated lowering; when BSDF-typed they take the generic
   * is_bsdf_combinator arm below unchanged (the mix_bsdf pair never reaches
   * here: the hoisted branch above matched every flavor first, exactly as in
   * the god chain). mix_edf_id/add_edf_id have no other flavor and are
   * always SurfaceShader-typed. */
  else if (((node.nodedef == mix_bsdf_id || node.nodedef == lama_mix_bsdf_id) &&
            out_type != nullptr && *out_type == Type::SurfaceShader) ||
           node.nodedef == mix_edf_id || node.nodedef == lama_mix_edf_id)
  {
    MixClosureNode *mix = graph->create_node<MixClosureNode>();
    mix->name = node.name;
    preserve_lowered_name = true;
    if (const auto input = node.inputs.find("mix"); input != node.inputs.end()) {
      mix->set_fac(input->second);
    }
    lowered = mix;
  }
  else if (((node.nodedef == add_bsdf_id || node.nodedef == lama_add_bsdf_id) &&
            out_type != nullptr && *out_type == Type::SurfaceShader) ||
           node.nodedef == add_edf_id || node.nodedef == lama_add_edf_id)
  {
    if (node.nodedef == lama_add_bsdf_id || node.nodedef == lama_add_edf_id) {
      MixClosureNode *mul1 = graph->create_node<MixClosureNode>();
      mul1->name = node.name + ".weight1";
      /* A linked weight is wired in the connect handler. */
      const float *weight1 = ctx.find(node.inputs, "weight1");
      mul1->set_fac(weight1 != nullptr ? *weight1 : 0.0f);
      TransparentBsdfNode *null1 = graph->create_node<TransparentBsdfNode>();
      null1->name = node.name + ".weight1_null";
      null1->set_color(make_float3(0.0f, 0.0f, 0.0f));
      MixClosureNode *mul2 = graph->create_node<MixClosureNode>();
      mul2->name = node.name + ".weight2";
      const float *weight2 = ctx.find(node.inputs, "weight2");
      mul2->set_fac(weight2 != nullptr ? *weight2 : 0.0f);
      TransparentBsdfNode *null2 = graph->create_node<TransparentBsdfNode>();
      null2->name = node.name + ".weight2_null";
      null2->set_color(make_float3(0.0f, 0.0f, 0.0f));
      ctx.lowered_nodes.emplace(mul1->name, mul1);
      ctx.lowered_nodes.emplace(null1->name, null1);
      ctx.lowered_nodes.emplace(mul2->name, mul2);
      ctx.lowered_nodes.emplace(null2->name, null2);
    }
    lowered = graph->create_node<AddClosureNode>();
    lowered->name = node.name;
    preserve_lowered_name = true;
  }
  /* multiply_bsdff_id/multiply_bsdfc_id are dual-purpose like
   * mix_bsdf_id/add_bsdf_id above -- see the matching validate comment.
   * Same MixClosureNode + zero-contribution TransparentBsdfNode idiom as
   * the BSDF-typed is_bsdf_combinator flavor below (w*bsdf via
   * Closure1*(1-fac) + Closure2*fac with Closure1 a null closure and
   * fac=w). multiply_edff_id/multiply_edfc_id have no other flavor (see
   * their validate comment) and reuse this exact lowering. */
  else if (((node.nodedef == multiply_bsdff_id || node.nodedef == multiply_bsdfc_id) &&
            out_type != nullptr && *out_type == Type::SurfaceShader) ||
           node.nodedef == multiply_edff_id || node.nodedef == multiply_edfc_id)
  {
    MixClosureNode *mix = graph->create_node<MixClosureNode>();
    mix->name = node.name;
    preserve_lowered_name = true;
    const bool float_weight = node.nodedef == multiply_bsdff_id ||
                              node.nodedef == multiply_edff_id;
    /* Per-channel multiply_bsdfC: fac 1 here; the staying graph.cpp
     * post-pass replaces Closure2 with the channel-decomposed sum. */
    float fac;
    if (float_weight) {
      const float *in2 = ctx.require(node.inputs, "in2", node, "input");
      if (in2 == nullptr) {
        return false;
      }
      fac = *in2;
    }
    else if (core_multiply_bsdfc_is_per_channel(node)) {
      fac = 1.0f;
    }
    else {
      const float3 *in2 = ctx.require(node.color3_inputs, "in2", node, "input");
      if (in2 == nullptr) {
        return false;
      }
      fac = in2->x;
    }
    mix->set_fac(fac);
    TransparentBsdfNode *null_bsdf = graph->create_node<TransparentBsdfNode>();
    null_bsdf->name = node.name + ".multiply_null";
    null_bsdf->set_color(make_float3(0.0f, 0.0f, 0.0f));
    ctx.lowered_nodes.emplace(null_bsdf->name, null_bsdf);
    lowered = mix;
  }
  else if (node.nodedef == generalized_schlick_edf_id &&
           !core_generalized_schlick_edf_is_scalar(node))
  {
    /* genglsl mx_generalized_schlick_edf over ND_uniform_edf:
     *   N = forward-facing(N, V); NdotV = clamp(dot(N, V), eps, 1)
     *   f = mix(color0, color90, pow(clamp(1 - NdotV, 0, 1), exponent))
     *   emission = base.color * f
     * V is GeometryNode Incoming (toward the observer); the forward-facing
     * flip makes NdotV = |dot(N, V)|. The base color is wired in the
     * connect handler. */
    const float3 *color0_value = ctx.find(node.color3_inputs, "color0");
    const float3 color0 = color0_value != nullptr ? *color0_value :
                                                    make_float3(1.0f, 1.0f, 1.0f);
    const float3 *color90_value = ctx.find(node.color3_inputs, "color90");
    const float3 color90 = color90_value != nullptr ? *color90_value :
                                                      make_float3(1.0f, 1.0f, 1.0f);
    const float *exponent_value = ctx.find(node.inputs, "exponent");
    const float exponent = exponent_value != nullptr ? *exponent_value : 5.0f;
    GeometryNode *geometry = graph->create_node<GeometryNode>();
    geometry->name = node.name + ".schlick_geometry";
    VectorMathNode *dot = graph->create_node<VectorMathNode>();
    dot->name = node.name + ".schlick_dot";
    dot->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
    graph->connect(geometry->output("Normal"), dot->input("Vector1"));
    graph->connect(geometry->output("Incoming"), dot->input("Vector2"));
    MathNode *facing = graph->create_node<MathNode>();
    facing->name = node.name + ".schlick_facing";
    facing->set_math_type(NODE_MATH_ABSOLUTE);
    graph->connect(dot->output("Value"), facing->input("Value1"));
    MathNode *low = graph->create_node<MathNode>();
    low->name = node.name + ".schlick_low";
    low->set_math_type(NODE_MATH_MAXIMUM);
    low->set_value2(1e-8f);
    graph->connect(facing->output("Value"), low->input("Value1"));
    MathNode *high = graph->create_node<MathNode>();
    high->name = node.name + ".schlick_high";
    high->set_math_type(NODE_MATH_MINIMUM);
    high->set_value2(1.0f);
    graph->connect(low->output("Value"), high->input("Value1"));
    MathNode *x = graph->create_node<MathNode>();
    x->name = node.name + ".schlick_x";
    x->set_math_type(NODE_MATH_SUBTRACT);
    x->set_use_clamp(true);
    x->set_value1(1.0f);
    graph->connect(high->output("Value"), x->input("Value2"));
    MathNode *power = graph->create_node<MathNode>();
    power->name = node.name + ".schlick_power";
    power->set_math_type(NODE_MATH_POWER);
    power->set_value2(exponent);
    graph->connect(x->output("Value"), power->input("Value1"));
    MixNode *factor = graph->create_node<MixNode>();
    factor->name = node.name + ".schlick_factor";
    factor->set_mix_type(NODE_MIX_BLEND);
    factor->set_use_clamp(false);
    factor->set_color1(color0);
    factor->set_color2(color90);
    graph->connect(power->output("Value"), factor->input("Fac"));
    VectorMathNode *tinted = graph->create_node<VectorMathNode>();
    tinted->name = node.name + ".schlick_tinted";
    tinted->set_math_type(NODE_VECTOR_MATH_MULTIPLY);
    const Link *base_link = ctx.require(node.links, "base", node, "link");
    if (base_link == nullptr) {
      return false;
    }
    const Node *const *base_entry = ctx.find(ctx.nodes_by_name, base_link->source_node);
    if (base_entry == nullptr) {
      return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                      "): missing base source node '" + base_link->source_node + "'");
    }
    const Node &base = **base_entry;
    const float3 *base_color = LowerContext::find(base.color3_inputs, "color");
    tinted->set_vector1(base_color != nullptr ? *base_color : make_float3(1.0f, 1.0f, 1.0f));
    graph->connect(factor->output("Color"), tinted->input("Vector2"));
    EmissionNode *emission = graph->create_node<EmissionNode>();
    emission->name = node.name;
    preserve_lowered_name = true;
    emission->set_strength(1.0f);
    graph->connect(tinted->output("Vector"), emission->input("Color"));
    for (ShaderNode *created : {static_cast<ShaderNode *>(geometry),
                                static_cast<ShaderNode *>(dot),
                                static_cast<ShaderNode *>(facing),
                                static_cast<ShaderNode *>(low),
                                static_cast<ShaderNode *>(high),
                                static_cast<ShaderNode *>(x),
                                static_cast<ShaderNode *>(power),
                                static_cast<ShaderNode *>(factor),
                                static_cast<ShaderNode *>(tinted)})
    {
      ctx.lowered_nodes.emplace(created->name, created);
    }
    lowered = emission;
  }
  else if (node.nodedef == generalized_schlick_edf_id) {
    MixClosureNode *mix = graph->create_node<MixClosureNode>();
    mix->name = node.name;
    preserve_lowered_name = true;
    const float3 *color0 = ctx.find(node.color3_inputs, "color0");
    mix->set_fac(color0 != nullptr ? color0->x : 1.0f);
    TransparentBsdfNode *null_bsdf = graph->create_node<TransparentBsdfNode>();
    null_bsdf->name = node.name + ".directional_null";
    null_bsdf->set_color(make_float3(0.0f, 0.0f, 0.0f));
    ctx.lowered_nodes.emplace(null_bsdf->name, null_bsdf);
    lowered = mix;
  }
  else if (is_bsdf_combinator(node.nodedef)) {
    if (node.nodedef == add_bsdf_id || node.nodedef == lama_add_bsdf_id) {
      if (node.nodedef == lama_add_bsdf_id) {
        MixClosureNode *mul1 = graph->create_node<MixClosureNode>();
        mul1->name = node.name + ".weight1";
        const float *weight1 = ctx.find(node.inputs, "weight1");
        mul1->set_fac(weight1 != nullptr ? *weight1 : 0.0f);
        TransparentBsdfNode *null1 = graph->create_node<TransparentBsdfNode>();
        null1->name = node.name + ".weight1_null";
        null1->set_color(make_float3(0.0f, 0.0f, 0.0f));
        MixClosureNode *mul2 = graph->create_node<MixClosureNode>();
        mul2->name = node.name + ".weight2";
        const float *weight2 = ctx.find(node.inputs, "weight2");
        mul2->set_fac(weight2 != nullptr ? *weight2 : 0.0f);
        TransparentBsdfNode *null2 = graph->create_node<TransparentBsdfNode>();
        null2->name = node.name + ".weight2_null";
        null2->set_color(make_float3(0.0f, 0.0f, 0.0f));
        ctx.lowered_nodes.emplace(mul1->name, mul1);
        ctx.lowered_nodes.emplace(null1->name, null1);
        ctx.lowered_nodes.emplace(mul2->name, mul2);
        ctx.lowered_nodes.emplace(null2->name, null2);
      }
      AddClosureNode *add = graph->create_node<AddClosureNode>();
      lowered = add;
    }
    else if (node.nodedef == multiply_bsdff_id || node.nodedef == multiply_bsdfc_id) {
      /* Scale a BSDF by a scalar weight w via
       * MixClosureNode: Closure1*(1-fac) + Closure2*fac. With Closure1
       * a physically-zero closure (a TransparentBsdfNode with color
       * (0,0,0) -- the same "zero-contribution closure" idiom used for
       * ND_surface_unlit's transmission_bsdf) and fac=w, this is exactly
       * 0*(1-w) + bsdf*w = w*bsdf. multiply_bsdfC's literal
       * uniform-channel tint is validated equal to a scalar (R==G==B)
       * and used the same way. */
      MixClosureNode *mix = graph->create_node<MixClosureNode>();
      float fac;
      if (node.nodedef == multiply_bsdff_id) {
        const float *in2 = ctx.require(node.inputs, "in2", node, "input");
        if (in2 == nullptr) {
          return false;
        }
        fac = *in2;
      }
      else if (core_multiply_bsdfc_is_per_channel(node)) {
        fac = 1.0f;
      }
      else {
        const float3 *in2 = ctx.require(node.color3_inputs, "in2", node, "input");
        if (in2 == nullptr) {
          return false;
        }
        fac = in2->x;
      }
      mix->set_fac(fac);
      TransparentBsdfNode *null_bsdf = graph->create_node<TransparentBsdfNode>();
      null_bsdf->name = node.name + ".multiply_null";
      null_bsdf->set_color(make_float3(0.0f, 0.0f, 0.0f));
      ctx.lowered_nodes.emplace(null_bsdf->name, null_bsdf);
      lowered = mix;
    }
  }
  if (lowered == nullptr) {
    /* Unreachable past validate (every admitted flavor has an arm above;
     * the god chain would have fallen into the creation segment's generic
     * fallback); fail closed instead -- REDUCED, ledgered. */
    return false;
  }
  /* The creation segment's shared name/registration tail. */
  if (!preserve_lowered_name) {
    lowered->name = node.name;
  }
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* ---------------------------------------------------------------------- */
/* Connection-pass handler, in god chain order. The surface-composition arms
 * wire the Surface terminal for unconsumed producers exactly as the god
 * chain did, through the source-graph consumer scan. */

bool lower_connect_closures_combine(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  if (node.nodedef == uniform_edf_id || node.nodedef == lama_emission_id) {
    ShaderNode *emission = ctx.require_lowered(node.name, node);
    if (emission == nullptr) {
      return false;
    }
    if (const auto color = node.links.find("color"); color != node.links.end()) {
      graph->connect(ctx.resolve_output(color->second), emission->input("Color"));
    }
    return true;
  }

  if (node.nodedef == generic_surface_id) {
    ShaderOutput *closure = nullptr;
    const auto bsdf = node.links.find("bsdf");
    const auto edf = node.links.find("edf");
    if (bsdf != node.links.end() && edf != node.links.end()) {
      ShaderNode *add = ctx.require_lowered(node.name + ".add", node);
      if (add == nullptr) {
        return false;
      }
      graph->connect(ctx.resolve_output(bsdf->second), add->input("Closure1"));
      graph->connect(ctx.resolve_output(edf->second), add->input("Closure2"));
      closure = add->output("Closure");
    }
    else if (bsdf != node.links.end()) {
      closure = ctx.resolve_output(bsdf->second);
    }
    else if (edf != node.links.end()) {
      closure = ctx.resolve_output(edf->second);
    }
    if (node.links.find("opacity") != node.links.end() ||
        node.inputs.find("opacity") != node.inputs.end())
    {
      ShaderNode *transparent = ctx.require_lowered(node.name + ".transparent", node);
      ShaderNode *mix = ctx.require_lowered(node.name, node);
      if (transparent == nullptr || mix == nullptr) {
        return false;
      }
      graph->connect(transparent->output("BSDF"), mix->input("Closure1"));
      graph->connect(closure, mix->input("Closure2"));
      if (const auto opacity = node.links.find("opacity"); opacity != node.links.end()) {
        graph->connect(ctx.resolve_output(opacity->second), mix->input("Fac"));
      }
      closure = mix->output("Closure");
    }
    if (!ctx.surface_shader_consumer(node.name)) {
      graph->connect(closure, graph->output()->input("Surface"));
    }
    return true;
  }

  if (node.nodedef == mix_surfaceshader_id) {
    ShaderNode *mix = ctx.require_lowered(node.name, node);
    if (mix == nullptr) {
      return false;
    }
    bool closure_ok = true;
    const auto surface_shader_closure = [&](const Link &link) -> ShaderOutput * {
      const Node *const *operand_entry = ctx.find(ctx.nodes_by_name, link.source_node);
      if (operand_entry == nullptr) {
        closure_ok = false;
        return nullptr;
      }
      const Node &operand = **operand_entry;
      if (operand.nodedef == generic_surface_id && !operand.links.contains("opacity") &&
          !operand.inputs.contains("opacity"))
      {
        const auto bsdf = operand.links.find("bsdf");
        const auto edf = operand.links.find("edf");
        if ((bsdf != operand.links.end()) != (edf != operand.links.end())) {
          return ctx.resolve_output(bsdf != operand.links.end() ? bsdf->second : edf->second);
        }
      }
      return ctx.resolve_output(link);
    };
    const Link *bg = ctx.require(node.links, "bg", node, "link");
    const Link *fg = ctx.require(node.links, "fg", node, "link");
    if (bg == nullptr || fg == nullptr) {
      return false;
    }
    graph->connect(surface_shader_closure(*bg), mix->input("Closure1"));
    graph->connect(surface_shader_closure(*fg), mix->input("Closure2"));
    if (!closure_ok) {
      return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                      "): missing mix operand source node");
    }
    if (const auto mix_amount = node.links.find("mix"); mix_amount != node.links.end()) {
      graph->connect(ctx.resolve_output(mix_amount->second), mix->input("Fac"));
    }
    if (!ctx.surface_shader_consumer(node.name)) {
      graph->connect(mix->output("Closure"), graph->output()->input("Surface"));
    }
    return true;
  }

  if (node.nodedef == surface_material_id) {
    /* surfaceshader shades BOTH faces even with backsurfaceshader connected,
     * matching the MaterialX 1.39.4 reference back ends. No reference back
     * end renders the back surface here:
     *  - genosl stdlib/genosl/mx_surfacematerial.osl:1-5 takes `back` but never
     *    reads it;
     *  - genglsl and genmsl register IM_surfacematerial with C++ MaterialNode
     *    (GlslShaderGenerator.cpp:119, MslShaderGenerator.cpp:124), whose
     *    emitFunctionCall (MaterialXGenShader/Nodes/MaterialNode.cpp:30-55) emits
     *    only the `surfaceshader` input;
     *  - genmdl mdl/materialx/stdlib_1_6.mdl:39-56 passes it as MDL `backface`,
     *    used only when thin_walled (front || back thin_walled), and ND_surface
     *    thin_walled defaults to false (pbrlib_defs.mtlx:244; pbrlib_1_6.mdl:583-585
     *    notes non-thin-walled MDL uses the same surface on both faces) -- so OVRTX
     *    shows the front on both sides.
     * The backsurfaceshader operand is still validated (an invalid back is
     * refused as before) and its subgraph is still lowered, but it is
     * deliberately left unconnected: no Geometry.Backfacing split exists for this
     * nodedef. Displacement is a graph-level terminal and is unaffected. */
    ShaderNode *placeholder = ctx.require_lowered(node.name, node);
    if (placeholder == nullptr) {
      return false;
    }
    /* Same operand unwrapping as mix_surfaceshader above: a unit-opacity
     * ND_surface with only bsdf or only edf contributes that closure. */
    bool closure_ok = true;
    const auto surface_shader_closure = [&](const Link &link) -> ShaderOutput * {
      const Node *const *operand_entry = ctx.find(ctx.nodes_by_name, link.source_node);
      if (operand_entry == nullptr) {
        closure_ok = false;
        return nullptr;
      }
      const Node &operand = **operand_entry;
      if (operand.nodedef == generic_surface_id && !operand.links.contains("opacity") &&
          !operand.inputs.contains("opacity"))
      {
        const auto bsdf = operand.links.find("bsdf");
        const auto edf = operand.links.find("edf");
        if ((bsdf != operand.links.end()) != (edf != operand.links.end())) {
          return ctx.resolve_output(bsdf != operand.links.end() ? bsdf->second : edf->second);
        }
      }
      return ctx.resolve_output(link);
    };
    const Link *front_link = ctx.require(node.links, "surfaceshader", node, "link");
    if (front_link == nullptr) {
      return false;
    }
    ShaderOutput *front = surface_shader_closure(*front_link);
    if (!closure_ok) {
      return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                      "): missing surfaceshader source node");
    }
    if (ctx.surface_shader_consumer(node.name)) {
      graph->connect(front, placeholder->input("Closure1"));
    }
    else {
      graph->connect(front, graph->output()->input("Surface"));
    }
    return true;
  }

  if (node.nodedef == dot_surfaceshader_id) {
    if (!ctx.surface_shader_consumer(node.name)) {
      /* Guarded: an unguarded map read here would abort the renderer as soon
       * as validate() admits a literal for this input -- a renderer abort
       * instead of a rejected graph. lower() seeds the literal. */
      if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
        graph->connect(ctx.resolve_output(_in_link->second), graph->output()->input("Surface"));
      }
    }
    return true;
  }

  if (node.nodedef == lama_surface_id) {
    /* materialFront shades BOTH faces, whether or not materialBack is connected,
     * matching the MaterialX 1.39.4 reference back ends. NG_lama_surface wires
     * materialBack into surfacematerial.backsurfaceshader, but no MaterialX
     * 1.39.4 reference back end renders that back surface here:
     *  - genosl stdlib/genosl/mx_surfacematerial.osl:1-5 never reads `back`;
     *  - genglsl (and genmsl) use C++ MaterialNode::emitFunctionCall
     *    (MaterialXGenShader/Nodes/MaterialNode.cpp:30-55), which emits only the
     *    `surfaceshader` input;
     *  - genmdl mdl/materialx/stdlib_1_6.mdl:39-56 passes it as MDL `backface`,
     *    which MDL ignores unless thin_walled, and the ND_surface nodes inside
     *    NG_lama_surface keep thin_walled=false (pbrlib_defs.mtlx:244,
     *    pbrlib_1_6.mdl:583-601) -- so OVRTX shows the front on both sides.
     * The materialBack subgraph is still validated (an invalid one is refused
     * as before) and still lowered, but it is deliberately not connected: no
     * Geometry.Backfacing split exists for this nodedef. */
    const Link *front_link = ctx.require(node.links, "materialFront", node, "link");
    if (front_link == nullptr) {
      return false;
    }
    ShaderOutput *closure = ctx.resolve_output(*front_link);
    if (node.links.find("presence") != node.links.end() ||
        node.inputs.find("presence") != node.inputs.end())
    {
      ShaderNode *transparent = ctx.require_lowered(node.name + ".transparent", node);
      ShaderNode *presence = ctx.require_lowered(node.name, node);
      if (transparent == nullptr || presence == nullptr) {
        return false;
      }
      graph->connect(transparent->output("BSDF"), presence->input("Closure1"));
      graph->connect(closure, presence->input("Closure2"));
      if (const auto link = node.links.find("presence"); link != node.links.end()) {
        graph->connect(ctx.resolve_output(link->second), presence->input("Fac"));
      }
      closure = presence->output("Closure");
    }
    else if (ctx.surface_shader_consumer(node.name)) {
      /* Without presence the lowered node is an AddClosure placeholder; a
       * SurfaceShader consumer reads it, so it must carry the front closure
       * (before the 2026-11-22 two-sided review a connected materialBack routed consumers through
       * the Backfacing split instead). */
      ShaderNode *placeholder = ctx.require_lowered(node.name, node);
      if (placeholder == nullptr) {
        return false;
      }
      graph->connect(closure, placeholder->input("Closure1"));
    }
    if (!ctx.surface_shader_consumer(node.name)) {
      graph->connect(closure, graph->output()->input("Surface"));
    }
    return true;
  }

  const Type *out_type = ctx.find(node.outputs, "out");
  /* mix_bsdf_id/add_bsdf_id dual-purpose connect wiring -- see the matching
   * comment in the create handler. Only the SurfaceShader-typed flavor is
   * wired here; the BSDF-typed flavor takes the generic is_bsdf_combinator
   * arm below. mix_edf_id/add_edf_id have no other flavor. */
  if (((node.nodedef == mix_bsdf_id || node.nodedef == lama_mix_bsdf_id) &&
       out_type != nullptr && *out_type == Type::SurfaceShader) ||
      node.nodedef == mix_edf_id || node.nodedef == lama_mix_edf_id)
  {
    ShaderNode *mix = ctx.require_lowered(node.name, node);
    const Link *bg = ctx.require(node.links, "bg", node, "link");
    const Link *fg = ctx.require(node.links, "fg", node, "link");
    if (mix == nullptr || bg == nullptr || fg == nullptr) {
      return false;
    }
    graph->connect(ctx.resolve_output(*bg), mix->input("Closure1"));
    graph->connect(ctx.resolve_output(*fg), mix->input("Closure2"));
    if (const auto mix_amount = node.links.find("mix"); mix_amount != node.links.end()) {
      graph->connect(ctx.resolve_output(mix_amount->second), mix->input("Fac"));
    }
    return true;
  }

  if (((node.nodedef == add_bsdf_id || node.nodedef == lama_add_bsdf_id) &&
       out_type != nullptr && *out_type == Type::SurfaceShader) ||
      node.nodedef == add_edf_id || node.nodedef == lama_add_edf_id)
  {
    ShaderNode *add = ctx.require_lowered(node.name, node);
    const Link *in1 = ctx.require(node.links, "in1", node, "link");
    const Link *in2 = ctx.require(node.links, "in2", node, "link");
    if (add == nullptr || in1 == nullptr || in2 == nullptr) {
      return false;
    }
    if (node.nodedef == lama_add_bsdf_id || node.nodedef == lama_add_edf_id) {
      ShaderNode *mul1 = ctx.require_lowered(node.name + ".weight1", node);
      ShaderNode *null1 = ctx.require_lowered(node.name + ".weight1_null", node);
      ShaderNode *mul2 = ctx.require_lowered(node.name + ".weight2", node);
      ShaderNode *null2 = ctx.require_lowered(node.name + ".weight2_null", node);
      if (mul1 == nullptr || null1 == nullptr || mul2 == nullptr || null2 == nullptr) {
        return false;
      }
      graph->connect(null1->output("BSDF"), mul1->input("Closure1"));
      graph->connect(ctx.resolve_output(*in1), mul1->input("Closure2"));
      graph->connect(null2->output("BSDF"), mul2->input("Closure1"));
      graph->connect(ctx.resolve_output(*in2), mul2->input("Closure2"));
      graph->connect(mul1->output("Closure"), add->input("Closure1"));
      graph->connect(mul2->output("Closure"), add->input("Closure2"));
      for (const auto &[weight_name, mul] :
           {std::pair{"weight1", mul1}, std::pair{"weight2", mul2}})
      {
        if (const auto weight = node.links.find(weight_name); weight != node.links.end()) {
          graph->connect(ctx.resolve_output(weight->second), mul->input("Fac"));
        }
      }
    }
    else {
      graph->connect(ctx.resolve_output(*in1), add->input("Closure1"));
      graph->connect(ctx.resolve_output(*in2), add->input("Closure2"));
    }
    return true;
  }

  /* multiply_bsdff_id/multiply_bsdfc_id dual-purpose connect wiring --
   * see the matching comment in the create handler. Same wiring as the
   * BSDF-typed is_bsdf_combinator arm below: the null closure into
   * Closure1, the real 'in1' subgraph into Closure2, 'fac' already set to
   * the literal weight at create time. multiply_edff_id/multiply_edfc_id
   * have no other flavor and reuse this exact wiring. */
  if (((node.nodedef == multiply_bsdff_id || node.nodedef == multiply_bsdfc_id) &&
       out_type != nullptr && *out_type == Type::SurfaceShader) ||
      node.nodedef == multiply_edff_id || node.nodedef == multiply_edfc_id)
  {
    ShaderNode *mix = ctx.require_lowered(node.name, node);
    ShaderNode *null_bsdf = ctx.require_lowered(node.name + ".multiply_null", node);
    const Link *in1 = ctx.require(node.links, "in1", node, "link");
    if (mix == nullptr || null_bsdf == nullptr || in1 == nullptr) {
      return false;
    }
    graph->connect(null_bsdf->output("BSDF"), mix->input("Closure1"));
    graph->connect(ctx.resolve_output(*in1), mix->input("Closure2"));
    return true;
  }

  if (node.nodedef == generalized_schlick_edf_id &&
      !core_generalized_schlick_edf_is_scalar(node))
  {
    const Link *base_link = ctx.require(node.links, "base", node, "link");
    if (base_link == nullptr) {
      return false;
    }
    const Node *const *base_entry = ctx.find(ctx.nodes_by_name, base_link->source_node);
    if (base_entry == nullptr) {
      return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                      "): missing base source node '" + base_link->source_node + "'");
    }
    const Node &base = **base_entry;
    if (const auto color = base.links.find("color"); color != base.links.end()) {
      ShaderNode *tinted = ctx.require_lowered(node.name + ".schlick_tinted", node);
      if (tinted == nullptr) {
        return false;
      }
      graph->connect(ctx.resolve_output(color->second), tinted->input("Vector1"));
    }
    if (const auto exponent = node.links.find("exponent"); exponent != node.links.end()) {
      ShaderNode *power = ctx.require_lowered(node.name + ".schlick_power", node);
      if (power == nullptr) {
        return false;
      }
      graph->connect(ctx.resolve_output(exponent->second), power->input("Value2"));
    }
    for (const auto &[color_name, socket] :
         {std::pair{"color0", "Color1"}, std::pair{"color90", "Color2"}})
    {
      if (const auto color = node.links.find(color_name); color != node.links.end()) {
        ShaderNode *factor = ctx.require_lowered(node.name + ".schlick_factor", node);
        if (factor == nullptr) {
          return false;
        }
        graph->connect(ctx.resolve_output(color->second), factor->input(socket));
      }
    }
    return true;
  }
  if (node.nodedef == generalized_schlick_edf_id) {
    ShaderNode *mix = ctx.require_lowered(node.name, node);
    ShaderNode *null_bsdf = ctx.require_lowered(node.name + ".directional_null", node);
    const Link *base = ctx.require(node.links, "base", node, "link");
    if (mix == nullptr || null_bsdf == nullptr || base == nullptr) {
      return false;
    }
    graph->connect(null_bsdf->output("BSDF"), mix->input("Closure1"));
    graph->connect(ctx.resolve_output(*base), mix->input("Closure2"));
    return true;
  }

  if (is_bsdf_combinator(node.nodedef)) {
    ShaderNode *combinator = ctx.require_lowered(node.name, node);
    if (combinator == nullptr) {
      return false;
    }
    if (node.nodedef == add_bsdf_id || node.nodedef == lama_add_bsdf_id) {
      const Link *in1 = ctx.require(node.links, "in1", node, "link");
      const Link *in2 = ctx.require(node.links, "in2", node, "link");
      if (in1 == nullptr || in2 == nullptr) {
        return false;
      }
      if (node.nodedef == lama_add_bsdf_id) {
        ShaderNode *mul1 = ctx.require_lowered(node.name + ".weight1", node);
        ShaderNode *null1 = ctx.require_lowered(node.name + ".weight1_null", node);
        ShaderNode *mul2 = ctx.require_lowered(node.name + ".weight2", node);
        ShaderNode *null2 = ctx.require_lowered(node.name + ".weight2_null", node);
        if (mul1 == nullptr || null1 == nullptr || mul2 == nullptr || null2 == nullptr) {
          return false;
        }
        graph->connect(null1->output("BSDF"), mul1->input("Closure1"));
        graph->connect(ctx.resolve_output(*in1), mul1->input("Closure2"));
        graph->connect(null2->output("BSDF"), mul2->input("Closure1"));
        graph->connect(ctx.resolve_output(*in2), mul2->input("Closure2"));
        graph->connect(mul1->output("Closure"), combinator->input("Closure1"));
        graph->connect(mul2->output("Closure"), combinator->input("Closure2"));
        for (const auto &[weight_name, mul] :
             {std::pair{"weight1", mul1}, std::pair{"weight2", mul2}})
        {
          if (const auto weight = node.links.find(weight_name); weight != node.links.end()) {
            graph->connect(ctx.resolve_output(weight->second), mul->input("Fac"));
          }
        }
      }
      else {
        graph->connect(ctx.resolve_output(*in1), combinator->input("Closure1"));
        graph->connect(ctx.resolve_output(*in2), combinator->input("Closure2"));
      }
    }
    else if (node.nodedef == mix_bsdf_id || node.nodedef == lama_mix_bsdf_id) {
      const Link *bg = ctx.require(node.links, "bg", node, "link");
      const Link *fg = ctx.require(node.links, "fg", node, "link");
      if (bg == nullptr || fg == nullptr) {
        return false;
      }
      graph->connect(ctx.resolve_output(*bg), combinator->input("Closure1"));
      graph->connect(ctx.resolve_output(*fg), combinator->input("Closure2"));
      if (const auto mix_link = node.links.find("mix"); mix_link != node.links.end()) {
        graph->connect(ctx.resolve_output(mix_link->second), combinator->input("Fac"));
      }
    }
    else if (node.nodedef == multiply_bsdff_id || node.nodedef == multiply_bsdfc_id) {
      ShaderNode *null_bsdf = ctx.require_lowered(node.name + ".multiply_null", node);
      const Link *in1 = ctx.require(node.links, "in1", node, "link");
      if (null_bsdf == nullptr || in1 == nullptr) {
        return false;
      }
      graph->connect(null_bsdf->output("BSDF"), combinator->input("Closure1"));
      graph->connect(ctx.resolve_output(*in1), combinator->input("Closure2"));
    }
    return true;
  }
  /* A flavor matching no connect branch in the god chain stays a no-op. */
  return true;
}

/* ---------------------------------------------------------------------- */
/* lowered_output() handler: only dot_surfaceshader had a per-id branch (the
 * identity alias recurses into its "in" producer). Every other combine id
 * keeps a null resolve_output hook and falls through to graph.cpp's generic
 * BSDF/SurfaceShader type sections. */

ShaderOutput *resolve_output_dot_surfaceshader(const Link &link,
                                               const Node &source,
                                               const ResolveContext &ctx)
{
  /* Reproduces the chain position: the dot branch sat after the
   * lowered-entry null check. */
  if (ResolveContext::find(ctx.lowered_nodes, link.source_node) == nullptr) {
    return nullptr;
  }
  /* An absent "in" follows the chains' trailing-nullptr convention (the god
   * branch's unguarded map read would have thrown). */
  const Link *in = ResolveContext::find(source.links, "in");
  if (in == nullptr) {
    return nullptr;
  }
  return ctx.resolve(*in);
}

}  // namespace

void register_closures_combine_nodedefs(NodeDefRegistry &registry)
{
  /* No combine id has a sidecar term; only dot_surfaceshader has a
   * lowered_output() branch (the others resolve through graph.cpp's generic
   * BSDF/SurfaceShader type sections -- annotated there). */
  NodeDefHandlers handlers;
  handlers.validate = validate_closures_combine;
  handlers.lower_create = lower_create_closures_combine;
  handlers.lower_connect = lower_connect_closures_combine;
  for (const char *nodedef_id : {add_bsdf_id,
                                 mix_bsdf_id,
                                 multiply_bsdff_id,
                                 multiply_bsdfc_id,
                                 add_edf_id,
                                 mix_edf_id,
                                 multiply_edff_id,
                                 multiply_edfc_id,
                                 uniform_edf_id,
                                 generalized_schlick_edf_id,
                                 lama_add_bsdf_id,
                                 lama_mix_bsdf_id,
                                 lama_add_edf_id,
                                 lama_mix_edf_id,
                                 lama_emission_id,
                                 lama_surface_id,
                                 generic_surface_id,
                                 mix_surfaceshader_id,
                                 surface_material_id})
  {
    registry.add(nodedef_id, handlers);
  }
  /* dot_surfaceshader additionally owns its lowered_output() identity
   * branch (D2: fresh hook member on the shared aggregate, set only here). */
  handlers.resolve_output = resolve_output_dot_surfaceshader;
  registry.add(dot_surfaceshader_id, handlers);
}

}  // namespace materialx

CCL_NAMESPACE_END
