/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <cmath>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* The MaterialX 1.39 cross-model translation nodes
 * (libraries/bxdf/translation/): identity pass-through outputs of
 * open_pbr_surface <-> standard_surface and standard_surface ->
 * UsdPreviewSurface / gltf_pbr. Validation, creation and output resolution
 * move here from graph.cpp's chains; the nodes have no connection-pass
 * branch (their links are resolved by their consumers through
 * resolve_output below). */

/* MaterialX 1.39 libraries/bxdf/translation/ declares four translation
 * nodedefs as nodegroup="translation". Their nodegraphs expose many outputs;
 * this exact Cycles subset only admits outputs whose implementation is a real
 * identity/pass-through of a single interface input (typically via a <dot>
 * node), and rejects computed translation outputs rather than approximating
 * the full OpenPBR/StandardSurface/USD/glTF conversion nodegraphs. */
constexpr const char *open_pbr_to_standard_surface_id = "ND_open_pbr_surface_to_standard_surface";
constexpr const char *standard_surface_to_usd_id = "ND_standard_surface_to_UsdPreviewSurface";
constexpr const char *standard_surface_to_gltf_pbr_id = "ND_standard_surface_to_gltf_pbr";
constexpr const char *standard_surface_to_open_pbr_id = "ND_standard_surface_to_open_pbr_surface";

struct TranslationPassthroughSpec {
  const char *nodedef;
  const char *output_name;
  const char *input_name;
  Type type;
};

const TranslationPassthroughSpec *translation_passthrough_spec(const string &nodedef,
                                                               const string &output_name)
{
  /* Exact identity outputs cited from the bundled MaterialX 1.39 sources:
   * - translation/open_pbr_to_standard_surface.mtlx outputs base_out,
   *   diffuse_roughness_out, metalness_out, specular_out, specular_color_out,
   *   specular_IOR_out, specular_anisotropy_out, transmission_out,
   *   transmission_color_out, transmission_depth_out, transmission_scatter_out,
   *   transmission_scatter_anisotropy_out, transmission_dispersion_out,
   *   subsurface_radius_out, subsurface_scale_out, subsurface_anisotropy_out,
   *   coat_out, coat_color_out, coat_roughness_out, coat_anisotropy_out,
   *   coat_IOR_out, thin_film_IOR_out, emission_out, emission_color_out,
   *   thin_walled_out through <dot>/<constant> identity nodes.
   * - translation/standard_surface_to_usd.mtlx outputs metallic_out,
   *   roughness_out, ior_out, clearcoatRoughness_out directly through <dot>.
   * - translation/standard_surface_to_gltf_pbr.mtlx outputs metallic_out,
   *   transmission_out, thickness_out, clearcoat_roughness_out directly.
   * - translation/standard_surface_to_open_pbr.mtlx outputs base_weight_out,
   *   base_metalness_out, specular_roughness_out, specular_ior_out,
   *   specular_roughness_anisotropy_out, transmission_weight_out,
   *   transmission_color_out, transmission_depth_out,
   *   transmission_scatter_out, transmission_scatter_anisotropy_out,
   *   transmission_dispersion_scale_out, subsurface_weight_out,
   *   subsurface_color_out, subsurface_radius_out,
   *   subsurface_radius_scale_out, subsurface_scatter_anisotropy_out,
   *   fuzz_weight_out, fuzz_color_out, coat_color_out, coat_roughness_out,
   *   coat_roughness_anisotropy_out, coat_ior_out, coat_darkening_out,
   *   thin_film_ior_out, emission_luminance_out, emission_color_out,
   *   geometry_thin_walled_out directly. */
  static const TranslationPassthroughSpec specs[] = {
      {open_pbr_to_standard_surface_id, "base_out", "base_weight", Type::Float},
      {open_pbr_to_standard_surface_id,
       "diffuse_roughness_out",
       "base_diffuse_roughness",
       Type::Float},
      {open_pbr_to_standard_surface_id, "metalness_out", "base_metalness", Type::Float},
      {open_pbr_to_standard_surface_id, "specular_out", "specular_weight", Type::Float},
      {open_pbr_to_standard_surface_id, "specular_color_out", "specular_color", Type::Color3},
      {open_pbr_to_standard_surface_id, "specular_IOR_out", "specular_ior", Type::Float},
      {open_pbr_to_standard_surface_id,
       "specular_anisotropy_out",
       "specular_roughness_anisotropy",
       Type::Float},
      {open_pbr_to_standard_surface_id, "transmission_out", "transmission_weight", Type::Float},
      {open_pbr_to_standard_surface_id,
       "transmission_color_out",
       "transmission_color",
       Type::Color3},
      {open_pbr_to_standard_surface_id,
       "transmission_depth_out",
       "transmission_depth",
       Type::Float},
      {open_pbr_to_standard_surface_id,
       "transmission_scatter_out",
       "transmission_scatter",
       Type::Color3},
      {open_pbr_to_standard_surface_id,
       "transmission_scatter_anisotropy_out",
       "transmission_scatter_anisotropy",
       Type::Float},
      {open_pbr_to_standard_surface_id,
       "transmission_dispersion_out",
       "transmission_dispersion_scale",
       Type::Float},
      {open_pbr_to_standard_surface_id,
       "subsurface_radius_out",
       "subsurface_radius_scale",
       Type::Color3},
      {open_pbr_to_standard_surface_id, "subsurface_scale_out", "subsurface_radius", Type::Float},
      {open_pbr_to_standard_surface_id,
       "subsurface_anisotropy_out",
       "subsurface_scatter_anisotropy",
       Type::Float},
      {open_pbr_to_standard_surface_id, "coat_out", "coat_weight", Type::Float},
      {open_pbr_to_standard_surface_id, "coat_color_out", "coat_color", Type::Color3},
      {open_pbr_to_standard_surface_id, "coat_roughness_out", "coat_roughness", Type::Float},
      {open_pbr_to_standard_surface_id,
       "coat_anisotropy_out",
       "coat_roughness_anisotropy",
       Type::Float},
      {open_pbr_to_standard_surface_id, "coat_IOR_out", "coat_ior", Type::Float},
      {open_pbr_to_standard_surface_id, "thin_film_IOR_out", "thin_film_ior", Type::Float},
      {open_pbr_to_standard_surface_id, "emission_out", "emission_luminance", Type::Float},
      {open_pbr_to_standard_surface_id, "emission_color_out", "emission_color", Type::Color3},
      {open_pbr_to_standard_surface_id, "thin_walled_out", "geometry_thin_walled", Type::Boolean},
      {standard_surface_to_usd_id, "metallic_out", "metalness", Type::Float},
      {standard_surface_to_usd_id, "roughness_out", "specular_roughness", Type::Float},
      {standard_surface_to_usd_id, "ior_out", "specular_IOR", Type::Float},
      {standard_surface_to_usd_id, "clearcoatRoughness_out", "coat_roughness", Type::Float},
      {standard_surface_to_gltf_pbr_id, "metallic_out", "metalness", Type::Float},
      {standard_surface_to_gltf_pbr_id, "transmission_out", "transmission", Type::Float},
      {standard_surface_to_gltf_pbr_id, "thickness_out", "transmission_depth", Type::Float},
      {standard_surface_to_gltf_pbr_id, "clearcoat_roughness_out", "coat_roughness", Type::Float},
      {standard_surface_to_open_pbr_id, "base_weight_out", "base", Type::Float},
      {standard_surface_to_open_pbr_id, "base_metalness_out", "metalness", Type::Float},
      {standard_surface_to_open_pbr_id,
       "specular_roughness_out",
       "specular_roughness",
       Type::Float},
      {standard_surface_to_open_pbr_id, "specular_ior_out", "specular_IOR", Type::Float},
      {standard_surface_to_open_pbr_id,
       "specular_roughness_anisotropy_out",
       "specular_anisotropy",
       Type::Float},
      {standard_surface_to_open_pbr_id, "transmission_weight_out", "transmission", Type::Float},
      {standard_surface_to_open_pbr_id,
       "transmission_color_out",
       "transmission_color",
       Type::Color3},
      {standard_surface_to_open_pbr_id,
       "transmission_depth_out",
       "transmission_depth",
       Type::Float},
      {standard_surface_to_open_pbr_id,
       "transmission_scatter_out",
       "transmission_scatter",
       Type::Color3},
      {standard_surface_to_open_pbr_id,
       "transmission_scatter_anisotropy_out",
       "transmission_scatter_anisotropy",
       Type::Float},
      {standard_surface_to_open_pbr_id,
       "transmission_dispersion_scale_out",
       "transmission_dispersion",
       Type::Float},
      {standard_surface_to_open_pbr_id, "subsurface_weight_out", "subsurface", Type::Float},
      {standard_surface_to_open_pbr_id, "subsurface_color_out", "subsurface_color", Type::Color3},
      {standard_surface_to_open_pbr_id, "subsurface_radius_out", "subsurface_scale", Type::Float},
      {standard_surface_to_open_pbr_id,
       "subsurface_radius_scale_out",
       "subsurface_radius",
       Type::Color3},
      {standard_surface_to_open_pbr_id,
       "subsurface_scatter_anisotropy_out",
       "subsurface_anisotropy",
       Type::Float},
      {standard_surface_to_open_pbr_id, "fuzz_weight_out", "sheen", Type::Float},
      {standard_surface_to_open_pbr_id, "fuzz_color_out", "sheen_color", Type::Color3},
      {standard_surface_to_open_pbr_id, "coat_color_out", "coat_color", Type::Color3},
      {standard_surface_to_open_pbr_id, "coat_roughness_out", "coat_roughness", Type::Float},
      {standard_surface_to_open_pbr_id,
       "coat_roughness_anisotropy_out",
       "coat_anisotropy",
       Type::Float},
      {standard_surface_to_open_pbr_id, "coat_ior_out", "coat_IOR", Type::Float},
      {standard_surface_to_open_pbr_id,
       "coat_darkening_out",
       "coat_affect_roughness",
       Type::Float},
      {standard_surface_to_open_pbr_id, "thin_film_ior_out", "thin_film_IOR", Type::Float},
      {standard_surface_to_open_pbr_id, "emission_luminance_out", "emission", Type::Float},
      {standard_surface_to_open_pbr_id, "emission_color_out", "emission_color", Type::Color3},
      {standard_surface_to_open_pbr_id, "geometry_thin_walled_out", "thin_walled", Type::Boolean},
  };
  for (const TranslationPassthroughSpec &spec : specs) {
    if (nodedef == spec.nodedef && output_name == spec.output_name) {
      return &spec;
    }
  }
  return nullptr;
}

/* Signature adapted on the move (nodes_by_name + graph.cpp's validate_link
 * -> const ValidateContext &, ctx.valid_link), the multiply_bsdfc precedent;
 * the guarded raw map reads became checked ValidateContext::find reads. */
bool validate_translation_passthrough_node(const Node &node, const ValidateContext &ctx)
{
  if (node.outputs.size() != 1) {
    return false;
  }
  const auto output = node.outputs.begin();
  const TranslationPassthroughSpec *spec = translation_passthrough_spec(node.nodedef,
                                                                        output->first);
  if (!spec || output->second != spec->type) {
    return false;
  }
  const string input_name = spec->input_name;
  const Link *link = ValidateContext::find(node.links, input_name);
  const bool has_link = link != nullptr;
  bool has_value = false;
  bool finite_value = true;
  if (spec->type == Type::Float) {
    const float *value = ValidateContext::find(node.inputs, input_name);
    has_value = value != nullptr;
    finite_value = !has_value || std::isfinite(*value);
  }
  else if (spec->type == Type::Color3) {
    const float3 *value = ValidateContext::find(node.color3_inputs, input_name);
    has_value = value != nullptr;
    finite_value = !has_value || ctx.finite(*value);
  }
  else if (spec->type == Type::Vector3) {
    const float3 *value = ValidateContext::find(node.vector3_inputs, input_name);
    has_value = value != nullptr;
    finite_value = !has_value || ctx.finite(*value);
  }
  else if (spec->type == Type::Boolean) {
    const int *value = ValidateContext::find(node.int_inputs, input_name);
    has_value = value != nullptr;
    finite_value = !has_value || *value == 0 || *value == 1;
  }
  else {
    return false;
  }
  if (has_link == has_value || !finite_value ||
      (has_link && !ctx.valid_link(*link, spec->type)))
  {
    return false;
  }
  return node.links.size() == size_t(has_link) &&
         node.inputs.size() == size_t(spec->type == Type::Float && has_value) &&
         node.color3_inputs.size() == size_t(spec->type == Type::Color3 && has_value) &&
         node.vector3_inputs.size() == size_t(spec->type == Type::Vector3 && has_value) &&
         node.int_inputs.size() == size_t(spec->type == Type::Boolean && has_value) &&
         node.vector2_inputs.empty() && node.vector4_inputs.empty() &&
         node.float4_inputs.empty() && node.matrix33_inputs.empty() &&
         node.matrix44_inputs.empty() && node.string_inputs.empty() && node.asset_inputs.empty();
}

/* graph.cpp's validate() chain branch for the four translation ids. */
bool validate_surface_interop(const Node &node, const ValidateContext &ctx)
{
  return validate_translation_passthrough_node(node, ctx);
}

/* graph.cpp's creation-pass branch for the four translation ids,
 * including the branch's copy of the chain's name/registration tail. */
bool lower_create_surface_interop(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *lowered = nullptr;
  bool preserve_lowered_name = false;
  const TranslationPassthroughSpec *spec = translation_passthrough_spec(
      node.nodedef, node.outputs.begin()->first);
  if (spec && node.links.contains(spec->input_name)) {
    const Link *input = ctx.require(node.links, spec->input_name, node, "link");
    if (input == nullptr) {
      return false;
    }
    lowered = ctx.require_lowered(input->source_node, node);
    if (lowered == nullptr) {
      return false;
    }
    preserve_lowered_name = true;
  }
  else if (spec && spec->type == Type::Float) {
    const float *literal = ctx.require(node.inputs, spec->input_name, node, "input");
    if (literal == nullptr) {
      return false;
    }
    ValueNode *value = graph->create_node<ValueNode>();
    value->set_value(*literal);
    lowered = value;
  }
  else if (spec && spec->type == Type::Color3) {
    const float3 *literal = ctx.require(node.color3_inputs, spec->input_name, node, "input");
    if (literal == nullptr) {
      return false;
    }
    ColorNode *color = graph->create_node<ColorNode>();
    color->set_value(*literal);
    lowered = color;
  }
  else if (spec && spec->type == Type::Boolean) {
    const int *literal = ctx.require(node.int_inputs, spec->input_name, node, "input");
    if (literal == nullptr) {
      return false;
    }
    MixNode *boolean = graph->create_node<MixNode>();
    boolean->set_use_clamp(*literal != 0);
    ValueNode *as_float = graph->create_node<ValueNode>();
    as_float->name = node.name + ".float";
    as_float->set_value(*literal != 0 ? 1.0f : 0.0f);
    ctx.lowered_nodes.emplace(as_float->name, as_float);
    lowered = boolean;
  }
  /* Fail-closed replacement for the chain's unguarded tail dereference: the
   * validate handler admits only spec-valid flavors, so this path is
   * unreachable (P8b; the chain would have crashed on a null `lowered`). */
  if (lowered == nullptr) {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    "): no translation passthrough lowering for its output");
  }
  if (!preserve_lowered_name) {
    lowered->name = node.name;
  }
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* lowered_output()'s translation-passthrough branch, reproducing the
 * chain's lowered-entry null check at the branch's old position. */
ShaderOutput *resolve_surface_interop_output(const Link &link,
                                             const Node &source,
                                             const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ResolveContext::find(ctx.lowered_nodes,
                                                          link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  const TranslationPassthroughSpec *spec = translation_passthrough_spec(source.nodedef,
                                                                        link.source_output);
  if (!spec) {
    return nullptr;
  }
  const auto input = source.links.find(spec->input_name);
  if (input != source.links.end()) {
    return ctx.resolve(input->second);
  }
  if (spec->type == Type::Float) {
    return lowered->output("Value");
  }
  if (spec->type == Type::Color3) {
    return lowered->output("Color");
  }
  if (spec->type == Type::Vector3) {
    return lowered->output("Vector");
  }
  if (spec->type == Type::Boolean) {
    /* The raw map read on the "<name>.float" companion became the chains'
     * trailing-nullptr convention (the dot_surfaceshader precedent). */
    ShaderNode *const *as_float = ResolveContext::find(ctx.lowered_nodes,
                                                       link.source_node + ".float");
    if (as_float == nullptr) {
      return nullptr;
    }
    return (*as_float)->output("Value");
  }
  return nullptr;
}

}  // namespace

void register_surface_interop_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers;
  handlers.validate = validate_surface_interop;
  handlers.lower_create = lower_create_surface_interop;
  handlers.resolve_output = resolve_surface_interop_output;
  for (const char *id : {open_pbr_to_standard_surface_id,
                         standard_surface_to_usd_id,
                         standard_surface_to_gltf_pbr_id,
                         standard_surface_to_open_pbr_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
