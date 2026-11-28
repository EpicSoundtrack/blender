/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usdShade/shader.h>

#include "materialx/graph.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* Closure combinators and the EDF leaves: the recursive per-NodeDef arms of
 * read_connected_surface_closure()'s dispatch. Recursion into closure
 * operands re-enters the walker through core_read_connected_surface_closure
 * (the walker spine stays in usdshade_reader.cpp). */
constexpr const char *uniform_edf_id = "ND_uniform_edf";
constexpr const char *lama_emission_id = "ND_lama_emission";
constexpr const char *mix_bsdf_id = "ND_mix_bsdf";
constexpr const char *mix_edf_id = "ND_mix_edf";
constexpr const char *add_bsdf_id = "ND_add_bsdf";
constexpr const char *add_edf_id = "ND_add_edf";
constexpr const char *lama_add_bsdf_id = "ND_lama_add_bsdf";
constexpr const char *lama_add_edf_id = "ND_lama_add_edf";
constexpr const char *lama_mix_bsdf_id = "ND_lama_mix_bsdf";
constexpr const char *lama_mix_edf_id = "ND_lama_mix_edf";
constexpr const char *multiply_bsdff_id = "ND_multiply_bsdfF";
constexpr const char *multiply_bsdfc_id = "ND_multiply_bsdfC";
constexpr const char *multiply_edff_id = "ND_multiply_edfF";
constexpr const char *multiply_edfc_id = "ND_multiply_edfC";
constexpr const char *generalized_schlick_edf_id = "ND_generalized_schlick_edf";

bool read_closure_uniform_edf(const pxr::UsdShadeShader &closure,
                              Node &closure_node,
                              const SurfaceClosureContext &ctx)
{
  const string &nodedef = closure_node.nodedef;
  if (!core_read_surface_color_input(closure,
                                     nodedef.c_str(),
                                     "color",
                                     ctx.graph,
                                     &closure_node,
                                     ctx.emitted_float_shaders,
                                     ctx.emitted_color4_shaders,
                                     ctx.error_message))
  {
    return false;
  }
  for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
    const string name = closure_input.GetBaseName().GetString();
    if (name != "color") {
      core_set_error(ctx.error_message, nodedef + " has no direct Cycles equivalent: " + name);
      return false;
    }
  }
  return true;
}

bool read_closure_mix(const pxr::UsdShadeShader &closure,
                      Node &closure_node,
                      const SurfaceClosureContext &ctx)
{
  Graph *const graph = ctx.graph;
  string *const error_message = ctx.error_message;
  const string &nodedef = closure_node.nodedef;
  Link bg;
  Link fg;
  const pxr::TfToken bg_input(closure_node.nodedef == lama_mix_bsdf_id ||
                                      closure_node.nodedef == lama_mix_edf_id ?
                                  "material1" :
                                  "bg");
  const pxr::TfToken fg_input(closure_node.nodedef == lama_mix_bsdf_id ||
                                      closure_node.nodedef == lama_mix_edf_id ?
                                  "material2" :
                                  "fg");
  if (!core_read_connected_surface_closure(closure.GetInput(bg_input),
                                           ctx.expected_kind,
                                           graph,
                                           &bg,
                                           ctx.emitted_float_shaders,
                                           ctx.emitted_color4_shaders,
                                           ctx.emitted_closure_shaders,
                                           ctx.active_closure_shaders,
                                           error_message) ||
      !core_read_connected_surface_closure(closure.GetInput(fg_input),
                                           ctx.expected_kind,
                                           graph,
                                           &fg,
                                           ctx.emitted_float_shaders,
                                           ctx.emitted_color4_shaders,
                                           ctx.emitted_closure_shaders,
                                           ctx.active_closure_shaders,
                                           error_message) ||
      !core_read_surface_float_input(closure,
                                     nodedef.c_str(),
                                     "mix",
                                     graph,
                                     &closure_node,
                                     ctx.emitted_float_shaders,
                                     ctx.emitted_color4_shaders,
                                     error_message))
  {
    return false;
  }
  closure_node.links["bg"] = bg;
  closure_node.links["fg"] = fg;
  for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
    const string name = closure_input.GetBaseName().GetString();
    if (name != "fg" && name != "bg" && name != "material1" && name != "material2" &&
        name != "mix")
    {
      core_set_error(error_message, nodedef + " has no direct Cycles equivalent: " + name);
      return false;
    }
  }
  return true;
}

bool read_closure_multiply(const pxr::UsdShadeShader &closure,
                           Node &closure_node,
                           const SurfaceClosureContext &ctx)
{
  Graph *const graph = ctx.graph;
  string *const error_message = ctx.error_message;
  const string &nodedef = closure_node.nodedef;
  /* Scale a BSDF or EDF (per ctx.expected_kind, already threaded generically
   * through the walker) by a literal weight -- 'in1' is the
   * recursively-lowered closure subgraph, 'in2' is a literal-only float
   * (bsdfF/edfF) or literal uniform-channel color3 (bsdfC/edfC): see the
   * multiply_bsdff_id/multiply_bsdfc_id and multiply_edff_id/
   * multiply_edfc_id validate cases for exactly why 'in2' cannot be
   * linked or, for the color3 flavor, non-uniform -- Cycles has no
   * per-channel closure-weighting primitive (MixClosureNode.fac is a
   * single scalar), matching the same real limitation already documented
   * for ND_multiply_vdfC in read_vdf_coefficients(). */
  const bool color_weight = closure_node.nodedef == multiply_bsdfc_id ||
                            closure_node.nodedef == multiply_edfc_id;
  Link in1;
  if (!core_read_connected_surface_closure(closure.GetInput(pxr::TfToken("in1")),
                                           ctx.expected_kind,
                                           graph,
                                           &in1,
                                           ctx.emitted_float_shaders,
                                           ctx.emitted_color4_shaders,
                                           ctx.emitted_closure_shaders,
                                           ctx.active_closure_shaders,
                                           error_message))
  {
    return false;
  }
  closure_node.links["in1"] = in1;

  const pxr::UsdShadeInput in2 = closure.GetInput(pxr::TfToken("in2"));
  if (color_weight && closure_node.nodedef == multiply_bsdfc_id && in2 &&
      in2.GetTypeName() == pxr::SdfValueTypeNames->Color3f && in2.HasConnectedSource())
  {
    /* A connected (varying) ND_multiply_bsdfC tint: graph.cpp lowers it
     * per channel over a diffuse leaf (multiply_bsdfc_is_per_channel())
     * and rejects any other in1 in validate(). */
    Link tint;
    std::unordered_set<string> active_shaders;
    if (!core_read_color_output(in2,
                                graph,
                                &tint,
                                &active_shaders,
                                ctx.emitted_color4_shaders,
                                0,
                                error_message,
                                ctx.emitted_float_shaders))
    {
      return false;
    }
    closure_node.links["in2"] = tint;
  }
  else if (color_weight) {
    if (!in2 || in2.GetTypeName() != pxr::SdfValueTypeNames->Color3f || in2.HasConnectedSource())
    {
      core_set_error(error_message,
                     nodedef +
                         " weight ('in2') must be a literal color3f -- a "
                         "dynamic/graph-driven or non-uniform-only-representable closure tint is "
                         "an explicit, unsupported boundary this pass");
      return false;
    }
    pxr::GfVec3f value;
    if (!in2.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      core_set_error(error_message, nodedef + " requires a finite literal 'in2'");
      return false;
    }
    /* ND_multiply_bsdfC: a non-uniform literal is lowered per channel
     * (graph.cpp multiply_bsdfc_is_per_channel()); EDF tints keep the
     * uniform-only boundary. */
    if (closure_node.nodedef != multiply_bsdfc_id &&
        (value[0] != value[1] || value[1] != value[2]))
    {
      /* Cycles has no per-channel closure-weighting primitive -- only a
       * uniform (R==G==B) tint degenerates exactly to MixClosureNode.fac
       * with no loss. See the multiply_bsdfc_id/multiply_edfc_id
       * validate comments for the rejected non-uniform-folding
       * alternative and why it was not implemented. */
      core_set_error(error_message,
                     nodedef +
                         " 'in2' must be a uniform-channel (R==G==B) color3f -- "
                         "Cycles has no per-channel closure-weighting primitive");
      return false;
    }
    closure_node.color3_inputs["in2"] = make_float3(value[0], value[1], value[2]);
  }
  else {
    if (!in2 || in2.GetTypeName() != pxr::SdfValueTypeNames->Float || in2.HasConnectedSource()) {
      core_set_error(error_message,
                     nodedef +
                         " weight ('in2') must be a literal float -- a "
                         "dynamic/graph-driven closure scaling weight is an explicit, unsupported "
                         "boundary this pass");
      return false;
    }
    float value;
    if (!in2.Get(&value) || !std::isfinite(value)) {
      core_set_error(error_message, nodedef + " requires a finite literal 'in2'");
      return false;
    }
    closure_node.inputs["in2"] = value;
  }

  for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
    const string name = closure_input.GetBaseName().GetString();
    if (name != "in1" && name != "in2") {
      core_set_error(error_message, nodedef + " has no direct Cycles equivalent: " + name);
      return false;
    }
  }
  return true;
}

bool read_closure_generalized_schlick_edf(const pxr::UsdShadeShader &closure,
                                          Node &closure_node,
                                          const SurfaceClosureContext &ctx)
{
  Graph *const graph = ctx.graph;
  string *const error_message = ctx.error_message;
  const string &nodedef = closure_node.nodedef;
  Link base;
  if (!core_read_connected_surface_closure(closure.GetInput(pxr::TfToken("base")),
                                           ctx.expected_kind,
                                           graph,
                                           &base,
                                           ctx.emitted_float_shaders,
                                           ctx.emitted_color4_shaders,
                                           ctx.emitted_closure_shaders,
                                           ctx.active_closure_shaders,
                                           error_message))
  {
    return false;
  }
  closure_node.links["base"] = base;

  const auto base_is_uniform_edf = [&]() {
    const auto base_node = std::find_if(
        graph->nodes.begin(), graph->nodes.end(), [&](const Node &candidate) {
          return candidate.name == base.source_node;
        });
    return base_node != graph->nodes.end() && base_node->nodedef == uniform_edf_id;
  };
  for (const char *color_name : {"color0", "color90"}) {
    const pxr::UsdShadeInput color = closure.GetInput(pxr::TfToken(color_name));
    if (!color) {
      closure_node.color3_inputs[color_name] = make_float3(1.0f, 1.0f, 1.0f);
      continue;
    }
    if (color.GetTypeName() == pxr::SdfValueTypeNames->Color3f && color.HasConnectedSource() &&
        base_is_uniform_edf())
    {
      /* Connected color0/color90 feed the per-shading-point Schlick mix
       * folded into the base ND_uniform_edf emission color. */
      if (!core_read_surface_color_input(closure,
                                         nodedef.c_str(),
                                         color_name,
                                         graph,
                                         &closure_node,
                                         ctx.emitted_float_shaders,
                                         ctx.emitted_color4_shaders,
                                         error_message))
      {
        return false;
      }
      continue;
    }
    if (color.GetTypeName() != pxr::SdfValueTypeNames->Color3f || color.HasConnectedSource()) {
      core_set_error(error_message,
                     string(generalized_schlick_edf_id) + " requires literal color input '" +
                         color_name + "' in the constant-scalar subset");
      return false;
    }
    pxr::GfVec3f value;
    if (!color.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      core_set_error(error_message,
                     string(generalized_schlick_edf_id) + " requires finite color input '" +
                         color_name + "'");
      return false;
    }
    closure_node.color3_inputs[color_name] = make_float3(value[0], value[1], value[2]);
  }
  const auto color0_value = closure_node.color3_inputs.find("color0");
  const auto color90_value = closure_node.color3_inputs.find("color90");
  const float3 color0 = color0_value != closure_node.color3_inputs.end() ?
                            color0_value->second :
                            make_float3(-1.0f, 0.0f, 0.0f);
  const float3 color90 = color90_value != closure_node.color3_inputs.end() ?
                             color90_value->second :
                             make_float3(-1.0f, 0.0f, 0.0f);
  if (color0 != color90 || color0.x != color0.y || color0.y != color0.z) {
    /* A directional (color0 != color90) or chromatic factor is lowered
     * exactly onto the base ND_uniform_edf's emission color (EDFs are linear
     * in color); other base EDFs keep the scalar subset. */
    const auto base_node = std::find_if(
        graph->nodes.begin(), graph->nodes.end(), [&](const Node &candidate) {
          return candidate.name == base.source_node;
        });
    if (base_node == graph->nodes.end() || base_node->nodedef != uniform_edf_id) {
      core_set_error(error_message,
                     string(generalized_schlick_edf_id) +
                         " supports a directional or chromatic factor only over ND_uniform_edf "
                         "(other bases: color0 == color90, R==G==B)");
      return false;
    }
  }

  const pxr::UsdShadeInput exponent = closure.GetInput(pxr::TfToken("exponent"));
  if (exponent && exponent.GetTypeName() == pxr::SdfValueTypeNames->Float &&
      exponent.HasConnectedSource() && base_is_uniform_edf())
  {
    /* A connected exponent drives the per-shading-point Schlick power on the
     * ND_uniform_edf route. */
    if (!core_read_surface_float_input(closure,
                                       nodedef.c_str(),
                                       "exponent",
                                       graph,
                                       &closure_node,
                                       ctx.emitted_float_shaders,
                                       ctx.emitted_color4_shaders,
                                       error_message))
    {
      return false;
    }
  }
  else if (exponent) {
    float value = 0.0f;
    if (exponent.GetTypeName() != pxr::SdfValueTypeNames->Float ||
        exponent.HasConnectedSource() || !exponent.Get(&value) || !std::isfinite(value))
    {
      core_set_error(error_message,
                     string(generalized_schlick_edf_id) +
                         " requires literal finite exponent in the constant-scalar subset");
      return false;
    }
    closure_node.inputs["exponent"] = value;
  }
  for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
    const string name = closure_input.GetBaseName().GetString();
    if (name != "base" && name != "color0" && name != "color90" && name != "exponent") {
      core_set_error(error_message,
                     string(generalized_schlick_edf_id) +
                         " has no direct Cycles equivalent: " + name);
      return false;
    }
  }
  return true;
}

bool read_closure_add(const pxr::UsdShadeShader &closure,
                      Node &closure_node,
                      const SurfaceClosureContext &ctx)
{
  Graph *const graph = ctx.graph;
  string *const error_message = ctx.error_message;
  const string &nodedef = closure_node.nodedef;
  Link in1;
  Link in2;
  const bool lama_add = closure_node.nodedef == lama_add_bsdf_id ||
                        closure_node.nodedef == lama_add_edf_id;
  const pxr::TfToken in1_input(lama_add ? "material1" : "in1");
  const pxr::TfToken in2_input(lama_add ? "material2" : "in2");
  if (lama_add) {
    for (const char *weight_name : {"weight1", "weight2"}) {
      const pxr::UsdShadeInput weight = closure.GetInput(pxr::TfToken(weight_name));
      if (!weight) {
        closure_node.inputs[weight_name] = string(weight_name) == "weight1" ? 1.0f : 0.0f;
        continue;
      }
      float value = 0.0f;
      if (weight.GetTypeName() == pxr::SdfValueTypeNames->Float && weight.HasConnectedSource()) {
        /* A connected weight drives the MixClosureNode factor per shading
         * point (Cycles saturates the factor to [0, 1], the LamaAdd weight
         * UI range). */
        if (!core_read_surface_float_input(closure,
                                           nodedef.c_str(),
                                           weight_name,
                                           graph,
                                           &closure_node,
                                           ctx.emitted_float_shaders,
                                           ctx.emitted_color4_shaders,
                                           error_message))
        {
          return false;
        }
        continue;
      }
      if (weight.GetTypeName() != pxr::SdfValueTypeNames->Float || weight.HasConnectedSource() ||
          !weight.Get(&value) || !std::isfinite(value))
      {
        core_set_error(error_message, nodedef + " requires a finite float " + weight_name);
        return false;
      }
      closure_node.inputs[weight_name] = value;
    }
  }
  if (!core_read_connected_surface_closure(closure.GetInput(in1_input),
                                           ctx.expected_kind,
                                           graph,
                                           &in1,
                                           ctx.emitted_float_shaders,
                                           ctx.emitted_color4_shaders,
                                           ctx.emitted_closure_shaders,
                                           ctx.active_closure_shaders,
                                           error_message) ||
      !core_read_connected_surface_closure(closure.GetInput(in2_input),
                                           ctx.expected_kind,
                                           graph,
                                           &in2,
                                           ctx.emitted_float_shaders,
                                           ctx.emitted_color4_shaders,
                                           ctx.emitted_closure_shaders,
                                           ctx.active_closure_shaders,
                                           error_message))
  {
    return false;
  }
  closure_node.links["in1"] = in1;
  closure_node.links["in2"] = in2;
  for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
    const string name = closure_input.GetBaseName().GetString();
    if (name != "in1" && name != "in2" && name != "material1" && name != "material2" &&
        name != "weight1" && name != "weight2")
    {
      core_set_error(error_message, nodedef + " has no direct Cycles equivalent: " + name);
      return false;
    }
  }
  return true;
}

}  // namespace

void register_closures_combine_reader_nodedefs(ReaderRegistry &registry)
{
  /* Closure-walker-only registrations: `read` stays null, so the ten typed
   * read_*_output() chains fall through for these ids exactly as before. */
  {
    ReaderHandlers handlers;
    handlers.read_surface_closure = read_closure_uniform_edf;
    registry.add(uniform_edf_id, handlers);
    registry.add(lama_emission_id, handlers);
  }
  {
    ReaderHandlers handlers;
    handlers.read_surface_closure = read_closure_mix;
    for (const char *id : {mix_bsdf_id, mix_edf_id, lama_mix_bsdf_id, lama_mix_edf_id}) {
      registry.add(id, handlers);
    }
  }
  {
    ReaderHandlers handlers;
    handlers.read_surface_closure = read_closure_multiply;
    for (const char *id :
         {multiply_bsdff_id, multiply_bsdfc_id, multiply_edff_id, multiply_edfc_id})
    {
      registry.add(id, handlers);
    }
  }
  {
    ReaderHandlers handlers;
    handlers.read_surface_closure = read_closure_generalized_schlick_edf;
    registry.add(generalized_schlick_edf_id, handlers);
  }
  {
    ReaderHandlers handlers;
    handlers.read_surface_closure = read_closure_add;
    for (const char *id : {add_bsdf_id, add_edf_id, lama_add_bsdf_id, lama_add_edf_id}) {
      registry.add(id, handlers);
    }
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
