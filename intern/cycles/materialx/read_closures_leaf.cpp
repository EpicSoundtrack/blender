/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include <cmath>
#include <unordered_map>
#include <unordered_set>

#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usdShade/shader.h>

#include "materialx/graph.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* pbrlib leaf closure producers: the per-NodeDef arms of
 * read_connected_surface_closure()'s dispatch (the walker spine, its
 * surface_closure_kind() gate and the typed closure-input readers stay in
 * usdshade_reader.cpp). */
constexpr const char *burley_diffuse_bsdf_id = "ND_burley_diffuse_bsdf";
constexpr const char *oren_nayar_diffuse_bsdf_id = "ND_oren_nayar_diffuse_bsdf";
constexpr const char *translucent_bsdf_id = "ND_translucent_bsdf";
constexpr const char *sheen_bsdf_id = "ND_sheen_bsdf";
constexpr const char *subsurface_bsdf_id = "ND_subsurface_bsdf";
constexpr const char *conductor_bsdf_id = "ND_conductor_bsdf";
constexpr const char *dielectric_bsdf_id = "ND_dielectric_bsdf";
constexpr const char *chiang_hair_bsdf_id = "ND_chiang_hair_bsdf";
constexpr const char *generalized_schlick_bsdf_id = "ND_generalized_schlick_bsdf";

bool read_closure_diffuse_leaf(const pxr::UsdShadeShader &closure,
                               Node &closure_node,
                               const SurfaceClosureContext &ctx)
{
  Graph *const graph = ctx.graph;
  std::unordered_map<string, string> *const emitted_float_shaders = ctx.emitted_float_shaders;
  std::unordered_map<string, string> *const emitted_color4_shaders = ctx.emitted_color4_shaders;
  string *const error_message = ctx.error_message;
  if (!core_read_surface_float_input(closure,
                                     closure_node.nodedef.c_str(),
                                     "weight",
                                     graph,
                                     &closure_node,
                                     emitted_float_shaders,
                                     emitted_color4_shaders,
                                     error_message) ||
      !core_read_surface_color_input(closure,
                                     closure_node.nodedef.c_str(),
                                     "color",
                                     graph,
                                     &closure_node,
                                     emitted_float_shaders,
                                     emitted_color4_shaders,
                                     error_message) ||
      !core_read_surface_float_input(closure,
                                     closure_node.nodedef.c_str(),
                                     "roughness",
                                     graph,
                                     &closure_node,
                                     emitted_float_shaders,
                                     emitted_color4_shaders,
                                     error_message) ||
      !core_read_surface_vector3_input(closure,
                                       closure_node.nodedef.c_str(),
                                       "normal",
                                       graph,
                                       &closure_node,
                                       error_message) ||
      (closure_node.nodedef == oren_nayar_diffuse_bsdf_id &&
       !core_read_surface_boolean_input(closure,
                                        closure_node.nodedef.c_str(),
                                        "energy_compensation",
                                        &closure_node,
                                        error_message)))
  {
    return false;
  }
  for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
    const string name = closure_input.GetBaseName().GetString();
    if (name != "weight" && name != "color" && name != "roughness" && name != "normal" &&
        (name != "energy_compensation" || closure_node.nodedef == burley_diffuse_bsdf_id))
    {
      core_set_error(error_message,
                     closure_node.nodedef + " has no direct Cycles equivalent: " + name);
      return false;
    }
  }
  return true;
}

bool read_closure_pbr_leaf(const pxr::UsdShadeShader &closure,
                           Node &closure_node,
                           const SurfaceClosureContext &ctx)
{
  Graph *const graph = ctx.graph;
  std::unordered_map<string, string> *const emitted_float_shaders = ctx.emitted_float_shaders;
  std::unordered_map<string, string> *const emitted_color4_shaders = ctx.emitted_color4_shaders;
  string *const error_message = ctx.error_message;
  /* Real pbrlib BSDF leaves, verified against MaterialX 1.39
   * libraries/pbrlib/pbrlib_defs.mtlx and its genosl implementations:
   * translucent -> translucent_bsdf(normal,color); sheen -> sheen_bsdf
   * (mode="zeltner" exact, mode="conty_kulla"/default approximated -- both map to Cycles'
   * SheenBsdfNode); subsurface -> subsurface_bssrdf; conductor ->
   * conductor_bsdf/MetallicBsdfNode physical-conductor; dielectric ->
   * dielectric_bsdf/GlassBsdfNode for the explicit scatter_mode="RT" case.
   * Unsupported sibling closures (layer, conical/measured EDF) remain
   * absent from surface_closure_kind() and fail closed by name. */
  const char *id = closure_node.nodedef.c_str();
  if (!core_read_surface_float_input(closure,
                                     id,
                                     "weight",
                                     graph,
                                     &closure_node,
                                     emitted_float_shaders,
                                     emitted_color4_shaders,
                                     error_message))
  {
    return false;
  }
  if (closure_node.nodedef == translucent_bsdf_id || closure_node.nodedef == sheen_bsdf_id ||
      closure_node.nodedef == subsurface_bsdf_id)
  {
    if (!core_read_surface_color_input(closure,
                                       id,
                                       "color",
                                       graph,
                                       &closure_node,
                                       emitted_float_shaders,
                                       emitted_color4_shaders,
                                       error_message))
    {
      return false;
    }
  }
  if (closure_node.nodedef == sheen_bsdf_id) {
    if (!core_read_surface_float_input(closure,
                                       id,
                                       "roughness",
                                       graph,
                                       &closure_node,
                                       emitted_float_shaders,
                                       emitted_color4_shaders,
                                       error_message) ||
        !core_read_surface_string_literal_input(closure, id, "mode", &closure_node, error_message))
    {
      return false;
    }
  }
  if (closure_node.nodedef == subsurface_bsdf_id) {
    if (!core_read_surface_color_input(closure,
                                       id,
                                       "radius",
                                       graph,
                                       &closure_node,
                                       emitted_float_shaders,
                                       emitted_color4_shaders,
                                       error_message) ||
        !core_read_surface_float_input(closure,
                                       id,
                                       "anisotropy",
                                       graph,
                                       &closure_node,
                                       emitted_float_shaders,
                                       emitted_color4_shaders,
                                       error_message))
    {
      return false;
    }
  }
  if (closure_node.nodedef == conductor_bsdf_id) {
    if (!core_read_surface_color_input(closure,
                                       id,
                                       "ior",
                                       graph,
                                       &closure_node,
                                       emitted_float_shaders,
                                       emitted_color4_shaders,
                                       error_message) ||
        !core_read_surface_color_input(closure,
                                       id,
                                       "extinction",
                                       graph,
                                       &closure_node,
                                       emitted_float_shaders,
                                       emitted_color4_shaders,
                                       error_message) ||
        !core_read_surface_vector2_literal_input(
            closure, id, "roughness", &closure_node, error_message) ||
        !core_read_surface_float_input(closure,
                                       id,
                                       "thinfilm_thickness",
                                       graph,
                                       &closure_node,
                                       emitted_float_shaders,
                                       emitted_color4_shaders,
                                       error_message) ||
        !core_read_surface_float_input(closure,
                                       id,
                                       "thinfilm_ior",
                                       graph,
                                       &closure_node,
                                       emitted_float_shaders,
                                       emitted_color4_shaders,
                                       error_message) ||
        !core_read_surface_string_literal_input(
            closure, id, "distribution", &closure_node, error_message))
    {
      return false;
    }
  }
  if (closure_node.nodedef == dielectric_bsdf_id) {
    if (!core_read_surface_color_input(closure,
                                       id,
                                       "tint",
                                       graph,
                                       &closure_node,
                                       emitted_float_shaders,
                                       emitted_color4_shaders,
                                       error_message) ||
        !core_read_surface_float_input(closure,
                                       id,
                                       "ior",
                                       graph,
                                       &closure_node,
                                       emitted_float_shaders,
                                       emitted_color4_shaders,
                                       error_message) ||
        !core_read_surface_vector2_literal_input(
            closure, id, "roughness", &closure_node, error_message) ||
        !core_read_surface_float_input(closure,
                                       id,
                                       "thinfilm_thickness",
                                       graph,
                                       &closure_node,
                                       emitted_float_shaders,
                                       emitted_color4_shaders,
                                       error_message) ||
        !core_read_surface_float_input(closure,
                                       id,
                                       "thinfilm_ior",
                                       graph,
                                       &closure_node,
                                       emitted_float_shaders,
                                       emitted_color4_shaders,
                                       error_message) ||
        !core_read_surface_string_literal_input(
            closure, id, "distribution", &closure_node, error_message) ||
        !core_read_surface_string_literal_input(
            closure, id, "scatter_mode", &closure_node, error_message))
    {
      return false;
    }
  }
  if (!core_read_surface_vector3_input(closure, id, "normal", graph, &closure_node, error_message))
  {
    return false;
  }
  if (closure_node.nodedef == conductor_bsdf_id || closure_node.nodedef == dielectric_bsdf_id) {
    if (!core_read_surface_vector3_input(
            closure, id, "tangent", graph, &closure_node, error_message))
    {
      return false;
    }
  }
  for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
    const string name = closure_input.GetBaseName().GetString();
    if (name != "weight" && name != "color" && name != "roughness" && name != "normal" &&
        name != "mode" && name != "radius" && name != "anisotropy" && name != "ior" &&
        name != "extinction" && name != "thinfilm_thickness" && name != "thinfilm_ior" &&
        name != "tangent" && name != "distribution" &&
        !(closure_node.nodedef == dielectric_bsdf_id && name == "tint") &&
        name != "scatter_mode")
    {
      core_set_error(error_message,
                     closure_node.nodedef + " has no direct Cycles equivalent: " + name);
      return false;
    }
  }
  return true;
}

bool read_closure_generalized_schlick(const pxr::UsdShadeShader &closure,
                                      Node &closure_node,
                                      const SurfaceClosureContext &ctx)
{
  Graph *const graph = ctx.graph;
  std::unordered_map<string, string> *const emitted_float_shaders = ctx.emitted_float_shaders;
  std::unordered_map<string, string> *const emitted_color4_shaders = ctx.emitted_color4_shaders;
  string *const error_message = ctx.error_message;
  /* pbrlib generalized_schlick_bsdf. Every input is read as authored;
   * graph.cpp validate() admits only the exact Cycles F82-tint conductor
   * subset (literal color0/color82, color90 = 1, exponent = 5,
   * scatter_mode R, no thin film). */
  const char *id = generalized_schlick_bsdf_id;
  if (!core_read_surface_float_input(closure,
                                     id,
                                     "weight",
                                     graph,
                                     &closure_node,
                                     emitted_float_shaders,
                                     emitted_color4_shaders,
                                     error_message) ||
      !core_read_surface_color_input(closure,
                                     id,
                                     "color0",
                                     graph,
                                     &closure_node,
                                     emitted_float_shaders,
                                     emitted_color4_shaders,
                                     error_message) ||
      !core_read_surface_color_input(closure,
                                     id,
                                     "color82",
                                     graph,
                                     &closure_node,
                                     emitted_float_shaders,
                                     emitted_color4_shaders,
                                     error_message) ||
      !core_read_surface_color_input(closure,
                                     id,
                                     "color90",
                                     graph,
                                     &closure_node,
                                     emitted_float_shaders,
                                     emitted_color4_shaders,
                                     error_message) ||
      !core_read_surface_float_input(closure,
                                     id,
                                     "exponent",
                                     graph,
                                     &closure_node,
                                     emitted_float_shaders,
                                     emitted_color4_shaders,
                                     error_message) ||
      !core_read_surface_vector2_literal_input(
          closure, id, "roughness", &closure_node, error_message) ||
      !core_read_surface_float_input(closure,
                                     id,
                                     "thinfilm_thickness",
                                     graph,
                                     &closure_node,
                                     emitted_float_shaders,
                                     emitted_color4_shaders,
                                     error_message) ||
      !core_read_surface_float_input(closure,
                                     id,
                                     "thinfilm_ior",
                                     graph,
                                     &closure_node,
                                     emitted_float_shaders,
                                     emitted_color4_shaders,
                                     error_message) ||
      !core_read_surface_vector3_input(
          closure, id, "normal", graph, &closure_node, error_message) ||
      !core_read_surface_vector3_input(
          closure, id, "tangent", graph, &closure_node, error_message) ||
      !core_read_surface_string_literal_input(
          closure, id, "distribution", &closure_node, error_message) ||
      !core_read_surface_string_literal_input(
          closure, id, "scatter_mode", &closure_node, error_message))
  {
    return false;
  }
  for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
    const string name = closure_input.GetBaseName().GetString();
    if (name != "weight" && name != "color0" && name != "color82" && name != "color90" &&
        name != "exponent" && name != "roughness" && name != "thinfilm_thickness" &&
        name != "thinfilm_ior" && name != "normal" && name != "tangent" &&
        name != "distribution" && name != "scatter_mode")
    {
      core_set_error(error_message, string(id) + " has no direct Cycles equivalent: " + name);
      return false;
    }
  }
  return true;
}

bool read_closure_chiang_hair(const pxr::UsdShadeShader &closure,
                              Node &closure_node,
                              const SurfaceClosureContext &ctx)
{
  Graph *const graph = ctx.graph;
  std::unordered_map<string, string> *const emitted_float_shaders = ctx.emitted_float_shaders;
  std::unordered_map<string, string> *const emitted_color4_shaders = ctx.emitted_color4_shaders;
  string *const error_message = ctx.error_message;
  /* Cycles' Principled Hair BSDF has no Normal input (its fiber frame comes from
   * the curve tangent), so a connected `normal` has nothing to drive. Refuse it by
   * name here instead of letting it reach lower(). A literal normal stays admitted
   * and unused, as before. */
  if (const pxr::UsdShadeInput normal = closure.GetInput(pxr::TfToken("normal"));
      normal && normal.HasConnectedSource())
  {
    core_set_error(error_message,
                   string(chiang_hair_bsdf_id) +
                       " input 'normal' is connected, but Cycles' Principled Hair BSDF has no "
                       "Normal input");
    return false;
  }
  if (!core_read_chiang_hair_linked_roughness(closure, &closure_node, error_message)) {
    return false;
  }
  if (!core_read_surface_color_input(closure,
                                     chiang_hair_bsdf_id,
                                     "tint_R",
                                     graph,
                                     &closure_node,
                                     emitted_float_shaders,
                                     emitted_color4_shaders,
                                     error_message) ||
      !core_read_surface_color_input(closure,
                                     chiang_hair_bsdf_id,
                                     "tint_TT",
                                     graph,
                                     &closure_node,
                                     emitted_float_shaders,
                                     emitted_color4_shaders,
                                     error_message) ||
      !core_read_surface_color_input(closure,
                                     chiang_hair_bsdf_id,
                                     "tint_TRT",
                                     graph,
                                     &closure_node,
                                     emitted_float_shaders,
                                     emitted_color4_shaders,
                                     error_message) ||
      !core_read_surface_float_input(closure,
                                     chiang_hair_bsdf_id,
                                     "ior",
                                     graph,
                                     &closure_node,
                                     emitted_float_shaders,
                                     emitted_color4_shaders,
                                     error_message) ||
      (!closure_node.vector2_inputs.contains("roughness_R") &&
       (!core_read_surface_vector2_literal_input(
            closure, chiang_hair_bsdf_id, "roughness_R", &closure_node, error_message) ||
        !core_read_surface_vector2_literal_input(
            closure, chiang_hair_bsdf_id, "roughness_TT", &closure_node, error_message) ||
        !core_read_surface_vector2_literal_input(
            closure, chiang_hair_bsdf_id, "roughness_TRT", &closure_node, error_message))) ||
      !core_read_surface_float_input(closure,
                                     chiang_hair_bsdf_id,
                                     "cuticle_angle",
                                     graph,
                                     &closure_node,
                                     emitted_float_shaders,
                                     emitted_color4_shaders,
                                     error_message) ||
      !core_read_surface_vector3_input(closure,
                                       chiang_hair_bsdf_id,
                                       "absorption_coefficient",
                                       graph,
                                       &closure_node,
                                       error_message) ||
      !core_read_surface_vector3_input(
          closure, chiang_hair_bsdf_id, "normal", graph, &closure_node, error_message) ||
      !core_read_surface_vector3_input(closure,
                                       chiang_hair_bsdf_id,
                                       "curve_direction",
                                       graph,
                                       &closure_node,
                                       error_message))
  {
    return false;
  }
  for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
    const string name = closure_input.GetBaseName().GetString();
    if (name != "tint_R" && name != "tint_TT" && name != "tint_TRT" && name != "ior" &&
        name != "roughness_R" && name != "roughness_TT" && name != "roughness_TRT" &&
        name != "cuticle_angle" && name != "absorption_coefficient" && name != "normal" &&
        name != "curve_direction")
    {
      core_set_error(error_message,
                     string(chiang_hair_bsdf_id) + " has no direct Cycles equivalent: " + name);
      return false;
    }
  }
  return true;
}

}  // namespace

void register_closures_leaf_reader_nodedefs(ReaderRegistry &registry)
{
  /* Closure-walker-only registrations: `read` stays null, so the ten typed
   * read_*_output() chains fall through for these ids exactly as before. */
  {
    ReaderHandlers handlers;
    handlers.read_surface_closure = read_closure_diffuse_leaf;
    registry.add(oren_nayar_diffuse_bsdf_id, handlers);
    registry.add(burley_diffuse_bsdf_id, handlers);
  }
  {
    ReaderHandlers handlers;
    handlers.read_surface_closure = read_closure_pbr_leaf;
    for (const char *id : {translucent_bsdf_id,
                           sheen_bsdf_id,
                           subsurface_bsdf_id,
                           conductor_bsdf_id,
                           dielectric_bsdf_id})
    {
      registry.add(id, handlers);
    }
  }
  {
    ReaderHandlers handlers;
    handlers.read_surface_closure = read_closure_generalized_schlick;
    registry.add(generalized_schlick_bsdf_id, handlers);
  }
  {
    ReaderHandlers handlers;
    handlers.read_surface_closure = read_closure_chiang_hair;
    registry.add(chiang_hair_bsdf_id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
