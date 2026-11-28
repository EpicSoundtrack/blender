/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include <algorithm>
#include <cmath>
#include <tuple>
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

/* The directly lowered LAMA leaf closures: the LAMA family migrated with the
 * closure surface as one unit (plan step 13, P12). The walker spine keeps
 * usdshade_reader.cpp's six-id is_lama_leaf_bsdf for its kind gate; this file
 * owns the leaf arm the walker dispatches here. */
constexpr const char *lama_diffuse_id = "ND_lama_diffuse";
constexpr const char *lama_translucent_id = "ND_lama_translucent";
constexpr const char *lama_sss_id = "ND_lama_sss";
constexpr const char *lama_sheen_id = "ND_lama_sheen";
constexpr const char *lama_conductor_id = "ND_lama_conductor";
constexpr const char *lama_iridescence_id = "ND_lama_iridescence";
/* The LAMA conductor's artistic fresnel mode authors an ND_artistic_ior IR
 * node (the same file-scope spelling as the main reader). */
constexpr const char *artistic_ior_id = "ND_artistic_ior";

bool require_lama_default_float_input(const pxr::UsdShadeShader &shader,
                                      const char *nodedef,
                                      const char *input_name,
                                      const float default_value,
                                      string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  if (!input) {
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Float || input.HasConnectedSource()) {
    core_set_error(error_message,
                   string(nodedef) + " input '" + input_name +
                       "' has no direct Cycles equivalent when connected");
    return false;
  }
  float value;
  if (!input.Get(&value) || value != default_value) {
    core_set_error(error_message,
                   string(nodedef) + " input '" + input_name +
                       "' has no direct Cycles equivalent for a non-default value");
    return false;
  }
  return true;
}

bool require_lama_default_integer_input(const pxr::UsdShadeShader &shader,
                                        const char *nodedef,
                                        const char *input_name,
                                        const int default_value,
                                        string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  if (!input) {
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Int || input.HasConnectedSource()) {
    core_set_error(error_message,
                   string(nodedef) + " input '" + input_name +
                       "' must be a literal integer default");
    return false;
  }
  int value;
  if (!input.Get(&value) || value != default_value) {
    core_set_error(error_message,
                   string(nodedef) + " input '" + input_name +
                       "' has no direct Cycles equivalent for a non-default value");
    return false;
  }
  return true;
}

bool read_closure_lama_leaf(const pxr::UsdShadeShader &closure,
                            Node &closure_node,
                            const SurfaceClosureContext &ctx)
{
  Graph *const graph = ctx.graph;
  std::unordered_map<string, string> *const emitted_float_shaders = ctx.emitted_float_shaders;
  std::unordered_map<string, string> *const emitted_color4_shaders = ctx.emitted_color4_shaders;
  string *const error_message = ctx.error_message;
  /* LAMA leaf nodegraphs verified against MaterialX 1.39
   * libraries/bxdf/lama: diffuse -> oren_nayar with roughness^2*0.5
   * (energyCompensation 1 lowered to Cycles' compensated Oren-Nayar closure as a
   * reviewed approximation; 0 only at roughness 0, where both lobes are Lambert);
   * translucent -> translucent_bsdf
   * (roughness/energyCompensation are unused by the real reference graph);
   * sheen -> sheen_bsdf with pow(0.9 * roughness + 0.1, 2); sss ->
   * subsurface_bsdf with radius*sssScale*sssUnitLength. */
  if (closure_node.nodedef == lama_diffuse_id) {
    /* energyCompensation mixes the compensated (fg) and uncompensated (bg)
     * oren_nayar lobes; Cycles' Oren-Nayar closure is the compensated one (see
     * graph.cpp validate()). The literal end points 0 and 1 are admitted (0 only at
     * roughness 0, below); the nodedef default 1 also applies when the value is
     * unauthored. */
    float energy_value = 1.0f;
    const pxr::UsdShadeInput energy = closure.GetInput(pxr::TfToken("energyCompensation"));
    if (energy) {
      if (energy.GetTypeName() != pxr::SdfValueTypeNames->Float || energy.HasConnectedSource()) {
        core_set_error(error_message,
                       string(lama_diffuse_id) +
                           " requires a literal float energyCompensation (0 or 1)");
        return false;
      }
      if (energy.GetAttr().HasAuthoredValue() &&
          (!energy.Get(&energy_value) || !std::isfinite(energy_value) ||
           (energy_value != 0.0f && energy_value != 1.0f)))
      {
        core_set_error(error_message,
                       string(lama_diffuse_id) +
                           " energyCompensation must be 0 or 1: a fractional blend of the "
                           "compensated and uncompensated Oren-Nayar lobes is not admitted");
        return false;
      }
    }
    closure_node.inputs["energyCompensation"] = energy_value;
    const pxr::UsdShadeInput roughness = closure.GetInput(pxr::TfToken("roughness"));
    if (roughness) {
      float roughness_value = 0.0f;
      if (roughness.GetTypeName() != pxr::SdfValueTypeNames->Float ||
          roughness.HasConnectedSource() || !roughness.Get(&roughness_value) ||
          !std::isfinite(roughness_value))
      {
        core_set_error(error_message,
                       string(lama_diffuse_id) +
                           " requires literal finite roughness because its reference graph "
                           "squares the value");
        return false;
      }
      closure_node.inputs["roughness"] = roughness_value;
    }
    /* energyCompensation 0 selects the uncompensated oren_nayar lobe, which
     * Cycles does not have (bsdf_oren_nayar.h always adds the multi-scatter
     * term). Both lobes are Lambert at roughness 0 -- the nodedef default --
     * so 0 is exact there and refused by name everywhere else. */
    const auto roughness_value = closure_node.inputs.find("roughness");
    if (energy_value == 0.0f && roughness_value != closure_node.inputs.end() &&
        roughness_value->second != 0.0f)
    {
      core_set_error(
          error_message,
          string(lama_diffuse_id) +
              " energyCompensation 0 (uncompensated Oren-Nayar) with roughness > 0 has no "
              "Cycles equivalent: Cycles' Oren-Nayar closure is always energy-compensated "
              "(refused, not approximated)");
      return false;
    }
    if (!core_read_surface_color_input(closure,
                                       lama_diffuse_id,
                                       "color",
                                       graph,
                                       &closure_node,
                                       emitted_float_shaders,
                                       emitted_color4_shaders,
                                       error_message) ||
        !core_read_surface_vector3_input(
            closure, lama_diffuse_id, "normal", graph, &closure_node, error_message))
    {
      return false;
    }
    for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
      const string name = closure_input.GetBaseName().GetString();
      if (name != "color" && name != "roughness" && name != "normal" &&
          name != "energyCompensation")
      {
        core_set_error(error_message,
                       string(lama_diffuse_id) + " has no direct Cycles equivalent: " + name);
        return false;
      }
    }
  }
  else if (closure_node.nodedef == lama_translucent_id) {
    if (!core_read_surface_color_input(closure,
                                       lama_translucent_id,
                                       "color",
                                       graph,
                                       &closure_node,
                                       emitted_float_shaders,
                                       emitted_color4_shaders,
                                       error_message) ||
        !core_read_surface_vector3_input(
            closure, lama_translucent_id, "normal", graph, &closure_node, error_message) ||
        !require_lama_default_float_input(
            closure, lama_translucent_id, "roughness", 0.0f, error_message) ||
        !require_lama_default_float_input(
            closure, lama_translucent_id, "energyCompensation", 1.0f, error_message))
    {
      return false;
    }
    for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
      const string name = closure_input.GetBaseName().GetString();
      if (name != "color" && name != "normal" && name != "roughness" &&
          name != "energyCompensation")
      {
        core_set_error(error_message,
                       string(lama_translucent_id) + " has no direct Cycles equivalent: " + name);
        return false;
      }
    }
  }
  else if (closure_node.nodedef == lama_sheen_id) {
    if (!core_read_surface_color_input(closure,
                                       lama_sheen_id,
                                       "color",
                                       graph,
                                       &closure_node,
                                       emitted_float_shaders,
                                       emitted_color4_shaders,
                                       error_message) ||
        !core_read_surface_vector3_input(
            closure, lama_sheen_id, "normal", graph, &closure_node, error_message))
    {
      return false;
    }
    const pxr::UsdShadeInput roughness = closure.GetInput(pxr::TfToken("roughness"));
    if (roughness) {
      float roughness_value = 0.0f;
      if (roughness.GetTypeName() != pxr::SdfValueTypeNames->Float ||
          roughness.HasConnectedSource() || !roughness.Get(&roughness_value) ||
          !std::isfinite(roughness_value))
      {
        core_set_error(error_message,
                       string(lama_sheen_id) +
                           " requires literal finite roughness because its reference graph "
                           "remaps the value");
        return false;
      }
      closure_node.inputs["roughness"] = roughness_value;
    }
    for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
      const string name = closure_input.GetBaseName().GetString();
      if (name != "color" && name != "roughness" && name != "normal") {
        core_set_error(error_message,
                       string(lama_sheen_id) + " has no direct Cycles equivalent: " + name);
        return false;
      }
    }
  }
  else if (closure_node.nodedef == lama_conductor_id) {
    int fresnel_mode = 0;
    const pxr::UsdShadeInput fresnel = closure.GetInput(pxr::TfToken("fresnelMode"));
    if (fresnel) {
      if (fresnel.GetTypeName() != pxr::SdfValueTypeNames->Int || fresnel.HasConnectedSource() ||
          !fresnel.Get(&fresnel_mode) || (fresnel_mode != 0 && fresnel_mode != 1))
      {
        core_set_error(error_message,
                       string(lama_conductor_id) + " requires literal fresnelMode 0 or 1");
        return false;
      }
    }
    /* MaterialX's LAMA nodegraph implements fresnelMode as a switch: Artistic
     * converts reflectivity/edgeColor through ND_artistic_ior, Scientific converts
     * literal vector3 IOR/extinction to the same physical conductor closure. */
    const pxr::UsdShadeInput tint = closure.GetInput(pxr::TfToken("tint"));
    if (tint) {
      pxr::GfVec3f value;
      if (tint.GetTypeName() != pxr::SdfValueTypeNames->Color3f || tint.HasConnectedSource() ||
          !tint.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]) || value[0] < 0.0f || value[1] < 0.0f || value[2] < 0.0f)
      {
        core_set_error(error_message,
                       string(lama_conductor_id) + " requires literal finite nonnegative tint");
        return false;
      }
      closure_node.color3_inputs["tint"] = make_float3(value[0], value[1], value[2]);
    }
    float anisotropy = 0.0f;
    const pxr::UsdShadeInput anisotropy_input = closure.GetInput(pxr::TfToken("anisotropy"));
    if (anisotropy_input &&
        (anisotropy_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
         anisotropy_input.HasConnectedSource() || !anisotropy_input.Get(&anisotropy) ||
         !std::isfinite(anisotropy) || anisotropy < -1.0f || anisotropy > 1.0f))
    {
      core_set_error(error_message,
                     string(lama_conductor_id) + " requires literal anisotropy in [-1, 1]");
      return false;
    }
    float rotation = 0.0f;
    const pxr::UsdShadeInput rotation_input = closure.GetInput(pxr::TfToken("anisotropyRotation"));
    if (rotation_input && (rotation_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
                           rotation_input.HasConnectedSource() ||
                           !rotation_input.Get(&rotation) || !std::isfinite(rotation)))
    {
      core_set_error(error_message,
                     string(lama_conductor_id) + " requires literal finite anisotropyRotation");
      return false;
    }
    if (rotation_input) {
      closure_node.inputs["anisotropyRotation"] = rotation;
    }
    if (!core_read_surface_vector3_input(
            closure, lama_conductor_id, "normal", graph, &closure_node, error_message) ||
        !core_read_surface_vector3_input(closure,
                                         lama_conductor_id,
                                         "anisotropyDirection",
                                         graph,
                                         &closure_node,
                                         error_message))
    {
      return false;
    }
    if (fresnel_mode == 0) {
      Node artistic;
      artistic.name = core_unique_node_name(*graph,
                                            closure_node.name + ".artistic_ior",
                                            closure.GetPath().GetString() + ".artistic_ior");
      artistic.nodedef = artistic_ior_id;
      artistic.outputs["ior"] = Type::Color3;
      artistic.outputs["extinction"] = Type::Color3;
      const auto read_artistic_color =
          [&](const char *source_name, const char *artistic_name, const float3 default_value) {
            const pxr::UsdShadeInput input = closure.GetInput(pxr::TfToken(source_name));
            if (!input) {
              artistic.color3_inputs[artistic_name] = default_value;
              return true;
            }
            if (input.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
              core_set_error(error_message,
                             string(lama_conductor_id) + " input '" + source_name +
                                 "' must be a color3f");
              return false;
            }
            if (input.HasConnectedSource()) {
              Link source;
              std::unordered_set<string> active_color_shaders;
              if (!core_read_color_output(input,
                                          graph,
                                          &source,
                                          &active_color_shaders,
                                          emitted_color4_shaders,
                                          0,
                                          error_message,
                                          emitted_float_shaders))
              {
                return false;
              }
              artistic.links[artistic_name] = source;
              return true;
            }
            pxr::GfVec3f value;
            if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
                !std::isfinite(value[2]))
            {
              core_set_error(error_message,
                             string(lama_conductor_id) + " input '" + source_name +
                                 "' must be a finite color3f");
              return false;
            }
            artistic.color3_inputs[artistic_name] = make_float3(value[0], value[1], value[2]);
            return true;
          };
      if (!read_artistic_color(
              "reflectivity", "reflectivity", make_float3(0.9450f, 0.7772f, 0.3737f)) ||
          !read_artistic_color("edgeColor", "edge_color", make_float3(0.7137f, 0.7373f, 0.4550f)))
      {
        return false;
      }
      closure_node.links["ior"] = {artistic.name, "ior", Type::Color3};
      closure_node.links["extinction"] = {artistic.name, "extinction", Type::Color3};
      graph->nodes.push_back(std::move(artistic));
    }
    else {
      const pxr::UsdShadeInput ior = closure.GetInput(pxr::TfToken("IOR"));
      if (ior) {
        pxr::GfVec3f value;
        if (!core_is_usd_vector3_type(ior.GetTypeName()) || ior.HasConnectedSource() ||
            !ior.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
            !std::isfinite(value[2]))
        {
          core_set_error(error_message,
                         string(lama_conductor_id) + " requires literal finite IOR");
          return false;
        }
        closure_node.color3_inputs["ior"] = make_float3(value[0], value[1], value[2]);
      }
      const pxr::UsdShadeInput extinction = closure.GetInput(pxr::TfToken("extinction"));
      if (extinction) {
        pxr::GfVec3f value;
        if (!core_is_usd_vector3_type(extinction.GetTypeName()) ||
            extinction.HasConnectedSource() || !extinction.Get(&value) ||
            !std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2]))
        {
          core_set_error(error_message,
                         string(lama_conductor_id) + " requires literal finite extinction");
          return false;
        }
        closure_node.color3_inputs["extinction"] = make_float3(value[0], value[1], value[2]);
      }
    }
    const pxr::UsdShadeInput roughness = closure.GetInput(pxr::TfToken("roughness"));
    float roughness_value = 0.1f;
    if (roughness &&
        (roughness.GetTypeName() != pxr::SdfValueTypeNames->Float ||
         roughness.HasConnectedSource() || !roughness.Get(&roughness_value) ||
         !std::isfinite(roughness_value) || roughness_value < 0.0f || roughness_value > 1.0f))
    {
      core_set_error(error_message,
                     string(lama_conductor_id) + " requires literal roughness in [0, 1]");
      return false;
    }
    if (roughness || anisotropy_input) {
      /* IMPL_lama_conductor's ifgreatereq compares value1=anisotropy
       * against value2=0, returning in1=1-r or in2=r. It then clamps
       * r + anisotropy*delta, squares both axes, and floors alpha at 1e-6. */
      const float delta = anisotropy >= 0.0f ? 1.0f - roughness_value : roughness_value;
      const float bitangent = std::clamp(roughness_value + anisotropy * delta, 0.0f, 1.0f);
      closure_node.vector2_inputs["roughness"] = make_float2(
          max(roughness_value * roughness_value, 1.0e-6f), max(bitangent * bitangent, 1.0e-6f));
    }
    for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
      const string name = closure_input.GetBaseName().GetString();
      if (name != "tint" && name != "fresnelMode" && name != "IOR" && name != "extinction" &&
          name != "reflectivity" && name != "edgeColor" && name != "roughness" &&
          name != "normal" && name != "anisotropy" && name != "anisotropyDirection" &&
          name != "anisotropyRotation")
      {
        core_set_error(error_message,
                       string(lama_conductor_id) + " has no direct Cycles equivalent: " + name);
        return false;
      }
    }
  }
  else if (closure_node.nodedef == lama_iridescence_id) {
    float anisotropy = 0.0f;
    const pxr::UsdShadeInput anisotropy_input = closure.GetInput(pxr::TfToken("anisotropy"));
    if (anisotropy_input &&
        (anisotropy_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
         anisotropy_input.HasConnectedSource() || !anisotropy_input.Get(&anisotropy) ||
         !std::isfinite(anisotropy) || anisotropy < -1.0f || anisotropy > 1.0f))
    {
      core_set_error(error_message,
                     string(lama_iridescence_id) + " requires literal anisotropy in [-1, 1]");
      return false;
    }
    float rotation = 0.0f;
    const pxr::UsdShadeInput rotation_input = closure.GetInput(pxr::TfToken("anisotropyRotation"));
    if (rotation_input && (rotation_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
                           rotation_input.HasConnectedSource() ||
                           !rotation_input.Get(&rotation) || !std::isfinite(rotation)))
    {
      core_set_error(error_message,
                     string(lama_iridescence_id) + " requires literal finite anisotropyRotation");
      return false;
    }
    if (rotation_input) {
      closure_node.inputs["anisotropyRotation"] = rotation;
    }
    if (!core_read_surface_vector3_input(closure,
                                         lama_iridescence_id,
                                         "anisotropyDirection",
                                         graph,
                                         &closure_node,
                                         error_message))
    {
      return false;
    }
    float roughness_value = 0.01f;
    const pxr::UsdShadeInput roughness = closure.GetInput(pxr::TfToken("roughness"));
    if (roughness && (roughness.GetTypeName() != pxr::SdfValueTypeNames->Float ||
                      roughness.HasConnectedSource() || !roughness.Get(&roughness_value) ||
                      !std::isfinite(roughness_value)))
    {
      core_set_error(error_message,
                     string(lama_iridescence_id) + " requires literal finite roughness");
      return false;
    }
    if (roughness || anisotropy_input) {
      /* The frozen Lama conditional compares anisotropy >= 0 and
       * selects 1-r or r, respectively; in1/in2 are its result ports.
       * Clamp the bitangent, square both axes, then floor alpha. */
      const float delta = anisotropy >= 0.0f ? 1.0f - roughness_value : roughness_value;
      const float bitangent = std::clamp(roughness_value + anisotropy * delta, 0.0f, 1.0f);
      closure_node.vector2_inputs["roughness"] = make_float2(
          max(roughness_value * roughness_value, 1.0e-6f), max(bitangent * bitangent, 1.0e-6f));
    }
    float relative = 0.5f;
    float min_thickness = 400.0f;
    float max_thickness = 800.0f;
    /* Connected film controls. IMPL_lama_iridescence computes
     * thinfilm_thickness = mix(bg=minFilmThickness, fg=maxFilmThickness,
     * mix=relativeFilmThickness) and passes filmIOR straight to the
     * dielectric's thinfilm_ior; a connected operand lowers that ND_mix_float
     * per pixel (Principled thin-film sockets are linkable). */
    Node thickness_mix;
    thickness_mix.nodedef = "ND_mix_float";
    bool thickness_linked = false;
    for (const auto [name, destination, port] :
         {std::tuple{"relativeFilmThickness", &relative, "mix"},
          std::tuple{"minFilmThickness", &min_thickness, "bg"},
          std::tuple{"maxFilmThickness", &max_thickness, "fg"}})
    {
      const pxr::UsdShadeInput input = closure.GetInput(pxr::TfToken(name));
      if (input && input.GetTypeName() == pxr::SdfValueTypeNames->Float &&
          input.HasConnectedSource())
      {
        Node carrier;
        if (!core_read_surface_float_input(closure,
                                           lama_iridescence_id,
                                           name,
                                           graph,
                                           &carrier,
                                           emitted_float_shaders,
                                           emitted_color4_shaders,
                                           error_message))
        {
          return false;
        }
        const auto carrier_link = carrier.links.find(name);
        if (carrier_link == carrier.links.end()) {
          /* Unreachable: a connected input that read successfully recorded
           * its link (the original unguarded map read would have thrown). */
          return false;
        }
        thickness_mix.links[port] = carrier_link->second;
        thickness_linked = true;
        continue;
      }
      if (input &&
          (input.GetTypeName() != pxr::SdfValueTypeNames->Float || input.HasConnectedSource() ||
           !input.Get(destination) || !std::isfinite(*destination)))
      {
        core_set_error(error_message,
                       string(lama_iridescence_id) + " requires literal finite " + name);
        return false;
      }
      thickness_mix.inputs[port] = *destination;
    }
    if (thickness_linked) {
      thickness_mix.name = core_unique_node_name(
          *graph,
          closure.GetPrim().GetName().GetString() + ".thinfilm_thickness",
          closure.GetPath().GetString() + ".thinfilm_thickness");
      thickness_mix.outputs["out"] = Type::Float;
      closure_node.links["thinfilm_thickness"] = {thickness_mix.name, "out", Type::Float};
      graph->nodes.push_back(std::move(thickness_mix));
    }
    else {
      closure_node.inputs["thinfilm_thickness"] = min_thickness +
                                                  (max_thickness - min_thickness) * relative;
    }
    const pxr::UsdShadeInput film_ior = closure.GetInput(pxr::TfToken("filmIOR"));
    if (film_ior && film_ior.GetTypeName() == pxr::SdfValueTypeNames->Float &&
        film_ior.HasConnectedSource())
    {
      Node carrier;
      if (!core_read_surface_float_input(closure,
                                         lama_iridescence_id,
                                         "filmIOR",
                                         graph,
                                         &carrier,
                                         emitted_float_shaders,
                                         emitted_color4_shaders,
                                         error_message))
      {
        return false;
      }
      const auto carrier_link = carrier.links.find("filmIOR");
      if (carrier_link == carrier.links.end()) {
        /* Unreachable, as for the thickness carriers above. */
        return false;
      }
      closure_node.links["thinfilm_ior"] = carrier_link->second;
    }
    else if (film_ior) {
      float value = 0.0f;
      if (film_ior.GetTypeName() != pxr::SdfValueTypeNames->Float ||
          film_ior.HasConnectedSource() || !film_ior.Get(&value) || !std::isfinite(value))
      {
        core_set_error(error_message,
                       string(lama_iridescence_id) + " requires literal finite filmIOR");
        return false;
      }
      closure_node.inputs["thinfilm_ior"] = value;
    }
    for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
      const string name = closure_input.GetBaseName().GetString();
      if (name != "roughness" && name != "anisotropy" && name != "anisotropyDirection" &&
          name != "anisotropyRotation" && name != "relativeFilmThickness" &&
          name != "minFilmThickness" && name != "maxFilmThickness" && name != "filmIOR")
      {
        core_set_error(error_message,
                       string(lama_iridescence_id) + " has no direct Cycles equivalent: " + name);
        return false;
      }
    }
  }
  else if (closure_node.nodedef == lama_sss_id) {
    const pxr::UsdShadeInput radius_input = closure.GetInput(pxr::TfToken("sssRadius"));
    if (radius_input) {
      pxr::GfVec3f value;
      if (radius_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
          radius_input.HasConnectedSource() || !radius_input.Get(&value) ||
          !std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2]))
      {
        core_set_error(error_message,
                       string(lama_sss_id) +
                           " requires literal finite sssRadius because its reference graph "
                           "scales the radius");
        return false;
      }
      closure_node.color3_inputs["sssRadius"] = make_float3(value[0], value[1], value[2]);
    }
    for (const char *scaled_input : {"sssScale", "sssUnitLength"}) {
      const pxr::UsdShadeInput input = closure.GetInput(pxr::TfToken(scaled_input));
      if (input) {
        float value = 0.0f;
        if (input.GetTypeName() != pxr::SdfValueTypeNames->Float || input.HasConnectedSource() ||
            !input.Get(&value) || !std::isfinite(value))
        {
          core_set_error(error_message,
                         string(lama_sss_id) + " requires literal finite " + scaled_input +
                             " because its reference graph scales the radius");
          return false;
        }
        closure_node.inputs[scaled_input] = value;
      }
    }
    if (!core_read_surface_color_input(closure,
                                       lama_sss_id,
                                       "color",
                                       graph,
                                       &closure_node,
                                       emitted_float_shaders,
                                       emitted_color4_shaders,
                                       error_message) ||
        !core_read_surface_float_input(closure,
                                       lama_sss_id,
                                       "sssAnisotropy",
                                       graph,
                                       &closure_node,
                                       emitted_float_shaders,
                                       emitted_color4_shaders,
                                       error_message) ||
        !core_read_surface_vector3_input(
            closure, lama_sss_id, "normal", graph, &closure_node, error_message) ||
        !require_lama_default_integer_input(closure, lama_sss_id, "sssMode", 0, error_message) ||
        !require_lama_default_float_input(closure, lama_sss_id, "sssIOR", 1.0f, error_message) ||
        !require_lama_default_float_input(closure, lama_sss_id, "sssBleed", 0.0f, error_message) ||
        !require_lama_default_float_input(
            closure, lama_sss_id, "sssFollowTopology", 0.0f, error_message) ||
        !require_lama_default_integer_input(
            closure, lama_sss_id, "sssContinuationRays", 0, error_message) ||
        !require_lama_default_integer_input(closure, lama_sss_id, "mode", 0, error_message) ||
        !require_lama_default_integer_input(
            closure, lama_sss_id, "albedoInversionMethod", 0, error_message))
    {
      return false;
    }
    const pxr::UsdShadeInput subset = closure.GetInput(pxr::TfToken("sssSubset"));
    if (subset) {
      /* The add-on transport declares the uniform string without a value
       * ("uniform string inputs:sssSubset"); an unvalued input IS the nodedef
       * default "", not a non-default value. */
      string value;
      if (subset.GetTypeName() != pxr::SdfValueTypeNames->String || subset.HasConnectedSource() ||
          (subset.GetAttr().HasAuthoredValue() && (!subset.Get(&value) || !value.empty())))
      {
        core_set_error(
            error_message,
            string(lama_sss_id) +
                " input 'sssSubset' has no direct Cycles equivalent for a non-default value");
        return false;
      }
    }
    for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
      const string name = closure_input.GetBaseName().GetString();
      if (name != "color" && name != "normal" && name != "sssRadius" && name != "sssScale" &&
          name != "sssUnitLength" && name != "sssAnisotropy" && name != "sssMode" &&
          name != "sssIOR" && name != "sssBleed" && name != "sssFollowTopology" &&
          name != "sssSubset" && name != "sssContinuationRays" && name != "mode" &&
          name != "albedoInversionMethod")
      {
        core_set_error(error_message,
                       string(lama_sss_id) + " has no direct Cycles equivalent: " + name);
        return false;
      }
    }
  }
  return true;
}

}  // namespace

void register_closures_lama_reader_nodedefs(ReaderRegistry &registry)
{
  /* Closure-walker-only registrations: `read` stays null, so the ten typed
   * read_*_output() chains fall through for these ids exactly as before. */
  ReaderHandlers handlers;
  handlers.read_surface_closure = read_closure_lama_leaf;
  for (const char *id : {lama_diffuse_id,
                         lama_translucent_id,
                         lama_sss_id,
                         lama_sheen_id,
                         lama_conductor_id,
                         lama_iridescence_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
