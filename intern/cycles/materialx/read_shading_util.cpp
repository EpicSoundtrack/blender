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

/* MaterialX shading-utility readers (see lower_shading_util.cpp for the
 * family's lowering): the NPR facingratio and gooch_shade graphs, the pbrlib
 * blackbody and artistic_ior parameterizations, the roughness_anisotropy /
 * glossiness_anisotropy / roughness_dual roughness encoders, and the
 * chiang/deon hair parameterization helpers. The multi-output ids
 * (artistic_ior, the hair helpers) also stay declared in usdshade_reader.cpp:
 * its shared is_multi_output_source_nodedef() gate names them for prims of
 * any nodedef. */
constexpr const char *facingratio_float_id = "ND_facingratio_float";
constexpr const char *gooch_shade_id = "ND_gooch_shade";
constexpr const char *blackbody_id = "ND_blackbody";
constexpr const char *roughness_anisotropy_id = "ND_roughness_anisotropy";
constexpr const char *glossiness_anisotropy_id = "ND_glossiness_anisotropy";
constexpr const char *roughness_dual_id = "ND_roughness_dual";
constexpr const char *chiang_hair_absorption_from_color_id =
    "ND_chiang_hair_absorption_from_color";
constexpr const char *chiang_hair_roughness_id = "ND_chiang_hair_roughness";
constexpr const char *artistic_ior_id = "ND_artistic_ior";
constexpr const char *deon_hair_absorption_from_melanin_id =
    "ND_deon_hair_absorption_from_melanin";

/* Synthesized-id constants: facingratio's defaultgeomprop expansion authors
 * nodes of these NodeDefs into the IR graph. */
constexpr const char *viewdirection_vector3_id = "ND_viewdirection_vector3";
constexpr const char *normal_vector3_id = "ND_normal_vector3";

/* --- Color3 chain (verbatim from read_color_output()'s branches; each was
 * self-contained: it builds and appends its own node). --- */

bool read_color3_artistic_ior_shader(const pxr::UsdShadeShader &source_shader,
                                     const string & /*nodedef*/,
                                     const string &shader_path,
                                     const ReadContext &ctx,
                                     Link *result)
{
  Graph *graph = ctx.graph;
  const string &source_output = *ctx.source_output;
  if (source_output != "ior" && source_output != "extinction") {
    core_set_error(ctx.error_message, "ND_artistic_ior requires output 'ior' or 'extinction'");
    return false;
  }
  for (const char *output_name : {"ior", "extinction"}) {
    const pxr::UsdShadeOutput output = source_shader.GetOutput(pxr::TfToken(output_name));
    if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
      core_set_error(ctx.error_message,
                     "ND_artistic_ior requires color3 outputs 'ior' and 'extinction'");
      return false;
    }
  }
  Node artistic;
  artistic.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  artistic.nodedef = artistic_ior_id;
  for (const char *input_name : {"reflectivity", "edge_color"}) {
    const pxr::UsdShadeInput color_input = source_shader.GetInput(pxr::TfToken(input_name));
    if (!color_input || color_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
      core_set_error(ctx.error_message,
                     "ND_artistic_ior requires color3 input '" + string(input_name) + "'");
      return false;
    }
    if (color_input.HasConnectedSource()) {
      Link link;
      std::unordered_set<string> active_color_shaders;
      if (!core_read_color_output(color_input,
                                  graph,
                                  &link,
                                  &active_color_shaders,
                                  ctx.emitted_color4_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message,
                                  ctx.color_float_emitted_shaders))
      {
        return false;
      }
      artistic.links[input_name] = link;
    }
    else {
      pxr::GfVec3f value;
      if (!color_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]))
      {
        core_set_error(ctx.error_message,
                       "ND_artistic_ior requires literal finite color3 input '" +
                           string(input_name) + "'");
        return false;
      }
      artistic.color3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
    }
  }
  artistic.outputs["ior"] = Type::Color3;
  artistic.outputs["extinction"] = Type::Color3;
  *result = {artistic.name, source_output, Type::Color3};
  graph->nodes.push_back(std::move(artistic));
  return true;
}

bool read_color3_blackbody_shader(const pxr::UsdShadeShader &source_shader,
                                  const string &nodedef,
                                  const string &shader_path,
                                  const ReadContext &ctx,
                                  Link *result)
{
  Graph *graph = ctx.graph;
  /* See blackbody_id's declaration comment in lower_shading_util.cpp for the
   * real nodedef and native Cycles node citation. */
  Node blackbody;
  blackbody.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  blackbody.nodedef = blackbody_id;
  std::unordered_map<string, string> local_emitted_float_shaders;
  if (!core_read_float_operand(source_shader,
                               nodedef,
                               "temperature",
                               graph,
                               &blackbody,
                               ctx.active_shaders,
                               ctx.color_float_emitted_shaders ? ctx.color_float_emitted_shaders :
                                                                 &local_emitted_float_shaders,
                               ctx.emitted_color4_shaders,
                               ctx.depth + 1,
                               ctx.error_message))
  {
    return false;
  }
  blackbody.outputs["out"] = Type::Color3;
  *result = {blackbody.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(blackbody));
  return true;
}

bool read_color3_gooch_shade_shader(const pxr::UsdShadeShader &source_shader,
                                    const string &nodedef,
                                    const string &shader_path,
                                    const ReadContext &ctx,
                                    Link *result)
{
  Graph *graph = ctx.graph;
  for (const pxr::UsdShadeInput &shader_input : source_shader.GetInputs()) {
    const string name = shader_input.GetBaseName().GetString();
    if (name != "warm_color" && name != "cool_color" && name != "specular_intensity" &&
        name != "shininess" && name != "light_direction")
    {
      core_set_error(ctx.error_message, nodedef + " has no supported Cycles control: " + name);
      return false;
    }
  }
  const pxr::UsdShadeOutput output = source_shader.GetOutput(pxr::TfToken("out"));
  if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
    core_set_error(ctx.error_message, nodedef + " requires Color3f output 'out'");
    return false;
  }

  Node gooch;
  gooch.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  gooch.nodedef = gooch_shade_id;
  gooch.color3_inputs["warm_color"] = make_float3(0.8f, 0.8f, 0.7f);
  gooch.color3_inputs["cool_color"] = make_float3(0.3f, 0.3f, 0.8f);
  gooch.inputs["specular_intensity"] = 1.0f;
  gooch.inputs["shininess"] = 64.0f;
  gooch.vector3_inputs["light_direction"] = make_float3(1.0f, -0.5f, -0.5f);

  std::unordered_map<string, string> local_float_shaders;
  auto *float_shaders = ctx.color_float_emitted_shaders ? ctx.color_float_emitted_shaders :
                                                          &local_float_shaders;
  for (const char *name :
       {"warm_color", "cool_color", "specular_intensity", "shininess", "light_direction"})
  {
    const auto input = source_shader.GetInput(pxr::TfToken(name));
    if (!input)
      continue;  // Exact existing SDK defaults remain in the literal maps.
    const string port(name);
    const bool color = port == "warm_color" || port == "cool_color";
    const bool vector = port == "light_direction";
    const auto expected = color  ? pxr::SdfValueTypeNames->Color3f :
                          vector ? pxr::SdfValueTypeNames->Float3 :
                                   pxr::SdfValueTypeNames->Float;
    const size_t count = core_composed_connection_count(input.GetAttr());
    if ((vector ? !core_is_usd_vector3_type(input.GetTypeName()) :
                  input.GetTypeName() != expected) ||
        count > 1 ||
        (count != 0 &&
         (!input.HasConnectedSource() || input.GetAttr().GetNumTimeSamples() != 0)))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires one resolved correctly typed input '" + name + "'");
      return false;
    }
    if (count != 0) {
      // USD resolves container interfaces and genuine named shader outputs.
      // Do not impose an invented output named "out" over the typed resolvers.
      const auto values = input.GetValueProducingAttributes();
      if (values.size() != 1 || values[0].GetNumTimeSamples() != 0) {
        core_set_error(ctx.error_message,
                       nodedef + " requires one static typed producer endpoint");
        return false;
      }
      const pxr::UsdShadeShader producer(values[0].GetPrim());
      if (producer) {
        if (producer.GetIdAttr().GetNumTimeSamples() != 0) {
          core_set_error(ctx.error_message, nodedef + " requires a static producer ID");
          return false;
        }
        for (const auto &parameter : producer.GetInputs())
          if (parameter.GetAttr().GetNumTimeSamples() != 0) {
            core_set_error(ctx.error_message,
                           nodedef + " producer parameters do not support time samples");
            return false;
          }
      }
      Link link;
      const bool ok = color ?
                          core_read_color_output(input,
                                                 graph,
                                                 &link,
                                                 ctx.active_shaders,
                                                 ctx.emitted_color4_shaders,
                                                 ctx.depth + 1,
                                                 ctx.error_message,
                                                 float_shaders) :
                      vector ?
                          core_read_vector3_output(input,
                                                   graph,
                                                   &link,
                                                   ctx.active_shaders,
                                                   ctx.depth + 1,
                                                   ctx.error_message) :
                          core_read_float_output(input,
                                                 graph,
                                                 &link,
                                                 ctx.active_shaders,
                                                 float_shaders,
                                                 ctx.emitted_color4_shaders,
                                                 ctx.depth + 1,
                                                 ctx.error_message);
      if (!ok)
        return false;
      gooch.links[name] = link;
      if (color)
        gooch.color3_inputs.erase(name);
      else if (vector)
        gooch.vector3_inputs.erase(name);
      else
        gooch.inputs.erase(name);
    }
    else if (color || vector) {
      pxr::GfVec3f value;
      if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires finite literal input '" + name + "'");
        return false;
      }
      if (color)
        gooch.color3_inputs[name] = make_float3(value[0], value[1], value[2]);
      else
        gooch.vector3_inputs[name] = make_float3(value[0], value[1], value[2]);
    }
    else {
      float value;
      if (!input.Get(&value) || !std::isfinite(value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires finite literal input '" + name + "'");
        return false;
      }
      gooch.inputs[name] = value;
    }
  }
  gooch.outputs["out"] = Type::Color3;
  *result = {gooch.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(gooch));
  return true;
}

/* --- Vector2 chain (node preamble above the hook, shared commit tail; the
 * selected-output name rides ReadContext::source_output, wired at the
 * vector2 hook for this family). --- */

bool read_vector2_chiang_hair_roughness_shader(const pxr::UsdShadeShader &source,
                                               const string &nodedef,
                                               const string &path,
                                               const ReadContext &ctx,
                                               Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), path);
  node.nodedef = nodedef;
  const string &source_output = *ctx.source_output;
  if (source_output != "roughness_R" && source_output != "roughness_TT" &&
      source_output != "roughness_TRT")
  {
    core_set_error(ctx.error_message,
                   string(chiang_hair_roughness_id) +
                       " requires roughness_R, roughness_TT, or roughness_TRT output");
    return false;
  }
  if (!core_shader_has_exact_signature(source,
                                       {"longitudinal", "azimuthal", "scale_TT", "scale_TRT"},
                                       {"roughness_R", "roughness_TT", "roughness_TRT"},
                                       ctx.error_message))
  {
    return false;
  }
  for (const char *name : {"longitudinal", "azimuthal", "scale_TT", "scale_TRT"}) {
    const pxr::UsdShadeInput scalar = source.GetInput(pxr::TfToken(name));
    if (!scalar || scalar.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(ctx.error_message,
                     string(chiang_hair_roughness_id) + " requires float input '" + name + "'");
      return false;
    }
    if (scalar.HasConnectedSource()) {
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      Link link;
      if (!core_read_float_output(scalar,
                                  graph,
                                  &link,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
      {
        return false;
      }
      node.links[name] = link;
    }
    else if (!scalar.Get(&node.inputs[name]) || !std::isfinite(node.inputs[name])) {
      core_set_error(ctx.error_message,
                     string(chiang_hair_roughness_id) +
                         " requires literal finite or connected float input '" + name + "'");
      return false;
    }
  }
  node.outputs.clear();
  node.outputs["roughness_R"] = Type::Vector2;
  node.outputs["roughness_TT"] = Type::Vector2;
  node.outputs["roughness_TRT"] = Type::Vector2;
  *result = {node.name, source_output, Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_vector2_roughness_anisotropy_shader(const pxr::UsdShadeShader &source,
                                              const string &nodedef,
                                              const string &path,
                                              const ReadContext &ctx,
                                              Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  /* See roughness_anisotropy_id's declaration comment in
   * lower_shading_util.cpp for the real nodedef/reference-implementation
   * citation. */
  const char *first_name = nodedef == glossiness_anisotropy_id ? "glossiness" : "roughness";
  for (const char *name : {first_name, "anisotropy"}) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(name));
    if (!value_input || value_input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(ctx.error_message,
                     nodedef + " requires float input '" + string(name) + "'");
      return false;
    }
    if (value_input.HasConnectedSource()) {
      Link link;
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      if (!core_read_float_output(value_input,
                                  graph,
                                  &link,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
      {
        return false;
      }
      node.links[name] = link;
    }
    else {
      float value;
      if (!value_input.Get(&value) || !std::isfinite(value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite or connected float input '" +
                           string(name) + "'");
        return false;
      }
      node.inputs[name] = value;
    }
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_vector2_roughness_dual_shader(const pxr::UsdShadeShader &source,
                                        const string &nodedef,
                                        const string &path,
                                        const ReadContext &ctx,
                                        Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  /* See roughness_dual_id's declaration comment in lower_shading_util.cpp for
   * the real nodedef/reference-implementation citation. */
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("roughness"));
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
    core_set_error(ctx.error_message, "ND_roughness_dual requires vector2 input 'roughness'");
    return false;
  }
  if (input.HasConnectedSource()) {
    Link link;
    if (!core_read_vector2_output(
            input, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
    {
      return false;
    }
    node.links["roughness"] = link;
  }
  else {
    pxr::GfVec2f value;
    if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
      core_set_error(
          ctx.error_message,
          "ND_roughness_dual requires literal finite or connected vector2 input 'roughness'");
      return false;
    }
    node.vector2_inputs["roughness"] = make_float2(value[0], value[1]);
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Float chain (a member of the chain's recorded else-if section: the
 * handler reproduces the section's node preamble and its shared memoizing
 * tail). --- */

bool read_float_facingratio_shader(const pxr::UsdShadeShader &source,
                                   const string &nodedef,
                                   const string &shader_path,
                                   const ReadContext &ctx,
                                   Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
  if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Float ||
      source.GetOutputs().size() != 1)
  {
    core_set_error(ctx.error_message,
                   "ND_facingratio_float requires exactly one float output 'out'");
    return false;
  }
  for (const pxr::UsdShadeInput &facing_input : source.GetInputs()) {
    const string name = facing_input.GetBaseName().GetString();
    if (name != "viewdirection" && name != "normal" && name != "faceforward" && name != "invert")
    {
      core_set_error(ctx.error_message, nodedef + " has unsupported input '" + name + "'");
      return false;
    }
  }
  for (const char *input_name : {"viewdirection", "normal"}) {
    const pxr::UsdShadeInput vector_input = source.GetInput(pxr::TfToken(input_name));
    if (vector_input && !core_is_usd_vector3_type(vector_input.GetTypeName())) {
      core_set_error(ctx.error_message,
                     nodedef + " requires vector3 input '" + input_name + "'");
      return false;
    }
    if (!vector_input || (!vector_input.HasConnectedSource() &&
                          core_composed_connection_count(vector_input.GetAttr()) == 0 &&
                          !vector_input.GetAttr().HasAuthoredValueOpinion()))
    {
      /* nprlib_defs.mtlx: defaultgeomprop Vworld / Nworld. */
      const bool view = string(input_name) == "viewdirection";
      Node geometric;
      geometric.name = core_unique_node_name(*graph,
                                             node.name + (view ? "__Vworld" : "__Nworld"),
                                             shader_path + (view ? "/Vworld" : "/Nworld"));
      geometric.nodedef = view ? viewdirection_vector3_id : normal_vector3_id;
      geometric.string_inputs["space"] = "world";
      geometric.outputs["out"] = Type::Vector3;
      node.links[input_name] = {geometric.name, "out", Type::Vector3};
      graph->nodes.push_back(std::move(geometric));
      continue;
    }
    if (vector_input.HasConnectedSource()) {
      Link vector_link;
      std::unordered_set<string> active_vector3_shaders;
      if (!core_read_vector3_output(vector_input,
                                    graph,
                                    &vector_link,
                                    &active_vector3_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
      {
        return false;
      }
      node.links[input_name] = vector_link;
    }
    else {
      pxr::GfVec3f value;
      if (!vector_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite vector3 input '" + input_name + "'");
        return false;
      }
      node.vector3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
    }
  }
  for (const char *input_name : {"faceforward", "invert"}) {
    const pxr::UsdShadeInput bool_input = source.GetInput(pxr::TfToken(input_name));
    bool value = string(input_name) == "faceforward";
    if (bool_input && bool_input.GetTypeName() == pxr::SdfValueTypeNames->Bool &&
        bool_input.HasConnectedSource())
    {
      /* Connected boolean: exact 0/1 select in lower(). */
      std::unordered_set<string> active_boolean_shaders;
      std::unordered_map<string, string> emitted_boolean_shaders;
      Link link;
      if (!core_read_boolean_output(bool_input,
                                    graph,
                                    &link,
                                    &active_boolean_shaders,
                                    &emitted_boolean_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
      {
        return false;
      }
      node.links[input_name] = link;
      continue;
    }
    if (bool_input && !(bool_input.GetTypeName() == pxr::SdfValueTypeNames->Bool &&
                        !bool_input.GetAttr().HasAuthoredValueOpinion() &&
                        core_composed_connection_count(bool_input.GetAttr()) == 0))
    {
      if (bool_input.GetTypeName() != pxr::SdfValueTypeNames->Bool ||
          bool_input.HasConnectedSource() || !bool_input.Get(&value))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal boolean input '" + input_name + "'");
        return false;
      }
    }
    node.int_inputs[input_name] = value ? 1 : 0;
  }
  /* The recorded section's shared tail. */
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Vector3 chain (node preamble above the hook; these multi-output arms
 * commit under the "absorption" output name, the behavior the chain's shared
 * tail used to select for them). --- */

bool read_vector3_chiang_hair_absorption_shader(const pxr::UsdShadeShader &source,
                                                const string &nodedef,
                                                const string &path,
                                                const ReadContext &ctx,
                                                Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), path);
  node.nodedef = nodedef;
  node.outputs["absorption"] = Type::Vector3;
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("absorption"));
  /* float3 or vector3f, as for ND_deon_hair_absorption_from_melanin. */
  if (!output || !core_is_usd_vector3_type(output.GetTypeName())) {
    core_set_error(ctx.error_message,
                   "ND_chiang_hair_absorption_from_color requires vector3 output 'absorption'");
    return false;
  }
  const pxr::UsdShadeInput color = source.GetInput(pxr::TfToken("color"));
  if (!color || color.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
    core_set_error(ctx.error_message,
                   "ND_chiang_hair_absorption_from_color requires color3 input 'color'");
    return false;
  }
  if (color.HasConnectedSource()) {
    Link link;
    std::unordered_set<string> active_color_shaders;
    if (!core_read_color_output(
            color, graph, &link, &active_color_shaders, ctx.depth + 1, ctx.error_message))
    {
      return false;
    }
    node.links["color"] = link;
  }
  else {
    pxr::GfVec3f value;
    if (!color.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      core_set_error(
          ctx.error_message,
          "ND_chiang_hair_absorption_from_color requires literal finite color3 input 'color'");
      return false;
    }
    node.color3_inputs["color"] = make_float3(value[0], value[1], value[2]);
  }
  const pxr::UsdShadeInput roughness = source.GetInput(pxr::TfToken("azimuthal_roughness"));
  if (!roughness || roughness.GetTypeName() != pxr::SdfValueTypeNames->Float) {
    core_set_error(
        ctx.error_message,
        "ND_chiang_hair_absorption_from_color requires float input 'azimuthal_roughness'");
    return false;
  }
  if (roughness.HasConnectedSource()) {
    Link link;
    std::unordered_set<string> active_float_shaders;
    std::unordered_map<string, string> emitted_float_shaders;
    if (!core_read_float_output(roughness,
                                graph,
                                &link,
                                &active_float_shaders,
                                &emitted_float_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
    {
      return false;
    }
    node.links["azimuthal_roughness"] = link;
  }
  else if (!roughness.Get(&node.inputs["azimuthal_roughness"]) ||
           !std::isfinite(node.inputs["azimuthal_roughness"]))
  {
    core_set_error(ctx.error_message,
                   "ND_chiang_hair_absorption_from_color requires literal finite float input "
                   "'azimuthal_roughness'");
    return false;
  }
  *result = {node.name, "absorption", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_vector3_deon_hair_absorption_shader(const pxr::UsdShadeShader &source,
                                              const string &nodedef,
                                              const string &path,
                                              const ReadContext &ctx,
                                              Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), path);
  node.nodedef = nodedef;
  node.outputs["absorption"] = Type::Vector3;
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("absorption"));
  if (!output || (output.GetTypeName() != pxr::SdfValueTypeNames->Float3 &&
                  output.GetTypeName() != pxr::SdfValueTypeNames->Vector3f))
  {
    core_set_error(ctx.error_message,
                   "ND_deon_hair_absorption_from_melanin requires vector3 output 'absorption'");
    return false;
  }
  for (const char *input_name : {"melanin_concentration", "melanin_redness"}) {
    const pxr::UsdShadeInput float_input = source.GetInput(pxr::TfToken(input_name));
    if (!float_input || float_input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(ctx.error_message,
                     "ND_deon_hair_absorption_from_melanin requires float input '" +
                         string(input_name) + "'");
      return false;
    }
    if (float_input.HasConnectedSource()) {
      Link link;
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      if (!core_read_float_output(float_input,
                                  graph,
                                  &link,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
      {
        return false;
      }
      node.links[input_name] = link;
    }
    else if (!float_input.Get(&node.inputs[input_name]) ||
             !std::isfinite(node.inputs[input_name]))
    {
      core_set_error(ctx.error_message,
                     "ND_deon_hair_absorption_from_melanin requires literal finite float input '" +
                         string(input_name) + "'");
      return false;
    }
  }
  for (const char *input_name : {"eumelanin_color", "pheomelanin_color"}) {
    const pxr::UsdShadeInput color_input = source.GetInput(pxr::TfToken(input_name));
    if (!color_input || color_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
      core_set_error(ctx.error_message,
                     "ND_deon_hair_absorption_from_melanin requires color3 input '" +
                         string(input_name) + "'");
      return false;
    }
    if (color_input.HasConnectedSource()) {
      Link link;
      std::unordered_set<string> active_color_shaders;
      if (!core_read_color_output(
              color_input, graph, &link, &active_color_shaders, ctx.depth + 1, ctx.error_message))
      {
        return false;
      }
      node.links[input_name] = link;
    }
    else {
      pxr::GfVec3f value;
      if (!color_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]))
      {
        core_set_error(
            ctx.error_message,
            "ND_deon_hair_absorption_from_melanin requires literal finite color3 input '" +
                string(input_name) + "'");
        return false;
      }
      node.color3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
    }
  }
  *result = {node.name, "absorption", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* The registry entry: the color3/vector2/float/vector3 chains' family
 * branches, dispatched by the calling chain's output type. A family id
 * reaching a chain that had no branch for it fell through to that chain's
 * unsupported-node tail; the per-type else arms reproduce those tails
 * verbatim. */
bool read_shading_util(const pxr::UsdShadeShader &source,
                       const string &nodedef,
                       const string &shader_path,
                       const Type output_type,
                       const ReadContext &ctx,
                       Link *result)
{
  switch (output_type) {
    case Type::Color3:
      if (nodedef == artistic_ior_id) {
        return read_color3_artistic_ior_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == blackbody_id) {
        return read_color3_blackbody_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == gooch_shade_id) {
        return read_color3_gooch_shade_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector2:
      if (nodedef == chiang_hair_roughness_id) {
        return read_vector2_chiang_hair_roughness_shader(source, nodedef, shader_path, ctx,
                                                         result);
      }
      if (nodedef == roughness_anisotropy_id || nodedef == glossiness_anisotropy_id) {
        return read_vector2_roughness_anisotropy_shader(source, nodedef, shader_path, ctx,
                                                        result);
      }
      if (nodedef == roughness_dual_id) {
        return read_vector2_roughness_dual_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
                         nodedef);
      return false;
    case Type::Float:
      if (nodedef == facingratio_float_id) {
        return read_float_facingratio_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
                         nodedef);
      return false;
    case Type::Vector3:
      if (nodedef == chiang_hair_absorption_from_color_id) {
        return read_vector3_chiang_hair_absorption_shader(source, nodedef, shader_path, ctx,
                                                          result);
      }
      if (nodedef == deon_hair_absorption_from_melanin_id) {
        return read_vector3_deon_hair_absorption_shader(source, nodedef, shader_path, ctx,
                                                        result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX vector input requires a supported vector3 node, got ") +
                         nodedef);
      return false;
    case Type::Color4:
      core_set_error(ctx.error_message,
                     string("MaterialX Color4 input requires ND_image_color4 or a supported "
                            "color4 operation, got ") +
                         nodedef);
      return false;
    case Type::Vector4:
      core_set_error(
          ctx.error_message,
          "MaterialX Vector4 node '" + nodedef +
              "' is not a supported native Vector4 lowerer (only constants, attributes, "
              "contrast, combine/separate channel nodes, and float/bool/int conversion adapters "
              "are implemented)");
      return false;
    case Type::Boolean:
      core_set_error(ctx.error_message,
                     "MaterialX Boolean node '" + nodedef +
                         "' is not a supported native Boolean lowerer (ND_constant_boolean and "
                         "integer-to-boolean convert are "
                         "implemented)");
      return false;
    case Type::Integer:
      core_set_error(ctx.error_message,
                     "MaterialX Integer node '" + nodedef +
                         "' is not a supported native Integer lowerer (ND_constant_integer, "
                         "literal "
                         "integer math, and bool/int converts are "
                         "implemented)");
      return false;
    case Type::Matrix33:
      core_set_error(ctx.error_message,
                     "MaterialX Matrix33 node '" + nodedef +
                         "' is not a supported native Matrix33 lowerer (only "
                         "ND_constant_matrix33, literal "
                         "matrix conditionals, and literal matrix arithmetic are "
                         "implemented)");
      return false;
    case Type::Matrix44:
      core_set_error(ctx.error_message,
                     "MaterialX Matrix44 node '" + nodedef +
                         "' is not a supported native Matrix44 lowerer (only "
                         "ND_constant_matrix44, literal "
                         "matrix conditionals, and literal matrix arithmetic are "
                         "implemented)");
      return false;
    default:
      /* Only the ten typed chains dispatch through the reader registry;
       * any other output type is unreachable. */
      return false;
  }
}

}  // namespace

void register_shading_util_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_shading_util};
  for (const char *id : {facingratio_float_id,
                         gooch_shade_id,
                         blackbody_id,
                         roughness_anisotropy_id,
                         glossiness_anisotropy_id,
                         roughness_dual_id,
                         chiang_hair_absorption_from_color_id,
                         chiang_hair_roughness_id,
                         artistic_ior_id,
                         deon_hair_absorption_from_melanin_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
