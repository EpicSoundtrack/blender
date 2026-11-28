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
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/token.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usdShade/shader.h>

#include "materialx/graph.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX compositing readers (see lower_color4_mix.cpp and
 * lower_color4_composite.cpp for the family's lowering): the mix forms in
 * every non-color4 value type, the scalar/color3 blend operators including
 * the exact burn/dodge pairs, and the float/color3 inside/outside masks.
 * The color4 siblings read in read_color4.cpp. */
constexpr const char *mix_float_id = "ND_mix_float";
constexpr const char *mix_color3_id = "ND_mix_color3";
constexpr const char *mix_color3_color3_id = "ND_mix_color3_color3";
constexpr const char *mix_vector2_id = "ND_mix_vector2";
constexpr const char *mix_vector2_vector2_id = "ND_mix_vector2_vector2";
constexpr const char *mix_vector3_id = "ND_mix_vector3";
constexpr const char *mix_vector3_vector3_id = "ND_mix_vector3_vector3";
constexpr const char *mix_vector4_id = "ND_mix_vector4";
constexpr const char *mix_vector4_vector4_id = "ND_mix_vector4_vector4";
constexpr const char *plus_float_id = "ND_plus_float";
constexpr const char *minus_float_id = "ND_minus_float";
constexpr const char *difference_float_id = "ND_difference_float";
constexpr const char *burn_float_id = "ND_burn_float";
constexpr const char *dodge_float_id = "ND_dodge_float";
constexpr const char *screen_float_id = "ND_screen_float";
constexpr const char *overlay_float_id = "ND_overlay_float";
constexpr const char *plus_color3_id = "ND_plus_color3";
constexpr const char *minus_color3_id = "ND_minus_color3";
constexpr const char *difference_color3_id = "ND_difference_color3";
constexpr const char *burn_color3_id = "ND_burn_color3";
constexpr const char *dodge_color3_id = "ND_dodge_color3";
constexpr const char *screen_color3_id = "ND_screen_color3";
constexpr const char *overlay_color3_id = "ND_overlay_color3";
constexpr const char *inside_float_id = "ND_inside_float";
constexpr const char *outside_float_id = "ND_outside_float";
constexpr const char *inside_color3_id = "ND_inside_color3";
constexpr const char *outside_color3_id = "ND_outside_color3";

bool is_inside_outside_float(const string &nodedef)
{
  return nodedef == inside_float_id || nodedef == outside_float_id;
}

bool is_inside_outside_color3(const string &nodedef)
{
  return nodedef == inside_color3_id || nodedef == outside_color3_id;
}

bool is_color_blend(const string &nodedef)
{
  return nodedef == plus_color3_id || nodedef == minus_color3_id ||
         nodedef == difference_color3_id || nodedef == burn_color3_id ||
         nodedef == dodge_color3_id || nodedef == screen_color3_id || nodedef == overlay_color3_id;
}

bool is_scalar_blend_or_mix(const string &nodedef)
{
  return nodedef == mix_float_id || nodedef == plus_float_id || nodedef == minus_float_id ||
         nodedef == difference_float_id || nodedef == burn_float_id ||
         nodedef == dodge_float_id || nodedef == screen_float_id || nodedef == overlay_float_id;
}

/* --- Vector4 chain (verbatim from read_vector4_output()'s mix branch; the
 * chain memoizes at the dispatch position, which rides ctx.emitted_shaders). --- */

bool read_vector4_mix_shader(const pxr::UsdShadeShader &source_shader,
                             const string &nodedef,
                             const string &shader_path,
                             const ReadContext &ctx,
                             Link *result)
{
  Graph *graph = ctx.graph;
  const bool vector_factor = nodedef == mix_vector4_vector4_id;
  Node mix;
  mix.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  mix.nodedef = nodedef;
  for (const char *input_name : {"bg", "fg"}) {
    const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(input_name));
    if (!operand) {
      mix.vector4_inputs[input_name] = zero_float4();
      continue;
    }
    if (operand.GetTypeName() != pxr::SdfValueTypeNames->Float4) {
      core_set_error(ctx.error_message,
                     nodedef + " requires vector4 input '" + input_name + "'");
      return false;
    }
    if (operand.HasConnectedSource()) {
      Link link;
      if (!core_read_vector4_output(operand,
                                    graph,
                                    &link,
                                    ctx.active_shaders,
                                    ctx.emitted_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
      {
        return false;
      }
      mix.links[input_name] = link;
    }
    else {
      pxr::GfVec4f value;
      if (!operand.Get(&value) || !core_color4_is_finite(value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite or connected vector4 input '" +
                           input_name + "'");
        return false;
      }
      mix.vector4_inputs[input_name] = make_float4(value[0], value[1], value[2], value[3]);
    }
  }
  const pxr::UsdShadeInput factor = source_shader.GetInput(pxr::TfToken("mix"));
  if (!factor) {
    if (vector_factor) {
      mix.vector4_inputs["mix"] = zero_float4();
    }
    else {
      mix.inputs["mix"] = 0.0f;
    }
  }
  else if (factor.GetTypeName() !=
           (vector_factor ? pxr::SdfValueTypeNames->Float4 : pxr::SdfValueTypeNames->Float))
  {
    core_set_error(ctx.error_message,
                   nodedef + " requires " + string(vector_factor ? "vector4" : "float") +
                       " input 'mix'");
    return false;
  }
  else if (factor.HasConnectedSource()) {
    Link link;
    if (vector_factor) {
      if (!core_read_vector4_output(factor,
                                    graph,
                                    &link,
                                    ctx.active_shaders,
                                    ctx.emitted_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
      {
        return false;
      }
    }
    else {
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      if (!core_read_float_output(factor,
                                  graph,
                                  &link,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
      {
        return false;
      }
    }
    mix.links["mix"] = link;
  }
  else if (vector_factor) {
    pxr::GfVec4f value;
    if (!factor.Get(&value) || !core_color4_is_finite(value)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite or connected vector4 input 'mix'");
      return false;
    }
    mix.vector4_inputs["mix"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  else {
    const bool read_literal = factor.Get(&mix.inputs["mix"]);
    const auto literal = mix.inputs.find("mix");
    if (!read_literal || literal == mix.inputs.end() || !std::isfinite(literal->second)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite or connected float input 'mix'");
      return false;
    }
  }
  mix.outputs["out"] = Type::Vector4;
  *result = {mix.name, "out", Type::Vector4};
  ctx.emitted_shaders->emplace(shader_path, mix.name);
  graph->nodes.push_back(std::move(mix));
  return true;
}

/* --- Color3 chain (verbatim from read_color_output()'s blend/mix and
 * inside/outside branches; each was self-contained). --- */

bool read_color3_blend_mix_shader(const pxr::UsdShadeShader &source_shader,
                                  const string &nodedef,
                                  const string &shader_path,
                                  const ReadContext &ctx,
                                  Link *result)
{
  Graph *graph = ctx.graph;
  const bool color_factor = nodedef == mix_color3_color3_id;
  Node mix;
  mix.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  mix.nodedef = nodedef;
  for (const char *name : {"bg", "fg"}) {
    const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
    if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
      core_set_error(ctx.error_message, nodedef + " requires color3 input '" + name + "'");
      return false;
    }
    if (operand.HasConnectedSource()) {
      Link link;
      if (!core_read_color_output(operand,
                                  graph,
                                  &link,
                                  ctx.active_shaders,
                                  ctx.emitted_color4_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message,
                                  ctx.color_float_emitted_shaders))
        return false;
      mix.links[name] = link;
    }
    else {
      pxr::GfVec3f value;
      if (!operand.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal or connected color3 input '" + name + "'");
        return false;
      }
      mix.color3_inputs[name] = make_float3(value[0], value[1], value[2]);
    }
  }
  const pxr::UsdShadeInput factor = source_shader.GetInput(pxr::TfToken("mix"));
  if (!factor || factor.GetTypeName() != (color_factor ? pxr::SdfValueTypeNames->Color3f :
                                                         pxr::SdfValueTypeNames->Float))
  {
    core_set_error(ctx.error_message,
                   nodedef + " requires " + string(color_factor ? "color3" : "float") +
                       " input 'mix'");
    return false;
  }
  if (factor.HasConnectedSource()) {
    Link link;
    if (color_factor) {
      if (!core_read_color_output(factor,
                                  graph,
                                  &link,
                                  ctx.active_shaders,
                                  ctx.emitted_color4_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message,
                                  ctx.color_float_emitted_shaders))
      {
        return false;
      }
    }
    else {
      std::unordered_map<string, string> local_emitted_float_shaders;
      if (!core_read_float_output(factor,
                                  graph,
                                  &link,
                                  ctx.active_shaders,
                                  ctx.color_float_emitted_shaders ?
                                      ctx.color_float_emitted_shaders :
                                      &local_emitted_float_shaders,
                                  ctx.emitted_color4_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
      {
        return false;
      }
    }
    mix.links["mix"] = link;
  }
  else if (color_factor) {
    pxr::GfVec3f value;
    if (!factor.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal or connected color3 input 'mix'");
      return false;
    }
    mix.color3_inputs["mix"] = make_float3(value[0], value[1], value[2]);
  }
  else {
    float value;
    if (!factor.Get(&value) || !std::isfinite(value)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal or connected float input 'mix'");
      return false;
    }
    mix.inputs["mix"] = value;
  }
  mix.outputs["out"] = Type::Color3;
  *result = {mix.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(mix));
  return true;
}

bool read_color3_inside_outside_shader(const pxr::UsdShadeShader &source_shader,
                                       const string &nodedef,
                                       const string &shader_path,
                                       const ReadContext &ctx,
                                       Link *result)
{
  Graph *graph = ctx.graph;
  Node mask_node;
  mask_node.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  mask_node.nodedef = nodedef;
  const pxr::UsdShadeInput value_input = source_shader.GetInput(pxr::TfToken("in"));
  if (!value_input || value_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
    core_set_error(ctx.error_message, nodedef + " requires color3 input 'in'");
    return false;
  }
  if (value_input.HasConnectedSource()) {
    if (!core_read_color_output(value_input,
                                graph,
                                &mask_node.links["in"],
                                ctx.active_shaders,
                                ctx.emitted_color4_shaders,
                                ctx.depth + 1,
                                ctx.error_message,
                                ctx.color_float_emitted_shaders))
    {
      return false;
    }
  }
  else {
    pxr::GfVec3f value;
    if (!value_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite or connected color3 input 'in'");
      return false;
    }
    mask_node.color3_inputs["in"] = make_float3(value[0], value[1], value[2]);
  }
  std::unordered_map<string, string> local_emitted_float_shaders;
  if (!core_read_float_operand(source_shader,
                               nodedef,
                               "mask",
                               graph,
                               &mask_node,
                               ctx.active_shaders,
                               ctx.color_float_emitted_shaders ? ctx.color_float_emitted_shaders :
                                                                 &local_emitted_float_shaders,
                               ctx.emitted_color4_shaders,
                               ctx.depth + 1,
                               ctx.error_message))
  {
    return false;
  }
  mask_node.outputs["out"] = Type::Color3;
  *result = {mask_node.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(mask_node));
  return true;
}

/* --- Vector2 chain (node preamble above the hook, shared commit tail). --- */

bool read_vector2_mix_shader(const pxr::UsdShadeShader &source,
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
  const bool vector_factor = nodedef == mix_vector2_vector2_id;
  for (const char *name : {"bg", "fg"}) {
    const pxr::UsdShadeInput operand = source.GetInput(pxr::TfToken(name));
    if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
      core_set_error(ctx.error_message, nodedef + " requires vector2 input '" + name + "'");
      return false;
    }
    if (operand.HasConnectedSource()) {
      Link link;
      if (!core_read_vector2_output(
              operand, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
      {
        return false;
      }
      node.links[name] = link;
    }
    else {
      pxr::GfVec2f value;
      if (!operand.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite or connected vector2 input '" + name +
                           "'");
        return false;
      }
      node.vector2_inputs[name] = make_float2(value[0], value[1]);
    }
  }
  const pxr::UsdShadeInput factor = source.GetInput(pxr::TfToken("mix"));
  if (!factor || factor.GetTypeName() != (vector_factor ? pxr::SdfValueTypeNames->Float2 :
                                                          pxr::SdfValueTypeNames->Float))
  {
    core_set_error(ctx.error_message,
                   nodedef + " requires " + string(vector_factor ? "vector2" : "float") +
                       " input 'mix'");
    return false;
  }
  if (factor.HasConnectedSource()) {
    Link link;
    if (vector_factor) {
      if (!core_read_vector2_output(
              factor, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
      {
        return false;
      }
    }
    else {
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      if (!core_read_float_output(factor,
                                  graph,
                                  &link,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
      {
        return false;
      }
    }
    node.links["mix"] = link;
  }
  else if (vector_factor) {
    pxr::GfVec2f value;
    if (!factor.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite or connected vector2 input 'mix'");
      return false;
    }
    node.vector2_inputs["mix"] = make_float2(value[0], value[1]);
  }
  else {
    const bool read_literal = factor.Get(&node.inputs["mix"]);
    const auto literal = node.inputs.find("mix");
    if (!read_literal || literal == node.inputs.end() || !std::isfinite(literal->second)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite or connected float input 'mix'");
      return false;
    }
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Float chain (members of the chain's recorded else-if section: the
 * handlers reproduce the section's node preamble and its shared memoizing
 * tail). --- */

bool read_float_blend_mix_shader(const pxr::UsdShadeShader &source,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  if (!core_read_float_operand(source,
                               nodedef,
                               "bg",
                               graph,
                               &node,
                               ctx.active_shaders,
                               ctx.float_emitted_shaders,
                               ctx.emitted_color4_shaders,
                               ctx.depth + 1,
                               ctx.error_message) ||
      !core_read_float_operand(source,
                               nodedef,
                               "fg",
                               graph,
                               &node,
                               ctx.active_shaders,
                               ctx.float_emitted_shaders,
                               ctx.emitted_color4_shaders,
                               ctx.depth + 1,
                               ctx.error_message) ||
      !core_read_float_operand(source,
                               nodedef,
                               "mix",
                               graph,
                               &node,
                               ctx.active_shaders,
                               ctx.float_emitted_shaders,
                               ctx.emitted_color4_shaders,
                               ctx.depth + 1,
                               ctx.error_message))
  {
    return false;
  }
  /* The recorded section's shared tail. */
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_float_inside_outside_shader(const pxr::UsdShadeShader &source,
                                      const string &nodedef,
                                      const string &shader_path,
                                      const ReadContext &ctx,
                                      Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  for (const char *input_name : {"in", "mask"}) {
    if (!core_read_float_operand(source,
                                 nodedef,
                                 input_name,
                                 graph,
                                 &node,
                                 ctx.active_shaders,
                                 ctx.float_emitted_shaders,
                                 ctx.emitted_color4_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
    {
      return false;
    }
  }
  /* The recorded section's shared tail. */
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Vector3 chain (node preamble above the hook, shared commit tail). --- */

bool read_vector3_mix_shader(const pxr::UsdShadeShader &source,
                             const string &nodedef,
                             const string &path,
                             const ReadContext &ctx,
                             Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  const bool vector_factor = nodedef == mix_vector3_vector3_id;
  for (const char *input_name : {"bg", "fg"}) {
    if (!core_read_vector3_operand(source,
                                   nodedef,
                                   input_name,
                                   graph,
                                   &node,
                                   ctx.active_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message))
    {
      return false;
    }
  }
  if (vector_factor) {
    if (!core_read_vector3_operand(
            source, nodedef, "mix", graph, &node, ctx.active_shaders, ctx.depth + 1,
            ctx.error_message))
    {
      return false;
    }
  }
  else {
    const pxr::UsdShadeInput factor = source.GetInput(pxr::TfToken("mix"));
    if (!factor || factor.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(ctx.error_message, nodedef + " requires float input 'mix'");
      return false;
    }
    if (core_composed_connection_count(factor.GetAttr()) != 0) {
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      Link source_link;
      if (!core_read_float_output(factor,
                                  graph,
                                  &source_link,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
      {
        return false;
      }
      node.links["mix"] = source_link;
    }
    else {
      const bool read_literal = factor.Get(&node.inputs["mix"]);
      const auto literal = node.inputs.find("mix");
      if (!read_literal || literal == node.inputs.end() || !std::isfinite(literal->second)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite or connected float input 'mix'");
        return false;
      }
    }
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* The registry entry: each typed chain's compositing branches, dispatched by
 * the calling chain's output type. A family id reaching a chain that had no
 * branch for it fell through to that chain's unsupported-node tail; the
 * per-type else arms reproduce those tails verbatim. */
bool read_compositing(const pxr::UsdShadeShader &source,
                      const string &nodedef,
                      const string &shader_path,
                      const Type output_type,
                      const ReadContext &ctx,
                      Link *result)
{
  switch (output_type) {
    case Type::Vector4:
      if (nodedef == mix_vector4_id || nodedef == mix_vector4_vector4_id) {
        return read_vector4_mix_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(
          ctx.error_message,
          "MaterialX Vector4 node '" + nodedef +
              "' is not a supported native Vector4 lowerer (only constants, attributes, "
              "contrast, combine/separate channel nodes, and float/bool/int conversion adapters "
              "are implemented)");
      return false;
    case Type::Color3:
      if (is_color_blend(nodedef) || nodedef == mix_color3_id ||
          nodedef == mix_color3_color3_id)
      {
        return read_color3_blend_mix_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_inside_outside_color3(nodedef)) {
        return read_color3_inside_outside_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector2:
      if (nodedef == mix_vector2_id || nodedef == mix_vector2_vector2_id) {
        return read_vector2_mix_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
                         nodedef);
      return false;
    case Type::Float:
      if (is_scalar_blend_or_mix(nodedef)) {
        return read_float_blend_mix_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_inside_outside_float(nodedef)) {
        return read_float_inside_outside_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
                         nodedef);
      return false;
    case Type::Vector3:
      if (nodedef == mix_vector3_id || nodedef == mix_vector3_vector3_id) {
        return read_vector3_mix_shader(source, nodedef, shader_path, ctx, result);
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

void register_compositing_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_compositing};
  for (const char *id : {mix_float_id,
                         mix_color3_id,
                         mix_color3_color3_id,
                         mix_vector2_id,
                         mix_vector2_vector2_id,
                         mix_vector3_id,
                         mix_vector3_vector3_id,
                         mix_vector4_id,
                         mix_vector4_vector4_id,
                         plus_float_id,
                         minus_float_id,
                         difference_float_id,
                         burn_float_id,
                         dodge_float_id,
                         screen_float_id,
                         overlay_float_id,
                         plus_color3_id,
                         minus_color3_id,
                         difference_color3_id,
                         burn_color3_id,
                         dodge_color3_id,
                         screen_color3_id,
                         overlay_color3_id,
                         inside_float_id,
                         outside_float_id,
                         inside_color3_id,
                         outside_color3_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
