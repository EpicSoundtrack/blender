/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include <cmath>

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX channel combine/separate and 2D placement family reader (the
 * UsdShade mirror of lower_combine_separate.cpp; see read_vector.cpp for
 * the vector-math siblings): the vector2/vector3/color3/vector4 channel
 * builders and splitters, the place2d placement pair and the UsdTransform2d
 * SDK decomposition. separate3_color3's Color3-chain branch STAYS in
 * usdshade_reader.cpp: it reads the chain's requested-output and float-memo
 * locals, which the registry hook cannot pass (its Float-chain branch and
 * everything else moved here). */
constexpr const char *combine2_vector2_id = "ND_combine2_vector2";
constexpr const char *separate2_vector2_id = "ND_separate2_vector2";
constexpr const char *combine3_vector3_id = "ND_combine3_vector3";
constexpr const char *separate3_vector3_id = "ND_separate3_vector3";
constexpr const char *combine3_color3_id = "ND_combine3_color3";
constexpr const char *separate3_color3_id = "ND_separate3_color3";
constexpr const char *combine2_vector4vf_id = "ND_combine2_vector4VF";
constexpr const char *combine2_vector4vv_id = "ND_combine2_vector4VV";
constexpr const char *combine4_vector4_id = "ND_combine4_vector4";
constexpr const char *separate4_vector4_id = "ND_separate4_vector4";
constexpr const char *place2d_vector2_id = "ND_place2d_vector2";
constexpr const char *usd_transform2d_id = "ND_UsdTransform2d";
constexpr const char *usd_transform2d_shader_id = "UsdTransform2d";
constexpr const char *constant_integer_id = "ND_constant_integer";
constexpr const char *rotate2d_vector2_id = "ND_rotate2d_vector2";

/* --- Vector4 chain: the fused combine branch (verbatim). --- */

bool read_combine_vector4_shader(const pxr::UsdShadeShader &source_shader,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  Node combine;
  combine.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  combine.nodedef = nodedef;
  const auto read_float_component = [&](const char *input_name) {
    const pxr::UsdShadeInput component = source_shader.GetInput(pxr::TfToken(input_name));
    if (!component || component.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(ctx.error_message, nodedef + " requires float input '" + input_name + "'");
      return false;
    }
    if (component.HasConnectedSource()) {
      Link value;
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      std::unordered_map<string, string> emitted_color4_shaders;
      if (!core_read_float_output(component,
                                  graph,
                                  &value,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  &emitted_color4_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
      {
        return false;
      }
      combine.links[input_name] = value;
    }
    else {
      float value = 0.0f;
      if (!component.Get(&value) || !std::isfinite(value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires finite float input '" + input_name + "'");
        return false;
      }
      combine.inputs[input_name] = value;
    }
    return true;
  };
  if (nodedef == combine2_vector4vf_id) {
    const pxr::UsdShadeInput vector = source_shader.GetInput(pxr::TfToken("in1"));
    if (!vector || !core_is_usd_vector3_type(vector.GetTypeName())) {
      core_set_error(ctx.error_message, nodedef + " requires vector3 input 'in1'");
      return false;
    }
    if (vector.HasConnectedSource()) {
      Link value;
      std::unordered_set<string> active_vector3_shaders;
      if (!core_read_vector3_output(
              vector, graph, &value, &active_vector3_shaders, ctx.depth + 1, ctx.error_message))
      {
        return false;
      }
      combine.links["in1"] = value;
    }
    else {
      pxr::GfVec3f value;
      if (!vector.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite vector3 input 'in1'");
        return false;
      }
      combine.vector3_inputs["in1"] = make_float3(value[0], value[1], value[2]);
    }
    if (!read_float_component("in2")) {
      return false;
    }
  }
  else if (nodedef == combine2_vector4vv_id) {
    for (const char *input_name : {"in1", "in2"}) {
      const pxr::UsdShadeInput vector = source_shader.GetInput(pxr::TfToken(input_name));
      if (!vector || vector.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
        core_set_error(ctx.error_message,
                       nodedef + " requires vector2 input '" + input_name + "'");
        return false;
      }
      if (vector.HasConnectedSource()) {
        Link value;
        std::unordered_set<string> active_vector2_shaders;
        if (!core_read_vector2_output(
                vector, graph, &value, &active_vector2_shaders, ctx.depth + 1, ctx.error_message))
        {
          return false;
        }
        combine.links[input_name] = value;
      }
      else {
        pxr::GfVec2f value;
        if (!vector.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
          core_set_error(ctx.error_message,
                         nodedef + " requires literal finite vector2 input '" + input_name + "'");
          return false;
        }
        combine.vector2_inputs[input_name] = make_float2(value[0], value[1]);
      }
    }
  }
  else {
    for (const char *input_name : {"in1", "in2", "in3", "in4"}) {
      if (!read_float_component(input_name)) {
        return false;
      }
    }
  }
  if (!source_shader.GetOutput(pxr::TfToken("out")) ||
      source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
          pxr::SdfValueTypeNames->Float4)
  {
    core_set_error(ctx.error_message, nodedef + " requires Float4 output 'out'");
    return false;
  }
  combine.outputs["out"] = Type::Vector4;
  *result = {combine.name, "out", Type::Vector4};
  ctx.emitted_shaders->emplace(shader_path, combine.name);
  graph->nodes.push_back(std::move(combine));
  return true;
}

/* --- Float chain branches (the separates' per-output reads; each
 * reproduces its branch's own memoizing commit through the float_emitted
 * members, deriving the requested output from the chain's memo key exactly
 * as the key was built: shader path plus "." plus the output name). --- */

bool read_separate4_vector4_float_shader(const pxr::UsdShadeShader &source,
                                         const string &nodedef,
                                         const string &shader_path,
                                         const ReadContext &ctx,
                                         Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  const string source_output = ctx.float_emitted_key->substr(shader_path.size() + 1);
  if (source_output != "outx" && source_output != "outy" && source_output != "outz" &&
      source_output != "outw")
  {
    core_set_error(ctx.error_message,
                   "ND_separate4_vector4 requires outx, outy, outz, or outw output");
    return false;
  }
  for (const char *output_name : {"outx", "outy", "outz", "outw"}) {
    const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken(output_name));
    if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(ctx.error_message,
                     "ND_separate4_vector4 requires float outputs outx/outy/outz/outw");
      return false;
    }
  }
  const pxr::UsdShadeInput separate_input = source.GetInput(pxr::TfToken("in"));
  if (!separate_input || separate_input.GetTypeName() != pxr::SdfValueTypeNames->Float4) {
    core_set_error(ctx.error_message, "ND_separate4_vector4 requires vector4 input 'in'");
    return false;
  }
  if (separate_input.HasConnectedSource()) {
    Link vector;
    std::unordered_set<string> active_vector4_shaders;
    std::unordered_map<string, string> emitted_vector4_shaders;
    if (!core_read_vector4_output(separate_input,
                                  graph,
                                  &vector,
                                  &active_vector4_shaders,
                                  &emitted_vector4_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
    {
      return false;
    }
    node.links["in"] = vector;
  }
  else {
    pxr::GfVec4f value;
    if (!separate_input.Get(&value) || !core_color4_is_finite(value)) {
      core_set_error(
          ctx.error_message,
          "ND_separate4_vector4 requires finite literal or connected vector4 input 'in'");
      return false;
    }
    node.vector4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  node.outputs["outx"] = Type::Float;
  node.outputs["outy"] = Type::Float;
  node.outputs["outz"] = Type::Float;
  node.outputs["outw"] = Type::Float;
  *result = {node.name, source_output, Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_separate3_vector3_float_shader(const pxr::UsdShadeShader &source,
                                         const string &nodedef,
                                         const string &shader_path,
                                         const ReadContext &ctx,
                                         Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  const string source_output = ctx.float_emitted_key->substr(shader_path.size() + 1);
  if (source_output != "outx" && source_output != "outy" && source_output != "outz") {
    core_set_error(ctx.error_message, "ND_separate3_vector3 requires outx, outy, or outz output");
    return false;
  }
  std::unordered_set<string> active_vector3_shaders;
  if (!core_read_vector3_operand(source,
                                 nodedef,
                                 "in",
                                 graph,
                                 &node,
                                 &active_vector3_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
  {
    return false;
  }
  node.outputs["outx"] = Type::Float;
  node.outputs["outy"] = Type::Float;
  node.outputs["outz"] = Type::Float;
  *result = {node.name, source_output, Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_separate3_color3_float_shader(const pxr::UsdShadeShader &source,
                                        const string &nodedef,
                                        const string &shader_path,
                                        const ReadContext &ctx,
                                        Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  const string source_output = ctx.float_emitted_key->substr(shader_path.size() + 1);
  if (source_output != "outr" && source_output != "outg" && source_output != "outb")
    return false;
  std::unordered_set<string> active_color_shaders;
  if (!core_read_color3_operand(source,
                                nodedef,
                                "in",
                                graph,
                                &node,
                                &active_color_shaders,
                                ctx.emitted_color4_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
  {
    return false;
  }
  node.outputs = {{"outr", Type::Float}, {"outg", Type::Float}, {"outb", Type::Float}};
  *result = {node.name, source_output, Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_separate2_vector2_float_shader(const pxr::UsdShadeShader &source,
                                         const string &nodedef,
                                         const string &shader_path,
                                         const ReadContext &ctx,
                                         Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  const string source_output = ctx.float_emitted_key->substr(shader_path.size() + 1);
  if (source_output != "outx" && source_output != "outy") {
    core_set_error(ctx.error_message, "ND_separate2_vector2 requires outx or outy output");
    return false;
  }
  const pxr::UsdShadeOutput outx = source.GetOutput(pxr::TfToken("outx"));
  const pxr::UsdShadeOutput outy = source.GetOutput(pxr::TfToken("outy"));
  if (!outx || outx.GetTypeName() != pxr::SdfValueTypeNames->Float || !outy ||
      outy.GetTypeName() != pxr::SdfValueTypeNames->Float)
  {
    core_set_error(ctx.error_message, "ND_separate2_vector2 requires float outputs outx/outy");
    return false;
  }
  std::unordered_set<string> active_vector2_shaders;
  if (!core_read_vector2_operand(source,
                                 nodedef,
                                 "in",
                                 graph,
                                 &node,
                                 &active_vector2_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
  {
    return false;
  }
  node.outputs["outx"] = Type::Float;
  node.outputs["outy"] = Type::Float;
  *result = {node.name, source_output, Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Vector2 chain branches (each reproduces the chain's shared commit
 * tail). --- */

bool read_combine2_vector2_shader(const pxr::UsdShadeShader &source,
                                  const string &nodedef,
                                  const string &shader_path,
                                  const ReadContext &ctx,
                                  Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  std::unordered_set<string> active_float_shaders;
  std::unordered_map<string, string> emitted_float_shaders;
  std::unordered_map<string, string> emitted_color4_shaders;
  for (const char *name : {"in1", "in2"}) {
    bool use_default;
    float default_value;
    if (!core_inspect_vector2_math_combine_sdk_default(
            source, nodedef, name, &use_default, &default_value, ctx.error_message))
      return false;
    if (use_default) {
      node.inputs[name] = default_value;
      continue;
    }
    const pxr::UsdShadeInput operand = source.GetInput(pxr::TfToken(name));
    if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(ctx.error_message,
                     "ND_combine2_vector2 requires float inputs 'in1' and 'in2'");
      return false;
    }
    if (operand.HasConnectedSource()) {
      Link link;
      if (!core_read_float_output(operand,
                                  graph,
                                  &link,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  &emitted_color4_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
        return false;
      node.links[name] = link;
    }
    else if (!operand.Get(&node.inputs[name])) {
      core_set_error(ctx.error_message,
                     string("ND_combine2_vector2 requires literal or connected float input '") +
                         name + "'");
      return false;
    }
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* The exact SDK IMP_UsdTransform2d decomposition (verbatim from the vector2
 * chain): clockwise_rotate(in / scale, rotation) - translation. The raw
 * UsdTransform2d shader alias reads through the place2d handler below. */
bool read_usd_transform2d_shader(const pxr::UsdShadeShader &source,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  for (const auto &input : source.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    if (name != "in" && name != "scale" && name != "rotation" && name != "translation") {
      core_set_error(ctx.error_message, nodedef + " has no declared input '" + name + "'");
      return false;
    }
  }
  if (source.GetOutputs().size() != 1 ||
      source.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Float2)
  {
    core_set_error(ctx.error_message, nodedef + " requires vector2 output 'out'");
    return false;
  }
  const auto vector_operand = [&](const char *name,
                                  const char *destination,
                                  const float2 &sdk_default,
                                  Node *consumer) -> bool {
    const auto input = source.GetInput(pxr::TfToken(name));
    if (!input) {
      consumer->vector2_inputs[destination] = sdk_default;
      return true;
    }
    if (input.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
      core_set_error(ctx.error_message, nodedef + " requires vector2 input '" + name + "'");
      return false;
    }
    if (core_composed_connection_count(input.GetAttr()) != 0) {
      Link link;
      if (!core_read_vector2_output(
              input, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
        return false;
      consumer->links[destination] = link;
      return true;
    }
    if (!input.GetAttr().HasAuthoredValueOpinion() && input.GetAttr().GetNumTimeSamples() == 0) {
      consumer->vector2_inputs[destination] = sdk_default;
      return true;
    }
    pxr::GfVec2f value;
    if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
      core_set_error(ctx.error_message,
                     nodedef + " requires finite literal or connected vector2 '" + name + "'");
      return false;
    }
    consumer->vector2_inputs[destination] = make_float2(value[0], value[1]);
    return true;
  };
  Node divide;
  divide.name = core_unique_node_name(
      *graph, node.name + ".sdk_divide", shader_path + ".sdk_divide");
  divide.nodedef = "ND_divide_vector2";
  divide.outputs["out"] = Type::Vector2;
  if (!vector_operand("in", "in1", make_float2(0, 0), &divide) ||
      !vector_operand("scale", "in2", make_float2(1, 1), &divide))
    return false;
  Node rotate;
  rotate.name = core_unique_node_name(
      *graph, node.name + ".sdk_rotate", shader_path + ".sdk_rotate");
  rotate.nodedef = rotate2d_vector2_id;
  rotate.outputs["out"] = Type::Vector2;
  rotate.links["in"] = {divide.name, "out", Type::Vector2};
  const auto angle = source.GetInput(pxr::TfToken("rotation"));
  if (angle && angle.GetTypeName() != pxr::SdfValueTypeNames->Float) {
    core_set_error(ctx.error_message, nodedef + " requires float input 'rotation'");
    return false;
  }
  if (angle && core_composed_connection_count(angle.GetAttr()) != 0) {
    std::unordered_set<string> active_float;
    std::unordered_map<string, string> emitted_float;
    std::unordered_map<string, string> emitted_color4;
    Link link;
    if (!core_read_float_output(angle,
                                graph,
                                &link,
                                &active_float,
                                &emitted_float,
                                &emitted_color4,
                                ctx.depth + 1,
                                ctx.error_message))
      return false;
    rotate.links["amount"] = link;
  }
  else {
    float value = 0;
    if (angle &&
        (angle.GetAttr().HasAuthoredValueOpinion() || angle.GetAttr().GetNumTimeSamples() != 0) &&
        (!angle.Get(&value) || !std::isfinite(value)))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires finite literal or connected float 'rotation'");
      return false;
    }
    rotate.inputs["amount"] = value;
  }
  node.nodedef = "ND_subtract_vector2";
  node.links["in1"] = {rotate.name, "out", Type::Vector2};
  if (!vector_operand("translation", "in2", make_float2(0, 0), &node))
    return false;
  graph->nodes.push_back(std::move(divide));
  graph->nodes.push_back(std::move(rotate));
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* The fused place2d/UsdTransform2d-alias branch (verbatim; the
 * usd_transform2d_id term was already unreachable at its old chain position
 * because the SDK decomposition branch above intercepted that id first --
 * only ND_place2d_vector2 and the raw UsdTransform2d shader alias register
 * this handler). */
bool read_place2d_shader(const pxr::UsdShadeShader &source,
                         const string &nodedef,
                         const string &shader_path,
                         const ReadContext &ctx,
                         Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  const bool usd_transform = nodedef == usd_transform2d_id ||
                             nodedef == usd_transform2d_shader_id;
  const auto place2d_default = [&](const pxr::UsdShadeInput &input,
                                   const pxr::SdfValueTypeName &type) {
    return !usd_transform && (!input || (input.GetTypeName() == type &&
                                         !input.GetAttr().HasAuthoredValueOpinion() &&
                                         input.GetAttr().GetNumTimeSamples() == 0 &&
                                         core_composed_connection_count(input.GetAttr()) == 0));
  };
  const char *coordinate_name = usd_transform ? "in" : "texcoord";
  if (place2d_default(source.GetInput(pxr::TfToken(coordinate_name)),
                      pxr::SdfValueTypeNames->Float2))
  {
    node.vector2_inputs["texcoord"] = make_float2(0.0f, 0.0f);
  }
  else if (!core_read_vector2_operand(source,
                                      nodedef,
                                      coordinate_name,
                                      graph,
                                      &node,
                                      ctx.active_shaders,
                                      ctx.depth + 1,
                                      ctx.error_message))
  {
    return false;
  }
  if (usd_transform) {
    if (const auto link = node.links.find("in"); link != node.links.end()) {
      node.links["texcoord"] = link->second;
      node.links.erase(link);
    }
    else if (const auto value = node.vector2_inputs.find("in");
             value != node.vector2_inputs.end())
    {
      node.vector2_inputs["texcoord"] = value->second;
      node.vector2_inputs.erase(value);
    }
  }
  const char *offset_input_name = usd_transform ? "translation" : "offset";
  for (const char *name : {"scale", offset_input_name}) {
    const char *stored_name = string(name) == "translation" ? "offset" : name;
    const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(name));
    if (!usd_transform) {
      if (place2d_default(input, pxr::SdfValueTypeNames->Float2)) {
        const float value = string(name) == "scale" ? 1.0f : 0.0f;
        node.vector2_inputs[name] = make_float2(value, value);
      }
      else if (!core_read_vector2_operand(source,
                                          nodedef,
                                          name,
                                          graph,
                                          &node,
                                          ctx.active_shaders,
                                          ctx.depth + 1,
                                          ctx.error_message))
      {
        return false;
      }
      continue;
    }
    pxr::GfVec2f value(string(name) == "scale" ? 1.0f : 0.0f);
    if (!place2d_default(input, pxr::SdfValueTypeNames->Float2) &&
        (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Float2 ||
         input.HasConnectedSource() ||
         (!usd_transform && core_composed_connection_count(input.GetAttr()) != 0) ||
         !input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite vector2 input '" + name + "'");
      return false;
    }
    node.vector2_inputs[stored_name] = make_float2(value[0], value[1]);
  }
  if (!usd_transform) {
    const pxr::UsdShadeInput pivot = source.GetInput(pxr::TfToken("pivot"));
    if (place2d_default(pivot, pxr::SdfValueTypeNames->Float2)) {
      node.vector2_inputs["pivot"] = make_float2(0.0f, 0.0f);
    }
    else if (!core_read_vector2_operand(source,
                                        nodedef,
                                        "pivot",
                                        graph,
                                        &node,
                                        ctx.active_shaders,
                                        ctx.depth + 1,
                                        ctx.error_message))
    {
      return false;
    }
  }
  else {
    node.vector2_inputs["pivot"] = make_float2(0.0f, 0.0f);
  }
  const auto literal_scale = node.vector2_inputs.find("scale");
  if (literal_scale != node.vector2_inputs.end() &&
      (literal_scale->second.x == 0.0f || literal_scale->second.y == 0.0f))
  {
    core_set_error(ctx.error_message, nodedef + " requires nonzero scale");
    return false;
  }
  const char *rotate_input_name = usd_transform ? "rotation" : "rotate";
  for (const char *name : {rotate_input_name, "operationorder"}) {
    const bool installed_operationorder = string(name) == "operationorder" && usd_transform;
    const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(name));
    const auto place2d_type = string(name) == "operationorder" ? pxr::SdfValueTypeNames->Int :
                                                                 pxr::SdfValueTypeNames->Float;
    if (place2d_default(input, place2d_type)) {
      node.inputs[name] = 0.0f;
      continue;
    }
    /* A Float-typed literal operationorder keeps the float-selector route
     * below; the integer (MaterialX-typed) form uses the SDK integer arm. */
    const bool legacy_float_order = string(name) == "operationorder" && input &&
                                    input.GetTypeName() == pxr::SdfValueTypeNames->Float;
    if (!usd_transform && string(name) == "operationorder" && !legacy_float_order) {
      if (input && core_composed_connection_count(input.GetAttr()) != 0) {
        pxr::UsdShadeShader order_source;
        pxr::UsdAttribute interface_literal;
        if (!core_connected_shader(
                input, nullptr, &order_source, ctx.error_message, "out", &interface_literal))
        {
          return false;
        }
        pxr::TfToken order_id;
        if (!order_source || !order_source.GetShaderId(&order_id) ||
            order_id.GetString() != constant_integer_id)
        {
          std::unordered_set<string> active_integer_shaders;
          std::unordered_map<string, string> emitted_integer_shaders;
          Link link;
          if (!core_read_integer_output(input,
                                        graph,
                                        &link,
                                        &active_integer_shaders,
                                        &emitted_integer_shaders,
                                        ctx.depth + 1,
                                        ctx.error_message))
          {
            return false;
          }
          node.links["operationorder"] = link;
          continue;
        }
      }
      int operationorder;
      if (!core_read_integer_b_constant_arm(
              input, nodedef, name, &operationorder, ctx.error_message))
      {
        return false;
      }
      if (operationorder != 0 && operationorder != 1) {
        core_set_error(ctx.error_message, nodedef + " requires integer operationorder 0 or 1");
        return false;
      }
      /* SDK SRT/TRS is integer-valued; the existing lowerer uses a float selector. */
      node.inputs["operationorder"] = static_cast<float>(operationorder);
      continue;
    }
    if (!usd_transform && string(name) == "rotate" && input &&
        core_composed_connection_count(input.GetAttr()) != 0)
    {
      if (input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
        core_set_error(ctx.error_message, nodedef + " requires float input 'rotate'");
        return false;
      }
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      std::unordered_map<string, string> emitted_color4_shaders;
      Link link;
      if (!core_read_float_output(input,
                                  graph,
                                  &link,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  &emitted_color4_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
      {
        return false;
      }
      node.links["rotate"] = link;
      continue;
    }
    float value;
    if (installed_operationorder && !input) {
      node.inputs["operationorder"] = 0.0f;
      continue;
    }
    if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
        input.HasConnectedSource() ||
        (!usd_transform && core_composed_connection_count(input.GetAttr()) != 0) ||
        !input.Get(&value) || !std::isfinite(value))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite float input '" + name + "'");
      return false;
    }
    node.inputs[string(name) == "rotation" ? "rotate" : name] = value;
  }
  node.nodedef = place2d_vector2_id;
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Vector3 chain branch. --- */

bool read_combine3_vector3_shader(const pxr::UsdShadeShader &source,
                                  const string &nodedef,
                                  const string &shader_path,
                                  const ReadContext &ctx,
                                  Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  std::unordered_set<string> active_float_shaders;
  std::unordered_map<string, string> emitted_float_shaders;
  std::unordered_map<string, string> emitted_color4_shaders;
  for (const char *input_name : {"in1", "in2", "in3"}) {
    bool use_default;
    float default_value;
    if (!core_inspect_vector2_math_combine_sdk_default(
            source, nodedef, input_name, &use_default, &default_value, ctx.error_message))
      return false;
    if (use_default) {
      node.inputs[input_name] = default_value;
      continue;
    }
    const pxr::UsdShadeInput operand = source.GetInput(pxr::TfToken(input_name));
    if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(ctx.error_message,
                     "ND_combine3_vector3 requires float inputs 'in1', 'in2', and 'in3'");
      return false;
    }
    if (!operand.HasConnectedSource()) {
      float value;
      if (!operand.Get(&value)) {
        core_set_error(ctx.error_message,
                       string("ND_combine3_vector3 requires literal or connected float input '") +
                           input_name + "'");
        return false;
      }
      node.inputs[input_name] = value;
    }
    else {
      Link scalar_source;
      if (!core_read_float_output(operand,
                                  graph,
                                  &scalar_source,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  &emitted_color4_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
      {
        return false;
      }
      node.links[input_name] = scalar_source;
    }
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Color3 chain branch (self-committing in the old chain). --- */

bool read_combine3_color3_shader(const pxr::UsdShadeShader &source_shader,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  Node combine;
  combine.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  combine.nodedef = nodedef;
  std::unordered_set<string> active_float_shaders;
  std::unordered_map<string, string> emitted_float_shaders;
  for (const char *name : {"in1", "in2", "in3"}) {
    bool use_default;
    float default_value;
    if (!core_inspect_vector2_math_combine_sdk_default(
            source_shader, nodedef, name, &use_default, &default_value, ctx.error_message))
      return false;
    if (use_default) {
      combine.inputs[name] = default_value;
      continue;
    }
    const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
    if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Float)
      return false;
    if (operand.HasConnectedSource()) {
      Link link;
      if (!core_read_float_output(operand,
                                  graph,
                                  &link,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  ctx.emitted_color4_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
        return false;
      combine.links[name] = link;
    }
    else if (!operand.Get(&combine.inputs[name]))
      return false;
  }
  combine.outputs["out"] = Type::Color3;
  *result = {combine.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(combine));
  return true;
}

/* The registry entry: each typed chain's combine/separate/place2d branches,
 * dispatched by the calling chain's output type. A family id reaching a
 * chain that had no branch for it fell through to that chain's
 * unsupported-node tail; the per-type else arms reproduce those tails
 * verbatim (every registered id intercepts all ten hooked chains).
 * separate3_color3's Color3 requests never reach this dispatcher: its
 * staying chain branch sits above the color3 hook. */
bool read_vector_adapters_family(const pxr::UsdShadeShader &source,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const Type output_type,
                                 const ReadContext &ctx,
                                 Link *result)
{
  switch (output_type) {
    case Type::Vector4:
      if (nodedef == combine2_vector4vf_id || nodedef == combine2_vector4vv_id ||
          nodedef == combine4_vector4_id)
      {
        return read_combine_vector4_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(
          ctx.error_message,
          "MaterialX Vector4 node '" + nodedef +
              "' is not a supported native Vector4 lowerer (only constants, attributes, "
              "contrast, combine/separate channel nodes, and float/bool/int conversion adapters "
              "are implemented)");
      return false;
    case Type::Float:
      if (nodedef == separate4_vector4_id) {
        return read_separate4_vector4_float_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == separate3_vector3_id) {
        return read_separate3_vector3_float_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == separate3_color3_id) {
        return read_separate3_color3_float_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == separate2_vector2_id) {
        return read_separate2_vector2_float_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
                         nodedef);
      return false;
    case Type::Vector2:
      if (nodedef == usd_transform2d_id) {
        return read_usd_transform2d_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == place2d_vector2_id || nodedef == usd_transform2d_shader_id) {
        return read_place2d_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == combine2_vector2_id) {
        return read_combine2_vector2_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
                         nodedef);
      return false;
    case Type::Vector3:
      if (nodedef == combine3_vector3_id) {
        return read_combine3_vector3_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX vector input requires a supported vector3 node, got ") +
                         nodedef);
      return false;
    case Type::Color3:
      if (nodedef == combine3_color3_id) {
        return read_combine3_color3_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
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

void register_vector_adapters_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_vector_adapters_family};
  for (const char *id : {combine2_vector2_id,
                         separate2_vector2_id,
                         combine3_vector3_id,
                         separate3_vector3_id,
                         combine3_color3_id,
                         separate3_color3_id,
                         combine2_vector4vf_id,
                         combine2_vector4vv_id,
                         combine4_vector4_id,
                         separate4_vector4_id,
                         place2d_vector2_id,
                         usd_transform2d_id,
                         usd_transform2d_shader_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
