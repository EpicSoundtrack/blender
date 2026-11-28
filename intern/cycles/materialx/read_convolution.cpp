/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include <algorithm>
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

/* MaterialX stdlib convolution2d readers (see lower_convolution.cpp for the
 * family's lowering): blur in every value type, admitted only in its exact
 * size-0.0 degenerate (passthrough) form, and heighttonormal, which admits
 * only the derivative-capable height graphs the native Sobel kernel can
 * honestly evaluate (plus the exact-flat literal/constant heights). */
constexpr const char *blur_float_id = "ND_blur_float";
constexpr const char *blur_color3_id = "ND_blur_color3";
constexpr const char *blur_color4_id = "ND_blur_color4";
constexpr const char *blur_vector2_id = "ND_blur_vector2";
constexpr const char *blur_vector3_id = "ND_blur_vector3";
constexpr const char *blur_vector4_id = "ND_blur_vector4";
constexpr const char *heighttonormal_vector3_id = "ND_heighttonormal_vector3";

/* Non-family ids this reader authors or inspects as NEIGHBORS. */
constexpr const char *constant_float_id = "ND_constant_float";
constexpr const char *constant_vector2_id = "ND_constant_vector2";
constexpr const char *geompropvalue_vector2_id = "ND_geompropvalue_vector2";

bool blur_id_type(const string &nodedef, pxr::SdfValueTypeName *type = nullptr)
{
  pxr::SdfValueTypeName result;
  if (nodedef == blur_float_id) {
    result = pxr::SdfValueTypeNames->Float;
  }
  else if (nodedef == blur_color3_id) {
    result = pxr::SdfValueTypeNames->Color3f;
  }
  else if (nodedef == blur_color4_id) {
    result = pxr::SdfValueTypeNames->Color4f;
  }
  else if (nodedef == blur_vector2_id) {
    result = pxr::SdfValueTypeNames->Float2;
  }
  else if (nodedef == blur_vector3_id) {
    result = pxr::SdfValueTypeNames->Float3;
  }
  else if (nodedef == blur_vector4_id) {
    result = pxr::SdfValueTypeNames->Float4;
  }
  else {
    return false;
  }
  if (type) {
    *type = result;
  }
  return true;
}

bool validate_degenerate_blur_shader(const pxr::UsdShadeShader &shader,
                                     const string &nodedef,
                                     const pxr::SdfValueTypeName &value_type,
                                     string *error_message)
{
  if (!core_shader_has_exact_signature(
          shader, {"in", "size", "filtertype"}, {"out"}, error_message))
  {
    return false;
  }
  const pxr::UsdShadeOutput output = shader.GetOutput(pxr::TfToken("out"));
  if (!output || !core_usd_value_types_match(output.GetTypeName(), value_type)) {
    core_set_error(error_message, nodedef + " requires a correctly typed output 'out'");
    return false;
  }
  const pxr::UsdShadeInput value = shader.GetInput(pxr::TfToken("in"));
  if (!value || !core_usd_value_types_match(value.GetTypeName(), value_type)) {
    core_set_error(error_message,
                   nodedef + " requires correctly typed literal or connected input 'in'");
    return false;
  }
  const pxr::UsdShadeInput size = shader.GetInput(pxr::TfToken("size"));
  float size_value = 0.0f;
  if (!size || size.GetTypeName() != pxr::SdfValueTypeNames->Float || size.HasConnectedSource() ||
      !size.Get(&size_value) || size_value != 0.0f)
  {
    core_set_error(error_message,
                   nodedef + " requires literal size 0.0 for exact identity lowering");
    return false;
  }
  const pxr::UsdShadeInput filter = shader.GetInput(pxr::TfToken("filtertype"));
  string filter_value;
  if (!filter || filter.GetTypeName() != pxr::SdfValueTypeNames->String ||
      filter.HasConnectedSource() || !filter.Get(&filter_value) ||
      (filter_value != "box" && filter_value != "gaussian"))
  {
    core_set_error(error_message, nodedef + " requires literal filtertype 'box' or 'gaussian'");
    return false;
  }
  return true;
}

/* --- Vector4 chain (verbatim from read_vector4_output()'s blur branch; the
 * chain memoizes at the dispatch position, which rides ctx.emitted_shaders). --- */

bool read_vector4_blur_shader(const pxr::UsdShadeShader &source_shader,
                              const string &nodedef,
                              const string &shader_path,
                              const ReadContext &ctx,
                              Link *result)
{
  Graph *graph = ctx.graph;
  pxr::SdfValueTypeName value_type;
  if (!blur_id_type(nodedef, &value_type) ||
      !validate_degenerate_blur_shader(source_shader, nodedef, value_type, ctx.error_message))
  {
    return false;
  }
  // A degenerate blur is a passthrough, so a LITERAL 'in' is as valid as a
  // connected one. read_vector4_output requires a connection, which left
  // ND_blur_vector4 reporting "MaterialX input has no connected source".
  // Same fix as the earlier blur_float one: relax the guard AND seed the
  // literal -- relaxing without reading is how an earlier attempt crashed
  // Blender with 56 passing unit tests.
  const pxr::UsdShadeInput blur_input = source_shader.GetInput(pxr::TfToken("in"));
  const bool blur_connected = blur_input.HasConnectedSource();
  Link input_link;
  if (blur_connected && !core_read_vector4_output(blur_input,
                                                  graph,
                                                  &input_link,
                                                  ctx.active_shaders,
                                                  ctx.emitted_shaders,
                                                  ctx.depth + 1,
                                                  ctx.error_message))
  {
    return false;
  }
  Node blur;
  blur.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  blur.nodedef = nodedef;
  if (blur_connected) {
    blur.links["in"] = input_link;
  }
  else {
    pxr::GfVec4f literal;
    if (!blur_input.Get(&literal) || !std::isfinite(literal[0]) || !std::isfinite(literal[1]) ||
        !std::isfinite(literal[2]) || !std::isfinite(literal[3]))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires finite literal or connected vector4 input 'in'");
      return false;
    }
    blur.vector4_inputs["in"] = make_float4(literal[0], literal[1], literal[2], literal[3]);
  }
  blur.inputs["size"] = 0.0f;
  blur.string_inputs["filtertype"] = "box";
  blur.outputs["out"] = Type::Vector4;
  *result = {blur.name, "out", Type::Vector4};
  ctx.emitted_shaders->emplace(shader_path, blur.name);
  graph->nodes.push_back(std::move(blur));
  return true;
}

/* --- Color4 chain (verbatim; same memo-at-dispatch convention). --- */

bool read_color4_blur_shader(const pxr::UsdShadeShader &source_shader,
                             const string &nodedef,
                             const string &shader_path,
                             const ReadContext &ctx,
                             Link *result)
{
  Graph *graph = ctx.graph;
  pxr::SdfValueTypeName value_type;
  if (!blur_id_type(nodedef, &value_type) ||
      !validate_degenerate_blur_shader(source_shader, nodedef, value_type, ctx.error_message))
  {
    return false;
  }
  Node blur;
  blur.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  blur.nodedef = nodedef;
  const pxr::UsdShadeInput blur_input = source_shader.GetInput(pxr::TfToken("in"));
  if (blur_input.HasConnectedSource()) {
    Link input_link;
    if (!core_read_color4_output(blur_input,
                                 graph,
                                 &input_link,
                                 ctx.active_shaders,
                                 ctx.emitted_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
    {
      return false;
    }
    blur.links["in"] = input_link;
  }
  else {
    pxr::GfVec4f value;
    if (!blur_input.Get(&value) || !core_color4_is_finite(value)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires finite literal or connected color4 input 'in'");
      return false;
    }
    blur.float4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  blur.inputs["size"] = 0.0f;
  blur.string_inputs["filtertype"] = "box";
  blur.outputs["out"] = Type::Color4;
  *result = {blur.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, blur.name);
  graph->nodes.push_back(std::move(blur));
  return true;
}

/* --- Color3 chain (verbatim; the branch appends its own node, no memo). --- */

bool read_color3_blur_shader(const pxr::UsdShadeShader &source_shader,
                             const string &nodedef,
                             const string &shader_path,
                             const ReadContext &ctx,
                             Link *result)
{
  Graph *graph = ctx.graph;
  pxr::SdfValueTypeName value_type;
  if (!blur_id_type(nodedef, &value_type) ||
      !validate_degenerate_blur_shader(source_shader, nodedef, value_type, ctx.error_message))
  {
    return false;
  }
  // Literal 'in' is valid for a degenerate blur; read_color_output requires a
  // connection. See the vector4 site above for the reasoning.
  const pxr::UsdShadeInput blur_input = source_shader.GetInput(pxr::TfToken("in"));
  const bool blur_connected = blur_input.HasConnectedSource();
  Link input_link;
  if (blur_connected && !core_read_color_output(blur_input,
                                                graph,
                                                &input_link,
                                                ctx.active_shaders,
                                                ctx.emitted_color4_shaders,
                                                ctx.depth + 1,
                                                ctx.error_message,
                                                ctx.color_float_emitted_shaders))
  {
    return false;
  }
  Node blur;
  blur.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  blur.nodedef = nodedef;
  if (blur_connected) {
    blur.links["in"] = input_link;
  }
  else {
    pxr::GfVec3f literal;
    if (!blur_input.Get(&literal) || !std::isfinite(literal[0]) || !std::isfinite(literal[1]) ||
        !std::isfinite(literal[2]))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires finite literal or connected color3 input 'in'");
      return false;
    }
    blur.color3_inputs["in"] = make_float3(literal[0], literal[1], literal[2]);
  }
  blur.inputs["size"] = 0.0f;
  blur.string_inputs["filtertype"] = "box";
  blur.outputs["out"] = Type::Color3;
  *result = {blur.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(blur));
  return true;
}

/* --- Vector2 chain (node preamble above the hook, shared commit tail). --- */

bool read_vector2_blur_shader(const pxr::UsdShadeShader &source,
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
  pxr::SdfValueTypeName value_type;
  if (!blur_id_type(nodedef, &value_type) ||
      !validate_degenerate_blur_shader(source, nodedef, value_type, ctx.error_message))
  {
    return false;
  }
  // Literal 'in' is valid for a degenerate blur; read_vector2_output requires
  // a connection. See the vector4 site for the reasoning.
  const pxr::UsdShadeInput blur_input = source.GetInput(pxr::TfToken("in"));
  const bool blur_connected = blur_input.HasConnectedSource();
  Link input_link;
  if (blur_connected &&
      !core_read_vector2_output(
          blur_input, graph, &input_link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
  {
    return false;
  }
  if (blur_connected) {
    node.links["in"] = input_link;
  }
  else {
    pxr::GfVec2f literal;
    if (!blur_input.Get(&literal) || !std::isfinite(literal[0]) || !std::isfinite(literal[1])) {
      core_set_error(ctx.error_message,
                     nodedef + " requires finite literal or connected vector2 input 'in'");
      return false;
    }
    node.vector2_inputs["in"] = make_float2(literal[0], literal[1]);
  }
  node.inputs["size"] = 0.0f;
  node.string_inputs["filtertype"] = "box";
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Float chain (a member of the chain's recorded else-if section: the
 * handler reproduces the section's node preamble and its shared memoizing
 * tail; the raw literal map-lookup read is converted to a checked find). --- */

bool read_float_blur_shader(const pxr::UsdShadeShader &source,
                            const string &nodedef,
                            const string &shader_path,
                            const ReadContext &ctx,
                            Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  pxr::SdfValueTypeName value_type;
  if (!blur_id_type(nodedef, &value_type) ||
      !validate_degenerate_blur_shader(source, nodedef, value_type, ctx.error_message))
  {
    return false;
  }
  const pxr::UsdShadeInput blur_input = source.GetInput(pxr::TfToken("in"));
  if (blur_input.HasConnectedSource()) {
    Link input_link;
    if (!core_read_float_output(blur_input,
                                graph,
                                &input_link,
                                ctx.active_shaders,
                                ctx.float_emitted_shaders,
                                ctx.emitted_color4_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
    {
      return false;
    }
    node.links["in"] = input_link;
  }
  else {
    const bool read_literal = blur_input.Get(&node.inputs["in"]);
    const auto literal = node.inputs.find("in");
    if (!read_literal || literal == node.inputs.end() || !std::isfinite(literal->second)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires finite literal or connected float input 'in'");
      return false;
    }
  }
  node.inputs["size"] = 0.0f;
  node.string_inputs["filtertype"] = "box";
  /* The recorded section's shared tail. */
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Vector3 chain (node preamble above the hook, shared commit tail). --- */

bool read_vector3_blur_shader(const pxr::UsdShadeShader &source,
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
  pxr::SdfValueTypeName value_type;
  if (!blur_id_type(nodedef, &value_type) ||
      !validate_degenerate_blur_shader(source, nodedef, value_type, ctx.error_message))
  {
    return false;
  }
  const pxr::UsdShadeInput blur_input = source.GetInput(pxr::TfToken("in"));
  if (blur_input.HasConnectedSource()) {
    Link input_link;
    if (!core_read_vector3_output(
            blur_input, graph, &input_link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
    {
      return false;
    }
    node.links["in"] = input_link;
  }
  else {
    pxr::GfVec3f value;
    if (!blur_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires finite literal or connected vector3 input 'in'");
      return false;
    }
    node.vector3_inputs["in"] = make_float3(value[0], value[1], value[2]);
  }
  node.inputs["size"] = 0.0f;
  node.string_inputs["filtertype"] = "box";
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Vector3 chain heighttonormal (verbatim from read_vector3_output()'s
 * branch; node preamble above the hook, shared commit tail; the raw literal
 * map-lookup reads are converted to checked finds). --- */

bool read_vector3_heighttonormal_shader(const pxr::UsdShadeShader &source,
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
  std::unordered_set<string> input_names;
  for (const pxr::UsdShadeInput &input : source.GetInputs()) {
    input_names.insert(input.GetBaseName().GetString());
  }
  const std::unordered_set<string> allowed_inputs = {"in", "scale", "texcoord"};
  std::unordered_set<string> output_names;
  for (const pxr::UsdShadeOutput &output : source.GetOutputs()) {
    output_names.insert(output.GetBaseName().GetString());
  }
  const pxr::UsdShadeInput height = source.GetInput(pxr::TfToken("in"));
  const pxr::UsdShadeInput scale = source.GetInput(pxr::TfToken("scale"));
  const pxr::UsdShadeInput texcoord = source.GetInput(pxr::TfToken("texcoord"));
  const auto has_only_defaultable_inputs = [&]() {
    return std::all_of(input_names.begin(), input_names.end(), [&](const string &name) {
      return allowed_inputs.contains(name);
    });
  };
  if (!has_only_defaultable_inputs() || output_names != std::unordered_set<string>{"out"} ||
      (height && height.GetTypeName() != pxr::SdfValueTypeNames->Float) ||
      (scale && scale.GetTypeName() != pxr::SdfValueTypeNames->Float) ||
      (texcoord && texcoord.GetTypeName() != pxr::SdfValueTypeNames->Float2) ||
      !core_is_usd_vector3_type(source.GetOutput(pxr::TfToken("out")).GetTypeName()))
  {
    core_set_error(ctx.error_message,
                   nodedef + " does not match its supported MaterialX signature");
    return false;
  }
  if (height && height.GetAttr().GetNumTimeSamples() != 0) {
    core_set_error(ctx.error_message, nodedef + " input 'in' does not support time samples");
    return false;
  }
  if (!height) {
    /* stdlib_defs.mtlx declares the omitted height default as 0.0. */
    node.inputs["in"] = 0.0f;
  }
  else if (height.HasConnectedSource()) {
    Link height_link;
    std::unordered_set<string> active_float_shaders;
    std::unordered_map<string, string> emitted_float_shaders;
    std::unordered_map<string, string> emitted_color4_shaders;
    if (!core_read_float_output(height,
                                graph,
                                &height_link,
                                &active_float_shaders,
                                &emitted_float_shaders,
                                &emitted_color4_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
    {
      return false;
    }
    if (height_link.type != Type::Float) {
      core_set_error(ctx.error_message, nodedef + " input 'in' must connect to a float output");
      return false;
    }
    const auto height_source = std::find_if(
        graph->nodes.begin(), graph->nodes.end(), [&](const Node &candidate) {
          return candidate.name == height_link.source_node;
        });
    const float *height_value = height_source != graph->nodes.end() ?
                                    [&]() -> const float * {
                                      const auto found = height_source->inputs.find("value");
                                      return found == height_source->inputs.end() ?
                                                 nullptr :
                                                 &found->second;
                                    }() :
                                    nullptr;
    if (height_source != graph->nodes.end() && height_source->nodedef == constant_float_id &&
        (!height_source->links.empty() || height_source->inputs.size() != 1 ||
         height_value == nullptr || !std::isfinite(*height_value)))
    {
      /* Only a finite literal-valued constant height (zero derivatives ->
       * exact flat normal) is admitted. */
      core_set_error(ctx.error_message,
                     nodedef + " requires a finite literal-valued ND_constant_float height source");
      return false;
    }
    node.links["in"] = height_link;
  }
  else {
    if (height.GetAttr().HasAuthoredConnections()) {
      core_set_error(ctx.error_message, nodedef + " input 'in' has an unsupported connection");
      return false;
    }
    if (!height.GetAttr().HasAuthoredValueOpinion()) {
      /* stdlib_defs.mtlx declares the omitted height default as 0.0. */
      node.inputs["in"] = 0.0f;
    }
    else {
      const bool read_literal = height.Get(&node.inputs["in"]);
      const auto literal = node.inputs.find("in");
      if (!read_literal || literal == node.inputs.end() || !std::isfinite(literal->second)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires finite literal or connected float input 'in'");
        return false;
      }
    }
  }
  if (scale && scale.GetAttr().GetNumTimeSamples() != 0) {
    core_set_error(ctx.error_message, nodedef + " scale does not support time samples");
    return false;
  }
  if (scale && scale.HasConnectedSource()) {
    /* Connected scale: mx_heighttonormal multiplies the height derivatives by
     * scale and never differentiates it, and the native kernel loads Scale as
     * a plain float socket. */
    std::unordered_set<string> active_scale_shaders;
    std::unordered_map<string, string> emitted_scale_shaders;
    std::unordered_map<string, string> emitted_scale_color4_shaders;
    Link scale_link;
    if (!core_read_float_output(scale,
                                graph,
                                &scale_link,
                                &active_scale_shaders,
                                &emitted_scale_shaders,
                                &emitted_scale_color4_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
    {
      return false;
    }
    if (scale_link.type != Type::Float) {
      core_set_error(ctx.error_message,
                     nodedef + " input 'scale' must connect to a float output");
      return false;
    }
    node.links["scale"] = scale_link;
  }
  else if (scale && scale.GetAttr().HasAuthoredConnections()) {
    core_set_error(ctx.error_message,
                   nodedef + " requires literal finite scale without connections");
    return false;
  }
  else if (!scale || !scale.GetAttr().HasAuthoredValueOpinion()) {
    /* stdlib_defs.mtlx declares the omitted scale default as 1.0. */
    node.inputs["scale"] = 1.0f;
  }
  else {
    const bool read_literal = scale.Get(&node.inputs["scale"]);
    const auto literal = node.inputs.find("scale");
    if (!read_literal || literal == node.inputs.end() || !std::isfinite(literal->second)) {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite scale without connections");
      return false;
    }
  }

  if (texcoord && texcoord.GetAttr().GetNumTimeSamples() != 0) {
    core_set_error(ctx.error_message, nodedef + " texcoord does not support time samples");
    return false;
  }
  Link texcoord_link;
  if (texcoord && texcoord.GetAttr().HasAuthoredConnections()) {
    if (!texcoord.HasConnectedSource()) {
      core_set_error(ctx.error_message,
                     nodedef + " texcoord has an unsupported or dangling connection");
      return false;
    }
    std::unordered_set<string> active_vector2_shaders;
    if (!core_read_vector2_output(texcoord,
                                  graph,
                                  &texcoord_link,
                                  &active_vector2_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
    {
      return false;
    }
  }
  else {
    Node coordinate;
    coordinate.name = core_unique_node_name(
        *graph, source.GetPrim().GetName().GetString() + ".texcoord", path + ".texcoord");
    coordinate.outputs["out"] = Type::Vector2;
    if (!texcoord || !texcoord.GetAttr().HasAuthoredValueOpinion()) {
      /* MaterialX's defaultgeomprop UV0 resolves to the renderer's default `st` UV set. */
      coordinate.nodedef = geompropvalue_vector2_id;
      coordinate.string_inputs["geomprop"] = core_texcoord_attribute_name(0);
    }
    else {
      pxr::GfVec2f value;
      if (!texcoord.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
        core_set_error(ctx.error_message, nodedef + " texcoord must be a finite literal vector2");
        return false;
      }
      coordinate.nodedef = constant_vector2_id;
      coordinate.vector2_inputs["value"] = make_float2(value[0], value[1]);
    }
    texcoord_link = {coordinate.name, "out", Type::Vector2};
    graph->nodes.push_back(std::move(coordinate));
  }
  node.links["texcoord"] = texcoord_link;
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* The registry entry: each typed chain's blur branch plus the vector3
 * heighttonormal branch and the float chain's heighttonormal rejection,
 * dispatched by the calling chain's output type. A family id reaching a chain
 * that had no branch for it fell through to that chain's unsupported-node
 * tail; the per-type else arms reproduce those tails verbatim. */
bool read_convolution(const pxr::UsdShadeShader &source,
                      const string &nodedef,
                      const string &shader_path,
                      const Type output_type,
                      const ReadContext &ctx,
                      Link *result)
{
  switch (output_type) {
    case Type::Vector4:
      if (nodedef == blur_vector4_id) {
        return read_vector4_blur_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(
          ctx.error_message,
          "MaterialX Vector4 node '" + nodedef +
              "' is not a supported native Vector4 lowerer (only constants, attributes, "
              "contrast, combine/separate channel nodes, and float/bool/int conversion adapters "
              "are implemented)");
      return false;
    case Type::Color4:
      if (nodedef == blur_color4_id) {
        return read_color4_blur_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX Color4 input requires ND_image_color4 or a supported "
                            "color4 operation, got ") +
                         nodedef);
      return false;
    case Type::Color3:
      if (nodedef == blur_color3_id) {
        return read_color3_blur_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector2:
      if (nodedef == blur_vector2_id) {
        return read_vector2_blur_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
                         nodedef);
      return false;
    case Type::Float:
      if (nodedef == blur_float_id) {
        return read_float_blur_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == heighttonormal_vector3_id) {
        core_set_error(ctx.error_message,
                       "ND_heighttonormal_vector3 requires derivative/Sobel texture sampling not "
                       "available "
                       "in this MaterialX-to-Cycles lowering path");
        return false;
      }
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
                         nodedef);
      return false;
    case Type::Vector3:
      if (nodedef == blur_vector3_id) {
        return read_vector3_blur_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == heighttonormal_vector3_id) {
        return read_vector3_heighttonormal_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX vector input requires a supported vector3 node, got ") +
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

void register_convolution_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_convolution};
  for (const char *id : {blur_float_id,
                         blur_color3_id,
                         blur_color4_id,
                         blur_vector2_id,
                         blur_vector3_id,
                         blur_vector4_id,
                         heighttonormal_vector3_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
