/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include "materialx/graph.h"

#include "util/math.h"

#include <cmath>

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX value-surface readers (the UsdShade mirror of lower_logic.cpp's
 * constant/convert surface plus lower_extract.cpp's extract readers): the
 * typed constants, the typed and generic <convert>s, frame/time, and the
 * extract index readers. The matrix33/matrix44 dot and constant reader
 * branches STAY in usdshade_reader.cpp: they read the matrix chains'
 * literal-dot resolution prologue locals, which the registry hook cannot
 * pass (their lowering moved to lower_logic.cpp). */
constexpr const char *frame_float_id = "ND_frame_float";
constexpr const char *time_float_id = "ND_time_float";
constexpr const char *constant_float_id = "ND_constant_float";
constexpr const char *constant_vector2_id = "ND_constant_vector2";
constexpr const char *constant_vector3_id = "ND_constant_vector3";
constexpr const char *constant_vector4_id = "ND_constant_vector4";
constexpr const char *constant_color3_id = "ND_constant_color3";
constexpr const char *constant_color4_id = "ND_constant_color4";
constexpr const char *extract_color3_id = "ND_extract_color3";
constexpr const char *extract_color4_id = "ND_extract_color4";
constexpr const char *extract_vector2_id = "ND_extract_vector2";
constexpr const char *extract_vector3_id = "ND_extract_vector3";
constexpr const char *extract_vector4_id = "ND_extract_vector4";
constexpr const char *convert_generic_id = "ND_convert";
constexpr const char *convert_boolean_float_id = "ND_convert_boolean_float";
constexpr const char *convert_integer_float_id = "ND_convert_integer_float";
constexpr const char *convert_float_color3_id = "ND_convert_float_color3";
constexpr const char *convert_boolean_color3_id = "ND_convert_boolean_color3";
constexpr const char *convert_integer_color3_id = "ND_convert_integer_color3";
constexpr const char *convert_vector4_color3_id = "ND_convert_vector4_color3";
constexpr const char *convert_vector3_color3_id = "ND_convert_vector3_color3";
constexpr const char *convert_vector2_color3_id = "ND_convert_vector2_color3";
/* Emitted by the generic <convert>'s color4 arm; its own direct branch is
 * not part of this family. */
constexpr const char *convert_color4_color3_id = "ND_convert_color4_color3";
constexpr const char *convert_float_vector2_id = "ND_convert_float_vector2";
constexpr const char *convert_boolean_vector2_id = "ND_convert_boolean_vector2";
constexpr const char *convert_integer_vector2_id = "ND_convert_integer_vector2";
constexpr const char *convert_vector3_vector2_id = "ND_convert_vector3_vector2";
constexpr const char *convert_vector4_vector2_id = "ND_convert_vector4_vector2";
constexpr const char *convert_color3_vector2_id = "ND_convert_color3_vector2";
constexpr const char *convert_float_vector3_id = "ND_convert_float_vector3";
constexpr const char *convert_boolean_vector3_id = "ND_convert_boolean_vector3";
constexpr const char *convert_integer_vector3_id = "ND_convert_integer_vector3";
constexpr const char *convert_vector2_vector3_id = "ND_convert_vector2_vector3";
constexpr const char *convert_vector4_vector3_id = "ND_convert_vector4_vector3";
constexpr const char *convert_color3_vector3_id = "ND_convert_color3_vector3";
constexpr const char *convert_float_vector4_id = "ND_convert_float_vector4";
constexpr const char *convert_boolean_vector4_id = "ND_convert_boolean_vector4";
constexpr const char *convert_integer_vector4_id = "ND_convert_integer_vector4";
constexpr const char *convert_vector3_vector4_id = "ND_convert_vector3_vector4";
constexpr const char *convert_vector2_vector4_id = "ND_convert_vector2_vector4";
constexpr const char *convert_color3_vector4_id = "ND_convert_color3_vector4";

/* --- Float chain branches (members of the chain's recorded else-if
 * section: each commits through the section's shared memoizing tail,
 * reproduced here through the float_emitted members). --- */

bool read_frame_time_float_shader(const pxr::UsdShadeShader &source,
                                  const string &nodedef,
                                  const string &shader_path,
                                  const ReadContext &ctx,
                                  Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  if (!core_shader_has_exact_signature(source,
                                       nodedef == frame_float_id ?
                                           std::initializer_list<const char *>({}) :
                                           std::initializer_list<const char *>({"fps"}),
                                       {"out"},
                                       ctx.error_message) ||
      source.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Float)
  {
    core_set_error(ctx.error_message, nodedef + " does not match its exact MaterialX signature");
    return false;
  }
  if (nodedef == time_float_id) {
    const pxr::UsdShadeInput fps = source.GetInput(pxr::TfToken("fps"));
    std::unordered_set<string> active_fps_shaders;
    std::unordered_map<string, string> emitted_fps_shaders;
    std::unordered_map<string, string> emitted_fps_color4_shaders;
    /* 'fps' is a finite literal XOR a connected float (batch 9). */
    if (!fps || fps.GetTypeName() != pxr::SdfValueTypeNames->Float ||
        !core_read_float_operand(source,
                                 nodedef,
                                 "fps",
                                 graph,
                                 &node,
                                 &active_fps_shaders,
                                 &emitted_fps_shaders,
                                 &emitted_fps_color4_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
    {
      core_set_error(ctx.error_message,
                     "ND_time_float requires a finite literal or connected float 'fps' input");
      return false;
    }
  }
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_extract_float_shader(const pxr::UsdShadeShader &source,
                               const string &nodedef,
                               const string &shader_path,
                               const ReadContext &ctx,
                               Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  if (nodedef == extract_color3_id) {
    const pxr::UsdShadeInput index_input = source.GetInput(pxr::TfToken("index"));
    if (!index_input || index_input.GetTypeName() != pxr::SdfValueTypeNames->Int ||
        index_input.HasConnectedSource() || !index_input.Get(&node.int_inputs["index"]) ||
        node.int_inputs["index"] < 0 || node.int_inputs["index"] > 2)
    {
      core_set_error(ctx.error_message, "ND_extract_color3 'index' must be a literal 0, 1, or 2");
      return false;
    }
    std::unordered_set<string> active_color_shaders;
    if (!core_read_color3_operand(source,
                                  nodedef,
                                  "in",
                                  graph,
                                  &node,
                                  &active_color_shaders,
                                  ctx.emitted_color4_shaders,
                                  0,
                                  ctx.error_message))
    {
      return false;
    }
  }
  else if (nodedef == extract_color4_id) {
    const pxr::UsdShadeInput index_input = source.GetInput(pxr::TfToken("index"));
    if (!index_input || index_input.GetTypeName() != pxr::SdfValueTypeNames->Int ||
        index_input.HasConnectedSource() || !index_input.Get(&node.int_inputs["index"]) ||
        node.int_inputs["index"] < 0 || node.int_inputs["index"] > 3)
    {
      core_set_error(ctx.error_message,
                     "ND_extract_color4 'index' must be a literal 0, 1, 2, or 3");
      return false;
    }
    const pxr::UsdShadeInput input_value = source.GetInput(pxr::TfToken("in"));
    if (!input_value || input_value.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
      core_set_error(ctx.error_message, "ND_extract_color4 requires color4 input 'in'");
      return false;
    }
    if (input_value.HasConnectedSource()) {
      Link color4_source;
      std::unordered_set<string> active_color4_shaders;
      if (!core_read_color4_output(input_value,
                                   graph,
                                   &color4_source,
                                   &active_color4_shaders,
                                   ctx.emitted_color4_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message))
      {
        return false;
      }
      node.links["in"] = color4_source;
    }
    else {
      pxr::GfVec4f value;
      if (!input_value.Get(&value) || !core_color4_is_finite(value)) {
        core_set_error(ctx.error_message,
                       "ND_extract_color4 requires literal finite or connected color4 input 'in'");
        return false;
      }
      node.float4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
    }
  }
  else if (nodedef == extract_vector3_id) {
    const pxr::UsdShadeInput index_input = source.GetInput(pxr::TfToken("index"));
    if (!index_input || index_input.GetTypeName() != pxr::SdfValueTypeNames->Int ||
        index_input.HasConnectedSource() || !index_input.Get(&node.int_inputs["index"]) ||
        node.int_inputs["index"] < 0 || node.int_inputs["index"] > 2)
    {
      core_set_error(ctx.error_message, "ND_extract_vector3 'index' must be a literal 0, 1, or 2");
      return false;
    }
    std::unordered_set<string> active_vector_shaders;
    if (!core_read_vector3_operand(
            source, nodedef, "in", graph, &node, &active_vector_shaders, 0, ctx.error_message))
    {
      return false;
    }
  }
  else if (nodedef == extract_vector2_id) {
    const pxr::UsdShadeInput index_input = source.GetInput(pxr::TfToken("index"));
    if (!index_input || index_input.GetTypeName() != pxr::SdfValueTypeNames->Int ||
        index_input.HasConnectedSource() || !index_input.Get(&node.int_inputs["index"]) ||
        node.int_inputs["index"] < 0 || node.int_inputs["index"] > 1)
    {
      core_set_error(ctx.error_message, "ND_extract_vector2 'index' must be a literal 0 or 1");
      return false;
    }
    std::unordered_set<string> active_vector2_shaders;
    if (!core_read_vector2_operand(
            source, nodedef, "in", graph, &node, &active_vector2_shaders, 0, ctx.error_message))
    {
      return false;
    }
  }
  else {
    const pxr::UsdShadeInput index_input = source.GetInput(pxr::TfToken("index"));
    if (!index_input || index_input.GetTypeName() != pxr::SdfValueTypeNames->Int ||
        index_input.HasConnectedSource() || !index_input.Get(&node.int_inputs["index"]) ||
        node.int_inputs["index"] < 0 || node.int_inputs["index"] > 3)
    {
      core_set_error(ctx.error_message,
                     "ND_extract_vector4 'index' must be a literal 0, 1, 2, or 3");
      return false;
    }
    const pxr::UsdShadeInput input_value = source.GetInput(pxr::TfToken("in"));
    if (!input_value || input_value.GetTypeName() != pxr::SdfValueTypeNames->Float4) {
      core_set_error(ctx.error_message, "ND_extract_vector4 requires vector4 input 'in'");
      return false;
    }
    if (input_value.HasConnectedSource()) {
      Link vector_source;
      std::unordered_set<string> active_vector4_shaders;
      std::unordered_map<string, string> emitted_vector4_shaders;
      if (!core_read_vector4_output(input_value,
                                    graph,
                                    &vector_source,
                                    &active_vector4_shaders,
                                    &emitted_vector4_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
      {
        return false;
      }
      node.links["in"] = vector_source;
    }
    else {
      pxr::GfVec4f value;
      if (!input_value.Get(&value) || !core_color4_is_finite(value)) {
        core_set_error(
            ctx.error_message,
            "ND_extract_vector4 requires literal finite or connected vector4 input 'in'");
        return false;
      }
      node.vector4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
    }
  }
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_constant_float_shader(const pxr::UsdShadeShader &source,
                                const string &nodedef,
                                const string &shader_path,
                                const ReadContext &ctx,
                                Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken("value"));
  if (value_input && value_input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
    core_set_error(ctx.error_message, "ND_constant_float requires float value");
    return false;
  }
  if (!core_shader_has_exact_signature(source,
                                       value_input ?
                                           std::initializer_list<const char *>{"value"} :
                                           std::initializer_list<const char *>{},
                                       {"out"},
                                       ctx.error_message))
  {
    return false;
  }
  if (value_input && value_input.GetAttr().GetNumTimeSamples() != 0) {
    core_set_error(ctx.error_message, "MaterialX constant value does not support time samples");
    return false;
  }
  if (value_input && core_composed_connection_count(value_input.GetAttr()) != 0 &&
      !value_input.HasConnectedSource())
  {
    core_set_error(ctx.error_message, "ND_constant_float has an unresolved value connection");
    return false;
  }
  if (value_input && value_input.HasConnectedSource()) {
    if (value_input.GetAttr().HasAuthoredValueOpinion()) {
      core_set_error(ctx.error_message, "ND_constant_float has ambiguous value and connection");
      return false;
    }
    Link value;
    if (!core_read_float_output(value_input,
                                graph,
                                &value,
                                ctx.active_shaders,
                                ctx.float_emitted_shaders,
                                ctx.emitted_color4_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
    {
      return false;
    }
    node.links["value"] = value;
  }
  else if (!value_input || !value_input.GetAttr().HasAuthoredValueOpinion()) {
    if (value_input && core_composed_connection_count(value_input.GetAttr()) != 0) {
      core_set_error(ctx.error_message, "ND_constant_float has an unresolved value connection");
      return false;
    }
    node.inputs["value"] = 0.0f;
  }
  else if (!value_input.Get(&node.inputs["value"]) || !std::isfinite(node.inputs["value"])) {
    core_set_error(ctx.error_message, "ND_constant_float requires finite float value");
    return false;
  }
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_convert_scalar_float_shader(const pxr::UsdShadeShader &source,
                                      const string &nodedef,
                                      const string &shader_path,
                                      const ReadContext &ctx,
                                      Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  const pxr::UsdShadeInput convert_input = source.GetInput(pxr::TfToken("in"));
  bool sdk_default = false;
  if (nodedef == convert_integer_float_id &&
      !core_inspect_convert3_sdk_default(source, nodedef, &sdk_default, ctx.error_message))
  {
    return false;
  }
  if (sdk_default) {
    node.int_inputs["in"] = 0;
  }
  else if (convert_input && !convert_input.HasConnectedSource()) {
    if (nodedef == convert_boolean_float_id || nodedef == convert_boolean_vector2_id ||
        nodedef == convert_boolean_vector3_id)
    {
      bool value;
      if (convert_input.GetTypeName() != pxr::SdfValueTypeNames->Bool ||
          !convert_input.Get(&value))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal or connected boolean input 'in'");
        return false;
      }
      node.int_inputs["in"] = value ? 1 : 0;
    }
    else {
      int value;
      if (convert_input.GetTypeName() != pxr::SdfValueTypeNames->Int ||
          !convert_input.Get(&value))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal or connected integer input 'in'");
        return false;
      }
      node.int_inputs["in"] = value;
    }
  }
  else {
    Link value;
    if (nodedef == convert_boolean_float_id || nodedef == convert_boolean_vector2_id ||
        nodedef == convert_boolean_vector3_id)
    {
      std::unordered_set<string> active_boolean_shaders;
      std::unordered_map<string, string> emitted_boolean_shaders;
      if (!core_read_boolean_output(source.GetInput(pxr::TfToken("in")),
                                    graph,
                                    &value,
                                    &active_boolean_shaders,
                                    &emitted_boolean_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
      {
        return false;
      }
    }
    else {
      std::unordered_set<string> active_integer_shaders;
      std::unordered_map<string, string> emitted_integer_shaders;
      if (!core_read_integer_output(source.GetInput(pxr::TfToken("in")),
                                    graph,
                                    &value,
                                    &active_integer_shaders,
                                    &emitted_integer_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
      {
        return false;
      }
    }
    node.links["in"] = value;
  }
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Vector2 chain branches. The chain's shared commit tail is reproduced
 * at the bottom of each handler. --- */

bool read_constant_vector2_shader(const pxr::UsdShadeShader &source,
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
  const pxr::UsdShadeInput value = source.GetInput(pxr::TfToken("value"));
  pxr::GfVec2f vector;
  if (!value || value.GetTypeName() != pxr::SdfValueTypeNames->Float2 ||
      core_composed_connection_count(value.GetAttr()) != 0 || !value.Get(&vector) ||
      !std::isfinite(vector[0]) || !std::isfinite(vector[1]))
  {
    core_set_error(ctx.error_message, "ND_constant_vector2 requires literal vector2 'value'");
    return false;
  }
  node.vector2_inputs["value"] = make_float2(vector[0], vector[1]);
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_convert_vector_vector2_shader(const pxr::UsdShadeShader &source,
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
  if (nodedef == convert_vector4_vector2_id) {
    std::unordered_set<string> active_vector4_shaders;
    if (!core_read_vector4_operand(source,
                                   nodedef,
                                   "in",
                                   graph,
                                   &node,
                                   &active_vector4_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message))
    {
      return false;
    }
  }
  else {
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
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_convert_scalar_vector2_shader(const pxr::UsdShadeShader &source,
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
  /* Literal-or-connected, same shape as the vector3 converts. graph.cpp's
   * convert validate() accepts exactly one of link-or-literal, lower()
   * broadcasts the scalar into the combine's X/Y (Z forced to 0 for vector2),
   * and the connect pass skips the wire when there is no link. */
  const pxr::UsdShadeInput in2_input = source.GetInput(pxr::TfToken("in"));
  bool sdk_default = false;
  if (nodedef != convert_float_vector2_id &&
      !core_inspect_convert_vector_sdk_default(source, nodedef, &sdk_default, ctx.error_message))
  {
    return false;
  }
  if (sdk_default) {
    node.int_inputs["in"] = 0;
  }
  else if (in2_input && !in2_input.HasConnectedSource()) {
    if (nodedef == convert_float_vector2_id) {
      float literal;
      if (!in2_input.Get(&literal) || !std::isfinite(literal)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires finite literal or connected float 'in'");
        return false;
      }
      node.inputs["in"] = literal;
    }
    else if (nodedef == convert_boolean_vector2_id) {
      bool literal;
      if (!in2_input.Get(&literal)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal or connected boolean 'in'");
        return false;
      }
      node.int_inputs["in"] = literal ? 1 : 0;
    }
    else {
      int literal;
      if (!in2_input.Get(&literal)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal or connected integer 'in'");
        return false;
      }
      node.int_inputs["in"] = literal;
    }
  }
  else {

    Link value;
    if (nodedef == convert_float_vector2_id) {
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      if (!core_read_float_output(source.GetInput(pxr::TfToken("in")),
                                  graph,
                                  &value,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
        return false;
    }
    else if (nodedef == convert_boolean_vector2_id) {
      std::unordered_set<string> active_boolean_shaders;
      std::unordered_map<string, string> emitted_boolean_shaders;
      if (!core_read_boolean_output(source.GetInput(pxr::TfToken("in")),
                                    graph,
                                    &value,
                                    &active_boolean_shaders,
                                    &emitted_boolean_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
        return false;
    }
    else {
      std::unordered_set<string> active_integer_shaders;
      std::unordered_map<string, string> emitted_integer_shaders;
      if (!core_read_integer_output(source.GetInput(pxr::TfToken("in")),
                                    graph,
                                    &value,
                                    &active_integer_shaders,
                                    &emitted_integer_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
        return false;
    }
    node.links["in"] = value;
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_convert_color3_vector2_shader(const pxr::UsdShadeShader &source,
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
  /* Literal-or-connected. lower() and the connect pass already handle the
   * literal for this family (shared with convert_color3_vector3); only the
   * reader still demanded a connection. */
  std::unordered_set<string> active_color_shaders;
  std::unordered_map<string, string> emitted_c3v2_color4_shaders;
  if (!core_read_color3_operand(source,
                                nodedef,
                                "in",
                                graph,
                                &node,
                                &active_color_shaders,
                                &emitted_c3v2_color4_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
  {
    return false;
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Vector3 chain branches. --- */

bool read_constant_vector3_shader(const pxr::UsdShadeShader &source,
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
  const pxr::UsdShadeInput value = source.GetInput(pxr::TfToken("value"));
  pxr::GfVec3f vector;
  if (!value || !core_is_usd_vector3_type(value.GetTypeName()) ||
      core_composed_connection_count(value.GetAttr()) != 0 || !value.Get(&vector) ||
      !std::isfinite(vector[0]) || !std::isfinite(vector[1]) || !std::isfinite(vector[2]))
  {
    core_set_error(ctx.error_message, "ND_constant_vector3 requires literal vector3 'value'");
    return false;
  }
  node.vector3_inputs["value"] = make_float3(vector[0], vector[1], vector[2]);
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_convert_vector2_vector3_shader(const pxr::UsdShadeShader &source,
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
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_convert_vector4_vector3_shader(const pxr::UsdShadeShader &source,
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
  std::unordered_set<string> active_vector4_shaders;
  if (!core_read_vector4_operand(source,
                                 nodedef,
                                 "in",
                                 graph,
                                 &node,
                                 &active_vector4_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
  {
    return false;
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_convert_color3_vector3_shader(const pxr::UsdShadeShader &source,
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
  std::unordered_set<string> active_color_shaders;
  std::unordered_map<string, string> emitted_convert_color4_shaders;
  if (!core_read_color3_operand(source,
                                nodedef,
                                "in",
                                graph,
                                &node,
                                &active_color_shaders,
                                &emitted_convert_color4_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
  {
    return false;
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_convert_scalar_vector3_shader(const pxr::UsdShadeShader &source,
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
  /* Literal-or-connected. A scalar convert operand is very often authored as
   * a plain value, and requiring a connection rejected the whole family at
   * admission. Booleans and integers land in int_inputs, floats in inputs;
   * graph.cpp's convert validate() accepts exactly one of link-or-literal and
   * lower() broadcasts the literal across the components. */
  const pxr::UsdShadeInput in_input = source.GetInput(pxr::TfToken("in"));
  const bool literal_operand = in_input && !in_input.HasConnectedSource();
  bool sdk_default = false;
  if (nodedef != convert_float_vector3_id &&
      !core_inspect_convert_vector_sdk_default(source, nodedef, &sdk_default, ctx.error_message))
  {
    return false;
  }
  if (sdk_default) {
    node.int_inputs["in"] = 0;
  }
  else if (literal_operand) {
    if (nodedef == convert_float_vector3_id) {
      float literal;
      if (!in_input.Get(&literal) || !std::isfinite(literal)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires finite literal or connected float 'in'");
        return false;
      }
      node.inputs["in"] = literal;
    }
    else if (nodedef == convert_boolean_vector3_id) {
      bool literal;
      if (!in_input.Get(&literal)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal or connected boolean 'in'");
        return false;
      }
      node.int_inputs["in"] = literal ? 1 : 0;
    }
    else {
      int literal;
      if (!in_input.Get(&literal)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal or connected integer 'in'");
        return false;
      }
      node.int_inputs["in"] = literal;
    }
  }
  else {

    Link value;
    if (nodedef == convert_float_vector3_id) {
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      if (!core_read_float_output(source.GetInput(pxr::TfToken("in")),
                                  graph,
                                  &value,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
        return false;
    }
    else if (nodedef == convert_boolean_vector3_id) {
      std::unordered_set<string> active_boolean_shaders;
      std::unordered_map<string, string> emitted_boolean_shaders;
      if (!core_read_boolean_output(source.GetInput(pxr::TfToken("in")),
                                    graph,
                                    &value,
                                    &active_boolean_shaders,
                                    &emitted_boolean_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
        return false;
    }
    else {
      std::unordered_set<string> active_integer_shaders;
      std::unordered_map<string, string> emitted_integer_shaders;
      if (!core_read_integer_output(source.GetInput(pxr::TfToken("in")),
                                    graph,
                                    &value,
                                    &active_integer_shaders,
                                    &emitted_integer_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
        return false;
    }
    node.links["in"] = value;
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Vector4 chain branches (self-contained bodies: each creates its own
 * node and memoizes through the chain's emitted map). --- */

bool read_constant_vector4_shader(const pxr::UsdShadeShader &source_shader,
                                  const string & /*nodedef*/,
                                  const string &shader_path,
                                  const ReadContext &ctx,
                                  Link *result)
{
  Graph *graph = ctx.graph;
  pxr::GfVec4f value;
  if (!core_read_constant_vector4_output(source_shader, &value, ctx.error_message)) {
    return false;
  }
  Node constant;
  constant.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  constant.nodedef = constant_vector4_id;
  constant.vector4_inputs["value"] = make_float4(value[0], value[1], value[2], value[3]);
  constant.outputs["out"] = Type::Vector4;
  *result = {constant.name, "out", Type::Vector4};
  ctx.emitted_shaders->emplace(shader_path, constant.name);
  graph->nodes.push_back(std::move(constant));
  return true;
}

bool read_convert_vector_color_vector4_shader(const pxr::UsdShadeShader &source_shader,
                                              const string &nodedef,
                                              const string &shader_path,
                                              const ReadContext &ctx,
                                              Link *result)
{
  Graph *graph = ctx.graph;
  Node convert;
  convert.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  convert.nodedef = nodedef;
  if (nodedef == convert_color3_vector4_id) {
    std::unordered_set<string> active_color3_shaders;
    std::unordered_map<string, string> emitted_color4_shaders;
    if (!core_read_color3_operand(source_shader,
                                  nodedef,
                                  "in",
                                  graph,
                                  &convert,
                                  &active_color3_shaders,
                                  &emitted_color4_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
    {
      return false;
    }
  }
  else if (nodedef == convert_vector2_vector4_id) {
    std::unordered_set<string> active_vector2_shaders;
    if (!core_read_vector2_operand(source_shader,
                                   nodedef,
                                   "in",
                                   graph,
                                   &convert,
                                   &active_vector2_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message))
    {
      return false;
    }
  }
  else {
    std::unordered_set<string> active_vector3_shaders;
    if (!core_read_vector3_operand(source_shader,
                                   nodedef,
                                   "in",
                                   graph,
                                   &convert,
                                   &active_vector3_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message))
    {
      return false;
    }
  }
  if (!source_shader.GetOutput(pxr::TfToken("out")) ||
      source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
          pxr::SdfValueTypeNames->Float4)
  {
    return false;
  }
  convert.outputs["out"] = Type::Vector4;
  *result = {convert.name, "out", Type::Vector4};
  ctx.emitted_shaders->emplace(shader_path, convert.name);
  graph->nodes.push_back(std::move(convert));
  return true;
}

bool read_convert_scalar_vector4_shader(const pxr::UsdShadeShader &source_shader,
                                        const string &nodedef,
                                        const string &shader_path,
                                        const ReadContext &ctx,
                                        Link *result)
{
  Graph *graph = ctx.graph;
  /* Literal-or-connected. graph.cpp's convert validate() accepts exactly one
   * of link-or-literal, lower() broadcasts the scalar across all four
   * components, and the connect pass skips the wire when there is no link. */
  const pxr::UsdShadeInput v4_in = source_shader.GetInput(pxr::TfToken("in"));
  if (v4_in && !v4_in.HasConnectedSource()) {
    Node convert;
    convert.name = core_unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    convert.nodedef = nodedef;
    if (nodedef == convert_float_vector4_id) {
      /* MaterialX defines an unvalued Float input as zero. An authored
       * value must still be a finite, unsampled literal. */
      float literal = 0.0f;
      const pxr::UsdAttribute attr = v4_in.GetAttr();
      if (v4_in.GetTypeName() != pxr::SdfValueTypeNames->Float ||
          attr.GetNumTimeSamples() != 0 || attr.HasAuthoredConnections() ||
          (attr.HasAuthoredValueOpinion() && !v4_in.Get(&literal)) || !std::isfinite(literal))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires finite literal or connected float 'in'");
        return false;
      }
      convert.inputs["in"] = literal;
    }
    else if (nodedef == convert_boolean_vector4_id) {
      bool literal = false;
      const pxr::UsdAttribute attr = v4_in.GetAttr();
      if (v4_in.GetTypeName() != pxr::SdfValueTypeNames->Bool || attr.GetNumTimeSamples() != 0 ||
          attr.HasAuthoredConnections() ||
          (attr.HasAuthoredValueOpinion() && !v4_in.Get(&literal)))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal or connected boolean 'in'");
        return false;
      }
      convert.int_inputs["in"] = literal ? 1 : 0;
    }
    else {
      int literal = 0;
      const pxr::UsdAttribute attr = v4_in.GetAttr();
      if (v4_in.GetTypeName() != pxr::SdfValueTypeNames->Int || attr.GetNumTimeSamples() != 0 ||
          attr.HasAuthoredConnections() ||
          (attr.HasAuthoredValueOpinion() && !v4_in.Get(&literal)))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal or connected integer 'in'");
        return false;
      }
      convert.int_inputs["in"] = literal;
    }
    convert.outputs["out"] = Type::Vector4;
    *result = {convert.name, "out", Type::Vector4};
    ctx.emitted_shaders->emplace(shader_path, convert.name);
    graph->nodes.push_back(std::move(convert));
    return true;
  }

  Link source;
  if (nodedef == convert_float_vector4_id) {
    std::unordered_set<string> active_float_shaders;
    std::unordered_map<string, string> emitted_float_shaders;
    if (!core_read_float_output(source_shader.GetInput(pxr::TfToken("in")),
                                graph,
                                &source,
                                &active_float_shaders,
                                &emitted_float_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
    {
      return false;
    }
  }
  else if (nodedef == convert_boolean_vector4_id) {
    std::unordered_set<string> active_boolean_shaders;
    std::unordered_map<string, string> emitted_boolean_shaders;
    if (!core_read_boolean_output(source_shader.GetInput(pxr::TfToken("in")),
                                  graph,
                                  &source,
                                  &active_boolean_shaders,
                                  &emitted_boolean_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
    {
      return false;
    }
  }
  else {
    std::unordered_set<string> active_integer_shaders;
    std::unordered_map<string, string> emitted_integer_shaders;
    if (!core_read_integer_output(source_shader.GetInput(pxr::TfToken("in")),
                                  graph,
                                  &source,
                                  &active_integer_shaders,
                                  &emitted_integer_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
    {
      return false;
    }
  }
  Node convert;
  convert.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  convert.nodedef = nodedef;
  convert.links["in"] = source;
  convert.outputs["out"] = Type::Vector4;
  *result = {convert.name, "out", Type::Vector4};
  ctx.emitted_shaders->emplace(shader_path, convert.name);
  graph->nodes.push_back(std::move(convert));
  return true;
}

/* --- Color4 chain branch. --- */

bool read_constant_color4_shader(const pxr::UsdShadeShader &source_shader,
                                 const string & /*nodedef*/,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  Node constant;
  constant.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  constant.nodedef = constant_color4_id;
  const pxr::UsdShadeInput value_input = source_shader.GetInput(pxr::TfToken("value"));
  if (value_input && value_input.GetTypeName() == pxr::SdfValueTypeNames->Color4f &&
      value_input.HasConnectedSource())
  {
    if (value_input.GetAttr().HasAuthoredValueOpinion() ||
        value_input.GetAttr().GetNumTimeSamples() != 0 ||
        !core_shader_has_exact_signature(source_shader, {"value"}, {"out"}, ctx.error_message))
    {
      core_set_error(ctx.error_message,
                     "ND_constant_color4 requires one unambiguous color4 value");
      return false;
    }
    Link value;
    if (!core_read_color4_output(value_input,
                                 graph,
                                 &value,
                                 ctx.active_shaders,
                                 ctx.emitted_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
    {
      return false;
    }
    constant.links["value"] = value;
  }
  else {
    pxr::GfVec4f value;
    if (!core_read_constant_color4_output(source_shader, &value, ctx.error_message)) {
      return false;
    }
    constant.float4_inputs["value"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  constant.outputs["out"] = Type::Color4;
  *result = {constant.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, constant.name);
  graph->nodes.push_back(std::move(constant));
  return true;
}

/* --- Color3 chain branches (self-contained bodies; the chain keeps no
 * color3 memo, only the color4 recursion map it wires through ctx). --- */

bool read_constant_color3_shader(const pxr::UsdShadeShader &source_shader,
                                 const string & /*nodedef*/,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  const pxr::UsdShadeInput value_input = source_shader.GetInput(pxr::TfToken("value"));
  if (value_input && value_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
    core_set_error(ctx.error_message, "ND_constant_color3 requires color3 value");
    return false;
  }
  if (!core_shader_has_exact_signature(source_shader,
                                       value_input ?
                                           std::initializer_list<const char *>{"value"} :
                                           std::initializer_list<const char *>{},
                                       {"out"},
                                       ctx.error_message))
  {
    return false;
  }
  Node color;
  color.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  color.nodedef = constant_color3_id;
  if (value_input && value_input.GetAttr().GetNumTimeSamples() != 0) {
    core_set_error(ctx.error_message, "MaterialX constant value does not support time samples");
    return false;
  }
  if (value_input && value_input.GetAttr().HasAuthoredConnections() &&
      !value_input.HasConnectedSource())
  {
    core_set_error(ctx.error_message, "ND_constant_color3 has an unresolved value connection");
    return false;
  }
  if (value_input && value_input.HasConnectedSource()) {
    if (value_input.GetAttr().HasAuthoredValueOpinion()) {
      core_set_error(ctx.error_message, "ND_constant_color3 has ambiguous value and connection");
      return false;
    }
    Link value;
    if (!core_read_color_output(
            value_input, graph, &value, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
    {
      return false;
    }
    color.links["value"] = value;
  }
  else if (!value_input || !value_input.GetAttr().HasAuthoredValueOpinion()) {
    if (value_input && value_input.GetAttr().HasAuthoredConnections()) {
      core_set_error(ctx.error_message, "ND_constant_color3 has an unresolved value connection");
      return false;
    }
    color.color3_inputs["value"] = zero_float3();
  }
  else {
    pxr::GfVec3f value;
    if (!value_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      core_set_error(ctx.error_message, "ND_constant_color3 requires finite color3 value");
      return false;
    }
    color.color3_inputs["value"] = make_float3(value[0], value[1], value[2]);
  }
  color.outputs["out"] = Type::Color3;
  *result = {color.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(color));
  return true;
}

bool read_convert_scalar_color3_shader(const pxr::UsdShadeShader &source_shader,
                                       const string &nodedef,
                                       const string &shader_path,
                                       const ReadContext &ctx,
                                       Link *result)
{
  Graph *graph = ctx.graph;
  Node convert;
  convert.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  convert.nodedef = nodedef;
  const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken("in"));
  if (!operand) {
    core_set_error(ctx.error_message, nodedef + " requires input 'in'");
    return false;
  }
  if (operand.HasConnectedSource()) {
    Link value;
    if (nodedef == convert_float_color3_id) {
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      if (!core_read_float_output(operand,
                                  graph,
                                  &value,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  ctx.emitted_color4_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
      {
        return false;
      }
    }
    else if (nodedef == convert_boolean_color3_id) {
      std::unordered_set<string> active_boolean_shaders;
      std::unordered_map<string, string> emitted_boolean_shaders;
      if (!core_read_boolean_output(operand,
                                    graph,
                                    &value,
                                    &active_boolean_shaders,
                                    &emitted_boolean_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
      {
        return false;
      }
    }
    else {
      std::unordered_set<string> active_integer_shaders;
      std::unordered_map<string, string> emitted_integer_shaders;
      if (!core_read_integer_output(operand,
                                    graph,
                                    &value,
                                    &active_integer_shaders,
                                    &emitted_integer_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
      {
        return false;
      }
    }
    convert.links["in"] = value;
  }
  else if (nodedef == convert_float_color3_id) {
    float value;
    if (operand.GetTypeName() != pxr::SdfValueTypeNames->Float || !operand.Get(&value) ||
        !std::isfinite(value))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires finite literal or connected float 'in'");
      return false;
    }
    convert.inputs["in"] = value;
  }
  else if (nodedef == convert_boolean_color3_id) {
    bool value;
    if (operand.GetTypeName() != pxr::SdfValueTypeNames->Bool || !operand.Get(&value)) {
      core_set_error(ctx.error_message, nodedef + " requires literal or connected boolean 'in'");
      return false;
    }
    convert.int_inputs["in"] = value ? 1 : 0;
  }
  else {
    int value;
    if (operand.GetTypeName() != pxr::SdfValueTypeNames->Int || !operand.Get(&value)) {
      core_set_error(ctx.error_message, nodedef + " requires literal or connected integer 'in'");
      return false;
    }
    convert.int_inputs["in"] = value;
  }
  convert.outputs["out"] = Type::Color3;
  *result = {convert.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(convert));
  return true;
}

bool read_convert_vector4_color3_shader(const pxr::UsdShadeShader &source_shader,
                                        const string &nodedef,
                                        const string &shader_path,
                                        const ReadContext &ctx,
                                        Link *result)
{
  Graph *graph = ctx.graph;
  std::unordered_set<string> active_vector4_shaders;
  Node convert;
  convert.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  convert.nodedef = nodedef;
  if (!core_read_vector4_operand(source_shader,
                                 nodedef,
                                 "in",
                                 graph,
                                 &convert,
                                 &active_vector4_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
  {
    return false;
  }
  convert.outputs["out"] = Type::Color3;
  *result = {convert.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(convert));
  return true;
}

bool read_convert_vector_color3_shader(const pxr::UsdShadeShader &source_shader,
                                       const string &nodedef,
                                       const string &shader_path,
                                       const ReadContext &ctx,
                                       Link *result)
{
  Graph *graph = ctx.graph;
  /* A convert operand is legal as a LITERAL or as a connection. Requiring a
   * link is why 19 of the 22 still-failing convert nodes reject with
   * "MaterialX input has no connected source: inputs:in". */
  std::unordered_set<string> active_vector_shaders;
  Node convert;
  convert.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  convert.nodedef = nodedef;
  const bool read_ok = nodedef == convert_vector3_color3_id ?
                           core_read_vector3_operand(source_shader,
                                                     nodedef,
                                                     "in",
                                                     graph,
                                                     &convert,
                                                     &active_vector_shaders,
                                                     ctx.depth + 1,
                                                     ctx.error_message) :
                           core_read_vector2_operand(source_shader,
                                                     nodedef,
                                                     "in",
                                                     graph,
                                                     &convert,
                                                     &active_vector_shaders,
                                                     ctx.depth + 1,
                                                     ctx.error_message);
  if (!read_ok)
    return false;
  convert.outputs["out"] = Type::Color3;
  *result = {convert.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(convert));
  return true;
}

bool read_convert_generic_shader(const pxr::UsdShadeShader &source_shader,
                                 const string & /*nodedef*/,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  const pxr::UsdShadeInput in_input = source_shader.GetInput(pxr::TfToken("in"));
  if (!in_input) {
    core_set_error(ctx.error_message, "MaterialX <convert> node has no 'in' input");
    return false;
  }
  const pxr::SdfValueTypeName in_type = in_input.GetTypeName();
  Link value;
  string resolved_nodedef;
  bool ok = false;
  if (in_type == pxr::SdfValueTypeNames->Float) {
    resolved_nodedef = convert_float_color3_id;
    std::unordered_set<string> active_float_shaders;
    std::unordered_map<string, string> emitted_float_shaders;
    ok = core_read_float_output(in_input,
                                graph,
                                &value,
                                &active_float_shaders,
                                &emitted_float_shaders,
                                ctx.emitted_color4_shaders,
                                ctx.depth + 1,
                                ctx.error_message);
  }
  else if (core_is_usd_vector3_type(in_type)) {
    resolved_nodedef = convert_vector3_color3_id;
    std::unordered_set<string> active_vector_shaders;
    ok = core_read_vector3_output(
        in_input, graph, &value, &active_vector_shaders, ctx.depth + 1, ctx.error_message);
  }
  else if (in_type == pxr::SdfValueTypeNames->Float2) {
    resolved_nodedef = convert_vector2_color3_id;
    std::unordered_set<string> active_vector_shaders;
    ok = core_read_vector2_output(
        in_input, graph, &value, &active_vector_shaders, ctx.depth + 1, ctx.error_message);
  }
  else if (in_type == pxr::SdfValueTypeNames->Color4f) {
    resolved_nodedef = convert_color4_color3_id;
    std::unordered_set<string> active_color4_shaders;
    ok = core_read_color4_output(in_input,
                                 graph,
                                 &value,
                                 &active_color4_shaders,
                                 ctx.emitted_color4_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message);
  }
  else if (in_type == pxr::SdfValueTypeNames->Bool) {
    resolved_nodedef = convert_boolean_color3_id;
    std::unordered_set<string> active_boolean_shaders;
    std::unordered_map<string, string> emitted_boolean_shaders;
    ok = core_read_boolean_output(in_input,
                                  graph,
                                  &value,
                                  &active_boolean_shaders,
                                  &emitted_boolean_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message);
  }
  else if (in_type == pxr::SdfValueTypeNames->Int) {
    resolved_nodedef = convert_integer_color3_id;
    std::unordered_set<string> active_integer_shaders;
    std::unordered_map<string, string> emitted_integer_shaders;
    ok = core_read_integer_output(in_input,
                                  graph,
                                  &value,
                                  &active_integer_shaders,
                                  &emitted_integer_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message);
  }
  else if (in_type == pxr::SdfValueTypeNames->Float4) {
    resolved_nodedef = convert_vector4_color3_id;
    std::unordered_set<string> active_vector4_shaders;
    std::unordered_map<string, string> emitted_vector4_shaders;
    ok = core_read_vector4_output(in_input,
                                  graph,
                                  &value,
                                  &active_vector4_shaders,
                                  &emitted_vector4_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message);
  }
  else {
    core_set_error(ctx.error_message,
                   string("MaterialX generic <convert> to color3 has no defined or supported "
                          "conversion from its 'in' type (") +
                       in_type.GetAsToken().GetString() + ")");
    return false;
  }
  if (!ok) {
    return false;
  }
  Node convert;
  convert.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  convert.nodedef = resolved_nodedef;
  convert.links["in"] = value;
  convert.outputs["out"] = Type::Color3;
  *result = {convert.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(convert));
  return true;
}

/* --- Dispatch: one registered surface, routed per calling chain. Every
 * handler above reproduces its chain's commit discipline; the per-type else
 * arms reproduce the chains' unsupported-node tails verbatim (every
 * registered id intercepts all ten hooked chains). --- */
bool read_convert_family(const pxr::UsdShadeShader &source,
                         const string &nodedef,
                         const string &shader_path,
                         const Type output_type,
                         const ReadContext &ctx,
                         Link *result)
{
  switch (output_type) {
    case Type::Float:
      if (nodedef == frame_float_id || nodedef == time_float_id) {
        return read_frame_time_float_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == extract_color3_id || nodedef == extract_color4_id ||
          nodedef == extract_vector2_id || nodedef == extract_vector3_id ||
          nodedef == extract_vector4_id)
      {
        return read_extract_float_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == constant_float_id) {
        return read_constant_float_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == convert_boolean_float_id || nodedef == convert_integer_float_id ||
          nodedef == convert_boolean_vector2_id || nodedef == convert_integer_vector2_id ||
          nodedef == convert_boolean_vector3_id || nodedef == convert_integer_vector3_id)
      {
        return read_convert_scalar_float_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
                         nodedef);
      return false;
    case Type::Vector2:
      if (nodedef == constant_vector2_id) {
        return read_constant_vector2_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == convert_vector3_vector2_id || nodedef == convert_vector4_vector2_id) {
        return read_convert_vector_vector2_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == convert_float_vector2_id || nodedef == convert_boolean_vector2_id ||
          nodedef == convert_integer_vector2_id)
      {
        return read_convert_scalar_vector2_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == convert_color3_vector2_id) {
        return read_convert_color3_vector2_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
                         nodedef);
      return false;
    case Type::Vector3:
      if (nodedef == constant_vector3_id) {
        return read_constant_vector3_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == convert_vector2_vector3_id) {
        return read_convert_vector2_vector3_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == convert_vector4_vector3_id) {
        return read_convert_vector4_vector3_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == convert_color3_vector3_id) {
        return read_convert_color3_vector3_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == convert_float_vector3_id || nodedef == convert_boolean_vector3_id ||
          nodedef == convert_integer_vector3_id)
      {
        return read_convert_scalar_vector3_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX vector input requires a supported vector3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector4:
      if (nodedef == constant_vector4_id) {
        return read_constant_vector4_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == convert_vector3_vector4_id || nodedef == convert_color3_vector4_id ||
          nodedef == convert_vector2_vector4_id)
      {
        return read_convert_vector_color_vector4_shader(source, nodedef, shader_path, ctx,
                                                        result);
      }
      if (nodedef == convert_float_vector4_id || nodedef == convert_boolean_vector4_id ||
          nodedef == convert_integer_vector4_id)
      {
        return read_convert_scalar_vector4_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(
          ctx.error_message,
          "MaterialX Vector4 node '" + nodedef +
              "' is not a supported native Vector4 lowerer (only constants, attributes, "
              "contrast, combine/separate channel nodes, and float/bool/int conversion adapters "
              "are implemented)");
      return false;
    case Type::Color4:
      if (nodedef == constant_color4_id) {
        return read_constant_color4_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX Color4 input requires ND_image_color4 or a supported "
                            "color4 operation, got ") +
                         nodedef);
      return false;
    case Type::Color3:
      if (nodedef == constant_color3_id) {
        return read_constant_color3_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == convert_float_color3_id || nodedef == convert_boolean_color3_id ||
          nodedef == convert_integer_color3_id)
      {
        return read_convert_scalar_color3_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == convert_vector4_color3_id) {
        return read_convert_vector4_color3_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == convert_vector3_color3_id || nodedef == convert_vector2_color3_id) {
        return read_convert_vector_color3_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == convert_generic_id) {
        return read_convert_generic_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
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

void register_convert_reader_nodedefs(ReaderRegistry &registry)
{
  ReaderHandlers handlers;
  handlers.read = read_convert_family;
  for (const char *id : {frame_float_id,
                         time_float_id,
                         constant_float_id,
                         constant_vector2_id,
                         constant_vector3_id,
                         constant_vector4_id,
                         constant_color3_id,
                         constant_color4_id,
                         extract_color3_id,
                         extract_color4_id,
                         extract_vector2_id,
                         extract_vector3_id,
                         extract_vector4_id,
                         convert_generic_id,
                         convert_boolean_float_id,
                         convert_integer_float_id,
                         convert_float_color3_id,
                         convert_boolean_color3_id,
                         convert_integer_color3_id,
                         convert_vector4_color3_id,
                         convert_vector3_color3_id,
                         convert_vector2_color3_id,
                         convert_float_vector2_id,
                         convert_boolean_vector2_id,
                         convert_integer_vector2_id,
                         convert_vector3_vector2_id,
                         convert_vector4_vector2_id,
                         convert_color3_vector2_id,
                         convert_float_vector3_id,
                         convert_boolean_vector3_id,
                         convert_integer_vector3_id,
                         convert_vector2_vector3_id,
                         convert_vector4_vector3_id,
                         convert_color3_vector3_id,
                         convert_float_vector4_id,
                         convert_boolean_vector4_id,
                         convert_integer_vector4_id,
                         convert_vector3_vector4_id,
                         convert_vector2_vector4_id,
                         convert_color3_vector4_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
