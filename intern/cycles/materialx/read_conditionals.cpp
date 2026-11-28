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

#include "util/math.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX conditionals/switch readers (see lower_conditionals.cpp,
 * lower_conditionals_predicate.cpp and lower_switch.cpp for the lowering):
 * the float-predicate if* conditionals, their ...I integer-predicate and
 * ...B boolean-predicate variants, and the switch selectors, in every
 * result carrier. The matrix33/matrix44 typed chains carry no registry
 * hook, so the family's matrix-chain branches stay in usdshade_reader.cpp;
 * the shared operand/switch/fold services
 * (read_integer/float/boolean_predicate_operands,
 * read_conditional_value_operand, read_linked/literal_switch_output,
 * read_matrix33/44_conditional_operand) also stay there — the staying
 * matrix chains, the matrix-family runtime-select consumer and the
 * surface-interop rewrites call them — and are reached through core_
 * forwarders. */
constexpr const char *ifgreater_float_id = "ND_ifgreater_float";
constexpr const char *ifgreatereq_float_id = "ND_ifgreatereq_float";
constexpr const char *ifequal_float_id = "ND_ifequal_float";
constexpr const char *ifgreater_integer_id = "ND_ifgreater_integer";
constexpr const char *ifgreatereq_integer_id = "ND_ifgreatereq_integer";
constexpr const char *ifequal_integer_id = "ND_ifequal_integer";
constexpr const char *ifgreater_color3_id = "ND_ifgreater_color3";
constexpr const char *ifgreatereq_color3_id = "ND_ifgreatereq_color3";
constexpr const char *ifequal_color3_id = "ND_ifequal_color3";
constexpr const char *ifgreater_boolean_id = "ND_ifgreater_boolean";
constexpr const char *ifgreatereq_boolean_id = "ND_ifgreatereq_boolean";
constexpr const char *ifequal_boolean_id = "ND_ifequal_boolean";
constexpr const char *ifgreater_vector2_id = "ND_ifgreater_vector2";
constexpr const char *ifgreatereq_vector2_id = "ND_ifgreatereq_vector2";
constexpr const char *ifequal_vector2_id = "ND_ifequal_vector2";
constexpr const char *ifgreater_vector3_id = "ND_ifgreater_vector3";
constexpr const char *ifgreatereq_vector3_id = "ND_ifgreatereq_vector3";
constexpr const char *ifequal_vector3_id = "ND_ifequal_vector3";
constexpr const char *ifgreater_color4_id = "ND_ifgreater_color4";
constexpr const char *ifgreatereq_color4_id = "ND_ifgreatereq_color4";
constexpr const char *ifequal_color4_id = "ND_ifequal_color4";
constexpr const char *ifgreater_vector4_id = "ND_ifgreater_vector4";
constexpr const char *ifgreatereq_vector4_id = "ND_ifgreatereq_vector4";
constexpr const char *ifequal_vector4_id = "ND_ifequal_vector4";
constexpr const char *ifgreater_matrix33_id = "ND_ifgreater_matrix33";
constexpr const char *ifgreatereq_matrix33_id = "ND_ifgreatereq_matrix33";
constexpr const char *ifequal_matrix33_id = "ND_ifequal_matrix33";
constexpr const char *ifgreater_matrix44_id = "ND_ifgreater_matrix44";
constexpr const char *ifgreatereq_matrix44_id = "ND_ifgreatereq_matrix44";
constexpr const char *ifequal_matrix44_id = "ND_ifequal_matrix44";
constexpr const char *ifgreater_float_i_id = "ND_ifgreater_floatI";
constexpr const char *ifgreatereq_float_i_id = "ND_ifgreatereq_floatI";
constexpr const char *ifequal_float_i_id = "ND_ifequal_floatI";
constexpr const char *ifgreater_integer_i_id = "ND_ifgreater_integerI";
constexpr const char *ifgreatereq_integer_i_id = "ND_ifgreatereq_integerI";
constexpr const char *ifequal_integer_i_id = "ND_ifequal_integerI";
constexpr const char *ifgreater_color3_i_id = "ND_ifgreater_color3I";
constexpr const char *ifgreatereq_color3_i_id = "ND_ifgreatereq_color3I";
constexpr const char *ifequal_color3_i_id = "ND_ifequal_color3I";
constexpr const char *ifgreater_color4_i_id = "ND_ifgreater_color4I";
constexpr const char *ifgreatereq_color4_i_id = "ND_ifgreatereq_color4I";
constexpr const char *ifequal_color4_i_id = "ND_ifequal_color4I";
constexpr const char *ifgreater_vector2_i_id = "ND_ifgreater_vector2I";
constexpr const char *ifgreatereq_vector2_i_id = "ND_ifgreatereq_vector2I";
constexpr const char *ifequal_vector2_i_id = "ND_ifequal_vector2I";
constexpr const char *ifgreater_vector3_i_id = "ND_ifgreater_vector3I";
constexpr const char *ifgreatereq_vector3_i_id = "ND_ifgreatereq_vector3I";
constexpr const char *ifequal_vector3_i_id = "ND_ifequal_vector3I";
constexpr const char *ifgreater_vector4_i_id = "ND_ifgreater_vector4I";
constexpr const char *ifgreatereq_vector4_i_id = "ND_ifgreatereq_vector4I";
constexpr const char *ifequal_vector4_i_id = "ND_ifequal_vector4I";
constexpr const char *ifgreater_boolean_i_id = "ND_ifgreater_booleanI";
constexpr const char *ifgreatereq_boolean_i_id = "ND_ifgreatereq_booleanI";
constexpr const char *ifequal_boolean_i_id = "ND_ifequal_booleanI";
constexpr const char *ifgreater_matrix33_i_id = "ND_ifgreater_matrix33I";
constexpr const char *ifgreatereq_matrix33_i_id = "ND_ifgreatereq_matrix33I";
constexpr const char *ifequal_matrix33_i_id = "ND_ifequal_matrix33I";
constexpr const char *ifgreater_matrix44_i_id = "ND_ifgreater_matrix44I";
constexpr const char *ifgreatereq_matrix44_i_id = "ND_ifgreatereq_matrix44I";
constexpr const char *ifequal_matrix44_i_id = "ND_ifequal_matrix44I";
constexpr const char *ifequal_float_b_id = "ND_ifequal_floatB";
constexpr const char *ifequal_integer_b_id = "ND_ifequal_integerB";
constexpr const char *ifequal_color3_b_id = "ND_ifequal_color3B";
constexpr const char *ifequal_color4_b_id = "ND_ifequal_color4B";
constexpr const char *ifequal_vector2_b_id = "ND_ifequal_vector2B";
constexpr const char *ifequal_vector3_b_id = "ND_ifequal_vector3B";
constexpr const char *ifequal_vector4_b_id = "ND_ifequal_vector4B";
constexpr const char *ifequal_boolean_b_id = "ND_ifequal_booleanB";
constexpr const char *ifequal_matrix33_b_id = "ND_ifequal_matrix33B";
constexpr const char *ifequal_matrix44_b_id = "ND_ifequal_matrix44B";
constexpr const char *switch_float_id = "ND_switch_float";
constexpr const char *switch_color3_id = "ND_switch_color3";
constexpr const char *switch_color4_id = "ND_switch_color4";
constexpr const char *switch_vector2_id = "ND_switch_vector2";
constexpr const char *switch_vector3_id = "ND_switch_vector3";
constexpr const char *switch_vector4_id = "ND_switch_vector4";
constexpr const char *switch_matrix33_id = "ND_switch_matrix33";
constexpr const char *switch_matrix44_id = "ND_switch_matrix44";
constexpr const char *switch_float_i_id = "ND_switch_floatI";
constexpr const char *switch_color3_i_id = "ND_switch_color3I";
constexpr const char *switch_color4_i_id = "ND_switch_color4I";
constexpr const char *switch_vector2_i_id = "ND_switch_vector2I";
constexpr const char *switch_vector3_i_id = "ND_switch_vector3I";
constexpr const char *switch_vector4_i_id = "ND_switch_vector4I";
constexpr const char *switch_matrix33_i_id = "ND_switch_matrix33I";
constexpr const char *switch_matrix44_i_id = "ND_switch_matrix44I";

/* These eight moved with the family (their only users were the typed-chain
 * branches this file replaces). usdshade_reader.cpp keeps its own copies of
 * the matrix/predicate/switch predicates for the staying matrix chains and
 * services. */
bool is_float_conditional(const string &nodedef)
{
  return nodedef == ifgreater_float_id || nodedef == ifgreatereq_float_id ||
         nodedef == ifequal_float_id;
}

bool is_integer_result_conditional(const string &nodedef)
{
  return nodedef == ifgreater_integer_id || nodedef == ifgreatereq_integer_id ||
         nodedef == ifequal_integer_id;
}

bool is_boolean_result_conditional(const string &nodedef)
{
  return nodedef == ifgreater_boolean_id || nodedef == ifgreatereq_boolean_id ||
         nodedef == ifequal_boolean_id;
}

bool is_color_conditional(const string &nodedef)
{
  return nodedef == ifgreater_color3_id || nodedef == ifgreatereq_color3_id ||
         nodedef == ifequal_color3_id;
}

bool is_vector2_conditional(const string &nodedef)
{
  return nodedef == ifgreater_vector2_id || nodedef == ifgreatereq_vector2_id ||
         nodedef == ifequal_vector2_id;
}

bool is_vector_conditional(const string &nodedef)
{
  return nodedef == ifgreater_vector3_id || nodedef == ifgreatereq_vector3_id ||
         nodedef == ifequal_vector3_id;
}

bool is_color4_conditional(const string &nodedef)
{
  return nodedef == ifgreater_color4_id || nodedef == ifgreatereq_color4_id ||
         nodedef == ifequal_color4_id;
}

bool is_vector4_conditional(const string &nodedef)
{
  return nodedef == ifgreater_vector4_id || nodedef == ifgreatereq_vector4_id ||
         nodedef == ifequal_vector4_id;
}

/* Family-local copies (the usdshade_reader.cpp originals stay for the
 * matrix chains and the staying shared services). */
bool is_integer_predicate_conditional(const string &nodedef)
{
  return nodedef == ifgreater_float_i_id || nodedef == ifgreatereq_float_i_id ||
         nodedef == ifequal_float_i_id || nodedef == ifgreater_integer_i_id ||
         nodedef == ifgreatereq_integer_i_id || nodedef == ifequal_integer_i_id ||
         nodedef == ifgreater_color3_i_id || nodedef == ifgreatereq_color3_i_id ||
         nodedef == ifequal_color3_i_id || nodedef == ifgreater_color4_i_id ||
         nodedef == ifgreatereq_color4_i_id || nodedef == ifequal_color4_i_id ||
         nodedef == ifgreater_vector2_i_id || nodedef == ifgreatereq_vector2_i_id ||
         nodedef == ifequal_vector2_i_id || nodedef == ifgreater_vector3_i_id ||
         nodedef == ifgreatereq_vector3_i_id || nodedef == ifequal_vector3_i_id ||
         nodedef == ifgreater_vector4_i_id || nodedef == ifgreatereq_vector4_i_id ||
         nodedef == ifequal_vector4_i_id || nodedef == ifgreater_matrix33_i_id ||
         nodedef == ifgreatereq_matrix33_i_id || nodedef == ifequal_matrix33_i_id ||
         nodedef == ifgreater_matrix44_i_id || nodedef == ifgreatereq_matrix44_i_id ||
         nodedef == ifequal_matrix44_i_id || nodedef == ifgreater_boolean_i_id ||
         nodedef == ifgreatereq_boolean_i_id || nodedef == ifequal_boolean_i_id;
}

bool is_boolean_predicate_conditional(const string &nodedef)
{
  return nodedef == ifequal_float_b_id || nodedef == ifequal_integer_b_id ||
         nodedef == ifequal_color3_b_id || nodedef == ifequal_color4_b_id ||
         nodedef == ifequal_vector2_b_id || nodedef == ifequal_vector3_b_id ||
         nodedef == ifequal_vector4_b_id || nodedef == ifequal_matrix33_b_id ||
         nodedef == ifequal_matrix44_b_id || nodedef == ifequal_boolean_b_id;
}

bool is_switch(const string &nodedef)
{
  return nodedef == switch_float_id || nodedef == switch_color3_id ||
         nodedef == switch_color4_id || nodedef == switch_vector2_id ||
         nodedef == switch_vector3_id || nodedef == switch_vector4_id ||
         nodedef == switch_matrix33_id || nodedef == switch_matrix44_id ||
         nodedef == switch_float_i_id || nodedef == switch_color3_i_id ||
         nodedef == switch_color4_i_id || nodedef == switch_vector2_i_id ||
         nodedef == switch_vector3_i_id || nodedef == switch_vector4_i_id ||
         nodedef == switch_matrix33_i_id || nodedef == switch_matrix44_i_id;
}

Type switch_output_type(const string &nodedef)
{
  if (nodedef == switch_color3_id || nodedef == switch_color3_i_id) {
    return Type::Color3;
  }
  if (nodedef == switch_color4_id || nodedef == switch_color4_i_id) {
    return Type::Color4;
  }
  if (nodedef == switch_vector2_id || nodedef == switch_vector2_i_id) {
    return Type::Vector2;
  }
  if (nodedef == switch_vector3_id || nodedef == switch_vector3_i_id) {
    return Type::Vector3;
  }
  if (nodedef == switch_vector4_id || nodedef == switch_vector4_i_id) {
    return Type::Vector4;
  }
  if (nodedef == switch_matrix33_id || nodedef == switch_matrix33_i_id) {
    return Type::Matrix33;
  }
  if (nodedef == switch_matrix44_id || nodedef == switch_matrix44_i_id) {
    return Type::Matrix44;
  }
  return Type::Float;
}

Type integer_predicate_conditional_output_type(const string &nodedef)
{
  if (nodedef == ifgreater_integer_i_id || nodedef == ifgreatereq_integer_i_id ||
      nodedef == ifequal_integer_i_id)
  {
    return Type::Integer;
  }
  if (nodedef == ifgreater_boolean_i_id || nodedef == ifgreatereq_boolean_i_id ||
      nodedef == ifequal_boolean_i_id)
  {
    return Type::Boolean;
  }
  if (nodedef == ifgreater_color3_i_id || nodedef == ifgreatereq_color3_i_id ||
      nodedef == ifequal_color3_i_id)
  {
    return Type::Color3;
  }
  if (nodedef == ifgreater_color4_i_id || nodedef == ifgreatereq_color4_i_id ||
      nodedef == ifequal_color4_i_id)
  {
    return Type::Color4;
  }
  if (nodedef == ifgreater_vector2_i_id || nodedef == ifgreatereq_vector2_i_id ||
      nodedef == ifequal_vector2_i_id)
  {
    return Type::Vector2;
  }
  if (nodedef == ifgreater_vector3_i_id || nodedef == ifgreatereq_vector3_i_id ||
      nodedef == ifequal_vector3_i_id)
  {
    return Type::Vector3;
  }
  if (nodedef == ifgreater_vector4_i_id || nodedef == ifgreatereq_vector4_i_id ||
      nodedef == ifequal_vector4_i_id)
  {
    return Type::Vector4;
  }
  if (nodedef == ifgreater_matrix33_i_id || nodedef == ifgreatereq_matrix33_i_id ||
      nodedef == ifequal_matrix33_i_id)
  {
    return Type::Matrix33;
  }
  if (nodedef == ifgreater_matrix44_i_id || nodedef == ifgreatereq_matrix44_i_id ||
      nodedef == ifequal_matrix44_i_id)
  {
    return Type::Matrix44;
  }
  return Type::Float;
}

Type boolean_predicate_conditional_output_type(const string &nodedef)
{
  if (nodedef == ifequal_integer_b_id) {
    return Type::Integer;
  }
  if (nodedef == ifequal_boolean_b_id) {
    return Type::Boolean;
  }
  if (nodedef == ifequal_color3_b_id) {
    return Type::Color3;
  }
  if (nodedef == ifequal_color4_b_id) {
    return Type::Color4;
  }
  if (nodedef == ifequal_vector2_b_id) {
    return Type::Vector2;
  }
  if (nodedef == ifequal_vector3_b_id) {
    return Type::Vector3;
  }
  if (nodedef == ifequal_vector4_b_id) {
    return Type::Vector4;
  }
  if (nodedef == ifequal_matrix33_b_id) {
    return Type::Matrix33;
  }
  if (nodedef == ifequal_matrix44_b_id) {
    return Type::Matrix44;
  }
  return Type::Float;
}

/* --- Vector4 chain (the branches sat above the chain's registry hook) --- */

bool read_vector4_switch_shader(const pxr::UsdShadeShader &source_shader,
                                const string &nodedef,
                                const string &shader_path,
                                const ReadContext &ctx,
                                Link *result)
{
  Graph *graph = ctx.graph;
  Node switch_node;
  switch_node.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  switch_node.nodedef = nodedef;
  if (!core_read_literal_switch_output(source_shader,
                                       nodedef,
                                       Type::Vector4,
                                       graph,
                                       &switch_node,
                                       ctx.error_message,
                                       ctx.active_shaders,
                                       ctx.emitted_shaders,
                                       ctx.depth))
  {
    return false;
  }
  *result = {switch_node.name, "out", Type::Vector4};
  ctx.emitted_shaders->emplace(shader_path, switch_node.name);
  graph->nodes.push_back(std::move(switch_node));
  return true;
}

bool read_vector4_conditional_shader(const pxr::UsdShadeShader &source_shader,
                                     const string &nodedef,
                                     const string &shader_path,
                                     const ReadContext &ctx,
                                     Link *result)
{
  Graph *graph = ctx.graph;
  Node conditional;
  conditional.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  conditional.nodedef = nodedef;
  if (is_vector4_conditional(nodedef)) {
    for (const char *name : {"value1", "value2"}) {
      const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
      if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Float) {
        core_set_error(ctx.error_message, nodedef + " requires float input '" + name + "'");
        return false;
      }
      if (operand.HasConnectedSource()) {
        std::unordered_set<string> active_float_shaders;
        std::unordered_map<string, string> emitted_float_shaders;
        Link link;
        if (!core_read_float_output(operand,
                                    graph,
                                    &link,
                                    &active_float_shaders,
                                    &emitted_float_shaders,
                                    ctx.emitted_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
        {
          return false;
        }
        conditional.links[name] = link;
      }
      else if (!operand.Get(&conditional.inputs[name]) ||
               !std::isfinite(conditional.inputs[name]))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite or connected float input '" + name +
                           "'");
        return false;
      }
    }
    for (const char *name : {"in1", "in2"}) {
      const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
      if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Float4) {
        core_set_error(ctx.error_message, nodedef + " requires vector4 input '" + name + "'");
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
        conditional.links[name] = link;
      }
      else {
        pxr::GfVec4f value;
        if (!operand.Get(&value) || !core_color4_is_finite(value)) {
          core_set_error(ctx.error_message,
                         nodedef + " requires literal finite or connected vector4 input '" +
                             name + "'");
          return false;
        }
        conditional.vector4_inputs[name] = make_float4(value[0], value[1], value[2], value[3]);
      }
    }
  }
  else if (is_integer_predicate_conditional(nodedef)) {
    if (!core_read_integer_predicate_operands(
            source_shader, nodedef, graph, &conditional, ctx.depth, ctx.error_message))
    {
      return false;
    }
    for (const char *name : {"in1", "in2"}) {
      if (!core_read_conditional_value_operand(source_shader,
                                               nodedef,
                                               name,
                                               Type::Vector4,
                                               graph,
                                               &conditional,
                                               ctx.active_shaders,
                                               nullptr,
                                               ctx.emitted_shaders,
                                               ctx.depth,
                                               ctx.error_message))
      {
        return false;
      }
    }
  }
  else {
    std::unordered_set<string> active_boolean_shaders;
    std::unordered_map<string, string> emitted_boolean_shaders;
    if (!core_read_boolean_predicate_operands(source_shader,
                                              nodedef,
                                              graph,
                                              &conditional,
                                              &active_boolean_shaders,
                                              &emitted_boolean_shaders,
                                              ctx.depth,
                                              ctx.error_message))
    {
      return false;
    }
    for (const char *name : {"in1", "in2"}) {
      if (!core_read_conditional_value_operand(source_shader,
                                               nodedef,
                                               name,
                                               Type::Vector4,
                                               graph,
                                               &conditional,
                                               ctx.active_shaders,
                                               nullptr,
                                               ctx.emitted_shaders,
                                               ctx.depth,
                                               ctx.error_message))
      {
        return false;
      }
    }
  }
  conditional.outputs["out"] = Type::Vector4;
  *result = {conditional.name, "out", Type::Vector4};
  ctx.emitted_shaders->emplace(shader_path, conditional.name);
  graph->nodes.push_back(std::move(conditional));
  return true;
}

/* --- Boolean chain --- */

bool read_boolean_conditional_shader(const pxr::UsdShadeShader &source_shader,
                                     const string &nodedef,
                                     const string &shader_path,
                                     const ReadContext &ctx,
                                     Link *result)
{
  Graph *graph = ctx.graph;
  Node conditional;
  conditional.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  conditional.nodedef = nodedef;
  if (is_boolean_result_conditional(nodedef)) {
    std::unordered_set<string> active_float_shaders;
    std::unordered_map<string, string> emitted_float_shaders;
    std::unordered_map<string, string> emitted_color4_shaders;
    if (!core_read_float_predicate_operands(source_shader,
                                            nodedef,
                                            graph,
                                            &conditional,
                                            &active_float_shaders,
                                            &emitted_float_shaders,
                                            &emitted_color4_shaders,
                                            ctx.depth,
                                            ctx.error_message))
    {
      return false;
    }
  }
  else if (is_integer_predicate_conditional(nodedef)) {
    /* ND_if*_booleanI: literal, connected or private-word Int32 operands; a
     * connected operand compares at shader evaluation (graph.cpp
     * integer_predicate_accepts_runtime_boolean_result). */
    if (!core_read_integer_predicate_operands(
            source_shader, nodedef, graph, &conditional, ctx.depth, ctx.error_message))
    {
      return false;
    }
  }
  else {
    std::unordered_set<string> active_boolean_shaders;
    std::unordered_map<string, string> emitted_boolean_shaders;
    if (!core_read_boolean_predicate_operands(source_shader,
                                              nodedef,
                                              graph,
                                              &conditional,
                                              &active_boolean_shaders,
                                              &emitted_boolean_shaders,
                                              ctx.depth,
                                              ctx.error_message))
    {
      return false;
    }
  }
  if (!source_shader.GetOutput(pxr::TfToken("out")) ||
      source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Bool)
  {
    core_set_error(ctx.error_message, nodedef + " requires Bool 'out' output");
    return false;
  }
  conditional.outputs["out"] = Type::Boolean;
  *result = {conditional.name, "out", Type::Boolean};
  ctx.emitted_shaders->emplace(shader_path, conditional.name);
  graph->nodes.push_back(std::move(conditional));
  return true;
}

/* --- Integer chain --- */

bool read_integer_conditional_shader(const pxr::UsdShadeShader &source_shader,
                                     const string &nodedef,
                                     const string &shader_path,
                                     const ReadContext &ctx,
                                     Link *result)
{
  Graph *graph = ctx.graph;
  Node conditional;
  conditional.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  conditional.nodedef = nodedef;
  if (is_integer_result_conditional(nodedef)) {
    std::unordered_set<string> active_float_shaders;
    std::unordered_map<string, string> emitted_float_shaders;
    std::unordered_map<string, string> emitted_color4_shaders;
    if (!core_read_float_predicate_operands(source_shader,
                                            nodedef,
                                            graph,
                                            &conditional,
                                            &active_float_shaders,
                                            &emitted_float_shaders,
                                            &emitted_color4_shaders,
                                            ctx.depth,
                                            ctx.error_message))
    {
      return false;
    }
  }
  else if (is_integer_predicate_conditional(nodedef)) {
    if (!core_read_integer_predicate_operands(
            source_shader, nodedef, graph, &conditional, ctx.depth, ctx.error_message))
    {
      return false;
    }
  }
  else {
    std::unordered_set<string> active_boolean_shaders;
    std::unordered_map<string, string> emitted_boolean_shaders;
    if (!core_read_boolean_predicate_operands(source_shader,
                                              nodedef,
                                              graph,
                                              &conditional,
                                              &active_boolean_shaders,
                                              &emitted_boolean_shaders,
                                              ctx.depth,
                                              ctx.error_message))
    {
      return false;
    }
  }
  for (const char *name : {"in1", "in2"}) {
    const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
    /* Integer-result arms: literal or direct static ND_constant_integer, also
     * for the Integer-output integer predicates (measured host behavior). */
    if (is_integer_result_conditional(nodedef) || is_integer_predicate_conditional(nodedef)) {
      if (operand && operand.GetAttr().GetNumTimeSamples() != 0) {
        core_set_error(ctx.error_message, nodedef + " requires unsampled integer arms");
        return false;
      }
      if (!core_read_integer_b_constant_arm(
              operand, nodedef, name, &conditional.int_inputs[name], ctx.error_message))
      {
        return false;
      }
    }
    else if (nodedef == ifequal_integer_b_id) {
      /* Literal or direct static ND_constant_integer arms. */
      if (!core_read_integer_b_constant_arm(
              operand, nodedef, name, &conditional.int_inputs[name], ctx.error_message))
      {
        return false;
      }
    }
    else if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Int ||
             operand.HasConnectedSource() || !operand.Get(&conditional.int_inputs[name]))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal integer input '" + name + "'");
      return false;
    }
  }
  if (!source_shader.GetOutput(pxr::TfToken("out")) ||
      source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Int)
  {
    core_set_error(ctx.error_message, nodedef + " requires Int 'out' output");
    return false;
  }
  conditional.outputs["out"] = Type::Integer;
  *result = {conditional.name, "out", Type::Integer};
  ctx.emitted_shaders->emplace(shader_path, conditional.name);
  graph->nodes.push_back(std::move(conditional));
  return true;
}

/* --- Color4 chain (branches sat above the chain's registry hook) --- */

bool read_color4_switch_shader(const pxr::UsdShadeShader &source_shader,
                               const string &nodedef,
                               const string &shader_path,
                               const ReadContext &ctx,
                               Link *result)
{
  Graph *graph = ctx.graph;
  Node switch_node;
  switch_node.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  switch_node.nodedef = nodedef;
  if (!core_read_literal_switch_output(
          source_shader, nodedef, Type::Color4, graph, &switch_node, ctx.error_message))
  {
    return false;
  }
  *result = {switch_node.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, switch_node.name);
  graph->nodes.push_back(std::move(switch_node));
  return true;
}

bool read_color4_conditional_shader(const pxr::UsdShadeShader &source_shader,
                                    const string &nodedef,
                                    const string &shader_path,
                                    const ReadContext &ctx,
                                    Link *result)
{
  Graph *graph = ctx.graph;
  Node conditional;
  conditional.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  conditional.nodedef = nodedef;
  if (is_color4_conditional(nodedef)) {
    for (const char *name : {"value1", "value2"}) {
      const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
      if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Float) {
        core_set_error(ctx.error_message, nodedef + " requires float input '" + name + "'");
        return false;
      }
      if (operand.HasConnectedSource()) {
        std::unordered_set<string> active_float_shaders;
        std::unordered_map<string, string> emitted_float_shaders;
        Link link;
        if (!core_read_float_output(operand,
                                    graph,
                                    &link,
                                    &active_float_shaders,
                                    &emitted_float_shaders,
                                    ctx.emitted_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
        {
          return false;
        }
        conditional.links[name] = link;
      }
      else if (!operand.Get(&conditional.inputs[name]) ||
               !std::isfinite(conditional.inputs[name]))
      {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite or connected float input '" + name +
                           "'");
        return false;
      }
    }
    for (const char *name : {"in1", "in2"}) {
      const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
      if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
        core_set_error(ctx.error_message, nodedef + " requires color4 input '" + name + "'");
        return false;
      }
      if (operand.HasConnectedSource()) {
        Link link;
        if (!core_read_color4_output(operand,
                                     graph,
                                     &link,
                                     ctx.active_shaders,
                                     ctx.emitted_shaders,
                                     ctx.depth + 1,
                                     ctx.error_message))
        {
          return false;
        }
        conditional.links[name] = link;
      }
      else {
        pxr::GfVec4f value;
        if (!operand.Get(&value) || !core_color4_is_finite(value)) {
          core_set_error(ctx.error_message,
                         nodedef + " requires literal finite or connected color4 input '" + name +
                             "'");
          return false;
        }
        conditional.float4_inputs[name] = make_float4(value[0], value[1], value[2], value[3]);
      }
    }
  }
  else if (is_integer_predicate_conditional(nodedef)) {
    if (!core_read_integer_predicate_operands(
            source_shader, nodedef, graph, &conditional, ctx.depth, ctx.error_message))
    {
      return false;
    }
    for (const char *name : {"in1", "in2"}) {
      if (!core_read_conditional_value_operand(source_shader,
                                               nodedef,
                                               name,
                                               Type::Color4,
                                               graph,
                                               &conditional,
                                               ctx.active_shaders,
                                               ctx.emitted_shaders,
                                               nullptr,
                                               ctx.depth,
                                               ctx.error_message))
      {
        return false;
      }
    }
  }
  else {
    std::unordered_set<string> active_boolean_shaders;
    std::unordered_map<string, string> emitted_boolean_shaders;
    if (!core_read_boolean_predicate_operands(source_shader,
                                              nodedef,
                                              graph,
                                              &conditional,
                                              &active_boolean_shaders,
                                              &emitted_boolean_shaders,
                                              ctx.depth,
                                              ctx.error_message))
    {
      return false;
    }
    for (const char *name : {"in1", "in2"}) {
      if (!core_read_conditional_value_operand(source_shader,
                                               nodedef,
                                               name,
                                               Type::Color4,
                                               graph,
                                               &conditional,
                                               ctx.active_shaders,
                                               ctx.emitted_shaders,
                                               nullptr,
                                               ctx.depth,
                                               ctx.error_message))
      {
        return false;
      }
    }
  }
  conditional.outputs["out"] = Type::Color4;
  *result = {conditional.name, "out", Type::Color4};
  ctx.emitted_shaders->emplace(shader_path, conditional.name);
  graph->nodes.push_back(std::move(conditional));
  return true;
}

/* --- Color3 chain (no emitted-map record at the dispatch position) --- */

bool read_color3_switch_shader(const pxr::UsdShadeShader &source_shader,
                               const string &nodedef,
                               const string &shader_path,
                               const ReadContext &ctx,
                               Link *result)
{
  Graph *graph = ctx.graph;
  Node switch_node;
  switch_node.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  switch_node.nodedef = nodedef;
  if (!core_read_literal_switch_output(
          source_shader, nodedef, Type::Color3, graph, &switch_node, ctx.error_message))
  {
    return false;
  }
  *result = {switch_node.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(switch_node));
  return true;
}

bool read_color3_conditional_shader(const pxr::UsdShadeShader &source_shader,
                                    const string &nodedef,
                                    const string &shader_path,
                                    const ReadContext &ctx,
                                    Link *result)
{
  Graph *graph = ctx.graph;
  Node conditional;
  conditional.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  conditional.nodedef = nodedef;
  if (is_color_conditional(nodedef)) {
    for (const char *name : {"value1", "value2"}) {
      const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
      if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Float) {
        core_set_error(ctx.error_message, nodedef + " requires float input '" + name + "'");
        return false;
      }
      if (operand.HasConnectedSource()) {
        std::unordered_set<string> active_float_shaders;
        std::unordered_map<string, string> emitted_float_shaders;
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
        conditional.links[name] = link;
      }
      else if (!operand.Get(&conditional.inputs[name])) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal or connected float input '" + name + "'");
        return false;
      }
    }
    for (const char *name : {"in1", "in2"}) {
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
                                    ctx.error_message))
          return false;
        conditional.links[name] = link;
      }
      else {
        pxr::GfVec3f value;
        if (!operand.Get(&value)) {
          core_set_error(ctx.error_message,
                         nodedef + " requires literal or connected color3 input '" + name + "'");
          return false;
        }
        conditional.color3_inputs[name] = make_float3(value[0], value[1], value[2]);
      }
    }
  }
  else if (is_integer_predicate_conditional(nodedef)) {
    if (!core_read_integer_predicate_operands(
            source_shader, nodedef, graph, &conditional, ctx.depth, ctx.error_message))
    {
      return false;
    }
    for (const char *name : {"in1", "in2"}) {
      if (!core_read_conditional_value_operand(source_shader,
                                               nodedef,
                                               name,
                                               Type::Color3,
                                               graph,
                                               &conditional,
                                               ctx.active_shaders,
                                               ctx.emitted_color4_shaders,
                                               nullptr,
                                               ctx.depth,
                                               ctx.error_message))
      {
        return false;
      }
    }
  }
  else {
    std::unordered_set<string> active_boolean_shaders;
    std::unordered_map<string, string> emitted_boolean_shaders;
    if (!core_read_boolean_predicate_operands(source_shader,
                                              nodedef,
                                              graph,
                                              &conditional,
                                              &active_boolean_shaders,
                                              &emitted_boolean_shaders,
                                              ctx.depth,
                                              ctx.error_message))
    {
      return false;
    }
    for (const char *name : {"in1", "in2"}) {
      if (!core_read_conditional_value_operand(source_shader,
                                               nodedef,
                                               name,
                                               Type::Color3,
                                               graph,
                                               &conditional,
                                               ctx.active_shaders,
                                               ctx.emitted_color4_shaders,
                                               nullptr,
                                               ctx.depth,
                                               ctx.error_message))
      {
        return false;
      }
    }
  }
  conditional.outputs["out"] = Type::Color3;
  *result = {conditional.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(conditional));
  return true;
}

/* --- Vector2 chain (node preamble above the hook, shared commit tail) --- */

bool read_vector2_conditional_shader(const pxr::UsdShadeShader &source,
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

  if (is_switch(nodedef)) {
    if (!core_read_literal_switch_output(
            source, nodedef, Type::Vector2, graph, &node, ctx.error_message))
    {
      return false;
    }
    *result = {node.name, "out", Type::Vector2};
    graph->nodes.push_back(std::move(node));
    return true;
  }
  if (is_vector2_conditional(nodedef)) {
    for (const char *name : {"value1", "value2"}) {
      const pxr::UsdShadeInput operand = source.GetInput(pxr::TfToken(name));
      if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Float) {
        core_set_error(ctx.error_message, nodedef + " requires float input '" + name + "'");
        return false;
      }
      if (operand.HasConnectedSource()) {
        std::unordered_set<string> active_float_shaders;
        std::unordered_map<string, string> emitted_float_shaders;
        /* The chain called read_float_output's forwarding overload, which
         * carries its own local color4 memo; expanded in place here. */
        std::unordered_map<string, string> emitted_color4_shaders;
        Link link;
        if (!core_read_float_output(operand,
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
        node.links[name] = link;
      }
      else if (!operand.Get(&node.inputs[name]) || !std::isfinite(node.inputs[name])) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite or connected float input '" + name +
                           "'");
        return false;
      }
    }
    for (const char *name : {"in1", "in2"}) {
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
                         nodedef + " requires literal finite or connected vector2 input '" +
                             name + "'");
          return false;
        }
        node.vector2_inputs[name] = make_float2(value[0], value[1]);
      }
    }
  }
  else if (is_integer_predicate_conditional(nodedef)) {
    if (!core_read_integer_predicate_operands(
            source, nodedef, graph, &node, ctx.depth, ctx.error_message))
    {
      return false;
    }
    for (const char *name : {"in1", "in2"}) {
      if (!core_read_conditional_value_operand(source,
                                               nodedef,
                                               name,
                                               Type::Vector2,
                                               graph,
                                               &node,
                                               ctx.active_shaders,
                                               nullptr,
                                               nullptr,
                                               ctx.depth,
                                               ctx.error_message))
      {
        return false;
      }
    }
  }
  else {
    std::unordered_set<string> active_boolean_shaders;
    std::unordered_map<string, string> emitted_boolean_shaders;
    if (!core_read_boolean_predicate_operands(source,
                                              nodedef,
                                              graph,
                                              &node,
                                              &active_boolean_shaders,
                                              &emitted_boolean_shaders,
                                              ctx.depth,
                                              ctx.error_message))
    {
      return false;
    }
    for (const char *name : {"in1", "in2"}) {
      if (!core_read_conditional_value_operand(source,
                                               nodedef,
                                               name,
                                               Type::Vector2,
                                               graph,
                                               &node,
                                               ctx.active_shaders,
                                               nullptr,
                                               nullptr,
                                               ctx.depth,
                                               ctx.error_message))
      {
        return false;
      }
    }
  }
  /* The chain's shared commit tail. */
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Float chain (branches of the recorded else-if section; the handler
 * reproduces the chain's node preamble and its memoizing shared tail through
 * the P2 float_emitted members) --- */

bool read_float_conditional_shader(const pxr::UsdShadeShader &source,
                                   const string &nodedef,
                                   const string &shader_path,
                                   const ReadContext &ctx,
                                   Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;

  if (is_switch(nodedef)) {
    if (!core_read_literal_switch_output(
            source, nodedef, Type::Float, graph, &node, ctx.error_message))
    {
      return false;
    }
  }
  else if (is_float_conditional(nodedef)) {
    for (const char *input_name : {"value1", "value2", "in1", "in2"}) {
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
  }
  else if (is_integer_predicate_conditional(nodedef)) {
    if (!core_read_integer_predicate_operands(
            source, nodedef, graph, &node, ctx.depth, ctx.error_message))
    {
      return false;
    }
    for (const char *input_name : {"in1", "in2"}) {
      if (!core_read_conditional_value_operand(source,
                                               nodedef,
                                               input_name,
                                               Type::Float,
                                               graph,
                                               &node,
                                               ctx.active_shaders,
                                               ctx.emitted_color4_shaders,
                                               nullptr,
                                               ctx.depth,
                                               ctx.error_message))
      {
        return false;
      }
    }
  }
  else {
    std::unordered_set<string> active_boolean_shaders;
    std::unordered_map<string, string> emitted_boolean_shaders;
    if (!core_read_boolean_predicate_operands(source,
                                              nodedef,
                                              graph,
                                              &node,
                                              &active_boolean_shaders,
                                              &emitted_boolean_shaders,
                                              ctx.depth,
                                              ctx.error_message))
    {
      return false;
    }
    for (const char *input_name : {"in1", "in2"}) {
      if (!core_read_conditional_value_operand(source,
                                               nodedef,
                                               input_name,
                                               Type::Float,
                                               graph,
                                               &node,
                                               ctx.active_shaders,
                                               ctx.emitted_color4_shaders,
                                               nullptr,
                                               ctx.depth,
                                               ctx.error_message))
      {
        return false;
      }
    }
  }
  /* The recorded section's shared tail. */
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Vector3 chain (node preamble above the hook, shared commit tail) --- */

bool read_vector3_conditional_shader(const pxr::UsdShadeShader &source,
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

  if (is_switch(nodedef)) {
    if (!core_read_literal_switch_output(
            source, nodedef, Type::Vector3, graph, &node, ctx.error_message))
    {
      return false;
    }
    *result = {node.name, "out", Type::Vector3};
    graph->nodes.push_back(std::move(node));
    return true;
  }
  if (is_vector_conditional(nodedef)) {
    for (const char *name : {"value1", "value2"}) {
      const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(name));
      if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
        core_set_error(ctx.error_message, nodedef + " requires float input '" + name + "'");
        return false;
      }
      if (core_composed_connection_count(input.GetAttr()) != 0) {
        std::unordered_set<string> active_float_shaders;
        std::unordered_map<string, string> emitted_float_shaders;
        /* The chain called read_float_output's forwarding overload, which
         * carries its own local color4 memo; expanded in place here. */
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
        node.links[name] = link;
      }
      else if (!input.Get(&node.inputs[name]) || !std::isfinite(node.inputs[name])) {
        core_set_error(ctx.error_message,
                       nodedef + " requires finite literal or connected float input '" + name +
                           "'");
        return false;
      }
    }
    for (const char *name : {"in1", "in2"}) {
      if (!core_read_vector3_operand(source,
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
    }
  }
  else if (is_integer_predicate_conditional(nodedef)) {
    if (!core_read_integer_predicate_operands(
            source, nodedef, graph, &node, ctx.depth, ctx.error_message))
    {
      return false;
    }
    for (const char *name : {"in1", "in2"}) {
      if (!core_read_conditional_value_operand(source,
                                               nodedef,
                                               name,
                                               Type::Vector3,
                                               graph,
                                               &node,
                                               ctx.active_shaders,
                                               nullptr,
                                               nullptr,
                                               ctx.depth,
                                               ctx.error_message))
      {
        return false;
      }
    }
  }
  else {
    std::unordered_set<string> active_boolean_shaders;
    std::unordered_map<string, string> emitted_boolean_shaders;
    if (!core_read_boolean_predicate_operands(source,
                                              nodedef,
                                              graph,
                                              &node,
                                              &active_boolean_shaders,
                                              &emitted_boolean_shaders,
                                              ctx.depth,
                                              ctx.error_message))
    {
      return false;
    }
    for (const char *name : {"in1", "in2"}) {
      if (!core_read_conditional_value_operand(source,
                                               nodedef,
                                               name,
                                               Type::Vector3,
                                               graph,
                                               &node,
                                               ctx.active_shaders,
                                               nullptr,
                                               nullptr,
                                               ctx.depth,
                                               ctx.error_message))
      {
        return false;
      }
    }
  }
  /* The chain's shared commit tail. */
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* The one dispatch entry for the family's 86 registered ids. Each chain arm
 * admits exactly the ids the old chain branch handled; a (nodedef,
 * output_type) combination with no old branch reproduces that chain's
 * unsupported-node tail verbatim (every registered id intercepts all eight
 * typed chains; the matrix33/matrix44 chains have no hooks and keep their
 * own family branches in usdshade_reader.cpp). */
bool read_conditionals(const pxr::UsdShadeShader &source,
                       const string &nodedef,
                       const string &shader_path,
                       const Type output_type,
                       const ReadContext &ctx,
                       Link *result)
{
  switch (output_type) {
    case Type::Vector4:
      if (is_switch(nodedef) && switch_output_type(nodedef) == Type::Vector4) {
        return read_vector4_switch_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_vector4_conditional(nodedef) ||
          (is_integer_predicate_conditional(nodedef) &&
           integer_predicate_conditional_output_type(nodedef) == Type::Vector4) ||
          (is_boolean_predicate_conditional(nodedef) &&
           boolean_predicate_conditional_output_type(nodedef) == Type::Vector4))
      {
        return read_vector4_conditional_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(
          ctx.error_message,
          "MaterialX Vector4 node '" + nodedef +
              "' is not a supported native Vector4 lowerer (only constants, attributes, "
              "contrast, combine/separate channel nodes, and float/bool/int conversion adapters "
              "are implemented)");
      return false;
    case Type::Boolean:
      if (is_boolean_result_conditional(nodedef) ||
          (is_integer_predicate_conditional(nodedef) &&
           integer_predicate_conditional_output_type(nodedef) == Type::Boolean) ||
          (is_boolean_predicate_conditional(nodedef) &&
           boolean_predicate_conditional_output_type(nodedef) == Type::Boolean))
      {
        return read_boolean_conditional_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     "MaterialX Boolean node '" + nodedef +
                         "' is not a supported native Boolean lowerer (ND_constant_boolean and "
                         "integer-to-boolean convert are "
                         "implemented)");
      return false;
    case Type::Integer:
      if (is_integer_result_conditional(nodedef) ||
          (is_integer_predicate_conditional(nodedef) &&
           integer_predicate_conditional_output_type(nodedef) == Type::Integer) ||
          (is_boolean_predicate_conditional(nodedef) &&
           boolean_predicate_conditional_output_type(nodedef) == Type::Integer))
      {
        return read_integer_conditional_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     "MaterialX Integer node '" + nodedef +
                         "' is not a supported native Integer lowerer (ND_constant_integer, "
                         "literal "
                         "integer math, and bool/int converts are "
                         "implemented)");
      return false;
    case Type::Color4:
      if (is_switch(nodedef) && switch_output_type(nodedef) == Type::Color4) {
        return read_color4_switch_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_color4_conditional(nodedef) ||
          (is_integer_predicate_conditional(nodedef) &&
           integer_predicate_conditional_output_type(nodedef) == Type::Color4) ||
          (is_boolean_predicate_conditional(nodedef) &&
           boolean_predicate_conditional_output_type(nodedef) == Type::Color4))
      {
        return read_color4_conditional_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX Color4 input requires ND_image_color4 or a supported "
                            "color4 operation, got ") +
                         nodedef);
      return false;
    case Type::Color3:
      if (is_switch(nodedef) && switch_output_type(nodedef) == Type::Color3) {
        return read_color3_switch_shader(source, nodedef, shader_path, ctx, result);
      }
      if (is_color_conditional(nodedef) ||
          (is_integer_predicate_conditional(nodedef) &&
           integer_predicate_conditional_output_type(nodedef) == Type::Color3) ||
          (is_boolean_predicate_conditional(nodedef) &&
           boolean_predicate_conditional_output_type(nodedef) == Type::Color3))
      {
        return read_color3_conditional_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
                         nodedef);
      return false;
    case Type::Vector2:
      if ((is_switch(nodedef) && switch_output_type(nodedef) == Type::Vector2) ||
          is_vector2_conditional(nodedef) ||
          (is_integer_predicate_conditional(nodedef) &&
           integer_predicate_conditional_output_type(nodedef) == Type::Vector2) ||
          (is_boolean_predicate_conditional(nodedef) &&
           boolean_predicate_conditional_output_type(nodedef) == Type::Vector2))
      {
        return read_vector2_conditional_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
                         nodedef);
      return false;
    case Type::Float:
      if ((is_switch(nodedef) && switch_output_type(nodedef) == Type::Float) ||
          is_float_conditional(nodedef) ||
          (is_integer_predicate_conditional(nodedef) &&
           integer_predicate_conditional_output_type(nodedef) == Type::Float) ||
          (is_boolean_predicate_conditional(nodedef) &&
           boolean_predicate_conditional_output_type(nodedef) == Type::Float))
      {
        return read_float_conditional_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
                         nodedef);
      return false;
    case Type::Vector3:
      if ((is_switch(nodedef) && switch_output_type(nodedef) == Type::Vector3) ||
          is_vector_conditional(nodedef) ||
          (is_integer_predicate_conditional(nodedef) &&
           integer_predicate_conditional_output_type(nodedef) == Type::Vector3) ||
          (is_boolean_predicate_conditional(nodedef) &&
           boolean_predicate_conditional_output_type(nodedef) == Type::Vector3))
      {
        return read_vector3_conditional_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX vector input requires a supported vector3 node, got ") +
                         nodedef);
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

void register_conditionals_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_conditionals};
  for (const char *id : {ifgreater_float_id,
                         ifgreatereq_float_id,
                         ifequal_float_id,
                         ifgreater_integer_id,
                         ifgreatereq_integer_id,
                         ifequal_integer_id,
                         ifgreater_color3_id,
                         ifgreatereq_color3_id,
                         ifequal_color3_id,
                         ifgreater_boolean_id,
                         ifgreatereq_boolean_id,
                         ifequal_boolean_id,
                         ifgreater_vector2_id,
                         ifgreatereq_vector2_id,
                         ifequal_vector2_id,
                         ifgreater_vector3_id,
                         ifgreatereq_vector3_id,
                         ifequal_vector3_id,
                         ifgreater_color4_id,
                         ifgreatereq_color4_id,
                         ifequal_color4_id,
                         ifgreater_vector4_id,
                         ifgreatereq_vector4_id,
                         ifequal_vector4_id,
                         ifgreater_matrix33_id,
                         ifgreatereq_matrix33_id,
                         ifequal_matrix33_id,
                         ifgreater_matrix44_id,
                         ifgreatereq_matrix44_id,
                         ifequal_matrix44_id,
                         ifgreater_float_i_id,
                         ifgreatereq_float_i_id,
                         ifequal_float_i_id,
                         ifgreater_integer_i_id,
                         ifgreatereq_integer_i_id,
                         ifequal_integer_i_id,
                         ifgreater_color3_i_id,
                         ifgreatereq_color3_i_id,
                         ifequal_color3_i_id,
                         ifgreater_color4_i_id,
                         ifgreatereq_color4_i_id,
                         ifequal_color4_i_id,
                         ifgreater_vector2_i_id,
                         ifgreatereq_vector2_i_id,
                         ifequal_vector2_i_id,
                         ifgreater_vector3_i_id,
                         ifgreatereq_vector3_i_id,
                         ifequal_vector3_i_id,
                         ifgreater_vector4_i_id,
                         ifgreatereq_vector4_i_id,
                         ifequal_vector4_i_id,
                         ifgreater_boolean_i_id,
                         ifgreatereq_boolean_i_id,
                         ifequal_boolean_i_id,
                         ifgreater_matrix33_i_id,
                         ifgreatereq_matrix33_i_id,
                         ifequal_matrix33_i_id,
                         ifgreater_matrix44_i_id,
                         ifgreatereq_matrix44_i_id,
                         ifequal_matrix44_i_id,
                         ifequal_float_b_id,
                         ifequal_integer_b_id,
                         ifequal_color3_b_id,
                         ifequal_color4_b_id,
                         ifequal_vector2_b_id,
                         ifequal_vector3_b_id,
                         ifequal_vector4_b_id,
                         ifequal_boolean_b_id,
                         ifequal_matrix33_b_id,
                         ifequal_matrix44_b_id,
                         switch_float_id,
                         switch_color3_id,
                         switch_color4_id,
                         switch_vector2_id,
                         switch_vector3_id,
                         switch_vector4_id,
                         switch_matrix33_id,
                         switch_matrix44_id,
                         switch_float_i_id,
                         switch_color3_i_id,
                         switch_color4_i_id,
                         switch_vector2_i_id,
                         switch_vector3_i_id,
                         switch_vector4_i_id,
                         switch_matrix33_i_id,
                         switch_matrix44_i_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
